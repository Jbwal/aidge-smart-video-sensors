/*
 * SPDX-License-Identifier: LicenseRef-Asygn-BSD3-NoReverse-NoExternalUse
 *
 * Copyright (c) 2026 Asygn SAS
 *
 * All rights reserved.
 *
 * Redistribution and use in source and binary forms, with or without modification,
 * are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice, this
 *    list of conditions and the following disclaimer.
 *
 * 2. Redistributions in binary form, except as embedded into a Asygn SAS
 *    integrated circuit in a product or a software update for such product, must
 *    reproduce the above copyright notice, this list of conditions and the
 *    following disclaimer in the documentation and/or other materials provided
 *    with the distribution.
 *
 * 3. Neither the name of Asygn SAS nor the names of its contributors may be used
 *    to endorse or promote products derived from this software without specific
 *    prior written permission.
 *
 * 4. This software, with or without modification, must only be used with a Asygn
 *    SAS integrated circuit.
 *
 * 5. Any software provided in binary form under this license must not be reverse
 *    engineered, decompiled, modified and/or disassembled.
 *
 * THIS SOFTWARE IS PROVIDED BY ASYGN SAS "AS IS" AND ANY EXPRESS
 * OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES
 * OF MERCHANTABILITY, NONINFRINGEMENT, AND FITNESS FOR A PARTICULAR PURPOSE ARE
 * DISCLAIMED. IN NO EVENT SHALL ASYGN SAS OR CONTRIBUTORS BE
 * LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
 * CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE
 * GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION)
 * HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT
 * LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT
 * OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 */

/*
 * Détecteur de personnes en temps réel — caméra -> ISP -> NNPA -> post-traitement RISC-V.
 * Adapté de examples/41_bike_counter_light (même chaîne vidéo, même machine à états).
 *
 * Modèle : v2 E-004 (bitstream v2_int8_qdq.onnx.nnpa en flash à 0x20000),
 *          entrée 160x120x1 = image QQVGA brute du capteur, sortie 5x15x20.
 * Sorties : - UART (/dev/ttyUSB2, 115200) : une ligne par image analysée
 *           - LED rouge allumée tant qu'au moins une personne SUIVIE (confirmée) est présente
 *           - STREAMING=1 : image + boîtes + pistes + compteurs pour stream_persons.py (SPIS)
 * Suivi (tracker.cpp) : une personne n'est retenue qu'après TRK_CONFIRM_HITS images
 * consécutives, survit à quelques images ratées, et est comptée en franchissant la ligne.
 */
#include <stdio.h>
#include <stdint.h>
#include "chip.h"
#include "colibry_drivers.h"
#include "colibry_board.hpp"
#include "postprocess.h"
#include "tracker.h"


/////////////////////////////////////////////////////////////////////////////////////////////////////
//  Réglages
/////////////////////////////////////////////////////////////////////////////////////////////////////
#define STREAMING                 1     // 1 : image + détections vers le PC (stream_persons.py)
#define LOW_POWER                 0     // 0 : attentes actives, UART stable (debug). 1 : veilles du SDK
#define PRINT_EVERY_N_FRAMES      4     // ligne UART toutes les N images (et à chaque changement)

#define CHIP_VDD_VOLTAGE          1.2   // comme l'exemple 41
#define HFCLK_FREQUENCY_MHZ       250
#define APB_CLK_DIV               32

#define IMAGE_WIDTH               160   // = entrée du modèle : le capteur sort directement du QQVGA
#define IMAGE_HEIGHT              120
#ifndef APP_VIDEO_FPS                   // réglable sans éditer : make clean all toflash fps=15
#define APP_VIDEO_FPS             20    // cadence demandée (EIS316 : plafonnée à 16 par son pilote)
#endif
#define EIS316_MAX_FPS            16    // pilote EIS316 : registre = 16 / fps, 0 au-delà de 16
#define STATS_EVERY_N_FRAMES      40    // bilan cadence / temps toutes les N images analysées
#define CAMERA_ONCHIP_MCLK        1
#define CAM_VFLIP                 VFLIP_ENABLED    // orientation de l'exemple 41 ; à vérifier
#define CAM_HFLIP                 HFLIP_DISABLED   // dans stream_persons.py (personnes debout ?)

#define BITSTREAM_FLASH_ADDR      0x20000
#define SPIS_DMA_CHANNEL          3

// Post-traitement (results/E-004/quantization_platform.json, validé sur la carte)
#define PP_OUT_SCALE              0.08412828f
#define PP_OUT_ZERO               109.0f
#ifndef PP_CONF_THRESHOLD               // réglable : make ... garder=0.40 creer=0.50
#define PP_CONF_THRESHOLD         0.40f // confiance minimale pour prolonger une piste existante
#endif                                  // (pour en créer une : TRK_SCORE_HIGH, tracker.h)
#define PP_CENTER_OFFSET_PX       7.0f  // padding des convs stride 2 du NNPA (1+2+4 px)
#define PP_NMS_IOU                0.40f // 0.50 avant : 0.40 supprime plus de boîtes en double

// Suivi et comptage (autres réglages en tête de tracker.h : confirmation, oubli, distance)
#define COUNT_LINE_ENABLE         1     // 0 : suivi sans comptage
#define COUNT_LINE_X0             80    // ligne verticale au milieu de l'image :
#define COUNT_LINE_Y0             0     //   entrée = passage de gauche à droite,
#define COUNT_LINE_X1             80    //   sortie = passage de droite à gauche
#define COUNT_LINE_Y1             120   // (dans l'image vue par stream_persons.py)

// Délais de garde : au-delà, on affiche l'état du NNPA au lieu d'attendre en silence
#define TIMEOUT_IMAGE_MS          2000
#define TIMEOUT_INFERENCE_MS      2000


/////////////////////////////////////////////////////////////////////////////////////////////////////

enum app_messages {MSG_NO_STREAMING = 0,
                   MSG_READ_REGISTER = 3,
                   MSG_WAITING_FOR_DL = 5,
                   MSG_READY_FOR_DL = 10,
                   MSG_OUTPUT_FETCHED = 20};

extern const int __sram_user_start;
extern const int __sram_buffer_size;
const int sram_buffers_size = (int)&__sram_buffer_size;

volatile uint8_t image_received = 0;
volatile uint8_t nnpa_inference_done = 0;
volatile uint8_t camera_img_start_dio = CAM_PDWN_IRQ_DIO;

ColibryBoard colibryBoard;

// Résultat exporté pour stream_persons.py (adresse publiée dans SCU_CORE_MSG_1)
#define STREAM_MAGIC 0x34524550u   // "PER4"
typedef struct {
    uint16_t x1, y1, x2, y2;       // pixels, image 160x120
    uint16_t score_pct;            // 0..100
    uint16_t id;                   // numéro de piste (0 pour une détection brute)
} stream_box_t;                    // 12 octets
typedef struct {
    uint32_t magic;
    uint32_t frame;
    uint32_t infer_us;
    uint16_t n_det, n_trk;
    uint32_t count_in, count_out;
    int16_t  line[4];              // x0 y0 x1 y1, x0 = -1 : pas de ligne
    stream_box_t det[PP_MAX_DET];  // détections brutes du modèle
    stream_box_t trk[TRK_MAX_TRACKS]; // personnes suivies (confirmées)
    uint32_t img_addr;             // copie SRAM de l'image analysée (ordre mémoire NNPA)
    uint16_t fps_x10, cam_fps_x10; // cadences mesurées : analysée, capteur (0 : inconnue)
    uint16_t clk_mhz, vdd_mv;      // réglages du cœur, pour l'estimation de consommation
    uint32_t flags;                // bit 0 : LOW_POWER
    uint32_t wait_us, infer_avg_us, fetch_us, post_us;  // moyennes sur STATS_EVERY_N_FRAMES images
    uint32_t size_err;             // images de mauvaise taille depuis le démarrage
} stream_frame_t;                  // 332 octets = 83 mots
static_assert(sizeof(stream_frame_t) == 332, "stream_frame_t doit faire 332 octets (stream_persons.py)");
static volatile stream_frame_t stream_frame;
#if STREAMING
// Le PC lit cette copie à son rythme pendant que la puce analyse les images suivantes.
// Règle : le firmware n'écrit ici (et dans stream_frame) que si SCU_CORE_MSG_0 vaut
// MSG_WAITING_FOR_DL ; il passe ensuite la main avec MSG_READY_FOR_DL, sans attendre.
#define IMG_WORDS (IMAGE_WIDTH * IMAGE_HEIGHT / 4)
static volatile uint32_t stream_img[IMG_WORDS];   // volatile : tout est écrit avant MSG_READY_FOR_DL
#endif
static trk_state_t trk;
static struct { uint32_t fps_x10, wait_us, infer_us, fetch_us, post_us; } stats;  // dernier bilan

static uint8_t out_lin[PP_OUT_SIZE];
static pp_det_t dets[PP_MAX_DET];
static pp_cfg_t pp_cfg = { PP_OUT_SCALE, PP_OUT_ZERO, 0, PP_CONF_THRESHOLD, PP_NMS_IOU, 0.85f,
                           PP_CENTER_OFFSET_PX };


/////////////////////////////////////////////////////////////////////////////////////////////////////
//  IRQ
/////////////////////////////////////////////////////////////////////////////////////////////////////
// Compteur de cycles du cœur (CSR mcycle). Remis en marche au démarrage.
static inline uint32_t cycles_now(void) {
  uint32_t v;
  asm volatile("csrr %0, 0xB00" : "=r"(v));
  return v;
}
static inline uint32_t cycles_to_us(uint32_t c) { return c / HFCLK_FREQUENCY_MHZ; }

#define VIDEO_CLK_MASK (SCU_CAMIF_CLK_EN_MASK | SCU_ISP_CLK_EN_MASK)
static inline void video_clk_on(void)  { colibrySCU->regmap->scu_periph_clk_en.word |= VIDEO_CLK_MASK; }
static inline void video_clk_off(void) { colibrySCU->regmap->scu_periph_clk_en.word &= ~VIDEO_CLK_MASK; }

static volatile uint32_t c_image_loaded = 0;   // date (cycles) de la dernière image complète
static volatile uint32_t n_size_err = 0;       // images signalées de mauvaise taille par le NNPA

irq_handler_t dma_irq_handler(void) {
#if STREAMING
  if (DMA_reg->dma_int_status.word & (1 << SPIS_DMA_CHANNEL)) {
    DMA_reg->dma_int_clear.word = (1 << SPIS_DMA_CHANNEL);
    spis_burst_finalize();
  }
#endif
}

irq_handler_t i2cm_irq_handler(void) {
}

irq_handler_t nnpa_irq_handler(void) {
  if (NNPA_reg->nnpa_int_status.fields.evt_data_loaded) {
    colibrySCU->delay_us(10);      // laisser l'ISP finir sa fin d'image avant de couper son horloge
    video_clk_off();               // rien ne doit écraser cette image avant la fin de son analyse
    c_image_loaded = cycles_now();
    if (NNPA_reg->nnpa_int_status.word & EVT_ISP_SIZE_ERR_MASK) n_size_err++;
    image_received = 1;
    NNPA_reg->nnpa_int_clear.word = EVT_DATA_LOADED_MASK | EVT_ISP_SIZE_ERR_MASK;
  }
  else if (NNPA_reg->nnpa_int_status.fields.evt_exec_end) {
    nnpa_inference_done = 1;
    NNPA_reg->nnpa_int_clear.word = EVT_EXEC_END_MASK;
  }
}


/////////////////////////////////////////////////////////////////////////////////////////////////////
//  Outils
/////////////////////////////////////////////////////////////////////////////////////////////////////
static inline void idle_wait(uint8_t low_power_mode) {
#if LOW_POWER
  colibryBoard.enter_low_power(low_power_mode);
#else
  (void)low_power_mode;
  colibrySCU->delay_us(10);        // attente active : horloges et UART intactes
#endif
}

// Registres NNPA lus par adresse (PS v1.0 §11.4), comme dans le test statique validé
#define NNPA_RD(off) (*(volatile uint32_t *)((uintptr_t)NNPA_reg + (off)))
#define REG_RD_IFMAP_INFO 0x60
#define REG_RD_IFMAP_SIZE 0x64
#define REG_RD_OFMAP_INFO 0x68
#define REG_RD_OFMAP_SIZE 0x6C

static void print_nnpa_status(const char *where) {
  printf("!! %s : NNPA_INT_STATUS=0x%08lX NNPA_STATUS=0x%08lX\n", where,
         (unsigned long)NNPA_reg->nnpa_int_status.word, (unsigned long)NNPA_reg->nnpa_status.word);
  printf_flush();
}

static void print_fmap(const char *name, uint32_t info, uint32_t size) {
  printf("%s : %lu x %lu x %lu, flattened=%lu, pack=%lu\n", name,
         (unsigned long)((size & 0x3FF) + 1), (unsigned long)(((size >> 10) & 0x3FF) + 1),
         (unsigned long)(((size >> 20) & 0xFFF) + 1),
         (unsigned long)(info & 1), (unsigned long)((info >> 4) & 7));
}

// Section courte où le CPU a la main sur la mémoire du NNPA : sortie du modèle et, si le PC
// en attend une, copie de l'image. La caméra repart juste après.
static bool fetch_nnpa_results(void) {
  bool to_pc = false;
  NNPA_reg->nnpa_control.fields.cpu_mem_access = 1;
  volatile uint8_t *raw = (volatile uint8_t *)(NNPA_NBYTE_PER_MEM_WORD *
                           NNPA_reg->ofmap_start_maddr.word + NNPAMEM_BASE_ADDR);
  // Sortie 20x15x5 non « flattened » (rangement en damier, cf. exemple 41) -> tampon NCHW
  pp_gather_output(raw, 0, 0, PP_GRID_W, PP_GRID_H, PP_NB_CH, out_lin);
#if STREAMING
  if (colibrySCU->regmap->scu_core_msg_0.word == MSG_WAITING_FOR_DL) {
    volatile uint32_t *src = (volatile uint32_t *)(NNPA_NBYTE_PER_MEM_WORD *
                              NNPA_reg->input_start_maddr.word + NNPAMEM_BASE_ADDR);
    for (int i = 0; i < IMG_WORDS; i++) stream_img[i] = src[i];
    to_pc = true;
  }
#endif
  NNPA_reg->nnpa_control.fields.cpu_mem_access = 0;
  return to_pc;
}

static void postprocess(uint32_t frame, uint32_t infer_us, bool to_pc) {
  int n = pp_decode(out_lin, &pp_cfg, dets);

  trk_update(&trk, dets, n);
  int n_high = 0;
  for (int i = 0; i < n; i++) n_high += dets[i].score >= TRK_SCORE_HIGH;
  const trk_track_t *vis[TRK_MAX_TRACKS];
  int nv = trk_visible(&trk, vis);

  if (nv > 0) USER_LED_ON(); else USER_LED_OFF();

  if (to_pc) {
    stream_frame.frame = frame;
    stream_frame.infer_us = infer_us;
    for (int i = 0; i < n; i++) {
      stream_frame.det[i].x1 = (uint16_t)dets[i].x;
      stream_frame.det[i].y1 = (uint16_t)dets[i].y;
      stream_frame.det[i].x2 = (uint16_t)(dets[i].x + dets[i].w);
      stream_frame.det[i].y2 = (uint16_t)(dets[i].y + dets[i].h);
      stream_frame.det[i].score_pct = (uint16_t)(dets[i].score * 100.0f + 0.5f);
      stream_frame.det[i].id = 0;
    }
    for (int i = 0; i < nv; i++) {
      stream_frame.trk[i].x1 = (uint16_t)vis[i]->x1;
      stream_frame.trk[i].y1 = (uint16_t)vis[i]->y1;
      stream_frame.trk[i].x2 = (uint16_t)vis[i]->x2;
      stream_frame.trk[i].y2 = (uint16_t)vis[i]->y2;
      stream_frame.trk[i].score_pct = vis[i]->score_pct;
      stream_frame.trk[i].id = vis[i]->id;
    }
    stream_frame.n_det = (uint16_t)n;
    stream_frame.n_trk = (uint16_t)nv;
    stream_frame.count_in = trk.count_in;
    stream_frame.count_out = trk.count_out;
    stream_frame.fps_x10 = (uint16_t)stats.fps_x10;
    stream_frame.wait_us = stats.wait_us;
    stream_frame.infer_avg_us = stats.infer_us;
    stream_frame.fetch_us = stats.fetch_us;
    stream_frame.post_us = stats.post_us;
    stream_frame.size_err = n_size_err;
    colibrySCU->regmap->scu_core_msg_0.word = MSG_READY_FOR_DL;   // le PC lit, on continue
  }

  // UART : une image sur N, plus chaque changement (arrivée, départ, passage de ligne)
  static int last_nv = 0;
  static uint32_t last_count = 0;
  uint32_t count = trk.count_in + trk.count_out;
  bool changed = (nv != last_nv) || (count != last_count);
  last_nv = nv;
  last_count = count;
  if (changed || (frame % PRINT_EVERY_N_FRAMES) == 0) {
    printf("img %lu | %lu us | brut %d+%d | suivi %d | entrees %lu sorties %lu |", (unsigned long)frame,
           (unsigned long)infer_us, n_high, n - n_high, nv, (unsigned long)trk.count_in, (unsigned long)trk.count_out);
    for (int i = 0; i < nv; i++)
      printf(" #%u[x=%d y=%d w=%d h=%d %u%%]", (unsigned)vis[i]->id, (int)vis[i]->x1, (int)vis[i]->y1,
             (int)(vis[i]->x2 - vis[i]->x1), (int)(vis[i]->y2 - vis[i]->y1), (unsigned)vis[i]->score_pct);
    printf("\n");
    printf_flush();
  }
}


// Compte les fronts montants de la broche de début d'image pendant 2 s (après 1 s de stabilisation).
static uint32_t measure_camera_fps_x10(void) {
  uint32_t n = 0, c_first = 0, c_last = 0;
  colibrySCU->delay_ms(1000);
  CAMERA_API_CALL(colibryBoard.camera_model, clearFrameStartIrq());
  uint32_t c_begin = cycles_now();
  int prev = 1;
  while (cycles_to_us(cycles_now() - c_begin) < 2000000) {
    int v = colibryPORT->dio_in_val_get(camera_img_start_dio) != 0;
    if (v && !prev) {
      c_last = cycles_now();
      if (n++ == 0) c_first = c_last;
      CAMERA_API_CALL(colibryBoard.camera_model, clearFrameStartIrq());
    }
    prev = v;
  }
  uint32_t dt_us = cycles_to_us(c_last - c_first);
  return (n >= 3 && dt_us) ? (uint32_t)((uint64_t)(n - 1) * 10000000ULL / dt_us) : 0;
}

/////////////////////////////////////////////////////////////////////////////////////////////////////
//  Programme principal
/////////////////////////////////////////////////////////////////////////////////////////////////////
int main() {
  COLIBRY_DRIVERS_INIT();

  uint32_t nb_sram_buffers_used;
  board_init_cfg_t board_init_cfg;

  board_init_cfg.vdd_setting = CHIP_VDD_VOLTAGE;
  board_init_cfg.hfclk_freq_mhz = HFCLK_FREQUENCY_MHZ;
  board_init_cfg.apb_clk_fdiv = APB_CLK_DIV;
  board_init_cfg.nnpa_clk_fdiv = 1;
  board_init_cfg.spis_enable = STREAMING;
  board_init_cfg.spim_rf_enable = 0;
  board_init_cfg.spim_acc_enable = 0;
  board_init_cfg.spis_dma_channel = SPIS_DMA_CHANNEL;
  board_init_cfg.spim0_csn_margin = 100;
  board_init_cfg.spim1_csn_margin = 100;
  colibryBoard.global_init(board_init_cfg);

  colibrySCU->regmap->scu_core_msg_0.word = MSG_NO_STREAMING;
  stream_frame.magic = STREAM_MAGIC;
  trk_line_t line = { COUNT_LINE_X0, COUNT_LINE_Y0, COUNT_LINE_X1, COUNT_LINE_Y1 };
  if (!COUNT_LINE_ENABLE) line.x0 = line.x1 = -1;
  trk_init(&trk, line);
  stream_frame.line[0] = line.x0; stream_frame.line[1] = line.y0;
  stream_frame.line[2] = line.x1; stream_frame.line[3] = line.y1;
#if STREAMING
  stream_frame.img_addr = (uint32_t)(uintptr_t)stream_img;
  stream_frame.clk_mhz = HFCLK_FREQUENCY_MHZ;
  stream_frame.vdd_mv = (uint16_t)(CHIP_VDD_VOLTAGE * 1000 + 0.5);
  stream_frame.flags = LOW_POWER ? 1 : 0;
#endif

  printf("\n=== Detecteur de personnes v2 E-004 : camera temps reel + suivi ===\n");
  printf_flush();

  // Bitstream : flash 0x20000 -> mémoire NNPA
  colibryBoard.copy_bitstream_to_mem(BITSTREAM_FLASH_ADDR, NNPAMEM_BASE_ADDR);
  if (colibryBoard.check_nnpa_bitstream()) {
    printf("ERREUR bitstream : refaire make nnpa bitstream=model_E004.nnpa\n");
    printf_flush();
    exit(1);
  }
  colibryBoard.nnpa_allocate_buffers();

  print_fmap("Entree attendue par le modele", NNPA_RD(REG_RD_IFMAP_INFO), NNPA_RD(REG_RD_IFMAP_SIZE));
  print_fmap("Sortie du modele             ", NNPA_RD(REG_RD_OFMAP_INFO), NNPA_RD(REG_RD_OFMAP_SIZE));
  printf_flush();

  // Économies d'énergie de l'exemple 41 (JTAG laissé actif pour le debug)
  colibryPORT->regmap->port_lfxo_cfg.word = LFXO_MODE_OFF;
  colibryBoard.spim0_tx_buff[0] = APP_SPI_LFCLK_DIS_OPCODE;
  colibryBoard.spim0_exchange(1, SPIM_RF_CSN_INDEX);
  colibryBoard.spim0_tx_buff[0] = APP_SPI_RF_BRIDGE_OPCODE;
  colibryPORT->dio_cfg_in_pu(SPIM_ACC_CSN_DIO);
  colibryBoard.extflash_power_disable();
  colibryBoard.sensors_power_disable();
  colibryBoard.configure_lowpower_io();

  colibrySCU->regmap->scu_periph_clk_en.word = SCU_APB_CLK_EN_MASK | SCU_DMA_CLK_EN_MASK |
      SCU_UART_CLK_EN_MASK | SCU_CAMIF_CLK_EN_MASK | SCU_ISP_CLK_EN_MASK | SCU_NNPA_CLK_EN_MASK |
      SCU_PORT_CLK_EN_MASK | SCU_SPIM0_CLK_EN_MASK | SCU_SPIM1_CLK_EN_MASK
#if STREAMING
      | SCU_SPIS_CLK_EN_MASK
#endif
      ;
  nb_sram_buffers_used = ((uint32_t)&__sram_user_start - 0x10000000) / sram_buffers_size + 1;
  colibrySCU->regmap->sram_cuts_pd_ctrl.word = (uint32_t)~((1 << nb_sram_buffers_used) - 1);

  ENABLE_USER_LED_DIO();
  USER_LED_ON();
  colibrySCU->delay_ms(200);
  USER_LED_OFF();

  // Caméra : le capteur sort directement du 160x120 niveaux de gris, ISP transparent
  colibryBoard.camera_init(IMAGE_WIDTH, IMAGE_HEIGHT, CAMERA_ONCHIP_MCLK, APP_VIDEO_FPS);
  CAMERA_API_CALL(colibryBoard.camera_model, setImageFlip(CAM_VFLIP, CAM_HFLIP));
  uint8_t video_fps = APP_VIDEO_FPS;
  if (colibryBoard.camera_model == EIS316 && video_fps > EIS316_MAX_FPS) {
    video_fps = EIS316_MAX_FPS;
    printf("EIS316 : cadence limitee a %d img/s par son pilote\n", EIS316_MAX_FPS);
  }

  NNPA_reg->nnpa_int_clear.word = 0xFF;
  NNPA_reg->nnpa_int_en.word = EVT_EXEC_END_MASK | EVT_DATA_LOADED_MASK;
  if (colibryBoard.camera_model == EIS316 || colibryBoard.camera_model == PAG7920LT)
    camera_img_start_dio = CAM_PDWN_IRQ_DIO;
  else
    camera_img_start_dio = CAM_VSYNC_DIO;
  colibryPORT->dio_cfg_in_pd(camera_img_start_dio);

#if STREAMING
  colibrySCU->regmap->scu_core_msg_1.word = (uint32_t)(uintptr_t)&stream_frame;
#endif

  printf("Camera prete, %d img/s demandees. Streaming %s.\n", video_fps,
         STREAMING ? "actif (stream_persons.py)" : "inactif");
  printf_flush();

  asm volatile("csrc 0x320, %0" : : "r"(1));   // mcountinhibit : lancer mcycle
  NNPA_reg->nnpa_control.fields.cpu_mem_access = 0;

  // Cadence réelle du capteur : on compte ses débuts d'image, sans rien envoyer au NNPA
  video_clk_off();
  colibryBoard.startVideoMode(video_fps);
  uint32_t cam_fps_x10 = measure_camera_fps_x10();
  stream_frame.cam_fps_x10 = (uint16_t)cam_fps_x10;
  if (cam_fps_x10)
    printf("Cadence mesuree du capteur : %lu.%lu img/s\n",
           (unsigned long)(cam_fps_x10 / 10), (unsigned long)(cam_fps_x10 % 10));
  else
    printf("Cadence du capteur non mesurable sur sa broche de synchro\n");
  printf_flush();

  uint32_t frame = 0, t;
  uint32_t n_stats = 0, sum_wait = 0, sum_infer = 0, sum_fetch = 0, sum_post = 0;

  image_received = 0;
  video_clk_on();
  uint32_t c_video_on = cycles_now(), c_stats = c_video_on;

  while (1) {
    // 1. Image suivante. Elle a pu arriver pendant le décodage et l'UART de la précédente.
#if LOW_POWER
    colibryPORT->dio_int_clear(camera_img_start_dio);
    colibryPORT->dio_int_rise_en_set(camera_img_start_dio);
    while (!image_received && colibryPORT->dio_in_val_get(camera_img_start_dio) == 0)
      idle_wait(LOW_POWER_CLOCK_OFF_MODE);
    colibryPORT->dio_int_rise_en_clear(camera_img_start_dio);
    CAMERA_API_CALL(colibryBoard.camera_model, clearFrameStartIrq());
#endif
    t = 0;
    while (image_received == 0) {
      idle_wait(LOW_POWER_CLOCK_SLOW_MODE);
      if (++t == TIMEOUT_IMAGE_MS * 100)
        print_nnpa_status("aucune image complete dans le NNPA (camera arretee ou EVT_ISP_SIZE_ERR ?)");
    }
    image_received = 0;            // l'IRQ a déjà coupé CAMIF et ISP
    uint32_t us_wait = cycles_to_us(c_image_loaded - c_video_on);

    // 2. Inférence
    uint32_t c0 = cycles_now();
    NNPA_reg->nnpa_trig_control.word = RUN_START_MASK;
    t = 0;
    while (nnpa_inference_done == 0) {
      idle_wait(LOW_POWER_INFERENCE_MODE);
      if (++t == TIMEOUT_INFERENCE_MS * 100) print_nnpa_status("inference jamais terminee");
    }
    nnpa_inference_done = 0;
    uint32_t c1 = cycles_now();
    uint32_t infer_us = cycles_to_us(c1 - c0);

    // 3. Récupérer les résultats, puis relancer la caméra tout de suite
    bool to_pc = fetch_nnpa_results();
    video_clk_on();
    c_video_on = cycles_now();

    // 4. Décodage, suivi, UART : en parallèle de la réception de l'image suivante
    postprocess(++frame, infer_us, to_pc);
#if STREAMING && LOW_POWER
    // Les veilles ralentissent l'horloge : laisser le PC finir sa lecture avant
    while (colibrySCU->regmap->scu_core_msg_0.word == MSG_READY_FOR_DL) { }
#endif

    // 5. Bilan : cadence réelle et où passe le temps
    sum_wait += us_wait;
    sum_infer += infer_us;
    sum_fetch += cycles_to_us(c_video_on - c1);
    sum_post += cycles_to_us(cycles_now() - c_video_on);
    if (++n_stats >= STATS_EVERY_N_FRAMES) {
      uint32_t c = cycles_now();
      uint32_t dt_us = cycles_to_us(c - c_stats);
      uint32_t fps10 = dt_us ? (uint32_t)((uint64_t)n_stats * 10000000ULL / dt_us) : 0;
      stats = { fps10, sum_wait / n_stats, sum_infer / n_stats, sum_fetch / n_stats, sum_post / n_stats };
      printf("== cadence %lu.%lu img/s (capteur %lu.%lu) | attente image %lu us | inference %lu us | "
             "copie %lu us | decodage+UART %lu us | err taille %lu\n",
             (unsigned long)(fps10 / 10), (unsigned long)(fps10 % 10),
             (unsigned long)(cam_fps_x10 / 10), (unsigned long)(cam_fps_x10 % 10),
             (unsigned long)(sum_wait / n_stats), (unsigned long)(sum_infer / n_stats),
             (unsigned long)(sum_fetch / n_stats), (unsigned long)(sum_post / n_stats),
             (unsigned long)n_size_err);
      c_stats = c;
      n_stats = sum_wait = sum_infer = sum_fetch = sum_post = 0;
    }
  }
  return 0;
}
