/*
 * Post-traitement du détecteur de personnes v2 (port C de src/utils.py::decode_predictions).
 *
 * Sortie du réseau : 5 x 15 x 20 = 1500 valeurs uint8 -> [l, t, r, b, logit] par cellule,
 * l..b en unités de stride (8 px), image 160 x 120.
 */
#ifndef POSTPROCESS_H
#define POSTPROCESS_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define PP_IMG_W      160
#define PP_IMG_H      120
#define PP_STRIDE     8
#define PP_GRID_W     (PP_IMG_W / PP_STRIDE)    /* 20 */
#define PP_GRID_H     (PP_IMG_H / PP_STRIDE)    /* 15 */
#define PP_NB_CH      5
#define PP_OUT_SIZE   (PP_NB_CH * PP_GRID_H * PP_GRID_W)   /* 1500 */
#define PP_MAX_DET    12

typedef struct {
    float x, y, w, h;   /* pixels, repère image 160x120 */
    float score;        /* sigmoïde du logit, 0..1 */
} pp_det_t;

typedef struct {
    float scale;        /* valeur = scale * (u8 - zero) */
    float zero;
    int   nhwc;         /* ordre du tampon linéaire : 0 = NCHW, 1 = NHWC */
    float conf_thr;     /* 0.35 comme en Python */
    float nms_iou;      /* 0.50 */
    float nms_iomin;    /* 0.85 */
    float center_offset_px; /* décalage des centres de cellule : 0 = ONNX, 7 = padding du NNPA */
} pp_cfg_t;

/*
 * Copie la sortie depuis la mémoire NNPA vers un tampon linéaire de 1500 octets.
 *   flattened = 1 : copie directe dans l'ordre de la mémoire (ordre à confirmer
 *                   avec compare_nnpa_output.py) -> retourne -1 (« ordre inconnu »)
 *   flattened = 0 : dépliage selon la spec ColibryNPU §11.2.4 (« Direct writing in memory »),
 *                   pack_level = OFMAP_PACK_LEVEL -> tampon en NCHW, retourne 0
 */
int pp_gather_output(const volatile uint8_t *nnpa_mem, int flattened, int pack_level,
                     int width, int height, int depth, uint8_t *dst);

/* Retourne le nombre de détections écrites dans dets (<= PP_MAX_DET). */
int pp_decode(const uint8_t *out, const pp_cfg_t *cfg, pp_det_t dets[PP_MAX_DET]);

#ifdef __cplusplus
}
#endif
#endif
