/*
 * Suivi des personnes d'une image à l'autre + comptage des passages d'une ligne.
 * Inspiré du suivi de examples/41_bike_counter_light (association IoU puis distance).
 *
 * Une détection crée une piste « candidate ». Elle devient « confirmée » après
 * TRK_CONFIRM_HITS détections nettes, avec au plus TRK_CAND_LOST images ratées de suite. Seules les pistes confirmées sont affichées,
 * comptées et allument la LED : une fausse détection isolée ne sort jamais.
 * Une piste confirmée survit TRK_MAX_LOST images sans détection (le modèle peut rater
 * une image) ; elle reste affichée pendant les TRK_SHOW_LOST premières.
 * L'association se fait sur la position PRÉDITE (vitesse constante) : deux personnes qui
 * se croisent gardent leur identité, ce qui évite de rater ou de doubler un comptage.
 */
#ifndef TRACKER_H
#define TRACKER_H

#include <stdint.h>
#include "postprocess.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ---- Réglages (valeurs par défaut, modifiables avant l'#include ou ici) ---- */
#ifndef TRK_MAX_TRACKS
#define TRK_MAX_TRACKS     10
#endif
#ifndef TRK_CONFIRM_HITS
#define TRK_CONFIRM_HITS   5     /* détections nettes pour confirmer une personne (~250 ms à 20 img/s) */
#endif
#ifndef TRK_CAND_LOST
#define TRK_CAND_LOST      2     /* trous tolérés de suite pendant la confirmation */
#endif
#ifndef TRK_SCORE_HIGH
#define TRK_SCORE_HIGH     0.50f /* détection nette : peut créer et confirmer une piste. En dessous
                                    (jusqu'à PP_CONF_THRESHOLD) : prolonge seulement une piste */
#endif
#ifndef TRK_MAX_LOST
#define TRK_MAX_LOST       10    /* images sans détection avant d'oublier une personne confirmée */
#endif
#ifndef TRK_SHOW_LOST
#define TRK_SHOW_LOST      4     /* images pendant lesquelles on affiche encore la dernière boîte */
#endif
#ifndef TRK_MIN_IOU
#define TRK_MIN_IOU        0.10f /* association par recouvrement d'abord... */
#endif
#ifndef TRK_MAX_DIST_PX
#define TRK_MAX_DIST_PX    30    /* ...puis par distance des centres (pixels, image 160x120) */
#endif
#ifndef TRK_MAX_SPEED_PX
#define TRK_MAX_SPEED_PX   8     /* vitesse plafonnée (px par image) pour la prédiction */
#endif
#ifndef TRK_SMOOTH
#define TRK_SMOOTH         1     /* 1 : boîte = moyenne de l'ancienne et de la nouvelle (moins de tremblement) */
#endif

typedef struct {
    uint16_t id;
    int16_t  x1, y1, x2, y2;     /* boîte lissée, pixels */
    uint8_t  score_pct;          /* confiance de la dernière détection associée */
    uint8_t  hits;               /* détections nettes associées (plafonné à 255) */
    uint8_t  lost;               /* images consécutives sans détection */
    uint8_t  confirmed;
    uint8_t  counted;            /* déjà compté au passage de la ligne */
    int16_t  prev_cx, prev_cy;   /* centre à l'image précédente, pour le passage de ligne */
    int16_t  vx16, vy16;         /* vitesse du centre en 1/16 px par image (lissée) */
} trk_track_t;

typedef struct {
    int16_t x0, y0, x1, y1;      /* ligne de comptage ; x0=x1=-1 : pas de comptage */
} trk_line_t;

typedef struct {
    trk_track_t tracks[TRK_MAX_TRACKS];
    uint8_t  n_tracks;
    uint16_t next_id;
    uint32_t count_in;           /* passages de gauche à droite en regardant de p0 vers p1 ;
                                    ligne verticale (80,0)->(80,120) : de x<80 vers x>80 */
    uint32_t count_out;          /* passages dans l'autre sens */
    trk_line_t line;
} trk_state_t;

void trk_init(trk_state_t *s, trk_line_t line);

/* Met à jour les pistes avec les détections de l'image. */
void trk_update(trk_state_t *s, const pp_det_t *dets, int n_dets);

/* Pistes à afficher (confirmées et récemment vues). Retourne leur nombre. */
int trk_visible(const trk_state_t *s, const trk_track_t *out[TRK_MAX_TRACKS]);

#ifdef __cplusplus
}
#endif
#endif
