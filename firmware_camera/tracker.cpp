/*
 * Suivi des personnes d'une image à l'autre + comptage (voir tracker.h).
 * Entiers sauf l'IoU : le RISC-V n'a pas d'unité flottante, et tout reste petit
 * (au plus 12 détections x 10 pistes par image).
 */
#include "tracker.h"

static int32_t orient(int32_t ax, int32_t ay, int32_t bx, int32_t by, int32_t px, int32_t py)
{
    return (bx - ax) * (py - ay) - (by - ay) * (px - ax);
}

/* Décalage prédit de la piste pour l'image courante : vitesse x (images écoulées) */
static void predicted_shift(const trk_track_t *t, int32_t *dx, int32_t *dy)
{
    int32_t k = (int32_t)t->lost + 1;
    *dx = (t->vx16 * k) / 16;
    *dy = (t->vy16 * k) / 16;
}

static float iou_shifted(const trk_track_t *t, int32_t dx, int32_t dy,
                         int16_t x1, int16_t y1, int16_t x2, int16_t y2)
{
    int32_t tx1 = t->x1 + dx, ty1 = t->y1 + dy, tx2 = t->x2 + dx, ty2 = t->y2 + dy;
    int32_t ix1 = tx1 > x1 ? tx1 : x1, iy1 = ty1 > y1 ? ty1 : y1;
    int32_t ix2 = tx2 < x2 ? tx2 : x2, iy2 = ty2 < y2 ? ty2 : y2;
    if (ix2 <= ix1 || iy2 <= iy1) return 0.0f;
    int32_t inter = (ix2 - ix1) * (iy2 - iy1);
    int32_t a = (int32_t)(t->x2 - t->x1) * (t->y2 - t->y1);
    int32_t b = (int32_t)(x2 - x1) * (y2 - y1);
    int32_t u = a + b - inter;
    return u > 0 ? (float)inter / (float)u : 0.0f;
}

/* Recouvrement avec la piste : le meilleur entre sa position prédite et sa dernière position
 * (la prédiction aide aux croisements, la dernière position protège des vitesses bruitées). */
static float iou_box(const trk_track_t *t, int16_t x1, int16_t y1, int16_t x2, int16_t y2)
{
    int32_t dx, dy;
    predicted_shift(t, &dx, &dy);
    float a = iou_shifted(t, dx, dy, x1, y1, x2, y2);
    float b = iou_shifted(t, 0, 0, x1, y1, x2, y2);
    return a > b ? a : b;
}

/* Garde la boîte dans l'image 160x120 (la prédiction de mouvement peut la pousser dehors) */
static void clamp_box(trk_track_t *t)
{
    if (t->x1 < 0) t->x1 = 0;
    if (t->y1 < 0) t->y1 = 0;
    if (t->x2 > PP_IMG_W) t->x2 = PP_IMG_W;
    if (t->y2 > PP_IMG_H) t->y2 = PP_IMG_H;
    if (t->x1 > PP_IMG_W - 1) t->x1 = PP_IMG_W - 1;
    if (t->y1 > PP_IMG_H - 1) t->y1 = PP_IMG_H - 1;
    if (t->x2 <= t->x1) t->x2 = (int16_t)(t->x1 + 1);
    if (t->y2 <= t->y1) t->y2 = (int16_t)(t->y1 + 1);
}

void trk_init(trk_state_t *s, trk_line_t line)
{
    s->n_tracks = 0;
    s->next_id = 1;
    s->count_in = s->count_out = 0;
    s->line = line;
}

static void check_line(trk_state_t *s, trk_track_t *t)
{
    int16_t cx = (int16_t)((t->x1 + t->x2) / 2), cy = (int16_t)((t->y1 + t->y2) / 2);
    if (s->line.x0 >= 0 && t->confirmed && !t->counted) {
        int32_t s0 = orient(s->line.x0, s->line.y0, s->line.x1, s->line.y1, t->prev_cx, t->prev_cy);
        int32_t s1 = orient(s->line.x0, s->line.y0, s->line.x1, s->line.y1, cx, cy);
        if (s0 > 0 && s1 <= 0)      { s->count_in++;  t->counted = 1; }   /* gauche -> droite */
        else if (s0 < 0 && s1 >= 0) { s->count_out++; t->counted = 1; }   /* droite -> gauche */
    }
    t->prev_cx = cx;
    t->prev_cy = cy;
}

void trk_update(trk_state_t *s, const pp_det_t *dets, int n_dets)
{
    int16_t bx1[PP_MAX_DET], by1[PP_MAX_DET], bx2[PP_MAX_DET], by2[PP_MAX_DET];
    int8_t det_track[PP_MAX_DET];
    uint8_t high[PP_MAX_DET];
    uint8_t track_used[TRK_MAX_TRACKS] = {0};

    if (n_dets > PP_MAX_DET) n_dets = PP_MAX_DET;
    for (int d = 0; d < n_dets; d++) {
        bx1[d] = (int16_t)dets[d].x;            by1[d] = (int16_t)dets[d].y;
        bx2[d] = (int16_t)(dets[d].x + dets[d].w); by2[d] = (int16_t)(dets[d].y + dets[d].h);
        det_track[d] = -1;
        high[d] = dets[d].score >= TRK_SCORE_HIGH;
    }

    /* Les détections nettes choisissent leur piste en premier ; les faibles ne font ensuite que
     * prolonger une piste restée libre, par recouvrement uniquement. */
    for (int level = 1; level >= 0; level--) {
    /* Passe 1 : couples (détection, piste) par IoU décroissante, glouton global */
    for (;;) {
        float best = TRK_MIN_IOU;
        int bd = -1, bt = -1;
        for (int d = 0; d < n_dets; d++) {
            if (det_track[d] >= 0 || high[d] != level) continue;
            for (int t = 0; t < s->n_tracks; t++) {
                if (track_used[t]) continue;
                float v = iou_box(&s->tracks[t], bx1[d], by1[d], bx2[d], by2[d]);
                if (v > best) { best = v; bd = d; bt = t; }
            }
        }
        if (bd < 0) break;
        det_track[bd] = (int8_t)bt;
        track_used[bt] = 1;
    }
    /* Passe 2 : le reste des détections nettes par distance des centres */
    while (level) {
        int32_t best = (int32_t)TRK_MAX_DIST_PX * TRK_MAX_DIST_PX;
        int bd = -1, bt = -1;
        for (int d = 0; d < n_dets; d++) {
            if (det_track[d] >= 0 || high[d] != level) continue;
            int32_t dcx = (bx1[d] + bx2[d]) / 2, dcy = (by1[d] + by2[d]) / 2;
            for (int t = 0; t < s->n_tracks; t++) {
                if (track_used[t]) continue;
                const trk_track_t *tr = &s->tracks[t];
                int32_t px, py;
                predicted_shift(tr, &px, &py);
                int32_t tcx = (tr->x1 + tr->x2) / 2, tcy = (tr->y1 + tr->y2) / 2;
                int32_t dx = dcx - (tcx + px), dy = dcy - (tcy + py);
                int32_t ex = dcx - tcx, ey = dcy - tcy;
                int32_t d2 = dx * dx + dy * dy, e2 = ex * ex + ey * ey;
                if (e2 < d2) d2 = e2;
                if (d2 < best) { best = d2; bd = d; bt = t; }
            }
        }
        if (bd < 0) break;
        det_track[bd] = (int8_t)bt;
        track_used[bt] = 1;
    }

    }

    /* Mise à jour des pistes associées */
    for (int d = 0; d < n_dets; d++) {
        if (det_track[d] < 0) continue;
        trk_track_t *t = &s->tracks[det_track[d]];
        int32_t k = (int32_t)t->lost + 1;                     /* images depuis la dernière mise à jour */
        int32_t ocx = (t->x1 + t->x2) / 2, ocy = (t->y1 + t->y2) / 2;
        int32_t ncx = (bx1[d] + bx2[d]) / 2, ncy = (by1[d] + by2[d]) / 2;
        int32_t mvx = ((ncx - ocx) * 16) / k, mvy = ((ncy - ocy) * 16) / k;  /* vitesse mesurée */
        const int32_t vmax = TRK_MAX_SPEED_PX * 16;
        mvx = mvx > vmax ? vmax : (mvx < -vmax ? -vmax : mvx);
        mvy = mvy > vmax ? vmax : (mvy < -vmax ? -vmax : mvy);
        if (t->hits <= 1 && !t->confirmed) { t->vx16 = (int16_t)(mvx / 2); t->vy16 = (int16_t)(mvy / 2); }
        else { t->vx16 = (int16_t)((3 * t->vx16 + mvx) / 4); t->vy16 = (int16_t)((3 * t->vy16 + mvy) / 4); }
#if TRK_SMOOTH
        {   /* moyenne entre la position prédite et la détection */
            int32_t px = (t->vx16 * k) / 16 / 2, py = (t->vy16 * k) / 16 / 2;
            t->x1 = (int16_t)((t->x1 + bx1[d] + 1) / 2 + px); t->y1 = (int16_t)((t->y1 + by1[d] + 1) / 2 + py);
            t->x2 = (int16_t)((t->x2 + bx2[d] + 1) / 2 + px); t->y2 = (int16_t)((t->y2 + by2[d] + 1) / 2 + py);
        }
#else
        t->x1 = bx1[d]; t->y1 = by1[d]; t->x2 = bx2[d]; t->y2 = by2[d];
#endif
        clamp_box(t);
        t->score_pct = (uint8_t)(dets[d].score * 100.0f + 0.5f);
        if (high[d] && t->hits < 255) t->hits++;
        t->lost = 0;
        if (t->hits >= TRK_CONFIRM_HITS) t->confirmed = 1;
        check_line(s, t);
    }

    /* Pistes non associées : perdues une image de plus ; une candidate disparaît plus vite */
    for (int t = 0; t < s->n_tracks;) {
        trk_track_t *tr = &s->tracks[t];
        int remove = 0;
        if (!track_used[t]) {
            tr->lost++;
            remove = tr->lost > (tr->confirmed ? TRK_MAX_LOST : TRK_CAND_LOST);
        }
        if (remove) {
            s->tracks[t] = s->tracks[s->n_tracks - 1];
            /* la piste déplacée a été traitée à cet index : recopier son état d'association */
            track_used[t] = track_used[s->n_tracks - 1];
            s->n_tracks--;
        } else {
            t++;
        }
    }

    /* Nouvelles détections -> nouvelles pistes candidates */
    for (int d = 0; d < n_dets; d++) {
        if (det_track[d] >= 0 || !high[d] || s->n_tracks >= TRK_MAX_TRACKS) continue;
        trk_track_t *t = &s->tracks[s->n_tracks++];
        t->id = s->next_id++;
        t->x1 = bx1[d]; t->y1 = by1[d]; t->x2 = bx2[d]; t->y2 = by2[d];
        clamp_box(t);
        t->score_pct = (uint8_t)(dets[d].score * 100.0f + 0.5f);
        t->hits = 1;
        t->lost = 0;
        t->confirmed = (TRK_CONFIRM_HITS <= 1);
        t->counted = 0;
        t->prev_cx = (int16_t)((t->x1 + t->x2) / 2);
        t->prev_cy = (int16_t)((t->y1 + t->y2) / 2);
        t->vx16 = t->vy16 = 0;
    }
}

int trk_visible(const trk_state_t *s, const trk_track_t *out[TRK_MAX_TRACKS])
{
    int n = 0;
    for (int t = 0; t < s->n_tracks; t++)
        if (s->tracks[t].confirmed && s->tracks[t].lost <= TRK_SHOW_LOST)
            out[n++] = &s->tracks[t];
    return n;
}
