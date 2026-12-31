/*
 * Post-traitement du détecteur v2, sans libm.
 * pp_decode reproduit utils.py::decode_predictions :
 *   1. déquantification  v = scale * (u8 - zero)
 *   2. candidats : maximum local 3x3 (testé sur les u8) ET sigmoid(logit) >= seuil
 *   3. boîte = centre de cellule (+ center_offset_px) -/+ max(0, ltrb) * stride, rognée à l'image
 *   4. boîtes trop petites rejetées (w < 6 ou h < 10)
 *   5. NMS (IoU > 0,5 ou IoMin > 0,85 supprime), au plus PP_MAX_DET détections
 */
#include "postprocess.h"

#define NCELLS (PP_GRID_H * PP_GRID_W)
#define NNPA_WORD_BYTES 16

static inline float fmaxf_(float a, float b) { return a > b ? a : b; }
static inline float fminf_(float a, float b) { return a < b ? a : b; }
static inline float clampf_(float v, float lo, float hi) { return v < lo ? lo : (v > hi ? hi : v); }

/* exp(x), x dans [-30, 30] : 2^(x*log2 e), polynôme de degré 5 (erreur relative ~1e-6) */
static float exp_approx(float x)
{
    x = clampf_(x, -30.0f, 30.0f);
    float t = x * 1.4426950409f;
    int   i = (int)t;
    if (t < (float)i) i--;
    float f = t - (float)i;
    float p = 1.0f + f * (0.6931472f + f * (0.2402265f + f * (0.0555041f
              + f * (0.0096181f + f * 0.0013334f))));
    union { float f; int32_t i; } u;
    u.i = (int32_t)(i + 127) << 23;
    return p * u.f;
}

static inline float sigmoid_(float x) { return 1.0f / (1.0f + exp_approx(-x)); }

int pp_gather_output(const volatile uint8_t *mem, int flattened, int pack_level,
                     int width, int height, int depth, uint8_t *dst)
{
    const int n = width * height * depth;
    if (flattened) {
        for (int k = 0; k < n; k++) dst[k] = mem[k];
        return -1;
    }
    /* Formule de la spec (§11.2.4), avec mem_row relatif à OFMAP_START_MADDR */
    const int nb_depth_groups = (depth + 7) / 8;
    const int row_incr = ((width + 1) / 2) * nb_depth_groups;
    for (int z = 0; z < depth; z++)
        for (int y = 0; y < height; y++)
            for (int x = 0; x < width; x++) {
                int mem_row = y * row_incr + (x / 2) * nb_depth_groups + (z / 8);
                int mem_col = ((x + y) % 2) * 8 + (z % 8);
                if (pack_level > 0) {
                    int mask = (1 << pack_level) - 1;
                    mem_col += (mem_row & mask) * (8 >> pack_level);
                    mem_row >>= pack_level;
                }
                dst[(z * height + y) * width + x] = mem[mem_row * NNPA_WORD_BYTES + mem_col];
            }
    return 0;
}

static inline float val(const uint8_t *out, const pp_cfg_t *c, int ch, int y, int x)
{
    int idx = c->nhwc ? (y * PP_GRID_W + x) * PP_NB_CH + ch
                      : ch * NCELLS + y * PP_GRID_W + x;
    return c->scale * ((float)out[idx] - c->zero);
}

int pp_decode(const uint8_t *out, const pp_cfg_t *cfg, pp_det_t dets[PP_MAX_DET])
{
    static float bx1[NCELLS], by1[NCELLS], bx2[NCELLS], by2[NCELLS], bs[NCELLS];
    static uint8_t alive[NCELLS];
    /* Plan du score (canal 4) en u8 : la déquantification est croissante (scale > 0), donc le
     * maximum local 3x3 se teste sur les u8 ; les flottants ne servent qu'aux maxima locaux. */
    const uint8_t *score = out;
    int sstride_y, sstride_x;
    if (cfg->nhwc) { score = out + 4; sstride_y = PP_GRID_W * PP_NB_CH; sstride_x = PP_NB_CH; }
    else           { score = out + 4 * NCELLS; sstride_y = PP_GRID_W; sstride_x = 1; }
#define SCORE_AT(yy, xx) score[(yy) * sstride_y + (xx) * sstride_x]

    int n = 0;
    for (int y = 0; y < PP_GRID_H; y++) {
        for (int x = 0; x < PP_GRID_W; x++) {
            uint8_t s0 = SCORE_AT(y, x);
            int is_max = 1;
            for (int dy = -1; dy <= 1 && is_max; dy++)
                for (int dx = -1; dx <= 1; dx++) {
                    int yy = y + dy, xx = x + dx;
                    if ((dy || dx) && yy >= 0 && yy < PP_GRID_H && xx >= 0 && xx < PP_GRID_W
                        && SCORE_AT(yy, xx) > s0) { is_max = 0; break; }
                }
            if (!is_max) continue;

            float p = sigmoid_(cfg->scale * ((float)s0 - cfg->zero));
            if (p < cfg->conf_thr) continue;

            float cx = (x + 0.5f) * PP_STRIDE + cfg->center_offset_px;
            float cy = (y + 0.5f) * PP_STRIDE + cfg->center_offset_px;
            float l = fmaxf_(0.0f, val(out, cfg, 0, y, x)) * PP_STRIDE;
            float t = fmaxf_(0.0f, val(out, cfg, 1, y, x)) * PP_STRIDE;
            float r = fmaxf_(0.0f, val(out, cfg, 2, y, x)) * PP_STRIDE;
            float b = fmaxf_(0.0f, val(out, cfg, 3, y, x)) * PP_STRIDE;
            float x1 = clampf_(cx - l, 0, PP_IMG_W), x2 = clampf_(cx + r, 0, PP_IMG_W);
            float y1 = clampf_(cy - t, 0, PP_IMG_H), y2 = clampf_(cy + b, 0, PP_IMG_H);
            if ((x2 - x1) < 6.0f || (y2 - y1) < 10.0f) continue;

            bx1[n] = x1; by1[n] = y1; bx2[n] = x2; by2[n] = y2; bs[n] = p; alive[n] = 1;
            n++;
        }
    }
#undef SCORE_AT

    int nd = 0;
    while (nd < PP_MAX_DET) {
        int best = -1;
        for (int i = 0; i < n; i++)
            if (alive[i] && (best < 0 || bs[i] > bs[best])) best = i;
        if (best < 0) break;
        alive[best] = 0;
        dets[nd].x = bx1[best]; dets[nd].y = by1[best];
        dets[nd].w = bx2[best] - bx1[best]; dets[nd].h = by2[best] - by1[best];
        dets[nd].score = bs[best];
        nd++;

        float ab = fmaxf_(1.0f, (bx2[best] - bx1[best]) * (by2[best] - by1[best]));
        for (int i = 0; i < n; i++) {
            if (!alive[i]) continue;
            float iw = fmaxf_(0.0f, fminf_(bx2[best], bx2[i]) - fmaxf_(bx1[best], bx1[i]));
            float ih = fmaxf_(0.0f, fminf_(by2[best], by2[i]) - fmaxf_(by1[best], by1[i]));
            float inter = iw * ih;
            float ai = fmaxf_(1.0f, (bx2[i] - bx1[i]) * (by2[i] - by1[i]));
            float iou = inter / fmaxf_(1e-6f, ab + ai - inter);
            float iomin = inter / fmaxf_(1e-6f, fminf_(ab, ai));
            if (iou > cfg->nms_iou || iomin > cfg->nms_iomin) alive[i] = 0;
        }
    }
    return nd;
}
