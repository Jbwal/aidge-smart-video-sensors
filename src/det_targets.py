"""
Cibles d'entraînement et perte du détecteur (NumPy pur, testable sans Aidge).

Sortie du réseau : [B, 5, GRID_H, GRID_W] = [l, t, r, b, logit] ; l..b en unités de stride.
"""
import numpy as np

from config import STRIDE, GRID_H, GRID_W

GX = (np.arange(GRID_W, dtype=np.float32) + 0.5)[None, :] * STRIDE   # centres de cellules [1, GW]
GY = (np.arange(GRID_H, dtype=np.float32) + 0.5)[:, None] * STRIDE   # [GH, 1]


def sigmoid(x):
    x_clip = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


def make_targets(boxes, ign):
    """
    boxes / ign : listes de [x1, y1, x2, y2] en pixels.
    Canaux : 0..3 = l,t,r,b (unités de stride) | 4 = qualité gaussienne (cible douce) |
             5 = masque des positifs pour la régression | 6 = poids de la perte de confiance (0 = ignoré)
    """
    tgt = np.zeros((7, GRID_H, GRID_W), dtype=np.float32)
    tgt[6] = 1.0
    # grandes boîtes d'abord : en cas de recouvrement, la petite (au premier plan) écrase la grande
    for x1, y1, x2, y2 in sorted(boxes, key=lambda b: -(b[2] - b[0]) * (b[3] - b[1])):
        w, h = x2 - x1, y2 - y1
        xc, yc = (x1 + x2) / 2, (y1 + y2) / 2
        sx = max(w / 6.0, STRIDE * 0.75)
        sy = max(h / 6.0, STRIDE * 0.75)
        g = np.exp(-0.5 * (((GX - xc) / sx) ** 2 + ((GY - yc) / sy) ** 2)).astype(np.float32)
        inside = (GX > x1) & (GX < x2) & (GY > y1) & (GY < y2)
        near = (np.abs(GX - xc) <= max(STRIDE, 0.2 * w)) & (np.abs(GY - yc) <= max(STRIDE, 0.2 * h))
        cgx = min(max(int(xc // STRIDE), 0), GRID_W - 1)   # la cellule du centre est toujours positive
        cgy = min(max(int(yc // STRIDE), 0), GRID_H - 1)
        force = np.zeros((GRID_H, GRID_W), dtype=bool)
        force[cgy, cgx] = True
        pos = (inside & near) | force
        heat_region = inside | force

        tgt[4] = np.where(heat_region, np.maximum(tgt[4], g), tgt[4])
        tgt[0] = np.where(pos, np.maximum(0.25, (GX - x1) / STRIDE), tgt[0])
        tgt[1] = np.where(pos, np.maximum(0.25, (GY - y1) / STRIDE), tgt[1])
        tgt[2] = np.where(pos, np.maximum(0.25, (x2 - GX) / STRIDE), tgt[2])
        tgt[3] = np.where(pos, np.maximum(0.25, (y2 - GY) / STRIDE), tgt[3])
        tgt[5] = np.where(pos, 1.0, tgt[5])
    for x1, y1, x2, y2 in ign:
        inside = (GX > x1) & (GX < x2) & (GY > y1) & (GY < y2)
        tgt[6] = np.where(inside & (tgt[4] == 0.0), 0.0, tgt[6])
    return tgt


def compute_loss_and_grad(pred_np, tgt, box_weight=2.0, clip=5.0):
    """
    Confiance : Quality Focal Loss (beta = 2) sur la cible douce, gradient analytique.
    Boîtes    : -log(IoU) des distances LTRB sur les positifs, pondéré par la qualité.
    Retourne (perte totale, perte conf, perte boîte, dL/dpred) ; dL/dpred a la forme de pred_np.
    `clip=None` désactive l'écrêtage du gradient (utilisé par les tests de gradient).
    """
    eps = 1e-6
    pred = np.nan_to_num(pred_np.astype(np.float64), nan=0.0, posinf=50.0, neginf=-50.0)
    grad = np.zeros_like(pred)

    # ---- confiance (QFL)
    p = sigmoid(np.clip(pred[:, 4], -20.0, 20.0))
    y, pos, cw = tgt[:, 4], tgt[:, 5] > 0.5, tgt[:, 6]
    n_pos = max(1.0, float(pos.sum()))
    d = p - y
    ce = -(y * np.log(p + eps) + (1.0 - y) * np.log(1.0 - p + eps))
    cls_loss = float((ce * d ** 2 * cw).sum() / n_pos)
    grad[:, 4] = d * (d ** 2 + 2.0 * p * (1.0 - p) * ce) * cw / n_pos

    # ---- boîtes (-log IoU)
    wgt = np.where(pos, np.maximum(y, 0.25), 0.0)
    denom = max(1e-6, float(wgt.sum()))
    box_loss = 0.0
    if wgt.sum() > 0:
        l, t, r, b = [np.maximum(pred[:, k], 1e-2) for k in range(4)]
        gl, gt, gr, gb = [tgt[:, k] for k in range(4)]
        wi = np.minimum(l, gl) + np.minimum(r, gr)
        hi = np.minimum(t, gt) + np.minimum(b, gb)
        inter = wi * hi
        union = (l + r) * (t + b) + (gl + gr) * (gt + gb) - inter
        iou = inter / (union + eps)
        box_loss = float((wgt * -np.log(iou + eps)).sum() / denom)

        dI = [hi * (l < gl), wi * (t < gt), hi * (r < gr), wi * (b < gb)]
        dU = [(t + b) - dI[0], (l + r) - dI[1], (t + b) - dI[2], (l + r) - dI[3]]
        for k in range(4):
            g_k = -dI[k] / (inter + eps) + dU[k] / (union + eps)
            if clip is not None:
                g_k = np.clip(g_k, -clip, clip)
            grad[:, k] = box_weight * wgt / denom * g_k

    total = cls_loss + box_weight * box_loss
    if clip is not None:
        grad = np.clip(grad, -clip, clip)
    return total, cls_loss, box_loss, grad.astype(np.float32)
