"""Tests sans Aidge (NumPy) : python -m pytest tests -q"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from arch_specs import ARCHS, spec_stats                     # noqa: E402
from config import GRID_H, GRID_W, STRIDE                     # noqa: E402
from det_targets import make_targets, compute_loss_and_grad  # noqa: E402
from utils import decode_predictions                          # noqa: E402


def _iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def test_v2_spec_matches_trained_onnx():
    # 245 189 paramètres, 78,2 MMAC, RF 111 px : valeurs lues dans person_detector_aidge_v2_fp32.onnx
    s = spec_stats(ARCHS["v2"])
    assert s["params"] == 245189 and s["rf_px"] == 111 and round(s["macs"] / 1e6, 1) == 78.2


@pytest.mark.parametrize("arch", list(ARCHS))
def test_all_archs_output_stride8_and_fit_memory(arch):
    s = spec_stats(ARCHS[arch])
    assert s["out_shape"] == (5, GRID_H, GRID_W)
    assert s["params"] + s["peak_act_bytes"] < 640 * 1024


def test_targets_regress_exact_box():
    box = [40.0, 20.0, 76.0, 100.0]
    t = make_targets([box], [])
    ys, xs = np.where(t[5] > 0.5)
    assert len(ys) >= 1
    for y, x in zip(ys, xs):
        cx, cy = (x + 0.5) * STRIDE, (y + 0.5) * STRIDE
        rec = [cx - t[0, y, x] * STRIDE, cy - t[1, y, x] * STRIDE, cx + t[2, y, x] * STRIDE, cy + t[3, y, x] * STRIDE]
        assert np.allclose(rec, box, atol=1e-4)


def test_ignore_region_zeroes_conf_weight():
    t = make_targets([], [[0, 0, 40, 40]])
    assert t[6, 0, 0] == 0.0 and t[6, -1, -1] == 1.0


def test_decode_roundtrip_perfect_prediction():
    boxes = [[20.0, 10.0, 50.0, 90.0], [100.0, 30.0, 130.0, 110.0]]
    t = make_targets(boxes, [])
    raw = np.zeros((1, 5, GRID_H, GRID_W), np.float32)
    raw[0, :4] = t[:4]
    raw[0, 4] = np.where(t[4] > 0, 8.0 * t[4] - 4.0, -10.0)   # logit élevé au centre des personnes
    dets = decode_predictions(raw, confidence_threshold=0.5)[0]
    assert len(dets) == 2
    for d in dets:
        db = [d[0], d[1], d[0] + d[2], d[1] + d[3]]
        assert max(_iou(db, g) for g in boxes) > 0.95


def test_decode_infers_stride_from_grid():
    # sortie stride 4 (30x40, ancien v1) : un même offset doit donner une boîte 2x plus petite
    raw4 = np.full((1, 5, 30, 40), -10.0, np.float32); raw4[0, :4, 10, 10] = 5.0; raw4[0, 4, 10, 10] = 5.0
    raw8 = np.full((1, 5, 15, 20), -10.0, np.float32); raw8[0, :4, 5, 5] = 5.0; raw8[0, 4, 5, 5] = 5.0
    w4 = decode_predictions(raw4)[0][0][2]
    w8 = decode_predictions(raw8)[0][0][2]
    assert w4 == pytest.approx(40.0) and w8 == pytest.approx(80.0)


def test_loss_gradient_matches_finite_differences():
    rng = np.random.default_rng(0)
    tgt = np.stack([make_targets([[30, 15, 62, 95]], [[120, 0, 160, 30]]),
                    make_targets([[90, 40, 120, 115], [10, 5, 30, 50]], [])])
    pred = rng.normal(0, 1, (2, 5, GRID_H, GRID_W))
    pred[:, :4] = np.abs(pred[:, :4]) * 3 + 0.2          # distances > 1e-2 (hors du point anguleux)
    pred[:, :4] += rng.choice([-0.05, 0.05], pred[:, :4].shape)  # éloigne des égalités pred == cible
    _, _, _, g = compute_loss_and_grad(pred, tgt, clip=None)
    pos_cells = np.argwhere(tgt[:, 5] > 0.5)
    checks = [(b, k, y, x) for b, y, x in pos_cells[:6] for k in range(5)]
    checks += [(0, 4, 0, 0), (1, 4, 7, 3), (0, 4, 14, 19)]   # négatifs et zone ignorée
    h = 1e-5
    for b, k, y, x in checks:
        p1, p2 = pred.copy(), pred.copy()
        p1[b, k, y, x] += h; p2[b, k, y, x] -= h
        num = (compute_loss_and_grad(p1, tgt, clip=None)[0] - compute_loss_and_grad(p2, tgt, clip=None)[0]) / (2 * h)
        assert g[b, k, y, x] == pytest.approx(num, rel=1e-3, abs=1e-6), (b, k, y, x)


def test_dataset_loader_and_batch(tmp_path, monkeypatch):
    import cv2
    import dataset
    for split in ("train", "val"):
        (tmp_path / "images" / split).mkdir(parents=True)
        (tmp_path / "labels" / split).mkdir(parents=True)
    for i in range(6):
        cv2.imwrite(str(tmp_path / "images" / "train" / f"{i}.png"), np.full((120, 160), 100, np.uint8))
    # 3 images avec une personne (dont 1 trop petite -> ignorée), 3 négatives
    (tmp_path / "labels" / "train" / "0.txt").write_text("0 0.5 0.5 0.2 0.6\n")
    (tmp_path / "labels" / "train" / "1.txt").write_text("0 0.3 0.5 0.25 0.7\n0 0.9 0.1 0.02 0.05\n")
    (tmp_path / "labels" / "train" / "2.txt").write_text("0 0.5 0.5 0.03 0.05\n")
    monkeypatch.setattr(dataset, "DATA_DIR", tmp_path)
    samples = dataset.load_dataset_list("train", keep_neg_ratio=1.0)
    pos = [s for s in samples if s[1]]
    assert len(pos) == 2 and len(samples) == 4          # 2 positives + 2 négatives gardées (ratio 1)
    assert sum(len(s[2]) for s in samples) == 2         # 2 boîtes trop petites -> ignorées
    imgs, tgts = dataset.build_batch_arrays(samples, is_train=True)
    assert imgs.shape == (4, 1, 120, 160) and tgts.shape == (4, 7, GRID_H, GRID_W)
    assert imgs.min() >= -1.0 and imgs.max() <= 1.0


def _conv_full(x, w, s, p):
    """Conv2D naïve NCHW : x [Ci,H,W], w [Co,Ci,k,k]."""
    xp = np.pad(x, ((0, 0), (p, p), (p, p)))
    k = w.shape[2]
    ho, wo = (x.shape[1] + 2 * p - k) // s + 1, (x.shape[2] + 2 * p - k) // s + 1
    patches = np.stack([xp[:, i * s:i * s + k, j * s:j * s + k] for i in range(ho) for j in range(wo)])
    return np.einsum("nckl,ockl->on", patches, w).reshape(w.shape[0], ho, wo)


def _conv_dw(x, w, s, p):
    """Depthwise naïve : w [C,1,k,k]."""
    return np.stack([_conv_full(x[c:c + 1], w[c:c + 1], s, p)[0] for c in range(x.shape[0])])


def test_masked_full_conv_equals_depthwise_forward_and_grad():
    """Justifie le contournement 'DW masquée' de model_aidge.py (forward ET gradient des poids)."""
    rng = np.random.default_rng(1)
    c, k, s, p = 4, 5, 2, 2
    x = rng.normal(size=(c, 12, 14))
    w_dw = rng.normal(size=(c, 1, k, k))
    w_full = np.zeros((c, c, k, k)); w_full[np.arange(c), np.arange(c)] = w_dw[:, 0]
    assert np.allclose(_conv_full(x, w_full, s, p), _conv_dw(x, w_dw, s, p))
    g_out = rng.normal(size=_conv_dw(x, w_dw, s, p).shape)   # dL/dsortie quelconque, L = <g_out, y>
    h = 1e-6
    for (i, a, b) in [(0, 0, 0), (2, 3, 1), (3, 4, 4)]:
        wd1, wd2 = w_dw.copy(), w_dw.copy(); wd1[i, 0, a, b] += h; wd2[i, 0, a, b] -= h
        wf1, wf2 = w_full.copy(), w_full.copy(); wf1[i, i, a, b] += h; wf2[i, i, a, b] -= h
        g_dw = ((_conv_dw(x, wd1, s, p) - _conv_dw(x, wd2, s, p)) * g_out).sum() / (2 * h)
        g_full = ((_conv_full(x, wf1, s, p) - _conv_full(x, wf2, s, p)) * g_out).sum() / (2 * h)
        assert g_full == pytest.approx(g_dw, rel=1e-6)


def test_eval_legacy_unchanged_and_ignore_regions():
    from utils import evaluate_detections
    gts = [[[10, 10, 20, 50]]]
    dets = [[[10, 10, 20, 50, 0.9], [100, 20, 6, 10, 0.8], [60, 60, 20, 40, 0.7]]]   # TP, sur petite personne, FP
    ign = [[[99, 19, 8, 12]]]
    old = evaluate_detections(dets, gts)
    new = evaluate_detections(dets, gts, ign_all=ign)
    assert old["precision"] == pytest.approx(1 / 3)             # ancien calcul : 2 faux positifs
    assert new["precision"] == pytest.approx(1 / 2)             # la détection sur la zone ignorée ne compte plus
    assert old["recall"] == new["recall"] == 1.0
    assert new["best_f1"] == pytest.approx(1.0) and new["best_f1_thr"] == pytest.approx(0.9)


def test_eval_size_buckets():
    from utils import evaluate_detections
    gts = [[[10, 10, 10, 20], [50, 10, 30, 80]]]               # une personne de 20 px, une de 80 px
    dets = [[[50, 10, 30, 80, 0.9]]]                           # seule la grande est détectée
    small = evaluate_detections(dets, gts, ign_all=[[]], h_range=(0, 30))
    large = evaluate_detections(dets, gts, ign_all=[[]], h_range=(60, 1e9))
    assert small["n_gt"] == 1 and small["ap"] == 0.0           # la détection de 80 px n'est pas un FP "small"
    assert large["n_gt"] == 1 and large["ap"] == pytest.approx(1.0)


def test_loader_crowd_class_is_ignored(tmp_path, monkeypatch):
    import cv2
    import dataset
    (tmp_path / "images" / "val").mkdir(parents=True)
    (tmp_path / "labels" / "val").mkdir(parents=True)
    cv2.imwrite(str(tmp_path / "images" / "val" / "a.png"), np.zeros((120, 160), np.uint8))
    (tmp_path / "labels" / "val" / "a.txt").write_text("0 0.5 0.5 0.2 0.6\n1 0.2 0.3 0.3 0.4\n0 0.9 0.1 0.02 0.05\n")
    monkeypatch.setattr(dataset, "DATA_DIR", tmp_path)
    (_, boxes, ign), = dataset.load_dataset_list("val")
    assert len(boxes) == 1 and len(ign) == 2                   # foule + trop petite -> ignorées


def test_leakage_check(tmp_path, monkeypatch):
    import cv2
    import dataset
    for split, names in (("train", ["a", "b"]), ("val", ["c"]), ("test", ["d"])):
        (tmp_path / "images" / split).mkdir(parents=True)
        for n in names:
            cv2.imwrite(str(tmp_path / "images" / split / f"{n}.png"), np.zeros((4, 4), np.uint8))
    monkeypatch.setattr(dataset, "DATA_DIR", tmp_path)
    dataset.check_no_leakage(["train"])                                   # propre : pas d'erreur
    cv2.imwrite(str(tmp_path / "images" / "test" / "a.png"), np.zeros((4, 4), np.uint8))
    with pytest.raises(SystemExit, match="train & test : 1"):
        dataset.check_no_leakage(["train"])
