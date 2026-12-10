"""
Compare la sortie du NNPA (log UART du firmware) à la sortie Aidge de référence, pour la MÊME image.
Aucune dépendance Aidge.

    EXP_ID=E-001 python src/compare_nnpa_output.py uart.log

Pré-requis :
  - results/<EXP_ID>/export_reference.npz, écrit par quantize_export_colibry.py ;
  - un log UART contenant une ligne "Outputs: v0 v1 ... v1499" avec les 1500 valeurs uint8
    (main.cpp modifié pour tout imprimer, cf. src/README.md).

Ce que le script NE suppose PAS :
  - l'ordre des valeurs : NCHW (canal par canal) et NHWC (pixel par pixel) sont essayés tous les deux ;
  - l'échelle de sortie : on ajuste aidge ≈ scale * (nnpa - zero) par moindres carrés.
Ce que le script produit :
  - la qualité de l'ajustement (R², erreur max) -> le NNPA calcule-t-il la même chose qu'Aidge ?
  - scale / zero à utiliser dans le post-traitement C du RISC-V ;
  - les détections décodées des deux côtés et leur concordance.
"""
import json
import os
import re
import sys
from pathlib import Path

import numpy as np

from config import EXP_ID, EXP_RESULTS_DIR, GRID_H, GRID_W, PROJECT_ROOT
from utils import decode_predictions

N_OUT = 5 * GRID_H * GRID_W


def parse_uart(path):
    """Dernière ligne 'Outputs:' complète (N_OUT entiers) du log."""
    lines = [l for l in Path(path).read_text(errors="replace").splitlines() if "Outputs:" in l]
    for line in reversed(lines):
        vals = [int(v) for v in re.findall(r"-?\d+", line.split("Outputs:", 1)[1])]
        if len(vals) >= N_OUT:
            return np.array(vals[:N_OUT], dtype=np.float64)
    found = max((len(re.findall(r"-?\d+", l.split("Outputs:", 1)[1])) for l in lines), default=0)
    raise ValueError(f"aucune ligne 'Outputs:' avec {N_OUT} valeurs (max trouvé : {found}). "
                     f"main.cpp n'imprime peut-être que les 10 premières valeurs.")


def to_nchw(flat, layout):
    if layout == "NCHW":
        return flat.reshape(1, 5, GRID_H, GRID_W)
    return flat.reshape(1, GRID_H, GRID_W, 5).transpose(0, 3, 1, 2)


def fit(nnpa, ref):
    """ref ≈ a * nnpa + b ; renvoie scale=a, zero=-b/a, R², erreur max absolue."""
    A = np.stack([nnpa.ravel(), np.ones(nnpa.size)], axis=1)
    (a, b), *_ = np.linalg.lstsq(A, ref.ravel(), rcond=None)
    pred = a * nnpa + b
    ss_res = float(((ref - pred) ** 2).sum())
    ss_tot = float(((ref - ref.mean()) ** 2).sum()) + 1e-12
    return {"scale": float(a), "zero": float(-b / a) if a != 0 else float("nan"),
            "r2": 1.0 - ss_res / ss_tot, "max_abs_err": float(np.abs(ref - pred).max()),
            "mean_abs_err": float(np.abs(ref - pred).mean())}, pred


def iou(a, b):
    ax2, ay2, bx2, by2 = a[0] + a[2], a[1] + a[3], b[0] + b[2], b[1] + b[3]
    iw = max(0.0, min(ax2, bx2) - max(a[0], b[0]))
    ih = max(0.0, min(ay2, by2) - max(a[1], b[1]))
    inter = iw * ih
    return inter / (a[2] * a[3] + b[2] * b[3] - inter + 1e-9)


def check_firmware_input(ref):
    """L'image compilée dans le firmware doit être exactement celle de la référence Aidge."""
    hdr = PROJECT_ROOT / "models" / EXP_ID / "colibry_export" / "data" / "_0__NNPA_0_input_0.h"
    if not hdr.is_file() or "input_int8" not in ref.files:
        print(f"(contrôle de l'image embarquée impossible : {hdr.name} introuvable)")
        return
    body = hdr.read_text()
    body = body[body.index("{") + 1:body.rindex("}")]
    vals = np.array([int(v) for v in re.findall(r"-?\d+", body)], dtype=np.int64)
    exp = ref["input_int8"].astype(np.int64).ravel()
    if vals.size != exp.size or not np.array_equal(vals, exp):
        raise SystemExit("L'image du firmware (data/_0__NNPA_0_input_0.h) ne correspond pas à "
                         "export_reference.npz : ré-exportez, recompilez et reprogrammez avant de comparer.")
    print("Image embarquée dans le firmware = image de référence : OK")


def main(log_path):
    # export_reference.npz (export Aidge local) ou platform_reference.npz (REF=platform_reference.npz)
    ref_file = EXP_RESULTS_DIR / os.environ.get("REF", "export_reference.npz")
    if not ref_file.is_file():
        raise SystemExit(f"{ref_file.relative_to(PROJECT_ROOT)} absent : relancez d'abord\n"
                         f"  EXP_ID={EXP_ID} ARCH=<arch> python src/quantize_export_colibry.py\n"
                         f"puis recompilez et reprogrammez le firmware de models/{EXP_ID}/colibry_export "
                         f"(l'image embarquée doit être celle de la référence).")
    ref = np.load(ref_file)
    check_firmware_input(ref)
    out_ref = ref["output_aidge"].astype(np.float64)                     # [1,5,GH,GW]
    raw = parse_uart(log_path)

    best = None
    for layout in ("NCHW", "NHWC"):
        nnpa = to_nchw(raw, layout)
        stats, pred = fit(nnpa, out_ref)
        print(f"ordre {layout} : R²={stats['r2']:.4f}  erreur max={stats['max_abs_err']:.3f}  "
              f"scale={stats['scale']:.5f}  zero={stats['zero']:.1f}")
        if best is None or stats["r2"] > best[1]["r2"]:
            best = (layout, stats, pred)
    layout, stats, nnpa_deq = best

    thr = 0.35
    d_ref = decode_predictions(out_ref.astype(np.float32), confidence_threshold=thr)[0]
    d_npu = decode_predictions(nnpa_deq.astype(np.float32), confidence_threshold=thr)[0]
    matched = sum(1 for d in d_ref if any(iou(d, e) > 0.8 and abs(d[4] - e[4]) < 0.1 for e in d_npu))

    ok = stats["r2"] > 0.995 and matched == len(d_ref) and len(d_npu) == len(d_ref)
    print(f"\nOrdre retenu : {layout}")
    print(f"Détections Aidge : {len(d_ref)} | NNPA : {len(d_npu)} | concordantes (IoU>0,8) : {matched}")
    print(f"Post-traitement RISC-V : valeur = {stats['scale']:.6f} * (u8 - {stats['zero']:.2f})")
    print("VERDICT :", "NNPA conforme à Aidge" if ok else "ÉCART à analyser (voir valeurs ci-dessus)")

    res = {"exp_id": EXP_ID, "uart_log": str(log_path), "layout": layout, "fit": stats,
           "detections_aidge": [list(map(float, d)) for d in d_ref],
           "detections_nnpa": [list(map(float, d)) for d in d_npu], "matched": matched, "ok": ok,
           "status": "mesuré sur carte (sortie NNPA) vs simulé (Aidge CPU)"}
    dest = EXP_RESULTS_DIR / "nnpa_vs_aidge.json"
    with open(dest, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    print(f"-> {dest.relative_to(PROJECT_ROOT)}")
    return ok


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage : EXP_ID=E-001 python src/compare_nnpa_output.py uart.log")
    sys.exit(0 if main(sys.argv[1]) else 1)
