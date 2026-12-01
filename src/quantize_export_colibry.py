"""
PTQ 8 bits + export ColibryNPU d'une expérience entraînée.

    EXP_ID=E-001 ARCH=v2 python src/quantize_export_colibry.py
    EXP_ID=E-001 ARCH=v2 OPTIMIZE_SIGNS=1 python src/quantize_export_colibry.py   # variante à mesurer

Corrige les points de l'audit :
  B2  charge l'ONNX de l'expérience demandée (models/<EXP_ID>/<ARCH>_fp32_best.onnx), plus le v1 en dur ;
  B3  l'export est fait en BATCH 1 (vérifié dans le header généré), plus en batch 16 ;
  B10 l'AP50 FP32 et PTQ est mesurée sur TOUTE la validation, plus seulement à l'œil sur 16 images ;
  B1  décodage avec le stride déduit de la sortie (utils.decode_predictions).
La calibration utilise le split TRAIN : val sert à mesurer, test reste intouché.

Appels Aidge : ceux de votre script d'origine (repris de bikeVision.ipynb), arguments inchangés,
sauf optimize_signs rendu configurable. Activations int8 + entrée int8 (round(x * 127)) : c'est la
configuration de l'exemple ASYGN ; le main.cpp généré convertit l'entrée en uint8 (+128) pour le NNPA.
Le carnet (P1 p.13) parle d'uint8 asymétrique : à confirmer avec ASYGN, ne rien forcer sans mesure.

Sorties :
  models/<EXP_ID>/colibry_export/            copie du dossier d'export (bitstream .nnpa, main.cpp, Makefile...)
  results/<EXP_ID>/quantization.json         AP50 FP32 vs PTQ, écart des sorties, dims exportées, mémoire
  results/<EXP_ID>/ptq_fp32.png, ptq_int8.png  mêmes 8 images, avant / après quantification
"""
import json
import os
import random
import re
import shutil
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import aidge_core
import aidge_backend_cpu  # noqa: F401
import aidge_onnx
import aidge_quantization

try:  # seul l'export en a besoin : sans lui, la PTQ est quand même mesurée
    import aidge_export_colibry
except ModuleNotFoundError:
    aidge_export_colibry = None

from config import (ARCH, EXP_ID, EXP_MODEL_DIR, EXP_RESULTS_DIR, ONNX_BEST_PATH, PROJECT_ROOT,
                    IMAGE_HEIGHT, IMAGE_WIDTH, GRID_H, GRID_W)
from dataset import load_dataset_list, build_batch_arrays
from eval_onnx import evaluate_graph, EVAL_NEG_RATIO, EVAL_CONF_THR
from utils import decode_predictions, plot_batch

BATCH_SIZE = 16
N_CALIB_BATCHES = int(os.environ.get("N_CALIB_BATCHES", 10))     # 160 images de calibration
OPTIMIZE_SIGNS = os.environ.get("OPTIMIZE_SIGNS", "0") == "1"
# SIGMA5 : choisi par ptq_sweep sur E-001 (perte AP50 val -0,003 contre +0,113 avec MAX).
# Les valeurs disponibles dépendent de la version : MAX, MSE, AA, KL, SIGMA3, SIGMA4, SIGMA5 (0.10).
CLIPPING = os.environ.get("CLIPPING", "SIGMA5")
MAX_AP_DROP = 0.02                                                # au-delà : PTQ jugée dégradante
SEED = 42


def to_int8_tensor(imgs_norm):
    """Entrée PTQ : image normalisée [-1, 1] -> int8, comme dans le script d'origine (échelle 127)."""
    q = np.clip(np.round(imgs_norm * 127.0), -128, 127).astype(np.int8)
    t = aidge_core.Tensor(np.ascontiguousarray(q))
    t.to_dtype(aidge_core.dtype.int8)
    return t


def run_forward(model, x_tensor):
    sched = aidge_core.SequentialScheduler(model)
    sched.forward(True, [x_tensor])
    return np.asarray(model.get_ordered_outputs()[0][0].get_operator().get_output(0), dtype=np.float32).copy()


def read_export_header(export_dir):
    """Dimensions déclarées dans dnn/include/layers/*.h (ex. _0__NNPA_0_INPUT_0_IN_BATCH)."""
    dims = {}
    for h in Path(export_dir, "dnn", "include", "layers").glob("*.h"):
        for key, val in re.findall(r"#define\s+\w+?_((?:INPUT|OUTPUT)_\d+_\w+)\s+(\d+)", h.read_text()):
            dims[key] = int(val)
    return dims


def main():
    aidge_core.Log.set_console_level(aidge_core.Level.Notice)
    random.seed(SEED)
    if not ONNX_BEST_PATH.is_file():
        raise FileNotFoundError(f"{ONNX_BEST_PATH} introuvable : vérifiez EXP_ID={EXP_ID} et ARCH={ARCH}")
    EXP_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[{EXP_ID}] {ONNX_BEST_PATH.relative_to(PROJECT_ROOT)} | clipping={CLIPPING} | optimize_signs={OPTIMIZE_SIGNS}")

    # 1. Graphe FP32 (chargement identique à l'original)
    dims = [[BATCH_SIZE, 1, IMAGE_HEIGHT, IMAGE_WIDTH]]
    model = aidge_onnx.load_onnx(str(ONNX_BEST_PATH))
    aidge_core.remove_flatten(model)
    aidge_core.fuse_batchnorm(model)
    aidge_core.expand_metaops(model)
    model.forward_dims(dims=dims, allow_data_dependency=True)
    model.compile("cpu", aidge_core.dtype.float32, dims=dims)

    val_samples = load_dataset_list("val", keep_neg_ratio=EVAL_NEG_RATIO)
    sched_fp32 = aidge_core.SequentialScheduler(model)
    out_fp32 = model.get_ordered_outputs()[0][0]
    m_fp32 = evaluate_graph(sched_fp32, out_fp32, val_samples, BATCH_SIZE)
    print(f"FP32 val : AP50={m_fp32['ap']:.3f} P={m_fp32['precision']:.2f} R={m_fp32['recall']:.2f}")

    # Lot fixe de 16 images de val avec personnes : comparaison des sorties brutes + figures
    probe = [s for s in val_samples if s[1]][:BATCH_SIZE]
    probe_imgs, _ = build_batch_arrays(probe, is_train=False)
    ref_out = run_forward(model, aidge_core.Tensor(probe_imgs))

    # 2. Calibration sur TRAIN (jamais val/test)
    train_samples = load_dataset_list("train", keep_neg_ratio=0.25)
    calib = random.sample(train_samples, BATCH_SIZE * N_CALIB_BATCHES)
    calibration_set = []
    for b in range(N_CALIB_BATCHES):
        imgs, _ = build_batch_arrays(calib[b * BATCH_SIZE:(b + 1) * BATCH_SIZE], is_train=False)
        calibration_set.append(aidge_core.Tensor(imgs))

    # 3. PTQ (arguments du script d'origine)
    ptq = model.clone()
    aidge_quantization.auto_assign_node_precision(
        graphview=ptq,
        act_precision=aidge_core.dtype.int8,
        weight_precision=aidge_core.dtype.int8,
        bias_precision=aidge_core.dtype.int32,
    )
    aidge_quantization.quantize_network(
        network=ptq,
        calibration_set=calibration_set,
        clipping_mode=getattr(aidge_quantization.Clipping, CLIPPING),
        no_quant=False,
        optimize_signs=OPTIMIZE_SIGNS,
        single_shift=False,
        fold_graph=False,
        fake_quantize=False,
        verbose=False,
        dequantize=True,
    )

    # 4. Mesure PTQ sur toute la validation, même décodage, même seuil
    sched_ptq = aidge_core.SequentialScheduler(ptq)
    out_ptq = ptq.get_ordered_outputs()[0][0]
    m_ptq = evaluate_graph(sched_ptq, out_ptq, val_samples, BATCH_SIZE, to_tensor=to_int8_tensor)
    ptq_out = run_forward(ptq, to_int8_tensor(probe_imgs))
    err = np.abs(ptq_out - ref_out)
    out_err = {"max_abs": float(err.max()), "mean_abs": float(err.mean()),
               "rel_to_fp32_std": float(err.mean() / (ref_out.std() + 1e-9)),
               "logit_mean_abs": float(err[:, 4].mean()), "ltrb_mean_abs_stride_units": float(err[:, :4].mean())}
    drop = m_fp32["ap"] - m_ptq["ap"]
    print(f"PTQ  val : AP50={m_ptq['ap']:.3f} P={m_ptq['precision']:.2f} R={m_ptq['recall']:.2f} "
          f"| perte AP50 = {drop:+.3f} | écart moyen des sorties = {out_err['mean_abs']:.3f}")
    if drop > MAX_AP_DROP:
        print(f"ATTENTION : la PTQ fait perdre plus de {MAX_AP_DROP} d'AP50 (vérifier l'échelle d'entrée).")

    # Test : une seule fois, sur le modèle FP32 et le modèle quantifié retenus (jamais pour choisir)
    test_samples = load_dataset_list("test", keep_neg_ratio=EVAL_NEG_RATIO)
    t_fp32 = evaluate_graph(sched_fp32, out_fp32, test_samples, BATCH_SIZE)
    t_ptq = evaluate_graph(sched_ptq, out_ptq, test_samples, BATCH_SIZE, to_tensor=to_int8_tensor)
    print(f"TEST FP32 AP50={t_fp32['ap']:.3f} | TEST PTQ AP50={t_ptq['ap']:.3f} "
          f"P={t_ptq['precision']:.2f} R={t_ptq['recall']:.2f} | perte {t_fp32['ap'] - t_ptq['ap']:+.3f}")

    raw_u8 = [cv2.imread(s[0], cv2.IMREAD_GRAYSCALE) for s in probe[:8]]
    rel = Path(EXP_ID)
    plot_batch(raw_u8, decode_predictions(ref_out[:8], confidence_threshold=EVAL_CONF_THR),
               title=f"{EXP_ID} FP32", save_name=str(rel / "ptq_fp32.png"))
    plot_batch(raw_u8, decode_predictions(ptq_out[:8], confidence_threshold=EVAL_CONF_THR),
               title=f"{EXP_ID} PTQ int8", save_name=str(rel / "ptq_int8.png"))

    # 5. Passage en BATCH 1, fusion @NNPA, export
    one = [[1, 1, IMAGE_HEIGHT, IMAGE_WIDTH]]
    ptq.forward_dims(dims=one, allow_data_dependency=True)
    export_input = to_int8_tensor(probe_imgs[:1])
    out_b1 = run_forward(ptq, export_input)
    if out_b1.shape != (1, 5, GRID_H, GRID_W) or float(np.abs(out_b1 - ptq_out[:1]).max()) > 1e-4:
        raise RuntimeError(f"passage en batch 1 incohérent : {out_b1.shape}, "
                           f"écart {float(np.abs(out_b1 - ptq_out[:1]).max()):.2e}")

    base_record = {
        "exp_id": EXP_ID, "arch": ARCH, "date": datetime.now().isoformat(timespec="seconds"),
        "onnx": str(ONNX_BEST_PATH.relative_to(PROJECT_ROOT)),
        "ptq": {"act": "int8", "weights": "int8", "bias": "int32", "clipping": CLIPPING,
                "optimize_signs": OPTIMIZE_SIGNS, "calib_images": BATCH_SIZE * N_CALIB_BATCHES,
                "calib_split": "train", "input_quant": "round(x_norm * 127) int8"},
        "val_fp32": m_fp32, "val_ptq": m_ptq, "ap50_drop": drop, "output_error_probe16": out_err,
        "test_fp32": t_fp32, "test_ptq": t_ptq,
    }
    if aidge_export_colibry is None:
        base_record["status"] = "PTQ mesurée sur CPU ; export NON fait (aidge_export_colibry absent)"
        with open(EXP_RESULTS_DIR / "quantization.json", "w", encoding="utf-8") as f:
            json.dump(base_record, f, indent=2, ensure_ascii=False)
        print("\nExport sauté : module aidge_export_colibry introuvable dans cet environnement Python.\n"
              "Résultats PTQ écrits dans results/" + EXP_ID + "/quantization.json")
        return

    # Référence pour la validation sur carte (compare_nnpa_output.py) : même entrée que celle embarquée
    # dans le firmware, et la sortie Aidge correspondante (float, déquantifiée), ordre NCHW.
    np.savez(EXP_RESULTS_DIR / "export_reference.npz",
             input_int8=np.clip(np.round(probe_imgs[:1] * 127.0), -128, 127).astype(np.int8),
             output_aidge=out_b1.astype(np.float32), image_path=np.array(probe[0][0]),
             gt_boxes_xyxy=np.array(probe[0][1], dtype=np.float32).reshape(-1, 4))

    aidge_core.fuse_to_metaop(ptq, "@NNPA")
    export_folder = aidge_export_colibry.export(graph=ptq, input_tensors=[export_input], dtype="int8")
    export_folder = Path(export_folder) if export_folder else Path.cwd() / "export_graph_int8_colibry"
    print(f"Export généré : {export_folder}")

    dest = EXP_MODEL_DIR / "colibry_export"
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(export_folder, dest)
    hdr = read_export_header(dest)
    expected = {"INPUT_0_IN_BATCH": 1, "INPUT_0_IN_HEIGHT": IMAGE_HEIGHT, "INPUT_0_IN_WIDTH": IMAGE_WIDTH,
                "OUTPUT_0_OUT_BATCH": 1, "OUTPUT_0_NB_OUTPUTS": 5,
                "OUTPUT_0_OUT_HEIGHT": GRID_H, "OUTPUT_0_OUT_WIDTH": GRID_W}
    bad = {k: (hdr.get(k), v) for k, v in expected.items() if hdr.get(k) != v}
    print("Header exporté :", "OK (batch 1, 15x20)" if not bad else f"INCOHÉRENT {bad}")
    mem_file = dest / "stats" / "memory_info.txt"
    bitstreams = sorted(dest.rglob("*.nnpa"))

    record = {
        **base_record,
        "export_dir": str(dest.relative_to(PROJECT_ROOT)), "export_header": hdr, "header_ok": not bad,
        "bitstream_bytes": {p.name: p.stat().st_size for p in bitstreams},
        "memory_info": mem_file.read_text() if mem_file.is_file() else None,
        "status": "simulé CPU (Aidge) — PAS encore exécuté sur la carte",
    }
    with open(EXP_RESULTS_DIR / "quantization.json", "w", encoding="utf-8") as f:
        json.dump(record, f, indent=2, ensure_ascii=False)
    print(f"Résumé : {(EXP_RESULTS_DIR / 'quantization.json').relative_to(PROJECT_ROOT)}")
    if bad:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
