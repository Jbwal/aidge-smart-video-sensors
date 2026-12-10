"""
Évaluation d'un ONNX exporté (le fichier même qui partira en quantification), sur val et/ou test.

    EXP_ID=E-001 ARCH=v2 python src/eval_onnx.py            # val + test -> results/E-001/eval_onnx.json
    python src/eval_onnx.py chemin/vers/modele.onnx test    # n'importe quel ONNX, un split

Chargement identique à evaluate_fp32.py (chemin déjà validé sur votre machine) :
load_onnx -> remove_flatten -> expand_metaops -> forward_dims -> compile("cpu", float32).
"""
import json
import sys
from pathlib import Path

import numpy as np
import aidge_core
import aidge_backend_cpu  # noqa: F401
import aidge_onnx

from config import IMAGE_HEIGHT, IMAGE_WIDTH, ONNX_BEST_PATH, EXP_RESULTS_DIR, EXP_ID, PROJECT_ROOT
from dataset import load_dataset_list, build_batch_arrays
from det_targets import compute_loss_and_grad
from utils import decode_predictions
from det_metrics import full_metrics, format_metrics, EVAL_CONF_THR

EVAL_NEG_RATIO = 1.0     # toutes les images sans personne (précision honnête)
EVAL_BATCH = 16


def evaluate_graph(scheduler, output_node, samples, batch_size, box_weight=2.0, conf_thr=EVAL_CONF_THR,
                   to_tensor=None):
    """
    Perte + AP50 / précision / rappel sur TOUTES les images (dernier batch complété puis tronqué).
    to_tensor : images normalisées [-1,1] float32 -> Tensor d'entrée (ex. quantification int8 pour la PTQ).
    """
    losses, dets_all = [], []
    for s in range(0, len(samples), batch_size):
        chunk = samples[s:s + batch_size]
        n = len(chunk)
        padded = chunk + [chunk[-1]] * (batch_size - n)
        imgs_np, tgt_np = build_batch_arrays(padded, is_train=False)
        x = to_tensor(imgs_np) if to_tensor is not None else aidge_core.Tensor(imgs_np)
        scheduler.forward(True, [x])
        pred = np.asarray(output_node.get_operator().get_output(0), dtype=np.float32).copy()[:n]
        loss, _, _, _ = compute_loss_and_grad(pred, tgt_np[:n], box_weight)
        losses.append(loss * n)
        dets_all += decode_predictions(pred, confidence_threshold=0.05, max_detections=30)
    m = full_metrics(dets_all, samples, conf_thr)
    m["loss"] = float(sum(losses) / max(1, len(samples)))
    return {k: (float(v) if isinstance(v, (np.floating, np.integer)) else v) for k, v in m.items()
            if isinstance(v, (int, float, np.floating, np.integer))}


def load_onnx_graph(path, batch_size=EVAL_BATCH):
    model = aidge_onnx.load_onnx(str(path))
    aidge_core.remove_flatten(model)
    aidge_core.expand_metaops(model)
    dims = [[batch_size, 1, IMAGE_HEIGHT, IMAGE_WIDTH]]
    model.forward_dims(dims=dims, allow_data_dependency=True)
    model.compile("cpu", aidge_core.dtype.float32, dims=dims)
    return model, aidge_core.SequentialScheduler(model), model.get_ordered_outputs()[0][0]


def evaluate_onnx(path, split, batch_size=EVAL_BATCH):
    samples = load_dataset_list(split, keep_neg_ratio=EVAL_NEG_RATIO)
    _, scheduler, out_node = load_onnx_graph(path, batch_size)
    return evaluate_graph(scheduler, out_node, samples, batch_size)


if __name__ == "__main__":
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else ONNX_BEST_PATH
    splits = [sys.argv[2]] if len(sys.argv) > 2 else ["val", "test"]
    aidge_core.Log.set_console_level(aidge_core.Level.Notice)
    out = {"onnx": str(path), "eval_neg_ratio": EVAL_NEG_RATIO, "conf_thr": EVAL_CONF_THR}
    for split in splits:
        m = evaluate_onnx(path, split)
        out[split] = m
        print(format_metrics(split, m))
    if len(sys.argv) <= 1:
        EXP_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        dest = EXP_RESULTS_DIR / "eval_onnx.json"
        with open(dest, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2, ensure_ascii=False)
        print(f"-> {dest.relative_to(PROJECT_ROOT)} ({EXP_ID})")
