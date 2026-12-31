"""
Le NNPA (compilateur ColibryNPU) ne fait pas le padding des convolutions à stride 2 comme ONNX.
ONNX : pads [1,1,1,1] (1 pixel de chaque côté). NNPA : rien en haut/à gauche, 1 pixel en bas/à droite
(convention TensorFlow « SAME »). Mesuré sur la carte (E-004, 1500 sorties) : corrélation 0,919 avec
le modèle ONNX tel quel, 0,9993 avec les pads [0,0,1,1] sur les convs à stride 2.

Le firmware caméra compense en décalant les boîtes de +7 px (1+2+4 px).
Ce script mesure ce que ça coûte en AP50 (sans et avec cette correction) et écrit la bonne référence pour compare_nnpa_output.py :

    EXP_ID=E-004 ARCH=v2 python src/eval_nnpa_padding.py
    EXP_ID=E-004 ARCH=v2 SPLIT=test python src/eval_nnpa_padding.py

Sorties : results/<EXP_ID>/nnpa_padding.json
          results/<EXP_ID>/platform_reference_nnpa.npz  (REF=platform_reference_nnpa.npz pour compare_nnpa_output.py)
Aucune dépendance Aidge : onnx + onnxruntime + numpy + opencv.
"""
import json
import os

import numpy as np
import onnx
import onnxruntime as ort

from config import EXP_ID, EXP_MODEL_DIR, EXP_RESULTS_DIR, ARCH, PROJECT_ROOT
from dataset import load_dataset_list, build_batch_arrays
from det_metrics import full_metrics, format_metrics
from utils import decode_predictions

SPLIT = os.environ.get("SPLIT", "val")
NNPA_PADS_S2 = [0, 0, 1, 1]      # ONNX : [haut, gauche, bas, droite]


def with_nnpa_padding(path):
    """Copie du modèle où chaque conv à stride 2 a le padding du NNPA."""
    m = onnx.load(str(path))
    changed = []
    for n in m.graph.node:
        if n.op_type != "Conv":
            continue
        at = {a.name: a for a in n.attribute}
        if "pads" in at and "strides" in at and list(at["strides"].ints) == [2, 2]:
            if list(at["pads"].ints) != NNPA_PADS_S2:
                del at["pads"].ints[:]
                at["pads"].ints.extend(NNPA_PADS_S2)
                changed.append(n.name)
    return m, changed


def session(model):
    so = ort.SessionOptions()
    so.log_severity_level = 3
    data = model.SerializeToString() if isinstance(model, onnx.ModelProto) else str(model)
    return ort.InferenceSession(data, so, providers=["CPUExecutionProvider"])


def predict(sess, imgs):
    return sess.run(None, {sess.get_inputs()[0].name: imgs})[0].astype(np.float32)


def shift(dets_img, off):
    """Décale les boîtes de +off px (correction du firmware : PP_CENTER_OFFSET_PX), rognées à l'image."""
    out = []
    for x, y, w, h, sc in dets_img:
        x1, y1 = min(160.0, x + off), min(120.0, y + off)
        x2, y2 = min(160.0, x + w + off), min(120.0, y + h + off)
        out.append([x1, y1, x2 - x1, y2 - y1, sc])
    return out


def evaluate(sess, samples, offset=0.0):
    dets = []
    for smp in samples:
        imgs, _ = build_batch_arrays([smp], is_train=False)
        d = decode_predictions(predict(sess, imgs), confidence_threshold=0.05, max_detections=30)
        dets += [shift(di, offset) for di in d] if offset else d
    m = full_metrics(dets, samples)
    return {k: int(v) if isinstance(v, (int, np.integer)) else float(v) for k, v in m.items()}


def main():
    plat = EXP_MODEL_DIR / "colibry_platform"
    models = {"fp32": plat / f"{ARCH}_fp32_b1.onnx", "qdq": plat / f"{ARCH}_int8_qdq.onnx"}
    for p in models.values():
        if not p.is_file():
            raise SystemExit(f"{p} absent : lancez d'abord quantize_onnx_qdq.py pour {EXP_ID}")

    samples = load_dataset_list(SPLIT, keep_neg_ratio=1.0)
    print(f"[{EXP_ID}] {SPLIT} : {len(samples)} images")
    res = {"exp_id": EXP_ID, "split": SPLIT, "nnpa_pads_stride2": NNPA_PADS_S2, "metrics": {}}
    sessions = {}
    for name, path in models.items():
        nnpa_model, changed = with_nnpa_padding(path)
        sessions[name] = (session(path), session(nnpa_model))
        for variant, sess in zip(("onnx", "nnpa"), sessions[name]):
            m = evaluate(sess, samples)
            res["metrics"][f"{name}_{variant}"] = m
            print(format_metrics(SPLIT, m).replace(f"{SPLIT} ", f"{name} pads {variant:<4} ", 1))
        res["convs_modifiees"] = changed
    m = evaluate(sessions["qdq"][1], samples, offset=7.0)
    res["metrics"]["qdq_nnpa_offset7"] = m
    print(format_metrics(SPLIT, m).replace(f"{SPLIT} ", "qdq pads nnpa +7 px (= firmware caméra) ", 1))
    drop = res["metrics"]["qdq_onnx"]["ap"] - res["metrics"]["qdq_nnpa"]["ap"]
    res["ap50_drop_qdq_onnx_to_nnpa"] = drop
    print(f"\nPerte AP50 due au padding NNPA (QDQ) : {drop:+.3f}"
          f"{'  -> réentraîner avec ce padding' if drop > 0.02 else '  -> négligeable'}")
    drop7 = res["metrics"]["qdq_onnx"]["ap"] - res["metrics"]["qdq_nnpa_offset7"]["ap"]
    res["ap50_drop_qdq_onnx_to_nnpa_offset7"] = drop7
    print(f"Perte AP50 restante avec la correction +7 px du firmware : {drop7:+.3f}")

    # Référence pour la carte : même image que platform_reference.npz, modèle QDQ au padding NNPA
    ref_path = EXP_RESULTS_DIR / "platform_reference.npz"
    if ref_path.is_file():
        ref = dict(np.load(ref_path))
        ref["output_aidge"] = predict(sessions["qdq"][1], ref["input_float"].astype(np.float32))
        np.savez(EXP_RESULTS_DIR / "platform_reference_nnpa.npz", **ref)
        print(f"-> {(EXP_RESULTS_DIR / 'platform_reference_nnpa.npz').relative_to(PROJECT_ROOT)}")

    with open(EXP_RESULTS_DIR / "nnpa_padding.json", "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    print(f"-> {(EXP_RESULTS_DIR / 'nnpa_padding.json').relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
