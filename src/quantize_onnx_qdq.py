"""
Quantification INT8 d'un modèle entraîné (Aidge) en ONNX QDQ et QOperator, pour la plateforme ASYGN
Colibry (formats acceptés : « onnx quantized into INT8 with Post Training Quantization (PTQ) either
QOperator or QDQ »). Aucune dépendance Aidge : onnx + onnxruntime + numpy + opencv.

    EXP_ID=E-004 ARCH=v2 python src/quantize_onnx_qdq.py
    EXP_ID=E-004 ARCH=v2 CALIB=entropy python src/quantize_onnx_qdq.py      # autre calibration

Choix (configurables par variables d'environnement) :
  activations  uint8 asymétrique, per-tensor   (carnet phase 1 p.13 : « uint8 asymétrique per-tensor »)
  poids        int8 symétrique, per-tensor     (WEIGHTS=uint8 pour de l'uint8 asymétrique)
  calibration  Percentile 99,999 %             (MinMax = équivalent du Clipping.MAX d'Aidge, qui faisait
                                                perdre 0,11 d'AP50 sur E-001 ; les modes qui ignorent les
                                                extrêmes rares ramenaient la perte à ~0)
  images       300 images du split TRAIN       (val sert à mesurer, test reste intouché)
  batch        forcé à 1                       (exigence NNPA)

Sorties dans models/<EXP_ID>/colibry_platform/ :
  <arch>_fp32_b1.onnx           le FP32 en batch 1 (référence)
  <arch>_int8_qdq.onnx          À ENVOYER EN PRIORITÉ à la plateforme (mode « Bitstream generation only »)
  <arch>_int8_qoperator.onnx    à essayer si le QDQ est refusé
results/<EXP_ID>/quantization_platform.json, results/<EXP_ID>/platform_reference.npz (essai sur carte)
"""
import json
import os
import random
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import (CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType,
                                      quantize_static)

from config import ARCH, EXP_ID, EXP_MODEL_DIR, EXP_RESULTS_DIR, ONNX_BEST_PATH, PROJECT_ROOT
from dataset import load_dataset_list, build_batch_arrays
from det_metrics import full_metrics, format_metrics
from utils import decode_predictions

CALIB = os.environ.get("CALIB", "percentile").lower()
PERCENTILE = float(os.environ.get("PERCENTILE", 99.999))
N_CALIB = int(os.environ.get("N_CALIB", 300))
WEIGHTS = os.environ.get("WEIGHTS", "int8").lower()
MAX_AP_DROP = 0.02
SEED = 42
CALIB_METHODS = {"percentile": CalibrationMethod.Percentile, "minmax": CalibrationMethod.MinMax,
                 "entropy": CalibrationMethod.Entropy}


# ----------------------------------------------------------------------------- préparation du modèle
def force_batch_one(src, dst):
    """Fixe la dimension batch à 1 sur les entrées/sorties (graphe Conv/ReLU : aucune forme interne figée)."""
    m = onnx.load(str(src))
    ops = {n.op_type for n in m.graph.node}
    if not ops <= {"Conv", "Relu", "Clip", "BatchNormalization", "Add", "MaxPool", "AveragePool",
                   "GlobalAveragePool", "Gemm", "Pad"}:
        print(f"ATTENTION : opérateurs inattendus {sorted(ops)} -> vérifier le passage en batch 1")
    for vi in list(m.graph.input) + list(m.graph.output):
        d0 = vi.type.tensor_type.shape.dim[0]
        d0.ClearField("dim_param")
        d0.dim_value = 1
    del m.graph.value_info[:]                       # formes intermédiaires recalculées par ORT
    m = onnx.shape_inference.infer_shapes(m)
    onnx.checker.check_model(m)
    onnx.save(m, str(dst))
    return dst


class TrainImages(CalibrationDataReader):
    def __init__(self, samples, input_name):
        self.samples, self.input_name, self.i = samples, input_name, 0

    def get_next(self):
        if self.i >= len(self.samples):
            return None
        imgs, _ = build_batch_arrays([self.samples[self.i]], is_train=False)   # [1,1,120,160], [-1,1]
        self.i += 1
        return {self.input_name: imgs}

    def rewind(self):
        self.i = 0


# ----------------------------------------------------------------------------- évaluation onnxruntime
def session(path):
    so = ort.SessionOptions()
    so.log_severity_level = 3
    return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])


def predict(sess, imgs):
    return sess.run(None, {sess.get_inputs()[0].name: imgs})[0].astype(np.float32)


def evaluate(sess, samples):
    dets = []
    for smp in samples:
        imgs, _ = build_batch_arrays([smp], is_train=False)
        dets += decode_predictions(predict(sess, imgs), confidence_threshold=0.05, max_detections=30)
    m = full_metrics(dets, samples)
    return {k: int(v) if isinstance(v, (int, np.integer)) else float(v) for k, v in m.items()}


def io_quant_params(path):
    """(scale, zero) du QuantizeLinear d'entrée et du DequantizeLinear de sortie d'un modèle QDQ."""
    m = onnx.load(str(path))
    inits = {t.name: onnx.numpy_helper.to_array(t) for t in m.graph.initializer}
    x_name, y_name = m.graph.input[0].name, m.graph.output[0].name
    q_in = next((n for n in m.graph.node if n.op_type == "QuantizeLinear" and n.input[0] == x_name), None)
    dq_out = next((n for n in m.graph.node if n.op_type == "DequantizeLinear" and n.output[0] == y_name), None)

    def sz(node):
        if node is None:
            return None
        return float(inits[node.input[1]]), int(inits[node.input[2]]) if len(node.input) > 2 else 0
    return sz(q_in), sz(dq_out)


# ----------------------------------------------------------------------------- principal
def check_versions():
    """TensorQuantOverrides (entrée fixée) n'existe que dans les versions récentes d'onnxruntime."""
    major, minor = (int(x) for x in ort.__version__.split(".")[:2])
    if (major, minor) < (1, 17):
        raise SystemExit(f"onnxruntime {ort.__version__} trop ancien : installez onnxruntime>=1.17 "
                         f"(de préférence dans un environnement séparé, cf. src/README.md)")


def main():
    check_versions()
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else ONNX_BEST_PATH
    if not src.is_file():
        raise SystemExit(f"{src} introuvable : vérifiez EXP_ID={EXP_ID} et ARCH={ARCH}")
    if CALIB not in CALIB_METHODS or WEIGHTS not in ("int8", "uint8"):
        raise SystemExit(f"CALIB parmi {list(CALIB_METHODS)}, WEIGHTS parmi int8/uint8")
    out_dir = EXP_MODEL_DIR / "colibry_platform"
    out_dir.mkdir(parents=True, exist_ok=True)
    EXP_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[{EXP_ID}] {src} | calibration={CALIB}"
          f"{f' {PERCENTILE}' if CALIB == 'percentile' else ''} | poids {WEIGHTS} | {N_CALIB} images")

    fp32 = force_batch_one(src, out_dir / f"{ARCH}_fp32_b1.onnx")
    input_name = session(fp32).get_inputs()[0].name

    rng = random.Random(SEED)
    train = load_dataset_list("train", keep_neg_ratio=0.25)
    calib = rng.sample(train, min(N_CALIB, len(train)))
    # Entrée fixée sur toute la plage [-1, 1] (pas calibrée) : u8 = round(x / (2/255)) + 128 ≈ pixel brut.
    # Sinon la calibration rogne les pixels très sombres / très clairs et impose un calcul au RISC-V.
    extra = {"ActivationSymmetric": False, "WeightSymmetric": WEIGHTS == "int8",
             "TensorQuantOverrides": {input_name: [{"scale": np.array(2.0 / 255.0, dtype=np.float32),
                                                    "zero_point": np.array(128, dtype=np.uint8)}]}}
    if CALIB == "percentile":
        extra["CalibPercentile"] = PERCENTILE

    outputs = {}
    for fmt_name, fmt in (("qdq", QuantFormat.QDQ), ("qoperator", QuantFormat.QOperator)):
        dst = out_dir / f"{ARCH}_int8_{fmt_name}.onnx"
        quantize_static(str(fp32), str(dst), TrainImages(calib, input_name), quant_format=fmt,
                        activation_type=QuantType.QUInt8,
                        weight_type=QuantType.QInt8 if WEIGHTS == "int8" else QuantType.QUInt8,
                        per_channel=False, calibrate_method=CALIB_METHODS[CALIB], extra_options=extra)
        onnx.checker.check_model(onnx.load(str(dst)))
        outputs[fmt_name] = dst
        print(f"  {dst.relative_to(PROJECT_ROOT)} ({dst.stat().st_size / 1024:.0f} ko)")

    # Mesure sur toute la validation (FP32 vs QDQ vs QOperator), même décodage, même seuil
    val = load_dataset_list("val", keep_neg_ratio=1.0)
    s_fp32 = session(fp32)
    m = {"fp32": evaluate(s_fp32, val)}
    print(format_metrics("val", m["fp32"]).replace("val ", "FP32 val ", 1))
    for fmt_name, path in outputs.items():
        m[fmt_name] = evaluate(session(path), val)
        drop = m["fp32"]["ap"] - m[fmt_name]["ap"]
        print(f"{fmt_name:<9} val AP50={m[fmt_name]['ap']:.3f} | >=60 px {m[fmt_name]['ap_large']:.3f} | "
              f"perte AP50 {drop:+.3f}{'  ATTENTION > 0,02' if drop > MAX_AP_DROP else ''}")

    # Test : une seule fois, FP32 et QDQ (le fichier envoyé à la plateforme)
    test = load_dataset_list("test", keep_neg_ratio=1.0)
    t_fp32, t_qdq = evaluate(s_fp32, test), evaluate(session(outputs["qdq"]), test)
    print(format_metrics("test", t_qdq).replace("test ", "QDQ test ", 1))
    print(f"TEST perte AP50 (FP32 {t_fp32['ap']:.3f} -> QDQ {t_qdq['ap']:.3f}) = {t_fp32['ap'] - t_qdq['ap']:+.3f}")

    # Entrée : comment un pixel brut (0..255) devient l'uint8 vu par le réseau quantifié
    q_in, dq_out = io_quant_params(outputs["qdq"])
    mapping = None
    if q_in:
        s, z = q_in                                  # u8 = round(x / s) + z, avec x = p / 127.5 - 1
        a, b = 1.0 / (127.5 * s), z - 1.0 / s
        mapping = {"input_scale": s, "input_zero": z, "u8_per_pixel": a, "u8_offset": b}
        print(f"Entrée quantifiée : u8 = {a:.4f} x pixel {b:+.2f} "
              f"({'≈ pixel brut : la caméra peut alimenter le NNPA directement' if abs(a - 1) < 0.02 and abs(b) < 2 else 'transformation à appliquer sur le RISC-V'})")
    if dq_out:
        print(f"Sortie : valeur = {dq_out[0]:.6f} x (u8 - {dq_out[1]})  (post-traitement RISC-V)")

    # Référence pour l'essai sur carte : une image de val avec personnes
    probe = next(sm for sm in val if sm[1])
    imgs, _ = build_batch_arrays([probe], is_train=False)
    pixels = np.clip(np.round((imgs + 1.0) * 127.5), 0, 255).astype(np.uint8)
    np.savez(EXP_RESULTS_DIR / "platform_reference.npz", pixels_u8=pixels, input_float=imgs,
             output_aidge=predict(session(outputs["qdq"]), imgs), output_fp32=predict(s_fp32, imgs),
             image_path=np.array(probe[0]))

    record = {"exp_id": EXP_ID, "arch": ARCH, "date": datetime.now().isoformat(timespec="seconds"),
              "source_onnx": str(src), "tool": f"onnxruntime {ort.__version__} quantize_static",
              "quant": {"activations": "uint8 asymétrique per-tensor",
                        "weights": f"{WEIGHTS} {'symétrique' if WEIGHTS == 'int8' else 'asymétrique'} per-tensor",
                        "calibration": CALIB, "percentile": PERCENTILE if CALIB == "percentile" else None,
                        "calib_images": len(calib), "calib_split": "train"},
              "files": {k: str(v.relative_to(PROJECT_ROOT)) for k, v in {"fp32_b1": fp32, **outputs}.items()},
              "val": m, "test_fp32": t_fp32, "test_qdq": t_qdq, "input_mapping": mapping,
              "output_dequant": {"scale": dq_out[0], "zero": dq_out[1]} if dq_out else None,
              "status": "simulé CPU (onnxruntime) ; bitstream à générer sur la plateforme ASYGN"}
    with open(EXP_RESULTS_DIR / "quantization_platform.json", "w", encoding="utf-8") as f:
        json.dump(record, f, indent=2, ensure_ascii=False)
    print(f"Résumé : {(EXP_RESULTS_DIR / 'quantization_platform.json').relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
