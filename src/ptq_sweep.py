"""
Diagnostic de la perte PTQ : même modèle, même calibration, plusieurs réglages de quantize_network.
Aucun export, aucun réentraînement. ~2-3 min par configuration sur CPU.

    EXP_ID=E-001 ARCH=v2 python src/ptq_sweep.py
    EXP_ID=E-001 ARCH=v2 CONFIGS=A_max,C_mse python src/ptq_sweep.py      # sous-ensemble

Question posée par chaque configuration (un seul paramètre change par rapport à A) :
  A_max           référence = réglage actuel (doit redonner AP50 ~0,041)
  B_max_fakeq     fake_quantize=True : si l'AP revient près de 0,154, la perte vient de la chaîne
                  entière (échelle d'entrée, arrondis), pas de la résolution 8 bits elle-même
  C_mse           clipping MSE au lieu de MAX : MAX gaspille la résolution si les activations ont
                  des valeurs extrêmes rares (fréquent sans BatchNorm)
  D_mse_signs     C + optimize_signs=True (activations après ReLU non signées : 1 bit de plus)
  E_max_signs     A + optimize_signs=True
  --- série 2 (lancée par défaut) ---
  B_*_fakeq       corrigé : entrée float d'abord (le graphe fake-quantifié refuse l'int8 sur Pad)
  F_mse_calib640  C avec 640 images de calibration au lieu de 160
  G_<mode>        chaque autre mode de Clipping exposé par VOTRE version (lu à l'exécution)
Valeurs d'API : Clipping.MAX (votre script), Clipping.MSE (tutoriel officiel Aidge « Quantized
model C++ export »). Une configuration qui lève une erreur est notée et n'arrête pas les autres.
Pour B, les deux formats d'entrée sont testés (float normalisé et entier x127), faute de savoir
lequel le graphe fake-quantifié attend.
"""
import json
import os
import random
import time

import aidge_core
import aidge_backend_cpu  # noqa: F401
import aidge_onnx
import aidge_quantization

from config import ARCH, EXP_ID, EXP_RESULTS_DIR, ONNX_BEST_PATH, PROJECT_ROOT, IMAGE_HEIGHT, IMAGE_WIDTH
from dataset import load_dataset_list, build_batch_arrays
from eval_onnx import evaluate_graph, EVAL_NEG_RATIO
from quantize_export_colibry import to_int8_tensor, BATCH_SIZE, N_CALIB_BATCHES, SEED

CONFIGS = {
    "A_max":       {"clipping": "MAX", "optimize_signs": False, "fake_quantize": False},
    "B_max_fakeq": {"clipping": "MAX", "optimize_signs": False, "fake_quantize": True},
    "B_mse_fakeq": {"clipping": "MSE", "optimize_signs": False, "fake_quantize": True},
    "C_mse":       {"clipping": "MSE", "optimize_signs": False, "fake_quantize": False},
    "D_mse_signs": {"clipping": "MSE", "optimize_signs": True,  "fake_quantize": False},
    "E_max_signs": {"clipping": "MAX", "optimize_signs": True,  "fake_quantize": False},
    "F_mse_calib640": {"clipping": "MSE", "optimize_signs": False, "fake_quantize": False, "calib_batches": 40},
}
# Série 2 par défaut : ce qui reste à apprendre après la série 1 (A..E déjà mesurés)
DEFAULT_RUN = "B_max_fakeq,B_mse_fakeq,F_mse_calib640,G_*"


def clipping_modes():
    """Modes de clipping réellement exposés par la version installée (rien d'inventé)."""
    members = getattr(aidge_quantization.Clipping, "__members__", None)
    names = list(members) if members else [n for n in dir(aidge_quantization.Clipping)
                                           if n.isupper() and not n.startswith("_")]
    return names


def main():
    aidge_core.Log.set_console_level(aidge_core.Level.Error)
    random.seed(SEED)
    modes = clipping_modes()
    print(f"Modes de clipping disponibles : {modes}")
    for mode in modes:                       # G_<mode> : chaque mode, réglage par défaut
        if mode not in ("MAX", "MSE"):
            CONFIGS[f"G_{mode.lower()}"] = {"clipping": mode, "optimize_signs": False, "fake_quantize": False}
    selected = []
    for item in os.environ.get("CONFIGS", DEFAULT_RUN).split(","):
        selected += [k for k in CONFIGS if k.startswith("G_")] if item == "G_*" else [item]

    dims = [[BATCH_SIZE, 1, IMAGE_HEIGHT, IMAGE_WIDTH]]
    model = aidge_onnx.load_onnx(str(ONNX_BEST_PATH))
    aidge_core.remove_flatten(model)
    aidge_core.fuse_batchnorm(model)
    aidge_core.expand_metaops(model)
    model.forward_dims(dims=dims, allow_data_dependency=True)
    model.compile("cpu", aidge_core.dtype.float32, dims=dims)

    val = load_dataset_list("val", keep_neg_ratio=EVAL_NEG_RATIO)
    m_fp32 = evaluate_graph(aidge_core.SequentialScheduler(model), model.get_ordered_outputs()[0][0], val, BATCH_SIZE)
    print(f"FP32                AP50={m_fp32['ap']:.3f}  P={m_fp32['precision']:.2f}  R={m_fp32['recall']:.2f}")

    train = load_dataset_list("train", keep_neg_ratio=0.25)   # même tirage que quantize_export_colibry
    calib = random.sample(train, BATCH_SIZE * N_CALIB_BATCHES)

    calib_big = calib + random.sample([s for s in train if s not in calib], BATCH_SIZE * 30)

    def calibration_set(n_batches=N_CALIB_BATCHES):
        """Les 160 premières images sont celles de quantize_export_colibry ; au-delà, 480 de plus."""
        out = []
        for b in range(n_batches):
            imgs, _ = build_batch_arrays(calib_big[b * BATCH_SIZE:(b + 1) * BATCH_SIZE], is_train=False)
            out.append(aidge_core.Tensor(imgs))
        return out

    results = {"exp_id": EXP_ID, "onnx": str(ONNX_BEST_PATH.relative_to(PROJECT_ROOT)), "val_fp32": m_fp32,
               "configs": {}}
    for name in selected:
        cfg = CONFIGS[name]
        t0 = time.time()
        try:
            ptq = model.clone()
            aidge_quantization.auto_assign_node_precision(
                graphview=ptq, act_precision=aidge_core.dtype.int8,
                weight_precision=aidge_core.dtype.int8, bias_precision=aidge_core.dtype.int32)
            aidge_quantization.quantize_network(
                network=ptq, calibration_set=calibration_set(cfg.get("calib_batches", N_CALIB_BATCHES)),
                clipping_mode=getattr(aidge_quantization.Clipping, cfg["clipping"]),
                no_quant=False, optimize_signs=cfg["optimize_signs"], single_shift=False,
                fold_graph=False, fake_quantize=cfg["fake_quantize"], verbose=False, dequantize=True)
            sched, out = aidge_core.SequentialScheduler(ptq), ptq.get_ordered_outputs()[0][0]
            # fake_quantize : le graphe reste en float -> entrée float normalisée, testée en premier
            inputs = {"float": None, "int8": to_int8_tensor} if cfg["fake_quantize"] else {"int8": to_int8_tensor}
            res = {}
            for in_name, fn in inputs.items():
                try:
                    m = evaluate_graph(sched, out, val, BATCH_SIZE, to_tensor=fn)
                except Exception as e:  # format d'entrée refusé par ce graphe : on note et on continue
                    print(f"{name:<15} in={in_name:<5} refusé ({type(e).__name__})")
                    res[in_name] = {"error": f"{type(e).__name__}: {str(e)[:200]}"}
                    continue
                res[in_name] = m
                print(f"{name:<15} in={in_name:<5} AP50={m['ap']:.3f}  P={m['precision']:.2f}  "
                      f"R={m['recall']:.2f}  perte={m_fp32['ap'] - m['ap']:+.3f}  ({time.time() - t0:.0f} s)")
            results["configs"][name] = {"cfg": cfg, "val": res}
        except Exception as e:  # on veut le diagnostic de toutes les configurations
            print(f"{name:<15} ERREUR {type(e).__name__}: {e}")
            results["configs"][name] = {"cfg": cfg, "error": f"{type(e).__name__}: {e}"}

    EXP_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    dest = EXP_RESULTS_DIR / f"ptq_sweep_{time.strftime('%Y%m%d_%H%M%S')}.json"   # ne remplace pas la série 1
    with open(dest, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"-> {dest.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
