"""
Entraînement FP32 du détecteur de personnes avec Aidge (aidge_core + aidge_backend_cpu + aidge_learning).

Usage :
    ARCH=bikelite64x4 EXP_ID=E-004 python src/train_aidge.py
    ARCH=v2 EXP_ID=E-005 RESUME=1 python src/train_aidge.py      # reprise depuis models/E-005/
Variables optionnelles : EPOCHS, BATCH_SIZE, LR, PATIENCE.

Sorties :
    models/<EXP_ID>/<ARCH>_fp32_best.onnx         meilleur modèle, graphe de DÉPLOIEMENT (vraies DW, batch 1)
    models/<EXP_ID>/<ARCH>_fp32_best_train.npz    mêmes poids, indexés par nom de couche, pour RESUME
    results/<EXP_ID>/history.csv           une ligne par époque
    results/<EXP_ID>/experiment.json       config + meilleure époque + score TEST (calculé une seule fois)

Boucle (API reprise de votre code existant, qui tournait déjà) :
    scheduler.forward(True, [Tensor]) -> sortie [B,5,15,20]
    perte + gradient en NumPy (det_targets.py) -> out_tensor.grad = Tensor(grad)
    scheduler.backward() -> optimizer.update() -> project_depthwise() (DW masquées, cf. model_aidge.py)
"""
import csv
import json
import math
import os
import random
import subprocess
import time
from datetime import datetime

import numpy as np
import aidge_core
import aidge_backend_cpu  # noqa: F401
import aidge_learning
import aidge_onnx

from arch_specs import ARCHS, spec_stats
from config import (ARCH, EXP_ID, EXP_MODEL_DIR, EXP_RESULTS_DIR, ONNX_BEST_PATH, TRAIN_CKPT_PATH,
                    IMAGE_HEIGHT, IMAGE_WIDTH, STRIDE, GRID_H, GRID_W, PROJECT_ROOT)
from dataset import load_dataset_list, build_batch_arrays, check_no_leakage
from det_targets import compute_loss_and_grad
from eval_onnx import evaluate_graph, evaluate_onnx
from model_aidge import build_model, dw_layer_names, project_depthwise, to_deploy, save_weights, load_weights

BATCH_SIZE = int(os.environ.get("BATCH_SIZE", 16))
EPOCHS = int(os.environ.get("EPOCHS", 60))
LEARNING_RATE = float(os.environ.get("LR", 1e-3))   # identiques au v2 : seule l'architecture change
MIN_LR = 2e-5
WARMUP_EPOCHS = 2
PATIENCE = int(os.environ.get("PATIENCE", 15))    # arrêt si l'AP50 val ne progresse plus
BOX_WEIGHT = 2.0
TRAIN_NEG_RATIO = 0.25
EVAL_NEG_RATIO = 1.0                              # toutes les images négatives en val / test
EVAL_CONF_THR = 0.35
SEED = 0
RESUME = os.environ.get("RESUME", "0") == "1"
# Sources d'entraînement. val / test restent ceux de val2017 : les scores restent comparables.
# Une source = un nom de split, éventuellement suivi de @ratio d'images vides (relatif aux images avec
# personnes) ou @all (toutes). Sans @ : TRAIN_NEG_RATIO. Ex. : train,train2017,mot17,caviar@1.0,lasiesta@all
TRAIN_SOURCES = [(t.split("@")[0], t.split("@")[1] if "@" in t else str(TRAIN_NEG_RATIO))
                 for t in os.environ.get("TRAIN_SPLITS", "train").split(",")]
TRAIN_SPLITS = [name for name, _ in TRAIN_SOURCES]
# Split qui choisit la meilleure époque (val = COCO, comme avant ; ex. caviarval pour le scénario couloir)
SELECT_SPLIT = os.environ.get("SELECT_SPLIT", "val")
# Affinage : poids de départ pris dans une autre expérience (ex. models/E-004/v2_fp32_best_train.npz)
INIT_FROM = os.environ.get("INIT_FROM")


# ----------------------------------------------------------------------------- utilitaires
def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=PROJECT_ROOT,
                                       stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return "inconnu"


def lr_at(epoch):
    lr = MIN_LR + 0.5 * (LEARNING_RATE - MIN_LR) * (1 + math.cos(math.pi * epoch / EPOCHS))
    if epoch < WARMUP_EPOCHS:
        lr *= 0.3 * (epoch + 1)   # warm-up identique au v2
    return lr


# ----------------------------------------------------------------------------- évaluation
def evaluate(model, scheduler, output_node, samples):
    return evaluate_graph(scheduler, output_node, samples, BATCH_SIZE, BOX_WEIGHT, EVAL_CONF_THR)


def save_best(model, scheduler, output_node, probe_samples):
    """
    Sauvegarde le checkpoint d'entraînement ET le graphe de déploiement (vraies DW, batch 1),
    après avoir vérifié que les deux donnent la même sortie sur une image de validation.
    """
    save_weights(model, TRAIN_CKPT_PATH)
    deploy = to_deploy(model, ARCH, batch_size=1)
    imgs_np, _ = build_batch_arrays(probe_samples, is_train=False)
    scheduler.forward(True, [aidge_core.Tensor(imgs_np)])
    ref = np.asarray(output_node.get_operator().get_output(0)).copy()[:1]
    d_sched = aidge_core.SequentialScheduler(deploy)
    d_sched.forward(True, [aidge_core.Tensor(np.ascontiguousarray(imgs_np[:1]))])
    out = np.asarray(deploy.get_ordered_outputs()[0][0].get_operator().get_output(0)).copy()
    diff = float(np.abs(out - ref).max())
    if diff > 1e-3:
        raise RuntimeError(f"graphe de déploiement non équivalent (écart {diff:.2e})")
    aidge_onnx.export_onnx(deploy, str(ONNX_BEST_PATH))


# ----------------------------------------------------------------------------- entraînement
def train():
    aidge_core.Log.set_console_level(aidge_core.Level.Notice)
    random.seed(SEED)
    np.random.seed(SEED)
    EXP_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    EXP_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if ONNX_BEST_PATH.exists() and not RESUME:
        raise FileExistsError(f"{ONNX_BEST_PATH} existe déjà : changez EXP_ID ou mettez RESUME=1")

    eval_splits = tuple(dict.fromkeys(["val", "test", SELECT_SPLIT]))
    check_no_leakage(TRAIN_SPLITS, eval_splits)      # aucune image commune entre entraînement et val/test
    train_samples = []
    for split, ratio in TRAIN_SOURCES:
        part = load_dataset_list(split, keep_neg_ratio=None if ratio == "all" else float(ratio))
        n_empty = sum(1 for p_ in part if not p_[1])
        print(f"  split {split} : {len(part)} images dont {n_empty} sans personne (ratio {ratio})")
        train_samples += part
    val_samples = load_dataset_list(SELECT_SPLIT, keep_neg_ratio=EVAL_NEG_RATIO)
    print(f"Choix de la meilleure époque sur : {SELECT_SPLIT}")
    stats = spec_stats(ARCHS[ARCH])
    print(f"[{EXP_ID}] {ARCH} : {stats['params']} params, {stats['macs'] / 1e6:.1f} MMAC, RF {stats['rf_px']} px")
    print(f"{len(train_samples)} train | {len(val_samples)} val | grille {GRID_H}x{GRID_W} (stride {STRIDE})")

    model = build_model(ARCH, batch_size=BATCH_SIZE)
    dw_names = dw_layer_names(ARCH)
    if dw_names:
        print(f"Depthwise entraînées en mode masqué (backward DW absent du backend cpu) : {dw_names}")
    if INIT_FROM:
        load_weights(model, INIT_FROM)
        print(f"Poids initiaux : {INIT_FROM}")
    if RESUME and TRAIN_CKPT_PATH.is_file():
        load_weights(model, TRAIN_CKPT_PATH)
        print(f"Poids rechargés depuis {TRAIN_CKPT_PATH.relative_to(PROJECT_ROOT)}")

    scheduler = aidge_core.SequentialScheduler(model)
    output_node = model.get_ordered_outputs()[0][0]
    optimizer = aidge_learning.Adam()
    optimizer.set_parameters(list(aidge_core.producers(model, False)))

    best = {"ap": -1.0, "epoch": 0}
    history = []
    n_train = len(train_samples) // BATCH_SIZE
    t0 = time.time()

    for epoch in range(EPOCHS):
        lr = lr_at(epoch)
        optimizer.set_learning_rate_scheduler(aidge_learning.constant_lr(lr))
        random.shuffle(train_samples)
        tr_loss = tr_cls = tr_box = 0.0
        for b_idx in range(n_train):
            batch = train_samples[b_idx * BATCH_SIZE:(b_idx + 1) * BATCH_SIZE]
            imgs_np, tgt_np = build_batch_arrays(batch, is_train=True)
            optimizer.reset_grad()
            scheduler.forward(True, [aidge_core.Tensor(imgs_np)])
            out_tensor = output_node.get_operator().get_output(0)
            loss, cls_l, box_l, grad_np = compute_loss_and_grad(np.asarray(out_tensor), tgt_np, BOX_WEIGHT)
            if not np.isfinite(loss):
                raise FloatingPointError(f"perte non finie à l'époque {epoch + 1}, batch {b_idx}")
            tr_loss += loss; tr_cls += cls_l; tr_box += box_l
            out_tensor.grad = aidge_core.Tensor(grad_np)
            scheduler.backward()
            optimizer.update()
            if dw_names:
                methods = project_depthwise(model, dw_names)
                if epoch == 0 and b_idx == 0:
                    print(f"  projection DW : écriture {methods}")

        m = evaluate(model, scheduler, output_node, val_samples)
        row = {"epoch": epoch + 1, "lr": lr, "train_loss": tr_loss / max(1, n_train),
               "train_cls": tr_cls / max(1, n_train), "train_box": tr_box / max(1, n_train),
               "val_loss": m["loss"], "val_ap50": m["ap"], "val_precision": m["precision"],
               "val_recall": m["recall"], "elapsed_min": (time.time() - t0) / 60}
        history.append(row)
        with open(EXP_RESULTS_DIR / "history.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(history[0].keys()))
            w.writeheader()
            w.writerows(history)
        print(f"Époque {epoch + 1:03d}/{EPOCHS} lr={lr:.5f} | train={row['train_loss']:.3f} "
              f"(cls={row['train_cls']:.3f}, box={row['train_box']:.3f}) | val={m['loss']:.3f} | "
              f"AP50={m['ap']:.3f} P@{EVAL_CONF_THR}={m['precision']:.2f} R@{EVAL_CONF_THR}={m['recall']:.2f}")

        if m["ap"] > best["ap"]:
            best = {"ap": m["ap"], "epoch": epoch + 1, "val": m}
            save_best(model, scheduler, output_node, val_samples[:BATCH_SIZE])
            print(f"  -> meilleur AP50, sauvegardé : {ONNX_BEST_PATH.relative_to(PROJECT_ROOT)}")
        elif epoch + 1 - best["epoch"] >= PATIENCE:
            print(f"Arrêt anticipé : pas de progrès depuis {PATIENCE} époques")
            break


    # ---- évaluation finale sur l'ONNX de DÉPLOIEMENT relu depuis le disque (le fichier qui sera quantifié).
    # Le val est recalculé pour vérifier qu'il redonne le meilleur score de l'entraînement.
    val_onnx = evaluate_onnx(ONNX_BEST_PATH, SELECT_SPLIT, BATCH_SIZE)
    if abs(val_onnx["ap"] - best["ap"]) > 1e-3:
        print(f"ATTENTION : AP50 val de l'ONNX relu = {val_onnx['ap']:.3f} != {best['ap']:.3f} à l'entraînement")
    test_metrics = None
    try:
        test_metrics = evaluate_onnx(ONNX_BEST_PATH, "test", BATCH_SIZE)
        print(f"TEST ({test_metrics['n_images']} images) : AP50={test_metrics['ap']:.3f} "
              f"P={test_metrics['precision']:.2f} R={test_metrics['recall']:.2f}")
    except FileNotFoundError:
        print("Pas de split test : relancez prepare_dataset.py pour en créer un.")

    record = {
        "exp_id": EXP_ID, "date": datetime.now().isoformat(timespec="seconds"), "git_commit": git_commit(),
        "arch": ARCH, "arch_stats_estimated": stats, "input": [1, 1, IMAGE_HEIGHT, IMAGE_WIDTH],
        "hyperparams": {"batch_size": BATCH_SIZE, "epochs_max": EPOCHS, "lr": LEARNING_RATE, "min_lr": MIN_LR,
                        "warmup": WARMUP_EPOCHS, "patience": PATIENCE, "box_weight": BOX_WEIGHT,
                        "train_neg_ratio": TRAIN_NEG_RATIO, "train_splits": [f"{n}@{r}" for n, r in TRAIN_SOURCES], "select_split": SELECT_SPLIT, "init_from": INIT_FROM, "eval_neg_ratio": EVAL_NEG_RATIO, "seed": SEED},
        "dataset": {"train": len(train_samples), "val": len(val_samples)},
        "best_epoch": best["epoch"], "val_best": best.get("val"), "val_onnx": val_onnx, "test": test_metrics,
        "onnx": str(ONNX_BEST_PATH.relative_to(PROJECT_ROOT)), "depthwise_training": "masked" if dw_names else "none", "format": "FP32, CPU Aidge (mesuré)",
    }
    with open(EXP_RESULTS_DIR / "experiment.json", "w", encoding="utf-8") as f:
        json.dump(record, f, indent=2, ensure_ascii=False)
    print(f"Résumé : {(EXP_RESULTS_DIR / 'experiment.json').relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    train()
