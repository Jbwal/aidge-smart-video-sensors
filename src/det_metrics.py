"""Métriques de détection communes à toutes les évaluations (Aidge ou onnxruntime). NumPy pur."""
from utils import evaluate_detections

SIZE_BUCKETS = {"small": (0, 30), "medium": (30, 60), "large": (60, 1e9)}   # hauteur en px (image 120 px)
EVAL_CONF_THR = 0.35


def to_xywh(boxes_xyxy):
    return [[b[0], b[1], b[2] - b[0], b[3] - b[1]] for b in boxes_xyxy]


def full_metrics(dets_all, samples, conf_thr=EVAL_CONF_THR):
    """AP50 avec zones ignorées, ancien calcul, AP par taille, meilleur F1. samples = load_dataset_list."""
    gts_all = [to_xywh(s[1]) for s in samples]
    ign_all = [to_xywh(s[2]) for s in samples]
    m = evaluate_detections(dets_all, gts_all, iou_thr=0.5, pr_score_thr=conf_thr, ign_all=ign_all)
    m["ap_legacy"] = evaluate_detections(dets_all, gts_all, iou_thr=0.5, pr_score_thr=conf_thr)["ap"]
    for name, rng in SIZE_BUCKETS.items():
        mb = evaluate_detections(dets_all, gts_all, iou_thr=0.5, pr_score_thr=conf_thr, ign_all=ign_all,
                                 h_range=rng)
        m[f"ap_{name}"], m[f"n_gt_{name}"] = mb["ap"], mb["n_gt"]
    # Fausses détections par image vide (ni personne, ni zone ignorée) : le symptôme vu sur la carte
    empty = [k for k, smp in enumerate(samples) if not smp[1] and not smp[2]]
    m["n_empty"] = len(empty)
    for name, thr in (("fp_empty", conf_thr), ("fp_empty_f1thr", m["best_f1_thr"])):
        n_fp = sum(1 for k in empty for d in dets_all[k] if d[4] >= thr)
        m[name] = n_fp / max(1, len(empty))
    m["empty_with_fp"] = sum(1 for k in empty if any(d[4] >= conf_thr for d in dets_all[k])) / max(1, len(empty))
    m["n_images"] = len(samples)
    return m


def format_metrics(split, m):
    return (f"{split:<5} ({m['n_images']} images) : AP50={m['ap']:.3f} (ancien calcul {m['ap_legacy']:.3f}) "
            f"P@{EVAL_CONF_THR}={m['precision']:.2f} R@{EVAL_CONF_THR}={m['recall']:.2f}\n"
            f"      par taille : <30 px AP50={m['ap_small']:.3f} (n={m['n_gt_small']}) | "
            f"30-60 px AP50={m['ap_medium']:.3f} (n={m['n_gt_medium']}) | "
            f">=60 px AP50={m['ap_large']:.3f} (n={m['n_gt_large']})\n"
            f"      meilleur F1={m['best_f1']:.2f} au seuil {m['best_f1_thr']:.2f} "
            f"(P={m['best_f1_precision']:.2f} R={m['best_f1_recall']:.2f})\n"
            f"      images vides ({m['n_empty']}) : {m['fp_empty']:.2f} fausse(s) détection(s) par image au seuil "
            f"{EVAL_CONF_THR}, {m['empty_with_fp']:.0%} des images vides en ont au moins une ; "
            f"{m['fp_empty_f1thr']:.2f} par image au seuil du meilleur F1")
