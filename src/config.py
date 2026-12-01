"""Constantes partagées (modèle, entraînement, post-traitement)."""
import os
from pathlib import Path

IMAGE_HEIGHT = 120
IMAGE_WIDTH = 160

# Architecture entraînée (voir arch_specs.ARCHS). Surchargeable : ARCH=bikelite64x4 python src/train_aidge.py
ARCH = os.environ.get("ARCH", "bikelite64x4")
# Identifiant d'expérience -> models/<EXP_ID>/ et results/<EXP_ID>/ (jamais d'écrasement silencieux)
EXP_ID = os.environ.get("EXP_ID", f"E-{ARCH}")

# Toutes les architectures d'arch_specs sortent au stride 8 -> grille 15x20.
STRIDE = 8
GRID_H = IMAGE_HEIGHT // STRIDE
GRID_W = IMAGE_WIDTH // STRIDE

# Conservés pour compatibilité avec l'ancien model_aidge (v2)
MID_LAYERS = 6
MID_CHANNELS = 64

# Boîtes plus petites que ça : pas de cible positive, mais zone "ignorée" dans la perte de confiance
MIN_BOX_W = 8.0
MIN_BOX_H = 14.0

# Initialisation de la tête
LTRB_INIT = 12.0 / STRIDE          # ~ distance moyenne centre->bord (en unités de stride)
OBJ_PRIOR = 0.01                   # proba initiale (prior focal)

# Chemins
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "processed"
EXP_MODEL_DIR = PROJECT_ROOT / "models" / EXP_ID
EXP_RESULTS_DIR = PROJECT_ROOT / "results" / EXP_ID
ONNX_BEST_PATH = EXP_MODEL_DIR / f"{ARCH}_fp32_best.onnx"              # déploiement : vraies DW, batch 1
TRAIN_CKPT_PATH = EXP_MODEL_DIR / f"{ARCH}_fp32_best_train.npz"  # poids nommés du graphe d'entraînement (RESUME)
