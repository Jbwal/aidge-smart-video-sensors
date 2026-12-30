"""Chargement du jeu QQVGA (labels YOLO) et augmentations. NumPy + OpenCV, sans Aidge."""
import random
from pathlib import Path
import cv2
import numpy as np

from config import IMAGE_HEIGHT, IMAGE_WIDTH, GRID_H, GRID_W, MIN_BOX_W, MIN_BOX_H, DATA_DIR
from det_targets import make_targets


def split_dirs(split):
    return DATA_DIR / "images" / split, DATA_DIR / "labels" / split


def load_dataset_list(split, keep_neg_ratio=1.0, seed=42):
    """
    Retourne [(chemin_image, boxes_pos, boxes_ignore)], boîtes en pixels xyxy.
    keep_neg_ratio : nb d'images sans personne gardées, relatif au nb d'images avec personnes.
      - entraînement : 0.25 (comme avant) ;
      - validation / test : 1.0 = autant d'images vides que d'images avec personnes ;
      - None : toutes les images vides du split (sources d'images vides, ex. LASIESTA).
    """
    img_dir, lbl_dir = split_dirs(split)
    if not img_dir.is_dir():
        raise FileNotFoundError(f"{img_dir} absent : lancez d'abord python src/prepare_dataset.py")
    pos, neg = [], []
    for img_path in sorted(Path(img_dir).glob("*.png")):
        lbl_path = Path(lbl_dir) / f"{img_path.stem}.txt"
        boxes, ign = [], []
        if lbl_path.is_file() and lbl_path.stat().st_size > 0:
            with open(lbl_path, "r", encoding="utf-8") as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) != 5:
                        continue
                    cls, xc, yc, w, h = map(float, parts)
                    bw, bh = w * IMAGE_WIDTH, h * IMAGE_HEIGHT
                    box = [xc * IMAGE_WIDTH - bw / 2, yc * IMAGE_HEIGHT - bh / 2,
                           xc * IMAGE_WIDTH + bw / 2, yc * IMAGE_HEIGHT + bh / 2]
                    # classe 1 (foule) et personnes trop petites : zones ignorées (ni positif ni négatif)
                    is_person = int(cls) == 0 and bw >= MIN_BOX_W and bh >= MIN_BOX_H
                    (boxes if is_person else ign).append(box)
        (pos if boxes else neg).append((str(img_path), boxes, ign))
    rng = random.Random(seed)
    n_keep = len(neg) if keep_neg_ratio is None else int(len(pos) * keep_neg_ratio)
    neg = rng.sample(neg, min(len(neg), n_keep))
    allv = pos + neg
    rng.shuffle(allv)
    return allv


def random_zoom(img, boxes, ign):
    """Crop aléatoire (centré sur une personne 70 % du temps) agrandi à 160x120 -> gros plans."""
    s = random.uniform(0.45, 1.0)
    cw, ch = int(round(IMAGE_WIDTH * s)), int(round(IMAGE_HEIGHT * s))
    if boxes and random.random() < 0.7:
        b = random.choice(boxes)
        xc = (b[0] + b[2]) / 2 + random.uniform(-0.15, 0.15) * cw
        yc = (b[1] + b[3]) / 2 + random.uniform(-0.15, 0.15) * ch
        x0 = int(np.clip(xc - cw / 2, 0, IMAGE_WIDTH - cw))
        y0 = int(np.clip(yc - ch / 2, 0, IMAGE_HEIGHT - ch))
    else:
        x0 = random.randint(0, IMAGE_WIDTH - cw)
        y0 = random.randint(0, IMAGE_HEIGHT - ch)
    img = cv2.resize(img[y0:y0 + ch, x0:x0 + cw], (IMAGE_WIDTH, IMAGE_HEIGHT), interpolation=cv2.INTER_LINEAR)
    sx, sy = IMAGE_WIDTH / cw, IMAGE_HEIGHT / ch

    def tf(b):
        x1, y1, x2, y2 = (b[0] - x0) * sx, (b[1] - y0) * sy, (b[2] - x0) * sx, (b[3] - y0) * sy
        full = max(1e-6, (x2 - x1) * (y2 - y1))
        c = [float(np.clip(x1, 0, IMAGE_WIDTH)), float(np.clip(y1, 0, IMAGE_HEIGHT)),
             float(np.clip(x2, 0, IMAGE_WIDTH)), float(np.clip(y2, 0, IMAGE_HEIGHT))]
        area = max(0.0, c[2] - c[0]) * max(0.0, c[3] - c[1])
        return c, area / full

    new_boxes, new_ign = [], []
    for b in boxes:
        c, vis = tf(b)
        if c[2] - c[0] <= 1 or c[3] - c[1] <= 1:
            continue
        if vis >= 0.45 and (c[2] - c[0]) >= MIN_BOX_W and (c[3] - c[1]) >= MIN_BOX_H:
            new_boxes.append(c)
        else:
            new_ign.append(c)
    for b in ign:
        c, _ = tf(b)
        if c[2] - c[0] > 1 and c[3] - c[1] > 1:
            new_ign.append(c)
    return img, new_boxes, new_ign


def normalize(img_u8):
    """Normalisation d'entrée commune à l'entraînement, l'éval et la calibration PTQ : [-1, 1]."""
    return img_u8.astype(np.float32) / 127.5 - 1.0


def build_batch_arrays(batch_samples, is_train=True):
    """-> images [B,1,H,W] float32 normalisées, cibles [B,7,GH,GW]."""
    b_size = len(batch_samples)
    images_np = np.zeros((b_size, 1, IMAGE_HEIGHT, IMAGE_WIDTH), dtype=np.float32)
    targets_np = np.zeros((b_size, 7, GRID_H, GRID_W), dtype=np.float32)
    for i, (img_path, orig_boxes, orig_ign) in enumerate(batch_samples):
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if img.shape != (IMAGE_HEIGHT, IMAGE_WIDTH):
            img = cv2.resize(img, (IMAGE_WIDTH, IMAGE_HEIGHT))
        boxes = [list(b) for b in orig_boxes]
        ign = [list(b) for b in orig_ign]

        if is_train:
            if random.random() < 0.5:
                img = cv2.flip(img, 1)
                boxes = [[IMAGE_WIDTH - b[2], b[1], IMAGE_WIDTH - b[0], b[3]] for b in boxes]
                ign = [[IMAGE_WIDTH - b[2], b[1], IMAGE_WIDTH - b[0], b[3]] for b in ign]
            if random.random() < 0.5:
                img, boxes, ign = random_zoom(img, boxes, ign)
            f = img.astype(np.float32)
            if random.random() < 0.5:
                f = f * random.uniform(0.7, 1.3) + random.uniform(-20, 20)
            if random.random() < 0.3:
                f = f + np.random.normal(0.0, 3.0, f.shape)
            img = np.clip(f, 0, 255)
        images_np[i, 0] = normalize(img)
        targets_np[i] = make_targets(boxes, ign)
    return images_np, targets_np


def check_no_leakage(train_splits, eval_splits=("val", "test")):
    """
    Arrête tout si une même image (même nom de fichier) est dans un split d'entraînement ET dans
    val/test, ou dans val ET test. Les noms COCO / MOT17 sont uniques par image source.
    """
    def stems(split):
        d = DATA_DIR / "images" / split
        return {p.stem for p in d.glob("*.png")} if d.is_dir() else set()
    tr = set().union(*(stems(s) for s in train_splits))
    ev = {s: stems(s) for s in eval_splits}
    problems = [f"{'+'.join(train_splits)} & {s} : {len(tr & v)}" for s, v in ev.items() if tr & v]
    names = list(ev)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            common = ev[names[i]] & ev[names[j]]
            if common:
                problems.append(f"{names[i]} & {names[j]} : {len(common)}")
    if problems:
        raise SystemExit("FUITE DE DONNÉES — images communes entre splits : " + " ; ".join(problems) +
                         "\nRégénérez les splits : python src/prepare_dataset.py (vide puis reconstruit train/val/test).")

