"""
MOT17 (train, annotations publiques) -> format du projet (160x120 gris + labels YOLO).

    python src/prepare_mot17.py /chemin/vers/MOT17
    HOLDOUT=MOT17-09 N_CROPS=4 python src/prepare_mot17.py /chemin/vers/MOT17

Splits produits (dans data/processed/) :
  mot17      entraînement : toutes les séquences sauf HOLDOUT
  mot17val   validation « caméra fixe » : la séquence HOLDOUT entière (MOT17-02 par défaut : statique,
             vue moyenne). Jamais utilisée pour entraîner -> pas de fuite entre images d'une même vidéo.

Ce que fait la conversion :
  - un seul exemplaire par séquence (les dossiers -DPM / -FRCNN / -SDP ont les mêmes images et gt) ;
  - environ 3 images par seconde de vidéo (FRAME_STRIDE = fps / 3) : les images consécutives à 30 fps
    sont quasi identiques ;
  - par image retenue, N_CROPS découpes au format 4:3 (celui de la caméra 160x120, pas d'étirement
    du 16:9) : une découpe pleine hauteur, et des découpes zoomées pour qu'une personne choisie
    mesure 45 à 100 px de haut une fois en 160x120 (taille du scénario) ;
  - personnes : classes 1 (pedestrian) et 7 (static person) avec visibilité >= MIN_VIS -> classe 0 ;
    peu visibles, coupées par la découpe, personnes sur véhicule (2), distracteurs (8), reflets (12)
    -> classe 1 = zone ignorée (ni positif, ni négatif).
Format gt.txt attendu (MOTChallenge) : frame, id, left, top, width, height, conf, class, visibility.
Licence MOTChallenge : CC BY-NC-SA 3.0 (usage non commercial, citer Dendorfer et al., IJCV 2021).
"""
import configparser
import os
import random
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

from config import DATA_DIR, IMAGE_HEIGHT, IMAGE_WIDTH

HOLDOUT = os.environ.get("HOLDOUT", "MOT17-02")
N_CROPS = int(os.environ.get("N_CROPS", 3))
MIN_VIS = float(os.environ.get("MIN_VIS", 0.4))
TARGET_H = (45.0, 100.0)            # hauteur visée d'une personne en px (image de 120 px)
PERSON_CLASSES = {1, 7}             # pedestrian, static person
IGNORE_CLASSES = {2, 8, 12}         # person on vehicle, distractor, reflection
SEED = 0


def find_sequences(root):
    """Un dossier par séquence de train (préférence -FRCNN), avec gt/gt.txt et seqinfo.ini."""
    train = Path(root) / "train"
    if not train.is_dir():
        raise SystemExit(f"{train} introuvable : donnez le dossier qui contient train/ et test/")
    seqs = {}
    for d in sorted(train.iterdir()):
        if not (d / "gt" / "gt.txt").is_file():
            continue
        base = "-".join(d.name.split("-")[:2])            # MOT17-02-FRCNN -> MOT17-02
        if base not in seqs or d.name.endswith("FRCNN"):
            seqs[base] = d
    if not seqs:
        raise SystemExit(f"aucune séquence avec gt/gt.txt dans {train}")
    return seqs


def read_seqinfo(d):
    cfg = configparser.ConfigParser()
    cfg.read(d / "seqinfo.ini")
    s = cfg["Sequence"]
    return {"fps": float(s["frameRate"]), "length": int(s["seqLength"]), "w": int(s["imWidth"]),
            "h": int(s["imHeight"]), "im_dir": s.get("imDir", "img1"), "ext": s.get("imExt", ".jpg")}


def read_gt(d):
    """frame -> liste (box xyxy, is_person) ; vérifie le format, compte les classes."""
    rows = np.loadtxt(d / "gt" / "gt.txt", delimiter=",", ndmin=2)
    if rows.shape[1] < 9:
        raise SystemExit(f"{d.name}/gt/gt.txt : {rows.shape[1]} colonnes, 9 attendues "
                         f"(frame,id,left,top,w,h,conf,class,visibility). Envoyez-moi `head -3` du fichier.")
    per_frame, classes = defaultdict(list), Counter()
    for fr, _, x, y, w, h, _, cls, vis in rows[:, :9]:
        cls = int(cls)
        classes[cls] += 1
        if w <= 1 or h <= 1:
            continue
        box = [x, y, x + w, y + h]
        if cls in PERSON_CLASSES:
            per_frame[int(fr)].append((box, vis >= MIN_VIS))
        elif cls in IGNORE_CLASSES:
            per_frame[int(fr)].append((box, False))
    return per_frame, classes


def crops_for_frame(objs, im_w, im_h, rng):
    """Fenêtres 4:3 [x0, y0, cw, ch] : 1 pleine hauteur + (N_CROPS-1) zoomées sur une personne."""
    out = []
    ch = min(im_h, im_w * 3 / 4)
    out.append([rng.uniform(0, im_w - ch * 4 / 3), (im_h - ch) / 2, ch * 4 / 3, ch])
    persons = [b for b, ok in objs if ok]
    for _ in range(N_CROPS - 1):
        if not persons:
            break
        b = persons[rng.randrange(len(persons))]
        ch = min(im_h, im_w * 3 / 4, (b[3] - b[1]) * IMAGE_HEIGHT / rng.uniform(*TARGET_H))
        cw = ch * 4 / 3
        xc = (b[0] + b[2]) / 2 + rng.uniform(-0.3, 0.3) * cw
        yc = (b[1] + b[3]) / 2 + rng.uniform(-0.2, 0.2) * ch
        out.append([float(np.clip(xc - cw / 2, 0, im_w - cw)), float(np.clip(yc - ch / 2, 0, im_h - ch)), cw, ch])
    return out


def write_crop(img, objs, win, out_img, out_lbl):
    x0, y0, cw, ch = win
    crop = img[int(round(y0)):int(round(y0 + ch)), int(round(x0)):int(round(x0 + cw))]
    cv2.imwrite(str(out_img), cv2.resize(crop, (IMAGE_WIDTH, IMAGE_HEIGHT), interpolation=cv2.INTER_AREA))
    sx, sy = IMAGE_WIDTH / cw, IMAGE_HEIGHT / ch
    lines, heights = [], []
    for b, ok in objs:
        full = (b[2] - b[0]) * (b[3] - b[1])
        c = [max(b[0], x0), max(b[1], y0), min(b[2], x0 + cw), min(b[3], y0 + ch)]
        if c[2] - c[0] <= 1 or c[3] - c[1] <= 1:
            continue
        inside = (c[2] - c[0]) * (c[3] - c[1]) / full
        cls = 0 if ok and inside >= 0.5 else 1           # coupée par la découpe -> zone ignorée
        if cls == 0:
            heights.append((c[3] - c[1]) * sy)
        x1, y1, x2, y2 = (c[0] - x0) * sx, (c[1] - y0) * sy, (c[2] - x0) * sx, (c[3] - y0) * sy
        lines.append(f"{cls} {(x1 + x2) / 2 / IMAGE_WIDTH:.6f} {(y1 + y2) / 2 / IMAGE_HEIGHT:.6f} "
                     f"{(x2 - x1) / IMAGE_WIDTH:.6f} {(y2 - y1) / IMAGE_HEIGHT:.6f}")
    if lines:
        out_lbl.write_text("\n".join(lines) + "\n")
    return heights


def main(root):
    rng = random.Random(SEED)
    seqs = find_sequences(root)
    if HOLDOUT not in seqs:
        raise SystemExit(f"HOLDOUT={HOLDOUT} absent ; séquences trouvées : {list(seqs)}")
    for split in ("mot17", "mot17val"):
        for sub in ("images", "labels"):
            d = DATA_DIR / sub / split
            if d.exists():
                shutil.rmtree(d)
            d.mkdir(parents=True)
    stats, all_h = defaultdict(Counter), defaultdict(list)
    for base, d in seqs.items():
        info = read_seqinfo(d)
        per_frame, classes = read_gt(d)
        split = "mot17val" if base == HOLDOUT else "mot17"
        stride = max(1, round(info["fps"] / 3))
        for fr in range(1, info["length"] + 1, stride):
            img = cv2.imread(str(d / info["im_dir"] / f"{fr:06d}{info['ext']}"), cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            objs = per_frame.get(fr, [])
            for k, win in enumerate(crops_for_frame(objs, img.shape[1], img.shape[0], rng)):
                stem = f"{base}_{fr:06d}_{k}"
                heights = write_crop(img, objs, win, DATA_DIR / "images" / split / f"{stem}.png",
                                      DATA_DIR / "labels" / split / f"{stem}.txt")
                stats[split]["images"] += 1
                stats[split]["personnes"] += len(heights)
                all_h[split] += heights
            stats[split]["frames"] += 1
        print(f"{base} ({d.name}) -> {split} : {info['length']} frames, 1/{stride} gardée, "
              f"classes gt {dict(sorted(classes.items()))}")
    for split, c in stats.items():
        h = np.array(all_h[split]) if all_h[split] else np.zeros(1)
        print(f"{split:<8} : {c['frames']} frames -> {c['images']} images 160x120, {c['personnes']} personnes "
              f"| hauteur px : <30 {np.mean(h < 30):.0%}, 30-60 {np.mean((h >= 30) & (h < 60)):.0%}, "
              f">=60 {np.mean(h >= 60):.0%}")
    print(f"-> {DATA_DIR}/images/mot17 et mot17val")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage : python src/prepare_mot17.py /chemin/vers/MOT17")
    main(sys.argv[1])
