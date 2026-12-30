"""
CAVIAR (Set 1 INRIA + Set 2 Lisbonne) -> format du projet (160x120 gris + labels YOLO).

    python src/prepare_caviar.py /chemin/vers/caviar
    VAL_SCENARIOS=WalkByShop1,OneLeaveShop1 python src/prepare_caviar.py /chemin/vers/caviar

Entrée : un dossier par clip, contenant le XML de vérité terrain (*gt.xml) et les images, soit en JPEG
(dossier décompressé), soit dans l'archive .tar.gz d'origine (lue directement, sans la décompresser).

Splits produits (dans data/processed/) :
  caviar     entraînement
  caviarval  validation « couloir » : scénarios ENTIERS tenus à part, avec leurs deux vues
             (WalkByShop1cor et WalkByShop1front filment le même instant -> même split, sinon fuite)

Conversion :
  - 384x288 = 4:3 : réduit en 160x120 sans déformation ni découpe ;
  - ~1,6 image par seconde de vidéo (1 sur FRAME_STRIDE=16 à 25 fps) : les voisines sont quasi identiques,
    et CAVIAR ne doit pas peser plus que le reste du mélange (~13 000 images attendues) ;
  - entraînement : l'image entière + N_ZOOM découpes 4:3 zoomées (une personne à 45-100 px de haut) ;
    validation : l'image entière seulement (le vrai champ de la caméra) ;
  - objets CAVIAR = personnes, sauf rôle d'objet abandonné (bag, object, luggage) ou boîte plus large
    que haute (personne allongée, sac) -> zone ignorée ; groupes -> zone ignorée ;
  - images sans aucun objet annoté -> images vides (exemples négatifs, ce qui manque contre les parasites).
Format XML (CVML) : dataset/frame[@number]/objectlist/object/box[@xc,@yc,@w,@h] + hypothesis/role ;
                    frame/grouplist/group/box. Les numéros de frame commencent à 0.
Licence : CC BY-SA, citer le projet EC CAVIAR (IST 2001 37540) et http://homepages.inf.ed.ac.uk/rbf/CAVIAR/
"""
import hashlib
import os
import random
import re
import shutil
import sys
import tarfile
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

from config import DATA_DIR, IMAGE_HEIGHT, IMAGE_WIDTH

FRAME_STRIDE = int(os.environ.get("FRAME_STRIDE", 16))
N_ZOOM = int(os.environ.get("N_ZOOM", 1))
VAL_FRACTION = float(os.environ.get("VAL_FRACTION", 0.15))
VAL_SCENARIOS = [s for s in os.environ.get("VAL_SCENARIOS", "").split(",") if s]
TARGET_H = (45.0, 100.0)
NON_PERSON_ROLE = re.compile(r"bag|object|luggage|item", re.I)
SEED = 0


# ----------------------------------------------------------------------------- lecture
def scenario_of(clip_name):
    """WalkByShop1cor / WalkByShop1front -> WalkByShop1 ; Walk1 -> Walk1."""
    return re.sub(r"(cor|front)$", "", clip_name, flags=re.I)


def parse_gt(xml_path):
    """frame -> liste (box xyxy, is_person) ; + compteur des rôles rencontrés."""
    root = ET.parse(xml_path).getroot()
    frames, roles = {}, Counter()
    for fr in root.iter("frame"):
        objs = []
        for obj in fr.iter("object"):
            box = obj.find("box")
            if box is None:
                continue
            xc, yc, w, h = (float(box.get(k)) for k in ("xc", "yc", "w", "h"))
            role = obj.findtext(".//role", default="").strip()
            roles[role] += 1
            is_person = not NON_PERSON_ROLE.search(role) and w <= h
            objs.append(([xc - w / 2, yc - h / 2, xc + w / 2, yc + h / 2], is_person))
        for grp in fr.iter("group"):
            box = grp.find("box")
            if box is not None:
                xc, yc, w, h = (float(box.get(k)) for k in ("xc", "yc", "w", "h"))
                objs.append(([xc - w / 2, yc - h / 2, xc + w / 2, yc + h / 2], False))
        frames[int(fr.get("number"))] = objs
    if not frames:
        raise SystemExit(f"{xml_path} : aucun élément <frame> -> format inattendu")
    return frames, roles


def trailing_int(name):
    m = re.search(r"(\d+)\D*$", name)
    return int(m.group(1)) if m else None


class ClipImages:
    """Accès aux images d'un clip par numéro de frame, depuis des JPEG ou un .tar.gz."""

    def __init__(self, clip_dir):
        jpgs = sorted(p for p in Path(clip_dir).rglob("*.jp*g"))
        tars = sorted(Path(clip_dir).glob("*.tar.gz")) + sorted(Path(clip_dir).glob("*.tgz"))
        self.tar, self.items = None, {}
        if jpgs:
            entries = [(trailing_int(p.stem), p) for p in jpgs]
        elif tars:
            self.tar = tarfile.open(tars[0], "r:gz")
            members = [m for m in self.tar.getmembers() if m.isfile() and re.search(r"\.jpe?g$", m.name, re.I)]
            entries = [(trailing_int(Path(m.name).stem), m) for m in members]
        else:
            raise SystemExit(f"{clip_dir} : ni JPEG ni .tar.gz")
        nums = [n for n, _ in entries if n is not None]
        self.offset = min(nums) if nums else 0        # images numérotées à partir de 0 ou de 1
        self.items = {n - self.offset: e for n, e in entries if n is not None}

    def __len__(self):
        return len(self.items)

    def read(self, frame):
        e = self.items.get(frame)
        if e is None:
            return None
        if self.tar is None:
            return cv2.imread(str(e), cv2.IMREAD_GRAYSCALE)
        data = self.tar.extractfile(e).read()
        return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)


# ----------------------------------------------------------------------------- écriture
def windows(objs, im_w, im_h, rng, with_zoom):
    """Fenêtres 4:3 [x0, y0, cw, ch] : l'image entière, puis N_ZOOM découpes centrées sur une personne."""
    ch = min(im_h, im_w * 3 / 4)
    out = [[(im_w - ch * 4 / 3) / 2, (im_h - ch) / 2, ch * 4 / 3, ch]]
    persons = [b for b, ok in objs if ok]
    for _ in range(N_ZOOM if with_zoom else 0):
        if not persons:
            break
        b = persons[rng.randrange(len(persons))]
        ch = min(im_h, im_w * 3 / 4, (b[3] - b[1]) * IMAGE_HEIGHT / rng.uniform(*TARGET_H))
        if ch >= im_h * 0.95:                          # pas de zoom utile : personne déjà grande
            continue
        cw = ch * 4 / 3
        xc = (b[0] + b[2]) / 2 + rng.uniform(-0.3, 0.3) * cw
        yc = (b[1] + b[3]) / 2 + rng.uniform(-0.2, 0.2) * ch
        out.append([float(np.clip(xc - cw / 2, 0, im_w - cw)), float(np.clip(yc - ch / 2, 0, im_h - ch)), cw, ch])
    return out


def write_window(img, objs, win, out_img, out_lbl):
    x0, y0, cw, ch = win
    crop = img[int(round(y0)):int(round(y0 + ch)), int(round(x0)):int(round(x0 + cw))]
    cv2.imwrite(str(out_img), cv2.resize(crop, (IMAGE_WIDTH, IMAGE_HEIGHT), interpolation=cv2.INTER_AREA))
    sx, sy = IMAGE_WIDTH / cw, IMAGE_HEIGHT / ch
    lines, heights = [], []
    for b, ok in objs:
        full = max(1e-6, (b[2] - b[0]) * (b[3] - b[1]))
        c = [max(b[0], x0), max(b[1], y0), min(b[2], x0 + cw), min(b[3], y0 + ch)]
        if c[2] - c[0] <= 1 or c[3] - c[1] <= 1:
            continue
        cls = 0 if ok and (c[2] - c[0]) * (c[3] - c[1]) / full >= 0.5 else 1
        x1, y1, x2, y2 = (c[0] - x0) * sx, (c[1] - y0) * sy, (c[2] - x0) * sx, (c[3] - y0) * sy
        if cls == 0:
            heights.append(y2 - y1)
        lines.append(f"{cls} {(x1 + x2) / 2 / IMAGE_WIDTH:.6f} {(y1 + y2) / 2 / IMAGE_HEIGHT:.6f} "
                     f"{(x2 - x1) / IMAGE_WIDTH:.6f} {(y2 - y1) / IMAGE_HEIGHT:.6f}")
    if lines:
        out_lbl.write_text("\n".join(lines) + "\n")
    return heights


def choose_val(scenarios):
    if VAL_SCENARIOS:
        missing = set(VAL_SCENARIOS) - set(scenarios)
        if missing:
            raise SystemExit(f"VAL_SCENARIOS inconnus : {sorted(missing)} ; disponibles : {sorted(scenarios)}")
        return set(VAL_SCENARIOS)
    # tirage stable (indépendant de l'ordre des dossiers) : ~VAL_FRACTION des scénarios
    ranked = sorted(scenarios, key=lambda s: hashlib.md5(s.encode()).hexdigest())
    return set(ranked[:max(1, round(len(ranked) * VAL_FRACTION))])


def main(root):
    clips = sorted(d for d in Path(root).rglob("*") if d.is_dir() and any(d.glob("*gt.xml")))
    if not clips:
        raise SystemExit(f"aucun dossier contenant un *gt.xml sous {root}")
    by_scen = defaultdict(list)
    for d in clips:
        by_scen[scenario_of(d.name)].append(d)
    val_scen = choose_val(by_scen)
    for split in ("caviar", "caviarval"):
        for sub in ("images", "labels"):
            p = DATA_DIR / sub / split
            if p.exists():
                shutil.rmtree(p)
            p.mkdir(parents=True)

    rng = random.Random(SEED)
    stats, heights, roles_all = defaultdict(Counter), defaultdict(list), Counter()
    for scen, dirs in sorted(by_scen.items()):
        split = "caviarval" if scen in val_scen else "caviar"
        for d in dirs:
            frames, roles = parse_gt(sorted(d.glob("*gt.xml"))[0])
            roles_all.update(roles)
            imgs = ClipImages(d)
            if abs(len(imgs) - len(frames)) > 5:
                print(f"  ATTENTION {d.name} : {len(imgs)} images pour {len(frames)} frames annotées")
            for fr in range(0, max(frames) + 1, FRAME_STRIDE):
                img = imgs.read(fr)
                if img is None or fr not in frames:
                    continue
                objs = frames[fr]
                for k, win in enumerate(windows(objs, img.shape[1], img.shape[0], rng, split == "caviar")):
                    stem = f"{d.name}_{fr:05d}_{k}"
                    h = write_window(img, objs, win, DATA_DIR / "images" / split / f"{stem}.png",
                                     DATA_DIR / "labels" / split / f"{stem}.txt")
                    stats[split]["images"] += 1
                    stats[split]["vides"] += not objs
                    heights[split] += h
        print(f"{scen:<28} -> {split:<9} ({', '.join(x.name for x in dirs)})")
    print(f"Rôles rencontrés : {dict(roles_all.most_common(12))}")
    for split, c in stats.items():
        h = np.array(heights[split]) if heights[split] else np.zeros(1)
        print(f"{split:<9} : {c['images']} images 160x120 ({c['vides']} vides), {len(heights[split])} personnes "
              f"| hauteur px : <30 {np.mean(h < 30):.0%}, 30-60 {np.mean((h >= 30) & (h < 60)):.0%}, "
              f">=60 {np.mean(h >= 60):.0%}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage : python src/prepare_caviar.py /chemin/vers/caviar")
    main(sys.argv[1])
