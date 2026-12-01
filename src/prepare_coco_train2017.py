"""
Sous-ensemble de COCO train2017 au format du projet (160x120 gris + labels YOLO), pour E-004.

    python src/prepare_coco_train2017.py                 # 15 000 images avec personnes + 4 000 sans
    N_POS=3000 N_NEG=800 python src/prepare_coco_train2017.py   # essai rapide
Relançable : les images déjà traitées sont sautées (reprise après coupure ou erreur 503).

Pourquoi pas le zip complet : train2017.zip fait 18 Go. Ici on télécharge seulement les images
retenues, une par une (coco_url des annotations), et on ne garde que la version 160x120 (~15 ko).
Compter ~3 Go de trafic et 30 à 60 min selon le débit et les limitations du serveur.

Sélection (orientée vers le scénario « file indienne, caméra fixe ») :
  positives : au moins une personne non-foule de >= MIN_SCENARIO_H px de haut en 160x120,
              aucune zone de foule, au plus MAX_PERSONS personnes >= 8x14 px ;
  négatives : aucune annotation de personne.
Les personnes plus petites restent annotées et deviennent des zones ignorées (comme pour val2017).
Pas de fuite : train2017 et val2017 sont disjoints par construction ; val / test ne changent pas.

Prérequis : data/raw/annotations/instances_train2017.json (dans annotations_trainval2017.zip,
déjà téléchargé pour val2017). Le charger demande ~2-3 Go de RAM.
"""
import json
import os
import random
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np

from prepare_dataset import (RAW_DIR, PROCESSED_DIR, TARGET_HEIGHT, person_annotations, write_sample)

SPLIT = "train2017"
N_POS = int(os.environ.get("N_POS", 15000))
N_NEG = int(os.environ.get("N_NEG", 4000))
MIN_SCENARIO_H = 30.0      # px en 160x120 (~1/4 de la hauteur d'image)
MAX_PERSONS = 6
N_THREADS = int(os.environ.get("N_THREADS", 4))
SEED = 0


def select(coco):
    images_dict, valid, all_anns = person_annotations(coco)
    pos = []
    for img_id, anns in all_anns.items():
        info = images_dict[img_id]
        if any(a.get("iscrowd", 0) for a in anns) or len(valid.get(img_id, [])) > MAX_PERSONS:
            continue
        if any(a["bbox"][3] / info["height"] * TARGET_HEIGHT >= MIN_SCENARIO_H for a in anns):
            pos.append(img_id)
    neg = [i for i in images_dict if i not in all_anns]
    rng = random.Random(SEED)
    pos = rng.sample(sorted(pos), min(N_POS, len(pos)))
    neg = rng.sample(sorted(neg), min(N_NEG, len(neg)))
    print(f"Candidates : {len(pos)} positives retenues, {len(neg)} négatives retenues")
    return images_dict, all_anns, pos + neg


def fetch(url, attempts=6):
    for k in range(attempts):
        try:
            with urllib.request.urlopen(url, timeout=30) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code not in (429, 500, 502, 503, 504):
                raise
        except (urllib.error.URLError, ConnectionError, TimeoutError, OSError):
            pass
        time.sleep(min(120, 5 * 2 ** k))
    raise RuntimeError(f"échec après {attempts} essais : {url}")


def process_one(info, anns):
    stem = Path(info["file_name"]).stem
    out_img = PROCESSED_DIR / "images" / SPLIT / f"{stem}.png"
    if out_img.is_file():
        return "déjà fait"
    img = cv2.imdecode(np.frombuffer(fetch(info["coco_url"]), np.uint8), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise RuntimeError(f"image illisible : {info['coco_url']}")
    h, w = img.shape
    write_sample(img, anns, w, h, out_img, PROCESSED_DIR / "labels" / SPLIT / f"{stem}.txt")
    return "ok"


def main():
    ann_path = RAW_DIR / "annotations" / "instances_train2017.json"
    if not ann_path.is_file():
        raise SystemExit(f"{ann_path} absent : il est dans annotations_trainval2017.zip (cf. prepare_dataset.py)")
    (PROCESSED_DIR / "images" / SPLIT).mkdir(parents=True, exist_ok=True)
    (PROCESSED_DIR / "labels" / SPLIT).mkdir(parents=True, exist_ok=True)
    print("Lecture des annotations train2017 (~1 min)...")
    with open(ann_path, "r", encoding="utf-8") as f:
        coco = json.load(f)
    images_dict, all_anns, ids = select(coco)
    del coco

    t0, done, failed, skipped = time.time(), 0, [], 0
    with ThreadPoolExecutor(max_workers=N_THREADS) as ex:
        futs = {ex.submit(process_one, images_dict[i], all_anns.get(i, [])): i for i in ids}
        for k, fut in enumerate(as_completed(futs), 1):
            try:
                skipped += fut.result() == "déjà fait"
                done += 1
            except Exception as e:
                failed.append((futs[fut], str(e)[:120]))
            if k % 500 == 0 or k == len(ids):
                rate = k / max(1e-6, time.time() - t0)
                print(f"  {k}/{len(ids)} ({skipped} déjà faites, {len(failed)} échecs) "
                      f"- {rate:.1f} img/s, reste ~{(len(ids) - k) / max(rate, 1e-6) / 60:.0f} min")
    n_img = len(list((PROCESSED_DIR / "images" / SPLIT).glob("*.png")))
    n_lbl = len(list((PROCESSED_DIR / "labels" / SPLIT).glob("*.txt")))
    print(f"{SPLIT} : {n_img} images dont {n_lbl} avec personnes ; {len(failed)} échecs"
          + (" -> relancez le script pour les reprendre" if failed else ""))


if __name__ == "__main__":
    main()
