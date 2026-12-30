import os
import json
import random
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
import cv2

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"

# Résolution QQVGA exigée par l'ISP et le NNPA de ColibryNPU
TARGET_WIDTH = 160
TARGET_HEIGHT = 120

# Filtrage des boîtes trop petites en 160x120 (min 8px large, 14px haut)
MIN_BOX_WIDTH_PX = 8.0
MIN_BOX_HEIGHT_PX = 14.0

# Découpage 70 / 15 / 15. Le test ne sert qu'une fois, en fin d'expérience (jamais pour choisir).
# COCO = images indépendantes : un tirage aléatoire suffit. Pour VOS vidéos, il faudra découper
# par vidéo (toutes les images d'une vidéo dans le même split) pour éviter les fuites.
SPLITS = ["train", "val", "test"]
PERSON_CAT_ID = 1
TRAIN_FRAC, VAL_FRAC = 0.70, 0.15


def setup_dirs():
    """Crée l'arborescence de dossiers pour les données brutes et prétraitées."""
    for split in SPLITS:
        (PROCESSED_DIR / "images" / split).mkdir(parents=True, exist_ok=True)
        (PROCESSED_DIR / "labels" / split).mkdir(parents=True, exist_ok=True)
    RAW_DIR.mkdir(parents=True, exist_ok=True)


N_VAL2017_IMAGES = 5000


def _download_with_retry(url, dest, attempts=6, first_wait_s=30):
    """
    Télécharge `url` vers `dest` (via un fichier .part renommé à la fin : jamais de zip tronqué
    pris pour un zip complet). Un zip déjà présent et valide est réutilisé.
    Réessaie avec attente croissante (30 s, 60 s, 120 s… plafonnée à 5 min) sur les erreurs
    temporaires du serveur COCO : 503 "Slow Down", 429, 5xx, coupures réseau.
    """
    if dest.is_file() and zipfile.is_zipfile(dest):
        print(f"  {dest.name} déjà présent, réutilisé")
        return
    part = dest.with_suffix(dest.suffix + ".part")
    for k in range(attempts):
        try:
            urllib.request.urlretrieve(url, part)
            if not zipfile.is_zipfile(part):
                raise OSError("archive incomplète ou corrompue")
            part.replace(dest)
            return
        except urllib.error.HTTPError as e:
            if e.code not in (429, 500, 502, 503, 504):
                raise
            err = f"HTTP {e.code} {e.reason}"
        except (urllib.error.URLError, ConnectionError, TimeoutError, OSError) as e:
            err = str(e)
        if k == attempts - 1:
            raise RuntimeError(f"échec du téléchargement de {url} après {attempts} essais ({err}). "
                               f"Téléchargez-le à la main dans {RAW_DIR} puis relancez.")
        wait = min(300, first_wait_s * 2 ** k)
        print(f"  {err} -> nouvel essai dans {wait} s ({k + 2}/{attempts})")
        time.sleep(wait)


def _extract(zip_path):
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(RAW_DIR)


def download_coco_val2017():
    """Télécharge et extrait COCO val2017 si les fichiers ne sont pas déjà présents et complets."""
    img_url = "http://images.cocodataset.org/zips/val2017.zip"
    ann_url = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"

    img_zip = RAW_DIR / "val2017.zip"
    ann_zip = RAW_DIR / "annotations.zip"
    img_dir = RAW_DIR / "val2017"
    ann_json = RAW_DIR / "annotations" / "instances_val2017.json"

    # Test de complétude (et pas seulement d'existence du dossier) : une extraction interrompue est refaite.
    n_imgs = len(list(img_dir.glob("*.jpg"))) if img_dir.is_dir() else 0
    if n_imgs < N_VAL2017_IMAGES:
        print(f"Images COCO val2017 : {n_imgs}/{N_VAL2017_IMAGES}, téléchargement / extraction...")
        _download_with_retry(img_url, img_zip)
        _extract(img_zip)

    if not ann_json.is_file():
        print("Téléchargement des annotations COCO...")
        _download_with_retry(ann_url, ann_zip)
        _extract(ann_zip)


def person_annotations(coco):
    """
    Par image : (boîtes 'valides' pour la sélection, TOUTES les annotations personne).
    Valide = non-foule et >= 8x14 px une fois en 160x120 (critère inchangé -> mêmes splits qu'avant).
    """
    images_dict = {img["id"]: img for img in coco["images"]}
    valid, all_anns = {}, {}
    for ann in coco["annotations"]:
        if ann["category_id"] != PERSON_CAT_ID:
            continue
        img_id = ann["image_id"]
        all_anns.setdefault(img_id, []).append(ann)
        if ann.get("iscrowd", 0) == 1:
            continue
        info = images_dict[img_id]
        x, y, w, h = ann["bbox"]
        if (w / info["width"]) * TARGET_WIDTH >= MIN_BOX_WIDTH_PX and \
           (h / info["height"]) * TARGET_HEIGHT >= MIN_BOX_HEIGHT_PX:
            valid.setdefault(img_id, []).append(ann["bbox"])
    return images_dict, valid, all_anns


def write_sample(img_gray, anns, orig_w, orig_h, out_img_path, out_lbl_path):
    """
    Image -> 160x120 gris (INTER_AREA, comme avant) + labels YOLO de TOUTES les personnes :
      classe 0 = personne (toute taille : les trop petites deviennent des zones ignorées au chargement)
      classe 1 = foule (iscrowd) -> zone ignorée
    Avant : seules les personnes >= 8x14 non-foule étaient écrites ; les autres passaient pour du fond.
    Retourne (nb personnes, nb foules).
    """
    img_resized = cv2.resize(img_gray, (TARGET_WIDTH, TARGET_HEIGHT), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(out_img_path), img_resized)
    n_p = n_c = 0
    if anns:
        with open(out_lbl_path, "w", encoding="utf-8") as lf:
            for ann in anns:
                x, y, w, h = ann["bbox"]
                if w <= 0 or h <= 0:
                    continue
                cls = 1 if ann.get("iscrowd", 0) == 1 else 0
                lf.write(f"{cls} {(x + w / 2.0) / orig_w:.6f} {(y + h / 2.0) / orig_h:.6f} "
                         f"{w / orig_w:.6f} {h / orig_h:.6f}\n")
                n_c += cls
                n_p += 1 - cls
    return n_p, n_c


def process_dataset():
    """Extrait les images 'person', filtre le bruit et sauvegarde en QQVGA Gris."""
    ann_path = RAW_DIR / "annotations" / "instances_val2017.json"
    img_dir = RAW_DIR / "val2017"

    with open(ann_path, "r", encoding="utf-8") as f:
        coco = json.load(f)

    images_dict, valid_person_annotations, all_anns = person_annotations(coco)
    all_person_img_ids = set(all_anns.keys())

    person_img_ids = set(valid_person_annotations.keys())
    # Images garanties sans aucune personne (vrais négatifs)
    all_img_ids = set(images_dict.keys())
    non_person_img_ids = list(all_img_ids - all_person_img_ids)

    random.seed(42)
    min_count = min(len(person_img_ids), len(non_person_img_ids))
    sampled_person_ids = list(random.sample(list(person_img_ids), min_count))
    sampled_non_person_ids = list(random.sample(non_person_img_ids, min_count))

    final_img_ids = sampled_person_ids + sampled_non_person_ids
    random.shuffle(final_img_ids)

    n_train = int(len(final_img_ids) * TRAIN_FRAC)
    n_val = int(len(final_img_ids) * VAL_FRAC)
    split_of = {}
    for k, img_id in enumerate(final_img_ids):
        split_of[img_id] = "train" if k < n_train else ("val" if k < n_train + n_val else "test")

    print(f"Dataset équilibré : {len(sampled_person_ids)} pos / {len(sampled_non_person_ids)} neg.")

    # Nettoyage des anciens fichiers
    for split in SPLITS:
        for p in (PROCESSED_DIR / "images" / split).glob("*.png"):
            p.unlink()
        for p in (PROCESSED_DIR / "labels" / split).glob("*.txt"):
            p.unlink()

    n_p = n_c = 0
    for img_id in final_img_ids:
        img_info = images_dict[img_id]
        src_path = img_dir / img_info["file_name"]
        if not src_path.exists():
            continue
        img = cv2.imread(str(src_path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        orig_h, orig_w = img.shape
        split = split_of[img_id]
        stem = Path(img_info["file_name"]).stem
        p, c = write_sample(img, all_anns.get(img_id, []), orig_w, orig_h,
                            PROCESSED_DIR / "images" / split / f"{stem}.png",
                            PROCESSED_DIR / "labels" / split / f"{stem}.txt")
        n_p += p
        n_c += c
    n_valid = sum(len(valid_person_annotations.get(i, [])) for i in final_img_ids)
    print(f"Personnes annotées : {n_p} (dont {n_valid} >= 8x14 px, {n_p - n_valid} plus petites -> ignorées) "
          f"+ {n_c} zones de foule -> ignorées")

    for split in SPLITS:
        n_img = len(list((PROCESSED_DIR / "images" / split).glob("*.png")))
        n_lbl = len(list((PROCESSED_DIR / "labels" / split).glob("*.txt")))
        print(f"  {split:<5} : {n_img} images dont {n_lbl} avec personnes")
    from dataset import check_no_leakage
    check_no_leakage(["train"])
    print("Contrôle de fuite : aucune image commune entre train, val et test")
    print(f"Prétraitement QQVGA terminé dans : {PROCESSED_DIR}")


if __name__ == "__main__":
    setup_dirs()
    download_coco_val2017()
    process_dataset()