import random
import re
import shutil
from pathlib import Path
import cv2
import numpy as np
from ultralytics import YOLO


def simulate_low_power_sensor(gray_160x120: np.ndarray, add_noise: bool = True) -> np.ndarray:
    """Simule la dynamique réduite et le bruit d'un capteur basse consommation."""
    img = gray_160x120.astype(np.float32) / 255.0

    # Légère compression de dynamique (perte de détails dans les hautes/basses lumières)
    img = np.clip((img - 0.5) * 0.92 + 0.5, 0.0, 1.0)

    if add_noise:
        # Bruit de lecture capteur léger
        noise = np.random.normal(0.0, 0.02, img.shape).astype(np.float32)
        img = np.clip(img + noise, 0.0, 1.0)

    return (img * 255.0).astype(np.uint8)


def center_crop_4_3(frame: np.ndarray) -> np.ndarray:
    """Recadre au ratio 4:3 (celui du QQVGA 160x120) avant redimensionnement."""
    h, w = frame.shape[:2]
    target_ratio = 4 / 3
    current_ratio = w / h

    if current_ratio > target_ratio:
        new_w = int(h * target_ratio)
        offset = (w - new_w) // 2
        return frame[:, offset:offset + new_w]
    elif current_ratio < target_ratio:
        new_h = int(w / target_ratio)
        offset = (h - new_h) // 2
        return frame[offset:offset + new_h, :]
    return frame


def sanitize_name(name: str) -> str:
    """Supprime les espaces et caractères spéciaux des noms de fichiers."""
    return re.sub(r"[^a-zA-Z0-9_-]", "_", name)




def process_video_to_qqvga(
    video_path: Path,
    img_output_dir: Path,
    lbl_output_dir: Path,
    model: YOLO,
    target_fps: float = 2.0,
    simulate_sensor: bool = True,
    conf_thres: float = 0.35,
    min_box_px: int = 8,
) -> tuple[int, int]:
    """Génère les images QQVGA et les pré-annotations YOLO depuis la frame HD 4:3."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"[ERREUR] Impossible d'ouvrir la vidéo : {video_path.name}")
        return 0, 0

    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frame_interval = max(1, int(round(src_fps / target_fps)))
    clean_stem = sanitize_name(video_path.stem)

    frame_idx = 0
    saved_idx = 0
    total_boxes = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % frame_interval == 0:
            # 1. Recadrage 4:3 en HD (avant gris et downscaling)
            cropped_hd = center_crop_4_3(frame)

            # 2. Détection de la classe 0 ("person" dans COCO) sur l'image couleur HD
            results = model.predict(
                source=cropped_hd,
                classes=[0],
                conf=conf_thres,
                verbose=False,
            )

            label_lines = []
            for xywhn in results[0].boxes.xywhn.cpu().numpy():
                xc, yc, w, h = [float(np.clip(v, 0.0, 1.0)) for v in xywhn]

                # Filtrer les boîtes trop petites pour être exploitables en 160x120
                if (w * 160) < min_box_px or (h * 120) < min_box_px:
                    continue

                label_lines.append(f"0 {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}")

            # 3. Conversion en gris et réduction QQVGA 160x120
            gray = cv2.cvtColor(cropped_hd, cv2.COLOR_BGR2GRAY)
            qqvga = cv2.resize(gray, (160, 120), interpolation=cv2.INTER_AREA)

            if simulate_sensor:
                qqvga = simulate_low_power_sensor(qqvga, add_noise=True)

            # 4. Sauvegarde miroir PNG + TXT (TXT vide si 0 personne)
            stem = f"{clean_stem}_{saved_idx:05d}"
            cv2.imwrite(str(img_output_dir / f"{stem}.png"), qqvga)
            (lbl_output_dir / f"{stem}.txt").write_text("\n".join(label_lines), encoding="utf-8")

            total_boxes += len(label_lines)
            saved_idx += 1

        frame_idx += 1

    cap.release()
    return saved_idx, total_boxes


def build_qqvga_dataset(
    raw_videos_dir: Path,
    dataset_dir: Path,
    target_fps: float = 2.0,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    simulate_sensor: bool = True,
    clean_existing: bool = True,
    seed: int = 42,
    model_weights: str = "yolov8m.pt",
):
    valid_exts = {".mp4", ".avi", ".mov", ".mkv"}
    videos = sorted([
        v for v in raw_videos_dir.iterdir()
        if v.is_file() and v.suffix.lower() in valid_exts
    ])

    if not videos:
        print(f"Aucune vidéo trouvée dans {raw_videos_dir}")
        return

    # 1. Chargement UNIQUE du modèle YOLO (avant la boucle sur les vidéos)
    print(f"Chargement du modèle {model_weights}...")
    model = YOLO(model_weights)

    # 2. Nettoyage éventuel de l'ancien dossier dataset
    if clean_existing and dataset_dir.exists():
        shutil.rmtree(dataset_dir)

    for split in ("train", "val", "test"):
        (dataset_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (dataset_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    # 3. Répartition par vidéo entière
    random.seed(seed)
    random.shuffle(videos)

    total_videos = len(videos)
    if total_videos < 3:
        print(f"[ATTENTION] Seulement {total_videos} vidéo(s) : tout va dans 'train'.")
        splits = {"train": videos, "val": [], "test": []}
    else:
        n_test = max(1, int(round(total_videos * test_ratio)))
        n_val = max(1, int(round(total_videos * val_ratio)))
        if n_test + n_val >= total_videos:
            n_test, n_val = 1, 1

        splits = {
            "test": videos[:n_test],
            "val": videos[n_test:n_test + n_val],
            "train": videos[n_test + n_val:],
        }

    # 4. Extraction + pré-annotation
    print(f"Traitement de {total_videos} vidéos vers {dataset_dir.resolve()} :\n")
    for split_name in ("train", "val", "test"):
        split_videos = splits[split_name]
        total_frames = 0
        total_boxes = 0

        out_img_dir = dataset_dir / "images" / split_name
        out_lbl_dir = dataset_dir / "labels" / split_name  # <- créé ici

        for video in split_videos:
            # <- on passe out_img_dir, out_lbl_dir et model à la fonction
            count, n_boxes = process_video_to_qqvga(
                video_path=video,
                img_output_dir=out_img_dir,
                lbl_output_dir=out_lbl_dir,
                model=model,
                target_fps=target_fps,
                simulate_sensor=simulate_sensor,
            )
            total_frames += count
            total_boxes += n_boxes
            print(f"  [{split_name.upper():5}] {video.name} -> {count} frames, {n_boxes} boîtes")

        print(f"=> Total {split_name} : {len(split_videos)} vidéo(s), {total_frames} images, {total_boxes} boîtes\n")

if __name__ == "__main__":
# 1. Localise automatiquement la racine du projet par rapport à l'emplacement du script
    SCRIPT_DIR = Path(__file__).resolve().parent
    PROJECT_ROOT = SCRIPT_DIR.parent  # Retirer un .parent si le script est déjà à la racine

    # 2. Définit les chemins relatifs à partir de la racine du projet
    RAW_VIDEOS_DIR = PROJECT_ROOT / "data" / "raw" / "videos"
    DATASET_DIR = PROJECT_ROOT / "data" / "raw" / "test"

    # Vérification explicite pour aider les collaborateurs si le dossier manque
    if not RAW_VIDEOS_DIR.exists():
        raise FileNotFoundError(
            f"Dossier vidéo introuvable : {RAW_VIDEOS_DIR}\n"
            f"Vérifiez que les vidéos sont bien placées dans ce chemin relatif."
        )

    build_qqvga_dataset(
        raw_videos_dir=RAW_VIDEOS_DIR,
        dataset_dir=DATASET_DIR,
        target_fps=2.0,
        val_ratio=0.15,
        test_ratio=0.15,
        simulate_sensor=True,
        clean_existing=True,
    )