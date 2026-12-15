import random
import re
import shutil
from pathlib import Path
import cv2
import numpy as np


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
    output_dir: Path,
    target_fps: float = 2.0,
    simulate_sensor: bool = True,
) -> int:
    """Extrait les frames d'une vidéo en QQVGA niveaux de gris et retourne le nombre d'images sauvées."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"[ERREUR] Impossible d'ouvrir la vidéo : {video_path.name}")
        return 0

    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frame_interval = max(1, int(round(src_fps / target_fps)))
    clean_stem = sanitize_name(video_path.stem)

    frame_idx = 0
    saved_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % frame_interval == 0:
            cropped = center_crop_4_3(frame)
            gray = cv2.cvtColor(cropped, cv2.COLOR_BGR2GRAY)
            qqvga = cv2.resize(gray, (160, 120), interpolation=cv2.INTER_AREA)

            if simulate_sensor:
                qqvga = simulate_low_power_sensor(qqvga, add_noise=True)

            filename = output_dir / f"{clean_stem}_{saved_idx:05d}.png"
            cv2.imwrite(str(filename), qqvga)
            saved_idx += 1

        frame_idx += 1

    cap.release()
    return saved_idx


def build_qqvga_dataset(
    raw_videos_dir: Path,
    dataset_dir: Path,
    target_fps: float = 2.0,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    simulate_sensor: bool = True,
    clean_existing: bool = True,
    seed: int = 42,
):
    valid_exts = {".mp4", ".avi", ".mov", ".mkv"}
    videos = sorted([
        v for v in raw_videos_dir.iterdir()
        if v.is_file() and v.suffix.lower() in valid_exts
    ])

    if not videos:
        print(f"Aucune vidéo trouvée dans {raw_videos_dir}")
        return

    # 1. Nettoyage de l'ancien dossier dataset pour éviter les doublons
    if clean_existing and dataset_dir.exists():
        shutil.rmtree(dataset_dir)

    for split in ("train", "val", "test"):
        (dataset_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (dataset_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    # 2. Répartition par vidéo entière (jamais frame par frame)
    random.seed(seed)
    random.shuffle(videos)

    total_videos = len(videos)
    if total_videos < 3:
        print(f"[ATTENTION] Seulement {total_videos} vidéo(s) trouvée(s) : tout est placé dans 'train'.")
        print("Filmez au moins 2 autres courtes vidéos dans un lieu/éclairage différent pour 'val' et 'test'.")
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

    # 3. Extraction et bilan
    print(f"Traitement de {total_videos} vidéos vers {dataset_dir.resolve()} :\n")
    for split_name in ("train", "val", "test"):
        split_videos = splits[split_name]
        total_frames = 0
        out_img_dir = dataset_dir / "images" / split_name

        for video in split_videos:
            count = process_video_to_qqvga(
                video_path=video,
                output_dir=out_img_dir,
                target_fps=target_fps,
                simulate_sensor=simulate_sensor,
            )
            total_frames += count
            print(f"  [{split_name.upper():5}] {video.name} -> {count} frames")

        print(f"=> Total {split_name} : {len(split_videos)} vidéo(s), {total_frames} images\n")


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