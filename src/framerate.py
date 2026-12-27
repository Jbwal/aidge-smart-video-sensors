import time import numpy as np

class FPSMonitor: """ Mesure le framerate d'une chaîne de traitement d'images.

Indicateurs :
    - FPS moyen
    - FPS minimal
    - FPS maximal
    - Nombre d'images traitées
    - Temps total de traitement
"""

def __init__(self):
    self.timestamps = []

def start(self):
    """Initialise la mesure."""
    self.timestamps = []
    self.timestamps.append(time.perf_counter())

def update(self):
    """Enregistre le traitement d'une nouvelle image."""
    self.timestamps.append(time.perf_counter())

def results(self):

    if len(self.timestamps) < 2:
        raise RuntimeError("Pas assez de mesures")

    elapsed = self.timestamps[-1] - self.timestamps[0]

    if elapsed <= 0:
        raise RuntimeError("Durée de mesure invalide")

    frames = len(self.timestamps) - 1

    intervals = np.diff(self.timestamps)

    if np.any(intervals <= 0):
        raise RuntimeError("Intervalle temporel invalide")

    fps_mean = frames / elapsed

    return {
        "fps_mean": float(fps_mean),
        "fps_min": float(1 / np.max(intervals)),
        "fps_max": float(1 / np.min(intervals)),
        "frames": frames,
        "elapsed_seconds": float(elapsed)
    }
