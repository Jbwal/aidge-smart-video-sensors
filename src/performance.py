import time import numpy as np

class PerformanceMonitor: """ Mesure les performances temporelles d'une fonction d'inférence.

Indicateurs :
    - Latence moyenne (ms)
    - Latence minimale (ms)
    - Latence maximale (ms)
    - Écart-type (ms)
    - Débit d'inférence (inférences/s)

Attention :
    Pour mesurer le NPU, inference_fn doit déclencher
    une véritable inférence sur la ColibryNPU.
"""

def __init__(self, warmup=10, iterations=100):

    if warmup < 0:
        raise ValueError("warmup doit être positif ou nul")

    if iterations <= 0:
        raise ValueError("iterations doit être supérieur à zéro")

    self.warmup = warmup
    self.iterations = iterations
    self.latencies = []

def measure(self, inference_fn, *args, **kwargs):

    self.latencies = []

    # Phase de warmup
    for _ in range(self.warmup):
        inference_fn(*args, **kwargs)

    # Phase de mesure
    for _ in range(self.iterations):

        start = time.perf_counter()

        inference_fn(*args, **kwargs)

        end = time.perf_counter()

        latency_ms = (end - start) * 1000

        self.latencies.append(latency_ms)

    return self.results()

def results(self):

    if not self.latencies:
        raise RuntimeError("Aucune mesure disponible")

    values = np.asarray(self.latencies, dtype=np.float64)

    mean_latency = np.mean(values)

    return {
        "latency_mean_ms": float(mean_latency),
        "latency_min_ms": float(np.min(values)),
        "latency_max_ms": float(np.max(values)),
        "latency_std_ms": float(np.std(values)),
        "throughput_fps": float(1000 / mean_latency),
        "iterations": len(values)
    }
