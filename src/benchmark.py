import csv import os

from arch_specs import ARCHS, spec_stats

from .performance import PerformanceMonitor from .memory import MemoryMonitor

class AidgeBenchmark: """ Centralise les mesures de benchmark des architectures Aidge.

Mesures :
    - Paramètres
    - MAC
    - Activations
    - Latence
    - Débit
    - Mémoire estimée
"""

def __init__(self, results_dir="results"):

    self.results_dir = results_dir
    self.results = []

    os.makedirs(os.path.join(results_dir, "csv"), exist_ok=True)
    os.makedirs(os.path.join(results_dir, "png"), exist_ok=True)

def add_architecture(self, arch):

    if arch not in ARCHS:
        raise ValueError(f"Architecture inconnue : {arch}")

    stats = spec_stats(ARCHS[arch])

    memory = MemoryMonitor()

    memory_results = memory.measure(
        params=stats["params"],
        peak_act_bytes=stats["peak_act_bytes"],
        bytes_per_param=1
    )

    result = {
        "architecture": arch,
        "params": stats["params"],
        "macs": stats["macs"],
        "peak_act_bytes": stats["peak_act_bytes"],
        "rf_px": stats["rf_px"],
        "stride": stats["stride"]
    }

    result.update(memory_results)

    self.results = [
        r for r in self.results
        if r["architecture"] != arch
    ]

    self.results.append(result)

    return result

def measure(self, arch, inference_fn, warmup=10, iterations=100,
            *args, **kwargs):

    result = next(
        (r for r in self.results if r["architecture"] == arch),
        None
    )

    if result is None:
        raise ValueError(
            f"Architecture {arch} non enregistrée. "
            "Utilisez add_architecture() avant measure()."
        )

    monitor = PerformanceMonitor(
        warmup=warmup,
        iterations=iterations
    )

    measured = monitor.measure(
        inference_fn,
        *args,
        **kwargs
    )

    result.update(measured)

    return result

def export_csv(self, filename="benchmark.csv"):

    if not self.results:
        raise RuntimeError("Aucun résultat disponible")

    path = os.path.join(
        self.results_dir,
        "csv",
        filename
    )

    fieldnames = list(dict.fromkeys(
        key
        for result in self.results
        for key in result
    ))

    with open(path, "w", newline="", encoding="utf-8") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(self.results)

    print(f"Résultats sauvegardés : {path}")

def show_results(self):

    for result in self.results:

        print("\n==========", result["architecture"], "==========")

        for key, value in result.items():

            if key != "architecture":
                print(f"{key}: {value}")
