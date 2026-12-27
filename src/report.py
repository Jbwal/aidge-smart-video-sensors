import os import matplotlib.pyplot as plt

class BenchmarkReport: """ Génération des graphiques de comparaison des architectures.

Graphiques :
    - Nombre de paramètres
    - Nombre de MAC
    - Latence moyenne
    - Débit FPS
    - Mémoire estimée
    - Consommation énergétique (si disponible)
"""

def __init__(self, results, output_dir="results/png"):

    self.results = results
    self.output_dir = output_dir

    os.makedirs(output_dir, exist_ok=True)

def plot_metric(self, metric, title, ylabel, filename):

    architectures = []
    values = []

    for result in self.results:

        if metric in result and result[metric] is not None:

            architectures.append(result["architecture"])
            values.append(result[metric])

    if not values:
        print(f"Aucune donnée disponible pour {metric}")
        return

    plt.figure(figsize=(10, 5))

    bars = plt.bar(
        architectures,
        values,
        color="steelblue"
    )

    plt.title(title)
    plt.ylabel(ylabel)
    plt.xlabel("Architecture")

    plt.grid(axis="y", linestyle="--", alpha=0.4)

    plt.bar_label(bars, fmt="%.2f", padding=3)

    plt.tight_layout()

    path = os.path.join(self.output_dir, filename)

    plt.savefig(path, dpi=300)
    plt.close()

    print(f"Graphique sauvegardé : {path}")

def generate_all(self):

    metrics = [
        ("params", "Nombre de paramètres", "Paramètres", "parameters.png"),
        ("macs", "Complexité computationnelle", "MAC", "macs.png"),
        ("latency_mean_ms", "Latence moyenne", "Latence (ms)", "latency.png"),
        ("throughput_fps", "Débit d'inférence", "FPS", "throughput.png"),
        ("weights_kb", "Mémoire des poids", "Mémoire (Ko)", "weights.png"),
        ("activations_kb", "Mémoire des activations", "Mémoire (Ko)", "activations.png"),
        ("total_memory_kb", "Mémoire totale estimée", "Mémoire (Ko)", "memory.png"),
        ("mean_power_mw", "Puissance moyenne", "Puissance (mW)", "power.png"),
        ("energy_per_inference_uj", "Énergie par inférence", "Énergie (µJ)", "energy.png")
    ]

    for metric, title, ylabel, filename in metrics:

        self.plot_metric(
            metric,
            title,
            ylabel,
            filename
        )
