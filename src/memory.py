import numpy as np

class MemoryMonitor: """ Analyse les besoins mémoire d'un modèle.

Indicateurs :
    - Taille des poids (Ko)
    - Taille des activations (Ko)
    - Mémoire totale estimée (Ko)

Les mesures théoriques proviennent de arch_specs.py.
La mémoire réellement allouée doit être récupérée sur la cible.
"""

def __init__(self):
    self.weights_bytes = 0
    self.activation_bytes = 0
    self.total_bytes = 0

def measure(self, params, peak_act_bytes, bytes_per_param=1):

    if params < 0 or peak_act_bytes < 0:
        raise ValueError("Les tailles mémoire doivent être positives")

    if bytes_per_param <= 0:
        raise ValueError("bytes_per_param doit être positif")

    self.weights_bytes = params * bytes_per_param
    self.activation_bytes = peak_act_bytes
    self.total_bytes = self.weights_bytes + self.activation_bytes

    return self.results()

def results(self):

    return {
        "weights_kb": float(self.weights_bytes / 1024),
        "activations_kb": float(self.activation_bytes / 1024),
        "total_memory_kb": float(self.total_bytes / 1024)
    }
