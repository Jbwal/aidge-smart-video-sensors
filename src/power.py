import numpy as np

class PowerMonitor: """ Mesure la puissance électrique et l'énergie consommée.

Indicateurs :
    - Puissance moyenne (mW)
    - Puissance minimale (mW)
    - Puissance maximale (mW)
    - Énergie totale (mJ)
    - Énergie par inférence (µJ)

Les tensions sont exprimées en volts (V).
Les courants sont exprimés en ampères (A).
Les timestamps sont exprimés en secondes (s).
"""

def __init__(self):
    self.voltage = []
    self.current = []
    self.timestamps = []

def add_sample(self, voltage, current, timestamp):

    if voltage < 0 or current < 0:
        raise ValueError("Tension et courant doivent être positifs")

    if self.timestamps and timestamp <= self.timestamps[-1]:
        raise ValueError("Les timestamps doivent être strictement croissants")

    self.voltage.append(float(voltage))
    self.current.append(float(current))
    self.timestamps.append(float(timestamp))

def results(self, inferences=1):

    if len(self.timestamps) < 2:
        raise RuntimeError("Pas assez de mesures électriques")

    if inferences <= 0:
        raise ValueError("Le nombre d'inférences doit être positif")

    voltage = np.asarray(self.voltage)
    current = np.asarray(self.current)
    timestamps = np.asarray(self.timestamps)

    power = voltage * current

    energy_j = np.trapezoid(power, timestamps)

    duration = timestamps[-1] - timestamps[0]

    if duration <= 0:
        raise RuntimeError("Durée de mesure invalide")

    mean_power = energy_j / duration

    return {
        "mean_power_mw": float(mean_power * 1000),
        "min_power_mw": float(np.min(power) * 1000),
        "max_power_mw": float(np.max(power) * 1000),
        "energy_mj": float(energy_j * 1000),
        "energy_uj": float(energy_j * 1e6),
        "energy_per_inference_uj": float(energy_j * 1e6 / inferences),
        "duration_s": float(duration),
        "samples": len(timestamps)
    }
