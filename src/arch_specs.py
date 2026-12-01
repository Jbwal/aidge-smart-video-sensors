"""
Spécifications d'architectures, en Python pur (aucune dépendance Aidge).

Chaque architecture est une liste de couches :
    ("conv", cin, cout, k, stride)   Conv2D standard k x k, padding k//2, + ReLU
    ("dw",   c, k, stride)           Depthwise k x k, padding k//2, + ReLU
    ("pw",   cin, cout)              Pointwise 1x1, + ReLU
    ("head", cin, 5)                 Pointwise 1x1 linéaire -> [l, t, r, b, logit]

Le même fichier sert :
  - à construire le graphe Aidge (model_aidge.py) ;
  - à calculer paramètres / MAC / activations / champ récepteur sans Aidge
    (python src/arch_specs.py), pour comparer les candidats avant d'entraîner.
Tous les opérateurs utilisés (Conv2D, ConvDepthWise, ReLU) sont dans la liste
ColibryNPU (carnet de mission phase 1, p.12).
"""

IMAGE_HEIGHT = 120
IMAGE_WIDTH = 160


def _v2():
    """Modèle v2 existant (9 conv 3x3, sans BN). Noms identiques -> reprise possible depuis l'ONNX v2."""
    layers = [("conv", 1, 16, 3, 2), ("conv", 16, 32, 3, 2), ("conv", 32, 64, 3, 2)]
    layers += [("conv", 64, 64, 3, 1)] * 6
    layers += [("head", 64, 5)]
    return layers


def _bikelite(width=64, n_blocks=4):
    """
    Squelette BikeDetector (conv 3x3 puis blocs DW 5x5 + PW), mais stride 8 dès le début :
      conv 3x3 s2      1 -> 16   @ 60x80
      DW 5x5 s2 + PW  16 -> 32   @ 30x40
      DW 5x5 s2 + PW  32 -> width @ 15x20
      n_blocks x (DW 5x5 s1 + PW width -> width) @ 15x20
      tête PW width -> 5
    """
    layers = [("conv", 1, 16, 3, 2),
              ("dw", 16, 5, 2), ("pw", 16, 32),
              ("dw", 32, 5, 2), ("pw", 32, width)]
    for _ in range(n_blocks):
        layers += [("dw", width, 5, 1), ("pw", width, width)]
    layers += [("head", width, 5)]
    return layers


ARCHS = {
    "v2": _v2(),
    "bikelite64x4": _bikelite(64, 4),
    "bikelite96x4": _bikelite(96, 4),
    "bikelite64x6": _bikelite(64, 6),
}


def layer_names(spec):
    """Noms stables des couches : conv1.., dw1.., pw1.., det_head (v2 garde conv1..conv9)."""
    counters, names = {}, []
    for layer in spec:
        kind = layer[0]
        if kind == "head":
            names.append("det_head")
            continue
        counters[kind] = counters.get(kind, 0) + 1
        names.append(f"{kind}{counters[kind]}")
    return names


def spec_stats(spec, h=IMAGE_HEIGHT, w=IMAGE_WIDTH):
    """Paramètres, MAC, pic d'activation (entrée+sortie d'une couche, 1 octet/valeur, batch 1), RF."""
    c, rf, jump = 1, 1, 1
    params = macs = peak = 0
    for layer in spec:
        kind = layer[0]
        if kind == "conv":
            _, cin, cout, k, s = layer
            p = cout * cin * k * k + cout
        elif kind == "dw":
            _, cin, k, s = layer
            cout = cin
            p = cin * k * k + cin
        else:  # pw / head
            _, cin, cout = layer
            k, s = 1, 1
            p = cin * cout + cout
        assert cin == c, f"incohérence de canaux : {layer} après {c} canaux"
        ho, wo = (h + 2 * (k // 2) - k) // s + 1, (w + 2 * (k // 2) - k) // s + 1
        per_out = (1 if kind == "dw" else cin) * k * k
        macs += cout * ho * wo * per_out
        params += p
        peak = max(peak, c * h * w + cout * ho * wo)
        rf += (k - 1) * jump
        jump *= s
        c, h, w = cout, ho, wo
    return {"params": params, "macs": macs, "peak_act_bytes": peak, "rf_px": rf,
            "stride": jump, "out_shape": (c, h, w)}


if __name__ == "__main__":
    print(f"{'arch':<14}{'params':>9}{'poids kB':>10}{'MMAC':>8}{'pic kB':>8}{'poids+pic kB':>14}{'RF px':>7}  sortie")
    for name, spec in ARCHS.items():
        s = spec_stats(spec)
        print(f"{name:<14}{s['params']:>9}{s['params'] / 1024:>10.1f}{s['macs'] / 1e6:>8.1f}"
              f"{s['peak_act_bytes'] / 1024:>8.1f}{(s['params'] + s['peak_act_bytes']) / 1024:>14.1f}"
              f"{s['rf_px']:>7}  {s['out_shape']}")
    print("\nEstimations calculées (pas des mesures) : seul le log du compilateur ColibryNPU fait foi.")
