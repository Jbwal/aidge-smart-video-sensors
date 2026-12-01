"""
Vérification rapide (~1-2 min CPU) que la version d'Aidge INSTALLÉE sait entraîner chaque architecture.
À lancer avant tout long entraînement :  python src/check_aidge_ops.py [arch ...]

Pour chaque architecture :
  1. construction + forward_dims         -> les opérateurs existent avec ces signatures
  2. forward sur un batch synthétique     -> sortie finie de forme [B,5,15,20]
  3. backward + Adam.update               -> CHAQUE paramètre a bougé (sinon : backward non implémenté)
  4. sur-apprentissage d'un mini-batch    -> la perte baisse d'au moins 50 % en 60 itérations
  5. (archis avec DW) projection         -> poids hors diagonale nuls, et l'optimiseur agit toujours
                                            sur les tenseurs du graphe (sinon le sur-apprentissage échoue)
  6. graphe de déploiement (vraies DW)    -> même sortie que le graphe d'entraînement
  7. export ONNX du graphe de déploiement -> rechargé, mêmes sorties : chemin utilisé par la PTQ
Aucune donnée réelle n'est nécessaire.
"""
import sys
import tempfile
from pathlib import Path

import numpy as np
import aidge_core
import aidge_backend_cpu  # noqa: F401
import aidge_learning
import aidge_onnx

from arch_specs import ARCHS
from config import IMAGE_HEIGHT, IMAGE_WIDTH, GRID_H, GRID_W
from det_targets import make_targets, compute_loss_and_grad
from model_aidge import (build_model, dw_layer_names, project_depthwise, to_deploy, read_tensor,
                         save_weights, load_weights)

B = 4


def synthetic_batch(seed=0):
    """Rectangles clairs 'personnes' (hauteur 40-90 px) sur fond bruité, normalisés [-1, 1]."""
    rng = np.random.default_rng(seed)
    imgs = np.zeros((B, 1, IMAGE_HEIGHT, IMAGE_WIDTH), np.float32)
    tgts = np.zeros((B, 7, GRID_H, GRID_W), np.float32)
    for i in range(B):
        img = rng.normal(80, 10, (IMAGE_HEIGHT, IMAGE_WIDTH))
        h = rng.uniform(40, 90); w = h * 0.4
        x1 = rng.uniform(0, IMAGE_WIDTH - w); y1 = rng.uniform(0, IMAGE_HEIGHT - h)
        img[int(y1):int(y1 + h), int(x1):int(x1 + w)] = 200
        imgs[i, 0] = np.clip(img, 0, 255) / 127.5 - 1.0
        tgts[i] = make_targets([[x1, y1, x1 + w, y1 + h]], [])
    return imgs, tgts


def params(model):
    """Poids/biais indexés par nom de couche (l'ordre des producteurs n'est pas garanti)."""
    out = {}
    for n in model.get_nodes():
        if "Conv" in n.type():
            out[f"{n.name()}/w"] = read_tensor(n, 1)
            if n.get_operator().get_input(2) is not None:
                out[f"{n.name()}/b"] = read_tensor(n, 2)
    return out


def step(model, scheduler, out_node, optimizer, imgs, tgts, dw_names=()):
    optimizer.reset_grad()
    scheduler.forward(True, [aidge_core.Tensor(imgs)])
    out = out_node.get_operator().get_output(0)
    loss, _, _, grad = compute_loss_and_grad(np.asarray(out), tgts)
    out.grad = aidge_core.Tensor(grad)
    scheduler.backward()
    optimizer.update()
    if dw_names:
        project_depthwise(model, dw_names)
    return loss


def check(arch):
    print(f"\n=== {arch}")
    dw_names = dw_layer_names(arch)
    model = build_model(arch, batch_size=B, depthwise_mode="masked")             # 1
    scheduler = aidge_core.SequentialScheduler(model)
    out_node = model.get_ordered_outputs()[0][0]
    types = sorted({n.type() for n in model.get_nodes()})
    print(f"  [1] graphe construit, types de noeuds : {types}")

    imgs, tgts = synthetic_batch()
    scheduler.forward(True, [aidge_core.Tensor(imgs)])                            # 2
    out = np.asarray(out_node.get_operator().get_output(0)).copy()
    assert out.shape == (B, 5, GRID_H, GRID_W) and np.isfinite(out).all(), f"sortie invalide {out.shape}"
    print(f"  [2] forward OK {out.shape}")

    optimizer = aidge_learning.Adam()
    optimizer.set_parameters(list(aidge_core.producers(model, False)))
    optimizer.set_learning_rate_scheduler(aidge_learning.constant_lr(1e-3))
    before = params(model)
    first_loss = step(model, scheduler, out_node, optimizer, imgs, tgts, dw_names)  # 3
    after = params(model)
    frozen = [k for k in before if np.array_equal(before[k], after[k])]
    if frozen:
        print(f"  [3] ÉCHEC : {len(frozen)}/{len(before)} paramètres n'ont pas bougé -> backward manquant : {frozen}")
        return False
    print(f"  [3] backward OK : les {len(before)} paramètres sont mis à jour")

    for _ in range(59):                                                          # 4
        last_loss = step(model, scheduler, out_node, optimizer, imgs, tgts, dw_names)
    ok_fit = last_loss < 0.5 * first_loss
    print(f"  [4] sur-apprentissage : perte {first_loss:.3f} -> {last_loss:.3f} {'OK' if ok_fit else 'ÉCHEC'}")

    ok_dw = True
    if dw_names:                                                                  # 5
        methods = project_depthwise(model, dw_names)
        nodes = {n.name(): n for n in model.get_nodes()}
        off = max(float(np.abs(read_tensor(nodes[n], 1) * (1 - np.eye(read_tensor(nodes[n], 1).shape[0])[:, :, None, None])).max())
                  for n in dw_names)
        ok_dw = off == 0.0
        print(f"  [5] projection DW via {methods} : max hors diagonale = {off:.1e} {'OK' if ok_dw else 'ÉCHEC'}")

    scheduler.forward(True, [aidge_core.Tensor(imgs)])                            # 6
    ref = np.asarray(out_node.get_operator().get_output(0)).copy()
    deploy = to_deploy(model, arch, batch_size=B)
    d_sched = aidge_core.SequentialScheduler(deploy)
    d_sched.forward(True, [aidge_core.Tensor(imgs)])
    d_out = np.asarray(deploy.get_ordered_outputs()[0][0].get_operator().get_output(0)).copy()
    d_diff = float(np.abs(d_out - ref).max())
    ok_deploy = d_diff < 1e-3
    d_types = sorted({n.type() for n in deploy.get_nodes()})
    print(f"  [6] graphe de déploiement {d_types} : écart {d_diff:.2e} {'OK' if ok_deploy else 'ÉCHEC'}")

    with tempfile.TemporaryDirectory() as d:                                     # 6b
        npz = Path(d) / "w.npz"
        save_weights(model, npz)
        fresh = build_model(arch, batch_size=B, depthwise_mode="masked")
        load_weights(fresh, npz)
        f_sched = aidge_core.SequentialScheduler(fresh)
        f_sched.forward(True, [aidge_core.Tensor(imgs)])
        f_out = np.asarray(fresh.get_ordered_outputs()[0][0].get_operator().get_output(0)).copy()
    ok_ckpt = float(np.abs(f_out - ref).max()) < 1e-6
    print(f"  [6b] checkpoint .npz sauvé puis rechargé dans un graphe neuf : {'OK' if ok_ckpt else 'ÉCHEC'}")

    with tempfile.TemporaryDirectory() as d:                                     # 7
        path = Path(d) / f"{arch}.onnx"
        aidge_onnx.export_onnx(deploy, str(path))
        m2 = aidge_onnx.load_onnx(str(path))
        aidge_core.remove_flatten(m2)
        aidge_core.expand_metaops(m2)
        m2.forward_dims(dims=[[B, 1, IMAGE_HEIGHT, IMAGE_WIDTH]], allow_data_dependency=True)
        m2.compile("cpu", aidge_core.dtype.float32, dims=[[B, 1, IMAGE_HEIGHT, IMAGE_WIDTH]])
        s2 = aidge_core.SequentialScheduler(m2)
        s2.forward(True, [aidge_core.Tensor(imgs)])
        out2 = np.asarray(m2.get_ordered_outputs()[0][0].get_operator().get_output(0)).copy()
        diff = float(np.abs(out2 - ref).max())
    ok_onnx = diff < 1e-3
    print(f"  [7] ONNX (déploiement) aller-retour : écart max {diff:.2e} {'OK' if ok_onnx else 'ÉCHEC'}")
    return ok_fit and ok_dw and ok_deploy and ok_ckpt and ok_onnx


if __name__ == "__main__":
    archs = sys.argv[1:] or list(ARCHS)
    results = {}
    for a in archs:
        try:
            results[a] = check(a)
        except Exception as e:  # on veut le diagnostic de toutes les archis, pas seulement la première
            print(f"  ERREUR : {type(e).__name__}: {e}")
            results[a] = False
    print("\nBilan :", ", ".join(f"{a}={'OK' if r else 'ÉCHEC'}" for a, r in results.items()))
    sys.exit(0 if all(results.values()) else 1)
