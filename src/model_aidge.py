"""
Construction des détecteurs en aidge_core à partir des spécifications d'arch_specs.py.

API Aidge utilisées (signatures de la doc officielle eclipse.dev/aidge, Core > Operators > Predefined ops,
confirmées sur votre installation par `python src/check_aidge_ops.py`) :
  aidge_core.PaddedConv2D(in_channels, out_channels, kernel_dims, name, stride_dims, padding_dims, ...)
  aidge_core.PaddedConvDepthWise2D(nb_channels, kernel_dims, name, stride_dims, padding_dims, ...)
  aidge_core.Conv2D(in_channels, out_channels, kernel_dims, name, ...)
  aidge_core.ReLU(name=...), aidge_core.sequential([...])

DEPTHWISE ET ENTRAÎNEMENT
  aidge_backend_cpu (version installée) : "Backward not yet implemented for ConvDepthWise_Op<2> on backend cpu".
  Contournement, mathématiquement exact :
    - mode "masked" (entraînement) : chaque DW CxC est une PaddedConv2D C->C dont seuls les poids
      diagonaux W[i, i, :, :] sont non nuls. Après chaque optimizer.update(), project_depthwise() remet
      à zéro les poids hors diagonale. En forward, sortie_i = conv(entrée_i, W[i,i]) : c'est une DW.
      Le gradient des poids diagonaux est celui de la DW, et Adam est par paramètre, donc leurs
      mises à jour sont identiques à celles d'une vraie DW.
    - mode "native" (export / quantification / NNPA) : vraie PaddedConvDepthWise2D ;
      to_deploy() recopie W[i, i] -> W_dw[i, 0] et vérifie l'égalité des sorties.
  Coût : C fois plus de calcul pour ces couches pendant l'entraînement uniquement.
Pas de BatchNorm : comportement en entraînement avec aidge_learning non vérifié.
"""
import math
import numpy as np
import aidge_core
import aidge_backend_cpu  # noqa: F401  (enregistre le backend "cpu")

from arch_specs import ARCHS, layer_names
from config import IMAGE_HEIGHT, IMAGE_WIDTH, GRID_H, GRID_W, LTRB_INIT, OBJ_PRIOR


# ----------------------------------------------------------------------------- accès aux tenseurs
def read_tensor(node, idx):
    return np.array(np.asarray(node.get_operator().get_input(idx)), dtype=np.float32, copy=True)


def write_tensor(node, idx, arr):
    """
    Écrit `arr` dans l'entrée `idx` (1 = poids, 2 = biais) d'un noeud conv.
    1) en place dans le buffer existant (garde le lien avec l'optimiseur) ;
    2) sinon via le producteur parent (nouveau Tensor).
    Retourne la méthode utilisée ; lève une erreur si aucune ne marche.
    """
    arr = np.ascontiguousarray(arr, dtype=np.float32)
    try:
        view = np.asarray(node.get_operator().get_input(idx))
        if view.shape == arr.shape and view.flags.writeable:
            view[...] = arr
            if np.array_equal(read_tensor(node, idx), arr):
                return "inplace"
    except (TypeError, ValueError, RuntimeError):
        pass
    parent = node.get_parent(idx)
    if parent is not None:
        parent.get_operator().set_output(0, aidge_core.Tensor(arr))
        if np.array_equal(read_tensor(node, idx), arr):
            return "set_output"
    raise RuntimeError(f"impossible d'écrire l'entrée {idx} de {node.name()}")


# ----------------------------------------------------------------------------- construction
def dw_layer_names(arch):
    spec = ARCHS[arch]
    return [n for layer, n in zip(spec, layer_names(spec)) if layer[0] == "dw"]


def _nodes_for_layer(layer, name, depthwise_mode):
    kind = layer[0]
    if kind == "conv":
        _, cin, cout, k, s = layer
        p = k // 2
        conv = aidge_core.PaddedConv2D(cin, cout, kernel_dims=[k, k], name=name,
                                       stride_dims=[s, s], padding_dims=[p, p, p, p])
    elif kind == "dw":
        _, c, k, s = layer
        p = k // 2
        if depthwise_mode == "native":
            conv = aidge_core.PaddedConvDepthWise2D(c, kernel_dims=[k, k], name=name,
                                                    stride_dims=[s, s], padding_dims=[p, p, p, p])
        else:  # "masked" : conv pleine C->C, poids diagonaux seulement
            conv = aidge_core.PaddedConv2D(c, c, kernel_dims=[k, k], name=name,
                                           stride_dims=[s, s], padding_dims=[p, p, p, p])
    elif kind == "pw":
        _, cin, cout = layer
        conv = aidge_core.Conv2D(cin, cout, kernel_dims=[1, 1], name=name)
    elif kind == "head":
        _, cin, cout = layer
        return [aidge_core.Conv2D(cin, cout, kernel_dims=[1, 1], name=name)]  # linéaire
    else:
        raise ValueError(f"type de couche inconnu : {kind}")
    relu_name = name.replace("conv", "relu") if kind == "conv" else f"{name}_relu"
    return [conv, aidge_core.ReLU(name=relu_name)]


def _conv_nodes(model):
    return {n.name(): n for n in model.get_nodes() if "Conv" in n.type()}


def _diag_mask(c, k):
    return np.eye(c, dtype=np.float32)[:, :, None, None] * np.ones((1, 1, k, k), np.float32)


def _init_weights(model, dw_names):
    """He-normal (fan_in = entrées effectives * k * k), biais à 0 ; tête : prior focal."""
    for name, node in _conv_nodes(model).items():
        op = node.get_operator()
        w_tensor, b_tensor = op.get_input(1), op.get_input(2)
        co, ci, kh, kw = w_tensor.dims
        is_dw = name in dw_names
        fan_in = kh * kw if is_dw else ci * kh * kw      # une DW ne voit qu'un canal
        is_head = name == "det_head"
        aidge_core.normal_filler(w_tensor, 0.0, 0.01 if is_head else math.sqrt(2.0 / fan_in))
        if is_dw and ci == co and ci > 1:                # mode masked : on garde la diagonale
            write_tensor(node, 1, read_tensor(node, 1) * _diag_mask(co, kh))
        if b_tensor is None:
            continue
        aidge_core.constant_filler(b_tensor, 0.0)
        if is_head:
            b_np = np.zeros(b_tensor.dims, dtype=np.float32)
            b_np[0:4] = LTRB_INIT
            b_np[4] = math.log(OBJ_PRIOR / (1.0 - OBJ_PRIOR))
            write_tensor(node, 2, b_np)


def build_model(arch, batch_size=16, depthwise_mode="masked"):
    """
    Graphe Aidge FP32 initialisé, dimensions propagées pour [batch_size, 1, 120, 160].
    depthwise_mode : "masked" pour entraîner, "native" pour exporter / quantifier.
    """
    if arch not in ARCHS:
        raise KeyError(f"architecture inconnue '{arch}', choix : {list(ARCHS)}")
    if depthwise_mode not in ("masked", "native"):
        raise ValueError(depthwise_mode)
    spec = ARCHS[arch]
    layers = []
    for layer, name in zip(spec, layer_names(spec)):
        layers += _nodes_for_layer(layer, name, depthwise_mode)

    model = aidge_core.sequential(layers)
    model.set_backend("cpu")
    model.set_datatype(aidge_core.dtype.float32)
    model.forward_dims(dims=[[batch_size, 1, IMAGE_HEIGHT, IMAGE_WIDTH]], allow_data_dependency=True)
    _init_weights(model, set(dw_layer_names(arch)))

    out_dims = list(model.get_ordered_outputs()[0][0].get_operator().get_output(0).dims)
    expected = [batch_size, 5, GRID_H, GRID_W]
    if out_dims != expected:
        raise RuntimeError(f"{arch} : sortie {out_dims}, attendu {expected}")
    return model


# ----------------------------------------------------------------------------- depthwise masqué
def project_depthwise(model, dw_names):
    """Remet à zéro les poids hors diagonale des DW masquées. À appeler après chaque optimizer.update()."""
    methods = set()
    nodes = _conv_nodes(model)
    for name in dw_names:
        node = nodes[name]
        w = read_tensor(node, 1)
        methods.add(write_tensor(node, 1, w * _diag_mask(w.shape[0], w.shape[2])))
    return methods


def to_deploy(train_model, arch, batch_size=1):
    """Graphe 'native' (vraies DW) portant les poids du graphe d'entraînement 'masked'."""
    deploy = build_model(arch, batch_size=batch_size, depthwise_mode="native")
    dw_names = set(dw_layer_names(arch))
    src, dst = _conv_nodes(train_model), _conv_nodes(deploy)
    assert set(src) == set(dst), f"couches différentes : {set(src) ^ set(dst)}"
    for name, d_node in dst.items():
        w = read_tensor(src[name], 1)
        if name in dw_names:
            c = w.shape[0]
            off = w * (1.0 - _diag_mask(c, w.shape[2]))
            if np.abs(off).max() > 0:
                raise RuntimeError(f"{name} : poids hors diagonale non nuls, projection oubliée ?")
            w = w[np.arange(c), np.arange(c)][:, None, :, :]      # [C,C,k,k] -> [C,1,k,k]
        write_tensor(d_node, 1, w)
        if src[name].get_operator().get_input(2) is not None:
            write_tensor(d_node, 2, read_tensor(src[name], 2))
    return deploy


def save_weights(model, path):
    """Poids et biais de chaque conv, indexés par NOM de couche (jamais par position)."""
    arrays = {}
    for name, node in _conv_nodes(model).items():
        arrays[f"{name}/w"] = read_tensor(node, 1)
        if node.get_operator().get_input(2) is not None:
            arrays[f"{name}/b"] = read_tensor(node, 2)
    np.savez(path, **arrays)


def load_weights(model, path):
    """Recharge un .npz de save_weights dans un graphe de même architecture ; vérifie noms et formes."""
    data = np.load(path)
    nodes = _conv_nodes(model)
    expected = {f"{n}/w" for n in nodes} | {f"{n}/b" for n, nd in nodes.items()
                                             if nd.get_operator().get_input(2) is not None}
    if set(data.files) != expected:
        raise RuntimeError(f"{path} : couches différentes {sorted(set(data.files) ^ expected)}")
    for key in data.files:
        name, kind = key.rsplit("/", 1)
        idx = 1 if kind == "w" else 2
        if read_tensor(nodes[name], idx).shape != data[key].shape:
            raise RuntimeError(f"{key} : forme {data[key].shape} != {read_tensor(nodes[name], idx).shape}")
        write_tensor(nodes[name], idx, data[key])


def create_person_detector_aidge(batch_size=16):
    """Compatibilité avec l'ancien code : modèle v2."""
    return build_model("v2", batch_size)
