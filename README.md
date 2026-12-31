# Aidge — Smart Video Sensor : détection et comptage de personnes sur ColibryNPU

Projet réalisé pour le **Challenge AIDGE 2026 « Smart Video Sensor »** (ASYGN, CEA-List, Embedded France).
Objectif : détecter et compter des personnes directement sur le NPU Colibry d'ASYGN, à partir d'images
160×120 en niveaux de gris, sans envoyer le flux vidéo à un serveur.

Ce dépôt contient la chaîne complète côté PC : préparation des données, entraînement avec Aidge,
évaluation, quantification INT8, export vers la plateforme ASYGN Colibry et outils de validation sur la carte.

---

## 1. Vue d'ensemble

```mermaid
flowchart LR
    A[Datasets<br/>COCO, MOT17, CAVIAR] --> B[Préparation<br/>160x120 gris + labels]
    B --> C[Entraînement FP32<br/>Aidge]
    C --> D[Évaluation<br/>AP50, F1, fausses détections]
    C --> E[Quantification INT8<br/>ONNX QDQ]
    E --> F[Plateforme ASYGN<br/>bitstream .nnpa]
    F --> G[Carte d'évaluation<br/>comparaison NNPA / PC]
```

| Élément | Choix |
| --- | --- |
| Entrée | 160×120×1, niveaux de gris (caméra QQVGA de la carte), normalisée dans [-1, 1] |
| Modèle | `v2` : 9 convolutions 3×3 + ReLU, tête 1×1 ; 245 189 paramètres ; 78,2 M MAC |
| Sortie | grille 15×20 × 5 canaux : distances aux 4 bords de la boîte + score de présence |
| Opérateurs | Conv2D et ReLU uniquement (liste des opérateurs supportés par ColibryNPU) |
| Quantification | activations uint8 asymétriques per-tensor, poids int8, calibration par percentile |
| Export | ONNX QDQ envoyé sur la plateforme ASYGN Colibry → bitstream `.nnpa` |

---

## 2. Installation

Testé sous Linux, Python 3.10.

Deux environnements Python séparés sont nécessaires : `aidge_learning` et le compilateur Colibry
(TensorFlow 2.12) demandent des versions incompatibles de `typing_extensions`.

### 2.1 Environnement d'entraînement (Aidge)

```bash
python3 -m venv ~/py_env_aidge && source ~/py_env_aidge/bin/activate
python -m pip install numpy opencv-python matplotlib pytest
# Aidge : aidge_core, aidge_backend_cpu, aidge_learning, aidge_onnx, aidge_quantization
# (versions utilisées : 0.10.x, cf. https://eclipse.dev/aidge/)
# Export local optionnel : aidge_export_colibry
python -m pip install "git+https://gitlab.eclipse.org/eclipse/aidge/aidge_export_colibry.git"
python -m pip install -U "typing_extensions>=4.14.1"      # requis par aidge_learning
python -c "import aidge_core, aidge_learning, aidge_onnx; print('Aidge OK')"
```

### 2.2 Environnement de quantification pour la plateforme

```bash
python3 -m venv ~/py_env_quant && source ~/py_env_quant/bin/activate
python -m pip install onnx "onnxruntime>=1.17" numpy opencv-python matplotlib
```

### 2.3 Vérifications

```bash
python -m pytest tests -q              # tests NumPy, sans Aidge (16 tests)
python src/arch_specs.py               # paramètres, MAC, mémoire, champ réceptif des architectures
python src/check_aidge_ops.py          # Aidge : forward, backward, export ONNX de chaque architecture
```

Les commandes de ce README se lancent **depuis la racine du dépôt**.

---

## 3. Structure du dépôt

```
src/                         code (détail section 4)
tests/                       tests automatiques (pytest)
data/                        données (non versionnées, créées par les scripts de préparation)
  raw/                       COCO brut (val2017, annotations)
  processed/images/<split>/  images 160x120 PNG
  processed/labels/<split>/  labels YOLO : classe xc yc w h (classe 0 = personne, 1 = zone ignorée)
models/<EXP_ID>/             modèles d'une expérience (ONNX FP32, poids .npz, exports)
results/<EXP_ID>/            historique d'entraînement, métriques JSON, figures
```

Splits utilisés :

| Split | Source | Rôle |
| --- | --- | --- |
| `train` / `val` / `test` | COCO val2017, découpage 70/15/15 | entraînement / sélection / test final |
| `train2017` | 15 000 + 4 000 images de COCO train2017 | entraînement |
| `mot17` / `mot17val` | MOT17 (train) ; `mot17val` = séquence MOT17-02 entière | entraînement / validation caméra fixe |
| `caviar` / `caviarval` | CAVIAR ; `caviarval` = scénarios entiers tenus à part | entraînement / validation couloir |

Aucune image n'est partagée entre entraînement, validation et test : `train_aidge.py` et
`prepare_dataset.py` le vérifient et s'arrêtent en cas de fuite.

---

## 4. Scripts

| Script | Rôle | Environnement |
| --- | --- | --- |
| `config.py` | résolution, stride, chemins, `ARCH`, `EXP_ID` | — |
| `arch_specs.py` | architectures (`v2`, `bikelite*`) et leur coût estimé | aucun |
| `det_targets.py` | cibles d'entraînement et perte (Quality Focal Loss + -log IoU) | aucun |
| `dataset.py` | chargement des splits, augmentations, contrôle des fuites | aucun |
| `utils.py`, `det_metrics.py` | décodage, NMS, AP50, F1, fausses détections par image vide | aucun |
| `prepare_dataset.py` | COCO val2017 → `train`, `val`, `test` | aucun |
| `prepare_coco_train2017.py` | sous-ensemble COCO train2017 → `train2017` | aucun |
| `prepare_mot17.py` | MOT17 → `mot17`, `mot17val` | aucun |
| `prepare_caviar.py` | CAVIAR → `caviar`, `caviarval` | aucun |
| `model_aidge.py` | construction du graphe Aidge depuis une architecture | Aidge |
| `check_aidge_ops.py` | vérification des opérateurs Aidge installés | Aidge |
| `train_aidge.py` | entraînement FP32 avec `aidge_learning` | Aidge |
| `eval_onnx.py` | évaluation d'un ONNX sur un split | Aidge |
| `quantize_onnx_qdq.py` | **PTQ INT8 → ONNX QDQ / QOperator pour la plateforme** | quant |
| `quantize_export_colibry.py` | PTQ Aidge + export local `aidge_export_colibry` | Aidge |
| `ptq_sweep.py` | comparaison des modes de calibration Aidge | Aidge |
| `make_firmware_input.py` | écrit l'image de référence dans le firmware de test | aucun |
| `compare_nnpa_output.py` | compare la sortie du NNPA (UART) à la sortie PC | aucun |
| `evaluate_fp32.py`, `predict_aidge.py` | anciens scripts (premier modèle), conservés pour l'historique | Aidge |

---

## 5. Préparer les données

```bash
# COCO val2017 : télécharge (~1 Go, reprise automatique) puis crée train / val / test
python src/prepare_dataset.py

# COCO train2017 : 15 000 images avec personnes + 4 000 sans (téléchargement image par image, relançable)
python src/prepare_coco_train2017.py                # options : N_POS, N_NEG, N_THREADS

# MOT17 : télécharger « Get all data » sur https://motchallenge.net/data/MOT17/ puis
python src/prepare_mot17.py /chemin/vers/MOT17      # options : HOLDOUT, N_CROPS, MIN_VIS

# CAVIAR : archives JPEG + vérités terrain XML, un dossier par clip
mkdir -p ~/datasets/caviar && cd ~/datasets/caviar
wget -r -l 1 -nH --cut-dirs=1 -A "*.tar.gz,*gt.xml" -I /rbf/CAVIARDATA1,/rbf/CAVIARDATA2 \
     https://homepages.inf.ed.ac.uk/rbf/CAVIARDATA1/
cd -
python src/prepare_caviar.py ~/datasets/caviar      # options : FRAME_STRIDE, N_ZOOM, VAL_SCENARIOS
```

Choix de préparation : images converties en niveaux de gris et réduites en 160×120 ; découpes au
format 4:3 pour MOT17 (pas de déformation du 16:9) ; foules, personnes trop petites (< 8×14 px),
peu visibles ou coupées traitées comme zones ignorées (ni positives, ni négatives).

---

## 6. Entraîner

Chaque entraînement est une expérience identifiée par `EXP_ID`. Un `EXP_ID` existant n'est jamais
écrasé (sauf `RESUME=1`).

```bash
# Modèle de base : COCO val2017 + train2017, depuis zéro (~9 h sur CPU)
ARCH=v2 EXP_ID=E-004 EPOCHS=20 TRAIN_SPLITS=train,train2017 python src/train_aidge.py

# Modèle retenu : affinage d'E-004 avec MOT17 et CAVIAR (~2 h 30)
ARCH=v2 EXP_ID=E-006 INIT_FROM=models/E-004/v2_fp32_best_train.npz EPOCHS=6 LR=2e-4 \
    TRAIN_SPLITS=train,train2017,mot17,caviar@all SELECT_SPLIT=caviarval python src/train_aidge.py
```

| Variable | Défaut | Rôle |
| --- | --- | --- |
| `ARCH` | `bikelite64x4` | architecture (`v2` pour le modèle retenu) |
| `EXP_ID` | `E-<ARCH>` | nom de l'expérience |
| `TRAIN_SPLITS` | `train` | sources, séparées par des virgules ; `split@ratio` ou `split@all` fixe la part d'images vides |
| `SELECT_SPLIT` | `val` | split qui choisit la meilleure époque |
| `INIT_FROM` | — | poids de départ (`.npz`) pour un affinage |
| `EPOCHS`, `LR`, `BATCH_SIZE`, `PATIENCE` | 60, 1e-3, 16, 15 | hyperparamètres |
| `RESUME` | 0 | reprise d'une expérience interrompue |

Sorties :

- `models/<EXP_ID>/v2_fp32_best.onnx` : modèle de déploiement (batch 1) ;
- `models/<EXP_ID>/v2_fp32_best_train.npz` : poids nommés, pour `RESUME` et `INIT_FROM` ;
- `results/<EXP_ID>/history.csv` et `experiment.json` : historique, configuration, commit git, scores.

Sur un PC portable, désactiver la mise en veille pendant l'entraînement, ou lancer la commande
précédée de `systemd-inhibit`.

---

## 7. Évaluer

```bash
EXP_ID=E-006 ARCH=v2 python src/eval_onnx.py                                   # val + test COCO
EXP_ID=E-006 ARCH=v2 python src/eval_onnx.py models/E-006/v2_fp32_best.onnx caviarval
```

Métriques affichées :

- AP50 avec zones ignorées (métrique principale), et l'ancien calcul pour comparaison ;
- AP50 par hauteur de personne : < 30 px, 30-60 px, ≥ 60 px ;
- meilleur F1 et son seuil ;
- fausses détections par image vide (images sans aucune personne).

---

## 8. Quantifier et générer le bitstream

### 8.1 Pour la plateforme ASYGN Colibry (chemin retenu)

```bash
source ~/py_env_quant/bin/activate
EXP_ID=E-006 ARCH=v2 python src/quantize_onnx_qdq.py      # options : CALIB, PERCENTILE, N_CALIB, WEIGHTS
```

Le script :

- produit `models/E-006/colibry_platform/v2_int8_qdq.onnx` (et une variante QOperator) ;
- mesure la perte de quantification sur val et test ;
- vérifie que l'entrée quantifiée vaut le pixel brut ;
- donne l'échelle de sortie pour le post-traitement.

Puis, sur la plateforme ASYGN Colibry :

1. envoyer `v2_int8_qdq.onnx` en mode **« Bitstream generation only »** ;
2. vérifier dans le log : pas de « Float input model detected », la mémoire et les cycles ;
3. télécharger le bitstream `.nnpa`.

L'évaluation « Visual Wake Word » de la plateforme ne s'applique pas à ce modèle : elle exige un
classifieur 96×96×3.

### 8.2 Export local avec Aidge (alternative)

```bash
source ~/py_env_aidge/bin/activate
EXP_ID=E-004 ARCH=v2 python src/quantize_export_colibry.py      # clipping SIGMA5 par défaut
```

Produit `models/<EXP_ID>/colibry_export/` : bitstream, `main.cpp`, `Makefile` et runtime NNPA.

---

## 9. Validation sur la carte

Le firmware généré par l'export Aidge (`models/E-001/colibry_export`) sert de banc d'essai pour
tout modèle `v2` (mêmes tailles d'entrée et de sortie).

```bash
# 1. image de référence -> firmware
EXP_ID=E-006 python src/make_firmware_input.py models/E-001/colibry_export
# 2. main.cpp : imprimer les 1500 valeurs de sortie (remplacer `output_size0 <= 10 ? output_size0 : 10`
#    par `output_size0`), compiler, programmer le firmware et le .nnpa de la plateforme
cd models/E-001/colibry_export && make COLIBRY_SDK_PATH=/chemin/vers/ColibrySDK && cd -
# 3. enregistrer l'UART dans uart.log, puis comparer au calcul sur PC
REF=platform_reference.npz FW_DIR=models/E-001/colibry_export EXP_ID=E-006 \
    python src/compare_nnpa_output.py uart.log
```

Le dernier script retrouve l'ordre et l'échelle des sorties du NNPA, compare les détections et
donne les constantes du post-traitement : `valeur = scale × (u8 − zero)`.

---

## 10. Résultats

Mesures sur PC (Aidge / onnxruntime, CPU), sauf mention contraire. AP50 avec zones ignorées.

| Exp. | Description | AP50 test COCO | AP50 `mot17val` | AP50 `caviarval` | Fausses détections / image vide |
| --- | --- | --- | --- | --- | --- |
| E-001 | v2, COCO val2017 seul | 0,147 | — | — | — |
| E-002 | bikelite64x4 (20 époques) | 0,058¹ | — | — | — |
| E-004 | v2, + COCO train2017, labels corrigés | 0,303 | 0,465 | — | — |
| E-005 | E-004 affiné + MOT17 | 0,299 | 0,491 | — | — |
| **E-006** | **E-004 affiné + MOT17 + CAVIAR** | **0,303** | — | **0,708** | 0,73 (COCO) ; 0,00 (CAVIAR) |
| E-007 | même mélange, depuis zéro | en cours | | | |

¹ ancien calcul, sans zones ignorées.

Pour E-006 sur `caviarval`, au seuil 0,35 : précision 0,97, rappel 0,60 ; meilleur F1 0,78 au seuil 0,24.

Quantification et matériel (modèle `v2`) :

| Mesure | Valeur | Nature |
| --- | --- | --- |
| Perte d'AP50 FP32 → INT8 QDQ (E-004, test) | −0,004 | mesuré (onnxruntime) |
| Mémoire NNPA (poids et configuration) | 246 672 octets | compilateur ColibryNPU |
| Cycles par inférence | 4 896 212 (≈ 24,5 ms à 200 MHz) | compilateur ColibryNPU |
| Énergie NNPA par inférence | 264,9 µJ | estimation du compilateur, à mesurer au PPK2 |
| Entrée NNPA | pixel brut (`scaling_din=2048`, `offset_din=256`) | log de la plateforme |
| Sortie NNPA | `valeur = 0,084128 × (u8 − 109)` (E-004) | quantification + log de la plateforme |

Observations sur la carte (E-004) : le modèle tourne sur le matériel, mais produit trop de
détections parasites dans la scène réelle. E-006, mieux évalué sur les scènes de couloir, est le
prochain modèle à essayer sur la carte.

---

## 11. Limites connues

- `caviarval` vient du même environnement que les données CAVIAR d'entraînement : son score est
  optimiste pour une autre caméra. Les fausses détections restent fréquentes sur des décors variés
  (0,73 par image vide sur COCO).
- Le seuil de détection doit être réglé sur la scène réelle (meilleur F1 entre 0,24 et 0,40 selon
  le jeu de données).
- Le backward des convolutions depthwise n'est pas disponible dans `aidge_backend_cpu` 0.10 :
  les architectures `bikelite*` sont entraînées avec un contournement (convolutions complètes
  masquées), décrit dans `src/model_aidge.py`.
- La consommation n'a pas encore été mesurée sur la carte (PPK2) ; les valeurs d'énergie
  ci-dessus sont des estimations du compilateur.

---

## 12. Données et licences

| Dataset | Licence | Référence |
| --- | --- | --- |
| COCO | annotations CC BY 4.0 ; images selon les conditions Flickr | Lin et al., ECCV 2014 |
| MOT17 | CC BY-NC-SA 3.0 | Dendorfer et al., IJCV 2021 |
| CAVIAR | CC BY-SA | projet EC CAVIAR (IST 2001 37540) |

Aucune donnée n'est versionnée dans ce dépôt : les scripts de la section 5 les téléchargent ou les
convertissent.

---

## Auteur

CY Tech — étudiant ingénieur. Challenge AIDGE 2026 « Smart Video Sensor ».
