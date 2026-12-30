# src — entraînement du détecteur avec Aidge

## Modules

| Fichier | Rôle | Dépend d'Aidge |
| --- | --- | --- |
| `config.py` | Résolution, stride, `ARCH`, `EXP_ID`, chemins | non |
| `arch_specs.py` | Architectures candidates + calcul params / MAC / mémoire / RF | non |
| `det_targets.py` | Cibles (grille 15×20) et perte QFL + -log IoU avec gradient analytique | non |
| `dataset.py` | Chargement des splits, augmentations, normalisation [-1, 1] | non |
| `utils.py` | Décodage (stride déduit de la sortie), NMS, AP50, tracés | non |
| `model_aidge.py` | Construit le graphe `aidge_core` depuis une spec | oui |
| `check_aidge_ops.py` | Vérifie forward / backward / ONNX pour chaque archi | oui |
| `train_aidge.py` | Boucle d'entraînement `aidge_learning` | oui |

## Procédure

```bash
# 0. Tests NumPy (aucune dépendance Aidge)
python -m pytest tests -q

# 1. Comparer les architectures sur le papier
python src/arch_specs.py

# 2. Vérifier que la version d'Aidge installée sait entraîner chaque archi (~1-2 min)
python src/check_aidge_ops.py

# 3. Recréer le dataset avec un split test (70/15/15)
python src/prepare_dataset.py

# 4. Ligne de base : v2 ré-entraîné sur les NOUVEAUX splits (comparaison équitable)
ARCH=v2 EXP_ID=E-001 python src/train_aidge.py

# 5. Candidat principal, mêmes hyperparamètres
ARCH=bikelite64x4 EXP_ID=E-002 python src/train_aidge.py
```

Chaque expérience écrit `models/<EXP_ID>/<ARCH>_fp32_best.onnx`, `results/<EXP_ID>/history.csv`
et `results/<EXP_ID>/experiment.json` (config, commit git, meilleure époque, score test).
Un `EXP_ID` existant n'est jamais écrasé (sauf `RESUME=1`).

Les AP50 obtenues ne sont **pas comparables** aux anciens chiffres (0,218) : le split a changé
et la validation garde désormais toutes les images sans personne.

## Depthwise : entraînement « masqué »

Votre `aidge_backend_cpu` n'implémente pas le backward de `ConvDepthWise_Op<2>`
(`Backward not yet implemented … on backend cpu`). Pendant l'entraînement, chaque DW C×C est donc
une `PaddedConv2D` C→C dont seuls les poids diagonaux sont non nuls (projection après chaque
`optimizer.update()`). Forward et gradient sont identiques à une vraie DW (test
`test_masked_full_conv_equals_depthwise_forward_and_grad`). À chaque meilleur score, `to_deploy()`
recopie les poids dans un graphe avec de vraies `PaddedConvDepthWise2D` (batch 1), vérifie que les
sorties coïncident et l'exporte : c'est ce fichier qui part en quantification et sur le NNPA.
Coût : ces couches sont C fois plus lentes à entraîner (uniquement sur PC).
Piste de contribution Aidge : implémenter ce backward dans `aidge_backend_cpu`.

## Quantification et essai sur la carte

```bash
# PTQ (clipping SIGMA5) + export ColibryNPU + référence Aidge pour la carte
EXP_ID=E-001 ARCH=v2 python src/quantize_export_colibry.py 2>&1 | tee results/E-001/export.log
```

1. Dans `models/E-001/colibry_export/main.cpp` (régénéré à chaque export), faire imprimer les
   1 500 valeurs de sortie au lieu de 10 : remplacer `output_size0 <= 10 ? output_size0 : 10`
   par `output_size0`, et vérifier que la constante `output_size0` juste au-dessus vaut 1500
   (5 × 15 × 20).
2. Compiler : `cd models/E-001/colibry_export && make COLIBRY_SDK_PATH=/chemin/vers/ColibrySDK`.
3. Programmer le bitstream `.nnpa` et le firmware avec les outils du SDK (même procédure que
   l'exemple vélo de la phase 1 ; le runtime lit le bitstream en Flash à 0x20000).
4. Enregistrer l'UART dans un fichier (ex. `picocom -b <baud> --logfile uart.log /dev/ttyUSB0`)
   jusqu'à la première ligne « Outputs: ».
5. Comparer à Aidge : `EXP_ID=E-001 python src/compare_nnpa_output.py uart.log`
   -> ordre des sorties, échelle / zéro pour le post-traitement C, concordance des détections.

Latence : la LED utilisateur est éteinte pendant `run()` ; la largeur de l'impulsion à
l'oscilloscope = durée d'une inférence (ignorer celle qui contient l'impression UART).

## Amélioration du modèle de base (E-003, E-004)

Étiquetage corrigé : `prepare_dataset.py` écrit désormais TOUTES les personnes (classe 0) et les
foules (classe 1). Les foules et les personnes < 8×14 px deviennent des zones ignorées, à
l'entraînement comme à l'évaluation. Avant, elles passaient pour du fond. Les images de chaque
split sont inchangées (même sélection, même graine).

L'évaluation (`eval_onnx.py`, `train_aidge.py`) donne maintenant :
- AP50 avec zones ignorées (métrique principale) et `ap_legacy` (ancien calcul) ;
- AP50 par hauteur de personne : < 30 px, 30-60 px, ≥ 60 px (le scénario est surtout ≥ 60 px) ;
- meilleur F1 et son seuil.

```bash
python src/prepare_dataset.py                                   # 0. labels corrigés (~2 min, pas de téléchargement)
EXP_ID=E-001 ARCH=v2 python src/eval_onnx.py                    # 1. E-001 réévalué : nouvelle ligne de base
ARCH=v2 EXP_ID=E-003 python src/train_aidge.py                  # 2. effet des labels seuls (~2 h 45)
python src/prepare_coco_train2017.py                            # 3. 15 000 + 4 000 images train2017 (30-60 min)
ARCH=v2 EXP_ID=E-004 EPOCHS=20 TRAIN_SPLITS=train,train2017 python src/train_aidge.py   # 4. (~9 h)
```
E-004 passe à 20 époques : avec 10× plus d'images, 60 époques prendraient ~27 h. Il voit malgré
tout ~3,5× plus d'exemples qu'E-001.

## Export via la plateforme ASYGN Colibry (exigé)

La plateforme accepte un ONNX INT8 quantifié en PTQ, format QDQ ou QOperator. L'entraînement reste
fait avec Aidge ; la quantification pour la plateforme est faite par `onnxruntime.quantization`
(activations uint8 asymétriques per-tensor, poids int8 per-tensor, entrée fixée sur [-1, 1] pour que
le NNPA reçoive directement les pixels bruts de la caméra).

Environnement séparé conseillé (évite les conflits de versions avec Aidge / TensorFlow) :
```bash
python3 -m venv ~/py_env_quant && source ~/py_env_quant/bin/activate
python -m pip install "onnx" "onnxruntime>=1.17" numpy opencv-python matplotlib
EXP_ID=E-004 ARCH=v2 python src/quantize_onnx_qdq.py
```
1. Vérifier dans la sortie : perte AP50 QDQ < 0,02 (val et test), « u8 = 1.0000 x pixel ».
2. Envoyer `models/E-004/colibry_platform/v2_int8_qdq.onnx` sur la plateforme, mode
   « Bitstream generation only » (QOperator si le QDQ est refusé).
3. Contrôler le log : pas de « Float input model detected », ~4,9 M cycles, `sfin` / `offin`.
4. Essai sur carte : `REF=platform_reference.npz EXP_ID=E-004 python src/compare_nnpa_output.py uart.log`.
Si la perte dépasse 0,02 : `CALIB=entropy` ou `PERCENTILE=99.99`, une option à la fois.

### Essai sur carte du bitstream de la plateforme
Le firmware d'un export Aidge v2 (`models/E-001/colibry_export`) sert de banc d'essai : seul le
bitstream change (celui téléchargé depuis la plateforme), et l'image embarquée est remplacée.
```bash
EXP_ID=E-004 python src/make_firmware_input.py models/E-001/colibry_export   # image de référence -> firmware
# main.cpp : imprimer les 1500 sorties ; make ; programmer le firmware + le .nnpa de la PLATEFORME
REF=platform_reference.npz FW_DIR=models/E-001/colibry_export EXP_ID=E-004 \
    python src/compare_nnpa_output.py uart.log
```

## MOT17 (caméra fixe) : E-005
```bash
python src/prepare_mot17.py /chemin/vers/MOT17            # splits mot17 (train) et mot17val (MOT17-02)
EXP_ID=E-004 ARCH=v2 python src/eval_onnx.py models/E-004/v2_fp32_best.onnx mot17val   # point de départ
ARCH=v2 EXP_ID=E-005 INIT_FROM=models/E-004/v2_fp32_best_train.npz EPOCHS=6 LR=2e-4 \
    TRAIN_SPLITS=train,train2017,mot17 python src/train_aidge.py
EXP_ID=E-005 ARCH=v2 python src/eval_onnx.py models/E-005/v2_fp32_best.onnx mot17val
```
E-005 part des poids d'E-004 (affinage court, LR ÷ 5). Il est jugé sur deux axes : la validation
COCO habituelle (ne doit pas baisser) et mot17val (caméra fixe, doit monter).

## CAVIAR + E-007 (entraînement depuis zéro, mélange final)

Téléchargement (archives JPEG + vérités terrain, un dossier par clip) :
```bash
mkdir -p ~/datasets/caviar && cd ~/datasets/caviar
wget -r -l 1 -nH --cut-dirs=1 -A "*.tar.gz,*gt.xml" -I /rbf/CAVIARDATA1,/rbf/CAVIARDATA2 \
     https://homepages.inf.ed.ac.uk/rbf/CAVIARDATA1/
cd -
python src/prepare_caviar.py ~/datasets/caviar      # splits caviar (train) et caviarval (scénarios tenus à part)
```
E-007 part de poids aléatoires. Images vides : toutes celles de CAVIAR (`caviar@all`). La meilleure
époque est choisie sur `caviarval` (scénario couloir), pas sur COCO :
```bash
ARCH=v2 EXP_ID=E-007 EPOCHS=14 TRAIN_SPLITS=train,train2017,mot17,caviar@all SELECT_SPLIT=caviarval \
    python src/train_aidge.py
for s in val test caviarval mot17val; do EXP_ID=E-007 ARCH=v2 python src/eval_onnx.py models/E-007/v2_fp32_best.onnx $s; done
```
Nouvelle ligne de l'évaluation : « images vides : X fausse(s) détection(s) par image », le symptôme vu sur la carte.
