# Préparation du dataset QQVGA — Compteur de personnes

Ce guide explique comment passer des vidéos brutes au dataset annoté au format YOLO (**images QQVGA 160×120 en niveaux de gris** + **bounding boxes corrigées** via MakeSense.ai), prêt pour l'entraînement du modèle de comptage de personnes.

---

## Prérequis

* **Python 3**
* Bibliothèques Python nécessaires :

```bash
pip install opencv-python numpy ultralytics
```

*(Le paquet `ultralytics` est uniquement requis si votre version de `compress.py` inclut la pré-annotation automatique YOLO.)*

* Un navigateur web moderne pour utiliser [MakeSense.ai](https://www.makesense.ai/) (gratuit, sans compte, exécuté en local dans le navigateur).

---

## Arborescence attendue

Placez vos fichiers comme suit avant et après l'exécution du script :

```text
aidge-smart-video-sensors/
├── data/
|   raw/
│   ├── videos/             # Vos vidéos brutes (.mp4, .avi, .mov, .mkv)
│   └── dataset_qqvga/          # Généré automatiquement par compress.py
│       ├── labels.txt          # À créer manuellement (1 seule ligne : person)
│       ├── images/
│       │   ├── train/          # ~70 % des vidéos (.png 160x120 gris)
│       │   ├── val/            # ~15 % des vidéos
│       │   └── test/           # ~15 % des vidéos
│       └── labels/
│           ├── train/          # Annotations YOLO (.txt) miroir de images/
│           ├── val/
│           └── test/
└── src/
    └── compress.py             # Script d'extraction (chemins relatifs)
```

> **Astuce chemins relatifs :** Adaptez `RAW_VIDEOS_DIR` et `DATASET_DIR` dans `compress.py` si vos dossiers ne sont pas dans `data/`.

---

## 1. Importer les vidéos brutes

1. Copiez toutes vos vidéos dans `data/raw/videos/` (formats acceptés : `.mp4`, `.avi`, `.mov`, `.mkv`).
2. **Prévoyez au moins 3 vidéos distinctes** (idéalement filmées dans des lieux, angles ou éclairages différents) afin que le script puisse constituer correctement les splits `train`, `val` et `test`.
3. **Ne poussez pas de vidéos lourdes sur Git** : partagez le dossier `raw_videos/` via votre espace commun. Grâce au `seed=42` fixé dans `compress.py`, tout le monde obtiendra exactement la même répartition.

---

## 2. Générer le dataset avec `compress.py`

Depuis la racine du projet, lancez :

```bash
python3 scripts/compress.py
```

Le script effectue automatiquement les opérations suivantes :

* **Répartition vidéo par vidéo** (jamais image par image) entre `train` (~70 %), `val` (~15 %) et `test` (~15 %) pour éviter la fuite de données (*data leakage*).
* **Recadrage 4:3** afin de ne pas déformer les silhouettes lors du passage au format QQVGA.
* **Conversion en niveaux de gris** et **redimensionnement en 160×120 (`INTER_AREA`)**.
* **Simulation optionnelle** de la dynamique réduite et du bruit d'un capteur basse consommation.
* **Export en `.png` sans perte** (pas de JPEG, pour éviter les artefacts de compression 8×8).
* *(Si activé dans le script)* **Pré-annotation YOLO automatique** sur les frames HD avant réduction, produisant les fichiers `.txt` dans `labels/` (format : `0 x_centre y_centre largeur hauteur`, normalisé entre `0` et `1`).

> **⚠️ Important :** Une fois vos premières corrections manuelles terminées, passez **`clean_existing=False`** dans `compress.py`. Sinon, un relancement du script supprimera tout le dossier `dataset_qqvga/` et écrasera votre travail d'annotation.

---

## 3. Préparer `labels.txt` (si `labels/` contient déjà des `.txt`)

Si `compress.py` a généré des pré-annotations dans `dataset_qqvga/labels/`, créez un fichier nommé **`labels.txt`** à la racine de `dataset_qqvga/` contenant **une seule ligne** :

```text
person
```

*(Pas d'espace superflu ni de ligne vide en trop. Ce fichier permet à MakeSense.ai de relier l'identifiant `0` au nom de classe `person`.)*

Si vos dossiers `labels/` sont vides, vous n'avez pas besoin de `labels.txt`.

---

## 4. Annoter et corriger avec MakeSense.ai

> **⚠️ Aucune sauvegarde automatique :** Si vous fermez ou rafraîchissez l'onglet MakeSense.ai avant d'exporter, toutes vos modifications sont perdues.

Traitez **un seul split à la fois**, dans cet ordre de priorité : **`val`**, puis **`test`**, puis **`train`**.

1. **Préparer l'import des pré-annotations** *(à ignorer si `labels/<split>/` est vide)* :
   * Copiez temporairement `dataset_qqvga/labels.txt` à l'intérieur de `dataset_qqvga/labels/val/`.
2. **Charger les images** :
   * Ouvrez `https://www.makesense.ai/` et cliquez sur **Get Started**.
   * Sélectionnez **toutes les images `.png`** de `dataset_qqvga/images/val/`.
   * Choisissez **Object Detection**, ajoutez la classe exacte **`person`** (en minuscules), puis cliquez sur **Start Project** (option *I'm going on my own*).
3. **Importer les boîtes pré-annotées** *(à ignorer si `labels/<split>/` est vide)* :
   * En haut à gauche : **Actions** → **Import Annotations**.
   * Choisissez **Multiple files in YOLO format along with labels names definition - labels.txt file**.
   * Ouvrez `dataset_qqvga/labels/val/`, sélectionnez tout (`Ctrl + A`, donc tous les `.txt` **et** `labels.txt`), puis cliquez sur **Import**.
   * **Supprimez immédiatement** la copie temporaire de `labels.txt` dans `dataset_qqvga/labels/val/` (conservez l'original dans `dataset_qqvga/`).
4. **Relire et corriger chaque frame** :
   * **Supprimez** les faux positifs (chaises, ombres, reflets, posters).
   * **Ajustez** les boîtes trop larges ou décalées au plus près des personnes.
   * **Ajoutez** les personnes manquées (y compris partiellement visibles sur les bords).
   * **Laissez vides** les images sans personne (ne mettez aucune boîte).
5. **Exporter et remplacer les labels locaux** :
   * En haut à gauche : **Actions** → **Export Annotations**.
   * Sélectionnez **A .zip package containing files in YOLO format.** puis cliquez sur **Export**.
   * Décompressez le `.zip` téléchargé et copiez ses `.txt` dans `dataset_qqvga/labels/val/` en acceptant de remplacer les anciens fichiers.
   * **Ne videz pas le dossier avant de copier** : cela préserve les fichiers `.txt` vides des scènes sans personne si MakeSense.ai ne les inclut pas dans l'archive.
6. **Passer aux splits suivants** :
   * Rechargez complètement la page (`F5`) pour éviter tout mélange de fichiers.
   * Répétez les étapes 1 à 5 pour **`test`**, puis pour **`train`**.

---

## Rappel sur la structure finale

Chaque image de `dataset_qqvga/images/<split>/` doit avoir son fichier `.txt` homonyme dans `dataset_qqvga/labels/<split>/` :

* `video1_00000.png` ↔ `video1_00000.txt` (une ligne par personne, ou fichier vide si 0 personne).
