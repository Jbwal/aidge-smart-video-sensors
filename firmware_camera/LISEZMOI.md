# person_cam — détection, suivi et comptage de personnes en temps réel

Chaîne : capteur (160×120 niveaux de gris) → CAMIF → ISP (transparent) → NNPA (modèle v2 E-004)
→ post-traitement RISC-V → UART + LED + affichage sur PC.
Basé sur la machine à états de `examples/41_bike_counter_light` du SDK.

| Fichier | Rôle |
| --- | --- |
| `main.cpp` | caméra, inférence à chaque image, UART, LED, export pour le PC |
| `postprocess.cpp/.h` | dépliage de la sortie NNPA + décodage des boîtes (validé sur la carte) |
| `tracker.cpp/.h` | suivi d'une image à l'autre + comptage des passages d'une ligne |
| `stream_persons.py` | affichage PC de l'image et des boîtes (et enregistrement des images) |
| `model_E004.nnpa` | bitstream du modèle (déjà en flash si tu as fait le test statique) |
| `eval_nnpa_padding.py` | à copier dans `src/` du projet : AP50 du modèle tel qu'il tourne sur la puce |

## 1. Charger (toujours par la flash : le JTAG de la sonde ne répond pas)

Terminal 1, avec le venv :
```bash
source ~/venv-npu/bin/activate
cd ~/Téléchargements/firmware_camera
make nnpa bitstream=$PWD/model_E004.nnpa      # inutile s'il est déjà en flash (test statique)
make clean all toflash board=EVBTINY
```
Terminal 2 :
```bash
picocom -b 115200 --imap lfcrlf --logfile cam.log /dev/ttyUSB2
```
Puis appuyer / relâcher **PWR_OFF** sur la sonde (sans toucher au bouton utilisateur).

## 2. Ce que tu dois voir sur l'UART

```
=== Detecteur de personnes v2 E-004 : camera temps reel + suivi ===
Bitstream loading: OK
Camera ... detected
img 87 | 19130 us | brut 1+0 | suivi 0 | entrees 0 sorties 0 |
img 89 | 19130 us | brut 2+0 | suivi 1 | entrees 0 sorties 0 | #1[x=84 y=5 w=75 h=106 44%]
```
- `brut a+b` : `a` boîtes nettes (>= 50 %) et `b` faibles (40 à 50 %) sur cette image ;
- `suivi` : personnes confirmées (5 détections nettes), avec leur numéro `#id` ;
- `entrees` / `sorties` : passages de la ligne verticale du milieu de l'image
  (entrée = de gauche à droite dans l'image affichée par stream_persons.py).

La LED rouge s'allume tant qu'une personne suivie est présente.

L'UART affiche une image sur 4, plus chaque changement (arrivée, départ, passage de ligne).
Toutes les 40 images, un bilan mesuré avec le compteur de cycles (valeurs d'exemple) :
```
== cadence 19.8 img/s (capteur 20.0) | attente image 29000 us | inference 19590 us | copie 400 us | decodage+UART 3000 us | err taille 0
```
- `capteur` : cadence réelle du capteur, mesurée pendant 3 s au démarrage ;
- `attente image` : de la remise en route de la caméra à l'image complète dans le NNPA ;
- cadence = moitié du capteur : inférence + lecture de l'image ne tiennent pas entre deux
  images, une sur deux est perdue. Demander 15 : `make clean all toflash board=EVBTINY fps=15` ;
- `capteur` bien sous la cadence demandée : c'est le capteur qui limite (réglage, exposition) ;
- `err taille` qui augmente : images de mauvaise taille reçues par le NNPA, envoyer le log.

La puce n'attend plus le PC : elle lui laisse une copie de l'image en SRAM et continue.
`stream_persons.py` peut donc afficher moins d'images que la puce n'en analyse.

## Bandeau de stream_persons.py

Cadence et performance : mesurées par la puce, moyennes sur 40 images (disponibles après 2 s).
- `Latence` : de l'image complète dans le NNPA au résultat (inférence, copie, décodage, suivi, UART).
- `Calcul` : 78,2 MMAC (modèle v2) / durée d'inférence. `Efficacite` : par rapport à 16 MAC/cycle.
- `Occupation NNPA` : part du temps passée en inférence.

`CONSO ESTIMEE` n'est **pas une mesure** : la carte n'a pas de capteur de courant. Calcul fait à
partir de la spec v1.0 (NNPA 1,3 mW à 30 MHz / 0,8 V ; CPU 20 uA/MHz), mis à l'échelle en
fréquence x tension². Coeur de la puce seul : sans caméra, flash, LED, nRF52832, régulateurs ni
courant de fuite.

Mesure réelle : USB débranché, retirer le cavalier J1 (VBAT) de la sonde et brancher un ampèremètre
en série sur ses deux broches (sans pile sur la carte). Rebrancher, lire le courant moyen, puis
`python3 stream_persons.py --courant <mA>`. La valeur couvre alors toute la carte.

## Suivi : comment ça marche

1. Chaque détection est associée à une piste existante : d'abord par recouvrement (IoU) avec
   la position **prédite** de la piste (sa vitesse est mesurée image après image), puis par
   distance des centres. La prédiction garde l'identité de deux personnes qui se croisent.
2. Une détection nette (confiance >= `TRK_SCORE_HIGH`, 50 %) sans piste crée une piste candidate.
   Elle est **confirmée** après `TRK_CONFIRM_HITS` (5) détections nettes, avec au plus
   `TRK_CAND_LOST` (2) images ratées de suite.
3. Une détection faible (40 à 50 %) ne crée jamais de piste, mais prolonge une piste existante.
   Une personne confirmée survit `TRK_MAX_LOST` (10) images sans détection et reste affichée
   pendant les `TRK_SHOW_LOST` (4) premières.
4. Une piste confirmée est comptée une seule fois quand son centre franchit la ligne.

Seuils choisis sur 48 images réelles du 28/12 annotées à l'œil (caméra tenue à la main, bibliothèque),
suivi rejoué sur PC : 22 personnes affichées sur 27 et 11 boîtes fausses, contre 26 et 35 avec
un seuil unique de 35 %. Échantillon petit et une seule scène : à refaire caméra fixe.

| Réglage | Fichier | Défaut | Effet |
| --- | --- | --- | --- |
| `TRK_CONFIRM_HITS` | tracker.h | 5 | plus haut = moins de fausses personnes, apparition plus tardive |
| `creer` | option de `make` | 0.50 | confiance pour créer une piste : monter s'il reste de fausses personnes |
| `TRK_MAX_LOST` | tracker.h | 10 | plus haut = tolère plus d'images ratées, mais garde plus longtemps une personne partie |
| `TRK_MAX_DIST_PX` | tracker.h | 30 | distance max. d'un saut entre deux images (personnes rapides : augmenter) |
| `COUNT_LINE_*` | main.cpp | x = 80 | position de la ligne de comptage (`COUNT_LINE_ENABLE 0` pour la retirer) |
| `PP_NMS_IOU` | main.cpp | 0.40 | plus bas = moins de boîtes en double sur une même personne |

## 3. Voir l'image et les boîtes sur le PC

Dans le terminal 1 (venv actif) :
```bash
pip install numpy pillow                # si absents du venv
sudo apt install python3-tk             # si « No module named tkinter »
python3 stream_persons.py               # q ou fermer la fenêtre pour quitter
                                        # rouge = personnes suivies (#id), gris = boîtes brutes,
                                        # jaune = ligne de comptage
python3 stream_persons.py --no-raw      # sans les boîtes brutes
python3 stream_persons.py --save images_cam   # + enregistre chaque image en PNG
```
Vérifier dans la fenêtre que les personnes apparaissent **debout**. Sinon, changer
`CAM_VFLIP` / `CAM_HFLIP` dans `main.cpp` et refaire `make clean all toflash`.

Les images enregistrées avec `--save` sont celles que voit réellement le réseau : c'est la
meilleure matière pour un futur ré-entraînement adapté à ta caméra.

## Réglages (haut de main.cpp)

| Réglage | Défaut | Effet |
| --- | --- | --- |
| `STREAMING` | 1 | 0 = pas d'affichage PC (libère 19 kB de SRAM) |
| `LOW_POWER` | 0 | 1 = veilles du SDK (consommation réduite, UART parfois instable) |
| `garder` (option de `make`) | 0.40 | confiance pour prolonger une piste existante |
| `PP_CENTER_OFFSET_PX` | 7 | correction du padding du NNPA (voir eval_nnpa_padding.py) |
| `fps` (option de `make`) | 20 | cadence demandée à la caméra (EIS316 : plafonnée à 16) |
| `PRINT_EVERY_N_FRAMES` | 4 | ligne UART toutes les N images, plus chaque changement |

## Si ça ne marche pas

| Message UART | Piste |
| --- | --- |
| `ERROR: no camera detected` | nappe caméra mal enfoncée ou mauvais connecteur |
| `!! aucune image complete dans le NNPA` | caméra arrêtée ou taille ≠ 160×120 (`EVT_ISP_SIZE_ERR`) : envoyer le log |
| `!! inference jamais terminee` | envoyer le log |
| la fenêtre PC reste noire / bloque | vérifier `STREAMING 1`, relancer le script après le démarrage |
