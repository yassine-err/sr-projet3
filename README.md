# Super-résolution ×4 à faible coût — Projet 3 (IA générative visuelle, EMSI 5IASD)

Agrandir une petite image ×4 en comparant **4 méthodes** — bicubique, réseau simple (EDSR-lite), GAN (ESRGAN léger) et
**diffusion légère** (SR3-lite + DDIM) — en mesurant **qualité, vitesse, mémoire**, et en cataloguant les cas où le modèle
**invente des structures**.

Réalisé par **Hafsa HOUSNI** et **Yassine ERRAHMOUNI** (`yassine-err`) — EMSI, 5IASD, 2026-2027.

![comparaison](results/figures/comparaison_zoom.png)

## Résultats principaux (×4, test Set5 / Set14, entraînement CPU réduit)

| Méthode | Paramètres | PSNR-Y Set5 | SSIM Set5 | PSNR-Y Set14 | SSIM Set14 | Distance perceptuelle Set14 ↓ | s / image (Set14, CPU) | Pic mémoire |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Bicubique | 0 | 28,63 | 0,8137 | 26,22 | 0,7088 | 0,491 | 0,003 | < 1 Mo |
| EDSR-lite (L1) | 0,52 M | **30,87** | **0,8751** | **27,76** | **0,7605** | 0,420 | 0,13 | 199 Mo |
| GAN (ESRGAN léger) | 0,52 M | 28,70 | 0,8320 | 26,45 | 0,7225 | **0,383** | 0,12 | 195 Mo |
| Diffusion, 20 étapes DDIM | 1,44 M | 27,79 | 0,7765 | 25,87 | 0,6744 | 0,498 | 10,7 | 812 Mo |
| Diffusion, 2 étapes DDIM | 1,44 M | 30,32 | 0,8556 | 27,40 | 0,7461 | 0,414 | 1,0 | 812 Mo |

**Catalogue des inventions** (zones de 32×32 px, `src/hallucination.py`) :

| Méthode | % zones inventées | % zones floues | Erreur de cohérence avec l'entrée (Y) |
|---|---:|---:|---:|
| Bicubique | 0,00 | 82,6 | 1,86 |
| EDSR-lite | 0,02 | 44,3 | 0,54 |
| GAN | 0,72 | 19,2 | 2,86 |
| Diffusion (20 étapes) | **8,91** | 13,6 | **0,51** |

À retenir :
* **EDSR (L1)** est le plus fidèle (+2,2 dB sur Set5 par rapport au bicubique) et n'invente presque rien, mais reste flou.
* Le **GAN** est jugé le plus proche visuellement (meilleure distance perceptuelle), au prix de 2 dB de PSNR et d'**artefacts en damier**
  sur les zones lisses et les motifs répétitifs. Ces artefacts modifient aussi l'image basse résolution (cohérence 2,86) : ils sont détectables.
* La **diffusion** invente 12 fois plus de zones que le GAN, et ses inventions restent **cohérentes avec l'entrée** (0,51) :
  impossibles à détecter sans la vraie image. Avec 2 étapes elle se comporte comme un réseau de régression (presque aussi fidèle qu'EDSR) ;
  plus on ajoute d'étapes, plus elle génère de détails… et moins ils sont justes (voir `results/figures/compromis.png`).
* L'**écart-type entre 4 tirages** de diffusion est corrélé à l'erreur réelle (Spearman moyen 0,39, jusqu'à 0,70 sur le texte) :
  c'est une carte d'incertitude gratuite pour signaler les zones inventées.

> **Métrique perceptuelle** : le LPIPS officiel télécharge AlexNet depuis `download.pytorch.org`, inaccessible dans l'environnement
> où les résultats ont été produits. Le tableau utilise donc la variante « baseline » de LPIPS (activations VGG19 normalisées, poids
> uniformes). Sur Colab, le même code calcule automatiquement le **LPIPS officiel**. Attention : le GAN est entraîné avec une perte VGG19,
> ce qui l'avantage sur cette métrique.

## Installation et lancement

```bash
git clone https://github.com/yassine-err/sr-projet3.git && cd sr-projet3
pip install -r requirements.txt
python data/download.py --bench                      # Set5, Set14, BSD100, Urban100 (~160 Mo)
# poids VGG19 (perte perceptuelle) si torchvision ne peut pas les télécharger :
mkdir -p weights && curl -L -o weights/vgg19_notop.h5 https://github.com/fchollet/deep-learning-models/releases/download/v0.1/vgg19_weights_tf_dim_ordering_tf_kernels_notop.h5

# entraînement (≈ 1 h 20 sur 2 cœurs CPU ; ≈ 4 h sur GPU T4 avec la config DIV2K)
for m in edsr gan diffusion; do python -m src.train --config configs/local_cpu.yaml --model $m; done
python -m src.evaluate --config configs/local_cpu.yaml        # tableaux + images générées
python -m src.hallucination --config configs/local_cpu.yaml   # catalogue des inventions
python -m src.figures --config configs/local_cpu.yaml --cases results/zoom_cases.csv
python demo/app.py                                            # démo Gradio sur http://127.0.0.1:7860
```

**Google Colab** : ouvrir les notebooks `notebooks/01…07` dans l'ordre (GPU T4). Ils détectent Colab, utilisent
`configs/colab_div2k.yaml` (300 images DIV2K train + 50 valid, tuiles 480×480, modèles plus grands) et restent sous 12 Go de VRAM.

## Organisation du dépôt

| Dossier | Contenu |
|---|---|
| `notebooks/` | `SR_Colab_tout_en_un.ipynb` (tout le projet sur Colab GPU) · 01 données · 02 baseline bicubique · 03 EDSR · 04 GAN · 05 diffusion · 06 évaluation + inventions · 07 démo (exécutés, sorties visibles) |
| `src/` | `data.py` (paires HR/LR), `models.py` (EDSR-lite, discriminateur, U-Net SR3-lite), `diffusion.py` (schedule cosinus, v-pred, DDIM), `losses.py` (VGG19 + GAN relativiste), `metrics.py`, `train.py`, `evaluate.py`, `hallucination.py`, `figures.py`, `tiles.py` |
| `configs/` | `local_cpu.yaml` (résultats ci-dessus), `colab_div2k.yaml` (configuration complète du guide) |
| `data/` | `download.py`, fiche des données — aucune image versionnée |
| `results/` | `tables/` (CSV), `figures/` (comparaisons, compromis, catalogue), `catalogue_annote.csv` |
| `demo/` | `app.py` (Gradio : curseur avant/après, zoom, graine), `capture_demo.png`, `demo_video.mp4` |
| `report/` | rapport (Word, PDF), présentations PowerPoint, fiche de révision, texte de soutenance |
| `docs/` | `fiche_modele.md`, `ethique.md`, `LICENCES.md` |

Les poids entraînés (`runs/`, ~10 Mo) et les données ne sont pas versionnés (`.gitignore`) : les régénérer avec les commandes ci-dessus.

## Protocole
* Dégradation unique : réduction **bicubique PIL ×4** (la même pour toutes les méthodes).
* Métriques : PSNR et SSIM sur la luminance Y (BT.601), 4 pixels de bord retirés ; distance perceptuelle ; temps moyen par image
  (après échauffement) ; pic de mémoire supplémentaire mesuré dans un processus neuf sur la plus grande image de Set14.
* Entraînement local : 180 images (BSD100 + Urban100), 20 en validation ; Set5 / Set14 réservés au test.
* Graine fixe (42) ; diffusion évaluée avec la graine 0, plus 4 tirages pour la variance.

## Références
Lim et al., *EDSR*, CVPRW 2017 · Ledig et al., *SRGAN*, CVPR 2017 · Wang et al., *ESRGAN*, ECCVW 2018 · Saharia et al., *SR3*, 2021 ·
Song et al., *DDIM*, ICLR 2021 · Salimans & Ho, *v-prediction*, ICLR 2022 · Zhang et al., *LPIPS*, CVPR 2018 · Blau & Michaeli, *The Perception-Distortion Tradeoff*, CVPR 2018.
