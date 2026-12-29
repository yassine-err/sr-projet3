# Licences et sources

## Code
Code du projet sous licence MIT (voir `LICENSE`). Les architectures sont des ré-implémentations réduites écrites pour le projet :
EDSR (Lim et al., 2017), ESRGAN (Wang et al., 2018), SR3 (Saharia et al., 2021), DDIM (Song et al., 2021).

## Données (non versionnées, téléchargées par `data/download.py`)
| Jeu | Usage | Source | Conditions |
|---|---|---|---|
| DIV2K (Agustsson & Timofte, 2017) | entraînement / validation (config Colab) | https://data.vision.ee.ethz.ch/cvl/DIV2K/ | usage académique et de recherche uniquement |
| BSD100 (Martin et al., 2001) | entraînement (config CPU locale) | Berkeley Segmentation Dataset, via https://github.com/jbhuang0604/SelfExSR | usage non commercial / recherche |
| Urban100 (Huang et al., 2015) | entraînement (config CPU locale) | https://github.com/jbhuang0604/SelfExSR | usage recherche |
| Set5 (Bevilacqua et al., 2012), Set14 (Zeyde et al., 2010) | test uniquement | https://github.com/jbhuang0604/SelfExSR | benchmarks académiques, usage recherche |

## Poids pré-entraînés utilisés
| Poids | Usage | Source | Licence |
|---|---|---|---|
| VGG19 ImageNet (Simonyan & Zisserman, 2014), format Keras | perte perceptuelle du GAN, distance perceptuelle de repli | https://github.com/fchollet/deep-learning-models/releases (v0.1) | CC BY 4.0 (poids VGG d'origine) |
| AlexNet + couches LPIPS v0.1 (Zhang et al., 2018) | métrique LPIPS officielle (Colab) | paquet `lpips` / torchvision | BSD-2 (LPIPS), BSD-3 (torchvision) |

Aucun modèle de super-résolution pré-entraîné n'est utilisé : les trois modèles appris sont entraînés de zéro dans ce projet.
