# Fiche des modèles

| | EDSR-lite (L1) | GAN (ESRGAN léger) | Diffusion SR3-lite |
|---|---|---|---|
| Tâche | super-résolution ×4 | super-résolution ×4 | super-résolution ×4 (génère le résidu HR − bicubique) |
| Architecture | 8 blocs résiduels × 48 canaux, sous-pixel ×2 ×2, sortie = bicubique + résidu | même générateur ; discriminateur convolutif à normalisation spectrale (0,29 M) | U-Net 3 niveaux (32/64/128 canaux), embedding temporel, schedule cosinus T = 1000, paramétrisation v, EMA 0,999 |
| Paramètres | 0,52 M | 0,52 M | 1,44 M |
| Perte | L1 | 0,01·L1 + 1·VGG19 conv5_4 + 0,005·adversariale relativiste | MSE sur v |
| Entraînement (config locale) | 3 342 it., lot 16, patches 96 px, Adam 3e-4 cosinus, 22 min CPU | 1 104 it. depuis EDSR, lot 8, Adam 1e-4, 22 min CPU | 4 713 it., lot 16, patches 64 px, Adam 2e-4, 38 min CPU |
| Données | 180 images BSD100 + Urban100 | idem | idem |
| Inférence | 0,13 s / image Set14 (CPU) | 0,12 s | 10,7 s (20 étapes DDIM) ; 1,0 s (2 étapes) |
| PSNR-Y / SSIM Set5 | 30,87 / 0,8751 | 28,70 / 0,8320 | 27,79 / 0,7765 (20 ét.) ; 30,32 / 0,8556 (2 ét.) |
| PSNR-Y / SSIM Set14 | 27,76 / 0,7605 | 26,45 / 0,7225 | 25,87 / 0,6744 (20 ét.) ; 27,40 / 0,7461 (2 ét.) |
| Zones inventées | 0,02 % | 0,72 % | 8,91 % |

## Usage prévu
Démonstration pédagogique et comparaison de méthodes de super-résolution sur des photos naturelles légèrement réduites.

## Hors périmètre
Preuve judiciaire, lecture de plaques ou de visages, imagerie médicale, documents d'archives : les modèles GAN et diffusion
peuvent produire des détails faux mais plausibles (voir `ethique.md` et le catalogue).

## Limites connues
* Dégradation idéale (bicubique sans bruit ni compression) : performances plus faibles sur de vraies images dégradées.
* Entraînement court sur CPU : les chiffres sont en dessous des modèles publiés (EDSR complet : 32,46 dB sur Set5) ;
  la configuration `colab_div2k.yaml` (DIV2K, modèles plus grands, GPU) doit les améliorer.
* Diffusion : avec peu de paramètres, les détails générés en 20 étapes sont moins justes que la moyenne (2 étapes).
* Le texte, les motifs répétitifs repliés et les textures fines (herbe, plumes, cheveux) sont les cas les plus fragiles.
