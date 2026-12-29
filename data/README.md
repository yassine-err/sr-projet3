# Fiche des données

Aucune image n'est versionnée : `python data/download.py --bench` (et `--div2k 300 50` sur Colab).

| Jeu | Rôle | Images | Taille | Source |
|---|---|---:|---|---|
| BSD100 | entraînement (90) + validation (10) — config locale | 100 | 481×321 | SelfExSR (GitHub) |
| Urban100 | entraînement (90) + validation (10) — config locale | 100 | ~1024×768 | SelfExSR (GitHub) |
| DIV2K train HR | entraînement — config Colab (liste dans `splits/`) | 300 / 800 | ~2040×1400 | data.vision.ee.ethz.ch |
| DIV2K valid HR | validation — config Colab | 50 / 100 | ~2040×1400 | idem |
| Set5 | **test uniquement** | 5 | 256–512 px | SelfExSR (GitHub) |
| Set14 | **test uniquement** | 14 | 250–720 px | SelfExSR (GitHub) |

**Préparation** : recadrage à un multiple de 4 ; LR = réduction bicubique PIL ×4 ; patches HR aléatoires (96 px en local,
128–192 px sur Colab) avec retournements et rotations de 90° ; images DIV2K découpées en tuiles 480×480 (pas de 240) pour ne
jamais charger une image 2K entière pendant l'entraînement.

**Pourquoi BSD100 + Urban100 en local ?** DIV2K n'était pas accessible depuis l'environnement d'exécution utilisé pour
produire les résultats du rapport. Ces deux jeux sont disjoints de Set5 / Set14, donc le protocole de test reste valide.
Licences : voir `docs/LICENCES.md`.
