# Réflexion éthique — super-résolution et détails inventés

## Le risque principal : une image « nette » n'est pas une image « vraie »
Un modèle de super-résolution ne récupère pas une information perdue : il **devine** des détails compatibles
avec l'image basse résolution. Les méthodes perceptuelles (GAN, diffusion) produisent des détails plausibles
qui peuvent être faux. Notre catalogue (`results/figures/hallucinations/catalogue.png`) le montre : textures
de végétation remplacées, motifs réguliers ré-inventés avec un autre pas, lettres déformées.
Ces inventions **restent cohérentes avec l'entrée** (ré-réduites, elles redonnent l'image LR) : elles sont donc
indétectables sans la vraie image haute résolution.

## Usages à proscrire ou encadrer
* **Preuve et enquête** (vidéosurveillance, plaques d'immatriculation, visages) : un chiffre ou un trait du visage
  inventé peut accuser à tort une personne. La sortie d'un modèle génératif ne doit jamais servir d'élément de preuve.
* **Imagerie médicale ou scientifique** : une lésion ou une structure inventée (ou effacée) peut fausser un diagnostic.
  Préférer des modèles orientés fidélité (L1) et toujours conserver l'original.
* **Patrimoine et archives** : une restauration « améliorée » ne doit pas être présentée comme un document d'origine.

## Mesures prises dans ce projet
* Comparaison systématique avec une méthode **fidèle** (bicubique, EDSR L1) et pas seulement perceptuelle.
* Carte d'**incertitude** de la diffusion (écart-type entre plusieurs tirages) affichée à côté du résultat ;
  la démo invite l'utilisateur à changer de graine pour voir ce qui varie.
* La démo affiche la méthode utilisée et un avertissement pour la diffusion ; recommandation : marquer
  les images générées (métadonnées ou mention « agrandie par IA »).
* Données : uniquement des jeux académiques publics (voir `LICENCES.md`), aucune donnée personnelle collectée.

## Biais et limites
* Les modèles sont entraînés sur des photos naturelles et urbaines : ils généralisent mal au texte, aux visages,
  aux dessins et aux images médicales, où ils inventent davantage.
* La dégradation simulée (bicubique parfaite, sans bruit ni compression) est plus simple que les vraies images
  de faible qualité : les performances réelles seront plus faibles.

## Coût environnemental
Entraînement complet en environ 1 h 20 sur 2 cœurs CPU (et environ 4 h prévues sur un GPU T4 pour la configuration
DIV2K) : impact faible, cohérent avec l'objectif « faible coût » du sujet.
