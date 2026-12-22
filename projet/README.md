# Réseau de connaissances dans Outer Wilds

**Attention : spoilers sur le jeu de base.** Le DLC n’est pas étudié.

## Problématique
Une marche aléatoire sur un réseau de découvertes permet-elle de repérer les indices importants pour la progression ? Les résultats du PageRank coïncident-ils avec les apports indispensables au voyage final ?

## Lancement
- Ouvrir `reseau_outer_wilds.html` dans un navigateur. Aucun serveur requis. Cliquer sur un sommet, filtrer les thématiques, modifier α et la personnalisation.
- Python 3.10+ : `python analyse.py` produit le classement et les mesures dans `resultats/` sans bibliothèque externe.
- Pour la référence du cours et le graphique : `python -m pip install -r requirements.txt`, puis relancer `python analyse.py`.
- Tests : `python -m unittest -v`.

Le projet est autonome ; les solutions aux TP se trouvent séparément dans le dossier ../tp/.

## Données et choix de modélisation
Les sommets sont des concepts ou des lieux sélectionnés ; les flèches représentent des liens d’aide à la compréhension ou à l’accès. Ce graphe original n’est ni l’extraction intégrale du journal du jeu, ni un graphe d’obligations strictes. Les descriptions sont des reformulations et chaque arc a une justification dans `reseau.json`. Les coordonnées x/y servent seulement à l’affichage. Les sources documentaires y sont listées. Les poids sont uniformes, et aucun comportement réel de joueur n’a été mesuré.

Dans cette approximation, le cœur fonctionnel, les coordonnées et le vaisseau sont les trois apports essentiels au voyage final. La Lune quantique apporte du contexte narratif mais n’est pas indispensable à ce voyage. L’arc Solanum → Œil traduit un lien d’interprétation et non une condition de victoire.

## Méthode mathématique
On construit la matrice P : P[i,j] = 1/d(i) si i → j, sinon 0. Les lignes sans sorties sont remplacées par le vecteur de personnalisation v. On calcule le vecteur colonne p par itération : p(k+1) = α Pᵀ p(k) + (1−α)v. On part d'une loi uniforme et on s'arrête pour un écart L1 inférieur à 10⁻¹². α est compris entre 0 inclus et 1 exclu. α = 0 donne directement v ; le terme de redémarrage évite le piégeage permanent dans un sommet terminal.

Une seconde méthode indépendante résout le système (I−αPᵀ)p=(1−α)v par élimination de Gauss. NetworkX fournit une comparaison supplémentaire quand ses dépendances sont disponibles. On mesure l’erreur L1 et le nombre d’itérations pour α ∈ {0, 0,5, 0,85, 0,95, 0,99}, en mode uniforme et dans quatre personnalisations thématiques.

## Expériences à discuter
- Compare le classement uniforme aux classements thématiques. Une modification de v change le sens du classement.
- Compare le classement aux trois apports essentiels : un score élevé indique une concentration des marches, pas une condition nécessaire. Le sommet final est terminal et reçoit plusieurs arcs ; cette convention influence son score.
- Examine la convergence pour des valeurs croissantes d'α. Le nombre d’itérations peut augmenter lorsque l’algorithme dépend davantage du graphe.
- Teste la suppression ou l’ajout d’un lien que tu as vérifié dans le jeu. Explique la variation observée et documente ton choix.
- Une extension consiste à coder des prérequis logiques ET, car PageRank ne distingue pas une conjonction nécessaire de chemins alternatifs.

## Limites / préparation à l'oral
Ce réseau n’est pas exhaustif. Les arcs sont choisis et non mesurés. Plusieurs chemins peuvent être découverts dans un ordre libre. Une marche sur le graphe ne reproduit ni la géographie ni la chronologie d'une boucle en jeu. Les scores ne prétendent pas indiquer une stratégie optimale réelle. Il faudra vérifier les relations sur tes propres découvertes et expliquer chaque ligne du calcul.

## Usage de l’IA
ChatGPT a aidé à proposer la structure du graphe, les reformulations, le code et les tests. À compléter avant le rendu : indique les arcs, expériences et résultats que tu as personnellement vérifiés et les modifications réalisées. Ne présente pas l’assistance comme un travail personnel déjà vérifié.


## Résultats effectivement obtenus
Le graphe contient 26 sommets et 31 arcs. Pour α=0,85, l’itération donne 57 pas (tolérance 10⁻¹²). L’écart L1 avec Gauss est de 2,745×10⁻¹³ et celui avec NumPy est également de 2,745×10⁻¹³. Les trois comparaisons ont été exécutées : l’écart L1 avec NetworkX est de 4,615×10⁻¹³.

Les trois apports essentiels sont classés 2e (coordonnées, 10,49 %), 5e (cœur, 5,85 %) et 9e (vaisseau, 4,28 %). L’objectif terminal arrive premier (20,63 %). La rencontre optionnelle avec Solanum est 6e, devant le vaisseau indispensable ; c’est un contre-exemple à l’assimilation de PageRank à l’utilité stricte pour finir le jeu.

En mode uniforme, α=0, 0,5, 0,85, 0,95 et 0,99 donnent respectivement 1, 28, 57, 73 et 82 itérations. L’évolution est cohérente avec une contraction plus faible lorsque α augmente. Ces résultats portent uniquement sur le graphe proposé.
## Expérience 2 — Comparer des stratégies d'exploration

Le PageRank classique donne un poids à une découverte en suivant les liens d'information. Il ne sait pas si cette découverte est indispensable au but. Pour comparer, on construit un deuxième modèle simplifié, où une découverte peut être acquise si **tous** ses prérequis sont déjà connus. Ces prérequis sont écrits dans le dictionnaire `PRE` de `experiences.py`. Ils constituent des hypothèses explicites, pas un relevé de contraintes exactes du jeu.

La variante utilise les arcs inverses du graphe des prérequis : on part de l'objectif et on remonte vers les connaissances nécessaires. Le vecteur de redémarrage est concentré sur l'objectif. L'algorithme PageRank est exactement le même, mais la matrice et la distribution changent. Les scores des éléments hors des ancêtres de l'objectif valent zéro.

Pour chaque stratégie, 1 000 simulations utilisent les graines 0 à 999. À chaque étape, une seule découverte accessible est choisie, avec un coût égal à 1. Le nombre d'étapes inclut l'objectif final. Les égalités de score sont départagées aléatoirement. On ne simule ni les déplacements ni le temps réel.

| Stratégie | Moyenne | Médiane | Min | Max |
|---|---:|---:|---:|---:|
| Aléatoire | 25,80 | 26 | 23 | 26 |
| PageRank classique | 23,80 | 25 | 17 | 26 |
| PageRank orienté but | 15,00 | 15 | 15 | 15 |

![Comparaison des stratégies](resultats/exploration.svg)

Dans ce modèle, les ancêtres de l'objectif, objectif compris, sont au nombre de 15. Il faut donc au moins 15 étapes. La méthode orientée but évite les 11 autres découvertes. C'est un résultat attendu : elle utilise directement la connaissance préalable des dépendances, contrairement aux deux autres méthodes. Ce n'est pas la preuve qu'un joueur réel explorerait plus vite. Le PageRank classique améliore légèrement le score moyen par rapport à la stratégie aléatoire, mais n'identifie pas tous les prérequis. Une simple recherche en profondeur sur le graphe des prérequis suffirait également à trouver les 15 sommets. La variante PageRank apporte surtout une notion de priorité graduelle entre eux.

## Expérience 3 — Sensibilité aux liens

On retire chaque arc, un par un, puis on recalcule le PageRank classique avec α=0,85. On compare les deux vecteurs par l'écart L1 = somme des valeurs absolues des variations. Plus cet écart est grand, plus le classement dépend de l'arc concerné. Le classement initial reste fixe comme référence : les suppressions ne sont pas cumulées.

![Influence des liens](resultats/suppression_liens.svg)

L'arc Module de suivi → Coordonnées de l'Œil produit l'écart le plus élevé (0,2403). Dans notre modèle, le module n'a qu'une sortie : supprimer ce lien redirige sa probabilité selon la distribution de redémarrage. L'effet est donc important. Retirer Coordonnées → Objectif final crée également un sommet sans sortie et réduit le score du but d'environ 7,77 points de pourcentage.

Cet essai révèle une vraie fragilité : l'importance calculée dépend de la manière de représenter les relations. Ce résultat justifie de documenter chaque arc et de ne pas présenter le classement comme une vérité absolue.

## Graphiques

![Convergence](resultats/convergence.svg)

![Classement](resultats/classement.svg)

Les graphiques SVG sont générés avec Python sans dépendance supplémentaire. Ils se trouvent dans `resultats/` avec les CSV bruts, notamment `exploration_detail.csv` (3 000 simulations) et `suppression_liens.csv` (31 essais). La convergence et les comparaisons NumPy et NetworkX sont générées par `analyse.py`. La figure `resultats/convergence.png` a été produite par Matplotlib.

## Lancer toutes les expériences

Depuis le dossier `projet/` :

```bash
python -m pip install -r requirements.txt
python analyse.py
python experiences.py
python -m unittest -v
```

Sans les bibliothèques externes, les calculs manuels et les expériences restent exécutables. L’environnement complet a été vérifié avec NumPy 2.5.5, NetworkX 3.7, SciPy 1.18.1 et Matplotlib 3.11.2. Les huit tests automatisés réussissent, y compris les comparaisons NumPy et NetworkX.

## Pour aller plus loin (non implémenté)

Le modèle ne prend pas en compte la durée de la boucle, le déplacement physique, le coût des indices ou le fait qu'un joueur ne connaît pas à l'avance les prérequis. Des coûts distincts et des prérequis alternatifs OU constitueraient une suite logique. Ils n'ont pas été ajoutés pour conserver un périmètre raisonnable.


