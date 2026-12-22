# Solutions des trois TP de modélisation mathématique

Sources : [TP1](https://cours.gclab.fr/modelisation/tp1-matrice-svd/), [TP2](https://cours.gclab.fr/modelisation/tp2-marche-aleatoire/), [TP3](https://cours.gclab.fr/modelisation/tp3-gradient-bifurcation/), Christophe Guyeux, IUT Nord Franche-Comté. Les scripts sont des solutions rédigées avec assistance en suivant la numérotation des exercices. Le corpus du TP2 vient des fables de La Fontaine (domaine public).

## Exécution

Depuis le dossier `tp/` :

```bash
python -m pip install -r requirements.txt
python tp1.py
python tp2.py
python tp3.py
```

Le TP1 utilise automatiquement la photo de Grace Hopper distribuée par Matplotlib. On peut aussi préciser `--image chemin.jpg`. Le mode `python tp1.py --demo` utilise une matrice synthétique pour tester les algorithmes sans Matplotlib. Les trois scripts ont été exécutés intégralement avec NumPy, Matplotlib, Pillow, NetworkX et SciPy. Les sorties de console sont incluses. Le fichier tp1_resultats.txt correspond à la vraie photographie de Grace Hopper, et tp1_demo_resultats.txt à l’essai sur données synthétiques.

## TP1 – SVD et rang faible

### 1.1
La photo utilisée a 600 × 512 coefficients et un rang de 512. Une reconstruction exacte avec moins de 512 composantes ne peut donc pas fonctionner. Cela n'exclut pas une approximation.

### 2.1
On divise la somme des carrés des k premières valeurs singulières par celle de toutes. Pour la photo, les mesures obtenues sont 92,97 % pour 10 et 98,81 % pour 50. Il y a donc une grande concentration de l'énergie au début du spectre.

### 3.1
Le code calcule les deux erreurs pour tous les rangs demandés :
- erreur numérique par reconstruction et norme de Frobenius ;
- erreur théorique par la norme de la queue du spectre.

Ces valeurs sont égales à l'arrondi près. Le test sur la vraie photo a vérifié cette égalité. Les erreurs mesurées sont 0,5185 à k=1, 0,2651 à k=10, 0,1090 à k=50 et 0,0267 à k=200. La mauvaise utilisation de V au lieu de Vᵀ est détectée par la comparaison des erreurs, et non uniquement par les dimensions.

### 4.1
On stocke k(m+n+1) nombres. Avec m=600 et n=512, le seuil théorique vaut environ 276,01 : le rang entier 276 reste légèrement moins coûteux, et 277 est le premier rang strictement plus coûteux. Les seuils de précision mesurés sont k=57 (10 %), k=125 (5 %) et k=307 (1 %). Ils montrent que conserver une qualité élevée coûte parfois davantage que conserver l'original. En pratique les tailles en octets dépendent aussi du format des nombres et du fichier.

### 5.1
Résultat mesuré sur les matrices spécifiées : les rangs sont 3 sans bruit, 150 avec bruit ; les trois premières valeurs singulières avec bruit sont 177,50, 165,49 et 138,66, suivies de 12,77. Le rapport σ₃/σ₄ vaut 10,86. Le bruit augmente le rang exact mais ne supprime pas la structure principale.

### 6.1
La puissance itérée cherche seulement la valeur singulière dominante. Le code mesure l'erreur relative et la durée pour 1, 5, 10 et 50 itérations. Sur la photo, les erreurs relatives obtenues sont 3,89×10⁻³ après une itération, 1,08×10⁻¹² après cinq et 1,49×10⁻¹⁶ après dix : précision machine. Les durées varient avec la machine. Une SVD complète reste utile si l'on veut aussi les autres composantes.

### 6.2
768² = 589 824 paramètres ; la factorisation de rang 8 compte 2 × 768 × 8 = 12 288 paramètres, soit 2,08 %.

## TP2 – Chaînes de Markov et texte

### 1.1
Les sept lignes de P somment à 1. Une ligne décrit les destinations possibles à partir d'une page. Les colonnes décrivent des contributions de pages différentes et leur somme n'a pas cette signification. Résultat calculé : [2,2 ; 1,033 ; 2,033 ; 1 ; 0,2 ; 0,2 ; 0,333].

### 2.1
Après 30 pas, l'écart maximal entre un départ sur contact et un départ uniforme vaut 0,0002530. La différence diminue, et sur ce graphe la position tend vers une distribution stable.

### 2.2
Avec la ligne contact laissée à zéro, la masse diminue : 0,857143 après 1 pas ; 0,741572 après 10 ; 0,203199 après 100. Un sommet vide doit être corrigé pour conserver la probabilité. La version PageRank du script redistribue uniformément cette masse : la somme revient à 1.

### 3.1
Le score de tp vaut 0,3167 et celui d'accueil 0,2152, soit 0,10146 de différence pour quatre liens entrants chacune. Les pages qui citent tp lui transmettent une part plus importante de leur score, notamment exos qui n'a qu'une sortie.

### 3.2
| d | Itérations | Écart max-min |
|---:|---:|---:|
| 0,50 | 27 | 0,1491 |
| 0,85 | 63 | 0,2812 |
| 0,99 | 104 | 0,3420 |

L'amortissement accentue les écarts et ralentit la convergence. Le test de normalisation par colonnes produit une matrice dont les lignes ne somment pas toutes à 1. Attention : la somme du résultat peut néanmoins valoir 1 sur ce contre-exemple, car le départ uniforme reste fixe avec cette mauvaise normalisation. Il faut donc réellement vérifier les lignes. L’écart maximal mesuré avec NetworkX est de 4,05×10⁻¹³.

### 4.1
Le programme compte 25 symboles, 1 228 paires observées et 195 cases non nulles sur 625. Après q, u a une probabilité de 1. Les zéros représentent souvent une absence d'observation et non une interdiction.

### 5.1
À température 0,3 les transitions fortes dominent et le texte se répète. À 1, les choix respectent les probabilités apprises. À 3, des transitions moins fréquentes apparaissent davantage. Le modèle ne connaît que le caractère précédent, ce qui explique son manque de sens.

### 5.2
Résultats calculés : entropie uniforme 4,6439 ; marginale 3,9813 ; conditionnelle 2,9321 bits par caractère. Le contexte économise 1,0492 bit par rapport aux fréquences seules.

## TP3 – Gradient et dynamique

### 1.1
Les différences finies deviennent imprécises quand h est trop grand (troncature) ou trop petit (arrondis et soustraction de valeurs proches). Les pas optimaux sont à chercher numériquement. Les ordres théoriques sont racine(eps) ≈ 1,49×10⁻⁸ pour la différence avant et racine cubique(eps) ≈ 6,06×10⁻⁶ pour la centrée. Le minimum précis dépend des arrondis.

### 2.1 et 2.2
La partie dérivée du dual transporte les dérivées par les règles de composition. Pour exp(sin(x)) au point 1,5, le calcul reproduit la formule analytique sans choix de h. Pour sin(x)/x au point 2, le résultat est environ 0,454649 et sa dérivée −0,435398. La division suit la règle du quotient, et le test 1/x vérifie aussi la division inversée.

### 3.1
Le gradient analytique de Rosenbrock en (-1,2 ; 1) donne (-215,6 ; -88). Le gradient automatique retrouve les deux composantes.

### 3.2
Après 5 000 pas, le meilleur des quatre pas fixes étudiés vaut 0,002 et donne f ≈ 5,48×10⁻⁵. BFGS de SciPy atteint 2,535×10⁻¹⁵ en 32 itérations et 39 évaluations de fonction ; la comparaison a été exécutée. BFGS exploite une approximation de la courbure. Un test montre qu'un pas de 0,01 fait exploser Rosenbrock, alors qu'il convient à la quadratique simple.

### 4.1
Avec une courbure L, la convergence exige 0 < η < 2/L. Les directions de courbure λ sont multipliées par 1−ηλ. Pour c=1 et η=1,9/L, la norme mesurée est 9,98×10⁻¹⁰ ; à 2/L elle reste √2 ; à 2,05/L elle dépasse 24 455. La valeur absolue du multiplicateur passe sous 1, à 1, puis au-dessus.

### 4.2
À η=1,9/L :
| Conditionnement | Norme finale |
|---:|---:|
| 1 | 9,98×10⁻¹⁰ |
| 10 | 7,06×10⁻¹⁰ |
| 19 | 9,98×10⁻¹⁰ |
| 30 | 2,07×10⁻⁶ |
| 100 | 2,16×10⁻² |

La direction raide est multipliée par −0,9 ; la direction moins raide par 1−1,9/κ. Au-delà de κ=19, la deuxième direction devient la plus lente. Le comportement initial n'est donc pas monotone.

### 5.1
Les mesures confirment les changements vers 2 (cycle 2), 2,45 (cycle 4), 2,55 (cycle 8), 2,57 (régime non périodique observé) et une divergence à 3,0001. Il existe des fenêtres périodiques dans la zone chaotique ; compter des valeurs distinctes ne démontre pas à lui seul un chaos mathématique. Au seuil 2, le transitoire est lent et le compteur peut donner 200 valeurs malgré la convergence. À η=2,5, le départ 0,4 demeure sur deux valeurs, mais 0,37 et 0,41 atteignent un cycle de quatre : un seul point initial ne suffit pas.

### 5.2
Avec r=η+1 et A=−(η+1)/η, x=A u+1 transforme la récurrence en suite logistique. Après 50 itérations, les écarts maximum calculés sont 2,31×10⁻¹⁶ pour η=1,5, 5,55×10⁻¹⁶ pour 2,3 et 5,19×10⁻⁶ pour 2,8. Les arrondis sont amplifiés quand la dynamique devient sensible aux perturbations.

## Usage de l'assistance

Les solutions, les commentaires et les essais ont été préparés avec ChatGPT. Les exercices doivent être relus, lancés sur la machine de rendu, et compris avant l'oral. Les résultats des trois scripts ont été vérifiés dans l’environnement Python du projet.


Les figures PNG générées par Matplotlib sont disponibles : `graphiques_tp1/reconstructions.png`, `graphiques_tp1/spectre.png`, `matrice_bigrammes.png` et `bifurcations.png`. Les fichiers SVG de secours sont aussi conservés.
