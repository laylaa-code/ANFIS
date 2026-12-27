# Tâche 2 — Estimation des conséquents d’ANFIS par moindres carrés

**Projet 9 · Modélisation pour l’IA · Master IDIA**

On cherche à prévoir la puissance électrique de la zone 1 de Tétouan une heure à l’avance. Sur la période de validation, apprendre les sorties des neuf règles fait passer la RMSE de **1 528,61 à 913,70 kW**. Les fonctions d’appartenance restent fixes pendant cette étape.

## 1. Préparer les entrées et les poids

Pour prévoir la puissance à 19 h, on utilise la puissance mesurée à 18 h et la variation de puissance entre 18 h et 19 h la veille. Ce sont les variables retenues dans [la préparation des données](preparation.py). Les deux entrées et la cible sont centrées et réduites avec les moyennes et écarts types d’apprentissage fournis par [le modèle manuel](sugeno_manuel.py).

Chaque entrée possède trois fonctions d’appartenance. On croise les niveaux de puissance (faible, moyenne, élevée) avec les évolutions de la veille (baisse, stabilité, hausse). On obtient $R=3^2=9$ règles. Pour une observation $i$, la fonction `forces` calcule des poids $\bar w_{ir}$ positifs ou nuls, de somme 1 sur les règles. Ils déterminent la contribution de chaque règle à la prévision.

La règle R5 correspond à une puissance moyenne et à une variation stable. Dans le modèle manuel, sa sortie est une constante. Après ajustement, sa sortie locale devient, en unités standardisées,

$$
f_5(x_1,x_2) \simeq 1{,}08576\,x_1 - 0{,}32800\,x_2 + 0{,}10884.
$$

Ce résultat est la contribution locale avant pondération. La prévision finale combine les neuf sorties. On ne peut donc pas lire l’un des coefficients de R5 comme l’effet global d’une entrée sur la puissance en kW.

## 2. Construire la matrice du problème

Pour $n$ entrées, la sortie locale de la règle $r$ est affine. Son dernier coefficient est la constante.

$$
f_r(x_i)=\sum_{j=1}^n p_{rj}x_{ij}+p_{r0},
\qquad
\hat y_i=\sum_{r=1}^R \bar w_{ir}f_r(x_i).
$$

Les poids varient d’une observation à l’autre. Pendant l’estimation des conséquents, les centres et les largeurs sont fixés, donc tous les poids sont connus. En développant la somme, on voit que chaque coefficient inconnu multiplie une quantité connue. La prédiction est ainsi **linéaire en ses coefficients** même si les poids dépendent des entrées de façon non linéaire.

On regroupe les coefficients dans un vecteur colonne $\theta$, règle par règle, dans le même ordre que `sugeno.predire`. Chaque ligne de la matrice $A$ contient un bloc par règle.

$$
\begin{aligned}
\theta &= (p_{11},\ldots,p_{1n},p_{10},\ldots,p_{R1},\ldots,p_{Rn},p_{R0})^\top,\\
A_i &= [\,\bar w_{i1}x_{i1},\ldots,\bar w_{i1}x_{in},\bar w_{i1},\ldots,
              \bar w_{iR}x_{i1},\ldots,\bar w_{iR}x_{in},\bar w_{iR}\,],\\
\hat y &= A\theta.
\end{aligned}
$$

**Exemple à deux règles.** Pour $x=(2,3)$ et des poids $(0{,}6,0{,}4)$, les deux blocs valent respectivement $(1{,}2,1{,}8,0{,}6)$ et $(0{,}8,1{,}2,0{,}4)$. Le dernier nombre de chaque bloc multiplie la constante de la règle. Les deux blocs occupent la même ligne de $A$, car une seule cible réelle est observée. Les règles sont donc ajustées ensemble.

| Objet | Taille générale | Données de Tétouan |
|---|---|---|
| Entrées `X` | $N \times n$ | 34 836 × 2 |
| Cible `y` | $N$ | 34 836 |
| Poids `w_bar` | $N \times R$ | 34 836 × 9 |
| Matrice `A` | $N \times R(n+1)$ | 34 836 × 27 |
| Vecteur `theta` | $R(n+1)$ | 27 |
| Conséquents `P` | $R \times (n+1)$ | 9 × 3 |

## 3. Justifier les moindres carrés par le maximum de vraisemblance

### Modèle probabiliste

Conditionnellement à la matrice $A$, supposons que $y=A\theta+\varepsilon$ avec des erreurs indépendantes, centrées, gaussiennes et de variance commune $s^2>0$. La densité de l’observation $i$ vaut

$$
p(y_i\mid A_i,\theta,s^2)=\frac{1}{\sqrt{2\pi s^2}}
\exp\left(-\frac{(y_i-A_i\theta)^2}{2s^2}\right).
$$

L’indépendance permet de multiplier les densités. En posant $S(\theta)=\|y-A\theta\|_2^2$, on obtient

$$
L(\theta,s^2)=\prod_{i=1}^{N}p(y_i\mid A_i,\theta,s^2)
=(2\pi s^2)^{-N/2}\exp\left(-\frac{S(\theta)}{2s^2}\right).
$$

Le logarithme est strictement croissant. Il conserve donc le maximum et transforme le produit en somme.

$$
\ell(\theta,s^2)=-\frac{N}{2}\ln(2\pi s^2)
-\frac{1}{2s^2}\|y-A\theta\|_2^2.
$$

Pour tout $s^2>0$ fixé, le premier terme est constant en $\theta$ et le facteur devant $S(\theta)$ est négatif. Par conséquent,

$$
\boxed{\arg\max_\theta\ell(\theta,s^2)=\arg\min_\theta\|y-A\theta\|_2^2.}
$$

### Équations normales et calcul numérique

En développant le carré puis en dérivant par rapport à $\theta$, on trouve

$$
\begin{aligned}
S(\theta)&=y^\top y-2\theta^\top A^\top y+\theta^\top A^\top A\theta,\\
\nabla_\theta S&=2A^\top(A\theta-y),\\
\nabla_\theta S=0 &\iff A^\top A\hat\theta=A^\top y.
\end{aligned}
$$

La hessienne $2A^\top A$ est positive semi-définie puisque $v^\top(2A^\top A)v=2\|Av\|^2\geq 0$. Toute solution des équations normales minimise donc le critère. Ici, les 27 colonnes de $A$ sont linéairement indépendantes et la solution est unique.

En pratique, une règle rarement activée peut produire des colonnes presque nulles. Former $A^\top A$ aggrave les problèmes de conditionnement. [La fonction d’estimation](moindres_carres.py) utilise directement `np.linalg.lstsq(A, y, rcond=None)`. Si plusieurs solutions minimisent le critère, elle retient celle de norme euclidienne minimale. La remise en forme de $\hat\theta$ fournit une ligne de `P` par règle.

### Variance estimée

En posant $v=s^2$ et en gardant $\hat\theta$ fixé, on obtient

$$
\frac{\partial\ell}{\partial v}
=-\frac{N}{2v}+\frac{S(\hat\theta)}{2v^2}
=\frac{S(\hat\theta)-Nv}{2v^2}.
$$

Pour une somme des carrés strictement positive, la dérivée passe du positif au négatif en

$$
\boxed{\hat s^2_{\mathrm{MV}}=\frac{\|y-A\hat\theta\|_2^2}{N}.}
$$

Le dénominateur $N$ découle de la maximisation de la vraisemblance. La correction par les degrés de liberté répond à l’objectif distinct d’estimation sans biais. Sur l’apprentissage, on trouve environ 0,02096 en unités standardisées au carré, soit un écart type de 1 055,96 kW après retour à l’échelle physique.

## 4. Vérifier le calcul

Les [tests automatisés](test_moindres_carres.py) utilisent la graine 42. Pour les deux premiers, on choisit neuf règles et une matrice de coefficients au hasard. On calcule les poids avec les fonctions de la tâche 3, puis `predire` génère les cibles. Le solveur doit retrouver les sorties en utilisant uniquement les entrées, les poids et les cibles.

| Essai | Résultat |
|---|---|
| Signal sans bruit | Écart maximal de $1{,}11\times10^{-14}$ sur 2 000 prédictions, inférieur à la tolérance de $10^{-10}$. |
| Bruit gaussien d’écart type 0,1 | Écart type résiduel de 0,10057. Les prédictions se rapprochent du signal initial, sans reproduire toutes les perturbations. |
| Une règle inactive | Les coefficients de la règle inactive sont nuls et la règle active restitue la bonne équation. |
| Trois entrées et 27 règles simulées | La matrice retournée a 27 lignes et 4 colonnes. Les prédictions retrouvent les cibles sans bruit. |
| Données incorrectes | Les dimensions incohérentes, les poids invalides et les valeurs non finies sont rejetés. |

## 5. Comparer les prévisions sur les données de Tétouan

[Le script de validation](validation_moindres_carres.py) applique le découpage chronologique de `preparation.decouper` à `donnees/train.csv`. On ajuste les modèles sur 34 836 observations du 2 janvier au 31 août 2017. Six créneaux de dix minutes séparent cette période des 6 906 observations de validation, du 1er septembre au 18 octobre 2017. La régression est réestimée sur ce même bloc d’apprentissage. Les poids du Sugeno manuel et du modèle ajusté sont identiques pour une même entrée.

Les sorties standardisées sont reconverties en kW avant le calcul des erreurs avec `regression.evaluer`. La MAE est l’écart absolu moyen. La RMSE donne davantage de poids aux grands écarts.

| Modèle | RMSE de validation (kW) | MAE de validation (kW) |
|---|---:|---:|
| Régression linéaire | 928,72 | 622,55 |
| Sugeno manuel | 1 528,61 | 1 169,25 |
| **Sugeno avec conséquents estimés** | **913,70** | **619,43** |

La RMSE baisse de **40,2 %** par rapport au Sugeno manuel et de **1,6 %** par rapport à la régression. Le gain sur la régression est modeste. Les largeurs du Sugeno manuel ont déjà été choisies sur cette période de validation. Les performances sur le test final sont données dans le [rapport de la tâche 1](rapport_tache_1.md).

[Conséquents standardisés des neuf règles](resultats/moindres_carres/consequents.csv) · [Scores de validation](resultats/moindres_carres/scores_validation.csv)

## 6. Les erreurs ressemblent-elles à un bruit gaussien indépendant ?

Le résidu $e_i=y_i-\hat y_i$ est positif quand le modèle sous-estime la puissance. L’histogramme compare les résidus d’apprentissage à une loi normale de même moyenne et de même variance. Le graphique est centré sur la zone de forte densité. Le calcul des statistiques inclut toutes les observations.

![Histogramme des résidus et densité normale ajustée](resultats/moindres_carres/residus.png)

Le pic autour de zéro est plus marqué que celui de la normale ajustée. **1,80 %** des résidus s’écartent de leur moyenne de plus de trois écarts types, contre environ **0,27 %** pour une loi normale. Les erreurs extrêmes sont donc plus fréquentes que ne le prévoit cette loi.

L’histogramme seul ne renseigne pas sur l’indépendance temporelle. La corrélation entre résidus espacés de dix minutes atteint **0,826**. Deux prévisions successives ont tendance à se tromper dans le même sens et avec des amplitudes proches.

Ces observations rendent peu plausible l’hypothèse d’un bruit gaussien indépendant. L’équivalence avec le maximum de vraisemblance est une propriété du modèle probabiliste supposé. Les moindres carrés restent valables pour minimiser l’erreur quadratique à poids fixés.

## 7. Reproduire et intégrer à la tâche 1

Depuis la racine du dépôt, avec les dépendances de `requirements.txt`, lancer les deux commandes suivantes. Les données préparées et les paramètres manuels sont déjà fournis dans le dépôt.

```bash
python -m unittest -v test_moindres_carres
python validation_moindres_carres.py
```

La première commande effectue les cinq tests. La seconde régénère les deux CSV et l’histogramme dans `resultats/moindres_carres/`. Elle utilise uniquement le fichier d’apprentissage et les paramètres du Sugeno manuel. Pour recréer ces paramètres si nécessaire, lancer `python sugeno_manuel.py` en amont.

La boucle hybride d’[anfis.py](anfis.py) utilise les fonctions suivantes. À chaque itération, les entrées `X` et la cible `y` sont standardisées selon les statistiques d’apprentissage.

```python
from moindres_carres import estimer_consequents
from sugeno import appartenance, forces, predire

mu = appartenance(X, c, sigma)
w_bar = forces(mu, regles)
P = estimer_consequents(X, y, w_bar)
y_pred, f = predire(X, w_bar, P)
```

La tâche 1 utilise ensuite `y_pred` et `f` pour calculer les gradients et modifier `c` et `sigma`. Toute mise à jour des prémisses change les poids. Il faut donc recalculer les poids et réestimer `P` après la dernière mise à jour avant de figer le modèle. En validation et en test, les poids sont recalculés pour les nouvelles entrées avec les paramètres appris et `P` reste fixe.

**Vérification effectuée.** La reconstruction des observations d’apprentissage depuis le fichier brut et le recalcul des paramètres de Sugeno ont donné les mêmes données et paramètres que ceux du dépôt. Les coefficients, les scores et le graphique ont été reproduits. La vérification des équations normales et de l’égalité entre $A\hat\theta$ et `sugeno.predire` a également réussi.

**Intégration vérifiée.** La boucle hybride d’`anfis.py` a été relancée depuis ses paramètres initiaux. À l’époque 0, elle retrouve exactement les scores de cette partie, soit une RMSE de validation de 913,70 kW.
