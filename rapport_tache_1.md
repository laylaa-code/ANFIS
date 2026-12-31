# Tâche 1 — Entraînement d’ANFIS par apprentissage hybride

**Projet 9 · Modélisation pour l’IA · Master IDIA**

Le modèle de Sugeno réglé à la main utilise des courbes choisies par nous. Ici, l’ordinateur les corrige à partir des données. L’apprentissage est **hybride** : les moindres carrés estiment les sorties des règles ([tâche 2](rapport_tache_2.md)), et la descente de gradient déplace les fonctions d’appartenance.

## 1. Ce que l’on apprend

Chaque fonction d’appartenance est une gaussienne avec un centre $c$ et une largeur $\sigma$.

$$
\mu(x)=\exp\left(-\frac{(x-c)^2}{2\sigma^2}\right),\qquad
w_r=\prod_j \mu_{j,r}(x_j),\qquad
\bar w_r=\frac{w_r}{\sum_s w_s},\qquad
\hat y=\sum_r \bar w_r f_r(x).
$$

| Paramètres | Nombre | Méthode |
|---|---:|---|
| Centres et largeurs (2 entrées × 3 courbes) | 12 | Descente de gradient |
| Conséquents (9 règles × 3 coefficients) | 27 | Moindres carrés |

## 2. Calcul des gradients

On cherche à réduire $E=\frac{1}{2N}\sum_i(\hat y_i-y_i)^2$. On applique la règle de la chaîne pour une observation, une courbe $\mu$ et une règle $r$ qui utilise cette courbe.

$$
\begin{aligned}
\frac{\partial E_i}{\partial \hat y}&=\hat y-y, &
\frac{\partial \hat y}{\partial w_r}&=\frac{f_r-\hat y}{\sum_s w_s}, &
\frac{\partial w_r}{\partial \mu}&=\frac{w_r}{\mu},\\
\frac{\partial \mu}{\partial c}&=\mu\,\frac{x-c}{\sigma^2}, &
\frac{\partial \mu}{\partial \sigma}&=\mu\,\frac{(x-c)^2}{\sigma^3}.
\end{aligned}
$$

La deuxième dérivée vient de $\hat y=\sum_r w_rf_r/\sum_r w_r$. En multipliant ces termes, $\mu$ se simplifie et $w_r/\sum_s w_s$ devient $\bar w_r$. On additionne ensuite sur les règles qui utilisent la courbe et on prend la moyenne sur les données.

$$
\boxed{\frac{\partial E}{\partial c}=\frac1N\sum_i(\hat y_i-y_i)\Big[\sum_{r}\bar w_{ir}(f_{ir}-\hat y_i)\Big]\frac{x_i-c}{\sigma^2}}
$$

$$
\boxed{\frac{\partial E}{\partial \sigma}=\frac1N\sum_i(\hat y_i-y_i)\Big[\sum_{r}\bar w_{ir}(f_{ir}-\hat y_i)\Big]\frac{(x_i-c)^2}{\sigma^3}}
$$

Les [tests](test_anfis.py) comparent ces formules à un gradient numérique, avec deux puis trois entrées. L’écart reste inférieur à $10^{-7}$.

## 3. La boucle hybride

À chaque époque, [le programme](anfis.py) effectue quatre opérations.

1. Calculer les poids des règles avec les courbes actuelles.
2. Estimer les conséquents `P` par moindres carrés.
3. Calculer la prévision et l’erreur, sur l’apprentissage et sur la validation.
4. Calculer les gradients et déplacer les centres et les largeurs.

**Taille des déplacements.** Le gradient est très petit. On garde donc sa direction et on fixe la longueur $k$ du déplacement.

$$
c\leftarrow c-k\,\frac{\partial E/\partial c}{\|g\|},\qquad
\sigma\leftarrow \max\left(\sigma-k\,\frac{\partial E/\partial \sigma}{\|g\|},\;0{,}05\right),
$$

où $\|g\|$ est la norme de tous les gradients réunis. Quand l’erreur d’apprentissage remonte, $k$ est divisé par deux.

**Choix des réglages.** On garde l’époque dont l’erreur de validation est la plus basse, avec les conséquents calculés pour les mêmes courbes. Trois valeurs initiales de $k$ ont été essayées, avec 150 époques chacune.

| $k$ initial | Meilleure époque | RMSE de validation (kW) |
|---:|---:|---:|
| 0,01 | 117 | 911,33 |
| 0,02 | 70 | 911,18 |
| **0,05** | **25** | **910,81** |

Les trois résultats sont presque égaux. Le choix de $k$ a donc peu d’influence ici. Les données de test n’ont pas servi à faire ces choix.

## 4. Résultats

### Courbes avant et après apprentissage

![Fonctions d’appartenance avant et après apprentissage](resultats/anfis/appartenances_avant_apres.png)

| Courbe | Centre avant (kW) | Centre après (kW) | Largeur avant (kW) | Largeur après (kW) |
|---|---:|---:|---:|---:|
| Puissance faible | 21 000 | 24 350 | 6 000 | 3 662 |
| Puissance moyenne | 33 000 | 38 391 | 6 000 | 4 359 |
| Puissance élevée | 45 000 | 44 052 | 6 000 | 4 506 |
| Variation : baisse | −10 000 | −9 429 | 5 000 | 5 955 |
| Variation : stable | 0 | 272 | 5 000 | 5 187 |
| Variation : hausse | 10 000 | 10 805 | 5 000 | 4 561 |

Les courbes de puissance changent le plus : elles deviennent plus étroites, et « moyenne » se rapproche de « élevée ». Les courbes de variation bougent peu.

### Erreur par époque

![RMSE par époque](resultats/anfis/erreur.png)

L’erreur d’apprentissage baisse vite, puis se stabilise. Les petites oscillations en validation sont inférieures à 1 kW.

### Apport de chaque étape sur la validation

| Modèle | RMSE (kW) | MAE (kW) |
|---|---:|---:|
| Sugeno réglé à la main | 1 528,61 | 1 169,25 |
| + moindres carrés (époque 0) | 913,70 | 619,43 |
| **+ gradient (ANFIS complet)** | **910,81** | **616,51** |

**Presque tout le gain vient des moindres carrés.** Le gradient retire seulement 3 kW de RMSE. Une fois les pentes des règles bien estimées, la position exacte des courbes compte peu.

### Comparaison finale sur le test

| Modèle | Paramètres | RMSE (kW) | MAE (kW) |
|---|---:|---:|---:|
| Dernière valeur connue | 0 | 2 564,59 | 1 856,79 |
| **Régression linéaire** | 3 | **842,50** | **580,93** |
| Sugeno réglé à la main | 16 | 1 569,65 | 1 255,22 |
| ANFIS | 39 | 851,90 | 588,07 |

ANFIS réduit la RMSE du Sugeno manuel de **45,7 %**. En revanche, la régression linéaire reste légèrement meilleure : la RMSE d’ANFIS est plus élevée de **1,1 %**, et ANFIS fait mieux que la régression 30 jours sur 73.

**Explication probable.** Avec ces deux entrées, la relation avec la puissance future est presque linéaire. Un modèle à 39 paramètres a donc peu de choses à apprendre de plus qu’un modèle à 3 paramètres. De plus, il apprend de janvier à août et il est testé d’octobre à décembre.

## 5. Limites

- L’avantage d’ANFIS sur la régression en validation (1,9 %) ne se retrouve pas sur le test.
- Après apprentissage, les courbes « moyenne » et « élevée » se recouvrent beaucoup. Les règles sont un peu moins faciles à interpréter.
- La descente de gradient peut s’arrêter dans un minimum local. Le résultat dépend des courbes de départ.
- Ajouter l’heure comme troisième entrée est une piste : la demande change selon le moment de la journée. Il faudrait alors 27 règles.

## 6. Reproduire

```bash
python -m unittest -v test_anfis
python anfis.py
```

La seconde commande recrée tous les fichiers de `resultats/anfis/`. Elle utilise uniquement `donnees/train.csv` et les paramètres du Sugeno manuel.
