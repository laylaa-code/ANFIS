# Prévision de la puissance électrique à Tétouan

Le projet estime toutes les dix minutes la puissance électrique que demandera la zone 1 de Tétouan une heure plus tard. Il compare trois modèles sur les mêmes observations : une régression linéaire, un système flou de Sugeno réglé à la main et un ANFIS, dont les paramètres sont appris à partir des données.

## Résultats sur le test

| Modèle | Paramètres | RMSE (kW) | MAE (kW) |
|---|---:|---:|---:|
| Dernière valeur connue | 0 | 2 564,59 | 1 856,79 |
| **Régression linéaire** | 3 | **842,50** | **580,93** |
| Sugeno réglé à la main | 16 | 1 569,65 | 1 255,22 |
| ANFIS | 39 | 851,90 | 588,07 |

L’apprentissage réduit de 45,7 % la RMSE du Sugeno réglé à la main. La régression linéaire reste légèrement meilleure qu’ANFIS (1,1 % d’écart), car la relation entre ces deux entrées et la puissance future est presque linéaire.

![Une semaine de test](resultats/comparaison/semaine.png)

## Exécution

Depuis le dossier `ANFIS`, avec Python 3.12 ou plus récent, installer les dépendances puis lancer les scripts dans cet ordre.

```bash
python -m pip install -r requirements.txt
python regression.py
python sugeno_manuel.py
python validation_moindres_carres.py
python anfis.py
python comparaison.py
```

Les tests se lancent avec `python -m unittest -v`.

| Script | Rôle | Résultats |
|---|---|---|
| `preparation.py` | Contrôle et découpage des données | `donnees/` |
| `regression.py` | Régression linéaire, fonctions RMSE et MAE | `resultats/` |
| `sugeno.py` | Calculs communs aux deux modèles flous | |
| `sugeno_manuel.py` | Sugeno réglé à la main | `resultats/sugeno/` |
| `moindres_carres.py` | Estimation des conséquents | |
| `validation_moindres_carres.py` | Contrôle des moindres carrés | `resultats/moindres_carres/` |
| `anfis.py` | Apprentissage hybride d’ANFIS | `resultats/anfis/` |
| `comparaison.py` | Comparaison finale sur le test | `resultats/comparaison/` |

Le fichier source est inclus dans `donnees/tetouan.csv`. Le script `regression.py` régénère les jeux d’apprentissage et de test.

## Préparation des données

Le script `preparation.py` contrôle les dates, les doublons, les valeurs de puissance et la régularité des mesures. Les 52 416 relevés de 2017 sont valides et espacés de dix minutes.

Chaque ligne correspond à une heure cible *t*, indiquée par `date_cible`. Les deux entrées utilisent uniquement les mesures disponibles une heure avant *t*.

| Colonne | Rôle | Calcul |
|---|---|---|
| `puissance_1h_kw` | Niveau de demande actuel, x₁ | P(t − 1 h) |
| `variation_veille_kw` | Évolution sur le même créneau la veille, x₂ | P(t − 24 h) − P(t − 25 h) |
| `cible_kw` | Puissance à prévoir, y | P(t) |

Pour prévoir la puissance à 19 h, le modèle utilise la mesure de 18 h et la variation observée entre 18 h et 19 h la veille. Les 150 premiers relevés fournissent les 25 heures d’historique nécessaires.

Les fichiers `donnees/train.csv` et `donnees/test.csv` conservent l’ordre chronologique. La première prévision de test est émise le 18 octobre à 23 h pour le 19 octobre à minuit. Les six mesures de 23 h à 23 h 50 sont exclues des cibles d’apprentissage pour que toutes les valeurs utilisées lors de l’ajustement soient déjà connues à 23 h.

### Découpage

| Bloc | Période des prévisions en 2017 | Observations | Rôle |
|---|---|---:|---|
| Apprentissage | Du 2 janvier à 01 h au 31 août à 22 h 50 | 34 836 | Estimer les paramètres |
| Validation | Du 1er septembre à 00 h au 18 octobre à 22 h 50 | 6 906 | Choisir les réglages |
| Test | Du 19 octobre à 00 h au 30 décembre à 23 h 50 | 10 512 | Comparer les modèles à la fin |

Le fichier `train.csv` contient l’apprentissage et la validation. La fonction `decouper` de `preparation.py` les sépare. Les trois modèles apprennent sur le même bloc.

## Modèles

La **MAE** mesure l’écart absolu moyen entre la prévision et la valeur réelle. La **RMSE** donne davantage de poids aux grandes erreurs.

| Modèle | RMSE de validation (kW) | MAE de validation (kW) |
|---|---:|---:|
| Régression linéaire | 928,72 | 622,55 |
| Sugeno réglé à la main | 1 528,61 | 1 169,25 |
| Sugeno avec conséquents estimés | 913,70 | 619,43 |
| ANFIS complet | 910,81 | 616,51 |

### Régression linéaire

Le script `regression.py` estime les coefficients par moindres carrés ordinaires avec `numpy.linalg.lstsq`. L’équation ajustée, en kW, est donnée avec les coefficients arrondis.

**ŷ = 387,0509 + 0,988296 × x₁ + 0,929483 × x₂**

Le fichier `resultats/scores.csv` regroupe les scores des trois périodes. Le fichier `resultats/predictions_test.csv` détaille chaque prévision, la mesure correspondante et le résidu calculé en soustrayant la prévision à la mesure.

### Sugeno réglé à la main

Chaque entrée possède trois fonctions d’appartenance gaussiennes, choisies à partir des données d’apprentissage. Les neuf règles donnent chacune une puissance constante.

| Puissance \ Variation de la veille | Baisse | Stable | Hausse |
|---|---|---|---|
| **Faible** | Basse | Basse | Moyenne |
| **Moyenne** | Basse | Moyenne | Haute |
| **Élevée** | Moyenne | Haute | Très haute |

Les niveaux valent environ 21 021 kW (basse), 33 109 kW (moyenne), 44 590 kW (haute) et 49 841 kW (très haute). Trois réglages des largeurs ont été comparés sur la validation, avec des RMSE de 1 959,89, 1 687,68 puis 1 528,61 kW. Le dernier est retenu.

### ANFIS

ANFIS part des courbes du Sugeno manuel. À chaque époque, les moindres carrés estiment les sorties des règles, puis la descente de gradient déplace les centres et les largeurs.

![Fonctions d’appartenance avant et après apprentissage](resultats/anfis/appartenances_avant_apres.png)

Les détails sont dans les rapports de la [tâche 1](rapport_tache_1.md) (gradient et boucle hybride) et de la [tâche 2](rapport_tache_2.md) (moindres carrés et maximum de vraisemblance).

## Sources

- A. Salam et A. El Hibaoui (2018), [Power Consumption of Tetouan City](https://doi.org/10.24432/C5B034), UCI Machine Learning Repository, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Le fichier source a été renommé `tetouan.csv`. Les jeux d’apprentissage et de test en sont dérivés.
- H.-L. Wei (2023), [System identification-informed transparent and explainable machine learning with application to power consumption forecasting](https://doi.org/10.1109/ICECCME57830.2023.10252535), tableau II pour l’unité de puissance.
