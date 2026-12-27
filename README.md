# Prévision de la puissance électrique à Tétouan

Le modèle estime toutes les dix minutes la puissance électrique que demandera la zone 1 de Tétouan une heure plus tard. La régression linéaire fournit une référence pour comparer les performances de Sugeno et d’ANFIS sur les mêmes observations.

## Exécution

Depuis le dossier `ANFIS`, avec Python 3.12, installer les dépendances puis lancer le calcul.

```bash
python -m pip install -r requirements.txt
python regression.py
```

Le fichier source est inclus dans `donnees/tetouan.csv`. Le script régénère les jeux d’apprentissage et de test, ajuste la régression et enregistre les résultats.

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

## Modèle et résultats

Le script `regression.py` estime les coefficients par moindres carrés ordinaires avec `numpy.linalg.lstsq`. Les coefficients restent fixes pendant le test. L’équation ajustée, en kW, est donnée avec les coefficients arrondis.

**ŷ = 404,8873 + 0,987776 × x₁ + 0,931690 × x₂**

| Jeu | Période des prévisions en 2017 | Observations | RMSE (kW) | MAE (kW) |
|---|---|---:|---:|---:|
| Apprentissage | Du 2 janvier à 01 h au 18 octobre à 22 h 50 | 41 748 | 1 065,82 | 693,75 |
| Test | Du 19 octobre à 00 h au 30 décembre à 23 h 50 | 10 512 | 842,60 | 580,92 |

La **MAE** mesure l’écart absolu moyen entre la prévision et la valeur réelle. La **RMSE** donne davantage de poids aux grandes erreurs. Sur la période de test, répéter la dernière puissance connue donne une MAE de 1 856,79 kW. La régression réduit cette erreur de **68,7 %**.

Le fichier `resultats/scores.csv` regroupe les scores des deux périodes. Le fichier `resultats/predictions_test.csv` détaille chaque prévision, la mesure correspondante et le résidu calculé en soustrayant la prévision à la mesure.

## Sources

- A. Salam et A. El Hibaoui (2018), [Power Consumption of Tetouan City](https://doi.org/10.24432/C5B034), UCI Machine Learning Repository, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Le fichier source a été renommé `tetouan.csv`. Les jeux d’apprentissage et de test en sont dérivés.
- H.-L. Wei (2023), [System identification-informed transparent and explainable machine learning with application to power consumption forecasting](https://doi.org/10.1109/ICECCME57830.2023.10252535), tableau II pour l’unité de puissance.
