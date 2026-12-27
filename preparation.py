"""Préparation des données communes à la régression, à Sugeno et à ANFIS."""

from pathlib import Path

import numpy as np
import pandas as pd


# Les chemins restent valides même si on lance le script depuis un autre dossier.
DOSSIER = Path(__file__).resolve().parent / "donnees"
DEBUT_TEST = pd.Timestamp("2017-10-19 00:00")
PAS = pd.Timedelta(minutes=10)
HORIZON = pd.Timedelta(hours=1)
ENTREES = ["puissance_1h_kw", "variation_veille_kw"]
CIBLE = "cible_kw"


def nettoyer(fichier):
    """Lire la puissance de la zone 1 et conserver un relevé par instant."""
    nom = "Zone 1 Power Consumption"
    df = pd.read_csv(fichier, usecols=["DateTime", nom])
    n_brut = len(df)

    # Le format américain impose de lire 1/2/2017 comme le 2 janvier.
    df["DateTime"] = pd.to_datetime(
        df["DateTime"], format="%m/%d/%Y %H:%M", errors="coerce"
    )
    df[nom] = pd.to_numeric(df[nom], errors="coerce")
    valides = df["DateTime"].notna() & np.isfinite(df[nom]) & (df[nom] >= 0)
    df = df.loc[valides].drop_duplicates().sort_values("DateTime")
    if df.empty:
        raise ValueError("Aucune mesure exploitable.")
    if df["DateTime"].duplicated().any():
        raise ValueError("Deux puissances différentes pour un même instant.")

    puissance = df.set_index("DateTime")[nom]
    if (puissance.index.floor(PAS) != puissance.index).any():
        raise ValueError("Une mesure est hors de la grille de 10 minutes.")

    # Une mesure manquante laisse une case vide. Une interpolation utilisant
    # une mesure future fausserait la simulation de prévision en temps réel.
    serie = puissance.asfreq(PAS)
    print(f"{n_brut} relevés lus, {n_brut - len(df)} écartés, "
          f"{serie.isna().sum()} créneaux manquants.")
    return serie


def construire_exemples(puissance):
    """Pour chaque heure cible t, utiliser les informations disponibles à t - 1 h."""
    # Après remise sur la grille, 6 pas valent une heure et 144 pas un jour.
    pas_heure = HORIZON // PAS
    pas_jour = pd.Timedelta(days=1) // PAS
    exemples = pd.DataFrame(index=puissance.index)
    exemples[ENTREES[0]] = puissance.shift(pas_heure)

    # Exemple pour prédire 19 h : variation entre 18 h et 19 h hier.
    exemples[ENTREES[1]] = (
        puissance.shift(pas_jour) - puissance.shift(pas_jour + pas_heure)
    )
    exemples[CIBLE] = puissance
    exemples.index.name = "date_cible"

    # Les 25 premières heures n'ont pas assez d'historique.
    # Une lacune éventuelle invalide seulement les exemples qui en dépendent.
    return exemples.dropna()


def preparer_donnees():
    """Créer les deux fichiers que les trois modèles doivent partager."""
    puissance = nettoyer(DOSSIER / "tetouan.csv")
    exemples = construire_exemples(puissance)

    # La première prévision de test est émise à 23 h la veille du 19 octobre.
    # Les cibles d'apprentissage doivent être connues avant cet instant.
    train = exemples.loc[exemples.index < DEBUT_TEST - HORIZON]
    test = exemples.loc[exemples.index >= DEBUT_TEST]
    if train.empty or test.empty:
        raise ValueError("Vérifier les dates des relevés et la date de séparation.")

    # Les valeurs sources ont cinq décimales au maximum pour la zone 1.
    for nom, bloc in [("train", train), ("test", test)]:
        bloc.to_csv(DOSSIER / f"{nom}.csv", float_format="%.5f")
        print(f"{nom} : {len(bloc)} exemples du {bloc.index[0]} au {bloc.index[-1]}.")


def charger_donnees():
    """Renvoyer X_train, y_train, X_test, y_test en kW, dans l'ordre du temps."""
    def lire(nom):
        table = pd.read_csv(DOSSIER / f"{nom}.csv")
        # La date sert à aligner les sorties. Elle ne fait pas partie de X.
        return table[ENTREES].to_numpy(dtype=float), table[CIBLE].to_numpy(dtype=float)

    X_train, y_train = lire("train")
    X_test, y_test = lire("test")
    return X_train, y_train, X_test, y_test


def normaliser(train, test):
    """Transformation min-max facultative pour les modèles flous."""
    # Calcul par colonne, exclusivement sur les valeurs d'apprentissage.
    minimum = np.min(train, axis=0)
    amplitude = np.max(train, axis=0) - minimum
    if np.any(amplitude == 0):
        raise ValueError("Normalisation impossible pour une variable constante.")
    return (train - minimum) / amplitude, (test - minimum) / amplitude


if __name__ == "__main__":
    preparer_donnees()
