"""Régression linéaire multiple et mesure des erreurs à une heure."""

from pathlib import Path

import numpy as np
import pandas as pd

from preparation import DOSSIER, charger_donnees, preparer_donnees


RESULTATS = Path(__file__).resolve().parent / "resultats"


def ajuster(X, y):
    """Estimer le biais et les deux pentes par moindres carrés ordinaires."""
    # Chaque ligne de A vaut [1, x1, x2]. Le 1 permet d'estimer le biais.
    A = np.column_stack((np.ones(len(X)), X))

    # On minimise la somme des carrés de y - A @ beta. La résolution directe
    # évite de calculer explicitement l'inverse de la matrice A.T @ A.
    beta, _, rang, _ = np.linalg.lstsq(A, y, rcond=None)
    if rang < A.shape[1]:
        raise ValueError("Les coefficients ne sont pas identifiables séparément.")
    return beta


def predire(X, beta):
    """Calculer la puissance prévue en kW pour chaque ligne de X."""
    return beta[0] + X @ beta[1:]


def evaluer(y_reel, y_predit):
    """Calculer RMSE et MAE en kW, dans cet ordre, pour les trois modèles."""
    # Une sortie de forme (n, 1) doit être comparée élément par élément à (n,).
    reel = np.asarray(y_reel, dtype=float)
    predit = np.asarray(y_predit, dtype=float)
    for valeurs in (reel, predit):
        colonne = valeurs.ndim == 2 and valeurs.shape[1] == 1
        if valeurs.ndim != 1 and not colonne:
            raise ValueError("Utiliser un vecteur ou une colonne de prédictions.")
    if reel.size == 0 or reel.size != predit.size:
        raise ValueError("Fournir une prédiction pour chaque valeur réelle.")
    if not np.isfinite(reel).all() or not np.isfinite(predit).all():
        raise ValueError("Les mesures et prédictions doivent être finies.")

    erreurs = reel.ravel() - predit.ravel()
    rmse = np.sqrt(np.mean(erreurs ** 2))  # Sensible aux grands écarts.
    mae = np.mean(np.abs(erreurs))         # Écart absolu moyen.
    return float(rmse), float(mae)


def main():
    # Une exécution reconstruit les jeux de données depuis le fichier UCI.
    preparer_donnees()
    X_train, y_train, X_test, y_test = charger_donnees()

    # Les coefficients sont estimés une seule fois, sur le passé.
    beta = ajuster(X_train, y_train)
    print(f"Prévision (kW) = {beta[0]:.4f} {beta[1]:+.6f} x1 {beta[2]:+.6f} x2")
    y_train_predit = predire(X_train, beta)
    y_test_predit = predire(X_test, beta)

    RESULTATS.mkdir(exist_ok=True)
    scores = []
    for jeu, y, estimation in [
        ("train", y_train, y_train_predit),
        ("test", y_test, y_test_predit),
    ]:
        rmse, mae = evaluer(y, estimation)
        scores.append([jeu, len(y), rmse, mae])
        print(f"{jeu} : RMSE = {rmse:.2f} kW, MAE = {mae:.2f} kW")

    tableau = pd.DataFrame(scores, columns=["jeu", "n", "rmse_kw", "mae_kw"])
    tableau.to_csv(RESULTATS / "scores.csv", index=False, float_format="%.6f")

    # Repère simple : quelle serait l'erreur en répétant la dernière mesure ?
    _, mae_persistance = evaluer(y_test, X_test[:, 0])
    print(f"MAE de la persistance sur le test = {mae_persistance:.2f} kW")

    # Un résidu positif indique que le modèle a sous-estimé la puissance.
    sorties = pd.read_csv(DOSSIER / "test.csv", usecols=["date_cible"])
    sorties["reel_kw"] = y_test
    sorties["prediction_kw"] = y_test_predit
    sorties["residu_kw"] = y_test - y_test_predit
    sorties.to_csv(RESULTATS / "predictions_test.csv", index=False, float_format="%.6f")


if __name__ == "__main__":
    main()
