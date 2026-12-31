"""Comparaison finale des trois modèles sur le jeu de test.

À lancer quand tous les réglages sont figés, après regression.py,
sugeno_manuel.py et anfis.py. Aucun paramètre n'est choisi ici.
"""

from pathlib import Path

import numpy as np
import pandas as pd

import regression
from preparation import CIBLE, DOSSIER, ENTREES, decouper
from sugeno_manuel import (BLEU, ENCRE, GRIS, OCRE, VERT, axes_clairs,
                           charger_parametres, milliers, prevoir_kw)


RESULTATS = Path(__file__).resolve().parent / "resultats"
SORTIE = RESULTATS / "comparaison"
DEBUT_SEMAINE = pd.Timestamp("2017-11-06")  # Première semaine complète de novembre.


def tracer_semaine(table, sortie):
    """Mesures et erreurs des trois modèles, du lundi au dimanche."""
    from matplotlib.dates import DateFormatter, DayLocator
    from matplotlib.figure import Figure
    from matplotlib.ticker import FuncFormatter

    fin = DEBUT_SEMAINE + pd.Timedelta(days=7)
    semaine = table.loc[(table.index >= DEBUT_SEMAINE) & (table.index < fin)]
    fig = Figure(figsize=(13, 8))
    haut, bas = fig.subplots(2, 1, sharex=True)
    fig.subplots_adjust(left=.075, right=.975, top=.83, bottom=.07, hspace=.28)
    fig.text(.055, .945, "Une semaine de test : mesures, prévisions et erreurs",
             fontsize=20, weight="bold", color=ENCRE)
    fig.text(.055, .905, "Du 6 au 12 novembre 2017, une prévision toutes les dix minutes, "
             "une heure à l’avance.", fontsize=11, color=GRIS)
    styles = [("Régression linéaire", BLEU, 1.3), ("Sugeno manuel", OCRE, 1.3),
              ("ANFIS", VERT, 1.8)]
    haut.plot(semaine.index, semaine["reel_kw"], color=ENCRE, lw=2.4, label="Mesure")
    for nom, couleur, largeur in styles:
        haut.plot(semaine.index, semaine[nom], color=couleur, lw=largeur, label=nom)
        bas.plot(semaine.index, semaine["reel_kw"] - semaine[nom], color=couleur,
                 lw=largeur, label=nom)
    bas.axhline(0, color=GRIS, lw=1)
    for ax, titre in [(haut, "Puissance (kW)"),
                      (bas, "Erreur (kW) : mesure − prévision")]:
        axes_clairs(ax)
        ax.set_title(titre, loc="left", color=ENCRE, fontsize=12, weight="bold")
        ax.yaxis.set_major_formatter(FuncFormatter(milliers))
        ax.legend(ncol=4, loc="lower right", bbox_to_anchor=(1, 1), frameon=False,
                  labelcolor=ENCRE, fontsize=10)
    bas.xaxis.set_major_locator(DayLocator())
    bas.xaxis.set_major_formatter(DateFormatter("%d/%m"))
    bas.set_xlim(DEBUT_SEMAINE, fin)
    fig.savefig(sortie / "semaine.png", dpi=160, facecolor="white")


def executer(sortie=SORTIE):
    sortie = Path(sortie)
    sortie.mkdir(parents=True, exist_ok=True)
    app, _ = decouper()
    test = pd.read_csv(DOSSIER / "test.csv", index_col="date_cible",
                       parse_dates=["date_cible"])
    X, y = test[ENTREES].to_numpy(), test[CIBLE].to_numpy()

    # Les trois modèles ont appris sur le même bloc, jusqu'au 31 août.
    beta = regression.ajuster(app[ENTREES].to_numpy(), app[CIBLE].to_numpy())
    manuel = charger_parametres()
    anfis = charger_parametres(RESULTATS / "anfis" / "parametres.json")
    # Nombre de valeurs réglées : courbes (centres et largeurs) + sorties des règles.
    n_manuel = manuel["c"].size + manuel["sigma"].size + manuel["niveaux_kw"].size
    n_anfis = anfis["c"].size + anfis["sigma"].size + anfis["P"].size
    modeles = [
        ("Dernière valeur connue", 0, X[:, 0]),
        ("Régression linéaire", beta.size, regression.predire(X, beta)),
        ("Sugeno manuel", n_manuel, prevoir_kw(X, manuel)),
        ("ANFIS", n_anfis, prevoir_kw(X, anfis)),
    ]
    table = pd.DataFrame({"reel_kw": y}, index=test.index)
    scores = []
    for nom, n_parametres, prediction in modeles:
        table[nom] = prediction
        scores.append([nom, n_parametres, len(y), *regression.evaluer(y, prediction)])
    bilan = pd.DataFrame(scores, columns=["modele", "n_parametres", "n_test",
                                          "rmse_kw", "mae_kw"])
    bilan.to_csv(sortie / "scores_test.csv", index=False, float_format="%.6f")
    table.to_csv(sortie / "predictions_test.csv", float_format="%.3f")
    tracer_semaine(table, sortie)
    print(bilan.to_string(index=False, float_format=lambda v: f"{v:.2f}"))

    # L'écart entre ANFIS et régression est-il régulier d'un jour à l'autre ?
    carres = (table[["Régression linéaire", "ANFIS"]].sub(table["reel_kw"], axis=0)) ** 2
    jours = np.sqrt(carres.groupby(table.index.date).mean())
    gagnes = int((jours["ANFIS"] < jours["Régression linéaire"]).sum())
    print(f"ANFIS a une RMSE plus basse que la régression {gagnes} jours sur {len(jours)}.")


if __name__ == "__main__":
    executer()
