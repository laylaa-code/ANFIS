"""Évaluer la tâche 2 sur la partition de Sugeno, sans ouvrir le test final."""

from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter, MultipleLocator

import regression
from moindres_carres import estimer_consequents
from preparation import CIBLE, ENTREES, decouper
from sugeno import appartenance, forces, predire
from sugeno_manuel import charger_parametres, prevoir_kw


SORTIE = Path(__file__).resolve().parent / "resultats" / "moindres_carres"


def tracer_residus(residus, chemin):
    """Comparer les résidus d'apprentissage à une normale de même moyenne et variance."""
    moyenne, ecart = residus.mean(), residus.std()
    extremes = np.mean(np.abs(residus - moyenne) > 3 * ecart)
    correlation = np.corrcoef(residus[:-1], residus[1:])[0, 1]
    print(f"Résidus d'apprentissage : moyenne {moyenne:.2f} kW, écart type {ecart:.2f} kW")
    print(f"Au-delà de 3 écarts types : {extremes:.2%}. Corrélation à 10 min : {correlation:.3f}")

    fig = Figure(figsize=(10, 5.6))
    ax = fig.subplots()
    fig.subplots_adjust(left=0.095, right=0.97, bottom=0.23, top=0.76)
    encre, gris = "#142B45", "#415770"
    fig.text(0.055, 0.9, "Distribution des erreurs de prévision", fontsize=19,
             weight="bold", color=encre)
    effectif = f"{len(residus):,}".replace(",", " ")
    fig.text(0.055, 0.835, f"{effectif} observations d’apprentissage  •  "
             "Sugeno après estimation des conséquents", fontsize=11, color=gris)

    # Les classes couvrent toutes les observations, même celles hors du zoom.
    pas = 150
    limite = np.ceil(np.max(np.abs(residus)) / pas) * pas
    bornes = np.arange(-limite - pas / 2, limite + pas, pas)
    ax.hist(residus, bins=bornes, density=True, color="#007A73", edgecolor="white",
            linewidth=0.55, label="Résidus observés")
    x = np.linspace(-5000, 5000, 1001)
    densite = np.exp(-0.5 * ((x - moyenne) / ecart) ** 2) / (ecart * np.sqrt(2 * np.pi))
    ax.plot(x, densite, color="#B84918", lw=2.5, label="Loi normale ajustée")
    ax.set_xlim(-5000, 5000)
    ax.xaxis.set_major_locator(MultipleLocator(1000))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:,.0f}".replace(",", " ")))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y * 1e4:.1f}".replace(".", ",")))
    ax.set_ylabel("Densité (10⁻⁴ par kW)", color=encre, labelpad=10)
    ax.set_xlabel("Résidu en kW (puissance réelle − prévision)", color=encre, labelpad=9)
    ax.legend(frameon=False, loc="upper right", labelcolor=encre)
    ax.spines[["left", "top", "right"]].set_visible(False)
    ax.tick_params(colors=gris, length=0, pad=7)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#DDE6EE")
    taux = f"{100 * extremes:.2f}".replace(".", ",")
    fig.text(0.055, 0.04, f"Zoom à ±5 000 kW. Sur tout l’échantillon, {taux} % des résidus "
             "dépassent ±3 écarts types, contre 0,27 % sous la loi normale.",
             fontsize=9.5, color=gris)
    fig.savefig(chemin, dpi=160)


def executer(sortie=SORTIE):
    """Apprendre P sur le passé, puis comparer les trois modèles aux mêmes dates."""
    app, val = decouper()
    modele = charger_parametres()
    X_kw, y_kw = app[ENTREES].to_numpy(), app[CIBLE].to_numpy()
    Xv_kw, yv_kw = val[ENTREES].to_numpy(), val[CIBLE].to_numpy()

    # 1. Respecter la standardisation et l'ordre des règles de la tâche 3.
    X = (X_kw - modele["moyenne_X"]) / modele["ecart_X"]
    y = (y_kw - modele["moyenne_y"]) / modele["ecart_y"]
    mu = appartenance(X, modele["c"], modele["sigma"])
    w_bar = forces(mu, modele["regles"])

    # 2. Seuls les conséquents changent. Conserver le modèle manuel pour comparaison.
    P = estimer_consequents(X, y, w_bar)
    ajuste = dict(modele, P=P)
    y_pred, _ = predire(X, w_bar, P)
    residus = y_kw - (y_pred * modele["ecart_y"] + modele["moyenne_y"])

    # 3. Réajuster la régression sur le même bloc d'apprentissage.
    beta = regression.ajuster(X_kw, y_kw)
    predictions = {
        "Regression lineaire": regression.predire(Xv_kw, beta),
        "Sugeno manuel": prevoir_kw(Xv_kw, modele),
        "Sugeno moindres carres": prevoir_kw(Xv_kw, ajuste),
    }
    scores = []
    for nom, prediction in predictions.items():
        rmse, mae = regression.evaluer(yv_kw, prediction)
        scores.append([nom, len(app), len(val), rmse, mae])
    bilan = pd.DataFrame(scores, columns=["modele", "n_app", "n_validation", "rmse_kw", "mae_kw"])
    print(bilan.to_string(index=False, float_format=lambda x: f"{x:.2f}"))

    # 4. Les coefficients sont standardisés, les scores et les résidus sont en kW.
    sortie = Path(sortie)
    sortie.mkdir(parents=True, exist_ok=True)
    tableau = pd.DataFrame(P, columns=["p1", "p2", "p0"])
    tableau.insert(0, "regle", [f"R{r+1}" for r in range(len(P))])
    tableau.to_csv(sortie / "consequents.csv", index=False)
    bilan.to_csv(sortie / "scores_validation.csv", index=False, float_format="%.6f")
    tracer_residus(residus, sortie / "residus.png")


if __name__ == "__main__":
    executer()
