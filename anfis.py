"""Tâche 1. Entraîner ANFIS par apprentissage hybride (moindres carrés + gradient).

Depuis la racine du dépôt, exécuter « python anfis.py ».
Seul donnees/train.csv est ouvert. Le test final n'est jamais utilisé ici.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from moindres_carres import estimer_consequents
from preparation import CIBLE, ENTREES, decouper
from regression import evaluer
from sugeno import appartenance, forces, predire
from sugeno_manuel import (BLEU, ENCRE, GRIS, OCRE, axes_clairs, charger_parametres,
                           prevoir_kw, tracer_courbes)


SORTIE = Path(__file__).resolve().parent / "resultats" / "anfis"
PAS_TESTES = (0.01, 0.02, 0.05)  # Longueur du premier déplacement des courbes.
EPOQUES = 150
SIGMA_MIN = 0.05  # Une largeur nulle ou négative n'aurait pas de sens.


def gradients(X, y, y_pred, w_bar, f, c, sigma, regles):
    """Dérivées de E = 1/(2N) somme (y_pred - y)² par rapport à c et sigma (n, m)."""
    # Effet de la force de chaque règle sur l'erreur, pour chaque observation.
    effet = (y_pred - y)[:, None] * w_bar * (f - y_pred[:, None])
    grad_c, grad_sigma = np.zeros_like(c), np.zeros_like(sigma)
    for j in range(c.shape[0]):
        for k in range(c.shape[1]):
            # Seules les règles qui utilisent la courbe k de l'entrée j comptent.
            somme = effet[:, regles[:, j] == k].sum(axis=1)
            ecart = X[:, j] - c[j, k]
            grad_c[j, k] = np.mean(somme * ecart / sigma[j, k] ** 2)
            grad_sigma[j, k] = np.mean(somme * ecart ** 2 / sigma[j, k] ** 3)
    return grad_c, grad_sigma


def entrainer(X, y, X_val, y_val, c, sigma, regles, pas=0.02, epoques=EPOQUES):
    """Boucle hybride sur des données normalisées. Garder la meilleure époque.

    L'époque 0 correspond aux courbes de départ avec les moindres carrés seuls.
    L'historique contient les RMSE normalisées d'apprentissage et de validation.
    Le pas est divisé par deux chaque fois que l'erreur d'apprentissage remonte.
    """
    c, sigma = np.array(c, dtype=float), np.array(sigma, dtype=float)
    historique, meilleur = [], None
    for epoque in range(epoques + 1):
        # 1. À courbes fixées, les moindres carrés donnent les meilleurs P.
        w_bar = forces(appartenance(X, c, sigma), regles)
        P = estimer_consequents(X, y, w_bar)
        y_pred, f = predire(X, w_bar, P)

        # 2. Mesurer l'erreur avec ces c, sigma et P, qui vont ensemble.
        w_val = forces(appartenance(X_val, c, sigma), regles)
        rmse_app = evaluer(y, y_pred)[0]
        rmse_val = evaluer(y_val, predire(X_val, w_val, P)[0])[0]
        if historique and rmse_app > historique[-1][1]:
            pas = pas / 2  # Le déplacement était trop long : on a dépassé le creux.
        historique.append((epoque, rmse_app, rmse_val))
        if meilleur is None or rmse_val < meilleur["rmse_val"]:
            meilleur = dict(c=c.copy(), sigma=sigma.copy(), P=P, epoque=epoque,
                            rmse_val=rmse_val)

        # 3. À P fixé, déplacer un peu les courbes dans le sens qui réduit E.
        # Le gradient est très petit : on garde sa direction et on fixe la
        # longueur du déplacement, sinon les courbes ne bougent presque pas.
        grad_c, grad_sigma = gradients(X, y, y_pred, w_bar, f, c, sigma, regles)
        norme = np.sqrt(np.sum(grad_c ** 2) + np.sum(grad_sigma ** 2))
        if norme == 0:
            break
        c = c - pas * grad_c / norme
        sigma = np.maximum(sigma - pas * grad_sigma / norme, SIGMA_MIN)
    return meilleur, historique


def tracer_erreur(historique, epoque, sortie):
    """RMSE par époque, avec l'époque retenue sur la validation."""
    from matplotlib.figure import Figure
    from matplotlib.ticker import FuncFormatter

    fig = Figure(figsize=(13, 5.1))
    axes = fig.subplots(1, 2)
    fig.subplots_adjust(left=.08, right=.975, top=.74, bottom=.15, wspace=.19)
    fig.text(.055, .9, "Erreur pendant l’apprentissage hybride", fontsize=20,
             weight="bold", color=ENCRE)
    fig.text(.055, .83, f"Époque 0 : moindres carrés seuls. Époque retenue : {epoque}, "
             "la plus basse en validation. Les deux échelles sont différentes.",
             fontsize=11, color=GRIS)
    for ax, colonne, titre, couleur, decalage in [
        (axes[0], "rmse_app_kw", "Apprentissage", BLEU, (8, 12)),
        (axes[1], "rmse_val_kw", "Validation", OCRE, (12, -4)),
    ]:
        axes_clairs(ax)
        ax.plot(historique["epoque"], historique[colonne], lw=2.4, color=couleur)
        y = historique.loc[historique["epoque"] == epoque, colonne].iloc[0]
        ax.plot(epoque, y, "o", ms=8, color=couleur, markeredgecolor="white")
        ax.annotate(f"{y:.1f} kW".replace(".", ","), (epoque, y), xytext=decalage,
                    textcoords="offset points", color=ENCRE)
        ax.set_title(titre, loc="left", color=ENCRE, fontsize=12, weight="bold")
        ax.set_xlabel("Époque", color=ENCRE)
        ax.yaxis.set_major_formatter(
            FuncFormatter(lambda v, _: f"{v:.1f}".replace(".", ",")))
        ax.margins(y=.18)
    axes[0].set_ylabel("RMSE (kW)", color=ENCRE)
    fig.savefig(sortie / "erreur.png", dpi=175, facecolor="white")


def executer(sortie=SORTIE):
    """Tester trois tailles de pas, garder la meilleure en validation, enregistrer."""
    sortie = Path(sortie)
    sortie.mkdir(parents=True, exist_ok=True)
    app, val = decouper()
    depart = charger_parametres()  # Courbes et normalisation de la tâche 3.
    mx, sx = depart["moyenne_X"], depart["ecart_X"]
    my, sy = depart["moyenne_y"], depart["ecart_y"]
    X, X_val = ((d[ENTREES].to_numpy() - mx) / sx for d in (app, val))
    y, y_val = ((d[CIBLE].to_numpy() - my) / sy for d in (app, val))

    choix = None
    essais = []
    for pas in PAS_TESTES:
        resultat, historique = entrainer(X, y, X_val, y_val, depart["c"],
                                         depart["sigma"], depart["regles"], pas)
        essais.append([pas, resultat["epoque"], resultat["rmse_val"] * sy])
        if choix is None or resultat["rmse_val"] < choix[0]["rmse_val"]:
            choix = resultat, historique, pas
    resultat, historique, pas = choix

    # Avec ces noms, prevoir_kw et charger_parametres marchent aussi pour ANFIS.
    c, sigma = resultat["c"], resultat["sigma"]
    modele = dict(c=c, sigma=sigma, regles=depart["regles"], P=resultat["P"],
                  moyenne_X=mx, ecart_X=sx, moyenne_y=my, ecart_y=sy,
                  centres_kw=c * sx[:, None] + mx[:, None], sigma_kw=sigma * sx[:, None])
    contenu = {"entrees": ENTREES, "pas": pas, "epoque": resultat["epoque"],
               "parametres": {k: np.asarray(v).tolist() for k, v in modele.items()}}
    (sortie / "parametres.json").write_text(
        json.dumps(contenu, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # Comparer sur la validation : avant gradient (époque 0) et après.
    w_bar = forces(appartenance(X, depart["c"], depart["sigma"]), depart["regles"])
    sans_gradient = dict(depart, P=estimer_consequents(X, y, w_bar))
    scores = []
    for nom, m in [("Sugeno manuel", depart), ("ANFIS sans gradient", sans_gradient),
                   ("ANFIS complet", modele)]:
        for jeu, d in [("apprentissage", app), ("validation", val)]:
            rmse, mae = evaluer(d[CIBLE].to_numpy(), prevoir_kw(d[ENTREES].to_numpy(), m))
            scores.append([nom, jeu, len(d), rmse, mae])
    bilan = pd.DataFrame(scores, columns=["modele", "jeu", "n", "rmse_kw", "mae_kw"])
    bilan.to_csv(sortie / "scores.csv", index=False, float_format="%.6f")
    essais = pd.DataFrame(essais, columns=["pas", "meilleure_epoque", "rmse_validation_kw"])
    essais.to_csv(sortie / "essais_pas.csv", index=False, float_format="%.6f")
    historique = pd.DataFrame(historique, columns=["epoque", "rmse_app_kw", "rmse_val_kw"])
    historique[["rmse_app_kw", "rmse_val_kw"]] *= sy
    historique.to_csv(sortie / "historique.csv", index=False, float_format="%.6f")

    tracer_courbes(modele, app[ENTREES].to_numpy(), sortie, depart=depart,
                   titre="Fonctions d’appartenance avant et après apprentissage",
                   nom="appartenances_avant_apres.png")
    tracer_erreur(historique, resultat["epoque"], sortie)

    print(essais.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    print(f"Retenu : pas = {pas}, époque {resultat['epoque']}")
    print(bilan.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    for nom, avant, apres in [("Centres", depart["centres_kw"], modele["centres_kw"]),
                              ("Largeurs", depart["sigma_kw"], modele["sigma_kw"])]:
        print(f"{nom} avant (kW) :", np.round(avant).astype(int).tolist())
        print(f"{nom} après (kW) :", np.round(apres).astype(int).tolist())


if __name__ == "__main__":
    executer()
