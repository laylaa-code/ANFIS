"""Réglage manuel du Sugeno d'ordre zéro sur les données de la tâche 4.

Depuis la racine du dépôt, exécuter « python sugeno_manuel.py ».
Seul donnees/train.csv est ouvert. Aucun calcul de score sur le test final.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from regression import evaluer
from preparation import CIBLE, DOSSIER, ENTREES, HORIZON, PAS
from sugeno import appartenance, forces, predire, table_regles


SORTIE = Path(__file__).resolve().parent / "resultats" / "sugeno"
DEBUT_VALIDATION = pd.Timestamp("2017-09-01 00:00")

# Puissance mesurée une heure avant la cible. Sur l'apprentissage, les
# centiles 5, 50 et 95 sont proches de 22 175, 33 146 et 44 961 kW.
# On espace les trois centres de 12 000 kW autour de 33 000 kW.
# Pour la variation de la veille, zéro représente la stabilité. Les centres
# symétriques font se croiser les courbes à -5 000 et +5 000 kW, près des
# centiles 5 et 95 (-5 014 et +4 642 kW). Les transitions restent continues.
CENTRES_KW = np.array([[21000, 33000, 45000], [-10000, 0, 10000]], dtype=float)
LIBELLES = (("Faible", "Moyenne", "Élevée"), ("Baisse", "Stable", "Hausse"))
NIVEAUX = ("Basse", "Moyenne", "Haute", "Très haute")

# Les lignes représentent la puissance et les colonnes la variation de la veille.
# La colonne stable maintient le niveau actuel (R2, R5, R8).
# Une baisse le réduit d'un cran (R4, R7), avec un plancher en R1.
# Une hausse l'augmente d'un cran (R3, R6, R9), jusqu'à « Très haute ».
# Ce choix traduit l'hypothèse que la tendance de la veille se répète.
TABLE = np.array([[0, 0, 1],
                  [0, 1, 2],
                  [1, 2, 3]])

# Deux corrections manuelles réduisent le lissage, d'abord pour la puissance,
# puis pour la variation. Les largeurs finales valent la moitié des distances
# entre centres voisins. Les courbes se croisent alors à exp(-1/2), soit 0,607.
ESSAIS = (("Initial", 7000, 6000), ("Correction 1", 6000, 6000),
          ("Correction 2", 6000, 5000))


def decouper(chemin=DOSSIER / "train.csv"):
    """Réserver la fin du train et exclure l'heure qui précède la validation."""
    df = pd.read_csv(chemin, index_col="date_cible", parse_dates=["date_cible"])
    df = df[ENTREES + [CIBLE]]
    if (not df.index.is_monotonic_increasing or not df.index.is_unique
            or not np.isfinite(df.to_numpy(dtype=float)).all()):
        raise ValueError("Les observations doivent être finies, datées, uniques et ordonnées.")
    app = df.loc[df.index < DEBUT_VALIDATION - HORIZON]
    val = df.loc[df.index >= DEBUT_VALIDATION]
    if app.empty or val.empty:
        raise ValueError("Période insuffisante dans le fichier d'apprentissage.")
    return app, val


def niveaux_kw(y):
    """Quatre moyennes sur des plages de rangs choisies à la main, en kW."""
    y = np.asarray(y, dtype=float)
    q05, q40, q60, q90, q975, q99 = np.percentile(y, [5, 40, 60, 90, 97.5, 99])
    # Les moyennes de ces bandes représentent le creux, le niveau central,
    # la demande haute et les pointes. Les niveaux intermédiaires proviennent
    # de la moyenne pondérée des règles. Aucun paramètre n'est optimisé ici.
    groupes = [y <= q05, (y >= q40) & (y <= q60),
               (y >= q90) & (y <= q975), y >= q99]
    return np.array([y[g].mean() for g in groupes])


def initialiser(app, largeur_x1=6000, largeur_x2=5000):
    """Construire les paramètres à partir du seul bloc d'apprentissage."""
    X = app[ENTREES].to_numpy(dtype=float)
    y = app[CIBLE].to_numpy(dtype=float)
    mx, sx, my, sy = X.mean(axis=0), X.std(axis=0), y.mean(), y.std()
    if np.any(sx <= 0) or sy <= 0 or min(largeur_x1, largeur_x2) <= 0:
        raise ValueError("Écarts types et largeurs strictement positifs requis.")

    # Les centres sont décalés et divisés par l'écart type. Les largeurs
    # sont des distances et changent seulement d'échelle.
    sigma_kw = np.repeat([[largeur_x1], [largeur_x2]], 3, axis=1)
    c = (CENTRES_KW - mx[:, None]) / sx[:, None]
    sigma = sigma_kw / sx[:, None]
    regles = table_regles(2, 3)
    niveaux = niveaux_kw(y)
    constantes_kw = niveaux[TABLE[regles[:, 0], regles[:, 1]]]
    P = np.zeros((len(regles), 3))
    P[:, -1] = (constantes_kw - my) / sy
    return dict(c=c, sigma=sigma, regles=regles, P=P, moyenne_X=mx, ecart_X=sx,
                moyenne_y=my, ecart_y=sy, niveaux_kw=niveaux,
                centres_kw=CENTRES_KW.copy(), sigma_kw=sigma_kw)


def charger_parametres(chemin=SORTIE / "parametres.json"):
    """Restaurer les tableaux de départ pour le groupe, sans recalcul."""
    contenu = json.loads(Path(chemin).read_text(encoding="utf-8"))
    if contenu["entrees"] != ENTREES:
        raise ValueError("L'ordre des deux variables a changé.")
    return {k: np.asarray(v) if isinstance(v, list) else v
            for k, v in contenu["parametres"].items()}


def calculer(X_kw, modele):
    """Prévisions en kW, poids normalisés et sorties de règles standardisées."""
    X = (np.asarray(X_kw, dtype=float) - modele["moyenne_X"]) / modele["ecart_X"]
    mu = appartenance(X, modele["c"], modele["sigma"])
    w_bar = forces(mu, modele["regles"])
    y_pred, f = predire(X, w_bar, modele["P"])
    return y_pred * modele["ecart_y"] + modele["moyenne_y"], w_bar, f


def prevoir_kw(X_kw, modele=None):
    """Pour la comparaison finale, fournir X brut en kW dans l'ordre ENTREES."""
    if modele is None:
        modele = charger_parametres()
    return calculer(X_kw, modele)[0]


def enregistrer_modele(modele, sortie):
    """Sauver les paramètres et la table complète dans le même ordre que P."""
    params = {k: np.asarray(v).tolist() for k, v in modele.items()}
    texte = json.dumps({"entrees": ENTREES, "parametres": params},
                       ensure_ascii=False, indent=2, allow_nan=False)
    (sortie / "parametres.json").write_text(texte + "\n", encoding="utf-8")
    lignes = []
    for r, (i, j) in enumerate(modele["regles"]):
        k = TABLE[i, j]
        lignes.append([f"R{r+1}", i, j, LIBELLES[0][i], LIBELLES[1][j],
                       NIVEAUX[k], modele["niveaux_kw"][k], modele["P"][r, -1]])
    noms = ["regle", "i", "j", "puissance_1h", "variation_veille", "niveau",
            "constante_kw", "constante_normalisee"]
    pd.DataFrame(lignes, columns=noms).to_csv(
        sortie / "regles.csv", index=False, float_format="%.9f")


BLEU, VERT, OCRE = "#204585", "#007A73", "#B84918"
ENCRE, GRIS = "#142B45", "#415770"


def milliers(x, _):
    return f"{x:,.0f}".replace(",", " ").replace("-", "−")


def axes_clairs(ax):
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#9DAFBC")
    ax.tick_params(length=0, pad=8, colors=GRIS, labelsize=10)
    ax.grid(axis="y", color="#DDE6EE", linewidth=0.8)
    ax.set_axisbelow(True)


def tracer_courbes(modele, X_app, sortie):
    """Afficher les trois gaussiennes de chaque entrée avant tout apprentissage."""
    # Import local pour laisser les autres tâches utiliser le modèle sans interface graphique.
    from matplotlib.figure import Figure
    from matplotlib.ticker import FuncFormatter, MultipleLocator

    fig = Figure(figsize=(13, 5.1))
    axes = fig.subplots(1, 2)
    fig.subplots_adjust(left=.065, right=.975, top=.70, bottom=.19, wspace=.19)
    fig.text(.055, .9, "Fonctions d’appartenance avant apprentissage",
             fontsize=20, weight="bold", color=ENCRE)
    fig.text(.055, .83, "Chaque courbe atteint 1 en son centre. Les intersections indiquent une appartenance égale.",
             fontsize=11, color=GRIS)
    titres = ("Puissance une heure avant la cible (kW)", "Variation sur le même créneau la veille (kW)")
    for j, ax in enumerate(axes):
        c = modele["centres_kw"][j:j+1]
        s = modele["sigma_kw"][j:j+1]
        debut = np.floor(X_app[:, j].min() / 5000) * 5000
        fin = np.ceil(X_app[:, j].max() / 5000) * 5000
        x = np.linspace(debut, fin, 1001)
        mu = appartenance(x[:, None], c, s)[:, 0, :]
        axes_clairs(ax)
        for k, couleur in enumerate((BLEU, VERT, OCRE)):
            ax.plot(x, mu[:, k], lw=2.7, color=couleur, label=LIBELLES[j][k],
                    linestyle=("-", "--", "-.")[k])
        ax.set(xlim=(debut, fin), ylim=(0, 1.06))
        ax.xaxis.set_major_locator(MultipleLocator(10000))
        ax.xaxis.set_major_formatter(FuncFormatter(milliers))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda t, _: f"{t:.1f}".replace(".", ",")))
        ax.set_xlabel(titres[j], labelpad=14, fontsize=11, color=ENCRE, weight="bold")
        ax.legend(ncol=3, loc="lower center", bbox_to_anchor=(.5, 1),
                  frameon=False, labelcolor=ENCRE, fontsize=10)
    axes[0].set_ylabel("Degré d’appartenance", color=ENCRE, labelpad=8)
    fig.savefig(sortie / "appartenances.png", dpi=175, facecolor="white")


def executer(sortie=SORTIE):
    """Comparer trois réglages sur la validation, puis figer le meilleur par RMSE."""
    np.random.seed(42)
    sortie = Path(sortie)
    sortie.mkdir(parents=True, exist_ok=True)
    app, val = decouper()
    X = app[ENTREES].to_numpy()
    Xv, yv = val[ENTREES].to_numpy(), val[CIBLE].to_numpy()
    scores = []
    meilleur = None
    for nom, s1, s2 in ESSAIS:
        modele = initialiser(app, s1, s2)
        prediction, w_bar, _ = calculer(Xv, modele)
        rmse, mae = evaluer(yv, prediction)
        scores.append([nom, s1, s2, len(val), rmse, mae])
        if meilleur is None or rmse < meilleur[0]:
            meilleur = rmse, nom, modele, prediction, w_bar
    _, nom, modele, prediction, w_bar = meilleur
    enregistrer_modele(modele, sortie)

    bilan = pd.DataFrame(scores, columns=["modele", "sigma_x1_kw", "sigma_x2_kw",
                                          "n_validation", "rmse_kw", "mae_kw"])
    bilan["retenu_sugeno"] = bilan["modele"] == nom
    bilan.to_csv(sortie / "scores_validation.csv", index=False, float_format="%.6f")

    sorties = pd.DataFrame({"reel_kw": yv, "prediction_kw": prediction,
                            "residu_kw": yv - prediction}, index=val.index)
    sorties.to_csv(sortie / "predictions_validation.csv", float_format="%.6f")
    tracer_courbes(modele, X, sortie)
    print(f"Apprentissage : {len(app)}. Validation : {len(val)}. "
          f"Intervalle exclu : {HORIZON // PAS} pas")
    print(bilan.to_string(index=False, float_format=lambda x: f"{x:.2f}", na_rep="-"))
    print(f"Sugeno retenu : {nom}. Erreur max sur la somme des poids : "
          f"{np.max(np.abs(w_bar.sum(axis=1) - 1)):.2e}")


if __name__ == "__main__":
    executer()
