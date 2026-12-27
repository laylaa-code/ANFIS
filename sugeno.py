"""Calcul direct commun au Sugeno manuel et à ANFIS.

N observations, n entrées, m courbes par entrée, R règles.
Les sorties sont dans l'unité des conséquents P (normalisée dans le projet).
Ce module n'ouvre aucun fichier et ne lance aucun apprentissage.
"""

from itertools import product

import numpy as np


def table_regles(n, m):
    """Les m**n combinaisons (R, n), avec des indices qui commencent à 0.

    La dernière entrée varie le plus vite. Pour deux entrées et trois courbes,
    R1 = (0, 0), R2 = (0, 1), ... et R9 = (2, 2).
    """
    if not all(isinstance(k, (int, np.integer)) and k > 0 for k in (n, m)):
        raise ValueError("n et m doivent être des entiers strictement positifs.")
    return np.array(list(product(range(m), repeat=n)), dtype=int)


def appartenance(X, c, sigma):
    """Gaussiennes de centres c et largeurs sigma (n, m) sur X (N, n).

    Le degré mu[i, j, k] indique l'appartenance de la valeur X[i, j]
    à la courbe k de l'entrée j. La sortie est de forme (N, n, m).
    """
    X, c, sigma = (np.asarray(a, dtype=float) for a in (X, c, sigma))
    if X.ndim != 2 or c.ndim != 2 or X.shape[1] != c.shape[0] or sigma.shape != c.shape:
        raise ValueError("Formes attendues : X (N, n), c et sigma (n, m).")
    if not all(np.isfinite(a).all() for a in (X, c, sigma)) or np.any(sigma <= 0):
        raise ValueError("Valeurs finies et largeurs strictement positives requises.")
    # Le dernier axe compare une même mesure à toutes ses courbes.
    return np.exp(-0.5 * ((X[:, :, None] - c) / sigma) ** 2)


def forces(mu, regles):
    """Renvoyer les produits normalisés w_bar (N, R), de somme 1 par ligne."""
    mu, regles = np.asarray(mu, dtype=float), np.asarray(regles)
    if (mu.ndim != 3 or regles.ndim != 2 or regles.shape[1] != mu.shape[1]
            or not regles.size or not np.issubdtype(regles.dtype, np.integer)
            or np.any(regles < 0) or np.any(regles >= mu.shape[2])):
        raise ValueError("Vérifier les indices entiers des règles et les dimensions.")
    if not np.isfinite(mu).all() or np.any(mu < 0) or np.any(mu > 1):
        raise ValueError("Chaque appartenance doit être comprise entre 0 et 1.")

    # log(produit) = somme des logs. Soustraire le maximum évite que tous
    # les petits produits s'arrondissent à zéro, sans changer les proportions.
    log_mu = np.full_like(mu, -np.inf)
    np.log(mu, out=log_mu, where=mu > 0)
    log_w = np.zeros((len(mu), len(regles)))
    for j in range(mu.shape[1]):
        log_w += log_mu[:, j, regles[:, j]]
    maximum = log_w.max(axis=1, keepdims=True)
    if not np.isfinite(maximum).all():
        raise ValueError("Aucune règle active pour une ligne. Vérifier les largeurs et les unités.")
    w = np.exp(log_w - maximum)
    return w / w.sum(axis=1, keepdims=True)


def predire(X, w_bar, P):
    """Renvoyer la prévision (N,) et les sorties locales f (N, R).

    Chaque ligne de P contient n pentes puis une constante. Le modèle manuel
    met les pentes à zéro. Les moindres carrés peuvent ensuite les modifier.
    """
    X, w_bar, P = (np.asarray(a, dtype=float) for a in (X, w_bar, P))
    if (X.ndim != 2 or w_bar.ndim != 2 or len(X) != len(w_bar)
            or P.shape != (w_bar.shape[1], X.shape[1] + 1)):
        raise ValueError("Formes attendues : X (N, n), w_bar (N, R), P (R, n+1).")
    if not all(np.isfinite(a).all() for a in (X, w_bar, P)):
        raise ValueError("Les entrées, les poids et les conséquents doivent être finis.")
    if np.any(w_bar < 0) or not np.allclose(w_bar.sum(axis=1), 1, rtol=0, atol=1e-7):
        raise ValueError("Les poids doivent être positifs ou nuls et de somme 1.")
    f = X @ P[:, :-1].T + P[:, -1]
    y_pred = np.sum(w_bar * f, axis=1)
    return y_pred, f
