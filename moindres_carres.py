"""Tâche 2. Apprendre les conséquents de Sugeno à prémisses fixées."""

import numpy as np


def estimer_consequents(X, y, w_bar):
    """Renvoyer P (R, n+1) directement utilisable par sugeno.predire.

    X (N, n) et y (N,) sont les données d'apprentissage. La colonne r
    de w_bar (N, R) donne le poids de la règle r pour chaque observation.
    Chaque ligne de P contient les n pentes de cette règle, puis sa constante.
    """
    X, y, w_bar = (np.asarray(a, dtype=float) for a in (X, y, w_bar))
    if X.ndim != 2 or w_bar.ndim != 2 or not X.size or not w_bar.size:
        raise ValueError("X et w_bar doivent être des matrices non vides.")
    N, n = X.shape
    R = w_bar.shape[1]
    if y.shape != (N,) or len(w_bar) != N:
        raise ValueError("Formes attendues : X (N, n), y (N,), w_bar (N, R).")
    if not all(np.isfinite(a).all() for a in (X, y, w_bar)):
        raise ValueError("Les données et les poids doivent être finis.")
    if np.any(w_bar < 0) or not np.allclose(w_bar.sum(axis=1), 1, rtol=0, atol=1e-7):
        raise ValueError("Les poids doivent être positifs ou nuls et de somme 1.")

    # Le 1 multiplie la constante de la règle, placée après les pentes.
    X_aug = np.column_stack((X, np.ones(N)))

    # Pour chaque observation, créer R blocs [w_r*x1, ..., w_r*xn, w_r].
    # Les axes ajoutés permettent de multiplier chaque poids par toute la ligne.
    blocs = w_bar[:, :, None] * X_aug[:, None, :]
    A = blocs.reshape(N, R * (n + 1))

    # Ajuster toutes les règles ensemble. Même si une règle est inactive,
    # lstsq fournit une solution de norme minimale sans inverser A.T @ A.
    theta = np.linalg.lstsq(A, y, rcond=None)[0]
    return theta.reshape(R, n + 1)
