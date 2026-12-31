"""Tests reproductibles de la tâche 1. Exécuter python -m unittest -v test_anfis."""

import unittest

import numpy as np

from anfis import entrainer, gradients
from moindres_carres import estimer_consequents
from regression import evaluer
from sugeno import appartenance, forces, predire, table_regles


class TestAnfis(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(42)

    def verifier_gradients(self, n):
        """Comparer les formules à une petite variation de chaque paramètre."""
        X, y = self.rng.normal(size=(300, n)), self.rng.normal(size=300)
        c = np.tile([-1.0, 0.1, 1.2], (n, 1))
        sigma = self.rng.uniform(0.5, 1.0, size=(n, 3))
        regles = table_regles(n, 3)
        P = self.rng.normal(size=(len(regles), n + 1))

        def erreur(c, sigma):
            y_pred, _ = predire(X, forces(appartenance(X, c, sigma), regles), P)
            return np.mean((y_pred - y) ** 2) / 2

        w_bar = forces(appartenance(X, c, sigma), regles)
        y_pred, f = predire(X, w_bar, P)
        calcules = gradients(X, y, y_pred, w_bar, f, c, sigma, regles)
        pas = 1e-6
        for numero, calcule in enumerate(calcules):
            numerique = np.zeros_like(calcule)
            for position in np.ndindex(calcule.shape):
                plus, moins = [c.copy(), sigma.copy()], [c.copy(), sigma.copy()]
                plus[numero][position] += pas
                moins[numero][position] -= pas
                numerique[position] = (erreur(*plus) - erreur(*moins)) / (2 * pas)
            np.testing.assert_allclose(calcule, numerique, rtol=0, atol=1e-7)

    def test_gradients_deux_entrees(self):
        self.verifier_gradients(2)

    def test_gradients_trois_entrees(self):
        self.verifier_gradients(3)

    def test_entrainement(self):
        # Données créées avec des courbes connues, départ volontairement décalé.
        X = self.rng.normal(size=(1500, 2))
        regles = table_regles(2, 3)
        vrai_c = np.array([[-1.0, 0, 1], [-1, 0, 1]])
        P = self.rng.normal(size=(9, 3))
        y, _ = predire(X, forces(appartenance(X, vrai_c, np.full((2, 3), 0.5)), regles), P)
        depart_c, depart_sigma = vrai_c + 0.3, np.full((2, 3), 0.8)
        copie = depart_c.copy()
        app, val = slice(0, 1000), slice(1000, None)
        resultat, historique = entrainer(X[app], y[app], X[val], y[val], depart_c,
                                         depart_sigma, regles, pas=0.02, epoques=60)

        erreurs_app = [ligne[1] for ligne in historique]
        erreurs_val = [ligne[2] for ligne in historique]
        self.assertEqual(len(historique), 61)
        self.assertLess(erreurs_app[-1], 0.5 * erreurs_app[0])
        self.assertEqual(resultat["rmse_val"], min(erreurs_val))
        self.assertTrue(np.all(resultat["sigma"] > 0))
        np.testing.assert_array_equal(depart_c, copie)  # Le départ n'est pas modifié.

        # Les conséquents rendus correspondent bien aux courbes rendues.
        w_app = forces(appartenance(X[app], resultat["c"], resultat["sigma"]), regles)
        np.testing.assert_allclose(resultat["P"], estimer_consequents(X[app], y[app], w_app))
        w_val = forces(appartenance(X[val], resultat["c"], resultat["sigma"]), regles)
        rmse, _ = evaluer(y[val], predire(X[val], w_val, resultat["P"])[0])
        self.assertAlmostEqual(rmse, resultat["rmse_val"])


if __name__ == "__main__":
    unittest.main()
