"""Tests reproductibles de la tâche 2. Exécuter python -m unittest -v test_moindres_carres."""

import unittest

import numpy as np

from moindres_carres import estimer_consequents
from sugeno import appartenance, forces, predire, table_regles


class TestConsequents(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(42)
        self.X = self.rng.normal(size=(2000, 2))
        c = np.array([[-1, 0, 1], [-1, 0, 1]])
        mu = appartenance(self.X, c, np.full(c.shape, 0.7))
        self.w = forces(mu, table_regles(2, 3))
        self.P = self.rng.normal(size=(9, 3))
        self.y, _ = predire(self.X, self.w, self.P)

    def test_sans_bruit(self):
        P = estimer_consequents(self.X, self.y, self.w)
        prediction, _ = predire(self.X, self.w, P)
        self.assertEqual(P.shape, (9, 3))
        np.testing.assert_allclose(P, self.P, rtol=0, atol=1e-10)
        np.testing.assert_allclose(prediction, self.y, rtol=0, atol=1e-10)
        print(f"Sans bruit, écart maximal = {np.max(np.abs(self.y - prediction)):.2e}")

    def test_avec_bruit(self):
        observations = self.y + self.rng.normal(0, 0.1, size=self.y.shape)
        P = estimer_consequents(self.X, observations, self.w)
        prediction, _ = predire(self.X, self.w, P)
        residus = observations - prediction
        # Le modèle doit retrouver le signal sans reproduire tout le bruit.
        self.assertLess(np.linalg.norm(prediction - self.y),
                        np.linalg.norm(observations - self.y))
        self.assertAlmostEqual(residus.std(), 0.1, delta=0.01)
        print(f"Avec bruit, écart type des résidus = {residus.std():.5f} (bruit injecté 0,1)")

    def test_regle_inactive(self):
        # Deux règles dont une de poids nul. La solution en P n'est pas unique.
        w = np.zeros((len(self.X), 2))
        w[:, 0] = 1
        y = 3 * self.X[:, 0] - self.X[:, 1] + 2
        P = estimer_consequents(self.X, y, w)
        np.testing.assert_allclose(P, [[3, -1, 2], [0, 0, 0]], atol=1e-10)

    def test_trois_entrees(self):
        X = self.rng.normal(size=(500, 3))
        w = self.rng.dirichlet(np.ones(27), size=len(X))
        y, _ = predire(X, w, self.rng.normal(size=(27, 4)))
        P = estimer_consequents(X, y, w)
        self.assertEqual(P.shape, (27, 4))
        np.testing.assert_allclose(predire(X, w, P)[0], y, atol=1e-10)

    def test_entrees_invalides(self):
        for y, w in [(self.y[:-1], self.w), (self.y, self.w[:-1]),
                     (self.y, 2 * self.w), (self.y, -self.w),
                     (np.full_like(self.y, np.nan), self.w)]:
            with self.subTest(forme_y=y.shape, forme_w=w.shape):
                with self.assertRaises(ValueError):
                    estimer_consequents(self.X, y, w)


if __name__ == "__main__":
    unittest.main()
