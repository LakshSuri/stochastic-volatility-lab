import unittest
import math
import numpy as np
from heston import HestonParameters, variance_moments
from simulation import correlated_normals, simulate_heston


class SimulationTests(unittest.TestCase):
    def test_shape_and_initial_state(self):
        p = HestonParameters()
        s = simulate_heston(p, paths=7, steps=12)
        self.assertEqual(s.prices.shape, (7, 13))
        self.assertEqual(s.variances.shape, (7, 13))
        np.testing.assert_array_equal(s.prices[:, 0], 100)
        np.testing.assert_array_equal(s.variances[:, 0], p.v0)
        self.assertEqual(s.times[-1], 1)

    def test_seed_reproducibility(self):
        p = HestonParameters()
        a = simulate_heston(p, paths=10, steps=20, seed=7)
        b = simulate_heston(p, paths=10, steps=20, seed=7)
        np.testing.assert_array_equal(a.prices, b.prices)
        np.testing.assert_array_equal(a.variances, b.variances)

    def test_different_seeds(self):
        p = HestonParameters()
        a = simulate_heston(p, paths=5, steps=10, seed=1)
        b = simulate_heston(p, paths=5, steps=10, seed=2)
        self.assertFalse(np.array_equal(a.prices, b.prices))

    def test_shock_correlation(self):
        for rho in (-0.7, 0.0, 0.8):
            a, b = correlated_normals(np.random.default_rng(1), 100_000, rho)
            self.assertAlmostEqual(float(np.corrcoef(a,b)[0,1]), rho, delta=0.015)
            self.assertAlmostEqual(float(np.std(a)), 1, delta=0.015)

    def test_perfect_correlation(self):
        for rho in (-1, 1):
            a,b = correlated_normals(np.random.default_rng(2), 100, rho)
            np.testing.assert_array_equal(a, rho*b)

    def test_nonnegative_reported_variance(self):
        p = HestonParameters(v0=0.001, xi=0.9)
        s = simulate_heston(p, paths=300, steps=100)
        self.assertTrue(np.all(s.variances >= 0))
        self.assertTrue(np.all(s.prices > 0))
        self.assertTrue(np.all(np.isfinite(s.prices)))

    def test_constant_variance_limit(self):
        p = HestonParameters(xi=0, v0=0.04, theta=0.04)
        s = simulate_heston(p, paths=10, steps=30)
        np.testing.assert_array_equal(s.variances, 0.04)

    def test_variance_moments(self):
        p = HestonParameters(v0=0.08, xi=0.2)
        s = simulate_heston(p, paths=14000, steps=180, seed=19)
        mean, var = variance_moments(p, 1)
        self.assertAlmostEqual(float(s.variances[:,-1].mean()), mean, delta=0.0015)
        self.assertAlmostEqual(float(s.variances[:,-1].var()), var, delta=0.00006)
        # Risk-neutral terminal stock mean, with sampling tolerance.
        self.assertAlmostEqual(float(s.prices[:,-1].mean()), 100*math.exp(0.05), delta=1.0)

    def test_invalid_inputs(self):
        p = HestonParameters()
        for kwargs in ({'spot':0}, {'maturity':0}, {'rate':float('nan')},
                       {'dividend':-1}, {'paths':True}, {'steps':1.5}, {'seed':-1}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                simulate_heston(p, **kwargs)

    def test_storage_budget(self):
        with self.assertRaises(ValueError):
            simulate_heston(HestonParameters(), paths=100000, steps=100)
