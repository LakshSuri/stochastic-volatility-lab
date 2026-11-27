import math
import unittest
from heston import HestonParameters, variance_moments


class HestonTests(unittest.TestCase):
    def test_initial_moments(self):
        p = HestonParameters()
        self.assertEqual(variance_moments(p, 0), (p.v0, 0.0))

    def test_mean_reversion(self):
        p = HestonParameters(v0=0.09, theta=0.04)
        mean, _ = variance_moments(p, 1)
        self.assertAlmostEqual(mean, 0.04 + 0.05 * math.exp(-2))

    def test_conditional_variance(self):
        p = HestonParameters()
        _, var = variance_moments(p, math.log(2) / p.kappa)
        self.assertAlmostEqual(var, 0.000675)

    def test_stationary_limit(self):
        p = HestonParameters()
        mean, var = variance_moments(p, 100)
        self.assertAlmostEqual(mean, p.theta)
        self.assertAlmostEqual(var, p.theta * p.xi**2 / (2*p.kappa))

    def test_deterministic_limit(self):
        p = HestonParameters(xi=0)
        self.assertEqual(variance_moments(p, 1)[1], 0)

    def test_short_time(self):
        p = HestonParameters()
        _, var = variance_moments(p, 1e-10)
        self.assertAlmostEqual(var / 1e-10, p.v0 * p.xi**2, places=10)

    def test_feller_regimes(self):
        self.assertTrue(HestonParameters().satisfies_feller)
        self.assertFalse(HestonParameters(xi=0.8).satisfies_feller)

    def test_invalid_parameters(self):
        for kwargs in ({'v0': -1}, {'kappa': 0}, {'theta': 0},
                       {'xi': -1}, {'rho': 1.1}, {'v0': float('nan')}, {'xi': True}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                HestonParameters(**kwargs)

    def test_invalid_time(self):
        for t in (-1, float('inf'), True):
            with self.subTest(t=t), self.assertRaises(ValueError):
                variance_moments(HestonParameters(), t)
