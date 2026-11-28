import math
import unittest
from statistics import NormalDist
from unittest.mock import patch

import numpy as np

from heston import HestonParameters
from simulation import SimulationResult
from monte_carlo import monte_carlo_prices, compare_to_fourier


class MonteCarloTests(unittest.TestCase):
    def test_exact_sample_payoffs(self):
        sample = SimulationResult(np.array([0., 1.]), np.array([[100., 80.], [100., 100.], [100., 120.]]), np.zeros((3, 2)))
        with patch('monte_carlo.simulate_heston_qe', return_value=sample):
            x = monte_carlo_prices(HestonParameters(), rate=0., paths=3, steps=1)
        self.assertAlmostEqual(x.call.value, 20/3)
        self.assertAlmostEqual(x.put.value, 20/3)
        self.assertAlmostEqual(x.call.standard_error, 20/3)
        self.assertEqual(x.parity_error, 0.)

    def test_discounting(self):
        sample = SimulationResult(np.array([0., 1.]), np.array([[100., 120.], [100., 120.]]), np.zeros((2, 2)))
        with patch('monte_carlo.simulate_heston_qe', return_value=sample):
            x = monte_carlo_prices(HestonParameters(), rate=.05, paths=2, steps=1)
        self.assertAlmostEqual(x.call.value, 20*math.exp(-.05))
        self.assertEqual(x.put.value, 0.)
        self.assertEqual(x.call.standard_error, 0.)

    def test_expiry(self):
        x = monte_carlo_prices(HestonParameters(), strike=110, maturity=0)
        self.assertEqual((x.call.value, x.put.value, x.paths, x.steps), (0., 10., 0, 0))
        self.assertEqual(x.put.lower, x.put.upper)

    def test_reproducibility(self):
        kw = dict(paths=501, steps=12, batch_size=64, seed=17)
        a = monte_carlo_prices(HestonParameters(), **kw)
        b = monte_carlo_prices(HestonParameters(), **kw)
        self.assertEqual(a, b)
        self.assertNotEqual(a, monte_carlo_prices(HestonParameters(), **(kw | {'seed': 18})))

    def test_batches_and_final_remainder(self):
        x = monte_carlo_prices(HestonParameters(), paths=103, steps=4, batch_size=10)
        self.assertEqual(x.paths, 103)
        self.assertGreater(x.call.standard_error, 0.)

    def test_paired_parity(self):
        x = monte_carlo_prices(HestonParameters(), strike=105, rate=-.01, dividend=.02, paths=1000, steps=25)
        expected = 100*math.exp(-.02)-105*math.exp(.01)
        self.assertAlmostEqual(x.call.value-x.put.value-expected, x.parity_error, places=11)

    def test_interval_formula(self):
        x = monte_carlo_prices(HestonParameters(), paths=1000, steps=25, confidence=.90)
        z = NormalDist().inv_cdf(.95)
        self.assertAlmostEqual(x.call.upper-x.call.value, z*x.call.standard_error)
        self.assertAlmostEqual(x.call.value-x.call.lower, z*x.call.standard_error)

    def test_qe_reference(self):
        x = compare_to_fourier(HestonParameters(), paths=20_000, steps=64, seed=42)
        self.assertLess(abs(x.call_z), 4.)
        self.assertLess(abs(x.put_z), 4.)
        self.assertAlmostEqual(x.reference.call, 10.3942185652, places=7)

    def test_euler_reference(self):
        x = compare_to_fourier(HestonParameters(), paths=20_000, steps=128, seed=42, scheme='euler')
        self.assertLess(abs(x.call_z), 4.)
        self.assertLess(abs(x.put_z), 4.)
        self.assertEqual(x.monte_carlo.scheme, 'euler')

    def test_deterministic_variance_reference(self):
        x = compare_to_fourier(HestonParameters(v0=.09, xi=0), paths=20_000, steps=4, seed=17)
        self.assertLess(abs(x.call_z), 4.)
        self.assertLess(abs(x.put_z), 4.)

    def test_zero_variance_z_undefined(self):
        x = compare_to_fourier(HestonParameters(), maturity=0)
        self.assertIsNone(x.call_z)
        self.assertIsNone(x.put_z)
        self.assertEqual(x.call_error, 0.)

    def test_invalid(self):
        for kw in ({'spot':0}, {'strike':-1}, {'maturity':-1}, {'rate':float('inf')}, {'dividend':-1}, {'paths':1}, {'paths':True}, {'steps':0}, {'seed':-1}, {'scheme':'invalid'}, {'confidence':1}, {'confidence':0}, {'batch_size':0}, {'paths':100_000,'steps':2000}):
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                monte_carlo_prices(HestonParameters(), **kw)
        with self.assertRaises(ValueError):
            monte_carlo_prices(None)
