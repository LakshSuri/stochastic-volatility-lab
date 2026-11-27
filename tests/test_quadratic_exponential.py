import math
import unittest
import numpy as np
from heston import HestonParameters, variance_moments
from quadratic_exponential import simulate_heston_qe, _variance_step


class QETests(unittest.TestCase):
    def test_shape(self):
        s = simulate_heston_qe(HestonParameters(), paths=7, steps=12)
        self.assertEqual(s.prices.shape, (7, 13))
        np.testing.assert_array_equal(s.prices[:, 0], 100.)
        np.testing.assert_array_equal(s.variances[:, 0], .04)
        self.assertEqual(s.times[-1], 1.)

    def test_seed(self):
        p = HestonParameters()
        a = simulate_heston_qe(p, paths=20, steps=20, seed=12)
        b = simulate_heston_qe(p, paths=20, steps=20, seed=12)
        np.testing.assert_array_equal(a.prices, b.prices)
        np.testing.assert_array_equal(a.variances, b.variances)
        c = simulate_heston_qe(p, paths=20, steps=20, seed=13)
        self.assertFalse(np.array_equal(a.prices, c.prices))

    def test_both_variance_branches(self):
        for p in (HestonParameters(v0=.08, xi=.2), HestonParameters(v0=0, xi=.9)):
            with self.subTest(p=p):
                v, log_mgf = _variance_step(np.full(180000, p.v0), p, .2, np.random.default_rng(17), 0.)
                mean, var = variance_moments(p, .2)
                self.assertAlmostEqual(v.mean(), mean, delta=.025*mean)
                self.assertAlmostEqual(v.var(), var, delta=.055*var)
                np.testing.assert_array_equal(log_mgf, 0.)
                self.assertTrue(np.all(v >= 0))
                if p.v0 == 0:
                    self.assertTrue(np.any(v == 0))

    def test_mgf(self):
        for p in (HestonParameters(xi=.2), HestonParameters(v0=0, xi=.9)):
            v, log_mgf = _variance_step(np.full(200000,p.v0), p, .2, np.random.default_rng(91), 2.)
            self.assertAlmostEqual(np.exp(2*v).mean(), np.exp(log_mgf[0]), delta=.003)

    def test_martingale(self):
        for rho in (-.7, 0., .7):
            p = HestonParameters(rho=rho)
            s = simulate_heston_qe(p, paths=30000, steps=40, rate=.03, dividend=.02, seed=79)
            terminal = s.prices[:, -1]
            expected = 100*math.exp(.01)
            self.assertLess(abs(terminal.mean()-expected), 5*terminal.std(ddof=1)/math.sqrt(len(terminal)))

    def test_non_feller(self):
        p = HestonParameters(v0=0., xi=.9)
        s = simulate_heston_qe(p, paths=500, steps=50)
        self.assertTrue(np.all(s.variances >= 0))
        self.assertTrue(np.all(s.prices > 0))
        self.assertTrue(np.all(np.isfinite(s.prices)))

    def test_terminal_moments(self):
        p = HestonParameters(v0=.08, xi=.3)
        s = simulate_heston_qe(p, paths=25000, steps=40, seed=8)
        mean,var = variance_moments(p,1.)
        self.assertAlmostEqual(s.variances[:,-1].mean(),mean,delta=.0015)
        self.assertAlmostEqual(s.variances[:,-1].var(),var,delta=.00015)

    def test_constant_variance(self):
        p = HestonParameters(xi=0.)
        s = simulate_heston_qe(p, paths=40000, steps=1, seed=123)
        np.testing.assert_allclose(s.variances,.04,rtol=0,atol=1e-16)
        log_return = np.log(s.prices[:,-1]/100)
        self.assertAlmostEqual(log_return.mean(), .03, delta=.004)
        self.assertAlmostEqual(log_return.var(), .04, delta=.0015)

    def test_deterministic_mean_reversion(self):
        p = HestonParameters(xi=0.,v0=.1)
        s = simulate_heston_qe(p, paths=40000,steps=2,seed=31)
        integrated = p.theta+(p.v0-p.theta)*(-math.expm1(-p.kappa))/p.kappa
        np.testing.assert_allclose(s.variances[:,-1],variance_moments(p,1)[0])
        self.assertAlmostEqual(np.log(s.prices[:,-1]/100).var(),integrated,delta=.002)

    def test_invalid(self):
        for kw in ({'spot':0},{'maturity':0},{'rate':float('nan')},{'dividend':-1},{'paths':True},{'steps':1.5},{'seed':-1},{'paths':100000,'steps':100}):
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                simulate_heston_qe(HestonParameters(),**kw)

    def test_mgf_failure(self):
        with self.assertRaisesRegex(ValueError, 'exponential moment'):
            _variance_step(np.array([.04]),HestonParameters(),1.,np.random.default_rng(1),1e6)

    def test_perfect_correlation(self):
        for rho in (-1.,1.):
            s = simulate_heston_qe(HestonParameters(rho=rho),paths=30,steps=100)
            self.assertTrue(np.all(np.isfinite(s.prices)))
