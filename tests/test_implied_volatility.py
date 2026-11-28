import math
import unittest
from heston import HestonParameters
from characteristic import integrated_variance
from implied_volatility import black_scholes_price as bs, implied_volatility as iv, heston_implied_volatility as hiv


class ImpliedVolatilityTests(unittest.TestCase):
    def test_known_black_scholes(self):
        self.assertAlmostEqual(bs(.2),10.450583572185565,places=10)
        self.assertAlmostEqual(bs(.2,kind='put'),5.573526022256971,places=10)

    def test_parity(self):
        self.assertAlmostEqual(bs(.31,strike=110,rate=-.02,dividend=.03)-bs(.31,strike=110,rate=-.02,dividend=.03,kind='put'),100*math.exp(-.03)-110*math.exp(.02))

    def test_round_trip_grid(self):
        for k in (80,100,120):
            for t in (.25,1.,3.):
                for sigma in (.2,.5,1.2):
                    for kind in ('call','put'):
                        kw=dict(strike=k,maturity=t,rate=-.01,dividend=.02,kind=kind)
                        with self.subTest(k=k,t=t,sigma=sigma,kind=kind):
                            x=iv(bs(sigma,**kw),**kw)
                            self.assertAlmostEqual(x.volatility,sigma,places=8)
                            self.assertLessEqual(abs(x.residual),1e-9)
                            self.assertLessEqual(x.bracket[1]-x.bracket[0],1e-10)

    def test_zero_volatility(self):
        for kind in ('call','put'):
            p=bs(0.,kind=kind)
            self.assertEqual(iv(p,kind=kind).volatility,0.)

    def test_expiry(self):
        self.assertEqual(bs(.2,strike=110,maturity=0,kind='put'),10.)
        with self.assertRaises(ValueError): iv(0.,maturity=0)
        with self.assertRaises(ValueError): hiv(HestonParameters(),maturity=0)

    def test_upper_and_lower_bounds(self):
        for value in (-1.,0.,100.,101.):
            with self.subTest(value=value),self.assertRaises(ValueError): iv(value)
        with self.assertRaises(ValueError): iv(100*math.exp(-.05),kind='put')

    def test_cap(self):
        with self.assertRaises(ValueError): iv(bs(.8),max_volatility=.3)

    def test_iterations(self):
        with self.assertRaises(ValueError): iv(bs(.234),max_iterations=1)

    def test_constant_variance_limit(self):
        self.assertAlmostEqual(hiv(HestonParameters(xi=0)).volatility,.2,places=8)

    def test_deterministic_mean_reversion(self):
        p=HestonParameters(v0=.09,xi=0)
        self.assertAlmostEqual(hiv(p,maturity=2,strike=110).volatility,math.sqrt(integrated_variance(p,2)/2),places=8)

    def test_heston_benchmark(self):
        x=hiv(HestonParameters())
        self.assertAlmostEqual(bs(x.volatility),10.3942185652,places=7)
        self.assertGreater(hiv(HestonParameters(),strike=85).volatility,hiv(HestonParameters(),strike=115).volatility)

    def test_invalid(self):
        for kw in ({'spot':0},{'strike':0},{'maturity':-1},{'rate':float('nan')},{'dividend':-1},{'kind':'bad'},{'price_tolerance':0},{'volatility_tolerance':0},{'max_volatility':0},{'max_iterations':True}):
            with self.subTest(kw=kw),self.assertRaises(ValueError): iv(10.,**kw)
        for v in (-1,True,float('inf')):
            with self.assertRaises(ValueError): bs(v)
        with self.assertRaises(ValueError): iv(float('nan'))
