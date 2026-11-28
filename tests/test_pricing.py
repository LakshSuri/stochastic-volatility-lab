import math
import unittest
from heston import HestonParameters
from characteristic import integrated_variance
from pricing import heston_prices, heston_price


def bs_reference(s,k,t,r,q,var):
    n = lambda x: .5*(1+math.erf(x/math.sqrt(2)))
    d1 = (math.log(s/k)+(r-q)*t+.5*var)/math.sqrt(var)
    d2 = d1-math.sqrt(var)
    return s*math.exp(-q*t)*n(d1)-k*math.exp(-r*t)*n(d2)


class PricingTests(unittest.TestCase):
    def test_benchmark(self):
        # Reference from the separate P1/P2 probability integrals.
        x = heston_prices(HestonParameters())
        self.assertAlmostEqual(x.call,10.394218565150148,places=7)
        self.assertAlmostEqual(x.put,5.517161015221554,places=7)

    def test_non_feller_benchmark(self):
        p = HestonParameters(v0=0,xi=.8,kappa=.4,rho=.6)
        self.assertFalse(p.satisfies_feller)
        self.assertAlmostEqual(heston_prices(p,strike=110,maturity=2,rate=.03,dividend=.01).call,2.7354771109732976,places=7)

    def test_positive_correlation_negative_rate(self):
        p = HestonParameters(rho=.5,xi=.7)
        self.assertAlmostEqual(heston_prices(p,strike=80,maturity=2,rate=-.01,dividend=.02).call,17.552127859908616,places=7)

    def test_short_maturity(self):
        self.assertAlmostEqual(heston_price(HestonParameters(),maturity=.1),2.764557346007635,places=7)

    def test_expiry(self):
        for strike in (80,100,120):
            x = heston_prices(HestonParameters(),strike=strike,maturity=0)
            self.assertEqual((x.call,x.put),(max(100-strike,0),max(strike-100,0)))
            self.assertEqual(x.evaluations,0)

    def test_black_scholes_limit(self):
        p = HestonParameters(xi=0)
        for k in (80,100,120):
            self.assertAlmostEqual(heston_price(p,strike=k,dividend=.02),bs_reference(100,k,1,.05,.02,.04),places=10)

    def test_deterministic_mean_reversion(self):
        p = HestonParameters(xi=0,v0=.09)
        x = heston_prices(p,strike=105,maturity=2,rate=-.01,dividend=.02)
        self.assertAlmostEqual(x.call,bs_reference(100,105,2,-.01,.02,integrated_variance(p,2)),places=10)
        self.assertEqual(x.method,'deterministic variance')

    def test_parity_and_bounds(self):
        for k in (70,100,140):
            x = heston_prices(HestonParameters(),strike=k,rate=.03,dividend=.02)
            a,b = 100*math.exp(-.02),k*math.exp(-.03)
            self.assertAlmostEqual(x.call-x.put,a-b,places=12)
            self.assertTrue(max(0,a-b)<=x.call<=a)
            self.assertTrue(max(0,b-a)<=x.put<=b)

    def test_monotonicity_and_convexity(self):
        values = [heston_price(HestonParameters(),strike=k) for k in (80,90,100,110,120)]
        slopes = [b-a for a,b in zip(values,values[1:])]
        self.assertTrue(all(x<0 for x in slopes))
        self.assertTrue(all(a<b for a,b in zip(slopes,slopes[1:])))

    def test_scale_and_diagnostics(self):
        p = HestonParameters()
        x = heston_prices(p,tolerance=1e-7)
        y = heston_prices(p,spot=200,strike=200,tolerance=2e-7)
        self.assertAlmostEqual(y.call,2*x.call,places=8)
        self.assertLessEqual(x.estimated_error,1e-7)
        self.assertGreater(x.evaluations,0)
        self.assertGreater(x.cutoff,0)
        self.assertAlmostEqual(heston_price(p,kind='put'),x.put,places=12)

    def test_cutoff_failure(self):
        with self.assertRaisesRegex(ValueError,'did not converge'):
            heston_prices(HestonParameters(),max_cutoff=32)

    def test_invalid_inputs(self):
        for kw in ({'spot':0},{'strike':0},{'maturity':-1},{'dividend':-1},{'rate':float('nan')},{'tolerance':0},{'tolerance':1e-20},{'max_cutoff':10},{'spot':True},{'kind':'american'}):
            with self.subTest(kw=kw),self.assertRaises(ValueError):
                heston_price(HestonParameters(),**kw)
        with self.assertRaises(ValueError): heston_prices(None)
