import csv
import io
import math
import unittest
from unittest.mock import patch
from heston import HestonParameters
from characteristic import integrated_variance
from implied_volatility import heston_implied_volatility, black_scholes_price
from volatility_surface import generate_surface


class SurfaceTests(unittest.TestCase):
    def setUp(self):
        self.p = HestonParameters(xi=0)

    def test_shape_and_order(self):
        x = generate_surface(self.p,[90,100,110],[.5,1])
        self.assertEqual(len(x.points),6)
        self.assertEqual([len(row) for row in x.volatility_grid],[3,3])
        self.assertEqual([(p.maturity,p.strike) for p in x.points],[(t,k) for t in (.5,1) for k in (90,100,110)])

    def test_constant_variance(self):
        x = generate_surface(self.p,[90,100,110],[.25,1,2])
        for p in x.points:
            self.assertAlmostEqual(p.implied_volatility,.2,places=8)
            self.assertAlmostEqual(p.total_variance,.04*p.maturity,places=9)

    def test_deterministic_mean_reversion(self):
        q = HestonParameters(v0=.09,xi=0)
        for p in generate_surface(q,[95,105],[.5,2]).points:
            self.assertAlmostEqual(p.total_variance,integrated_variance(q,p.maturity),places=9)

    def test_stochastic_skew_and_scalar_agreement(self):
        q=HestonParameters()
        x=generate_surface(q,[85,100,115],[1])
        self.assertGreater(x.volatility_grid[0][0],x.volatility_grid[0][2])
        self.assertAlmostEqual(x.points[1].implied_volatility,heston_implied_volatility(q).volatility,places=10)

    def test_forward_moneyness(self):
        x=generate_surface(self.p,[90,110],[1],rate=.03,dividend=.01)
        for p in x.points:
            self.assertAlmostEqual(p.log_forward_moneyness,math.log(p.strike/100)-.02)
        self.assertEqual([p.kind for p in x.points],['put','call'])

    def test_repricing(self):
        x=generate_surface(self.p,[90,110],[1],rate=-.01,dividend=.02)
        for p in x.points:
            self.assertAlmostEqual(black_scholes_price(p.implied_volatility,strike=p.strike,rate=x.rate,dividend=x.dividend,kind=p.kind),p.price,places=8)
            self.assertLessEqual(abs(p.inversion_residual),1e-9)

    def test_csv(self):
        x=generate_surface(self.p,[90,100],[1])
        rows=list(csv.DictReader(io.StringIO(x.to_csv())))
        self.assertEqual(len(rows),2)
        self.assertEqual(float(rows[0]['strike']),90.)
        self.assertEqual(float(rows[0]['xi']),0.)
        self.assertEqual(rows[0]['status'],'ok')
        self.assertEqual(x.to_csv(),x.to_csv())

    def test_strict_failure(self):
        with patch('volatility_surface.heston_prices',side_effect=ValueError('no convergence')):
            with self.assertRaisesRegex(ValueError,'T=1, K=100'):
                generate_surface(self.p,[100],[1])

    def test_record_failure(self):
        with patch('volatility_surface.heston_prices',side_effect=ValueError('no convergence')):
            x=generate_surface(self.p,[100],[1],on_error='record')
        self.assertEqual(x.failed_count,1)
        self.assertEqual(x.volatility_grid,((None,),))
        self.assertEqual(x.points[0].message,'no convergence')
        row=next(csv.DictReader(io.StringIO(x.to_csv())))
        self.assertEqual(row['implied_volatility'],'')
        self.assertEqual(row['status'],'failed')

    def test_inversion_failure_retains_price(self):
        with patch('volatility_surface.implied_volatility',side_effect=ValueError('no root')):
            x=generate_surface(self.p,[100],[1],on_error='record')
        self.assertIsNotNone(x.points[0].price)
        self.assertIsNone(x.points[0].implied_volatility)
        self.assertEqual(x.failed_count,1)

    def test_invalid_axes(self):
        for axis in ([],[0],[100,90],[100,100],[float('nan')],[True],'100',None):
            with self.subTest(axis=axis),self.assertRaises(ValueError):
                generate_surface(self.p,axis,[1])
        with self.assertRaises(ValueError): generate_surface(self.p,[100],[0])
        with self.assertRaises(ValueError): generate_surface(self.p,range(1,22),range(1,22))

    def test_invalid_settings(self):
        for kw in ({'spot':0},{'rate':float('inf')},{'dividend':-1},{'on_error':'skip'},{'pricing_tolerance':0},{'max_cutoff':16},{'price_tolerance':0},{'max_volatility':0}):
            with self.subTest(kw=kw),self.assertRaises(ValueError):
                generate_surface(self.p,[100],[1],**kw,on_error='record') if 'on_error' not in kw else generate_surface(self.p,[100],[1],**kw)
        with self.assertRaises(ValueError): generate_surface(None,[100],[1])
