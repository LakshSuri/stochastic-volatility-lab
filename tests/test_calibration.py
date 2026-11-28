import math
import unittest
from unittest.mock import patch
from heston import HestonParameters
from calibration import OptionQuote, calibrate_heston, synthetic_quotes


class CalibrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.true = HestonParameters(v0=.09,theta=.04,xi=0)
        cls.initial = HestonParameters(v0=.04,theta=.04,xi=0)
        cls.quotes = synthetic_quotes(cls.true,[95,105],[.5,2.])

    def test_synthetic_order_and_kind(self):
        self.assertEqual([(q.maturity,q.strike) for q in self.quotes],[(t,k) for t in (.5,2.) for k in (95,105)])
        self.assertEqual(self.quotes[0].kind,'put')
        self.assertEqual(self.quotes[1].kind,'call')

    def test_single_parameter_recovery(self):
        result = calibrate_heston(self.quotes,self.initial,fit=('v0',))
        self.assertTrue(result.success,result.message)
        self.assertAlmostEqual(result.parameters.v0,.09,places=6)
        self.assertEqual(result.parameters.xi,0)
        self.assertLess(result.rmse,1e-6)
        self.assertLess(result.rmse,result.initial_rmse)

    def test_two_parameter_recovery(self):
        initial = HestonParameters(v0=.05,theta=.06,xi=0)
        result = calibrate_heston(self.quotes,initial,fit=('v0','theta'))
        self.assertTrue(result.success,result.message)
        self.assertAlmostEqual(result.parameters.v0,.09,places=6)
        self.assertAlmostEqual(result.parameters.theta,.04,places=6)

    def test_stochastic_parameter_recovery(self):
        true = HestonParameters(rho=-.5)
        rows = synthetic_quotes(true,[90,110],[1])
        result = calibrate_heston(rows,HestonParameters(),fit=('rho',),max_evaluations=40)
        self.assertTrue(result.success,result.message)
        self.assertAlmostEqual(result.parameters.rho,-.5,places=5)
        self.assertLess(result.rmse,1e-5)

    def test_weighted_metrics(self):
        rows = tuple(OptionQuote(q.strike,q.maturity,q.price,q.kind,i+1) for i,q in enumerate(self.quotes))
        result = calibrate_heston(rows,self.initial,fit=('v0',),max_evaluations=1)
        self.assertAlmostEqual(result.rmse,math.sqrt(sum(e*e for e in result.residuals)/len(rows)))
        self.assertAlmostEqual(result.weighted_rmse,math.sqrt(sum(q.weight*e*e for q,e in zip(rows,result.residuals))/sum(q.weight for q in rows)))
        for p,q,e in zip(result.model_prices,rows,result.residuals): self.assertAlmostEqual(p-q.price,e)

    def test_budget_exhaustion(self):
        result = calibrate_heston(self.quotes,self.initial,fit=('v0',),max_evaluations=1)
        self.assertFalse(result.success)
        self.assertEqual(result.evaluations,1)
        self.assertEqual(result.parameters,self.initial)
        self.assertIn('budget',result.message)

    def test_custom_bounds(self):
        result = calibrate_heston(self.quotes,self.initial,fit=('v0',),bounds={'v0':(.01,.06)})
        self.assertLessEqual(result.parameters.v0,.06)
        self.assertGreater(result.parameters.v0,.05999)
        self.assertGreater(result.rmse,0.)

    def test_invalid_quotes(self):
        for args in ((0,1,5),(100,0,5),(100,1,-1),(100,1,5,'bad'),(100,1,5,'call',0)):
            with self.subTest(args=args),self.assertRaises(ValueError): OptionQuote(*args)
        for q in (OptionQuote(100,1,100),OptionQuote(100,1,0)):
            with self.assertRaises(ValueError): calibrate_heston([q],self.initial,fit=('v0',))

    def test_duplicate_and_insufficient_quotes(self):
        q=self.quotes[0]
        for rows,fit in (([q,q],('v0',)),([q],('v0','theta')),([],('v0',)),([None],('v0',))):
            with self.assertRaises(ValueError): calibrate_heston(rows,self.initial,fit=fit)

    def test_invalid_settings(self):
        for kwargs in ({'fit':()}, {'fit':('rho','rho')},{'fit':('bogus',)}, {'bounds':{'v0':(-1,.5)}},{'bounds':{'v0':(.1,.5)}},{'bounds':{'rho':(-1,1)}},{'max_evaluations':0},{'optimizer_tolerance':0},{'spot':0},{'pricing_tolerance':0}):
            options={'fit':('v0',),**kwargs}
            with self.subTest(kwargs=kwargs),self.assertRaises(ValueError): calibrate_heston(self.quotes,self.initial,**options)

    def test_pricing_failure_explicit(self):
        with patch('calibration.heston_prices',side_effect=ValueError('no convergence')):
            with self.assertRaisesRegex(ValueError,'trial pricing failed'): calibrate_heston(self.quotes,self.initial,fit=('v0',))

    def test_synthetic_budget(self):
        with self.assertRaises(ValueError): synthetic_quotes(self.true,range(80,91),range(1,7))
        with self.assertRaises(ValueError): synthetic_quotes(None,[100],[1])
