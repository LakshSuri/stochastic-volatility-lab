"""Dashboard integration checks against the existing mathematical engines."""
import importlib.util
from pathlib import Path
import unittest
import numpy as np
from heston import HestonParameters
from dashboard import (moments_figure, path_figure, simulate, paired_price,
                       comparison_figure, surface_figure, skew_figure,
                       calibration_figure, recorded_study)
from volatility_surface import generate_surface
from monte_carlo import compare_to_fourier
from calibration import synthetic_quotes, calibrate_heston


class DashboardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p=HestonParameters(xi=0.)
        cls.sample=simulate(cls.p,100.,1.,.05,0.,40,16,42,'qe')
        cls.surface=generate_surface(cls.p,[90.,100.,110.],[.5,1.])

    def test_moments(self):
        f=moments_figure(self.p,1.)
        self.assertAlmostEqual(f.data[0].y[0],.04)
        self.assertAlmostEqual(f.data[1].y[-1],.04)

    def test_price_path(self):
        f=path_figure(self.sample)
        np.testing.assert_allclose(f.data[-1].y,np.median(self.sample.prices,axis=0))

    def test_variance_path(self):
        f=path_figure(self.sample,True)
        np.testing.assert_allclose(f.data[-1].y,.04)

    def test_quantile_band(self):
        f=path_figure(self.sample)
        np.testing.assert_allclose(f.data[-3].y,np.quantile(self.sample.prices,.1,axis=0))
        np.testing.assert_allclose(f.data[-2].y,np.quantile(self.sample.prices,.9,axis=0))

    def test_scheme_validation(self):
        with self.assertRaises(ValueError): simulate(self.p,100.,1.,.05,0.,40,16,42,'bad')

    def test_paired_pricing(self):
        p,iv=paired_price(self.p,100.,100.,1.,.05,0.)
        self.assertAlmostEqual(iv.volatility,.2,places=8)
        self.assertAlmostEqual(p.call-p.put,100-100*np.exp(-.05))

    def test_expired_contract(self):
        p,iv=paired_price(self.p,100.,90.,0.,.05,0.)
        self.assertEqual(p.call,10.);self.assertIsNone(iv)

    def test_mc_plot(self):
        b=compare_to_fourier(self.p,paths=200,steps=16)
        f=comparison_figure(b)
        self.assertEqual(list(f.data[1].x),[b.reference.call,b.reference.put])
        self.assertAlmostEqual(f.data[0].error_x.array[0],b.monte_carlo.call.upper-b.monte_carlo.call.value)

    def test_surface(self):
        f=surface_figure(self.surface)
        self.assertEqual(np.array(f.data[0].z).shape,(2,3))
        np.testing.assert_allclose(f.data[0].z,20.,atol=1e-7)
        self.assertFalse(f.data[0].connectgaps)

    def test_skew(self):
        f=skew_figure(self.surface)
        self.assertEqual(len(f.data),2)
        np.testing.assert_allclose(f.data[0].y,20.,atol=1e-7)

    def test_calibration_plot(self):
        quotes=synthetic_quotes(self.p,[90.,100.],[1.])
        fit=calibrate_heston(quotes,self.p,fit=('v0',),max_evaluations=10)
        f=calibration_figure(quotes,fit)
        self.assertEqual(list(f.data[0].x),[q.price for q in quotes])
        self.assertEqual(list(f.data[0].y),list(fit.model_prices))

    def test_recorded_study(self):
        study=recorded_study()
        self.assertEqual(len(study['replications']),len(study['summary'])*study['manifest']['repetitions'])


@unittest.skipUnless(importlib.util.find_spec('streamlit'), 'Streamlit not installed in this environment')
class StreamlitSmokeTests(unittest.TestCase):
    def test_all_workspaces(self):
        from streamlit.testing.v1 import AppTest
        app=AppTest.from_file(str(Path(__file__).resolve().parents[1]/'app.py'),default_timeout=60).run()
        self.assertFalse(app.exception)
        for page in ('Variance Dynamics','Fourier Pricing','Monte Carlo Comparison','Volatility Surface','Synthetic Calibration','Research Library'):
            app.radio[0].set_value(page).run()
            self.assertFalse(app.exception, page)

    def test_fourier_run_and_stale_result(self):
        from streamlit.testing.v1 import AppTest
        app=AppTest.from_file(str(Path(__file__).resolve().parents[1]/'app.py'),default_timeout=60).run()
        app.radio[0].set_value('Fourier Pricing').run()
        app.button[0].click().run()
        self.assertFalse(app.exception)
        self.assertEqual(app.metric[0].label,'Call')
        app.number_input[1].set_value(105.).run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.metric),0)
