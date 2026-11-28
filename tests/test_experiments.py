import csv
import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from experiments import simulation_study, summarize_simulation, calibration_study, write_csv, run


class ExperimentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows=simulation_study(2,42,(128,),(4,))
        cls.groups=summarize_simulation(cls.rows)
        cls.cal,cls.quotes=calibration_study(2026)

    def test_factorial_size(self): self.assertEqual(len(self.rows),8)
    def test_group_count(self): self.assertEqual(len(self.groups),4)
    def test_reproducible(self): self.assertEqual(self.rows,simulation_study(2,42,(128,),(4,)))
    def test_independent_seeds(self): self.assertEqual(len({r['seed'] for r in self.rows}),4)
    def test_errors(self):
        for r in self.rows: self.assertAlmostEqual(r['error'],r['estimate']-r['reference'])
    def test_coverage(self):
        for r in self.rows: self.assertEqual(r['covered'],int(r['lower']<=r['reference']<=r['upper']))
    def test_rmse(self):
        for g in self.groups:
            a=[r['error'] for r in self.rows if all(r[k]==g[k] for k in ('scheme','paths','steps','kind'))]
            self.assertAlmostEqual(g['rmse'],math.sqrt(sum(e*e for e in a)/len(a)))
    def test_limits(self):
        for kw in ({'repetitions':1},{'budgets':(2,2)},{'steps':(0,)},{'budgets':(100000,), 'steps':(256,), 'repetitions':50}):
            with self.assertRaises(ValueError): simulation_study(**kw)
    def test_clean_fit(self):
        clean=self.cal[0]; self.assertTrue(clean['success']); self.assertLess(clean['holdout_rmse'],1e-5)
    def test_noisy_split(self):
        self.assertEqual(len(self.quotes),18)
        for case in ('clean','noisy'):
            train={(r['strike'],r['maturity']) for r in self.quotes if r['case']==case and r['split']=='train'}
            test={(r['strike'],r['maturity']) for r in self.quotes if r['case']==case and r['split']=='holdout'}
            self.assertEqual((len(train),len(test)),(6,3));self.assertFalse(train&test)
    def test_csv(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'test.csv';write_csv(p,self.groups)
            with p.open() as f: self.assertEqual(len(list(csv.DictReader(f))),4)
            with self.assertRaises(ValueError): write_csv(p,[])
    def test_no_overwrite(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d)/'existing').touch()
            with self.assertRaises(ValueError): run(d)
