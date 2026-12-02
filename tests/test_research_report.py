import csv
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from xml.etree import ElementTree
from research_report import load_study, render_report, generate, SOURCES


class ReportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = Path(__file__).resolve().parents[1]/'results/data'
        cls.study = load_study(cls.source)

    def altered(self, name, update):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            for file in SOURCES: shutil.copyfile(self.source/file,root/file)
            path=root/name
            with path.open(newline='',encoding='utf-8') as f:
                reader=csv.DictReader(f); rows=list(reader); fields=reader.fieldnames
            update(rows)
            with path.open('w',newline='',encoding='utf-8') as f:
                w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
            with self.assertRaises(ValueError): load_study(root)

    def test_sources(self): self.assertEqual(set(self.study['hashes']),set(SOURCES))
    def test_hash_lengths(self): self.assertTrue(all(len(h)==64 for h in self.study['hashes'].values()))
    def test_row_counts(self):
        self.assertEqual(len(self.study['replications']),len(self.study['summary'])*self.study['manifest']['repetitions'])
    def test_summary_mismatch(self): self.altered('simulation_summary.csv',lambda r:r[0].update(rmse='999'))
    def test_duplicate_observation(self): self.altered('simulation_replications.csv',lambda r:r.append(r[0].copy()))
    def test_coverage_mismatch(self): self.altered('simulation_replications.csv',lambda r:r[0].update(covered='2'))
    def test_missing_surface_node(self): self.altered('volatility_surface.csv',lambda r:r.pop())
    def test_surface_variance(self): self.altered('volatility_surface.csv',lambda r:r[0].update(total_variance='999'))
    def test_calibration_mismatch(self): self.altered('calibration_summary.csv',lambda r:r[0].update(holdout_rmse='999'))
    def test_quote_mismatch(self): self.altered('calibration_quotes.csv',lambda r:r[0].update(error='999'))
    def test_report(self):
        report=render_report(self.study)
        self.assertIn('Only $v_0$ and',report);self.assertIn('Results should be reviewed and understood by the maintainer before external presentation.',report)
        self.assertIn(str(self.study['manifest']['seed']),report)
        self.assertIn(self.study['hashes']['manifest.json'],report)
    def test_generate(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); report=root/'research/report.md'; figures=root/'results/figures'
            names=generate(self.source,report,figures)
            self.assertEqual(len(names),4)
            self.assertTrue(report.is_file())
            for name in names:
                self.assertTrue(ElementTree.parse(figures/name).getroot().tag.endswith('svg'))
                self.assertIn('../results/figures/'+name,report.read_text(encoding='utf-8'))
