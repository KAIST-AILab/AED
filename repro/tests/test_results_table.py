import json
from pathlib import Path
import statistics
import tempfile
import unittest

from repro.results_table import RELEASE, checked_row, collect, write


def completed(suite='vwb_ag'):
    category = suite == 'category'
    rates = [58., 52., 50.]
    return {'completed_runs': 3, 'standard_deviation_ddof': 1,
            'run_success_percent' if category else 'run_percent': rates,
            'mean_success_percent' if category else 'mean_percent': statistics.mean(rates),
            'sample_standard_deviation_percent': statistics.stdev(rates),
            'contract': {'model_revision': RELEASE['model']['revision']} if category
                        else {'model': RELEASE['model']}}


class ResultsTableTests(unittest.TestCase):
    def test_pending_scores_are_blank_and_completed_scores_are_preserved(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / 'campaign.json').write_text(json.dumps({'status': 'running'}))
            (root / 'vwb_ag.json').write_text(json.dumps(completed()))
            report = collect([root])
            rows = {row['suite']: row for row in report['benchmarks']}
            self.assertEqual(rows['vwb_ag']['completed_runs'], 3)
            self.assertEqual(rows['vwb_ag']['run_3_percent'], 50.)
            self.assertIsNone(rows['category']['mean_percent'])
            self.assertFalse(report['all_benchmarks_complete'])
            write(report, root / 'output')
            self.assertTrue((root / 'output/summary.csv').is_file())

    def test_partial_repeats_cannot_supply_an_average(self):
        result = completed()
        result['completed_runs'] = 2
        with self.assertRaises(ValueError):
            checked_row('vwb_ag', result)

    def test_changed_mean_or_checkpoint_is_rejected(self):
        result = completed()
        result['mean_percent'] = 99.
        with self.assertRaises(ValueError):
            checked_row('vwb_ag', result)
        result = completed()
        result['contract'] = {'model': {'revision': 'different'}}
        with self.assertRaises(ValueError):
            checked_row('vwb_ag', result)

    def test_category_summary_uses_the_same_three_run_statistics(self):
        result = checked_row('category', completed('category'))
        self.assertAlmostEqual(result['mean_percent'], 53.333333333333336)
        self.assertAlmostEqual(result['sample_sd_percent'], statistics.stdev([58., 52., 50.]))

    def test_duplicate_benchmarks_cannot_mix_campaigns(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / 'campaign.json').write_text(json.dumps({'status': 'completed'}))
            (root / 'vwb_ag.json').write_text(json.dumps(completed()))
            with self.assertRaisesRegex(ValueError, 'Multiple summaries'):
                collect([root, root])
