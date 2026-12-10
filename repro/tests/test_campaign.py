"""Coordinator recovery must not duplicate completed or running model jobs."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from repro import campaign


class CampaignResumeTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.output = self.root / '.repro/jobs/campaign/results'
        self.output.mkdir(parents=True)
        jobs = []
        for i in range(3):
            folder = self.root / f'.repro/jobs/run{i}'
            (folder / 'results').mkdir(parents=True)
            (folder / 'image.json').write_text(json.dumps([{'Id': 'sha256:model'}]))
            (folder / 'emulator-image.json').write_text(json.dumps([{'Id': 'sha256:device'}]))
            jobs.append(dict(session=f'run{i}', mode='android-world', arguments=[],
                             results=str(folder / 'results')))
        self.record = dict(status='failed', error='Coordinator interrupted', repetitions=3,
                           image='sha256:model', benchmarks=['android-world'], jobs=jobs, summaries={})
        self.save()

    def save(self):
        (self.output / 'campaign.json').write_text(json.dumps(self.record))

    def test_resume_adopts_all_recorded_jobs_without_launching_more(self):
        def inspect(args, **kwargs):
            self.assertEqual(args[:3], ['docker', 'image', 'inspect'])
            return args[3] + '\n'
        with mock.patch.object(campaign, 'ROOT', self.root), mock.patch.dict(os.environ, TMUX='test'), \
             mock.patch('sys.argv', ['campaign', '--resume', '--output', str(self.output)]), \
             mock.patch.object(campaign.subprocess, 'check_output', side_effect=inspect), \
             mock.patch.object(campaign, 'wait_session') as wait, \
             mock.patch.object(campaign, 'summarize_android_world', return_value={'completed_runs': 3}) as summarize:
            campaign.main()
        self.assertEqual([call.args[0] for call in wait.call_args_list], ['run0', 'run1', 'run2'])
        self.assertEqual(len(summarize.call_args.args[0]), 3)
        updated = json.loads((self.output / 'campaign.json').read_text())
        self.assertEqual(updated['status'], 'completed')
        self.assertEqual(updated['jobs'], self.record['jobs'])
        self.assertEqual(updated['emulator_image'], 'sha256:device')
        self.assertEqual(updated['coordinator_restarts'][0]['previous_error'], 'Coordinator interrupted')

    def test_resume_rejects_different_images_and_duplicate_jobs(self):
        with mock.patch.object(campaign, 'ROOT', self.root):
            p = self.root / '.repro/jobs/run1/image.json'
            p.write_text(json.dumps([{'Id': 'sha256:different'}]))
            with self.assertRaisesRegex(ValueError, 'different evaluation image'):
                campaign.resume_state(self.output)
            p.write_text(json.dumps([{'Id': 'sha256:model'}]))
            self.record['jobs'][1] = self.record['jobs'][0]
            self.save()
            with self.assertRaisesRegex(ValueError, 'duplicate recorded job'):
                campaign.resume_state(self.output)

    def test_completed_campaign_cannot_be_restarted(self):
        self.record['status'] = 'completed'
        self.save()
        with self.assertRaisesRegex(ValueError, 'already complete'):
            campaign.resume_state(self.output)
