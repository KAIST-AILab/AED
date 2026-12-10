"""Integration regression for test-only loading with extra dataset-card splits."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from datasets import Dataset, Features, Image, Sequence, Value, load_dataset
from datasets.exceptions import ExpectedMoreSplitsError
from PIL import Image as PILImage

from repro.data import load_pinned_dataset


class DatasetLoadingTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.expected = Dataset.from_dict(
            {'image': [PILImage.new('RGB', (8, 12), 'red')],
             'text': ['Select the red control'], 'box': [[0.1, 0.2, 0.3, 0.4]]},
            features=Features({'image': Image(), 'text': Value('string'),
                               'box': Sequence(Value('float64'))}))
        self.file = self.root / 'test.parquet'
        self.expected.to_parquet(str(self.file))
        # RefExp stores Image typing in its dataset card, not in the Parquet
        # schema. Preserve that typing when bypassing the extra split entries.
        import pyarrow.parquet as pq
        table = pq.read_table(self.file).replace_schema_metadata(None)
        pq.write_table(table, self.file)
        (self.root / 'README.md').write_text('''---
dataset_info:
  features:
  - name: image
    dtype: image
  - name: text
    dtype: string
  - name: box
    sequence: float64
  splits:
  - name: train
    num_bytes: 1
    num_examples: 1
  - name: validation
    num_bytes: 1
    num_examples: 1
  - name: test
    num_bytes: 1
    num_examples: 1
---
''')
        self.spec = dict(repo=str(self.root), revision='pinned-commit', split='test',
                         data_files=['test.parquet'], rows=1)

    def call(self, loader=load_dataset, **overrides):
        return load_pinned_dataset(self.spec, loader, self.spec['repo'],
                                   **({'revision': 'pinned-commit', 'split': 'test'} | overrides))

    def test_real_split_error_is_fixed_without_changing_rows_or_image_features(self):
        with self.assertRaises(ExpectedMoreSplitsError):
            load_dataset(str(self.root), data_files={'test': ['test.parquet']}, split='test')
        with patch('huggingface_hub.hf_hub_download', return_value=str(self.file)) as download:
            data, method = self.call()
        download.assert_called_once_with(repo_id=str(self.root), repo_type='dataset',
                                         revision='pinned-commit', filename='test.parquet')
        self.assertEqual(method, 'pinned_parquet_split_metadata_fallback')
        self.assertEqual(data.features, self.expected.features)
        self.assertEqual(data[0]['image'].tobytes(), self.expected[0]['image'].tobytes())
        self.assertEqual(data[0]['text'], self.expected[0]['text'])
        self.assertEqual(data[0]['box'], self.expected[0]['box'])

    def test_row_count_still_checked_after_fallback(self):
        self.spec['rows'] = 2
        with patch('huggingface_hub.hf_hub_download', return_value=str(self.file)):
            with self.assertRaisesRegex(ValueError, 'Dataset size mismatch'):
                self.call()

    def test_wrong_revision_or_split_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'revision'):
            self.call(revision='other')
        with self.assertRaisesRegex(ValueError, 'split'):
            self.call(split='train')

    def test_other_loading_errors_are_not_hidden(self):
        def fail(*args, **kwargs):
            raise OSError('missing data')
        with self.assertRaisesRegex(OSError, 'missing data'):
            self.call(loader=fail)
