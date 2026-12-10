"""Load only pinned evaluation files, including repositories with extra split metadata."""
from __future__ import annotations


def load_pinned_dataset(spec, original_load, path, *positional, **kwargs):
    if path != spec['repo'] or kwargs.get('revision') != spec['revision']:
        raise ValueError('Evaluator requested an unexpected dataset or revision')
    if kwargs.get('split') != spec['split']:
        raise ValueError('Evaluator requested an unexpected dataset split')
    from datasets.exceptions import ExpectedMoreSplitsError
    kwargs['data_files'] = {spec['split']: spec['data_files']}
    method = 'repository_test_files'
    try:
        data = original_load(path, *positional, **kwargs)
    except ExpectedMoreSplitsError:
        # Some dataset cards describe train/validation even when data_files
        # selects only test. Load the SAME immutable Parquet files directly;
        # do not download unused splits or disable dataset verification.
        from huggingface_hub import hf_hub_download
        from datasets import load_dataset_builder
        builder_kwargs = {key: value for key, value in kwargs.items() if key != 'split'}
        features = load_dataset_builder(path, *positional, **builder_kwargs).info.features
        files = [hf_hub_download(repo_id=spec['repo'], repo_type='dataset',
                                 revision=spec['revision'], filename=name)
                 for name in spec['data_files']]
        data = original_load('parquet', data_files={spec['split']: files},
                             split=spec['split'], cache_dir=kwargs.get('cache_dir'),
                             features=features)
        method = 'pinned_parquet_split_metadata_fallback'
    if len(data) != spec['rows']:
        raise ValueError(f"Dataset size mismatch: expected {spec['rows']}, got {len(data)}")
    return data, method
