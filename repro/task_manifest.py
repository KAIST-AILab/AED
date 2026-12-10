"""Stable task-fixture records for comparing independent benchmark repeats."""
from __future__ import annotations

import dataclasses
import datetime
import hashlib
from pathlib import Path

import numpy as np
from PIL import Image


def parameter_json(value):
    """Record fixture content; object addresses are never task identities."""
    if isinstance(value, Image.Image):
        return {'fixture_type': 'image', 'mode': value.mode, 'size': list(value.size),
                'pixels_sha256': hashlib.sha256(value.tobytes()).hexdigest()}
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {'fixture_type': type(value).__qualname__, 'fields': dataclasses.asdict(value)}
    if isinstance(value, (datetime.datetime, datetime.date, datetime.time)):
        return value.isoformat()
    if isinstance(value, datetime.timedelta):
        return {'fixture_type': 'timedelta', 'seconds': value.total_seconds()}
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return {'fixture_type': 'ndarray', 'dtype': str(value.dtype),
                'shape': list(value.shape),
                'data_sha256': hashlib.sha256(value.tobytes()).hexdigest()}
    raise TypeError(f'Unsupported task fixture type: {type(value).__qualname__}')
