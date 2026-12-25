"""Readable data quality report of the development history (\xa734.5).

Missing values, duplicates and irregular timestamps are already refused when a
``SeriesFrame`` is built, so the profile reports what is left to look at: extent,
level, spread, flat stretches and extreme values.
"""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

from autohybts.data.schema import SeriesFrame

__all__ = ["profile_series"]


def profile_series(frame: SeriesFrame) -> pd.DataFrame:
    """One-column table (``value``) indexed by indicator name."""

    values = frame.values
    median = float(np.median(values))
    mad = float(np.median(np.abs(values - median))) * 1.4826
    robust_z = np.abs(values - median) / mad if mad > 0 else np.zeros_like(values)
    rows = {
        "series": frame.series_id,
        "start": frame.start,
        "end": frame.end,
        "observations": len(frame),
        "frequency": frame.frequency,
        "missing": 0,
        "duplicate dates": 0,
        "mean": float(np.mean(values)),
        "std": float(np.std(values)),
        "min": float(np.min(values)),
        "max": float(np.max(values)),
        "constant": bool(np.all(values == values[0])),
        "longest constant run": _longest_flat_run(values),
        "extremes (|robust z| > 4)": int(np.sum(robust_z > 4)),
    }
    return pd.DataFrame({"value": pd.Series(rows, dtype=object)})


def _longest_flat_run(values: np.ndarray) -> int:
    longest = current = 1
    for previous, value in itertools.pairwise(values):
        current = current + 1 if value == previous else 1
        longest = max(longest, current)
    return longest
