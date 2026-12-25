"""Validation of timestamps and target values (architecture \xa711.2, \xa734.5).

Every check fails loudly. Nothing here reorders, resamples, deduplicates or imputes:
silently repairing a series would change what the model is allowed to see.
"""

from __future__ import annotations

from typing import Final, Literal, TypeAlias

import numpy as np
import numpy.typing as npt
import pandas as pd
from pandas.tseries.frequencies import to_offset

from autohybts.exceptions import (
    ConfigurationError,
    DataValidationError,
    UnsupportedCapabilityError,
)

__all__ = [
    "MISSING_POLICIES",
    "MissingPolicy",
    "canonical_frequency",
    "check_timestamps",
    "coerce_values",
    "epoch_ns",
    "resolve_frequency",
]

# Fold-local imputation arrives with preprocessing; until then missing values are rejected.
MissingPolicy: TypeAlias = Literal["reject"]
MISSING_POLICIES: Final[tuple[MissingPolicy, ...]] = ("reject",)


def canonical_frequency(frequency: str) -> str:
    """Return pandas' canonical alias for ``frequency`` or raise ``ConfigurationError``."""

    try:
        return str(to_offset(frequency).freqstr)
    except (TypeError, ValueError) as error:
        raise ConfigurationError(f"Invalid frequency: {frequency!r}.") from error


def epoch_ns(timestamps: pd.DatetimeIndex) -> npt.NDArray[np.int64]:
    """Nanoseconds since the epoch (UTC for tz-aware indexes), whatever the index unit."""

    naive = timestamps if timestamps.tz is None else timestamps.tz_convert("UTC").tz_localize(None)
    return naive.as_unit("ns").to_numpy(dtype="datetime64[ns]").view(np.int64)


def resolve_frequency(timestamps: pd.DatetimeIndex, frequency: str | None) -> str:
    """Declared frequency, else the index's own, else inferred; returned as canonical alias."""

    if frequency is not None:
        return canonical_frequency(frequency)
    if timestamps.freq is not None:
        return canonical_frequency(str(timestamps.freqstr))
    if len(timestamps) < 3:
        raise DataValidationError(
            "At least 3 observations are needed to infer the frequency; pass `frequency`."
        )
    inferred = pd.infer_freq(timestamps)
    if inferred is None:
        raise DataValidationError(
            "Could not infer a regular frequency. Pass `frequency` or fix "
            "gaps and irregularities in the dates."
        )
    return canonical_frequency(inferred)


def check_timestamps(timestamps: pd.DatetimeIndex, frequency: str) -> None:
    """Require non-empty, strictly increasing timestamps on a regular grid of ``frequency``."""

    if len(timestamps) == 0:
        raise DataValidationError("The series is empty.")
    if timestamps.hasnans:
        position = int(np.flatnonzero(timestamps.isna())[0])
        raise DataValidationError(f"Missing date (NaT) at position {position}.")

    stamps = epoch_ns(timestamps)
    steps = np.diff(stamps)
    if (steps == 0).any():
        position = int(np.flatnonzero(steps == 0)[0]) + 1
        raise DataValidationError(
            f"Duplicate date {timestamps[position]} (positions {position - 1} and {position}). "
            "Duplicates are neither aggregated nor dropped automatically."
        )
    if (steps < 0).any():
        position = int(np.flatnonzero(steps < 0)[0]) + 1
        raise DataValidationError(
            f"Dates out of order: {timestamps[position]} appears after "
            f"{timestamps[position - 1]} (position {position}). Sort the series first; "
            "AutoHybTS does not reorder data."
        )

    expected = pd.date_range(start=timestamps[0], periods=len(timestamps), freq=frequency)
    mismatch = np.flatnonzero(epoch_ns(expected) != stamps)
    if mismatch.size:
        position = int(mismatch[0])
        raise DataValidationError(
            f"The series is not regular at frequency {frequency!r}: expected {expected[position]}, "
            f"found {timestamps[position]} (position {position}). Gaps are not "
            "filled automatically."
        )


def coerce_values(values: object, *, expected_length: int, missing: str) -> npt.NDArray[np.float64]:
    """Return a read-only float64 copy of ``values``, enforcing the missing-value policy."""

    if missing not in MISSING_POLICIES:
        raise UnsupportedCapabilityError(
            f"Missing-value policy {missing!r} not implemented yet; use 'reject'."
        )
    if isinstance(values, pd.Series | pd.Index):
        values = values.to_numpy(dtype="float64", na_value=np.nan)
    try:
        array = np.array(values, dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise DataValidationError("Target values must be numeric.") from error
    if array.ndim != 1:
        raise DataValidationError(f"The target must be one-dimensional; got shape {array.shape}.")
    if array.size != expected_length:
        raise DataValidationError(
            f"{array.size} values for {expected_length} dates; the lengths must match."
        )
    invalid = ~np.isfinite(array)
    if invalid.any():
        position = int(np.flatnonzero(invalid)[0])
        raise DataValidationError(
            f"{int(invalid.sum())} missing or non-finite value(s); the first at position "
            f"{position}. With missing='reject', handle missing values before passing the series."
        )
    array.flags.writeable = False
    return array
