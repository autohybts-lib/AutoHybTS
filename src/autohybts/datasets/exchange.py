"""Weekly pound/dollar exchange rate of Zhang (2003), rebuilt from the Federal Reserve H.10.

Zhang (2003) used 731 weekly observations of the British pound against the US dollar,
1980 to 1993, without naming the source. The series is rebuilt from the public mirror
of the H.10 release: the daily rows of the United Kingdom (pounds per dollar, four
decimals) are inverted to dollars per pound and the Wednesday rate of each week is kept
(``resample("W-WED").last()``).

The mirror is a living file (new days are appended), so its bytes are not pinned; the
manifest of the cache records the checksum of the copy downloaded. What is pinned is the
derived series: its canonical CSV (columns ``date`` and ``usd_per_gbp``, six decimals)
must have the SHA-256 below, so any change of the history in the mirror is refused.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Final

import pandas as pd

from autohybts.datasets.cache import CacheManager, RemoteFile
from autohybts.exceptions import DatasetIntegrityError

__all__ = ["GBP_USD_WEEKLY_SHA256", "H10_DAILY_URL", "load_gbp_usd_weekly"]

H10_DAILY_URL: Final = (
    "https://raw.githubusercontent.com/datasets/exchange-rates/main/data/daily.csv"
)
GBP_USD_WEEKLY_SHA256: Final = "9994759f94ca7eb60f1341c00c3036f710e56550f3c5756e8ba8bfecb4623f68"
_PROVIDER: Final = "h10"
_DOMAINS: Final = frozenset({"raw.githubusercontent.com"})
_LICENSE: Final = "Public domain (Federal Reserve H.10), mirror under ODC-PDDL"
_WEEKS: Final = 731


def load_gbp_usd_weekly(
    *,
    offline: bool = False,
    cache_dir: str | Path | None = None,
    cache: CacheManager | None = None,
    refresh: bool = False,
) -> pd.Series:
    """US dollars per pound, Wednesday rate of each week, 1980-01-02 to 1993-12-29.

    731 points on a ``W-WED`` index, in levels. The base-10 logarithm that reproduces
    Zhang's random-walk errors is applied by the example, not here:
    ``np.log10(get_data("gbp_usd_weekly"))``.
    """

    manager = cache if cache is not None else CacheManager(cache_dir, offline=offline)
    path = manager.fetch(
        _PROVIDER,
        RemoteFile(H10_DAILY_URL, "daily.csv"),
        allowed_domains=_DOMAINS,
        license=_LICENSE,
        version="H.10 daily (mirror datasets/exchange-rates)",
        refresh=refresh,
    )
    daily = pd.read_csv(path, parse_dates=["Date"])
    uk = daily[daily["Country"] == "United Kingdom"].dropna().set_index("Date")
    rate = 1.0 / uk["Exchange rate"].astype(float)
    weekly = rate.loc["1979-12-20":"1994-01-10"].resample("W-WED").last()
    weekly = weekly.loc["1980-01-01":"1993-12-31"].round(6)
    dates = pd.DatetimeIndex(weekly.index)
    canonical = pd.DataFrame(
        {"date": dates.strftime("%Y-%m-%d"), "usd_per_gbp": weekly.to_numpy()}
    ).to_csv(index=False, lineterminator="\n")
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    if len(weekly) != _WEEKS or weekly.isna().any() or digest != GBP_USD_WEEKLY_SHA256:
        raise DatasetIntegrityError(
            f"The weekly GBP/USD series rebuilt from {H10_DAILY_URL} does not match the "
            f"pinned one ({len(weekly)} weeks, SHA-256 {digest}, expected {_WEEKS} weeks "
            f"and {GBP_USD_WEEKLY_SHA256}). The mirror's history changed."
        )
    return pd.Series(weekly.to_numpy(dtype=float), index=dates, name="usd_per_gbp")
