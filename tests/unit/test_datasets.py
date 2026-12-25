"""Dataset catalogue offline (D01\u2013D08, D10, D11): cache, integrity, providers, fixtures.

A stub opener serves fixture files by URL, so nothing touches the network.
"""

from __future__ import annotations

import io
import json
import subprocess
import sys
import tarfile
import urllib.error
from fractions import Fraction
from pathlib import Path

import pandas as pd
import pytest

from autohybts.datasets import catalog
from autohybts.datasets.cache import CacheManager, RemoteFile, safe_extract_member, sha256_of
from autohybts.datasets.providers import (
    M3Provider,
    M4Provider,
    RdatasetsProvider,
    m3_frames,
    regular_index,
)
from autohybts.exceptions import (
    ConfigurationError,
    DatasetIntegrityError,
    DatasetUnavailableError,
    DataValidationError,
)

FIXTURES = Path(__file__).parents[1] / "fixtures" / "datasets"
M4_BASE = "https://raw.githubusercontent.com/Mcompetitions/M4-methods/master/Dataset/"
RD = "https://vincentarelbundock.github.io/Rdatasets/"
ROUTES = {
    M4_BASE + "M4-info.csv": FIXTURES / "m4" / "M4-info.csv",
    M4_BASE + "Train/Daily-train.csv": FIXTURES / "m4" / "Daily-train.csv",
    M4_BASE + "Test/Daily-test.csv": FIXTURES / "m4" / "Daily-test.csv",
    RD + "datasets.csv": FIXTURES / "rdatasets" / "datasets.csv",
    RD + "csv/datasets/AirPassengers.csv": FIXTURES / "rdatasets" / "AirPassengers.csv",
    RD + "csv/datasets/iris.csv": FIXTURES / "rdatasets" / "iris.csv",
    RD + "csv/DAAG/ozone.csv": FIXTURES / "rdatasets" / "ozone.csv",
}


class StubOpener:
    """Serves fixture bytes by URL and counts calls; ``down`` simulates no network."""

    def __init__(self, routes: dict[str, Path | bytes], down: bool = False) -> None:
        self.routes = routes
        self.down = down
        self.calls: list[str] = []

    def __call__(self, url: str, timeout: float) -> io.BytesIO:
        self.calls.append(url)
        if self.down:
            raise urllib.error.URLError("network unreachable")
        source = self.routes[url]
        return io.BytesIO(source if isinstance(source, bytes) else source.read_bytes())


def cache(tmp_path: Path, **kwargs: object) -> tuple[CacheManager, StubOpener]:
    opener = StubOpener(dict(ROUTES), down=bool(kwargs.pop("down", False)))
    return CacheManager(tmp_path, opener=opener, retries=0, **kwargs), opener  # type: ignore[arg-type]


M4 = M4Provider(pinned={})
REMOTE = RemoteFile(M4_BASE + "M4-info.csv", "M4-info.csv")
DOMAINS = {"raw.githubusercontent.com"}


# ------------------------------------------------------------------ cache
def test_download_writes_a_manifest_and_offline_reads_the_cache(tmp_path: Path) -> None:
    manager, opener = cache(tmp_path)
    path = manager.fetch("m4", REMOTE, allowed_domains=DOMAINS, license="L", version="v")
    manifest = manager.read_manifest("m4", "M4-info.csv")
    assert manifest is not None
    # D07: origin, license, version and checksum travel with the file.
    assert manifest["url"] == REMOTE.url
    assert manifest["license"] == "L"
    assert manifest["version"] == "v"
    assert manifest["sha256"] == sha256_of(path)
    # D01: offline opens the cached file without the network.
    offline = CacheManager(tmp_path, offline=True, opener=StubOpener({}, down=True))
    assert offline.fetch("m4", REMOTE, allowed_domains=DOMAINS) == path
    assert opener.calls == [REMOTE.url]


def test_missing_data_offline_or_without_network_gives_a_readable_error(tmp_path: Path) -> None:
    offline, _ = cache(tmp_path, offline=True)
    with pytest.raises(DatasetUnavailableError, match="offline"):
        offline.fetch("m4", REMOTE, allowed_domains=DOMAINS)
    down, _ = cache(tmp_path, down=True)
    with pytest.raises(DatasetUnavailableError, match="Could not download"):
        down.fetch("m4", REMOTE, allowed_domains=DOMAINS)
    assert not (tmp_path / "m4" / "M4-info.csv").exists()


def test_changed_or_unexpected_content_is_refused(tmp_path: Path) -> None:
    manager, _ = cache(tmp_path)
    path = manager.fetch("m4", REMOTE, allowed_domains=DOMAINS)
    path.write_bytes(path.read_bytes() + b"tampered")
    # D03: a cached file that no longer matches its manifest.
    with pytest.raises(DatasetIntegrityError, match="changed after download"):
        manager.fetch("m4", REMOTE, allowed_domains=DOMAINS)
    # A pinned checksum that the download does not match leaves nothing behind.
    pinned = RemoteFile(REMOTE.url, "pinned.csv", sha256="0" * 64)
    with pytest.raises(DatasetIntegrityError, match="Checksum"):
        manager.fetch("m4", pinned, allowed_domains=DOMAINS)
    assert not (tmp_path / "m4" / "pinned.csv").exists()
    # A file without manifest is not trusted either.
    (tmp_path / "m4" / "orphan.csv").write_text("x")
    with pytest.raises(DatasetIntegrityError, match="without a manifest"):
        manager.fetch("m4", RemoteFile(REMOTE.url, "orphan.csv"), allowed_domains=DOMAINS)


def test_only_https_on_approved_domains_and_size_capped(tmp_path: Path) -> None:
    manager, _ = cache(tmp_path)
    # D11: unapproved URLs are refused before any request.
    with pytest.raises(DatasetIntegrityError, match="HTTPS"):
        manager.fetch(
            "m4",
            RemoteFile("http://raw.githubusercontent.com/x.csv", "x.csv"),
            allowed_domains=DOMAINS,
        )
    with pytest.raises(DatasetIntegrityError, match="is not approved"):
        manager.fetch(
            "m4", RemoteFile("https://evil.example.com/x.csv", "x.csv"), allowed_domains=DOMAINS
        )
    small = RemoteFile(REMOTE.url, "capped.csv", max_bytes=10)
    with pytest.raises(DatasetIntegrityError, match="bytes"):
        manager.fetch("m4", small, allowed_domains=DOMAINS)


def tar_with(tmp_path: Path, name: str, payload: bytes = b"data") -> Path:
    archive = tmp_path / "archive.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        info = tarfile.TarInfo(name)
        info.size = len(payload)
        tar.addfile(info, io.BytesIO(payload))
    return archive


def test_archives_cannot_escape_the_destination(tmp_path: Path) -> None:
    good = tar_with(tmp_path, "Mcomp/data/M3.rda")
    target = safe_extract_member(good, "Mcomp/data/M3.rda", tmp_path / "out")
    assert target.read_bytes() == b"data"
    # D11: a malicious member path is refused.
    evil = tar_with(tmp_path, "../../escape.txt")
    with pytest.raises(DatasetIntegrityError, match="nsafe"):
        safe_extract_member(evil, "../../escape.txt", tmp_path / "out")
    with pytest.raises(DatasetIntegrityError, match="is not in"):
        safe_extract_member(good, "missing.rda", tmp_path / "out")


@pytest.mark.parametrize(
    ("provider", "filename"),
    [
        ("m4", "../escape.csv"),
        ("m4", "sub/dir.csv"),
        ("m4", "sub\\dir.csv"),
        ("m4", "C:evil.csv"),
        ("m4", ".."),
        ("m4", ""),
        ("../m4", "ok.csv"),
        ("/abs", "ok.csv"),
    ],
)
def test_cache_names_cannot_leave_the_cache_folder(
    tmp_path: Path, provider: str, filename: str
) -> None:
    manager, opener = cache(tmp_path)
    with pytest.raises(DatasetIntegrityError, match="nsafe"):
        manager.fetch(provider, RemoteFile(REMOTE.url, filename), allowed_domains=DOMAINS)
    assert opener.calls == []


class Redirected(io.BytesIO):
    """A response whose final URL differs from the requested one (followed redirect)."""

    def __init__(self, payload: bytes, url: str) -> None:
        super().__init__(payload)
        self.url = url


def test_redirects_must_stay_on_approved_https_hosts(tmp_path: Path) -> None:
    def opener(url: str, timeout: float) -> Redirected:
        return Redirected(b"payload", "https://evil.example.com/x.csv")

    manager = CacheManager(tmp_path, opener=opener, retries=0)
    with pytest.raises(DatasetIntegrityError, match="is not approved"):
        manager.fetch("m4", REMOTE, allowed_domains=DOMAINS)
    assert not (tmp_path / "m4" / "M4-info.csv").exists()
    assert not (tmp_path / "m4" / "M4-info.csv.part").exists()
    # The real opener refuses a redirect that leaves HTTPS before requesting it.
    import urllib.request

    from autohybts.datasets.cache import _HttpsOnlyRedirects

    request = urllib.request.Request(REMOTE.url)
    with pytest.raises(DatasetIntegrityError, match="HTTPS"):
        _HttpsOnlyRedirects().redirect_request(
            request, None, 302, "Found", {}, "http://raw.githubusercontent.com/x.csv"
        )


def test_corrupt_manifest_is_an_integrity_error(tmp_path: Path) -> None:
    manager, _ = cache(tmp_path)
    manager.fetch("m4", REMOTE, allowed_domains=DOMAINS)
    manager.manifest_path("m4", "M4-info.csv").write_text("{not json", encoding="utf-8")
    with pytest.raises(DatasetIntegrityError, match="Unreadable manifest"):
        manager.fetch("m4", REMOTE, allowed_domains=DOMAINS)
    manager.manifest_path("m4", "M4-info.csv").write_text("[1, 2]", encoding="utf-8")
    with pytest.raises(DatasetIntegrityError, match="Invalid manifest"):
        manager.fetch("m4", REMOTE, allowed_domains=DOMAINS)


def test_archive_members_are_size_capped(tmp_path: Path) -> None:
    archive = tar_with(tmp_path, "Mcomp/data/M3.rda", b"x" * 100)
    with pytest.raises(DatasetIntegrityError, match="above the limit"):
        safe_extract_member(archive, "Mcomp/data/M3.rda", tmp_path / "out", max_bytes=10)
    assert not (tmp_path / "out" / "Mcomp").exists()


def test_rdatasets_refuses_path_like_names_before_the_network(tmp_path: Path) -> None:
    manager, opener = cache(tmp_path)
    for package, name in (("../..", "x"), ("datasets", "../../evil"), ("a/b", "c")):
        with pytest.raises(DatasetIntegrityError, match="nsafe"):
            RdatasetsProvider().raw(manager, package, name)
    assert opener.calls == []


def test_rdatasets_finds_items_listed_inside_a_group(tmp_path: Path) -> None:
    # The index lists grouped items as "fdeaths (UKLungDeaths)".
    index = (FIXTURES / "rdatasets" / "datasets.csv").read_bytes() + (
        b'"datasets","fdeaths (UKLungDeaths)","Female deaths (fixture)",2,3,0,0,0,0,3,'
        b'"'
        + RD.encode()
        + b'csv/datasets/fdeaths.csv","'
        + RD.encode()
        + b'doc/datasets/fdeaths.html"\n'
    )
    manager, opener = cache(tmp_path)
    opener.routes[RD + "datasets.csv"] = index
    opener.routes[RD + "csv/datasets/fdeaths.csv"] = (
        b"rownames,time,value\n1,1974,901\n2,1974.08,689\n"
    )
    raw, url = RdatasetsProvider().raw(manager, "datasets", "fdeaths")
    assert raw["value"].tolist() == [901, 689]
    assert url.endswith("csv/datasets/fdeaths.csv")
    with pytest.raises(ConfigurationError, match="UKLungDeaths"):
        RdatasetsProvider().raw(manager, "datasets", "UKLungDeaths")


def test_import_never_downloads() -> None:
    # D10: importing the package and the catalogue opens no URL.
    code = (
        "import urllib.request\n"
        "def boom(*a, **k): raise SystemExit('network used on import')\n"
        "urllib.request.urlopen = boom\n"
        "import autohybts, autohybts.datasets\n"
        "print('ok')\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "ok"


# ------------------------------------------------------------------ M4
def test_m4_keeps_the_official_split_and_metadata(tmp_path: Path) -> None:
    manager, _ = cache(tmp_path)
    listing = M4.list(manager, "daily")
    assert listing["series_id"].tolist() == ["D1", "D2"]
    series = M4.load(manager, "daily", series_id="D1")
    # D04, D05, D08: official split, horizon and frequency from M4-info, fixture values.
    assert series.train.tolist() == [10, 11, 12, 13, 14, 15]
    assert series.test.tolist() == [16, 17, 18]
    assert series.descriptor.horizon == 3
    assert series.descriptor.split_kind == "official"
    assert series.train.index[0] == pd.Timestamp("1994-01-03")
    assert series.test.index[0] == series.train.index[-1] + pd.Timedelta(days=1)
    assert series.descriptor.extra["index_source"] == "source"
    assert series.full().tolist()[-3:] == [16, 17, 18]
    whole = M4.load(manager, "daily")
    assert whole.series_ids == ("D1", "D2")
    # Padding cells are dropped and a bad starting date gets a synthetic calendar.
    d2 = whole.series("D2")
    assert d2.train.tolist() == [20, 21, 22, 23]
    assert d2.descriptor.extra["index_source"] == "synthetic"
    panel = whole.panel()
    assert len(panel["D1"]) == 9
    with pytest.raises(ConfigurationError):
        M4.load(manager, "daily", series_id="D9")
    with pytest.raises(ConfigurationError):
        M4.load(manager, "secondly")


def test_benchmark_series_seals_the_official_test_in_an_experiment(tmp_path: Path) -> None:
    from autohybts import AutoHybridExperiment

    manager, _ = cache(tmp_path)
    series = M4.load(manager, "daily", series_id="D1")
    values = pd.Series(range(200), index=pd.date_range("2020-01-01", periods=200), dtype=float)
    stub = type(series)(values.iloc[:190], values.iloc[190:], series.descriptor)
    exp = AutoHybridExperiment(fh=10, test_size=len(stub.test), fold=1).fit(stub.full())
    assert exp.history_.end == stub.train.index[-1]


# ------------------------------------------------------------------ M3
def m3_records() -> dict[str, dict[str, object]]:
    monthly = pd.Series(
        [1.0, 2.0, 3.0], index=[Fraction(1990), Fraction(23881, 12), Fraction(11941, 6)]
    )
    return {
        "N1": {
            "sn": ["N1"],
            "period": ["MONTHLY"],
            "type": ["MICRO"],
            "h": [2.0],
            "x": monthly,
            "xx": pd.Series([4.0, 5.0]),
            "description": ["d"],
        },
        "N2": {
            "sn": ["N2"],
            "period": ["YEARLY"],
            "type": ["MACRO"],
            "h": [1.0],
            "x": pd.Series([1.0, 2.0], index=[1975, 1976]),
            "xx": pd.Series([3.0]),
        },
        "N3": {
            "sn": ["N3"],
            "period": ["OTHER"],
            "type": ["OTHER"],
            "h": [1.0],
            "x": pd.Series([5.0, 6.0], index=[1, 2]),
            "xx": pd.Series([7.0]),
        },
        "N4": {
            "sn": ["N4"],
            "period": ["QUARTERLY"],
            "type": ["MICRO"],
            "h": [1.0],
            "x": pd.Series([1.0, 2.0], index=[Fraction(1, 1), Fraction(5, 4)]),
            "xx": pd.Series([3.0]),
        },
    }


def test_m3_records_become_official_splits_with_calendars() -> None:
    train, test, info = m3_frames(m3_records())
    n1 = train[train["series_id"] == "N1"]
    assert n1["timestamp"].tolist() == [pd.Timestamp(f"1990-0{m}-01") for m in (1, 2, 3)]
    assert test[test["series_id"] == "N1"]["timestamp"].iloc[0] == pd.Timestamp("1990-04-01")
    sources = dict(zip(info["series_id"], info["index_source"], strict=True))
    # OTHER has no calendar; a quarterly series starting in year 1 is out of range.
    assert sources == {"N1": "source", "N2": "source", "N3": "synthetic", "N4": "synthetic"}
    assert info.set_index("series_id").loc["N1", "horizon"] == 2


def test_m3_provider_reads_the_archive_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    archive = tar_with(tmp_path, "Mcomp/data/M3.rda").read_bytes()
    url = "https://cran.r-project.org/src/contrib/Mcomp_2.8.tar.gz"
    opener = StubOpener({url: archive})
    manager = CacheManager(tmp_path / "cache", opener=opener, retries=0)
    reads: list[Path] = []
    monkeypatch.setattr(
        "autohybts.datasets.providers._read_rda", lambda path: reads.append(path) or m3_records()
    )
    provider = M3Provider(sha256=None)
    series = provider.load(manager, "monthly", series_id="N1")
    assert series.test.tolist() == [4.0, 5.0]
    assert provider.list(manager, "yearly")["series_id"].tolist() == ["N2"]
    assert len(reads) == 1  # parsed once, then served from the cached CSVs
    # A parsed CSV edited in the cache is rebuilt from the verified archive, never read.
    test_csv = tmp_path / "cache" / "m3" / "parsed" / "test.csv"
    test_csv.write_text(test_csv.read_text(encoding="utf-8").replace("4.0", "999.0"))
    assert provider.load(manager, "monthly", series_id="N1").test.tolist() == [4.0, 5.0]
    assert len(reads) == 2


# ------------------------------------------------------------------ Rdatasets
def test_rdatasets_needs_explicit_time_target_and_frequency(tmp_path: Path) -> None:
    manager, _ = cache(tmp_path)
    provider = RdatasetsProvider()
    assert provider.list(manager, "passenger")["Item"].tolist() == ["AirPassengers"]
    # D06: no inference of time or target.
    with pytest.raises(ConfigurationError, match="time_col"):
        provider.load(manager, package="datasets", name="AirPassengers")
    with pytest.raises(ConfigurationError, match="do not exist"):
        provider.load(
            manager,
            package="datasets",
            name="iris",
            target="Sepal.Length",
            time_col="time",
            frequency="D",
        )
    with pytest.raises(ConfigurationError, match="decimal years"):
        provider.load(
            manager,
            package="datasets",
            name="AirPassengers",
            target="value",
            time_col="time",
            frequency="D",
        )
    with pytest.raises(DataValidationError, match="regular"):
        provider.load(
            manager,
            package="datasets",
            name="AirPassengers",
            target="value",
            time_col="time",
            frequency="QS",
        )
    series = provider.load(
        manager,
        package="datasets",
        name="AirPassengers",
        target="value",
        time_col="time",
        frequency="MS",
    )
    assert series.train.index[1] == pd.Timestamp("1949-02-01")
    assert series.train.tolist()[:2] == [112.0, 118.0]
    assert series.descriptor.license is not None
    with pytest.raises(ConfigurationError, match="is not in the Rdatasets index"):
        provider.raw(manager, "datasets", "nope")


# ------------------------------------------------------------------ catalogue API
def test_catalogue_functions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    manager, _ = cache(tmp_path)
    monkeypatch.setitem(catalog.PROVIDERS, "m4", M4)
    providers = catalog.list_datasets()
    assert set(providers["provider"]) == {"synthetic", "m5", "m4", "m3", "rdatasets"}
    assert len(catalog.list_datasets("m4", subset="daily", cache=manager)) == 2
    descriptor = catalog.describe_dataset("m4", "daily", cache=manager)
    assert descriptor.horizon == 3
    assert descriptor.extra["n_series"] == 2
    loaded = catalog.load_benchmark("m4", "daily", series_id="D1", cache=manager)
    assert loaded.test.tolist() == [16, 17, 18]  # type: ignore[union-attr]
    raw = catalog.raw_dataset("rdatasets", package="datasets", name="iris", cache=manager)
    assert list(raw.columns) == ["rownames", "Sepal.Length", "Species"]
    with pytest.raises(ConfigurationError, match="Unknown benchmark"):
        catalog.load_benchmark("m6", "daily", cache=manager)
    with pytest.raises(ConfigurationError, match="Unknown provider"):
        catalog.list_datasets("kaggle", cache=manager)
    with pytest.raises(ConfigurationError, match="search"):
        catalog.list_datasets("m4", search="x", cache=manager)


def test_get_data_names_benchmarks_and_rejects_unknown(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from autohybts.datasets import get_data

    manager, _ = cache(tmp_path)
    monkeypatch.setitem(catalog.PROVIDERS, "m4", M4)
    full = get_data("m4:D1", cache=manager)
    assert len(full) == 9
    with pytest.raises(ConfigurationError, match="m4:<id>"):
        get_data("airline")


def test_get_data_short_names_load_rdatasets_series(tmp_path: Path) -> None:
    from autohybts.datasets import NAMED_SERIES, get_data

    manager, opener = cache(tmp_path)
    ozone = get_data("Ozone", cache=manager)  # case is ignored
    assert ozone.tolist() == [300.0, 310.0, 305.0, 290.0]
    assert ozone.index[0] == pd.Timestamp("1956-01-01")
    assert ozone.index.freq is not None
    assert get_data("air_passengers", cache=manager).tolist()[:2] == [112.0, 118.0]
    assert all(name == name.lower() for name in NAMED_SERIES)
    calls = len(opener.calls)
    get_data("ozone", cache=manager)
    assert len(opener.calls) == calls  # second read comes from the cache


# ------------------------------------------------------------------ calendars
def test_regular_index_falls_back_to_a_synthetic_calendar() -> None:
    index, source = regular_index("monthly", pd.Timestamp("1990-01-01"), 3)
    assert source == "source"
    assert index[-1] == pd.Timestamp("1990-03-01")
    _, source = regular_index("yearly", pd.Timestamp("2250-01-01"), 30)
    assert source == "synthetic"
    _, source = regular_index("daily", None, 5)
    assert source == "synthetic"
    hourly, _ = regular_index("hourly", pd.Timestamp("2015-07-01 12:00"), 3)
    assert hourly[1] - hourly[0] == pd.Timedelta(hours=1)
    with pytest.raises(DataValidationError):
        regular_index("yearly", None, 900)
    with pytest.raises(ConfigurationError):
        regular_index("fortnightly", None, 3)


@pytest.mark.network
def test_real_m4_series_downloads_and_loads(tmp_path: Path) -> None:
    from autohybts.datasets import load_benchmark

    series = load_benchmark("m4", "daily", series_id="D1", cache_dir=tmp_path)
    assert len(series.test) == 14  # type: ignore[union-attr]
    manifest = json.loads((tmp_path / "m4" / "Daily-test.csv.manifest.json").read_text())
    assert manifest["pinned"] is True


def test_m5_is_declared_unsupported_without_official_wrmsse() -> None:
    # D09: no partial M5 presented as the official benchmark.
    from autohybts.exceptions import UnsupportedCapabilityError

    for call in (
        lambda: catalog.load_benchmark("m5", "bottom"),
        lambda: catalog.list_datasets("m5"),
        lambda: catalog.load_dataset("m5"),
    ):
        with pytest.raises(UnsupportedCapabilityError, match="WRMSSE"):
            call()
    listed = catalog.list_datasets().set_index("provider")
    assert "WRMSSE" in listed.loc["m5", "kind"]


def test_m4_training_only_does_not_fetch_official_test(tmp_path):
    manager, opener = cache(tmp_path)
    series = M4.load(manager, "daily", series_id="D1", with_test=False)
    assert series.test is None
    assert series.descriptor.split_kind == "none"
    assert all("Test/" not in url for url in opener.calls)
    assert not manager.path("m4", "Daily-test.csv").exists()


def test_development_pilot_uses_only_official_train(tmp_path, monkeypatch):
    from autohybts.benchmarks import ablation

    manager, opener = cache(tmp_path)
    monkeypatch.setattr(ablation, "M4Provider", lambda: M4)
    monkeypatch.setattr(ablation, "CacheManager", lambda: manager)
    config = ablation._study_config(
        {
            "dataset": "m4-daily",
            "series_ids": ["D1"],
            "development_only": True,
            "development_tail": 40,
        }
    )
    cases = ablation._configured_cases(config)
    case = cases[0]
    assert case.horizon == case.test_size == int(M4.info(manager).loc["D1", "horizon"])
    assert len(case.values) <= 40
    assert case.source["official_test_accessed"] is False
    assert case.source["evaluation_partition"] == "development_tail"
    assert case.source["data_audit"]["status"] in {"READY", "READY_WITH_WARNINGS"}
    assert all("Test/" not in url for url in opener.calls)


@pytest.mark.parametrize("bad", ["nonfinite", "duplicate", "unordered", "gap"])
def test_development_audit_blocks_invalid_temporal_data(bad):
    from autohybts.benchmarks.ablation import _development_audit
    from autohybts.exceptions import DataValidationError

    data = pd.Series(range(20), index=pd.date_range("2020-01-01", periods=20))
    if bad == "nonfinite":
        data = data.astype(float)
        data.iloc[0] = float("inf")
    elif bad == "duplicate":
        data.index = data.index[:-1].append(data.index[-2:-1])
    elif bad == "unordered":
        data = data.iloc[::-1]
    else:
        data = data.drop(data.index[5])
    with pytest.raises(DataValidationError, match="audit blocked"):
        _development_audit(data)


# ------------------------------------------------------------ weekly GBP/USD (Zhang, 2003)
def _h10_daily(rate: float = 0.5) -> bytes:
    """Made-up H.10 rows: every weekday of 1979-12-17 to 1994-01-14, one other country."""

    days = pd.bdate_range("1979-12-17", "1994-01-14")
    rows = ["Date,Country,Exchange rate"]
    for i, day in enumerate(days):
        rows.append(f"{day:%Y-%m-%d},United Kingdom,{rate + (i % 7) / 1000:.4f}")
        rows.append(f"{day:%Y-%m-%d},Canada,1.2000")
    return ("\n".join(rows) + "\n").encode()


def _h10_cache(tmp_path: Path, payload: bytes) -> tuple[CacheManager, StubOpener]:
    from autohybts.datasets.exchange import H10_DAILY_URL

    opener = StubOpener({H10_DAILY_URL: payload})
    return CacheManager(tmp_path, opener=opener, retries=0), opener  # type: ignore[arg-type]


def test_gbp_usd_weekly_refuses_a_history_that_differs_from_the_pinned_series(
    tmp_path: Path,
) -> None:
    from autohybts.datasets.exchange import load_gbp_usd_weekly

    manager, _ = _h10_cache(tmp_path, _h10_daily())
    with pytest.raises(DatasetIntegrityError, match="pinned"):
        load_gbp_usd_weekly(cache=manager)


def test_gbp_usd_weekly_keeps_the_wednesday_rate_in_dollars_per_pound(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import hashlib

    from autohybts.datasets import exchange

    manager, opener = _h10_cache(tmp_path, _h10_daily())
    with pytest.raises(DatasetIntegrityError) as caught:
        exchange.load_gbp_usd_weekly(cache=manager)
    digest = str(caught.value).split("SHA-256 ")[1].split(",")[0]
    monkeypatch.setattr(exchange, "GBP_USD_WEEKLY_SHA256", digest)
    series = exchange.load_gbp_usd_weekly(cache=manager)
    assert len(series) == 731
    assert series.index[0] == pd.Timestamp("1980-01-02")
    assert series.index[-1] == pd.Timestamp("1993-12-29")
    assert (series.index.dayofweek == 2).all()
    # Inverted: pounds per dollar around 0.5 give dollars per pound around 2.
    assert series.between(1.9, 2.0).all()
    assert opener.calls == [exchange.H10_DAILY_URL]  # second call read the cache
    manifest = json.loads((tmp_path / "h10" / "daily.csv.manifest.json").read_text())
    assert manifest["sha256"] != hashlib.sha256(b"").hexdigest()


def test_get_data_routes_gbp_usd_weekly(monkeypatch: pytest.MonkeyPatch) -> None:
    from autohybts import datasets
    from autohybts.datasets import exchange

    seen: dict[str, object] = {}

    def fake(**kwargs: object) -> pd.Series:
        seen.update(kwargs)
        return pd.Series([1.0])

    monkeypatch.setattr(exchange, "load_gbp_usd_weekly", fake)
    datasets.get_data("GBP_USD_weekly", offline=True)
    assert seen == {"offline": True}


@pytest.mark.network
def test_real_gbp_usd_weekly_matches_the_pinned_series(tmp_path: Path) -> None:
    from autohybts.datasets.exchange import load_gbp_usd_weekly

    series = load_gbp_usd_weekly(cache_dir=tmp_path)
    assert len(series) == 731
    assert series.index.freqstr is None or series.index.freqstr.startswith("W")


# ------------------------------------------------------- local Rdatasets folder (offline)
@pytest.mark.parametrize(
    "layout", ["datasets/AirPassengers.csv", "datasets__AirPassengers.csv", "AirPassengers.csv"]
)
def test_rdatasets_reads_a_local_folder_without_the_network(tmp_path: Path, layout: str) -> None:
    folder = tmp_path / "rd"
    target = folder / layout
    target.parent.mkdir(parents=True)
    target.write_bytes((FIXTURES / "rdatasets" / "AirPassengers.csv").read_bytes())
    opener = StubOpener({}, down=True)
    manager = CacheManager(tmp_path / "cache", opener=opener, retries=0, rdatasets_dir=folder)  # type: ignore[arg-type]
    loaded = catalog.load_dataset(
        "rdatasets",
        package="datasets",
        name="AirPassengers",
        target="value",
        time_col="time",
        frequency="MS",
        cache=manager,
    )
    assert len(loaded.full()) > 0  # type: ignore[union-attr]
    assert opener.calls == []
    assert loaded.descriptor.source_url == "local:" + target.name  # type: ignore[union-attr]
    manifest = json.loads(
        (tmp_path / "cache" / "rdatasets" / "datasets__AirPassengers.csv.manifest.json").read_text()
    )
    assert manifest["local"] is True
    assert manifest["sha256"] == sha256_of(target)
    assert str(folder) not in json.dumps(manifest)  # no local folder in the manifest


def test_local_rdatasets_copy_is_checked_like_a_download(tmp_path: Path) -> None:
    folder = tmp_path / "rd"
    folder.mkdir()
    (folder / "AirPassengers.csv").write_bytes(
        (FIXTURES / "rdatasets" / "AirPassengers.csv").read_bytes()
    )
    manager = CacheManager(
        tmp_path / "cache", opener=StubOpener({}, down=True), rdatasets_dir=folder
    )  # type: ignore[arg-type]
    RdatasetsProvider().raw(manager, "datasets", "AirPassengers")
    cached = tmp_path / "cache" / "rdatasets" / "datasets__AirPassengers.csv"
    cached.write_text("time,value\n1949,1\n", encoding="utf-8")
    with pytest.raises(DatasetIntegrityError):
        RdatasetsProvider().raw(manager, "datasets", "AirPassengers")


def test_rdatasets_dir_comes_from_the_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("AUTOHYBTS_RDATASETS_DIR", str(tmp_path))
    assert CacheManager(tmp_path / "cache").rdatasets_dir == tmp_path
    monkeypatch.delenv("AUTOHYBTS_RDATASETS_DIR")
    assert CacheManager(tmp_path / "cache").rdatasets_dir is None
