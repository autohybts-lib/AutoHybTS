"""AutoHybTS on the three series of Zhang (2003), under Zhang's protocol.

Each series is split as in Zhang (2003, Table 1): the models are fitted on the training
block and forecast the test block one step ahead with frozen parameters (variant B).
Accuracy is MSE and MAE (Zhang's MAD) on the test block.

Run: python zhang.py SERIES OUTDIR   (SERIES: sunspot, lynx or exchange)
"""
import json
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd

from autohybts import AutoHybridExperiment

warnings.filterwarnings("ignore")

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
SEEDS = range(10)

# Zhang (2003): training/test sizes, ARIMA order and ANN architecture (inputs x hidden)
CONFIG = {
    "sunspot": {"test": 67, "base": "arima", "params": {"order": (9, 0, 0)}, "lags": 4,
                "hidden": 4},
    "lynx": {"test": 14, "base": "arima", "params": {"order": (12, 0, 0)}, "lags": 7,
             "hidden": 5},
    # Zhang's ARIMA for the exchange rate is a random walk; ARIMA(0,1,0) adds an estimated
    # drift, and persistence (the driftless random walk) is reported next to it
    "exchange": {"test": 52, "base": "arima", "params": {"order": (0, 1, 0)}, "lags": 7,
                 "hidden": 6},
}


H10_DAILY = "https://raw.githubusercontent.com/datasets/exchange-rates/main/data/daily.csv"


def build_exchange(path: str = f"{DATA}/exchange_gbp_usd_1980_1993.csv") -> None:
    """Weekly pound/dollar rate of Zhang (2003), rebuilt from the Federal Reserve H.10 data.

    The public mirror stores pounds per dollar rounded to four decimals; the series is
    inverted to dollars per pound, and the Wednesday rate of each week from 1980 to 1993
    (731 weeks) is kept. Zhang does not name his source; among the weekdays and the weekly
    mean, Wednesday rates on a base-10 log scale give the random-walk errors closest to his.
    """
    d = pd.read_csv(H10_DAILY, parse_dates=["Date"])
    uk = d[d.Country == "United Kingdom"].dropna().set_index("Date")["Exchange rate"]
    w = (1 / uk).loc["1979-12-20":"1994-01-10"].resample("W-WED").last()
    w = w.loc["1980-01-01":"1993-12-31"]
    assert len(w) == 731 and not w.isna().any()
    pd.DataFrame({"date": w.index.strftime("%Y-%m-%d"), "usd_per_gbp": w.round(6).values}).to_csv(
        path, index=False)


def load(name: str) -> pd.Series:
    if name == "sunspot":
        d = pd.read_csv(f"{DATA}/sunspot.year.csv")
        d = d[d.time <= 1987]  # Zhang: 1700-1987, 288 points
        idx = pd.to_datetime(d.time.astype(int).astype(str), format="%Y")
        return pd.Series(d.value.to_numpy(float), index=idx, name="sunspot")
    if name == "lynx":
        d = pd.read_csv(f"{DATA}/lynx.csv")  # 1821-1934, 114 points
        idx = pd.to_datetime(d.time.astype(int).astype(str), format="%Y")
        return pd.Series(np.log10(d.value.to_numpy(float)), index=idx, name="lynx")
    # Weekly (Wednesday) US dollars per pound, 1980-1993 (731 weeks), Federal Reserve H.10,
    # base-10 logarithm: the transformation that reproduces Zhang's random-walk errors.
    # get_data("gbp_usd_weekly") downloads and checks it against a pinned SHA-256; with
    # AUTOHYBTS_OFFLINE_CSV set (or no network) the CSV in data/ is read instead.
    if not os.environ.get("AUTOHYBTS_OFFLINE_CSV"):
        try:
            from autohybts.datasets import get_data

            rate = get_data("gbp_usd_weekly")
            return pd.Series(np.log10(rate.to_numpy(float)), index=rate.index,
                             name="exchange").asfreq("W-WED")
        except Exception as error:  # no network or blocked host: fall back to the CSV
            print(f"get_data('gbp_usd_weekly') failed ({error}); reading data/ instead")
    if not os.path.exists(f"{DATA}/exchange_gbp_usd_1980_1993.csv"):
        build_exchange()
    d = pd.read_csv(f"{DATA}/exchange_gbp_usd_1980_1993.csv", parse_dates=["date"])
    s = pd.Series(np.log10(d.usd_per_gbp.to_numpy(float)), index=d.date, name="exchange")
    return s.asfreq("W-WED")


def errors(table: pd.DataFrame) -> dict:
    e = table["y_true"].to_numpy() - table["y_pred"].to_numpy()
    return {"MSE": float(np.mean(e**2)), "MAE": float(np.mean(np.abs(e))), "n": int(len(e))}


def main(name: str, out: str) -> None:
    cfg = CONFIG[name]
    y = load(name)
    started = time.perf_counter()
    mlp = {"estimator_params": {"hidden_layer_sizes": (cfg["hidden"],), "max_iter": 2000}}
    exp = AutoHybridExperiment(
        fh=1, variant="B", test_size=cfg["test"], seasonal_period=1, session_id=42,
        profile="standard", budget="small",
        base_models=["naive", "arima", "linear", "knn", "mlp"],
        correctors=["linear", "knn", "mlp"],
        residual_windows=[4, 7], alphas=[0.5, 1.0],
    ).fit(y)
    res = exp.compare_models(include=["standalone", "residual"], sort="MAE")
    rows = {}

    def external(label: str, result) -> None:
        final = exp.finalize_model(result)
        ext = exp.evaluate_external(final)
        rows[label] = {"model": final.spec.label, **errors(ext.predictions)}

    external("AutoHybTS selection", res.best)
    arima_params = cfg["params"]
    external("ARIMA (Zhang)", exp.create_model(cfg["base"], **arima_params))
    if name == "exchange":
        external("Random walk (persistence)", exp.create_model("naive"))
    # The ANN depends on its initial weights: Zhang's ANN and hybrid are run with ten seeds
    for seed in SEEDS:
        ann = {"estimator_params": {**mlp["estimator_params"], "random_state": seed}}
        external(f"ANN (Zhang) seed {seed}", exp.create_model("mlp", lags=cfg["lags"], **ann))
        external(
            f"Hybrid (Zhang) seed {seed}",
            exp.create_hybrid(
                cfg["base"], "mlp", window=cfg["lags"], alpha=1.0, base_params=arima_params,
                corrector_params=ann,
            ),
        )
        external(
            f"Hybrid in-sample (Zhang) seed {seed}",
            exp.create_hybrid(
                cfg["base"], "mlp", window=cfg["lags"], alpha=1.0, base_params=arima_params,
                corrector_params=ann, residual_source="in_sample",
            ),
        )
    decisions = res.decisions[["challenger", "accepted", "median_gain", "win_rate"]]
    summary = {
        "series": name,
        "n": int(len(y)),
        "train": int(len(y) - cfg["test"]),
        "test": cfg["test"],
        "selected": res.best.spec.label if hasattr(res.best, "spec") else str(res.best),
        "external": rows,
        "decisions": decisions.to_dict(orient="records"),
        "seconds": round(time.perf_counter() - started, 1),
    }
    with open(f"{out}/{name}.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
