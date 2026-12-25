"""Numerical reproduction of tutorial 23, excluding plots."""
import autohybts
print(autohybts.__version__)
import numpy as np
import pandas as pd
from autohybts import AutoHybridExperiment
from autohybts.datasets import get_data
SEED = 42
# Zhang (2003), Table 1: size of the test block and the ARIMA he fitted
ZHANG = {
    "sunspot": {"test": 67, "order": (9, 0, 0)},
    "lynx": {"test": 14, "order": (12, 0, 0)},
    "exchange": {"test": 52, "order": (0, 1, 0)},
}
# The bundled CSV is the exact canonical weekly output of the weekly loader.
# To rebuild from H.10, set AUTOHYBTS_REBUILD_H10=1 before invoking replicate.py.
from pathlib import Path
import os
import hashlib
from autohybts.datasets.exchange import GBP_USD_WEEKLY_SHA256

def weekly():
    if os.getenv("AUTOHYBTS_REBUILD_H10") == "1":
        return get_data("gbp_usd_weekly")
    path = Path(__file__).with_name("gbp_usd_weekly.csv")
    if hashlib.sha256(path.read_bytes()).hexdigest() != GBP_USD_WEEKLY_SHA256:
        raise ValueError("Unexpected weekly input. Restore the CSV with LF line endings.")
    y = pd.read_csv(path, parse_dates=["date"], index_col="date")["usd_per_gbp"]
    return y.rename_axis("Date").asfreq("W-WED")

series = {
    "sunspot": get_data("sunspots").loc[:"1987"],
    "lynx": np.log10(get_data("lynx")),
    "exchange": np.log10(weekly()),
}

for label, values in series.items():
    print(label, len(values), hashlib.sha256(values.to_csv(float_format="%.12g").encode()).hexdigest())

FAMILIES = [
    "standalone",
    "residual",
    "multistage",
    "decomposition",
    "combination",
    "dynamic",
    "ensemble",
]


def experiment(name):
    """Zhang's protocol: variant B (one step, frozen parameters), his test block."""
    return AutoHybridExperiment(
        fh=1,
        variant="B",
        test_size=ZHANG[name]["test"],
        seasonal_period=1,
        session_id=SEED,
        profile="standard",
        budget="small",
        base_models=["naive", "arima", "linear", "knn", "mlp"],
        correctors=["linear", "knn", "mlp"],
        residual_windows=[4, 7],
        alphas=[0.5, 1.0],
    ).fit(series[name])


def test_mse(exp, candidate):
    """MSE on the sealed test: read once, after the choice is frozen."""
    table = exp.evaluate_external(exp.finalize_model(candidate)).predictions
    return float(np.mean((table["y_true"] - table["y_pred"]) ** 2))
default = {}
rows_table5 = {}
for name in series:
    exp = experiment(name)
    result = exp.compare_models(sort="MAE")  # include=("standalone", "residual")
    default[name] = {
        "selected": result.best.label,
        "test MSE": test_mse(exp, result.best),
        "Zhang ARIMA": test_mse(exp, exp.create_model("arima", order=ZHANG[name]["order"])),
    }
print(pd.DataFrame(default).T)
full, finalists = {}, {}
for name in series:
    exp = experiment(name)
    result = exp.compare_models(include=FAMILIES, sort="MAE")
    decisions = result.decisions.set_index("challenger")
    print(name, decisions.to_string())
    print(exp.splits.to_string())
    rows = []
    for finalist in result.selection.finalists:
        candidate = finalist.candidate
        decided = candidate.name in decisions.index
        rows.append(
            {
                "family": candidate.family,
                "structure": candidate.name,
                "G (%)": 100 * decisions.loc[candidate.name, "median_gain"] if decided else np.nan,
                "W (%)": 100 * decisions.loc[candidate.name, "win_rate"] if decided else np.nan,
                "accepted": decisions.loc[candidate.name, "accepted"] if decided else None,
                "test MSE": test_mse(exp, candidate),
            }
        )
    full[name] = {"selected": result.best.label, "strategy": result.best.strategy}
    # Save unrounded MSEs. Scaling applies only to the reported exchange row.
    winner = next(row for row in rows if row["structure"] == result.best.name)
    rows_table5[name] = [default[name]["test MSE"], winner["test MSE"],
                         default[name]["Zhang ARIMA"]]
    finalists[name] = pd.DataFrame(rows).set_index("family")
print(pd.DataFrame(full).T)
for name in finalists:
    print(name, finalists[name].to_string())

pd.DataFrame.from_dict(rows_table5, orient="index",
                       columns=["restricted", "expanded", "fixed"]).to_csv(
    Path(__file__).with_name("table5_output.csv"), float_format="%.15g")
