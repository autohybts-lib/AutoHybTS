"""Code of Section 5 ("Using AutoHybTS") with AutoHybTS 1.0.0rc5.

The statements are those of the article, in order; each print() gives an output shown
there. Run: python usage_example.py  (needs a writable working folder)

Offline note: AUTOHYBTS_OFFLINE_CSV=<folder> makes get_data() read the Rdatasets CSV files
sunspot.year.csv and lynx.csv from that folder instead of downloading them; the values and
dates are the same.
"""
import os
import shutil
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
pd.set_option("display.width", 78)

from autohybts import AutoHybridExperiment  # noqa: E402
from autohybts.datasets import get_data  # noqa: E402

if os.environ.get("AUTOHYBTS_OFFLINE_CSV"):
    _FILES = {"sunspots": "sunspot.year.csv", "lynx": "lynx.csv"}

    def get_data(name):  # noqa: F811
        d = pd.read_csv(os.path.join(os.environ["AUTOHYBTS_OFFLINE_CSV"], _FILES[name]))
        years = pd.to_datetime(d.time.astype(int).astype(str), format="%Y")
        return pd.Series(d.value.to_numpy(float), index=pd.DatetimeIndex(years)).asfreq("YS")


def out(tag):
    print(f"\n### {tag}")


for folder in ("evidence", "champion"):
    shutil.rmtree(folder, ignore_errors=True)

import time
_t0 = time.perf_counter()
# 5.1 Defining and running an experiment
y = get_data("sunspots").loc[:"1987"]
exp = AutoHybridExperiment(
    fh=1, variant="B", test_size=67, seasonal_period=1, session_id=42,
    budget="small", base_models=["naive", "arima", "linear", "knn", "mlp"],
    correctors=["linear", "knn", "mlp"], residual_windows=[4, 7],
    alphas=[0.5, 1.0],
).fit(y)
res = exp.compare_models(include=["standalone", "residual"])
out("n"); print(len(y), len(exp.splits))

# 5.2 Inspecting the search and the selection
out("leaderboard")
cols = ["name", "strategy", "window", "alpha", "MASE", "coverage"]
print(res.leaderboard[cols].head(4).round(3).to_string(index=False))
out("decisions")
cols = ["challenger", "accepted", "median_gain", "win_rate"]
print(res.decisions[cols].round(3).to_string())
out("ledger")
print(pd.Series([e.status for e in res.search.ledger]).value_counts())

# 5.3 Final model and external evaluation
final = exp.finalize_model(res.best)
ext = exp.evaluate_external(final)
out("ext metrics")
print(ext.metrics.round(3).to_string(index=False))
out("ext predictions")
print(ext.predictions[["origin", "y_pred", "y_true"]].head(3).round(2))
out("mse")
print(f"{ext.metrics['RMSE'].iloc[0] ** 2:.1f}")

zhang = exp.create_hybrid(
    "arima", "mlp", window=4, alpha=1.0, residual_source="in_sample",
    base_params={"order": (9, 0, 0)},
    corrector_params={"estimator_params": {"hidden_layer_sizes": (4,),
                                           "max_iter": 2000, "random_state": 0}})
zext = exp.evaluate_external(exp.finalize_model(zhang))
out("zhang mse")
print(f"{zext.metrics['RMSE'].iloc[0] ** 2:.1f}")
two = exp.create_hybrid("arima", "mlp", extra_stages=["linear"])
dec = exp.create_decomposition("linear", "mlp", method="ma")
comb = exp.create_combination(["arima", "knn"], weights="inverse_mse")

# 5.4 Exporting evidence and saving the model
from pprint import pprint  # noqa: E402

ev = exp.export_evidence("evidence", external=(ext, zext))
out("files")
pprint(ev.files, compact=True, width=78)
u = pd.read_csv("evidence/decision_units.csv")
last = u[u.challenger_id == u.challenger_id.iloc[-1]]
cols = ["unit_id", "champion_error", "challenger_error", "gain"]
out("units")
print(last[cols].round(3).to_string(index=False))

from autohybts import load_model, read_manifest, save_model  # noqa: E402

path = save_model(final, "champion")
out("manifest")
print(repr(read_manifest(path)["spec"]["label"]))
loaded = load_model(path, trusted=True)
out("loaded")
print(loaded.predict(1)["y_pred"].round(2).tolist())

out("time sunspot"); print(round(time.perf_counter() - _t0, 1))
# 5.5 Adding user-defined models
from sklearn.base import clone  # noqa: E402
from sklearn.ensemble import GradientBoostingRegressor  # noqa: E402
from sklearn.linear_model import HuberRegressor  # noqa: E402
from autohybts.models import RegressorForecaster  # noqa: E402


class SkCorrector:
    def __init__(self, estimator):
        self.estimator = estimator

    def fit(self, windows, targets):
        self.model_ = clone(self.estimator).fit(windows, targets)
        return self

    def predict_next(self, window):
        return float(self.model_.predict([window])[0])

    def clone(self):
        return SkCorrector(clone(self.estimator))

    def get_params(self):
        return {"estimator": self.estimator}


gbr = RegressorForecaster(GradientBoostingRegressor(random_state=0), lags=9)
out("register")
print(exp.register_model("gbr", gbr, family="boosting").register_model(
    "huber", SkCorrector(HuberRegressor()), kind="corrector"))
base = exp.create_model("gbr")
hyb = exp.create_hybrid("gbr", "huber", window=4, alpha=0.5)
tab = pd.DataFrame({m.candidate.label: m.metrics for m in (base, hyb)})
out("gbr")
print(tab.T[["MASE", "RMSE"]].round(3))

_t1 = time.perf_counter()
# 5.6 The Canadian lynx series
y = np.log10(get_data("lynx"))
exp = AutoHybridExperiment(
    fh=1, variant="B", test_size=14, seasonal_period=1, session_id=42,
    budget="small", base_models=["naive", "arima", "linear", "knn", "mlp"],
    correctors=["linear", "knn", "mlp"], residual_windows=[4, 7],
    alphas=[0.5, 1.0],
).fit(y)
res = exp.compare_models(include=["standalone", "residual"])
cols = ["challenger", "accepted", "median_gain", "win_rate",
        "variability_value"]
out("lynx decisions")
print(res.decisions[cols].round(3).to_string())
sel = exp.evaluate_external(exp.finalize_model(res.best))
ar = exp.evaluate_external(exp.finalize_model(
    exp.create_model("arima", order=(12, 0, 0))))
out("lynx mse")
print([round(float(x.metrics["RMSE"].iloc[0]) ** 2, 4) for x in (sel, ar)])

out("time lynx"); print(round(time.perf_counter() - _t1, 1))
# Values for the text and Table of Section 7.1 (not shown as listings)
out("diagnostics")
d = [x for x in res.selection.decisions if x.accepted][0]
print("accepted", d.champion_before_name, d.challenger_name, d.median_gain, d.win_rate)
print("champion", [round(float(v), 4) for v in d.champion_errors])
print("challenger", [round(float(v), 4) for v in d.challenger_errors])
print("gains", [round(100 * float(v), 2) for v in d.gains])
print("reasons", [(x.challenger_name, x.champion_before_name, x.reason_codes)
                  for x in res.selection.decisions])
print("finalists", [f.candidate.label for f in res.selection.finalists])
inc = [f for f in res.selection.finalists if f.candidate.label == d.champion_before_name
       or f.candidate.label.startswith(d.champion_before_name + "(")]
if inc:
    x = exp.evaluate_external(exp.finalize_model(inc[0].candidate))
    print("incumbent external", x.metrics.index[0], round(x.metrics["RMSE"].iloc[0] ** 2, 4),
          round(x.metrics["MAE"].iloc[0], 4))
print("sel external", sel.metrics.round(4).to_dict("records"))
print("ar external", ar.metrics.round(4).to_dict("records"))

_t2 = time.perf_counter()
# 5.7 Searching every structure (continues the lynx experiment)
allf = exp.compare_models(include=["standalone", "residual", "multistage",
    "decomposition", "combination", "dynamic", "ensemble"])
cols = ["challenger", "accepted", "median_gain", "win_rate"]
out("all decisions")
print(allf.decisions[cols].round(3).to_string())
best = exp.evaluate_external(exp.finalize_model(allf.best))
out("all best")
print(allf.best.strategy, round(float(best.metrics["RMSE"].iloc[0]) ** 2, 4))
# Values for the text (not shown as listings)
out("all ledger")
led = pd.Series([e.strategy for e in allf.search.ledger if e.status == "EVALUATED"])
print(len(led), led.nunique())
out("time all"); print(round(time.perf_counter() - _t2, 1))
