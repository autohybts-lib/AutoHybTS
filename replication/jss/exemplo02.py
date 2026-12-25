"""Reproduce the selection example from tutorial 02 (English)."""
import autohybts
print(autohybts.__version__)
from autohybts import AutoHybridExperiment
from autohybts.datasets import get_data

y = get_data("synthetic_daily")

exp = AutoHybridExperiment(
    fh=14,
    session_id=42,
    progress=False,
    fold=3,
    fold_strategy="expanding",
    seasonal_period=7,
    profile="quickstart",
    base_models=["naive", "seasonal_naive", "linear", "knn", "mlp"],
    correctors=["linear", "knn", "mlp"],
    residual_windows=[7, 28],
    residual_sources=["historical_oof_1step"],
    alphas=[0.5, 1.0],
    budget="small",
    max_trials=40,
).fit(y)
print(exp.splits.to_string())
result = exp.compare_models(include=["standalone", "residual"], sort="MASE")
print(result.decisions.to_string())
units = result.selection.decision_units_frame()
print(units[units["family"] == "residual"].to_string())
print(result.audit)
