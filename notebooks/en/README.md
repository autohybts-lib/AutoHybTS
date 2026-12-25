# AutoHybTS tutorials (English)

English copies of the tutorials in `notebooks/` (Portuguese), cell by cell, with the same code, metadata and outputs. Each notebook is PyCaret-4 style: short, numbered, one topic per notebook, using the object-oriented API (`AutoHybridExperiment`).

The groups follow the tutorial table of the library's article. All use the `stats` and `plot` extras; the last column shows only what goes beyond them.

### Basic workflow

| Notebook | Content | Optional extras and notes |
|---|---|---|
| [01_quickstart](01_quickstart.ipynb) | Load a series, compare models, forecast and evaluate on the sealed test | none |
| [02_hybrid_selection](02_hybrid_selection.ipynb) | Staged search, a hand-built hybrid, selection decisions, trial audit, diagnostics and events | none |
| [03_finalize_and_persist](03_finalize_and_persist.ipynb) | Finalize, evaluate once, save and load with a manifest, operational forecasting without a sealed test | none |
| [04_rolling_one_step](04_rolling_one_step.ipynb) | Variant B: one-step forecasting with frozen parameters and streaming observations | none |

### Hybrid structures

| Notebook | Content | Optional extras and notes |
|---|---|---|
| [08_advanced_families_and_tuning](08_advanced_families_and_tuning.ipynb) | Extra stages, decomposition, fixed combination, search with every family and `tune_model` | none |
| [13_ensembles](13_ensembles.ipynb) | Ensembles of complete candidates (mean, median, trimmed mean, inverse MSE, NNLS with shrinkage), ensemble of hybrids, corrected ensemble and ensembles in the search with the acceptance rule | none |
| [23_zhang_series](23_zhang_series.ipynb) | The three series of Zhang (2003) under his protocol (variant B): default search against the search with all seven structures, finalists per family with G, W and test MSE | network on the first run |

### User and external models

| Notebook | Content | Optional extras and notes |
|---|---|---|
| [10_external_models](10_external_models.ipynb) | Your own models: PyTorch (LSTM, Transformer, Mamba, a GRU written on the spot), TensorFlow/Keras (LSTM, Transformer, convolution), statsmodels' Holt-Winters and gradient boosting, as bases, correctors, in the search, in tuning and in persistence | extras `torch`, `tensorflow`; heavy |
| [12_baselines_and_boosting](12_baselines_and_boosting.ipynb) | Baselines, boosting on lags (HistGradientBoosting, AdaBoost.R2, LightGBM, XGBoost, CatBoost) as bases and correctors, RMAE and fit counts | extras `boosting` |
| [15_statsforecast](15_statsforecast.ipynb) | StatsForecast's AutoARIMA, AutoETS, AutoTheta and AutoCES against statsmodels and baselines, frozen parameters (`forward`), the statistical-ANN hybrids of the replication and the search with these models | extras `nixtla-stats` |

### Data types

| Notebook | Content | Optional extras and notes |
|---|---|---|
| [07_panel](07_panel.ipynb) | Several series in the same experiment: ranking across series, selection over the whole set, one model per series and external evaluation per series | none |
| [14_intermittent_demand](14_intermittent_demand.ipynb) | Intermittent demand: Croston-SBA, TSB, ADIDA and IMAPA against simple means, why RMSSE instead of MASE, rate changes, demand that stops and the `intermittent` family in the search | none |
| [16_series_diagnostics](16_series_diagnostics.ipynb) | Diagnosing the series before the search: seasonality, stationarity, differences and characterization | none |
| [20_exogenous](20_exogenous.ipynb) | Series with exogenous variables: past × future, oracle, automatic selection and with × without covariates on benchmarks | network on the first run |

### Operation

| Notebook | Content | Optional extras and notes |
|---|---|---|
| [18_sql_analysis](18_sql_analysis.ipynb) | Experiments stored in SQLite with `ExperimentStore` and analysed with SQL queries | none |
| [19_mlops_flow](19_mlops_flow.ipynb) | MLOps flow with a commodity price: registration, promotion, daily forecasts, monitoring and gated retraining | none |
| [21_mlops_exogenous](21_mlops_exogenous.ipynb) | MLOps with covariates on real data: Victoria electricity demand with weather forecast, holiday and weekend | network on the first run |

### Evaluation

| Notebook | Content | Optional extras and notes |
|---|---|---|
| [05_benchmark_m4](05_benchmark_m4.ipynb) | M4 with the official test sealed, an M3 panel and Rdatasets (downloads the data on the first run) | extras `datasets`; network on the first run |
| [06_compare_and_cross_validate](06_compare_and_cross_validate.ipynb) | Ranking of the finalists, temporal cross-validation, comparison plots, statistical tests, comparison on the sealed test and nested CV | none |
| [09_ablation](09_ablation.ipynb) | Ablation of the selection procedure (§30.5): 4 procedures, same budget and same external tests, on 12 synthetic series × 3 seeds, `small` budget | none |
| [11_calibration](11_calibration.ipynb) | Calibration of the acceptance rule on controls with a known answer (white noise and predictable residual): false acceptances, rejected gains, effect of the number of origins and of the Wilcoxon test, confirmation set | none |
| [17_benchmark_study](17_benchmark_study.ipynb) | 17 classical series in three classes: five models (with the ARIMA–ANN hybrid) in protocols A and B, with 3, 6 and 12 lags and horizons up to 12 | network on the first run |
| [22_m4_development_pilot](22_m4_development_pilot.ipynb) | A daily M4 project on official training data only: guarded selection against lowest error, logging and resume in SQLite and cost | network on the first run |

## How to run

For rc7, install from the repository root with `python -m pip install ".[stats,notebook]"`. For the paper use [the JSS runner](../../replication/jss/README.md).

To use the tutorials with the candidate published on PyPI:

```bash
python -m pip install "autohybts[stats,notebook]==1.0.0rc6"
```

Notebooks 05, 10, 12 and 15 require the extras listed in the table. See the
[installation guide](../../documentation/en/installation.rst) for other extras.
To develop and run tests from a local clone:

```bash
.venv/Scripts/python -m pip install -e ".[dev,stats,notebook]"
```

In VS Code, open the notebook and select the `.venv` kernel. Run the notebooks from this folder (`notebooks/en`); notebook 15 needs the environment with the `nixtla-stats` extra.

A change to a tutorial goes into both languages; `tests/contracts/test_docs_translation.py` checks that every Portuguese notebook has an English copy with the same metadata. The rules (sections, metadata, execution and outputs) are in `documentation/en/contributing.rst`.
