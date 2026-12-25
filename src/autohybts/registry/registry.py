"""Registry of model factories (architecture \xa712.3).

There is no process-wide registry: ``default_registry()`` builds a new one with the
built-in models on every call, and custom models are registered on an instance that is
then handed to the experiment. Factories receive a parameter mapping and must return a
fresh, unfitted object every time.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Final, Literal, TypeAlias

import pandas as pd

from autohybts.adapters.base import BaseForecaster
from autohybts.exceptions import ConfigurationError
from autohybts.models.requirements import require, validate_requirements
from autohybts.registry.capabilities import Capabilities

__all__ = ["FAMILIES", "ModelEntry", "ModelKind", "ModelRegistry", "default_registry"]

ModelKind: TypeAlias = Literal["base", "corrector"]
Factory: TypeAlias = Callable[[Mapping[str, Any]], Any]

# Default family order of the incremental selection (sec.24 `family_order`).
FAMILIES: Final = ("statistical", "linear", "kernel", "tree", "neural")
# Lag estimators that need the `boosting` extra.
BOOSTING_EXTRA: Final = frozenset({"lightgbm_regressor", "xgboost_regressor", "catboost_regressor"})
_NAME = re.compile(r"^[a-z][a-z0-9_]*$")


@dataclass(frozen=True, slots=True)
class ModelEntry:
    name: str
    kind: ModelKind
    family: str
    factory: Factory
    capabilities: Capabilities
    description: str = ""
    default_params: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))
    # Models registered by the user (PyTorch, TensorFlow ...): library versions they need,
    # the version of the registration (part of every trial key) and a tune_model space.
    requires: Mapping[str, str] = field(default_factory=lambda: MappingProxyType({}))
    version: str | None = None
    tuning_space: Mapping[str, Any] | None = None

    @property
    def external(self) -> bool:
        return self.version is not None

    def describe(self) -> dict[str, Any]:
        """Identity of a user-registered model, as it enters the evaluator protocol."""

        return {
            "kind": self.kind,
            "family": self.family,
            "version": self.version,
            "requires": dict(self.requires),
            "default_params": dict(self.default_params),
        }


class ModelRegistry:
    def __init__(self) -> None:
        self._entries: dict[tuple[ModelKind, str], ModelEntry] = {}

    def register_base(
        self,
        name: str,
        factory: Factory,
        *,
        family: str,
        capabilities: Capabilities | None = None,
        description: str = "",
        default_params: Mapping[str, Any] | None = None,
        replace: bool = False,
        requires: Mapping[str, str] | None = None,
        version: str | None = None,
        tuning_space: Mapping[str, Any] | None = None,
    ) -> None:
        """Register a base forecaster; the factory output is checked against the contract.

        ``requires`` (e.g. ``{"torch": ">=2.2"}``) is checked whenever the model is built:
        if it is not met the trial is ``SKIPPED`` with the reason. ``version`` names the
        registration (change it when the model code changes: it enters every trial key).
        ``tuning_space`` is the default space of ``tune_model`` for this model.
        """

        capabilities = capabilities or Capabilities()
        validate_requirements(requires)
        params = dict(default_params or {})
        probe = self._probe(name, factory, params)
        missing = [
            method
            for method in ("fit", "predict", "clone", "get_params")
            if not callable(getattr(probe, method, None))
        ]
        if missing or not isinstance(probe, BaseForecaster):
            raise ConfigurationError(
                f"Model {name!r} does not satisfy the BaseForecaster contract; missing: {missing}."
            )
        if capabilities.in_sample_fitted and not callable(getattr(probe, "fitted_values", None)):
            raise ConfigurationError(
                f"{name!r} declares in_sample_fitted but does not implement fitted_values()."
            )
        self._add(
            ModelEntry(
                name,
                "base",
                family,
                factory,
                capabilities,
                description,
                MappingProxyType(params),
                MappingProxyType(dict(requires or {})),
                version,
                tuning_space,
            ),
            replace,
        )

    def register_corrector(
        self,
        name: str,
        factory: Factory,
        *,
        capabilities: Capabilities | None = None,
        description: str = "",
        default_params: Mapping[str, Any] | None = None,
        replace: bool = False,
        requires: Mapping[str, str] | None = None,
        version: str | None = None,
        tuning_space: Mapping[str, Any] | None = None,
    ) -> None:
        """Register a residual corrector; the factory output is checked against the contract.

        ``requires``, ``version`` and ``tuning_space`` as in ``register_base``.
        """

        from autohybts.residuals.correctors import ResidualCorrector

        validate_requirements(requires)
        params = dict(default_params or {})
        probe = self._probe(name, factory, params)
        if not isinstance(probe, ResidualCorrector):
            raise ConfigurationError(
                f"Corrector {name!r} does not satisfy the ResidualCorrector contract "
                "(fit, predict_next, clone, get_params)."
            )
        self._add(
            ModelEntry(
                name,
                "corrector",
                "corrector",
                factory,
                capabilities or Capabilities(multi_step=False, online_state_update=False),
                description,
                MappingProxyType(params),
                MappingProxyType(dict(requires or {})),
                version,
                tuning_space,
            ),
            replace,
        )

    def make_corrector(self, name: str, params: Mapping[str, Any] | None = None) -> Any:
        """A new unfitted corrector; ``params`` override the entry's defaults."""

        from autohybts.residuals.correctors import ResidualCorrector

        entry = self.entry(name, "corrector")
        require(entry.requires)
        corrector = entry.factory({**entry.default_params, **dict(params or {})})
        if not isinstance(corrector, ResidualCorrector):
            raise ConfigurationError(f"The factory of {name!r} did not return a ResidualCorrector.")
        return corrector

    def make_base(self, name: str, params: Mapping[str, Any] | None = None) -> BaseForecaster:
        """A new unfitted instance; ``params`` override the entry's defaults."""

        entry = self.entry(name, "base")
        require(entry.requires)
        model = entry.factory({**entry.default_params, **dict(params or {})})
        if not isinstance(model, BaseForecaster):
            raise ConfigurationError(f"The factory of {name!r} did not return a BaseForecaster.")
        return model

    def entry(self, name: str, kind: ModelKind = "base") -> ModelEntry:
        try:
            return self._entries[(kind, name)]
        except KeyError:
            available = ", ".join(self.names(kind)) or "none"
            raise ConfigurationError(
                f"Model {name!r} ({kind}) is not registered. Available: {available}."
            ) from None

    def names(self, kind: ModelKind = "base", family: str | None = None) -> tuple[str, ...]:
        return tuple(
            entry.name
            for (entry_kind, _), entry in sorted(self._entries.items())
            if entry_kind == kind and (family is None or entry.family == family)
        )

    def external(self) -> dict[str, dict[str, Any]]:
        """User-registered models (those with a ``version``), by ``kind:name``."""

        return {
            f"{kind}:{name}": entry.describe()
            for (kind, name), entry in sorted(self._entries.items())
            if entry.external
        }

    def families(self, kind: ModelKind = "base") -> tuple[str, ...]:
        present = {entry.family for (k, _), entry in self._entries.items() if k == kind}
        known = [family for family in FAMILIES if family in present]
        return (*known, *sorted(present - set(FAMILIES)))

    def copy(self) -> ModelRegistry:
        """Independent snapshot; later registrations on either side do not leak."""

        clone = ModelRegistry()
        clone._entries = dict(self._entries)
        return clone

    def __deepcopy__(self, memo: dict[int, Any]) -> ModelRegistry:
        # Entries are immutable; a deep copy is an independent registry of the same entries.
        return self.copy()

    def to_frame(self) -> pd.DataFrame:
        """Catalog shown by ``exp.models()``."""

        rows = [
            {
                "kind": entry.kind,
                "name": entry.name,
                "family": entry.family,
                **entry.capabilities.as_dict(),
                "requires": ", ".join(f"{k}{v}" for k, v in entry.requires.items()) or None,
                "version": entry.version,
                "description": entry.description,
            }
            for _, entry in sorted(self._entries.items())
        ]
        return pd.DataFrame(rows).set_index(["kind", "name"])

    def __contains__(self, name: object) -> bool:
        return any(key[1] == name for key in self._entries)

    def _add(self, entry: ModelEntry, replace: bool) -> None:
        key = (entry.kind, entry.name)
        if key in self._entries and not replace:
            raise ConfigurationError(
                f"{entry.name!r} is already registered; use replace=True to replace it."
            )
        self._entries[key] = entry

    @staticmethod
    def _probe(name: str, factory: Factory, params: Mapping[str, Any]) -> Any:
        if not isinstance(name, str) or not _NAME.match(name):
            raise ConfigurationError(
                f"Invalid model name {name!r}: use lowercase letters, digits and '_'."
            )
        if not callable(factory):
            raise ConfigurationError(f"The factory of {name!r} is not callable.")
        return factory(params)


def default_registry() -> ModelRegistry:
    """A new registry with the built-in base models and correctors (\xa78.1)."""

    from autohybts.adapters.harmonic import HarmonicRegressionForecaster
    from autohybts.adapters.intermittent import (
        AdidaForecaster,
        CrostonSBAForecaster,
        ImapaForecaster,
        TSBForecaster,
    )
    from autohybts.adapters.naive import (
        HistoricAverageForecaster,
        NaiveForecaster,
        RandomWalkWithDriftForecaster,
        SeasonalNaiveForecaster,
        SeasonalWindowAverageForecaster,
        WindowAverageForecaster,
    )
    from autohybts.adapters.statsmodels_arima import ArimaForecaster
    from autohybts.adapters.statsmodels_ets import ExponentialSmoothingForecaster
    from autohybts.adapters.statsmodels_sarima import SarimaForecaster

    registry = ModelRegistry()
    registry.register_base(
        "naive",
        lambda p: NaiveForecaster(**p),
        family="statistical",
        description="Repeats the last observed value.",
    )
    registry.register_base(
        "seasonal_naive",
        lambda p: SeasonalNaiveForecaster(**p),
        family="statistical",
        description="Repeats the last season (season_length).",
    )
    # Extra baselines (plano de ensembles F1a); not in the default search space.
    registry.register_base(
        "historic_average",
        lambda p: HistoricAverageForecaster(**p),
        family="statistical",
        description="Training mean (frozen parameter).",
    )
    registry.register_base(
        "window_average",
        lambda p: WindowAverageForecaster(**p),
        family="statistical",
        description="Mean of the last window observations.",
    )
    registry.register_base(
        "seasonal_window_average",
        lambda p: SeasonalWindowAverageForecaster(**p),
        family="statistical",
        description="Mean of each seasonal position over the last window seasons.",
    )
    registry.register_base(
        "random_walk_drift",
        lambda p: RandomWalkWithDriftForecaster(**p),
        family="statistical",
        description="Random walk with drift: last value + h \xb7 mean training change.",
    )
    # Intermittent demand (L08): their own family, out of the default search space; the
    # family enters the selection chain only when one of them is a base of the search.
    for name, factory, description in (
        ("croston_sba", CrostonSBAForecaster, "Croston-SBA: size / interval between demands."),
        ("tsb", TSBForecaster, "TSB: demand probability \xd7 size."),
        ("adida", AdidaForecaster, "ADIDA: smoothing on buckets of k periods."),
        ("imapa", ImapaForecaster, "IMAPA: mean of ADIDA over levels 1..k."),
    ):
        registry.register_base(
            name,
            _plain_factory(factory),
            family="intermittent",
            description=description,
        )
    registry.register_base(
        "exponential_smoothing",
        lambda p: ExponentialSmoothingForecaster(**p),
        family="statistical",
        capabilities=Capabilities(requires_extra="stats"),
        description="Additive exponential smoothing (Holt, Holt-Winters, damped; statsmodels).",
    )
    registry.register_base(
        "harmonic_regression",
        lambda p: HarmonicRegressionForecaster(**p),
        family="statistical",
        description="Dynamic harmonic regression: trend + multi-period Fourier + AR.",
    )
    # Nixtla StatsForecast (F1d): extra `nixtla-stats`, out of the default search space.
    for name, description in (
        ("sf_auto_arima", "StatsForecast AutoARIMA (automatic order, seasonal)."),
        ("sf_auto_ets", "StatsForecast AutoETS (automatic error, trend and seasonality)."),
        ("sf_auto_theta", "StatsForecast AutoTheta (Theta method variants)."),
        ("sf_auto_ces", "StatsForecast AutoCES (complex exponential smoothing)."),
    ):
        registry.register_base(
            name,
            _statsforecast_factory(name),
            family="statistical",
            capabilities=Capabilities(requires_extra="nixtla-stats"),
            description=description,
        )
    registry.register_base(
        "arima",
        lambda p: ArimaForecaster(**p),
        family="statistical",
        capabilities=Capabilities(in_sample_fitted=True, requires_extra="stats", accepts_exog=True),
        description="ARIMA (statsmodels); automatic order via KPSS and AIC; ARIMAX with exogenous.",
    )
    # Opt-in (DS1): out of the default search space until measured on M3/M4.
    registry.register_base(
        "sarima",
        lambda p: SarimaForecaster(**p),
        family="statistical",
        capabilities=Capabilities(in_sample_fitted=True, requires_extra="stats", accepts_exog=True),
        description=(
            "Seasonal ARIMA (statsmodels); D from seasonal strength, d via KPSS, "
            "(p, q, P, Q) by AICc in a stepwise search; SARIMAX with exogenous."
        ),
    )
    lag_models = {
        "linear": ("linear", True, "Linear regression on lags."),
        "knn": ("kernel", True, "k nearest neighbours on lags."),
        "svm": ("kernel", True, "SVR on lags."),
        "tree": ("tree", True, "Decision tree on lags."),
        "random_forest": ("tree", False, "Random forest on lags."),
        "mlp": ("neural", False, "Multilayer perceptron on lags."),
        # Opt-in additions of the ensemble plan (L07, F1c); not in the default search space.
        "ridge_regression": ("linear", True, "Ridge regression on lags."),
        "lasso_regression": ("linear", True, "Lasso regression on lags."),
        "elastic_net_regression": ("linear", True, "Elastic Net on lags."),
        "extra_trees_regressor": ("tree", False, "Extremely randomized trees on lags."),
        "hist_gradient_boosting": (
            "tree",
            False,
            "HistGradientBoosting (scikit-learn) on lags.",
        ),
        "adaboost_r2": ("tree", False, "AdaBoost.R2 (scikit-learn) on lags."),
        "lightgbm_regressor": ("tree", False, "LightGBM on lags (boosting extra)."),
        "xgboost_regressor": ("tree", False, "XGBoost on lags (boosting extra)."),
        "catboost_regressor": ("tree", False, "CatBoost on lags (boosting extra)."),
    }
    for name, (family, deterministic, description) in lag_models.items():
        registry.register_base(
            name,
            _lag_factory(name),
            family=family,
            capabilities=Capabilities(
                deterministic=deterministic,
                requires_extra="boosting" if name in BOOSTING_EXTRA else None,
                accepts_exog=True,
            ),
            description=description,
        )
    for name, (deterministic, description) in {
        "linear": (True, "Linear regression on residual windows."),
        "knn": (True, "k nearest neighbours on residual windows."),
        "mlp": (False, "Multilayer perceptron on residual windows."),
        "svm": (True, "SVR on residual windows."),
        "tree": (True, "Decision tree on residual windows."),
        "random_forest": (False, "Random forest on residual windows."),
        "hist_gradient_boosting": (False, "HistGradientBoosting on residual windows."),
        "adaboost_r2": (False, "AdaBoost.R2 on residual windows."),
        "lightgbm_regressor": (False, "LightGBM on residual windows (extra boosting)."),
        "xgboost_regressor": (False, "XGBoost on residual windows (extra boosting)."),
        "catboost_regressor": (False, "CatBoost on residual windows (extra boosting)."),
    }.items():
        registry.register_corrector(
            name,
            _corrector_factory(name),
            capabilities=Capabilities(
                multi_step=False,
                online_state_update=False,
                deterministic=deterministic,
                requires_extra="boosting" if name in BOOSTING_EXTRA else None,
            ),
            description=description,
        )
    # Residual sequence correctors (F1e): a time-series model of the residual series that
    # forecasts the whole horizon; only the additive hybrid (and its stages) can use them.
    for name, model, description in (
        ("arima_sequence", "arima", "ARIMA on the residual series (whole horizon)."),
        (
            "exponential_smoothing_sequence",
            "exponential_smoothing",
            "Exponential smoothing on the residual series (whole horizon).",
        ),
    ):
        registry.register_corrector(
            name,
            _sequence_factory(model),
            capabilities=Capabilities(
                multi_step=True,
                horizon_strategy="recursive",
                requires_extra="stats",
            ),
            description=description,
        )
    return registry


def _statsforecast_factory(model: str) -> Factory:
    from autohybts.adapters.statsforecast_models import StatsForecastForecaster

    def factory(params: Mapping[str, Any]) -> StatsForecastForecaster:
        if params.get("model", model) != model:
            raise ConfigurationError(f"Model {model!r} does not accept model={params['model']!r}.")
        return StatsForecastForecaster(**{**params, "model": model})

    return factory


def _sequence_factory(model: str) -> Factory:
    from autohybts.residuals.sequence import SequenceCorrector

    def factory(params: Mapping[str, Any]) -> SequenceCorrector:
        if params.get("model", model) != model:
            raise ConfigurationError(
                f"The corrector of {model!r} does not accept model={params['model']!r}."
            )
        return SequenceCorrector(**{**params, "model": model})

    return factory


def _plain_factory(cls: Callable[..., BaseForecaster]) -> Factory:
    # A function, not a lambda in a loop: each factory keeps its own class.
    return lambda params: cls(**params)


def _corrector_factory(estimator: str) -> Factory:
    from autohybts.residuals.correctors import SklearnCorrector

    def factory(params: Mapping[str, Any]) -> SklearnCorrector:
        if params.get("estimator", estimator) != estimator:
            raise ConfigurationError(
                f"Corrector {estimator!r} does not accept estimator={params['estimator']!r}."
            )
        return SklearnCorrector(**{**params, "estimator": estimator})

    return factory


def _lag_factory(estimator: str) -> Factory:
    from autohybts.adapters.sklearn_regression import LagRegressionForecaster

    def factory(params: Mapping[str, Any]) -> LagRegressionForecaster:
        # get_params() includes `estimator`, so it may come back in params.
        if params.get("estimator", estimator) != estimator:
            raise ConfigurationError(
                f"Model {estimator!r} does not accept estimator={params['estimator']!r}."
            )
        return LagRegressionForecaster(**{**params, "estimator": estimator})

    return factory
