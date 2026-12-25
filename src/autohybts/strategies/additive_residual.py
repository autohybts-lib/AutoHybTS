"""Additive residual hybrid ``\u0177 = b + \u03b1 \xb7 r\u0302`` (architecture \xa77.3, \
\xa710, \xa713.2).

The hybrid is itself a ``BaseForecaster``. ``fit`` fits the base on the training vector,
generates residuals from that same vector only, and fits the corrector on residual
windows. ``predict`` forecasts the base path, then corrects it recursively: the residual
window starts with residuals available at the origin and is then fed only with predicted
residuals (variant A).

A context that extends the training vector (new observations after the fit, as in
variant B) appends the frozen base's one-step errors on those observations to the
residual history; nothing is refitted.

With a *sequence* corrector (``residuals.sequence``) the corrector is a time-series model
of the residuals: it is fitted on the contiguous residuals that end at the last training
position and forecasts the residual vector of the horizon from the same stretch extended
to the origin, instead of iterating a window regression.
"""

from __future__ import annotations

import numpy as np

from autohybts.adapters.base import BaseForecaster, FloatArray, ForecasterBase
from autohybts.exceptions import (
    ConfigurationError,
    InsufficientHistoryError,
    TemporalLeakageError,
    UnsupportedCapabilityError,
)
from autohybts.residuals.correctors import ResidualCorrector
from autohybts.residuals.features import latest_window, training_rows
from autohybts.residuals.generation import (
    ResidualSettings,
    build_residuals,
    local_context,
    one_step_residuals,
)
from autohybts.residuals.provenance import ONLINE_SOURCE, ResidualSeries
from autohybts.residuals.recursive import recursive_correction
from autohybts.residuals.sequence import ResidualSequenceForecaster, fitted_correction_ratio
from autohybts.types import RESIDUAL_SOURCES

__all__ = ["ResidualHybridForecaster"]


class ResidualHybridForecaster(ForecasterBase):
    composite = True
    accepts_exog = True  # the base takes the exogenous rows; the corrector sees residuals

    def __init__(
        self,
        base: BaseForecaster,
        corrector: ResidualCorrector,
        window_size: int = 7,
        alpha: float = 1.0,
        residual_source: str = "historical_oof_1step",
        settings: ResidualSettings | None = None,
    ) -> None:
        super().__init__()
        if not isinstance(base, BaseForecaster):
            raise ConfigurationError("base must satisfy the BaseForecaster contract.")
        if not isinstance(corrector, ResidualCorrector):
            raise ConfigurationError("corrector must satisfy the ResidualCorrector contract.")
        if isinstance(window_size, bool) or not isinstance(window_size, int) or window_size < 1:
            raise ConfigurationError(f"window_size must be an integer >= 1; got {window_size!r}.")
        if isinstance(alpha, bool) or not isinstance(alpha, int | float) or not np.isfinite(alpha):
            raise ConfigurationError(f"alpha must be a finite number; got {alpha!r}.")
        if residual_source not in RESIDUAL_SOURCES:
            raise ConfigurationError(f"Unknown residual source {residual_source!r}.")
        self.base = base
        self.corrector = corrector
        self.window_size = window_size
        self.alpha = alpha
        self.residual_source = residual_source
        self.settings = settings

    @property
    def min_train_size(self) -> int:
        return int(getattr(self.base, "min_train_size", 1)) + self.window_size + 1

    @property
    def min_history(self) -> int:
        return int(getattr(self.base_ if self.is_fitted else self.base, "min_history", 1))

    @property
    def residual_settings(self) -> ResidualSettings:
        return self.settings or ResidualSettings()

    def _fit(self, y: FloatArray) -> None:
        self._fit_exog(y, None)

    def _fit_exog(self, y: FloatArray, X: FloatArray | None) -> None:
        self.base_ = self.base.clone().fit(y, X)
        self.train_ = y.copy()
        self.train_exog_ = None if X is None else X.copy()
        self.fallback_reason_: str | None = None
        try:
            self.residuals_ = build_residuals(
                self.base, self.base_, y, self.residual_source, self.residual_settings, X
            )
            if self.is_sequence:
                self._fit_sequence(y.size - 1)
                return
            windows, targets, self.row_origins_ = training_rows(self.residuals_, self.window_size)
            if len(targets) < self.residual_settings.min_corrector_rows:
                raise InsufficientHistoryError(
                    f"Only {len(targets)} rows for the corrector (minimum "
                    f"{self.residual_settings.min_corrector_rows})."
                )
            self.corrector_: ResidualCorrector | None = self.corrector.clone().fit(windows, targets)
            self.correction_std_ratio_ = _correction_std_ratio(self.corrector_, windows, targets)
        except (InsufficientHistoryError, UnsupportedCapabilityError) as error:
            if self.residual_settings.on_failure != "fallback_to_base":
                raise
            # Operational fallback (sec.16): serve the base forecast and say why.
            self.corrector_ = None
            self.correction_std_ratio_ = float("nan")
            self.fallback_reason_ = f"{type(error).__name__}: {error}"

    @property
    def is_sequence(self) -> bool:
        """Whether the corrector forecasts the residual series (not a window regression)."""

        return isinstance(self.corrector, ResidualSequenceForecaster)

    def _fit_sequence(self, origin: int) -> None:
        self.sequence_start_, values = _contiguous_tail(self.residuals_, origin)
        needed = max(
            self.residual_settings.min_corrector_rows,
            int(getattr(self.corrector, "min_residuals", 1)),
        )
        if values.size < needed:
            raise InsufficientHistoryError(
                f"Only {values.size} contiguous residuals for the sequence corrector "
                f"(minimum {needed})."
            )
        corrector = self.corrector.clone().fit_sequence(values)  # type: ignore[attr-defined]
        self.corrector_ = corrector
        self.correction_std_ratio_ = fitted_correction_ratio(corrector, values)

    def diagnostics(self) -> dict[str, float]:
        """``correction_std_ratio`` of the last fit (ADR-0003); NaN if undefined."""

        return {"correction_std_ratio": float(getattr(self, "correction_std_ratio_", float("nan")))}

    def _predict(self, horizon: int, history: FloatArray) -> FloatArray:
        base_path, correction = self.predict_components(horizon, history)
        return base_path + self.alpha * correction

    def _predict_exog(
        self, horizon: int, history: FloatArray, exog_history: FloatArray, exog_future: FloatArray
    ) -> FloatArray:
        exog = np.vstack([exog_history, exog_future])
        base_path, correction = self.predict_components(horizon, history, exog)
        return base_path + self.alpha * correction

    def predict_components(
        self, horizon: int, history: FloatArray, exog: FloatArray | None = None
    ) -> tuple[FloatArray, FloatArray]:
        """Base path ``b`` and correction ``r\u0302`` (zeros under fallback); ``\u0177 = b \
+ \u03b1 \xb7 r\u0302``.

        ``exog`` holds the exogenous rows of ``history`` and of the next ``horizon`` dates
        when the base was fitted with exogenous features.
        """

        base_path = self.base_.predict(
            horizon, local_context(history, history.size, exog, ahead=horizon)
        )
        if self.corrector_ is None:
            return base_path, np.zeros(horizon)
        if self.is_sequence:
            start, values = _contiguous_tail(self._residuals_at(history, exog), history.size - 1)
            if start != self.sequence_start_:
                raise UnsupportedCapabilityError(
                    "The residual history does not extend the stretch the corrector was fitted on."
                )
            correction = self.corrector_.forecast(horizon, values)  # type: ignore[attr-defined]
            return base_path, np.asarray(correction, dtype=np.float64)
        window = latest_window(
            self._residuals_at(history, exog), self.window_size, history.size - 1
        )
        return base_path, recursive_correction(self.corrector_, window, horizon)

    def _residuals_at(self, history: FloatArray, exog: FloatArray | None = None) -> ResidualSeries:
        n = self.train_.size
        if history.size < n or not np.array_equal(history[:n], self.train_):
            raise UnsupportedCapabilityError(
                "The hybrid only forecasts from contexts that extend its training."
            )
        train_exog = getattr(self, "train_exog_", None)
        if train_exog is not None and (exog is None or not np.array_equal(exog[:n], train_exog)):
            raise UnsupportedCapabilityError(
                "The context's exogenous data does not extend the hybrid's training data."
            )
        if history.size == n:
            return self.residuals_
        # New observations after the fit: frozen base, one-step errors, no refit.
        rows = None if exog is None else exog[: history.size]
        return self.residuals_.extend(
            one_step_residuals(self.base_, history, n, ONLINE_SOURCE, rows)
        )


def _correction_std_ratio(
    corrector: ResidualCorrector, windows: FloatArray, targets: FloatArray
) -> float:
    """std of the corrector's fitted corrections over std of the residuals it was fitted on.

    Computed on the corrector's own training rows (ADR-0003). A ratio near zero means the
    corrector barely moves the base forecast: the correction is inert.
    """

    scale = float(np.std(targets))
    if scale <= 1e-12:
        return float("nan")
    fitted = np.array([corrector.predict_next(row) for row in windows], dtype=np.float64)
    return float(np.std(fitted)) / scale


def _contiguous_tail(series: ResidualSeries, origin: int) -> tuple[int, FloatArray]:
    """First target and values of the contiguous residuals ending at ``origin``.

    Every residual must be available at the origin; a gap ends the stretch.
    """

    targets = series.targets
    if not len(series) or int(targets[-1]) != origin:
        raise InsufficientHistoryError(f"No residual ends at origin {origin}.")
    if int(np.max(series.available_at)) > origin:
        raise TemporalLeakageError(f"Residual available only after origin {origin}.")
    gaps = np.flatnonzero(np.diff(targets) != 1)
    first = int(gaps[-1]) + 1 if gaps.size else 0
    return int(targets[first]), np.array(series.residuals[first:], dtype=np.float64)
