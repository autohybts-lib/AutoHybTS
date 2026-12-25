"""Residual multistage: corrections of corrections, up to ``MAX_STAGES``.

Formal targets. Stage 0 is the base ``b``. For ``k >= 1`` the stage-``k`` model is
``\u0177_k = \u0177_{k-1} + \u03b1 \xb7 r\u0302_k`` and its corrector learns ``e_k(t) = \
y(t) - \u0177_{k-1}(t)``,
the error of the *whole* stage ``k - 1`` model, produced inside the training vector by
the configured residual source (out-of-fold by default). Because a residual hybrid is
itself a base forecaster, stage ``k`` is a residual hybrid whose base is stage ``k - 1``:
every stage inherits the provenance rules of the residual pipeline (``available_at`` equal
to the target, windows ending at the origin, variant A recursion fed only with predicted
residuals), so no observation error acts as a feature before it exists.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from autohybts.adapters.base import BaseForecaster
from autohybts.domain.specs import MAX_STAGES
from autohybts.exceptions import ConfigurationError
from autohybts.residuals.correctors import ResidualCorrector
from autohybts.residuals.generation import ResidualSettings
from autohybts.strategies.additive_residual import ResidualHybridForecaster

__all__ = ["stack_stages"]


def stack_stages(
    base: BaseForecaster,
    correctors: Sequence[ResidualCorrector],
    *,
    window_size: int,
    alpha: float,
    residual_source: str,
    settings: ResidualSettings | None = None,
    stage_params: Sequence[Mapping[str, Any]] | None = None,
) -> ResidualHybridForecaster:
    """Nest one residual hybrid per corrector, the first corrector closest to the base.

    ``stage_params`` overrides ``window_size``, ``alpha`` or ``residual_source`` of the
    stages after the first (one mapping per extra stage); missing keys are shared.
    """

    if not 1 <= len(correctors) <= MAX_STAGES:
        raise ConfigurationError(f"From 1 to {MAX_STAGES} stages; got {len(correctors)}.")
    overrides = list(stage_params or [])
    if overrides and len(overrides) != len(correctors) - 1:
        raise ConfigurationError("stage_params must have one item per extra stage.")
    shared: dict[str, Any] = {
        "window_size": window_size,
        "alpha": alpha,
        "residual_source": residual_source,
    }
    model: BaseForecaster = base
    for index, corrector in enumerate(correctors):
        params = shared if index == 0 or not overrides else {**shared, **overrides[index - 1]}
        model = ResidualHybridForecaster(
            model,
            corrector,
            window_size=int(params["window_size"]),
            alpha=float(params["alpha"]),
            residual_source=str(params["residual_source"]),
            settings=settings,
        )
    assert isinstance(model, ResidualHybridForecaster)
    return model
