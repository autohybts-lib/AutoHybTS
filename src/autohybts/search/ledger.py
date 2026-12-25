"""Audit trail of the search: every proposal, evaluated or not (\xa730.2, T26)."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Literal, TypeAlias

import pandas as pd

from autohybts.domain.results import EvaluationResult

__all__ = ["LedgerEntry", "LedgerStatus", "SearchResult"]

LedgerStatus: TypeAlias = Literal[
    "EVALUATED", "PRUNED_BUDGET", "SKIPPED_CAPABILITY", "DUPLICATE", "STOPPED"
]


@dataclass(frozen=True, slots=True)
class LedgerEntry:
    candidate_id: str
    label: str
    family: str
    strategy: str
    stage: str
    status: LedgerStatus
    parent: str | None = None
    reason: str | None = None
    score: float | None = None
    coverage: float | None = None
    n_failed_units: int = 0
    seconds: float = 0.0
    cached: bool = False


@dataclass(frozen=True, slots=True)
class SearchResult:
    """Everything the search tried and what it found, on ``V_search`` only.

    Attributes:
        metric: metric that ranked the candidates.
        plan_fingerprint: fingerprint of the temporal plan the search used.
        ledger: every proposal, evaluated or not, with stage, status (``EVALUATED``,
            ``PRUNED_BUDGET``, ``SKIPPED_CAPABILITY``, ``DUPLICATE``, ``STOPPED``) and
            reason; ``ledger_frame()`` gives it as a table.
        results: evaluation of every evaluated candidate.
        retained: bases retained for the hybrids (stage S1).
        residual_structures: residual structures carried to refinement.
        stop_reason: ``"completed"``, a budget limit or ``"max_wall_time"``.
        protocol: pre-registered settings of the search and their hash.
        elapsed_s: wall time of the search.
    """

    metric: str
    plan_fingerprint: str
    ledger: tuple[LedgerEntry, ...]
    results: tuple[EvaluationResult, ...]
    retained: tuple[str, ...]
    residual_structures: tuple[str, ...]
    stop_reason: str
    protocol: dict[str, object]
    # Wall-clock seconds of the whole search (measured with the engine's clock).
    elapsed_s: float = 0.0

    @property
    def trial_count(self) -> int:
        return sum(entry.status == "EVALUATED" for entry in self.ledger)

    @property
    def cached_count(self) -> int:
        """Evaluated candidates whose result came from the trial cache (nothing refitted)."""

        return sum(entry.status == "EVALUATED" and entry.cached for entry in self.ledger)

    @property
    def unit_count(self) -> int:
        """Units (origin x series) actually evaluated, cache hits excluded.

        Each unit is one fresh model trained at one origin; how many model fits a unit
        needs depends on the strategy, see ``fit_count``.
        """

        return sum(len(r.trials) for r in self._computed())

    @property
    def fit_count(self) -> int:
        """Leaf model fits behind the evaluated candidates, cache hits excluded.

        A residual hybrid at one origin counts its base, the extra base fit that produces
        the out-of-fold residuals and its corrector (``domain.fit_count``).
        """

        return sum(t.n_fits or 0 for r in self._computed() for t in r.trials)

    def _computed(self) -> list[EvaluationResult]:
        cached = {e.candidate_id for e in self.ledger if e.status == "EVALUATED" and e.cached}
        return [r for r in self.results if r.candidate_id not in cached]

    @property
    def trials_by_family(self) -> dict[str, int]:
        return dict(Counter(entry.family for entry in self.ledger if entry.status == "EVALUATED"))

    def counts(self) -> dict[str, int]:
        return dict(Counter(entry.status for entry in self.ledger))

    def result(self, candidate_id: str) -> EvaluationResult:
        for result in self.results:
            if result.candidate_id == candidate_id:
                return result
        raise KeyError(candidate_id)

    def ledger_frame(self) -> pd.DataFrame:
        return pd.DataFrame([_row(entry) for entry in self.ledger])


def _row(entry: LedgerEntry) -> dict[str, object]:
    return {name: getattr(entry, name) for name in entry.__dataclass_fields__}
