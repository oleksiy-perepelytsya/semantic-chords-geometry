"""Pure named scores and explicit tension semantics (plan §6).

Every score has an explicit name.  Nothing here multiplies a tension-aware
sketch cosine by ``K`` again: the lifted tension factors already encode it, so
the geometric channel and the structural scorer stay distinct.

The recursive ``role_additive`` scorer (the primary v2 score) walks aligned
relation children through a duck-typed reader so it can be tested in memory or
backed by MongoDB.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np

DEFAULT_WEIGHTS = (0.25, 0.50, 0.25)
SCORE_VERSION = "role-additive-v1"
TENSION_SIMILARITY = "axis-compatible-v1"

#: Executable score modes (plan §6.1, §7.3).
ROLE_ADDITIVE = "role_additive"
BRIDGE_ONLY = "bridge_only"
TENSOR_PRODUCT = "tensor_product"
SKETCH_COSINE = "sketch_cosine"
TENSION_FACTOR_PRODUCT = "tension_factor_product"
TENSION_SKETCH_COSINE = "tension_sketch_cosine"
GEOMETRIC_MODES = (
    TENSOR_PRODUCT,
    SKETCH_COSINE,
    TENSION_FACTOR_PRODUCT,
    TENSION_SKETCH_COSINE,
)

#: Tension modes (plan §6.3).
IGNORE = "ignore"
EXACT_STATE = "exact_state"
COMPATIBLE = "compatible"
TENSION_MODES = (IGNORE, EXACT_STATE, COMPATIBLE)


class ScoringError(RuntimeError):
    pass


class BudgetExceeded(ScoringError):
    """Raised when the recursive pair budget is exhausted (plan §7.1)."""


def clip01(value: float) -> float:
    """``p(c) = max(0, min(1, c))`` (plan §6.2)."""
    if value <= 0.0:
        return 0.0
    if value >= 1.0:
        return 1.0
    return float(value)


def axis_compatible(left: str | None, right: str | None) -> float:
    """Per-axis ``k`` for ``axis-compatible-v1`` (plan §6.3)."""
    if left is None and right is None:
        return 1.0
    if left is None or right is None:
        return 0.5
    return 1.0 if left == right else 0.0


def K_pair(left: dict[str, str | None], right: dict[str, str | None]) -> float:
    """``K = k1 * k2`` for two complete tension states."""
    return axis_compatible(left["cm1"], right["cm1"]) * axis_compatible(
        left["cm2"], right["cm2"]
    )


def evaluate_tension(
    mode: str,
    query: dict[str, str | None] | None,
    candidate: dict[str, str | None] | None,
) -> tuple[float, bool]:
    """Return ``(k, eligible)`` for one aligned relation level.

    ``query is None`` means the tension axis was omitted (distinct from an
    explicit ``null``).  In ``compatible`` mode an omitted query tension is the
    root-presence case with ``k = 1``.  In ``exact_state`` mode an omitted query
    tension is an input error.
    """
    if mode == IGNORE:
        return 1.0, True
    if mode not in TENSION_MODES:
        raise ScoringError(f"unknown tension mode {mode!r}")
    if query is None:
        if mode == EXACT_STATE:
            raise ScoringError(
                "exact_state requires a supplied tension at every level"
            )
        return 1.0, True
    cand = candidate or {"cm1": None, "cm2": None}
    if mode == EXACT_STATE:
        eligible = (
            query.get("cm1") == cand.get("cm1")
            and query.get("cm2") == cand.get("cm2")
        )
        return (1.0, True) if eligible else (0.0, False)
    # compatible: a zero-compatibility child contributes zero to its parent's
    # additive score; it does not disqualify the whole candidate (plan §6.3).
    k = axis_compatible(query.get("cm1"), cand.get("cm1")) * axis_compatible(
        query.get("cm2"), cand.get("cm2")
    )
    return k, True


def role_additive(
    c1: float,
    bridge: float,
    c2: float,
    weights: tuple[float, float, float] = DEFAULT_WEIGHTS,
) -> float:
    """Base ``A(chord_x, chord_y) = 0.25 p(c1) + 0.50 p(cb) + 0.25 p(c2)``."""
    w1, wb, w2 = weights
    return w1 * clip01(c1) + wb * clip01(bridge) + w2 * clip01(c2)


def factor_product(c1: float, bridge: float, c2: float) -> float:
    """Exact product kernel before sketching (plan §6.1)."""
    return float(c1) * float(bridge) * float(c2)


def tension_factor_product(
    c1: float, bridge: float, c2: float, k: float
) -> float:
    """Immediate tension-aware input kernel ``c1 * cb * c2 * K`` (§5.5)."""
    return factor_product(c1, bridge, c2) * float(k)


def cosine(left: np.ndarray, right: np.ndarray) -> float:
    """Local cosine of two stored float32 vectors (plan §7.4)."""
    return float(np.dot(np.asarray(left, dtype=np.float32), np.asarray(right, dtype=np.float32)))


@dataclass(frozen=True)
class RelationRef:
    """A relation as seen by the scorer: three ordered refs plus tension."""

    node_type: str  # "chord" or "meta_chord"
    cm1: str
    bridge: str
    cm2: str
    shape_id: str
    depth: int = 0
    tension: dict[str, str | None] | None = None
    id: str | None = None

    @property
    def is_meta(self) -> bool:
        return self.node_type == "meta_chord"

    def tension_repr(self) -> tuple[Any, Any] | None:
        if self.tension is None:
            return None
        return (self.tension.get("cm1"), self.tension.get("cm2"))

    def key(self) -> tuple[Any, ...]:
        if self.id is not None:
            return ("id", self.id)
        return (
            "virt",
            self.node_type,
            self.cm1,
            self.bridge,
            self.cm2,
            self.tension_repr(),
        )


@dataclass
class ScoreResult:
    score: float
    eligible: bool
    components: dict[str, Any] = field(default_factory=dict)
    pairs: int = 0
    mode: str = ROLE_ADDITIVE


class RelationReader(Protocol):
    def get_node(self, relation_id: str) -> RelationRef | None:
        ...

    def cm_cosine(self, cm_x: str, cm_y: str) -> float:
        ...

    def sketch_cosine(self, rel_x: str, rel_y: str) -> float:
        ...


class RelationScorer:
    """Exact recursive scorer with memoization and a pair budget (plan §7.1)."""

    def __init__(
        self,
        reader: RelationReader,
        *,
        weights: tuple[float, float, float] = DEFAULT_WEIGHTS,
        tension_mode: str = COMPATIBLE,
        pair_budget: int = 200_000,
        max_depth: int = 12,
    ) -> None:
        if tension_mode not in TENSION_MODES:
            raise ScoringError(f"unknown tension mode {tension_mode!r}")
        self.reader = reader
        self.weights = weights
        self.tension_mode = tension_mode
        self.pair_budget = int(pair_budget)
        self.max_depth = int(max_depth)
        self.pairs = 0

    def score(self, query: RelationRef, candidate: RelationRef) -> ScoreResult:
        self.pairs = 0
        memo: dict[tuple[Any, ...], tuple[float, bool, dict[str, Any]]] = {}
        score, eligible, components = self._score(query, candidate, memo)
        return ScoreResult(
            score=score if eligible else 0.0,
            eligible=eligible,
            components=components,
            pairs=self.pairs,
            mode=ROLE_ADDITIVE,
        )

    def score_many(
        self, query: RelationRef, candidates: list[RelationRef]
    ) -> tuple[list[ScoreResult], int]:
        """Score many candidates against one query under a shared budget.

        The memo and pair counter are shared across candidates, so shared
        descendants are counted once (plan §7.1).
        """
        self.pairs = 0
        memo: dict[tuple[Any, ...], tuple[float, bool, dict[str, Any]]] = {}
        out: list[ScoreResult] = []
        for candidate in candidates:
            score, eligible, components = self._score(query, candidate, memo)
            out.append(
                ScoreResult(
                    score=score if eligible else 0.0,
                    eligible=eligible,
                    components=components,
                    pairs=self.pairs,
                    mode=ROLE_ADDITIVE,
                )
            )
        return out, self.pairs

    def _charge(self) -> None:
        self.pairs += 1
        if self.pairs > self.pair_budget:
            raise BudgetExceeded(
                f"recursive pair budget {self.pair_budget} exceeded"
            )

    def _score(
        self,
        query: RelationRef,
        candidate: RelationRef,
        memo: dict[tuple[Any, ...], tuple[float, bool, dict[str, Any]]],
    ) -> tuple[float, bool, dict[str, Any]]:
        if query.shape_id != candidate.shape_id:
            raise ScoringError("shape mismatch: incompatible tensor spaces")
        if query.is_meta != candidate.is_meta:
            raise ScoringError("node-type mismatch")
        key = (query.key(), candidate.key(), self.tension_mode, query.tension_repr())
        if key in memo:
            return memo[key]
        # One evaluation is one new aligned relation pair, charged before any
        # tension/eligibility work; memo hits above consume zero new pairs.
        self._charge()

        k, eligible = evaluate_tension(
            self.tension_mode, query.tension, candidate.tension
        )
        if not eligible:
            result = (0.0, False, {"tension_eligible": False})
            memo[key] = result
            return result

        if not query.is_meta:
            c1 = self.reader.cm_cosine(query.cm1, candidate.cm1)
            cb = self.reader.cm_cosine(query.bridge, candidate.bridge)
            c2 = self.reader.cm_cosine(query.cm2, candidate.cm2)
            a = role_additive(c1, cb, c2, self.weights)
            components = {
                "factor_product": factor_product(c1, cb, c2),
                "c1": c1,
                "cb": cb,
                "c2": c2,
                "tension_k": k,
                "role_additive_A": a,
            }
            result = (k * a, True, components)
            memo[key] = result
            return result

        a = 0.0
        child_components: dict[str, Any] = {}
        w1, wb, w2 = self.weights
        all_eligible = True
        for weight, role in ((w1, "cm1"), (wb, "bridge"), (w2, "cm2")):
            child_q = self.reader.get_node(getattr(query, role))
            child_c = self.reader.get_node(getattr(candidate, role))
            if child_q is None or child_c is None:
                raise ScoringError(
                    f"meta-chord {query.id or '?'} has an unresolved child in {role}"
                )
            child_score, child_ok, comp = self._score(child_q, child_c, memo)
            child_components[role] = comp
            all_eligible = all_eligible and child_ok
            a += weight * child_score
        if not all_eligible:
            result = (0.0, False, {"children": child_components})
            memo[key] = result
            return result
        result = (k * a, True, {"children": child_components, "tension_k": k})
        memo[key] = result
        return result


class DictReader:
    """In-memory reader for tests and conformance fixtures."""

    def __init__(
        self,
        nodes: dict[str, RelationRef],
        cm_cosines: dict[tuple[str, str], float] | None = None,
        sketch_cosines: dict[tuple[str, str], float] | None = None,
    ) -> None:
        self.nodes = nodes
        self._cm = cm_cosines or {}
        self._sketch = sketch_cosines or {}

    def get_node(self, relation_id: str) -> RelationRef | None:
        return self.nodes.get(relation_id)

    def cm_cosine(self, cm_x: str, cm_y: str) -> float:
        if cm_x == cm_y:
            return 1.0
        return float(self._cm.get((cm_x, cm_y), self._cm.get((cm_y, cm_x), 0.0)))

    def sketch_cosine(self, rel_x: str, rel_y: str) -> float:
        if rel_x == rel_y:
            return 1.0
        return float(
            self._sketch.get((rel_x, rel_y), self._sketch.get((rel_y, rel_x), 0.0))
        )