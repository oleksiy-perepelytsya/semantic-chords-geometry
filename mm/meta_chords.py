"""Structural helpers for L13 chords and recursive L12 meta-chords.

Plan §4.2 (identity), §4.3 (node documents), §5.2-§5.5 (geometry).  This module
holds the profile names, the tension_key derivation, the level/depth mapping,
and the base-chord channel construction shared by S4 and the v2 migration.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from mm.ids import META_COMPOSITION, base_shape_id, meta_chord_id, meta_shape_id
from mm.sketch import Sketch3, SketchN, tension_lift
from mm.vectors import pack_vec, raw_norm_unit

RELATION_BASE_LEVEL = 13

BASE_SKETCH_PROFILE = "tensor3-cm1024-v1"
META_SKETCH_PROFILE = "tensor3-child4096-v1"
BASE_TENSION_SKETCH_PROFILE = "tensor5-cm1024-tau4-v1"
META_TENSION_SKETCH_PROFILE = "tensor5-child4096-tau4-v1"

_TENSION_CHAR = {"+": "p", "-": "m", None: "u"}

__all__ = [
    "RELATION_BASE_LEVEL",
    "BASE_SKETCH_PROFILE",
    "META_SKETCH_PROFILE",
    "BASE_TENSION_SKETCH_PROFILE",
    "META_TENSION_SKETCH_PROFILE",
    "tension_key",
    "relation_level",
    "base_relation_fields",
    "meta_relation_fields",
    "base_sketcher",
    "base_tension_sketcher",
    "base_channels",
    "base_query_units",
    "meta_chord_id",
    "meta_shape_id",
    "base_shape_id",
]


def tension_key(tension: dict[str, str | None] | None) -> str:
    """Encode ``+ -> p``, ``- -> m``, ``null -> u`` in cm1/cm2 order (§4.3)."""
    if not tension:
        return "u,u"
    try:
        return f"{_TENSION_CHAR[tension.get('cm1')]},{_TENSION_CHAR[tension.get('cm2')]}"
    except KeyError as exc:
        raise ValueError(f"invalid tension state {exc.args[0]!r}") from exc


def relation_level(depth: int) -> int:
    """``level = 13 - depth``; depth 0 is a base chord (§4.2)."""
    depth = int(depth)
    level = RELATION_BASE_LEVEL - depth
    if level < 1:
        raise ValueError(f"depth {depth} yields a non-positive level")
    return level


def base_relation_fields(geometry_id: str) -> dict[str, Any]:
    return {
        "depth": 0,
        "level": RELATION_BASE_LEVEL,
        "shape_id": base_shape_id(),
        "geometry_id": geometry_id,
    }


def base_sketcher(config: Any) -> Sketch3:
    base = config.base_sketch or config.sketch
    d = int(base.get("d", config.embedding_dimensions))
    return Sketch3(d, int(base["m"]), [int(s) for s in base["seeds"]])


def base_tension_sketcher(config: Any) -> SketchN:
    profile = config.base_tension_sketch
    if not profile:
        raise ValueError(
            "the tension-aware channel requires an mm-v2 configuration"
        )
    return SketchN(
        [int(dim) for dim in profile["factor_dims"]],
        int(profile["m"]),
        [int(seed) for seed in profile["seeds"]],
    )


def base_channels(
    config: Any,
    cm1: np.ndarray,
    bridge: np.ndarray,
    cm2: np.ndarray,
    tension: dict[str, str | None],
) -> dict[str, Any]:
    """Compute the baseline and tension-aware fields for one base chord.

    Returns the storage fields (raw/norm/unit plus profiles and statuses).  A
    degenerate channel omits its vector field and records a status reason.
    """
    raw, norm, unit, reason = raw_norm_unit(
        base_sketcher(config)(cm1, bridge, cm2)
    )
    fields: dict[str, Any] = {
        "sketch_profile": BASE_SKETCH_PROFILE,
        "sketch_raw": pack_vec(raw),
        "sketch_norm": norm,
        "vector_status": reason or "ready",
    }
    if unit is not None:
        fields["sketch"] = pack_vec(unit)

    tsk = base_tension_sketcher(config)
    raw_t, norm_t, unit_t, reason_t = raw_norm_unit(
        tsk(cm1, bridge, cm2, tension_lift(tension["cm1"]), tension_lift(tension["cm2"]))
    )
    fields.update(
        {
            "tension_sketch_profile": BASE_TENSION_SKETCH_PROFILE,
            "sketch_tension_norm": norm_t,
            "tension_vector_status": reason_t or "ready",
        }
    )
    if unit_t is not None:
        fields["sketch_tension"] = pack_vec(unit_t)
    return fields


def meta_relation_fields(
    geometry_id: str,
    depth: int,
    child_shape_ids: list[str],
) -> dict[str, Any]:
    return {
        "composition": META_COMPOSITION,
        "depth": int(depth),
        "level": relation_level(depth),
        "shape_id": meta_shape_id(child_shape_ids),
        "geometry_id": geometry_id,
    }


def meta_channels(
    config: Any,
    child_units: list[np.ndarray | None],
    child_tension_units: list[np.ndarray | None],
    tension: dict[str, str | None],
) -> dict[str, Any]:
    """Compute both channels for one meta-chord (plan §5.3, §5.5).

    Baseline factors are the three child baseline unit sketches; the
    tension-aware channel factors are the three child tension-aware unit
    sketches plus the parent's own two lifted tensions.  A channel whose child
    vector is unavailable is recorded unavailable, never fabricated.
    """
    if len(child_units) != 3 or len(child_tension_units) != 3:
        raise ValueError("meta_channels needs three ordered child sketches")

    meta_profile = config.meta_sketch
    tension_profile = config.meta_tension_sketch
    if not meta_profile or not tension_profile:
        raise ValueError("meta-chords require an mm-v2 configuration")

    fields: dict[str, Any] = {"sketch_profile": META_SKETCH_PROFILE}
    if any(unit is None for unit in child_units):
        fields["vector_status"] = "unavailable"
        fields["vector_status_reason"] = "missing_child_baseline_sketch"
    else:
        sketcher = SketchN(
            [int(meta_profile["d"])] * 3,
            int(meta_profile["m"]),
            [int(seed) for seed in meta_profile["seeds"]],
        )
        raw, norm, unit, reason = raw_norm_unit(
            sketcher(child_units[0], child_units[1], child_units[2])
        )
        fields["sketch_raw"] = pack_vec(raw)
        fields["sketch_norm"] = norm
        fields["vector_status"] = reason or "ready"
        if unit is not None:
            fields["sketch"] = pack_vec(unit)

    fields["tension_sketch_profile"] = META_TENSION_SKETCH_PROFILE
    if any(unit is None for unit in child_tension_units):
        fields["tension_vector_status"] = "unavailable"
        fields["tension_vector_status_reason"] = "missing_child_tension_sketch"
    else:
        tsk = SketchN(
            [int(dim) for dim in tension_profile["factor_dims"]],
            int(tension_profile["m"]),
            [int(seed) for seed in tension_profile["seeds"]],
        )
        raw_t, norm_t, unit_t, reason_t = raw_norm_unit(
            tsk(
                child_tension_units[0],
                child_tension_units[1],
                child_tension_units[2],
                tension_lift(tension["cm1"]),
                tension_lift(tension["cm2"]),
            )
        )
        fields["sketch_tension_norm"] = norm_t
        fields["tension_vector_status"] = reason_t or "ready"
        if unit_t is not None:
            fields["sketch_tension"] = pack_vec(unit_t)
    return fields


def base_query_units(
    config: Any,
    cm1: np.ndarray,
    bridge: np.ndarray,
    cm2: np.ndarray,
    tension: dict[str, str | None],
) -> dict[str, np.ndarray]:
    """Unit sketches for an ephemeral base-chord query (both channels)."""
    _raw, _norm, unit, _reason = raw_norm_unit(
        base_sketcher(config)(cm1, bridge, cm2)
    )
    tsk = base_tension_sketcher(config)
    _rt, _nt, unit_t, _reason_t = raw_norm_unit(
        tsk(cm1, bridge, cm2, tension_lift(tension["cm1"]), tension_lift(tension["cm2"]))
    )
    units: dict[str, np.ndarray] = {}
    if unit is not None:
        units["sketch"] = unit
    if unit_t is not None:
        units["sketch_tension"] = unit_t
    return units