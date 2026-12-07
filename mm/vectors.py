"""BSON vector storage helpers.

MongoDB's vector search indexes only recognise BSON binary vector subtype 9
(``BinaryVectorDtype.FLOAT32``).  Generic subtype-0 ``binData`` is silently
ignored by mongot, so every stored vector goes through :func:`pack_vec`.
"""

from __future__ import annotations

import hashlib
from typing import Any

import numpy as np
from bson.binary import Binary, BinaryVectorDtype

_DTYPE = np.float32
VECTOR_SUBTYPE = 9
_DTYPE_F32 = BinaryVectorDtype.FLOAT32.value[0]  # 0x27
_DTYPE_I8 = BinaryVectorDtype.INT8.value[0]  # 0x03


def pack_vec(vector: np.ndarray | list[float] | None) -> Binary | None:
    if vector is None:
        return None
    return Binary.from_vector(
        np.asarray(vector, dtype=_DTYPE), dtype=BinaryVectorDtype.FLOAT32
    )


def unpack_vec(blob: Any, dim: int | None = None) -> np.ndarray:
    if isinstance(blob, np.ndarray):
        arr = np.asarray(blob, dtype=_DTYPE)
    elif isinstance(blob, (list, tuple)):
        arr = np.asarray(blob, dtype=_DTYPE)
    elif isinstance(blob, Binary) and blob.subtype == VECTOR_SUBTYPE:
        payload = bytes(blob)
        tag = payload[0]
        data = payload[2:]
        if tag == _DTYPE_F32:
            arr = np.frombuffer(data, dtype=np.float32)
        elif tag == _DTYPE_I8:
            arr = np.frombuffer(data, dtype=np.int8).astype(np.float32)
        else:
            raise ValueError(f"unsupported BSON vector dtype 0x{tag:02x}")
    else:
        arr = np.frombuffer(blob, dtype=_DTYPE)
    if dim is not None:
        arr = arr.reshape(dim)
    return arr


def vector_sha(vector: np.ndarray) -> str:
    return hashlib.sha256(np.asarray(vector, dtype=_DTYPE).tobytes()).hexdigest()


def l2_normalise(vector: np.ndarray) -> np.ndarray:
    arr = np.asarray(vector, dtype=_DTYPE)
    norm = float(np.linalg.norm(arr))
    if not np.isfinite(norm) or norm == 0.0:
        raise ValueError("cannot normalise a zero or non-finite vector")
    return (arr / norm).astype(_DTYPE, copy=False)


#: Minimum norm accepted before a vector is treated as degenerate (plan §5.2).
NORM_FLOOR = 1e-12


def norm_f64(vector: np.ndarray) -> float:
    """L2 norm with a float64 reduction, independent of the input dtype."""
    return float(np.linalg.norm(np.asarray(vector, dtype=np.float64)))


def raw_norm_unit(
    raw: np.ndarray,
    *,
    floor: float = NORM_FLOOR,
    nonfinite_reason: str = "nonfinite_sketch",
    zero_reason: str = "zero_sketch_norm",
) -> tuple[np.ndarray, float, np.ndarray | None, str]:
    """Split a raw vector into stored raw, float64 norm, and float32 unit.

    Returns ``(raw_f32, norm, unit_or_None, reason)``.  ``reason`` is empty when
    a unit vector was produced; otherwise it names the vector-status reason and
    no unit is returned.  A degenerate vector is never divided through and no
    zero vector is fabricated.
    """
    arr = np.asarray(raw, dtype=_DTYPE)
    if not np.isfinite(arr).all():
        return arr, float("nan"), None, nonfinite_reason
    norm = norm_f64(arr)
    if not np.isfinite(norm) or norm < float(floor):
        return arr, norm, None, zero_reason
    unit = (arr / np.float32(norm)).astype(_DTYPE, copy=False)
    return arr, norm, unit, ""


def unit_with_reason(
    raw: np.ndarray,
    *,
    floor: float = NORM_FLOOR,
    nonfinite_reason: str = "nonfinite_embedding",
    zero_reason: str = "zero_norm",
) -> tuple[np.ndarray | None, str]:
    """Return ``(unit_or_None, reason)`` for a vector that needs normalising."""
    _raw, _norm, unit, reason = raw_norm_unit(
        raw,
        floor=floor,
        nonfinite_reason=nonfinite_reason,
        zero_reason=zero_reason,
    )
    return unit, reason
