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
