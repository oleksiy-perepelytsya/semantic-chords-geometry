"""TensorSketch primitives for L13 chords and recursive meta-chords.

A chord sketch approximates the feature map of the ordered Kronecker product
``a ⊗ b ⊗ c`` and, on the tension-aware channel,
``a ⊗ b ⊗ c ⊗ φ(t1) ⊗ φ(t2)``.  No dense tensor is materialised: one
independent CountSketch map is applied per factor, the mapped factors are
multiplied in the frequency domain, and the product is transformed back to an
``m``-dimensional vector.

``Sketch3`` is the deployed baseline operator and is kept byte-for-byte
compatible.  ``SketchN`` generalises it to any number of ordered factors, which
the tension-aware channel and recursive meta-chords use.
"""

from __future__ import annotations

import hashlib
from typing import Sequence

import numpy as np

TENSION_GEOMETRY = "tau2-tensor-square-v1"

#: φ = τ ⊗ τ in fixed row-major order, with τ(+)=(1,0), τ(-)=(0,1),
#: τ(null)=(1/√2, 1/√2).  All four-vectors are unit norm.
TENSION_LIFT: dict[str | None, tuple[float, float, float, float]] = {
    "+": (1.0, 0.0, 0.0, 0.0),
    "-": (0.0, 0.0, 0.0, 1.0),
    None: (0.5, 0.5, 0.5, 0.5),
}


def tension_lift(state: str | None) -> np.ndarray:
    """Return the unit lift ``φ(state)`` in R^4 for the tension basis."""
    try:
        values = TENSION_LIFT[state]
    except KeyError as exc:
        raise ValueError(f"invalid tension state {state!r}") from exc
    return np.asarray(values, dtype=np.float32)


class CountSketch:
    """Sparse Johnson-Lindenstrauss / CountSketch map ``R^d -> R^m``."""

    def __init__(self, d: int, m: int, seed: int) -> None:
        rng = np.random.default_rng(seed)
        self.h = rng.integers(0, m, size=d, dtype=np.int64)
        self.s = rng.choice(
            np.array([-1.0, 1.0], dtype=np.float32), size=d
        ).astype(np.float32, copy=False)
        self.m = int(m)
        self.seed: int | None = int(seed)

    @classmethod
    def from_arrays(
        cls, h: Sequence[int], s: Sequence[float], *, m: int
    ) -> "CountSketch":
        """Build a map from explicit hash/sign arrays.

        Used by the conformance oracles and by geometry pinning; production
        maps are generated from seeds.
        """
        h_arr = np.asarray(h, dtype=np.int64)
        s_arr = np.asarray(s, dtype=np.float32)
        if h_arr.ndim != 1 or s_arr.ndim != 1:
            raise ValueError("h and s must be one-dimensional")
        if h_arr.shape != s_arr.shape:
            raise ValueError("h and s must have the same length")
        if np.any(h_arr < 0) or np.any(h_arr >= int(m)):
            raise ValueError(f"h entries must be in [0, {int(m)})")
        obj = cls.__new__(cls)
        obj.h = h_arr
        obj.s = s_arr
        obj.m = int(m)
        obj.seed = None
        return obj

    @property
    def d(self) -> int:
        return int(self.h.shape[0])

    def fingerprint(self) -> str:
        """Stable hash of this map's arrays, for ``geometry_id`` pinning."""
        digest = hashlib.sha256()
        digest.update(int(self.m).to_bytes(8, "little"))
        digest.update(np.asarray(self.h, dtype="<i8").tobytes())
        digest.update(np.asarray(self.s, dtype="<f4").tobytes())
        return "sha256:" + digest.hexdigest()

    def __call__(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float32)
        if x.shape[-1] != self.d:
            raise ValueError(
                f"expected a factor of length {self.d}, got {x.shape[-1]}"
            )
        if x.ndim == 1:
            out = np.zeros(self.m, dtype=np.float32)
            np.add.at(out, self.h, self.s * x)
            return out
        out = np.empty(x.shape[:-1] + (self.m,), dtype=np.float32)
        for index in np.ndindex(x.shape[:-1]):
            out[index] = self(x[index])
        return out


class SketchN:
    """Ordered tensor sketch with one independent map per factor."""

    def __init__(
        self, factor_dims: Sequence[int], m: int, seeds: Sequence[int]
    ) -> None:
        if len(factor_dims) != len(seeds):
            raise ValueError(
                "SketchN needs one seed per factor dimension"
            )
        self.m = int(m)
        self.factor_dims = tuple(int(dim) for dim in factor_dims)
        self.maps = [
            CountSketch(d, self.m, int(seed))
            for d, seed in zip(self.factor_dims, seeds, strict=True)
        ]

    @classmethod
    def from_maps(
        cls, maps: Sequence[CountSketch], *, m: int
    ) -> "SketchN":
        """Build a sketcher from explicit maps (oracles, pinned geometry)."""
        map_list = list(maps)
        if not map_list:
            raise ValueError("SketchN needs at least one map")
        if any(int(mp.m) != int(m) for mp in map_list):
            raise ValueError("all maps must share the output dimension m")
        obj = cls.__new__(cls)
        obj.m = int(m)
        obj.factor_dims = tuple(mp.d for mp in map_list)
        obj.maps = map_list
        return obj

    def fingerprint(self) -> str:
        """Stable hash of the output dimension and every factor map."""
        digest = hashlib.sha256()
        digest.update(int(self.m).to_bytes(8, "little"))
        for mp in self.maps:
            digest.update(mp.fingerprint().encode("ascii"))
            digest.update(b"\0")
        return "sha256:" + digest.hexdigest()

    def __call__(self, *factors: np.ndarray) -> np.ndarray:
        if len(factors) != len(self.maps):
            raise ValueError(
                f"expected {len(self.maps)} factors, got {len(factors)}"
            )
        spectra = [
            np.fft.rfft(mp(np.asarray(factor, dtype=np.float32)))
            for mp, factor in zip(self.maps, factors, strict=True)
        ]
        product = spectra[0]
        for spectrum in spectra[1:]:
            product = product * spectrum
        return np.fft.irfft(product, n=self.m).astype(np.float32)


class Sketch3:
    """Three-way tensor sketch with one independent map per role.

    Retained as the deployed baseline operator; output is identical to the
    original implementation (``SketchN`` with three factors of equal size).
    """

    def __init__(self, d: int, m: int, seeds: Sequence[int]) -> None:
        if len(seeds) != 3:
            raise ValueError("Sketch3 needs exactly three seeds")
        self._sketch = SketchN([d, d, d], m, seeds)
        self.m = self._sketch.m
        self.maps = self._sketch.maps

    def fingerprint(self) -> str:
        return self._sketch.fingerprint()

    def __call__(
        self, cm1: np.ndarray, bridge: np.ndarray, cm2: np.ndarray
    ) -> np.ndarray:
        return self._sketch(cm1, bridge, cm2)