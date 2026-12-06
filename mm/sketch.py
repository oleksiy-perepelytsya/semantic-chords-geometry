"""Three-way CountSketch tensor sketch for L13 chord vectors.

The dense object is ``a ⊗ b ⊗ c`` of size ``d³``.  The sketch never allocates
it: three independent CountSketch maps are applied to the factors, multiplied
in the frequency domain, and transformed back to an ``m``-dimensional vector.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np


class CountSketch:
    """Sparse Johnson-Lindenstrauss / CountSketch map ``R^d -> R^m``."""

    def __init__(self, d: int, m: int, seed: int) -> None:
        rng = np.random.default_rng(seed)
        self.h = rng.integers(0, m, size=d, dtype=np.int64)
        self.s = rng.choice(
            np.array([-1.0, 1.0], dtype=np.float32), size=d
        ).astype(np.float32, copy=False)
        self.m = int(m)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float32)
        if x.ndim == 1:
            out = np.zeros(self.m, dtype=np.float32)
            np.add.at(out, self.h, self.s * x)
            return out
        out = np.empty(x.shape[:-1] + (self.m,), dtype=np.float32)
        for index in np.ndindex(x.shape[:-1]):
            out[index] = self(x[index])
        return out


class Sketch3:
    """Three-way tensor sketch with one independent map per role."""

    def __init__(self, d: int, m: int, seeds: Sequence[int]) -> None:
        if len(seeds) != 3:
            raise ValueError("Sketch3 needs exactly three seeds")
        self.m = int(m)
        self.maps = [CountSketch(d, m, int(seed)) for seed in seeds]

    def __call__(
        self, cm1: np.ndarray, bridge: np.ndarray, cm2: np.ndarray
    ) -> np.ndarray:
        c1, c2, c3 = self.maps
        fa = np.fft.rfft(c1(cm1))
        fb = np.fft.rfft(c2(bridge))
        fc = np.fft.rfft(c3(cm2))
        return np.fft.irfft(fa * fb * fc, n=self.m).astype(np.float32)
