"""Fast evaluation of a 1D paired-feature covariance for validation only.

Interpolate each cos(w*t) onto a uniform frequency lattice, sum it on
a regular lag grid by a type-I cosine transform, and interpolate at |xi-xj|.
Very high frequencies are evaluated explicitly. No frequencies are truncated.
"""
from math import factorial

import numpy as np
from numba import njit
from scipy.fft import dct

# For either interpolation, |frequency * step| <= 0.30 radians. The
# 20-point remainder at the centre of the stencil is bounded per cosine by
# 0.30**20 * product((i+0.5)**2 for i=0..9) / 20! < 7e-18.
_COEF = np.array([(-1.)**(19-j)/(factorial(j)*factorial(19-j)) for j in range(20)])
_STEP = 0.30


@njit
def _interpolate(grid, locations, values, spread):
    """Apply equally spaced Lagrange interpolation or its transpose."""
    left = np.empty(20)
    for i in range(len(locations)):
        k = int(locations[i]) - 9
        z = locations[i] - k
        left[0] = 1.
        for j in range(1, 20):
            left[j] = left[j-1] * (z-j+1)
        right = 1.
        total = 0.
        for j in range(19, -1, -1):
            weight = left[j] * right * _COEF[j]
            # cos is even in both frequency and lag.
            if spread:
                grid[abs(k+j)] += weight * values[i]
            else:
                total += weight * grid[abs(k+j)]
            right *= z-j
        if not spread:
            values[i] = total


class CosineGrid:
    """Reusable geometry for a fixed design, with explicit out-of-band terms."""

    def __init__(self, x, size):
        if x.ndim != 2 or x.shape[1] != 1 or size < 256:
            raise ValueError("Expected a one-dimensional design and grid size >= 256")
        self.x = x
        self.i, self.j = np.triu_indices(len(x))
        lag = abs(x[self.i, 0] - x[self.j, 0])
        self.step = _STEP / max(lag.max(), 1.)
        self.position = lag * (size*self.step/np.pi)
        self.limit = int(size * _STEP/np.pi) - 10
        self.size = size

    def covariance(self, omega, amplitude, noise_var):
        freq = abs(omega[:, 0]) / self.step
        power = amplitude**2
        inside = freq <= self.limit
        grid = np.zeros(self.size + 1)
        _interpolate(grid, freq[inside], power[inside], True)
        # DCT-I doubles all interior terms.
        grid[1:-1] *= 0.5
        table = dct(grid, type=1, overwrite_x=True, workers=1)
        vals = np.empty_like(self.position)
        _interpolate(table, self.position, vals, False)
        cov = np.empty((len(self.x), len(self.x)))
        cov[self.i, self.j] = cov[self.j, self.i] = vals
        np.fill_diagonal(cov, cov.diagonal() + noise_var)
        high = np.flatnonzero(~inside & (power > 0))
        for start in range(0, len(high), 512):
            idx = high[start:start+512]
            phase = self.x @ omega[idx].T
            for func in (np.cos, np.sin):
                features = func(phase) * amplitude[idx]
                cov += features @ features.T
        return cov
