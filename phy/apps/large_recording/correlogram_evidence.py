"""Immutable correlogram products and exact, inexpensive policy projection."""

from dataclasses import dataclass
from enum import Enum

import numpy as np


class Capability(str, Enum):
    EXACT = 'exact'
    PROVEN_ZERO = 'proven-zero'
    MISSING = 'missing-record'
    GRID = 'grid-mismatch'
    POLICY = 'unsupported-policy'


@dataclass(frozen=True)
class CellEvidence:
    raw: np.ndarray | None = None
    correction: np.ndarray | None = None
    radius: int | None = None
    zero_through: int | None = None
    capability: Capability = Capability.EXACT
    message: str = ''

    def __post_init__(self):
        for value in (self.raw, self.correction):
            if value is not None:
                if (
                    not isinstance(value, np.ndarray)
                    or value.ndim != 1
                    or value.dtype != np.dtype('int64')
                    or np.any(value < 0)
                ):
                    raise ValueError('Correlogram evidence requires nonnegative int64 vectors.')
                value.flags.writeable = False
        if self.correction is not None and (
            len(self.correction) % 2 != 1
            or self.raw is None
            or len(self.correction) > len(self.raw)
        ):
            raise ValueError('Invalid compact correlogram correction shape.')

    @property
    def nbytes(self):
        return sum(x.nbytes for x in (self.raw, self.correction) if x is not None)

    def project(self, grid, exclude=False, radius=0):
        if self.raw is None:
            return None, self.capability, self.message
        if len(self.raw) != grid.n_bins:
            raise ValueError('Correlogram evidence does not match query grid.')
        if not exclude:
            return self.raw, Capability.EXACT, ''
        if (self.zero_through is not None and radius <= self.zero_through) or not self.raw.any():
            return self.raw, Capability.PROVEN_ZERO, ''
        if radius >= grid.max_lag:
            result = np.zeros_like(self.raw)
        elif self.correction is not None and radius == self.radius:
            k = len(self.correction) // 2
            source = self.raw[grid.half_bins - k : grid.half_bins + k + 1]
            if np.any(self.correction < 0) or np.any(self.correction > source):
                raise ValueError('Correlogram correction exceeds raw evidence.')
            result = self.raw.copy()
            result[grid.half_bins - k : grid.half_bins + k + 1] -= self.correction
        else:
            return (
                None,
                Capability.POLICY,
                'prepared correction unavailable for this exclusion radius',
            )
        result.flags.writeable = False
        return result, Capability.EXACT, ''
