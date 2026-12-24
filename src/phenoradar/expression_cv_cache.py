"""Fold-local expression gathers and bounded model reuse for one outer CV run."""

from __future__ import annotations

import json
from collections.abc import Callable
from concurrent.futures import Future
from hashlib import sha256
from threading import Lock

import numpy as np

from phenoradar.glmnet import GlmnetLogisticRegression

_MAX_POSITIVE_BYTES = 256 * 1024**2
_MAX_PATH_BYTES = 64 * 1024**2
_MAX_PATHS = 512
type _Models = list[GlmnetLogisticRegression]


def positive_mask(matrix: np.ndarray) -> np.ndarray | None:
    """Share only a pointwise TPM predicate, never a pooled feature decision."""
    if (
        matrix.dtype != np.float64 or not 0 < matrix.size <= _MAX_POSITIVE_BYTES
        or not np.min(matrix) >= 0 or not np.isfinite(np.max(matrix))
    ):
        return None
    result = matrix > 0
    result.flags.writeable = False
    return result


class ExpressionRows:
    """Training rows in the common raw matrix, with a private optional column gather."""

    def __init__(
        self, matrix: np.ndarray, rows: np.ndarray, positive: np.ndarray | None,
        paths: InnerPathCache,
    ) -> None:
        self.matrix = matrix
        self.rows = rows
        self.positive = positive
        self.paths = paths
        self.shape = (rows.size, matrix.shape[1])
        self.dtype = matrix.dtype
        self._full: np.ndarray | None = None
        self._compact: tuple[np.ndarray, np.ndarray] | None = None

    def full(self) -> np.ndarray:
        if self._full is None:
            self._full = self.matrix[self.rows, :]
        return self._full

    def prepare_columns(self, masks: np.ndarray, training_mask: np.ndarray | None) -> None:
        # This union only controls physical storage. Each fold applies its own mask.
        needed = masks.any(axis=0)
        if training_mask is not None:
            needed |= training_mask
        columns = np.flatnonzero(needed)
        if not 0 < columns.size < self.shape[1] / 2:
            return
        mapping = np.full(self.shape[1], -1, dtype=int)
        mapping[columns] = np.arange(columns.size)
        self._compact = mapping, self.matrix[np.ix_(self.rows, columns)]

    def columns(self, columns: np.ndarray) -> np.ndarray:
        if self._compact is not None:
            mapping, compact = self._compact
            local = mapping[columns]
            if np.all(local >= 0):
                return np.asarray(np.take(compact, local, axis=1))
        return np.asarray(self.matrix[np.ix_(self.rows, columns)])


def training_key(
    rows: np.ndarray, names: list[str], x: np.ndarray, y: np.ndarray,
    weights: np.ndarray | None, pseudocount: float | None,
) -> bytes:
    """Identify the exact ordered inputs to the solver, excluding the holdout."""
    digest = sha256(json.dumps((pseudocount, names), separators=(",", ":")).encode())
    for values in (rows, y, weights, x):
        if values is None:
            digest.update(b"none")
            continue
        digest.update(repr((values.dtype.str, values.shape, values.strides)).encode())
        digest.update(values.ravel(order="K"))
    return digest.digest()


class InnerPathCache:
    """Publish one completed path per key. Never hold the lock during a fit or wait."""

    def __init__(self, repeated_rows: frozenset[bytes] | None = None) -> None:
        self._repeated_rows = repeated_rows
        self._lock = Lock()
        self._entries: dict[tuple[object, ...], Future[_Models]] = {}
        self._reserved = 0

    def may_repeat(self, rows: np.ndarray) -> bool:
        """Only reject one-off rows. A match still requires the full training key."""
        return self._repeated_rows is None or rows.tobytes() in self._repeated_rows

    def get_or_fit(
        self, key: tuple[object, ...], width: int, count: int, fit: Callable[[], _Models],
    ) -> tuple[_Models, bool]:
        # Dense float64 coefficients plus room for estimator metadata.
        estimate = count * (8 * width + 2048)
        with self._lock:
            pending = self._entries.get(key)
            owner = pending is None
            if (
                owner and len(self._entries) < _MAX_PATHS
                and self._reserved + estimate <= _MAX_PATH_BYTES
            ):
                pending = Future()
                self._entries[key] = pending
                self._reserved += estimate
        if pending is None:
            return fit(), False
        if not owner:
            return pending.result(), True
        try:
            models = fit()
        except BaseException as exc:
            pending.set_exception(exc)
            raise
        pending.set_result(models)
        return models, False
