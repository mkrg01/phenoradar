"""Binary glmnet paths with exact lambda selection and portable fitted models.

Only fitting calls the native core. Prediction and serialization use ordinary
NumPy coefficients, so no R runtime, subprocess, or lambda interpolation is needed.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from glmnet._glmnet import lognet, lsolns, splognet
from scipy import sparse
from scipy.special import expit
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_array, check_is_fitted, check_X_y

from phenoradar.amino_acid_packed import PackedAAMatrix

if TYPE_CHECKING:
    from phenoradar.config.schema import CoefficientConstraint

DEFAULT_LAMBDA = 0.01
DEFAULT_ALPHA = 0.5
DEFAULT_THRESH = 1e-7
DEFAULT_MAXIT = 2_000_000

# Nearby solutions keep warm starts and the native strong screening rule useful.
# A half-decade candidate grid is expanded to ten intervals between candidates.
_MAX_LOG_LAMBDA_STEP = 0.05 * np.log(10.0)
_SPARSE_PATH_CAPACITY = 4096
SPARSE_INDEX_LIMIT = np.iinfo(np.int32).max
_PACKED_WORKING_SET_CSC_BYTES = 1024**3
_COEFFICIENT_BOUNDS = {
    "none": (-np.inf, np.inf),
    "nonnegative": (0.0, np.inf),
    "nonpositive": (-np.inf, 0.0),
}


class GlmnetError(ValueError):
    """Raised when glmnet cannot return the complete requested path."""


def _dense_has_variation(x: np.ndarray) -> bool:
    """Test for any nonconstant column without filtering the solver input."""
    if np.any(np.ptp(x[:, :64], axis=0) > 0):
        return True
    return bool(x.shape[1] > 64 and np.any(np.ptp(x[:, 64:], axis=0) > 0))


def _sparse_has_variation(x: Any) -> bool:
    # This is an existence check, not a per-feature filter. Wide AA designs
    # almost always establish variation in the first few columns. Keep the full
    # check for constant prefixes, implicit/explicit zeros and arbitrary inputs.
    probe = x[:, :64] if x.shape[1] > 64 else x
    if np.any(probe.max(axis=0).toarray() != probe.min(axis=0).toarray()):
        return True
    return bool(x.shape[1] > 64 and np.any(
        x.max(axis=0).toarray() != x.min(axis=0).toarray()
    ))


def _native_lambda_path(targets: np.ndarray) -> np.ndarray:
    """Bridge descending positive targets without rounding or inventing targets.

    Zero stays an exact unregularized endpoint; no logarithmic bridge to zero
    is defined. Single targets are also left alone.
    """
    values: list[float] = []
    for high, low in zip(targets[:-1], targets[1:], strict=True):
        values.append(float(high))
        if low == 0:
            continue
        log_high, log_low = np.log(high), np.log(low)
        # Avoid an extra interval caused solely by roundoff at an exact step.
        intervals = max(1, int(np.ceil((log_high - log_low) / _MAX_LOG_LAMBDA_STEP - 1e-12)))
        interior = np.exp(np.linspace(log_high, log_low, intervals + 1)[1:-1])
        values.extend(float(value) for value in interior if low < value < high)
    values.append(float(targets[-1]))
    # Subnormal floats can round multiple interior points to the same value.
    return np.unique(values)[::-1].copy()


class GlmnetLogisticRegression(ClassifierMixin, BaseEstimator):  # type: ignore[misc]
    """One binary elastic-net model, selected exactly from a glmnet path.

    ``lambda_`` is regularization strength; ``alpha`` is the L1 fraction.
    Input features are already preprocessed: internal standardization is disabled.
    ``n_iter_`` records coordinate passes including internal warm-start points.
    ``path_length_`` counts distinct requested lambdas; ``native_path_length_``
    counts native fits, including those intermediate points (zero for a
    constant design that needs no native fit).
    """

    def __init__(
        self,
        *,
        lambda_: float = DEFAULT_LAMBDA,
        alpha: float = DEFAULT_ALPHA,
        thresh: float = DEFAULT_THRESH,
        maxit: int = DEFAULT_MAXIT,
        penalty_factor: np.ndarray | None = None,
        coefficient_constraint: CoefficientConstraint = "none",
    ) -> None:
        self.lambda_ = lambda_
        self.alpha = alpha
        self.thresh = thresh
        self.maxit = maxit
        self.penalty_factor = penalty_factor
        self.coefficient_constraint = coefficient_constraint

    def fit(
        self, X: Any, y: np.ndarray, sample_weight: np.ndarray | None = None
    ) -> GlmnetLogisticRegression:
        model = fit_glmnet_path(
            X,
            y,
            [self.lambda_],
            alpha=self.alpha,
            thresh=self.thresh,
            maxit=self.maxit,
            sample_weight=sample_weight,
            penalty_factor=self.penalty_factor,
            coefficient_constraint=self.coefficient_constraint,
        )[0]
        self.__dict__.pop("used_working_set_", None)
        self.__dict__.update(model.__dict__)
        return self

    def decision_function(self, X: Any) -> np.ndarray:
        check_is_fitted(self, ["coef_", "intercept_", "n_features_in_"])
        if isinstance(X, PackedAAMatrix):
            _check_packed_width(X, self.n_features_in_)
            columns = np.flatnonzero(self.coef_)
            return np.asarray(X[:, columns] @ self.coef_[columns] + self.intercept_)
        x = check_array(X, accept_sparse="csc", dtype=np.float64, ensure_min_features=0)
        return self._decision_from_validated(x)

    def _decision_from_validated(self, x: Any) -> np.ndarray:
        if x.shape[1] != self.n_features_in_:
            raise ValueError(f"Expected {self.n_features_in_} features, got {x.shape[1]}")
        return np.asarray(x @ self.coef_ + self.intercept_, dtype=float).reshape(-1)

    def predict_proba(self, X: Any) -> np.ndarray:
        positive = expit(self.decision_function(X))
        return np.column_stack((1.0 - positive, positive))

    def predict(self, X: Any) -> np.ndarray:
        return np.asarray(self.decision_function(X) >= 0, dtype=int)


class _CompactGlmnetModel(GlmnetLogisticRegression):
    """Transient CV solution; expand only when a caller explicitly requests coef_."""

    @property
    def coef_(self) -> np.ndarray:
        values = np.zeros(self.n_features_in_)
        values[self.coefficient_indices_] = self.coefficient_values_
        return values

    def fit(self, X: Any, y: np.ndarray, sample_weight: np.ndarray | None = None
            ) -> _CompactGlmnetModel:
        model = fit_glmnet_path(
            X, y, [self.lambda_], alpha=self.alpha, thresh=self.thresh, maxit=self.maxit,
            sample_weight=sample_weight, penalty_factor=self.penalty_factor,
            coefficient_constraint=self.coefficient_constraint,
            compact_coefficients=True, compute_kkt=False,
        )[0]
        self.__dict__.pop("used_working_set_", None)
        self.__dict__.update(model.__dict__)
        return self

    def decision_function(self, X: Any) -> np.ndarray:
        if isinstance(X, PackedAAMatrix):
            _check_packed_width(X, self.n_features_in_)
            return np.asarray(X[:, self.coefficient_indices_] @ self.coefficient_values_
                              + self.intercept_)
        x = check_array(X, accept_sparse="csc", dtype=np.float64, ensure_min_features=0)
        if x.shape[1] != self.n_features_in_:
            raise ValueError(f"Expected {self.n_features_in_} features, got {x.shape[1]}")
        if self.n_features_in_ < 100_000:
            return np.asarray(x @ self.coef_ + self.intercept_, dtype=float).reshape(-1)
        return np.asarray(x[:, self.coefficient_indices_] @ self.coefficient_values_
                          + self.intercept_, dtype=float).reshape(-1)


def fit_glmnet_path(
    x: Any,
    y: np.ndarray,
    lambdas: Sequence[float],
    *,
    alpha: float = DEFAULT_ALPHA,
    thresh: float = DEFAULT_THRESH,
    maxit: int = DEFAULT_MAXIT,
    sample_weight: np.ndarray | None = None,
    penalty_factor: np.ndarray | None = None,
    coefficient_constraint: CoefficientConstraint = "none",
    compute_kkt: bool | Literal["last"] = True,
    copy_x: bool = True,
    compact_coefficients: bool = False,
) -> list[GlmnetLogisticRegression]:
    """Fit one descending path; return independent models in requested order.

    The low-level entry points avoid the Python wrapper's interpolation and
    first-lambda extrapolation, and preserve the native convergence status.
    Explicit lambdas disable automatic path truncation in the glmnet core.
    Intermediate positive lambdas improve warm starts on coarse candidate grids;
    only exact requested models are extracted, scored, or returned.

    With compute_kkt="last", attach the post-fit residual only to the last
    requested model. Native convergence and working-set checks are unchanged.
    """
    if coefficient_constraint not in _COEFFICIENT_BOUNDS:
        raise GlmnetError(f"Unknown coefficient constraint: {coefficient_constraint!r}")
    if compact_coefficients and compute_kkt:
        raise GlmnetError("Compact CV solutions do not compute KKT diagnostics")
    if compute_kkt and not copy_x:
        raise GlmnetError("KKT diagnostics require an unmodified training matrix")
    requested = np.asarray(lambdas, dtype=float)
    if (
        requested.ndim != 1
        or requested.size == 0
        or not np.isfinite(requested).all()
        or np.any(requested < 0)
    ):
        raise GlmnetError("lambda must contain finite, nonnegative values")
    if not np.isfinite(alpha) or not 0 <= alpha <= 1:
        raise GlmnetError("alpha must be a finite number in [0, 1]")
    if not np.isfinite(thresh) or thresh <= 0:
        raise GlmnetError("thresh must be a finite number > 0")
    if isinstance(maxit, bool) or not isinstance(maxit, (int, np.integer)) or maxit < 1:
        raise GlmnetError("maxit must be a positive integer")
    if isinstance(x, PackedAAMatrix):
        # The internal encoder guarantees finite matrix values and canonical columns.
        _, y = check_X_y(np.empty((x.shape[0], 1)), y, ensure_min_samples=2,
                         ensure_all_finite=False)
        if not x.shape[1]:
            raise GlmnetError("Packed AA training requires at least one feature")
    else:
        x, y = check_X_y(x, y, accept_sparse="csc", dtype=np.float64, ensure_min_samples=2)
    if not np.array_equal(np.unique(y), [0, 1]):
        raise GlmnetError("glmnet requires both binary labels 0 and 1")
    weights = np.ones(len(y)) if sample_weight is None else np.asarray(sample_weight, dtype=float)
    if (
        weights.shape != y.shape
        or not np.isfinite(weights).all()
        or np.any(weights < 0)
        or not np.any(weights > 0)
    ):
        raise GlmnetError("sample_weight must be finite, nonnegative, and have positive total")
    positive = weights > 0
    if not np.all(positive):
        x = x.select_rows(positive) if isinstance(x, PackedAAMatrix) else x[positive]
        y, weights = y[positive], weights[positive]
    if not np.array_equal(np.unique(y), [0, 1]):
        raise GlmnetError("Both classes must have positive sample weight")
    # Normalizing first prevents overflow when forming the weighted responses.
    weights = weights / weights.max()
    weights /= weights.sum()
    n, p = x.shape
    # Keep the default penalty scalar until a native fit needs a writable copy.
    # The oversized solver only materializes the factors of its working columns.
    if penalty_factor is None:
        factors = np.broadcast_to(1.0, (p,))
        factor_mean = 1.0
    else:
        factors = np.asarray(penalty_factor, dtype=float)
        if factors.shape != (p,) or not np.isfinite(factors).all() or np.any(factors <= 0):
            raise GlmnetError(
                "penalty_factor must have one finite, strictly positive value per feature"
            )
        # The native core rescales factors to sum to p. Compensate lambda so the
        # public objective remains loss + lambda * sum(factor_j * penalty(beta_j)).
        factor_mean = float(np.mean(factors))
        if not np.isfinite(factor_mean) or factor_mean <= 0:
            raise GlmnetError("penalty_factor mean must be finite and positive")
    path = np.unique(requested)[::-1].copy()
    if isinstance(x, PackedAAMatrix):
        expanded_bytes = x.nnz * 12 + (p + 1) * 4
        if (x.nnz >= SPARSE_INDEX_LIMIT or
                (alpha > 0 and path[-1] > 0 and
                 expanded_bytes >= _PACKED_WORKING_SET_CSC_BYTES)):
            return _fit_oversized_path(
                x, y, weights, factors, requested, path, alpha=alpha, thresh=thresh, maxit=maxit,
                keep_factors=penalty_factor is not None, compute_kkt=compute_kkt,
                compact_coefficients=compact_coefficients,
                coefficient_constraint=coefficient_constraint,
            )
        x = x.to_csc()
    if sparse.issparse(x):
        x = sparse.csc_matrix(x, copy=False)
        if not x.has_canonical_format:
            x = x.copy()
            x.sum_duplicates()
            x.sort_indices()
        if max(*x.shape, x.nnz) >= SPARSE_INDEX_LIMIT:
            if max(x.shape) >= SPARSE_INDEX_LIMIT:
                raise GlmnetError("Sparse matrix dimensions exceed glmnet's 32-bit index limit")
            return _fit_oversized_path(
                x, y, weights, factors, requested, path, alpha=alpha, thresh=thresh, maxit=maxit,
                keep_factors=penalty_factor is not None, compute_kkt=compute_kkt,
                compact_coefficients=compact_coefficients,
                coefficient_constraint=coefficient_constraint,
            )
        variable = _sparse_has_variation(x)
    else:
        variable = _dense_has_variation(x)

    if not variable:
        # The native solver rejects all-constant designs; the exact optimum is
        # an unpenalized intercept with all coefficients zero.
        prevalence = float(weights @ y)
        intercepts = np.full(len(path), np.log(prevalence / (1 - prevalence)))
        coefficients = (np.empty((0, len(path))) if compact_coefficients
                        else np.zeros((p, len(path))))
        compact = [(np.empty(0, dtype=np.int64), np.empty(0)) for _ in path]
        passes = 0
        native_path_length = 0
    else:
        native_path = _native_lambda_path(path) * factor_mean
        if not np.isfinite(native_path).all():
            raise GlmnetError("penalty_factor produces non-finite native lambdas")
        native_path_length = len(native_path)
        response = np.array(np.column_stack((y, 1 - y)) * weights[:, None], order="F")
        offset = np.zeros((n, 2), order="F")
        excluded = np.array([0], dtype=np.int32)
        penalties = factors.copy()
        lower, upper = _COEFFICIENT_BOUNDS[coefficient_constraint]
        bounds = np.array([np.full(p, lower), np.full(p, upper)], order="F")
        options = dict(ne=p + 1, nlam=native_path_length, isd=0, intr=1, maxit=int(maxit), kopt=0)
        if sparse.issparse(x):
            # nx bounds the compressed coefficient buffer, never the search space.
            # Retry from fresh response/offset arrays if the native active set fills it.
            capacity = min(p, _SPARSE_PATH_CAPACITY)
            indptr, indices = x.indptr + 1, x.indices + 1
            while True:
                result = splognet(
                    alpha, n, p, 1, x.data, indptr, indices,
                    response.copy(order="F"), offset.copy(order="F"),
                    excluded, penalties, bounds, p + 1, capacity, 1.0, native_path, thresh,
                    nlam=native_path_length, isd=0, intr=1, maxit=int(maxit), kopt=0,
                )
                if result[-1] >= -10000 or capacity == p:
                    break
                capacity = min(p, max(capacity + 1, capacity * 2))
                del result
        else:
            result = lognet(
                alpha,
                1,
                (np.array(x, dtype=float, order="F", copy=True) if copy_x
                 else np.asfortranarray(x, dtype=float)),
                response,
                offset,
                excluded,
                penalties,
                bounds,
                p,
                1.0,
                native_path,
                thresh,
                **options,
            )
        count, intercepts_raw, compressed, indices, sizes, _, _, returned, passes, error = result
        if error != 0 or count != native_path_length:
            detail = "Increase maxit." if error < 0 else "Check the training data and weights."
            raise GlmnetError(
                f"glmnet did not complete the requested lambda path "
                f"({count}/{native_path_length} native models, including warm-start points; "
                f"error={error}). {detail}"
            )
        if not np.allclose(returned[:count], native_path, rtol=1e-12, atol=0):
            raise GlmnetError("glmnet returned unexpected lambda values")
        target_indices = np.searchsorted(-native_path, -path * factor_mean)
        # Discard auxiliary solutions before expanding compressed coefficients.
        if compact_coefficients:
            compact = []
            for target in target_indices:
                count = int(sizes[target])
                cols = np.asarray(indices[:count], dtype=np.int64) - 1
                values = np.asarray(compressed[:count, 0, target])
                keep = values != 0
                cols, values = cols[keep], values[keep]
                order = np.argsort(cols)
                compact.append((cols[order], values[order]))
            coefficients = np.empty((0, len(path)))
        else:
            coefficients = np.asarray(
                lsolns(p, compressed[:, :, target_indices], indices, sizes[target_indices])[:, 0, :]
            )
        intercepts = np.asarray(intercepts_raw[0, target_indices])
    if not np.isfinite(coefficients).all() or not np.isfinite(intercepts).all():
        raise GlmnetError("glmnet returned nonfinite coefficients")
    if compact_coefficients and any(not np.isfinite(values).all() for _, values in compact):
        raise GlmnetError("glmnet returned nonfinite coefficients")

    shared_penalties = None
    if compact_coefficients and penalty_factor is not None:
        shared_penalties = factors.copy()
        shared_penalties.flags.writeable = False
    models = []
    for position, strength in enumerate(requested):
        index = int(np.flatnonzero(path == strength)[0])
        model = (_CompactGlmnetModel if compact_coefficients else GlmnetLogisticRegression)(
            lambda_=float(strength), alpha=alpha, thresh=thresh, maxit=int(maxit),
            penalty_factor=(shared_penalties if compact_coefficients else
                            None if penalty_factor is None else factors.copy()),
            coefficient_constraint=coefficient_constraint,
        )
        if compact_coefficients:
            model.coefficient_indices_, model.coefficient_values_ = compact[index]
        else:
            model.coef_ = coefficients[:, index].copy()
        model.intercept_ = float(intercepts[index])
        model.classes_ = np.array([0, 1])
        model.n_features_in_ = p
        model.n_iter_ = int(passes)
        model.path_length_ = len(path)
        model.native_path_length_ = native_path_length
        model.converged_ = True
        if compute_kkt and (compute_kkt != "last" or position == requested.size - 1):
            residual = weights * (expit(x @ model.coef_ + model.intercept_) - y)
            gradient = (
                np.asarray(x.T @ residual).reshape(-1)
                + strength * (1 - alpha) * factors * model.coef_
            )
            active = model.coef_ != 0
            # At a bound, a zero coefficient can move only in the feasible direction.
            if coefficient_constraint == "nonnegative":
                zero_gradient = -gradient
            elif coefficient_constraint == "nonpositive":
                zero_gradient = gradient
            else:
                zero_gradient = np.abs(gradient)
            subgradient = np.maximum(zero_gradient - strength * alpha * factors, 0)
            subgradient[active] = np.abs(
                gradient[active] + strength * alpha * factors[active] * np.sign(model.coef_[active])
            )
            model.kkt_residual_ = float(subgradient.sum() + abs(residual.sum()))
        models.append(model)
    return models


def _fit_oversized_path(
    x: Any, y: np.ndarray, weights: np.ndarray, factors: np.ndarray,
    requested: np.ndarray, path: np.ndarray, *, alpha: float, thresh: float, maxit: int,
    keep_factors: bool, compute_kkt: bool | Literal["last"], compact_coefficients: bool,
    coefficient_constraint: CoefficientConstraint,
) -> list[GlmnetLogisticRegression]:
    if coefficient_constraint != "none":
        raise GlmnetError("Coefficient constraints are unsupported for oversized sparse models")
    from phenoradar.glmnet_working_set import solve_working_set

    solutions = {}
    shared = factors.copy() if keep_factors and compact_coefficients else None
    if shared is not None:
        shared.flags.writeable = False
    for strength, solution in zip(path, solve_working_set(
        x, y, weights, factors, path, alpha=alpha, thresh=thresh, maxit=maxit,
    ), strict=True):
        solutions[float(strength)] = solution
    models = []
    for position, strength in enumerate(requested):
        solution = solutions[float(strength)]
        intercept, columns, coef, passes, fits, kkt = solution
        model = (_CompactGlmnetModel if compact_coefficients else GlmnetLogisticRegression)(
            lambda_=float(strength), alpha=alpha, thresh=thresh, maxit=maxit,
            penalty_factor=(shared if compact_coefficients else
                            factors.copy() if keep_factors else None),
        )
        if isinstance(model, _CompactGlmnetModel):
            model.coefficient_indices_, model.coefficient_values_ = columns.copy(), coef.copy()
        else:
            model.coef_ = np.zeros(x.shape[1])
            model.coef_[columns] = coef
        model.intercept_ = intercept
        model.classes_ = np.array([0, 1])
        model.n_features_in_ = x.shape[1]
        model.n_iter_ = passes
        model.path_length_ = len(path)
        model.native_path_length_ = fits
        model.converged_ = True
        model.used_working_set_ = True
        if compute_kkt and (compute_kkt != "last" or position == requested.size - 1):
            model.kkt_residual_ = kkt
        models.append(model)
    return models


def _check_packed_width(x: PackedAAMatrix, p: int) -> None:
    if x.shape[1] != p:
        raise ValueError(f"Expected {p} features, got {x.shape[1]}")


def predict_glmnet_path(
    models: Sequence[GlmnetLogisticRegression], x: Any,
) -> list[np.ndarray]:
    """Share validation across dense path models and prune exact zeros on wide paths."""
    if not models:
        return []
    if (
        isinstance(x, np.ndarray) and x.ndim == 2 and x.shape[1] < 100_000
        and all(type(m) is GlmnetLogisticRegression for m in models)
    ):
        # Keep the same per-model dot products and summation order as predict_proba.
        values = check_array(x, accept_sparse="csc", dtype=np.float64, ensure_min_features=0)
        probabilities = []
        for model in models:
            check_is_fitted(model, ["coef_", "intercept_", "n_features_in_"])
            probabilities.append(expit(model._decision_from_validated(values)))
        return probabilities

    from phenoradar.amino_acid_prediction import DeferredAAValidation

    p = models[0].n_features_in_
    if isinstance(x, DeferredAAValidation):
        compact = [model for model in models if isinstance(model, _CompactGlmnetModel)]
        if len(compact) != len(models) or any(m.n_features_in_ != x.shape[1] for m in models):
            raise ValueError("Deferred AA validation requires a matching compact glmnet path")
        return x.predict(compact)
    if isinstance(x, PackedAAMatrix):
        return [model.predict_proba(x)[:, 1] for model in models]
    if p < 100_000:
        return [model.predict_proba(x)[:, 1] for model in models]
    if all(isinstance(model, _CompactGlmnetModel) for model in models):
        values = check_array(x, accept_sparse="csc", dtype=np.float64, ensure_min_features=0)
        if values.shape[1] != p or any(m.n_features_in_ != p for m in models):
            raise ValueError("glmnet path prediction feature counts do not match")
        columns = np.unique(np.concatenate([m.coefficient_indices_ for m in models]))
        selected = values[:, columns]
        result = []
        for model in models:
            coefficients = np.zeros(len(columns))
            coefficients[np.searchsorted(columns, model.coefficient_indices_)] = (
                model.coefficient_values_
            )
            result.append(expit(np.asarray(selected @ coefficients).reshape(-1) + model.intercept_))
        return result
    values = check_array(x, accept_sparse="csc", dtype=np.float64, ensure_min_features=0)
    if values.shape[1] != p or any(m.n_features_in_ != p for m in models):
        raise ValueError("glmnet path prediction feature counts do not match")
    active = np.zeros(p, dtype=bool)
    for model in models:
        active |= model.coef_ != 0
    columns = np.flatnonzero(active)
    if len(columns) > p // 4:
        return [expit(np.asarray(values @ m.coef_).reshape(-1) + m.intercept_) for m in models]
    selected = values[:, columns]
    return [expit(np.asarray(selected @ m.coef_[columns]).reshape(-1) + m.intercept_)
            for m in models]
