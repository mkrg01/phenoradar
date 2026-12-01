"""Training-only affine shifts and memory-bounded CSC encoding for AA models."""
from __future__ import annotations

from contextlib import ExitStack
from tempfile import TemporaryFile
from typing import Any

import numpy as np
from scipy import sparse

from phenoradar.amino_acid import AATransform, AlignmentStore, fit_amino_acid
from phenoradar.amino_acid_encoding import EncodedBlock, FoldEncoding
from phenoradar.amino_acid_resources import matrix_buffer_limit, record_sparse_usage
from phenoradar.config.schema import AminoAcidConfig
from phenoradar.glmnet import SPARSE_INDEX_LIMIT


def modal_shift(values: np.ndarray) -> np.ndarray:
    """Choose an exact column mode; no rounding, thresholding or label access."""
    result = np.empty(values.shape[1], dtype=values.dtype)
    majority = np.zeros(values.shape[1], dtype=bool)
    if len(values):
        candidate = values[0]
        # A strict majority is the unique mode. Keep signed-zero columns on the
        # original sort path so even their zero sign and tie rules are preserved.
        majority = ((candidate != 0)
                    & (np.count_nonzero(values == candidate, axis=0) > len(values) // 2))
        result[majority] = -candidate[majority]
    if majority.all():
        return result
    ordered = np.sort(values[:, ~majority], axis=0)
    rows = np.arange(len(ordered))[:, None]
    starts = np.zeros(ordered.shape, dtype=np.int64)
    starts[1:] = np.where(ordered[1:] != ordered[:-1], rows[1:], 0)
    np.maximum.accumulate(starts, axis=0, out=starts)
    lengths = rows - starts + 1
    ends = np.argmax(lengths, axis=0)
    result[~majority] = -ordered[ends, np.arange(ordered.shape[1])]
    return result


class SparseFoldEncoding(FoldEncoding):
    """Build shifted CSC blocks without materializing a dense fold matrix.

    The returned design is Z=X+c. Every target uses c learned from training
    rows, including duplicated sampling rows. Fitted intercepts return to the
    original centered basis via b_X=b_Z+c@beta before saving or interpretation.
    """

    def __init__(self, groups: list[list[str]], training: list[str], *,
                 buffer_bytes: int = 0) -> None:
        self.groups, self.training_species = groups, training
        self.species = list(dict.fromkeys(s for group in [training, *groups] for s in group))
        lookup = {s: i for i, s in enumerate(self.species)}
        self.rows = [np.array([lookup[s] for s in group], dtype=int) for group in groups]
        self.training = np.array([lookup[s] for s in training], dtype=int)
        self.stack = ExitStack()
        self.handles: list[list[Any] | None] = [None for _ in groups]
        self.memory_limit = buffer_bytes
        self._buffers: list[list[bytearray]] | None = (
            [[bytearray() for _ in range(3)] for _ in groups] if buffer_bytes else None
        )
        self._buffered_bytes = 0
        self.nonzero = [0] * len(groups)
        self.width = 0
        self.shifts: list[np.ndarray] = []

    def fork(self) -> SparseFoldEncoding:
        return SparseFoldEncoding(self.groups, self.training_species, buffer_bytes=64 * 1024**2)

    def block(self) -> EncodedBlock:
        return EncodedBlock(self.matrices(), self.shift)

    def _write_arrays(self, index: int, arrays: list[np.ndarray]) -> None:
        handles = self.handles[index]
        if handles is None:
            handles = [self.stack.enter_context(TemporaryFile(  # noqa: SIM115
                prefix="phenoradar_aa_csc_")) for _ in range(3)]
            self.handles[index] = handles
        for handle, array in zip(handles, arrays, strict=True):
            handle.write(memoryview(np.ascontiguousarray(array)))

    def _append_csc(self, index: int, data: np.ndarray,
                    rows: np.ndarray, ends: np.ndarray) -> None:
        count = self.nonzero[index] + len(data)
        # Local column counts fit in int32 even when cumulative offsets do not.
        arrays = [data, np.asarray(rows, dtype=np.int32),
                  np.diff(ends, prepend=0).astype(np.int32)]
        if self._buffers is not None:
            buffers = self._buffers[index]
            projected = self._buffered_bytes + sum(
                max(buf.__alloc__(), (len(buf) + a.nbytes) * 9 // 8 + 16) - buf.__alloc__()
                for buf, a in zip(buffers, arrays, strict=True)
            )
            if projected > self.memory_limit:
                for i, existing in enumerate(self._buffers):
                    self._write_arrays(i, [np.frombuffer(buf, dtype=dtype) for buf, dtype
                                          in zip(existing, [np.float64, np.int32, np.int32],
                                                 strict=True)])
                self._buffers = None
        if self._buffers is None:
            self._write_arrays(index, arrays)
        else:
            buffers = self._buffers[index]
            before = sum(buf.__alloc__() for buf in buffers)
            for buf, array in zip(buffers, arrays, strict=True):
                buf.extend(memoryview(np.ascontiguousarray(array)).cast("B"))
            self._buffered_bytes += sum(buf.__alloc__() for buf in buffers) - before
        self.nonzero[index] = count

    def extend(self, block: EncodedBlock) -> None:
        assert block.shift is not None
        for i, matrix in enumerate(block.matrices):
            self._append_csc(i, matrix.data, matrix.indices, matrix.indptr[1:])
        self.shifts.append(block.shift)
        self.width += len(block.shift)

    def append(self, values: np.ndarray) -> None:
        if not values.shape[1]:
            return
        shift = modal_shift(self._selected(values, self.training))
        self.shifts.append(shift)
        for i, rows in enumerate(self.rows):
            # Transposed blocks enumerate nonzeros in CSC order directly, without
            # a COO conversion, column sort, or whole-OG dense assembly.
            shifted = (self._selected(values, rows) + shift).T
            columns, indices = np.nonzero(shifted)
            ends = np.cumsum(np.bincount(columns, minlength=values.shape[1]), dtype=np.int64)
            self._append_csc(i, shifted[columns, indices], indices, ends)
        self.width += values.shape[1]

    @property
    def shift(self) -> np.ndarray:
        return np.concatenate(self.shifts) if self.shifts else np.empty(0)

    def matrices(self) -> list[Any]:
        result = []
        for i, (rows, handles, count) in enumerate(
            zip(self.rows, self.handles, self.nonzero, strict=True)
        ):
            if not count:
                result.append(sparse.csc_matrix((len(rows), self.width)))
                continue
            if self._buffers is not None:
                data, indices, ends = [np.frombuffer(buf, dtype=dtype) for buf, dtype
                                      in zip(self._buffers[i], [np.float64, np.int32, np.int32],
                                             strict=True)]
                self._buffers[i] = [bytearray() for _ in range(3)]
            else:
                assert handles is not None
                for handle in handles:
                    handle.flush()
                data = np.memmap(handles[0], mode="r", dtype=np.float64, shape=(count,))
                indices = np.memmap(handles[1], mode="r", dtype=np.int32, shape=(count,))
                ends = np.memmap(handles[2], mode="r", dtype=np.int32, shape=(self.width,))
            index_type = np.int32 if count < SPARSE_INDEX_LIMIT else np.int64
            indptr = np.empty(self.width + 1, dtype=index_type)
            indptr[0] = 0
            np.cumsum(ends, out=indptr[1:])
            if index_type == np.int64:
                # A 64-bit CSC needs matching index dtypes. Widen row indices
                # into a temporary mapping without allocating a full heap copy.
                with TemporaryFile(prefix="phenoradar_aa_csc_rows_") as handle:  # noqa: SIM115
                    for start in range(0, count, 2**20):
                        handle.write(indices[start:start + 2**20].astype(np.int64).tobytes())
                    handle.flush()
                    indices = np.memmap(handle, mode="r", dtype=np.int64, shape=(count,))
                result.append(_wide_csc(data, indices, indptr, (len(rows), self.width)))
            else:
                result.append(sparse.csc_matrix((data, indices, indptr),
                                                shape=(len(rows), self.width), copy=False))
        return result


def _wide_csc(data: np.ndarray, indices: np.ndarray, indptr: np.ndarray,
              shape: tuple[int, int]) -> Any:
    # Construct from a CSC array so SciPy retains the 64-bit index arrays
    # without scanning the entire row-index mapping for its min and max.
    return sparse.csc_matrix(sparse.csc_array((data, indices, indptr), shape=shape, copy=False))


def combine_sparse_features(expression: np.ndarray, aa: Any) -> Any:
    """Prepend expression columns without expanding a packed AA matrix."""
    from phenoradar.amino_acid_packed import PackedAAMatrix, PackedColumns

    if isinstance(aa, PackedAAMatrix):
        if not expression.shape[1]:
            return aa
        # Keep prefix blocks within the native column encoder's index range.
        block_width = max(1, min(1024, (SPARSE_INDEX_LIMIT - 1) // max(1, expression.shape[0])))
        blocks = [
            PackedColumns.from_csc(sparse.csc_matrix(expression[:, start:start + block_width]))
            for start in range(0, expression.shape[1], block_width)
        ]
        return PackedAAMatrix(aa.shape[0], [*blocks, *aa.blocks], fused=aa.fused)

    first = sparse.csc_matrix(expression)
    total = first.nnz + aa.nnz
    if total < SPARSE_INDEX_LIMIT:
        return sparse.hstack((first, aa), format="csc")
    width = first.shape[1] + aa.shape[1]
    pointers = np.empty(width + 1, dtype=np.int64)
    pointers[:first.shape[1] + 1] = first.indptr
    np.add(aa.indptr[1:], first.nnz, dtype=np.int64, out=pointers[first.shape[1] + 1:])
    with ExitStack() as stack:
        arrays = []
        for attr, dtype in (("data", np.float64), ("indices", np.int64)):
            handle = stack.enter_context(TemporaryFile(  # noqa: SIM115
                prefix="phenoradar_combined_csc_"
            ))
            handle.truncate(total * np.dtype(dtype).itemsize)
            out = np.memmap(handle, mode="r+", dtype=dtype, shape=(total,))
            out[:first.nnz] = getattr(first, attr)
            source = getattr(aa, attr)
            for start in range(0, aa.nnz, 2**20):
                stop = min(aa.nnz, start + 2**20)
                out[first.nnz + start:first.nnz + stop] = source[start:stop]
            arrays.append(out)
    data, indices = arrays
    return _wide_csc(data, indices, pointers, (aa.shape[0], width))


def fit_sparse_encoded(
    store: AlignmentStore, training: list[str], settings: AminoAcidConfig,
    targets: list[list[str]], *, packed: bool = False, **kwargs: Any,
) -> tuple[AATransform, list[Any], np.ndarray]:
    encoding: SparseFoldEncoding
    if packed:
        from phenoradar.amino_acid_packed import packed_arithmetic
        from phenoradar.amino_acid_packed_encoding import PackedFoldEncoding

        fused = packed_arithmetic()
        if fused is None:
            raise ValueError("Packed AA matrices require native kernels matching SciPy arithmetic")
        if settings.ranked_site_filter.method != "none":
            raise ValueError("Packed AA matrices require unranked sites")
        encoding = PackedFoldEncoding(targets, training, fused=fused)
    else:
        encoding = SparseFoldEncoding(targets, training, buffer_bytes=matrix_buffer_limit(store))
    try:
        if settings.ranked_site_filter.method == "none":
            fitted = fit_amino_acid(store, training, settings, _encoding=encoding, **kwargs)
        else:
            fitted = fit_amino_acid(store, training, settings, **kwargs)
            encoding.append(fitted.matrix(store, encoding.species))
        matrices = encoding.matrices()
        record_sparse_usage(store, fitted, matrices)
        return fitted, matrices, encoding.shift
    finally:
        encoding.close()


def training_information(
    fitted: AATransform, store: AlignmentStore, species: list[str],
    matrix: Any, shift: np.ndarray, *, standard_deviation: bool,
    with_representatives: bool = True,
) -> tuple[np.ndarray | None, list[dict[str, Any]]]:
    """Compute optional interpretation metadata in bounded site blocks."""
    representatives: list[dict[str, Any]] = []
    scales = []
    offset = 0
    for indices, raw, coverage in fitted.raw_blocks(
        store, species, representatives if with_representatives else None,
    ):
        sites = [fitted.sites[j] for j in indices]
        counts = [int(site.active.sum()) for site in sites]
        width = sum(counts)
        if standard_deviation:
            known = np.stack([site.known for site in sites])
            mass = np.asarray(np.sum(np.nan_to_num(raw) * known, axis=2, dtype=np.float64))
            centered = matrix[:, offset:offset + width].toarray() - shift[offset:offset + width]
            left = 0
            for j, count in enumerate(counts):
                scales.extend(np.std(centered[(coverage[:, j] * mass[:, j]) > 0,
                                               left:left + count], axis=0))
                left += count
        offset += width
    return (np.asarray(scales) if standard_deviation else None), representatives
