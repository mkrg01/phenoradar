"""Exact native row codes and the constant-penalty working-set path."""
import pickle

import numpy as np
import pytest
from scipy import sparse

from phenoradar import glmnet, glmnet_working_set
from phenoradar.amino_acid_packed import (
    PackedAAMatrix,
    PackedColumns,
    ShortColumns,
    native,
    packed_arithmetic,
)
from phenoradar.amino_acid_packed_encoding import PackedFoldEncoding

pytestmark = pytest.mark.skipif(
    not hasattr(native, "pack_short_columns"), reason="Short AA kernel unavailable",
)


def _matrix(n):
    rng = np.random.default_rng(n)
    # Mix empty columns, three-value planes and repeated fallback values.
    grid = rng.choice([0., 0., 0., 0., 0., 0., .25, -.1, 1., np.nextafter(1., 0.)],
                      size=(n, 72))
    grid[:, 0] = 0
    grid[:, 1] = rng.choice([0., 1., -.125, .5], size=n)
    grid[:, 2] = rng.normal(size=n)  # several consecutive full dictionaries
    grid[-1, -1] = np.nextafter(0., 1.)
    return sparse.csc_matrix(grid)


@pytest.mark.parametrize("n", [257, 1024, 1025, 2048, 2049, 4096])
def test_short_block_round_trip_and_reductions(n):
    matrix = _matrix(n)
    legacy = PackedColumns.from_csc(matrix).compact()
    block = PackedColumns.from_csc(matrix).finalize()
    assert isinstance(block, ShortColumns) and block.nbytes < legacy.nbytes
    rng = np.random.default_rng(n)
    matrix.data.fill(99)  # the sealed block owns its numeric payload
    for fused in (False, True):
        x = PackedAAMatrix(n, [block], fused=fused)
        restored = x.to_csc()
        ref = _matrix(n)
        for key in ("indptr", "indices", "data"):
            assert getattr(restored, key).tobytes() == getattr(ref, key).tobytes()
        for cols in (np.array([], dtype=int), np.array([0, 1, 2, 3, 71])):
            assert x[:, cols].data.tobytes() == ref[:, cols].data.tobytes()
        keep = np.arange(n) % 3 != 0
        np.testing.assert_array_equal(x.select_rows(keep).to_csc().toarray(), ref[keep].toarray())
        for _ in range(3):
            residual = rng.standard_normal(n)
            actual, expected = np.empty(72), np.empty(72)
            legacy.gradient(residual, expected, fused=fused)
            block.gradient(residual, actual, fused=fused)
            assert expected.tobytes() == actual.tobytes()
        block = pickle.loads(pickle.dumps(block))


def test_no_expansion_or_second_full_index(monkeypatch):
    matrix = _matrix(1024)
    block = PackedColumns.from_csc(matrix)
    legacy = block.compact()
    names = list(map(str, range(1024)))
    encoding = PackedFoldEncoding([names], names, fused=False, budget=legacy.nbytes + 8 * 72)
    child = encoding.fork()
    child.budget = block.nbytes + 8 * 72
    child._retain(0, block)
    assert child.blocks[0][0] is block

    def fail(*args, **kwargs):
        pytest.fail("Should not materialize intermediate CSC or 32-bit codes")

    monkeypatch.setattr(PackedColumns, "gather", fail)
    monkeypatch.setattr(PackedColumns, "compact", fail)
    encoding._retain(0, block)
    saved = encoding.blocks[0][0]
    assert isinstance(saved, ShortColumns)
    assert encoding.retained_bytes == saved.nbytes + 8 * 72
    with pytest.raises(MemoryError):
        encoding._retain(0, block)


def test_fallback_if_dense_tall_small_or_kernel_missing(monkeypatch):
    for matrix in (sparse.csc_matrix(np.ones((1024, 32))), _matrix(4097), _matrix(12)):
        original = PackedColumns.from_csc(matrix)
        final = original.finalize()
        assert isinstance(final, PackedColumns)
        assert final.nbytes == original.compact().nbytes
    monkeypatch.delattr(native, "pack_short_columns")
    assert isinstance(PackedColumns.from_csc(_matrix(1024)).finalize(), PackedColumns)


def test_inconsistent_offsets_and_invalid_extraction_rejected():
    x = PackedColumns.from_csc(_matrix(1024))
    b = x.finalize()
    assert isinstance(b, ShortColumns)
    with pytest.raises(ValueError, match="shape/index"):
        b.gradient(np.ones(1023), np.empty(72), fused=False)
    with pytest.raises(ValueError, match="shape/index"):
        b.gradient(np.ones(1024), np.empty(71), fused=True)
    for col in [-1, 72, 0]:
        with pytest.raises(ValueError, match="shape/index"):
            b.gather(np.array([col], np.int64), np.array([0, 1], np.int32),
                     np.empty(1), np.empty(1, np.int32))
    args = (1024, x.nbytes)
    assert native.pack_short_columns(1024, 0, x.indptr, *x._buffers()) is None
    bad = x.indptr.copy()
    bad[2] -= 1
    with pytest.raises(ValueError, match="shape/index"):
        native.pack_short_columns(*args, bad, *x._buffers())
    x.fallback.indices[0] = 1024
    with pytest.raises(ValueError, match="shape/index"):
        native.pack_short_columns(*args, x.indptr, *x._buffers())


def test_unit_penalty_and_short_path_match_explicit_factors(monkeypatch):
    matrix = _matrix(512)
    old = PackedColumns.from_csc(matrix).compact()
    new = PackedColumns.from_csc(matrix).finalize()
    assert isinstance(new, ShortColumns)
    monkeypatch.setattr(glmnet, "_PACKED_WORKING_SET_CSC_BYTES", 0)
    labels = np.random.default_rng(14).integers(0, 2, size=matrix.shape[0])

    def fit(block, penalty):
        x = PackedAAMatrix(len(labels), [block], fused=packed_arithmetic())
        return glmnet.fit_glmnet_path(x, labels, [.035, .008, .002], alpha=.8,
                                     penalty_factor=penalty, compute_kkt=True)

    before = fit(old, np.ones(matrix.shape[1]))
    checked = []
    check = glmnet_working_set._violators

    def inspect(gradients, penalty, *args):
        assert penalty.strides == (0,) and penalty.shape == gradients.shape
        checked.append(float(penalty[0]))
        return check(gradients, penalty, *args)

    monkeypatch.setattr(glmnet_working_set, "_violators", inspect)
    after = fit(new, None)
    assert len(set(checked)) == 3
    for a, b in zip(before, after, strict=True):
        assert a.used_working_set_ and b.used_working_set_
        assert a.coef_.tobytes() == b.coef_.tobytes()
        assert a.intercept_ == b.intercept_ and a.kkt_residual_ == b.kkt_residual_
        assert a.predict_proba(matrix).tobytes() == b.predict_proba(matrix).tobytes()
