from pathlib import Path

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal
from scipy import sparse
from test_amino_acid import fixture_config

from phenoradar.amino_acid_kernels import native
from phenoradar.amino_acid_packed import PackedAAMatrix, PackedColumns
from phenoradar.amino_acid_run import run_amino_acid
from phenoradar.amino_acid_shared_cache import SharedFrequencySnapshot
from phenoradar.config import load_and_resolve_config


@pytest.mark.parametrize("height", [1, 7, 65, 129])
def test_direct_packing_matches_csc_bitwise(height):
    if getattr(native, "pack_dense_columns", None) is None:
        pytest.skip("Native direct packing unavailable")
    rng = np.random.default_rng(113)
    values = rng.choice([-0.0, 0.0, -1.0, 0.125, 1.0], size=(height + 5, 29))
    values[:, :8] = rng.choice([0., -1.0, 1.0], size=(height + 5, 8))
    values[:, -1] = rng.normal(size=len(values))
    shift = rng.choice([0., 0.125, 1.], size=values.shape[1])
    rows = rng.integers(0, len(values), size=height, dtype=np.int64)
    original = PackedColumns.from_csc(sparse.csc_matrix(values[rows] + shift))
    actual = PackedColumns.from_dense_shifted(values, shift, rows)
    for name in ("indptr", "mapping", "values", "planes"):
        np.testing.assert_array_equal(getattr(actual, name), getattr(original, name))
    for name in ("data", "indices", "indptr"):
        np.testing.assert_array_equal(getattr(actual.fallback, name),
                                      getattr(original.fallback, name))
    axis = PackedAAMatrix(height, [actual], fused=False)
    np.testing.assert_array_equal(axis.to_csc().toarray(), values[rows] + shift)


def test_snapshot_shares_immutable_buffers(tmp_path: Path):
    value = np.arange(4096, dtype=np.float32).reshape(32, 128)
    snapshot = SharedFrequencySnapshot.create({"x": value, "empty": np.empty(0)}, tmp_path)
    loaded = snapshot.load()
    np.testing.assert_array_equal(loaded["x"], value)
    assert not loaded["x"].flags.writeable
    assert loaded["empty"].shape == (0,)


@pytest.mark.parametrize("aggregation", ["aa_frequency", "tpm_weighted_frequency"])
def test_shared_cache_preserves_cv_and_full_run(tmp_path: Path, monkeypatch, aggregation):
    from phenoradar import amino_acid_queue as queue
    from phenoradar.amino_acid_packed import packed_arithmetic

    if packed_arithmetic() is None or getattr(native, "pack_dense_columns", None) is None:
        pytest.skip("Native packed arithmetic unavailable")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(queue, "memory_budget", lambda: 16 * 1024**3)
    config = load_and_resolve_config([fixture_config(tmp_path, aggregation)])
    config.runtime.n_jobs = 4
    config.runtime.amino_acid_matrix = "packed"
    config.preprocess.amino_acid.ranked_site_filter.method = "none"
    config.report.figures.top_features = 3
    original_snapshot = queue.snapshot
    with monkeypatch.context() as baseline_patch:
        baseline_patch.setattr(queue, "snapshot", lambda store, expression, **_: original_snapshot(
            store, expression,
        ))
        baseline_patch.setattr(native, "pack_dense_columns", None)
        baseline = run_amino_acid(config, tmp_path / "baseline")
    actual = run_amino_acid(config, tmp_path / "optimized")
    for relative in ["cv/tables/model_selection_trials.tsv", "cv/tables/prediction_cv.tsv",
                     "model/tables/model_selection_trials.tsv",
                     "model/tables/amino_acid_site_scores.tsv",
                     "external_test/tables/prediction_external_test.tsv",
                     "inference/tables/prediction_inference.tsv"]:
        a = pl.read_csv(baseline / relative, separator="\t", infer_schema_length=None)
        b = pl.read_csv(actual / relative, separator="\t", schema_overrides=a.schema,
                        infer_schema_length=None)
        assert_frame_equal(a.sort(a.columns), b.sort(b.columns), check_exact=True)
