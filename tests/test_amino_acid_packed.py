import pickle
from pathlib import Path

import numpy as np
import pytest
import yaml
from scipy import sparse
from test_amino_acid import alignment, fixture_config, settings, tpm_table
from test_combined import combined_config

from phenoradar import glmnet
from phenoradar.amino_acid import AlignmentStore
from phenoradar.amino_acid_packed import (
    PackedAAMatrix,
    PackedColumns,
    native,
    packed_arithmetic,
)
from phenoradar.amino_acid_prediction import DeferredAAValidation
from phenoradar.amino_acid_run import run_amino_acid
from phenoradar.amino_acid_sparse import fit_sparse_encoded
from phenoradar.config import load_and_resolve_config


def test_packed_scan_reuses_validated_immutable_indices():
    if not hasattr(native, "prepare_packed_scan"):
        pytest.skip("Validated scan kernel is unavailable")
    matrix = sparse.csc_matrix(np.column_stack([np.ones(65), np.arange(65.0)]))
    block = PackedColumns.from_csc(matrix)
    assert len(block.values) == 1 and block.fallback.nnz
    residual = np.linspace(-0.3, 0.7, 65)
    out = np.empty(2)
    checked = np.empty_like(out)
    for fused in (False, True):
        native.scan_packed_columns(fused, *block._buffers(), residual, checked)
        block.gradient(residual, out, fused=fused)
        assert out.tobytes() == checked.tobytes()
    state = block._scan_plan
    for array in state[1]:
        with pytest.raises(ValueError):
            array.setflags(write=True)

    restored = pickle.loads(pickle.dumps(block))
    assert restored._scan_plan is None
    restored.gradient(residual, out, fused=True)
    assert out.tobytes() == checked.tobytes()

    block.fallback.indices = block.fallback.indices.copy()
    block.fallback.indices[0] = len(residual)
    with pytest.raises(ValueError, match="shape/index"):
        block.gradient(residual, out, fused=True)
    with pytest.raises(ValueError, match="shape/index"):
        native.scan_validated_packed_columns(
            state[0], True, block.values, block.fallback.data, residual[:-1], out,
        )


@pytest.mark.parametrize("aggregation", ["aa_frequency", "tpm_weighted_frequency", "best_covered"])
def test_deferred_validation_preserves_shifted_columns(tmp_path, aggregation):
    if packed_arithmetic() is None:
        pytest.skip("Compatible native packing kernels are unavailable")
    genes = [
        ("s0", "s0_a", "AAA", 1), ("s0", "s0_b", "VAA", 4),
        ("s1", "s1_a", "AVA", 1), ("s2", "s2_a", "VAV", 1),
        ("s3", "s3_a", "AAV", 1), ("s3", "s3_b", "R-V", 2),
        ("s4", "s4_a", "V-R", 1),
    ]
    path = alignment(tmp_path / "aa", [(gene, seq) for _, gene, seq, _ in genes])
    tpm = tpm_table(tmp_path / "tpm.tsv",
                    [(species, gene, weight) for species, gene, _, weight in genes])
    train = ["s0", "s1", "s2", "s0"]
    valid = ["s3", "missing", "s4", "s3"]
    prep = settings(aggregation)
    with AlignmentStore(
        path, list(dict.fromkeys(train + valid)), cache_frequencies=True,
        sequence_tpm_path=str(tpm) if aggregation == "tpm_weighted_frequency" else None,
    ) as store:
        kwargs = dict(y=np.array([0, 1, 1, 0]), groups=np.array(["a", "b", "c", "a"]),
                      audit=False, packed=True)
        _, (expected_train, expected_valid), expected_shift = fit_sparse_encoded(
            store, train, prep, [train, valid], **kwargs,
        )
        fitted, (train_only,), shift = fit_sparse_encoded(store, train, prep, [train], **kwargs)
        deferred = DeferredAAValidation(fitted, store, valid, shift, lambda: pytest.fail(
            "A narrow validation projection must not generate all validation columns",
        ))
        np.testing.assert_array_equal(expected_shift, shift)
        np.testing.assert_array_equal(
            expected_train.to_csc().toarray(), train_only.to_csc().toarray(),
        )
        columns = np.arange(0, len(shift), 2)
        np.testing.assert_array_equal(expected_valid[:, columns].toarray(),
                                      deferred._columns(columns).toarray())
        models = glmnet.fit_glmnet_path(
            train_only, kwargs["y"], [1, 0.1, 0.01], compact_coefficients=True, compute_kkt=False,
        )
        assert any(len(model.coefficient_indices_) for model in models)
        assert any(not len(model.coefficient_indices_) for model in models)
        np.testing.assert_array_equal(glmnet.predict_glmnet_path(models, expected_valid),
                                      glmnet.predict_glmnet_path(models, deferred))


@pytest.mark.parametrize("oversized", [False, True])
@pytest.mark.parametrize("mode", ["amino_acid", "combined"])
def test_packed_amino_acid_run_preserves_cv_refit_and_reports(
    tmp_path, monkeypatch, oversized, mode,
):
    if packed_arithmetic() is None:
        pytest.skip("Compatible native packing kernels are unavailable")
    monkeypatch.chdir(tmp_path)
    factory = combined_config if mode == "combined" else fixture_config
    config_path = factory(tmp_path, "tpm_weighted_frequency")
    raw = yaml.safe_load(config_path.read_text())
    raw["preprocess"]["amino_acid"]["ranked_site_filter"]["method"] = "none"
    raw["runtime"]["amino_acid_matrix"] = "csc"
    config_path.write_text(yaml.safe_dump(raw))
    config = load_and_resolve_config([config_path])
    if oversized:
        # Force the full-matrix limit while leaving each local solve native.
        fit = glmnet._fit_oversized_path

        def fit_with_local_limit(*args, **kwargs):
            with monkeypatch.context() as local:
                local.setattr(glmnet, "SPARSE_INDEX_LIMIT", np.iinfo(np.int32).max)
                return fit(*args, **kwargs)

        monkeypatch.setattr(glmnet, "_fit_oversized_path", fit_with_local_limit)
        monkeypatch.setattr(glmnet, "SPARSE_INDEX_LIMIT", 9)
    csc = run_amino_acid(config, tmp_path / "csc")
    del raw["runtime"]["amino_acid_matrix"]
    config_path.write_text(yaml.safe_dump(raw))
    config = load_and_resolve_config([config_path])
    packed = run_amino_acid(config, tmp_path / "packed")
    for run, matrix in [(csc, "csc"), (packed, "packed")]:
        resolved = yaml.safe_load((run / "resolved_config.yml").read_text())
        assert resolved["runtime"]["amino_acid_matrix"] == matrix
    for path in [
        "cv/tables/model_selection_trials.tsv",
        "cv/tables/model_selection_selected.tsv",
        "cv/tables/prediction_cv.tsv",
        "cv/tables/amino_acid_site_effects.tsv",
        "external_test/tables/prediction_external_test.tsv",
        "inference/tables/prediction_inference.tsv",
    ]:
        assert (Path(packed) / path).read_bytes() == (Path(csc) / path).read_bytes(), path
    if mode == "combined":
        for stage in ("cv", "model"):
            path = f"{stage}/tables/combined_coefficients.tsv"
            assert (packed / path).read_bytes() == (csc / path).read_bytes()


@pytest.mark.parametrize("ranking", ["none", "unpaired"])
def test_default_amino_acid_matrix_falls_back_to_csc(tmp_path, monkeypatch, ranking):
    monkeypatch.chdir(tmp_path)
    if ranking == "none":
        monkeypatch.setattr("phenoradar.amino_acid_run.packed_arithmetic", lambda: None)
    else:
        monkeypatch.setattr("phenoradar.amino_acid_run.packed_arithmetic", lambda: False)
    config_path = fixture_config(tmp_path, "tpm_weighted_frequency")
    raw = yaml.safe_load(config_path.read_text())
    raw["preprocess"]["amino_acid"]["ranked_site_filter"]["method"] = ranking
    config_path.write_text(yaml.safe_dump(raw))
    config = load_and_resolve_config([config_path])
    run = run_amino_acid(config, tmp_path / "run")
    resolved = yaml.safe_load((run / "resolved_config.yml").read_text())
    assert resolved["runtime"]["amino_acid_matrix"] == "csc"


@pytest.mark.parametrize("height", [257, 4096])
def test_indexed_fallback_preserves_exact_gradients_and_csc(height):
    if not hasattr(native, "index_fallback"):
        pytest.skip("No indexed fallback kernel")
    rng = np.random.default_rng(31)
    values = rng.choice([0., -1., np.nextafter(1., 0.), 1., 0.3, -0.5], size=(height, 64))
    values[:, 0] = 1.
    values[:, 1] = 0.
    values[::17, 2:] = rng.normal(size=values[::17, 2:].shape)
    original = sparse.csc_matrix(values)
    baseline = PackedColumns.from_csc(original)
    block = baseline.compact()
    assert block.nbytes < baseline.nbytes * 0.6
    residual = rng.standard_normal(height)
    actual, expected = np.empty(64), np.empty(64)
    for fused in (False, True):
        baseline.gradient(residual, expected, fused=fused)
        block.gradient(residual, actual, fused=fused)
        assert actual.tobytes() == expected.tobytes()
        native.scan_packed_columns(fused, *block._buffers(), residual, actual, True)
        assert actual.tobytes() == expected.tobytes()
        block = pickle.loads(pickle.dumps(block))
    matrix = PackedAAMatrix(height, [block], fused=False)
    restored = matrix.to_csc()
    for name in ("data", "indices", "indptr"):
        assert getattr(restored, name).tobytes() == getattr(original, name).tobytes()
    np.testing.assert_array_equal(matrix[:, np.array([0, 2, 63])].toarray(), values[:, [0, 2, 63]])
    keep = np.arange(height) % 3 != 0
    np.testing.assert_array_equal(matrix.select_rows(keep).to_csc().toarray(), values[keep])


def test_indexed_fallback_skips_unprofitable_or_oversized_blocks():
    if not hasattr(native, "index_fallback"):
        pytest.skip("No indexed fallback kernel")
    rng = np.random.default_rng(17)
    for dense in (rng.normal(size=(67, 128)), rng.integers(1, 8, size=(4097, 5)).astype(float)):
        block = PackedColumns.from_csc(sparse.csc_matrix(dense))
        assert block.compact() is block


@pytest.mark.parametrize("entry", [257, 0xfffff000])
def test_indexed_fallback_checks_row_and_dictionary_bounds(entry):
    if not hasattr(native, "index_fallback"):
        pytest.skip("No indexed fallback kernel")
    values = np.tile(np.arange(257.)[:, None] % 5, (1, 64))
    block = PackedColumns.from_csc(sparse.csc_matrix(values)).compact()
    block.fallback.indices[0] = entry
    residual, out = np.ones(257), np.empty(64)
    with pytest.raises(ValueError, match="shape/index"):
        block.gradient(residual, out, fused=False)
    with pytest.raises(ValueError, match="shape/index"):
        native.scan_packed_columns(False, *block._buffers(), residual, out, True)
    with pytest.raises(ValueError, match="shape/index"):
        PackedAAMatrix(257, [block], fused=False).to_csc()
