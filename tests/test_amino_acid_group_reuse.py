from itertools import combinations, count
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal
from test_amino_acid import fixture_config

from phenoradar.amino_acid import AlignmentStore
from phenoradar.amino_acid_group_presence import GroupPresenceCache
from phenoradar.amino_acid_run import run_amino_acid
from phenoradar.config import load_and_resolve_config


@pytest.mark.parametrize("weighted", [False, True])
def test_group_coverage_matches_raw_counts_for_every_group_subset(tmp_path: Path, weighted: bool):
    species = [f"s{i}" for i in range(13)]
    groups = tuple(frozenset(species[i:j]) for i, j in [(0, 3), (3, 7), (7, 9), (9, 13)])
    rng = np.random.default_rng(32)
    directory = tmp_path / "alignments"
    directory.mkdir()
    records = []
    table = ["species\tsequence_id\ttpm"]
    for sample in species + ["external"]:
        for g in range(2):
            name = f"{sample}_gene{g}"
            seq = "".join(rng.choice(list("AAV---X"), size=137))
            records.append(f">{name}\n{seq}\n")
            table.append(f"{sample}\t{name}\t{int(rng.integers(0, 2))}")
    (directory / "OG1.faa").write_text("".join(records))
    tpm = tmp_path / "tpm.tsv"
    tpm.write_text("\n".join(table) + "\n")
    subsets = [sorted(frozenset().union(*chosen)) for n in range(1, len(groups) + 1)
               for chosen in combinations(groups, n)]
    with AlignmentStore(directory, species + ["external"], sequence_tpm_path=str(tpm)) as store:
        og = store.ogs["OG1"]
        expected = [store.call_counts(og, subset, weighted=weighted) for subset in subsets]
        cache = GroupPresenceCache.build(store, tmp_path / "counts.bin", groups, weighted,
                                         0.8, subsets, 2)
        assert cache is not None
        store._group_presence = cache
        for subset, raw in zip(subsets, expected, strict=True):
            selection = cache.selection(subset)
            assert selection is not None
            np.testing.assert_array_equal(store.call_counts(og, subset, weighted=weighted,
                                                            group_selection=selection), raw)
        assert cache.selection(["s0"]) is None
        assert cache.selection(["s0", "s1", "s2", "s2"]) is None
        assert cache.selection([*species, "external"]) is None
        # Too few planned fits cannot amortize all group reads.
        assert GroupPresenceCache.build(store, tmp_path / "unused.bin", groups, weighted,
                                        0.8, [species], 2) is None
        assert not (tmp_path / "unused.bin").exists()


def test_shared_training_and_group_coverage_preserve_public_results(tmp_path: Path, monkeypatch):
    from phenoradar import amino_acid_queue as queue
    from phenoradar.amino_acid_packed import packed_arithmetic

    if packed_arithmetic() is None:
        pytest.skip("Native packed arithmetic is unavailable")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(queue, "memory_budget", lambda: 16 * 1024**3)
    config = load_and_resolve_config([fixture_config(tmp_path, "tpm_weighted_frequency")])
    config.runtime.n_jobs = 4
    config.runtime.amino_acid_matrix = "packed"
    config.preprocess.amino_acid.ranked_site_filter.method = "none"
    config.report.figures.top_features = 3
    with monkeypatch.context() as baseline_patch:
        unique = count()
        baseline_patch.setattr(queue, "_training_key", lambda *args: (next(unique),))
        baseline_patch.setattr(queue, "_prepare_group_presence", lambda *args: None)
        baseline = run_amino_acid(config, tmp_path / "baseline")
    events = []
    optimized = run_amino_acid(config, tmp_path / "optimized", progress=events.append)
    assert any("AA shared inner training: 16 evaluations; 11 training tasks" in e for e in events)
    assert any("AA group coverage: 1 OGs" in e for e in events)
    for relative in ["cv/tables/model_selection_trials.tsv", "cv/tables/prediction_cv.tsv",
                     "model/tables/model_selection_trials.tsv",
                     "model/tables/amino_acid_site_scores.tsv",
                     "external_test/tables/prediction_external_test.tsv",
                     "inference/tables/prediction_inference.tsv"]:
        left = pl.read_csv(baseline / relative, separator="\t", infer_schema_length=None)
        right = pl.read_csv(optimized / relative, separator="\t", schema_overrides=left.schema,
                            infer_schema_length=None)
        assert_frame_equal(left.sort(left.columns), right.sort(right.columns), check_exact=True)
