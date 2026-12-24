import math
from pathlib import Path

import polars as pl

from phenoradar.table_io import read_predictions, write_predictions, write_tsv


def test_predictions_preserve_ids_and_precision_at_the_threshold(tmp_path: Path) -> None:
    probabilities = [1e-20, math.nextafter(0.5, 0.0), 0.5]
    path = tmp_path / "prediction_cv.tsv"
    write_predictions(pl.DataFrame({
        "species": ["01", "NA", "a"], "label": [0, 0, 1],
        "prob": probabilities, "fold_id": ["1", "1", "2"],
    }), path)
    result = read_predictions(path)
    assert result["species"].to_list() == ["01", "NA", "a"]
    assert result["true_label"].to_list() == [0, 0, 1]
    assert result["prob"].to_list() == probabilities
    assert result["pred_label_fixed_threshold"].to_list() == [0, 0, 1]
    assert result["fold_id"].to_list() == ["1", "1", "2"]


def test_missing_values_are_written_as_na(tmp_path: Path) -> None:
    path = tmp_path / "prediction_inference.tsv"
    write_predictions(pl.DataFrame({"species": ["01"], "prob": [0.0]}), path)
    assert path.read_text().splitlines()[1] == "01\tNA\t0.0\t0"
    assert read_predictions(path)["true_label"].item() is None

    path = tmp_path / "metrics.tsv"
    write_tsv(pl.DataFrame({"metric_value": [float("nan"), None, 0.0]}), path)
    assert path.read_text().splitlines()[1:] == ["NA", "NA", "0.0"]
