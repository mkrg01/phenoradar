# Moving from PhenoRadar v0.10.0

Keep the [v0.10.0 Python code and documentation](https://github.com/mkrg01/phenoradar/tree/v0.10.0)
with previous analyses. Use that version to rerun an old YAML, load a
Python model or reproduce a combined expression and amino-acid analysis.
The Rust CLI fits the two feature modes separately and can [combine saved
predictions](combine.md) by averaging logits. This differs from the Python
joint fit. Preprocessing, weighting and selection defaults also changed.

## Start from the original inputs

Set `pr` as in the [quickstart](quickstart.md#fit-the-bundled-examples).
An explicit executable path avoids conflicts with older Python installations.

```sh
"$pr" config --feature-mode expression --out expression.yml
"$pr" config --feature-mode amino_acid --out amino_acid.yml
```

For [phenoradar_prep 0.9.0](input-format.md#read-a-phenoradar_prep-analysis),
replace the generated `dataset` block with the following example.
Change `C4` to your binary trait column. The split column defaults to
`phylogenetic_block_id`.

```yaml
prep_run: c4_dataset/run.json
dataset:
  metadata:
    trait_state_col: C4
```

For older inputs, keep explicit paths in the generated YAML and omit
`prep_run`. Match the column names to the original tables. A wide TPM
matrix must first be reshaped to [long format](input-format.md#expression).
Keep recorded zeros and omit missing cells. Expression tables and
alignments can be plain, gzip or Zstandard files. For a separate copy-weight table, set
`dataset.amino_acid.sequence_tpm_path`. Paths are relative to the YAML.

| Python setting | Rust setting |
| --- | --- |
| `runtime.n_jobs` | `runtime.threads` |
| `split.outer_cv_strategy` | `split.strategy` |
| `split.outer_cv_n_splits` | `split.n_splits` for group K-fold |
| `sampling.training_subset_col` | `training_subset_col` in each condition |
| `dataset.tree_path` | `phylogeny.tree_path` |

Check the requested stage. The generated training YAML uses `full_run`.
Set `runtime.execution_stage: cv_only` to skip the final fit.

## Read the new results

Use `inspect RUN --summary --verify` to check a completed Rust run.
Export plain TSV from compressed or uncompressed reports with
`inspect RUN --table KEY`.

| Result | Table key or file |
| --- | --- |
| Outer validation predictions | `cv/prediction_cv` |
| Validation metrics | `cv/condition_metrics` |
| Final model | `model/model.prm` |
| Final feature importance | `model/feature_importance` |
| Target predictions | `prediction/prediction` |
| Sample pools and labels for automatic predictions | `prediction/targets` |

Join predictions and target metadata on `sample_id`. For new samples,
generate a separate target YAML with `config --feature-mode MODE --execution-stage predict`
and pass the Rust model to `predict --model`.

The [Linux CPU troubleshooting note for NumPy](https://github.com/mkrg01/phenoradar/blob/3b96f99bbb2830bd1a636193b5cdea8431adb889/docs/amino-acid.md#high-system-cpu-time-on-linux)
applies only to the Python implementation.

[All guides](guide.md)
