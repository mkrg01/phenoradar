# CLI reference

`phenoradar` and `phrad` are equivalent. Use `phenoradar --help` or
`phenoradar COMMAND --help` for terminal help; `--version` / `-V` shows the
installed version.

| Command | Purpose |
| --- | --- |
| `dataset` | Copy the bundled example data |
| `config` | Generate or validate YAML settings |
| `run` | Train and evaluate; optionally export a model |
| `predict` | Apply an exported model bundle |
| `report` | Compare existing runs |
| `prepare-site-references` | Freeze external sequence candidates for selected AA sites |
| `annotate-sites` | Map AA sites to reference/structure residues and render PyMOL/PDF views |

All commands accept `--verbose` / `-v` for detailed logs or `--quiet` / `-q`
for final summaries and warnings. These flags are mutually exclusive. Warnings
are saved in `run_metadata.json` for runs and expression predictions, or
`report_warnings.tsv` for reports.

Site annotation is optional postprocessing; it needs `phenoradar[structure]`,
MAFFT and, for rendering, PyMOL. See [site and structure annotation](site-structure-annotation.md)
for commands, reference QC, offline replay and output details.

## `dataset`

```bash
phenoradar dataset [--out testdata/c4_tiny] [--base-url URL] [--force]
```

| Option | Default | Meaning |
| --- | --- | --- |
| `--out` | `testdata/c4_tiny` | Destination directory |
| `--base-url` | Bundled resources | External dataset source; also settable with `PHENORADAR_TESTDATA_BASE_URL` |
| `--force` | Off | Overwrite files whose checksums differ |

The default copy needs no network access. Copied or downloaded files are checked
against the bundled `SHA256SUMS` manifest.

## `config`

```bash
phenoradar config [-c config.yml] [--out config.yml]
```

| Option | Default | Meaning |
| --- | --- | --- |
| `--config`, `-c` | Built-in defaults | One optional input YAML |
| `--out` | `config.yml` | Destination YAML; overwrites the file if it exists |

Resolves defaults and validates settings without training. Output comments list
accepted choices (including list entries) and nullable types for the selected
feature mode. Internal repeat indices and automatic cache paths are omitted. See [configuration](configuration.md) for all settings.

## `run`

```bash
phenoradar run -c config_expression.yml
phenoradar run -c config_expression.yml --execution-stage full_run
phenoradar run -c study.yml --resume runs/STUDY_ID
```

| Option | Required / default | Meaning |
| --- | --- | --- |
| `--config`, `-c` | Required, exactly once | Input YAML |
| `--execution-stage` | Config value | Override with `cv_only` or `full_run` |
| `--resume` | None | Resume a study using the same ordered conditions |

The run YAML must specify `dataset.metadata.split_group_col`.
`cv_only` writes held-out predictions, metrics, diagnostics, and figures.
`full_run` also refits, predicts external-test and unknown species, and exports
`model_bundle/`.

A list in a normally scalar setting creates an ordered study on one shared outer
split. See [multi-condition runs](configuration.md#ordered-multi-condition-runs).
Run and study results are created under `runs/`; file details belong in
[outputs and interpretation](output-artifacts.md).

## `go-enrichment`

Analyze the signed coefficients of a completed expression run without refitting.

```bash
phenoradar go-enrichment runs/<run_id>
```

The command uses the run's resolved OrthoDB release and report settings. It runs
even when `report.go_enrichment.enabled` is false. Tables and metadata go under
`go_enrichment/`. CV figures go under `cv/figures/go_enrichment/` and final-refit
figures go under `model/figures/go_enrichment/` in a full run.

## `kegg-enrichment`

Test KEGG modules and pathways for signed OG coefficients in a completed
expression run.

```bash
phenoradar kegg-enrichment runs/<run_id> --annotation-dir /path/to/prep/kegg
```

Use the KEGG output directory from the same phenoradar_prep dataset. The option
overrides the run's `report.kegg_enrichment.annotation_dir`. Tables and metadata
go under `kegg_enrichment/`. CV figures go under `cv/figures/kegg_enrichment/`
and final-refit figures go under `model/figures/kegg_enrichment/` in a full run.

## `mapman-enrichment`

Test MapMan bins for signed OG coefficients in a completed expression run.

```bash
phenoradar mapman-enrichment runs/<run_id> --annotation-dir /path/to/prep/mapman
```

Use the phenoradar_prep Mercator output containing `og_mapman.tsv`, `bins.tsv` and
`provenance.json`. Pass `--bin-depth` to override the saved depth for this
report. Tables go under `mapman_enrichment/`; figures go under
`cv/figures/mapman_enrichment/` and `model/figures/mapman_enrichment/`.

## `predict`

```bash
phenoradar predict --model-bundle runs/RUN_ID/model_bundle --tpm-path data/tpm.tsv
phenoradar predict --model-bundle runs/RUN_ID/model_bundle -c predict_config.yml
```

| Option | Required / default | Meaning |
| --- | --- | --- |
| `--model-bundle` | Required | Bundle directory |
| `--config`, `-c` | None | One optional prediction YAML |
| `--tpm-path` | Required for expression/combined unless in config | OG expression TSV |
| `--metadata-path` | Config value, otherwise none | Species subset and annotations |
| `--n-jobs` | Config value, otherwise `1` | Positive worker/native-thread limit |
| `--alignment-dir` | Saved/configured path | Frozen alignments for sequence or combined bundles |
| `--sequence-tpm-path` | Bundled weights | Override gene-level TPM for weighted sequence bundles |

Explicit CLI values override config values. Expression prediction uses all TPM
species when metadata is omitted; metadata needs only the species column.
Model state, preprocessing, aggregation, and decision policies come from the
bundle.

Expression results are written to `runs/<timestamp>_predict_<id>/`, with
predictions at `inference/tables/prediction_inference.tsv`. See
[prediction settings](configuration.md#prediction-settings) for accepted config
fields and [prediction outputs](output-artifacts.md#predict-artifacts) for
evidence PDFs and tables.

Sequence and combined bundles require original species and frozen alignments;
their predictions use `predict/tables/pred_predict.tsv`. A sequence-only bundle
does not accept `--tpm-path`. See [sequence prediction](amino-acid.md#prediction).

## `report`

```bash
phenoradar report --runs-root runs
phenoradar report --run-dir runs/RUN_A --run-dir runs/RUN_B --out reports/comparison
```

| Option | Default | Meaning |
| --- | --- | --- |
| `--run-dir` | None | Explicit run directory; repeatable |
| `--runs-root` | None | Root to scan for run directories |
| `--glob` | `*` | Pattern when scanning the root |
| `--latest` | All matches | Keep latest N directories after glob expansion |
| `--primary-metric` | `mcc` | `mcc`, `balanced_accuracy`, `roc_auc`, `average_precision`, `brier`, or `log_loss` |
| `--aggregate-scope` | `macro` | `macro` or `micro` |
| `--include-stage` | `all` | `cv_only`, `full_run`, `predict`, or `all` |
| `--strict` | Off | Fail on invalid/missing artifacts |
| `--allow-mixed-experiments` | Off | Allow rankings across different experiment fingerprints |
| `--output-format` | `tsv` | `tsv`, `md`, `html`, or `json` |
| `--figure-format` | `pdf` | `pdf`, `svg`, or `both` |
| `--out` | New directory under `reports/` | Report destination |

Ranks higher scores first except for Brier score, where lower is better.
`average_precision` means Average Precision, not trapezoidal PR area. Ties use ascending
start time, then run ID.

Ranked runs must share an experiment fingerprint covering input contents,
realized split, and evaluation contract. File paths and model hyperparameters do
not define that identity. Use `--allow-mixed-experiments` when a cross-experiment
comparison is intentional.

Non-strict mode records ingestion warnings and may retain runs without metrics
as unranked. Runs with missing fingerprints or metric contracts remain unranked with a warning;
`--strict` rejects the affected runs. Metric definitions are read from saved run
contracts. Reports also flag mixed software versions and dirty source builds.

See [report outputs](output-artifacts.md#report-artifacts) for the resulting
tables, manifest, narrative, and figures.
