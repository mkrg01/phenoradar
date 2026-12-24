# Training and prediction

The [expression example](../README.md#expression-analysis-example) uses
synthetic data and produces the same outputs described here. The steps below
show how to start with your own expression data. [Sequence and combined
runs](amino-acid.md) use a separate template.

## Run cross-validation

Save [`config_expression.yml`](../config_expression.yml) and edit its input paths.
Use metadata and orthogroup TPMs from the same PhenoRadar Prep analysis. Supply
the matching Newick tree if you want tree figures or phylogenetic comparison.
Without a tree, set `dataset.tree_path` to `null`. For custom inputs, see
the [table formats](data-format.md).

Set `dataset.metadata.split_group_col` to the column that identifies which
samples should stay together during cross-validation. The example uses
phylogenetic blocks. Set `runtime.n_jobs` to the CPUs available for the run.

```bash
phenoradar run -c config_expression.yml
```

The template runs cross-validation and writes a new directory under `runs/`.
Start with `cv/figures/performance_metrics.pdf` and `run_metadata.json`.
If you want to preview the effective settings first, run
`phenoradar config -c config_expression.yml --out resolved.yml`.
See [how to read the results](output-artifacts.md).

## Refit and predict

After checking cross-validation, run the same configuration with a final refit.

```bash
phenoradar run -c config_expression.yml --execution-stage full_run
```

A full run also predicts the reserved test set and the unclassified samples
in the input metadata. It writes the fitted model and preprocessing to
`model_bundle/`. To apply that bundle to a separate expression table, replace
`RUN_ID` with the directory name printed by the run.

```bash
phenoradar predict --model-bundle runs/RUN_ID/model_bundle --tpm-path data/new_tpm.tsv.gz
```

Prediction uses all sample IDs in the TPM table by default. Add
`--metadata-path data/targets.tsv` to select a subset or provide annotations.
Use OG IDs from the same OrthoDB release as the training data.
Results go to `inference/tables/prediction_inference.tsv` in the new prediction directory.

[Configure a study](configuration.md#compare-training-conditions) to compare
settings with the same validation folds. For command options, run
`phenoradar --help` or `phenoradar predict --help`.
