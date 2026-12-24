# Training and prediction

An expression analysis needs a metadata table with trait labels and a table
of orthogroup TPMs. Both are outputs of
[`phenoradar_prep`](https://github.com/mkrg01/phenoradar_prep). See the
[input formats](data-format.md) for custom tables or the
[sequence guide](amino-acid.md) for alignments.

## Cross-validation

Save [`config_expression.yml`](../config_expression.yml) and set the input
paths relative to the directory from which you run PhenoRadar. Set
`dataset.metadata.split_group_col` to the column containing groups to hold
out together, such as phylogenetic blocks. Set `runtime.n_jobs` to the number
of CPUs available. If you have no tree, set `dataset.tree_path: null` and
disable `report.phylogenetic_imputation.enabled`.

```bash
phenoradar run -c config_expression.yml
```

The command prints the new directory under `runs/`. Start with
`cv/figures/performance_metrics.pdf` to compare performance across the
held-out groups. See [cross-validation results](output-artifacts.md#cross-validation).

## Refit and predict

Leave the trait field empty for samples whose trait state is unknown. A full
run performs cross-validation, then fits a final model on the labeled
samples eligible for training. It scores the unlabeled samples and any
reserved test set.

```bash
phenoradar run -c config_expression.yml --execution-stage full_run
```

Predictions for unknown samples go to
`inference/tables/prediction_inference.tsv`. The run saves the fitted
model and its preprocessing in `model_bundle/`. To score a new expression
table, use orthogroups from the same OrthoDB release and replace `RUN_ID`
with the directory name of the completed run.

```bash
phenoradar predict --model-bundle runs/RUN_ID/model_bundle --tpm-path data/new_tpm.tsv.gz
```

By default, `predict` scores every sample in the TPM table. Supply
`--metadata-path data/targets.tsv` to select samples or provide annotations.
The prediction table has the same name in the new output directory.

See the [results guide](output-artifacts.md) for individual predictions and
the [configuration guide](configuration.md) to change the analysis.
