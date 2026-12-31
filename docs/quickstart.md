# Run a complete analysis

Use the bundled datasets to evaluate predictions on held-out groups,
save a fitted model and score new samples.

## Set up the command

The guides use `"$pr"` to run PhenoRadar. For a [downloaded archive](install.md#prebuilt-downloads),
open a terminal in the extracted directory and set `pr` to the executable.

```sh
pr=./phenoradar
```

For a [source build](install.md#build-from-source), use the repository
root and the `pr` value from the build instructions.

Run the commands below in the same shell. Choose a fresh output directory
for each analysis. If your data are ready, you can go directly to
[creating a training configuration](#use-your-own-data).

## Fit the bundled examples

Each example uses three groups. PhenoRadar holds out one group at a time
to evaluate predictions. Within the two training groups, a second round
of cross-validation (CV) selects the penalty strength λ. The final model
selects λ again using all three groups.

| Example | Training data | Default model |
|---|---|---|
| [Expression](../examples/run_expression.yml) | 10 labeled samples with orthogroup TPMs | Weighted Ridge |
| [Amino acid](../examples/run_amino_acid.yml) | 6 labeled samples with aligned protein sequences | Weighted LASSO |

```sh
"$pr" validate -c examples/run_expression.yml
"$pr" validate -c examples/run_amino_acid.yml
"$pr" run -c examples/run_expression.yml --out runs/expression
"$pr" run -c examples/run_amino_acid.yml --out runs/amino_acid
```

These small examples can trigger warnings about selecting the smallest
λ on the grid. On your own data, check the [search limits](configuration.md#lambda-search)
when this happens.

## Check the results

Verify the saved files, display the expression scores and export the
amino-acid model selection table.

```sh
"$pr" inspect runs/expression --summary --verify
"$pr" inspect runs/amino_acid --summary --verify
"$pr" inspect runs/expression --table cv/condition_metrics
"$pr" inspect runs/amino_acid --table model/selection > selection.tsv
```

1. Open `runs/expression/figures/index.html`. Search for `confusion matrix`
   or select `cv` for all held-out results. The matrix shows observed
   states in rows and predicted states in columns.
2. Read `cv/condition_metrics`. The `macro` row averages fold scores and
   the `pooled` row scores all validation predictions together. They can
   differ when folds vary in size. Use outer CV to assess generalization.
3. In `selection.tsv`, locate the row with `selected=true` and check the final
   [selection curve](figures.md#model-selection-and-learning-curves).
   Compare `lambda_value` with the selected rows in `cv/selection`.
   The final fit can choose a different λ from the outer folds.
4. When present, `figures/evidence.tsv` links errors and unlabeled positive
   calls to individual plots. Search the gallery for a sample ID.

To [combine both modes](combine.md), use the companion expression
example with the same six samples as the amino-acid run. The two
independent examples above use different sample IDs.

## Score new samples

Use the expression model saved in `runs/expression/model/model.prm`.
The [target YAML](../examples/targets_expression.yml) points to the
new samples. The model applies the transformations learned during training.

```sh
"$pr" validate -c examples/targets_expression.yml --model runs/expression/model/model.prm
"$pr" predict -c examples/targets_expression.yml --model runs/expression/model/model.prm --out runs/new
"$pr" inspect runs/new --table prediction/prediction
```

Check the [coverage reports](prediction.md) before interpreting calls.
For [amino-acid prediction](prediction.md#save-and-apply-amino-acid-models),
the new sequences must use the training alignment columns.

## Use your own data

[Set up the command](#set-up-the-command) and generate a training template.
Use `--feature-mode amino_acid` for protein alignments. To predict with
a saved model, create a [target configuration](prediction.md) instead.

```sh
"$pr" config --feature-mode expression --out analysis.yml
```

1. If you used [phenoradar_prep](https://github.com/mkrg01/phenoradar_prep),
   replace the example `dataset` block in `analysis.yml` with the
   [`prep_run` settings](input-format.md#read-a-phenoradar_prep-analysis)
   pointing to your `run.json`. Otherwise, edit the [input paths](input-format.md)
   in `dataset`. Paths in the YAML are relative to that file. Command-line
   paths are relative to the working directory.
2. Set the trait and group columns. Keep runs of one species together.
   Both default models need a block containing both states in every
   training set. Nested leave-one-group-out CV needs at least three
   blocks. See [splits and small training sets](configuration.md#select-groups).
3. Resolve the settings, validate the inputs and run the analysis.

```sh
"$pr" config -c analysis.yml --out resolved.yml
"$pr" validate -c analysis.yml
"$pr" run -c analysis.yml --out runs/my-study
```

`validate` reads the inputs, checks IDs, labels, training subsets and
split feasibility, and prints group and fold sizes. It may populate the
amino-acid cache. It fits no models. Filtering and solver convergence
are checked during training.

[Results and saved runs](outputs.md) · [All guides](guide.md)
