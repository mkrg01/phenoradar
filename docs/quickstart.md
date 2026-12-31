# Run a complete analysis

Run these examples from the extracted archive or the repository root.
Training, prediction and SVG plots run without Python, R or glmnet.
Rendering protein structures is an optional step that requires PyMOL.

## Fit the bundled examples

[Download the archive](../README.md#prebuilt-downloads) or
[build from source](../README.md#build-and-run) first. Use the executable
in your installation directory. If you downloaded the archive and are
reading this guide on GitHub, set `pr=./phenoradar` instead.

```sh
pr=./target/release/phenoradar
```

Use a fresh output directory for each analysis.

```sh
"$pr" validate -c examples/run_expression.yml
"$pr" validate -c examples/run_amino_acid.yml
"$pr" run -c examples/run_expression.yml --out runs/expression
"$pr" run -c examples/run_amino_acid.yml --out runs/amino_acid
```

Each example holds out one of three groups at a time. For each training
set, inner cross-validation selects λ. The final model repeats
selection on all labeled groups. Check the saved outputs before reusing it.

```sh
"$pr" inspect runs/expression --summary --verify
"$pr" inspect runs/amino_acid --summary --verify
"$pr" inspect runs/expression --table cv/condition_metrics
"$pr" inspect runs/amino_acid --table model/selection > selection.tsv
```

## Check the results

1. Open `runs/expression/figures/index.html`. Search for `confusion matrix`
   or select `cv` for all held-out results. The expression example has ten
   validation samples across three groups. Its scores illustrate the workflow.
2. Read `cv/condition_metrics`. The `macro` row averages fold scores and
   the `pooled` row scores all validation predictions together. They can
   differ when folds vary in size. Use outer CV to assess generalization.
3. In `model/selection`, locate `selected=true` and check the final
   [selection curve](figures.md#model-selection-and-learning-curves).
   Compare `lambda_value` with the selected rows in `cv/selection`.
   The final fit can choose a different λ from the outer folds.
4. When present, `figures/evidence.tsv` links errors and unlabeled positive
   calls to individual plots. Search the gallery for a sample ID.

On these small examples, warnings about selecting the smallest λ are
expected. The run still completes. On your own data, review the
[search limits](configuration.md#lambda-search) if a selected λ is at
either end of the grid.

To [combine both modes](combine.md), use the companion expression
example with the same six samples as the amino-acid run. The two
independent examples above use different sample IDs.

## Score new samples

Use a target YAML matching the training mode. The saved model contains
the training transformations. Check the [coverage reports](prediction.md)
before interpreting calls.

```sh
"$pr" validate -c examples/targets_expression.yml --model runs/expression/model/model.prm
"$pr" predict -c examples/targets_expression.yml --model runs/expression/model/model.prm --out runs/new
"$pr" inspect runs/new --table prediction/prediction
```

See [amino-acid prediction](prediction.md#save-and-apply-amino-acid-models)
for the alignment requirements.

## Use your own data

Generate editable templates. Choose `amino_acid` in both commands for
alignments. With no `--out`, `config` prints the YAML and analyses create
a unique directory under `runs/`.

```sh
"$pr" config --feature-mode expression --out analysis.yml
"$pr" config --feature-mode expression --execution-stage predict --out targets.yml
```

1. Set [input paths](input-format.md) or use `prep_run` for phenoradar_prep
   0.9.0. Paths in YAML are relative to its directory. Command-line paths
   are relative to the working directory.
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
