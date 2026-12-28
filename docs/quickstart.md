# Run a complete analysis

Run these examples from the extracted archive or the repository root.
Training, prediction and SVG plots run without Python, R or glmnet.
Rendering protein structures is an optional step that requires PyMOL.

## Fit the bundled examples

With a [prebuilt download](../README.md#prebuilt-downloads), set
`pr=./phenoradar` in the extracted directory. For a source checkout,
build once with stable Rust, a C toolchain and, on some platforms, CMake.

```sh
cargo build --release --locked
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
set, inner cross-validation selects α and λ. The final model repeats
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
3. In `model/selection`, locate `selected=true`. The diamond in the final
   [selection grid](figures.md#model-selection-and-learning-curves) marks this
   fit. The saved model can use different settings from the outer folds.
4. When present, `figures/evidence.tsv` links errors and unlabeled positive
   calls to individual plots. Search the gallery for a sample ID.

On these small examples, `lower_limit` warnings are expected. The best score for an
α was still at the smallest λ after the last allowed extension. A completed
run can have this warning. Check the [search limits](configuration.md#lambda-search)
before drawing conclusions from your own data.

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
2. Set the trait and group columns. Keep related runs together. Choose
   [splits, training subsets and penalties](configuration.md).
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
