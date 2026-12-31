# Run a complete analysis

Train a model on samples with known trait states, test it on held-out
groups and [follow a prediction](#follow-an-unlabeled-sample) for an
unlabeled sample. To start with a `phenoradar_prep` run, go to
[Use your own data](#use-your-own-data).

## Set up the command

The guides use `"$pr"` to run PhenoRadar. For a [downloaded archive](install.md#prebuilt-downloads),
open a terminal in the extracted directory and set `pr` to the executable.

```sh
pr=./phenoradar
```

For a [source build](install.md#build-from-source), use the repository
root and the `pr` value from the build instructions.

Run the commands below in the same shell. Choose a fresh output directory
for each analysis.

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

To [combine both modes](combine.md), use the companion expression
example with the same six samples as the amino-acid run. The two
examples above use different sample IDs.

## Follow an unlabeled sample

In the [expression metadata](../examples/metadata.tsv), `unlabeled` has
a block ID but no trait label. PhenoRadar leaves it out of training and
validation, then scores it with the final model. Search for `unlabeled`
in `runs/expression/figures/index.html` or inspect the tables directly.

```sh
"$pr" inspect runs/expression --table prediction/targets
"$pr" inspect runs/expression --table prediction/prediction
"$pr" inspect runs/expression --table prediction/prediction_og_contribution
"$pr" inspect runs/expression --table prediction/prediction_robustness
```

- The sample belongs to `discovery_inference`. Both model orthogroups
  (OGs) were observed, and the predicted state is `1` at the 0.5 threshold.
- For this sample, `up` raises the log odds of state 1 and `down` lowers
  them. To see how the OGs rank across training samples, inspect
  [`model/feature_importance`](outputs.md#feature-weights-importance-and-contributions).
- The call stays positive when each of the three training blocks is
  left out in turn (`n_refits=3`, `robust=true`). This is a
  [sensitivity check](prediction.md#sensitivity-to-individual-training-blocks).
  The sample's true trait state remains unknown.

## Score new samples

The [target configuration](../examples/targets_expression.yml) points to a
[second TPM table](../examples/new_tpm.tsv) with the same `unlabeled`
sample and an additional sample, `new_sample`. The saved model applies
the transformations learned during training.

```sh
"$pr" validate -c examples/targets_expression.yml --model runs/expression/model/model.prm
"$pr" predict -c examples/targets_expression.yml --model runs/expression/model/model.prm --out runs/new
"$pr" inspect runs/new --table prediction/prediction
```

You should see the same probability for `unlabeled` and a prediction
of state `0` for `new_sample`. Check [coverage](prediction.md#interpret-predictions)
before interpreting calls.
For [amino-acid prediction](prediction.md#save-and-apply-amino-acid-models),
the new sequences must use the training alignment columns.

## Use your own data

[Set up the command](#set-up-the-command) and generate a training template.
Use `--feature-mode amino_acid` for protein alignments.

```sh
"$pr" config --feature-mode expression --out analysis.yml
```

1. For a [phenoradar_prep analysis](input-format.md#read-a-phenoradar_prep-analysis),
   replace the example `dataset` block in `analysis.yml` with the settings
   below. Substitute your path and column names. For [custom files](input-format.md),
   edit the paths in `dataset` instead. YAML paths are relative to the
   YAML file. Command-line paths are relative to the working directory.

   ```yaml
   prep_run: path/to/analysis/run.json
   dataset:
     metadata:
       trait_state_col: C4
       split_group_col: phylogenetic_block_id
   ```

2. Check the [metadata](input-format.md#metadata-and-training-subsets).
   Keep runs of one species in the same group. Leave unknown trait
   states blank. Both default models need a group
   containing both states in every training set. Nested leave-one-group-out
   CV needs at least three [groups](configuration.md#select-groups).
3. Review the resolved settings and validate the inputs before fitting.

```sh
"$pr" config -c analysis.yml --out resolved.yml
"$pr" validate -c analysis.yml
```

Check the counts by group and trait state, especially `external_test`
and `discovery_inference`. An unexpected count can indicate a missing
group ID or trait label. `validate` checks split feasibility and may
populate the amino-acid cache. Filtering and solver convergence are
checked during training.

```sh
"$pr" run -c analysis.yml --out runs/my-study
"$pr" inspect runs/my-study --summary --verify
```

Open `runs/my-study/figures/index.html` to review held-out performance
and [interpret predictions](prediction.md#interpret-predictions).
To score samples collected later, use the [saved model](prediction.md).

[Results and saved runs](outputs.md) · [All guides](guide.md)
