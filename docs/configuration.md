# Training and model selection

Start with the [expression](../examples/run_expression.yml) or
[amino-acid](../examples/run_amino_acid.yml) template. The
[quickstart](quickstart.md#use-your-own-data) shows how to generate your
own copy. Edit the corresponding sections in that file.

## Stages

Set `runtime.execution_stage` to select a stage. The default is `full_run`
with two threads.
Use `--execution-stage` on `run` or `validate` to override the YAML once.

| Stage | Result |
| --- | --- |
| `cv_only` | Outer evaluation, nested selection for grids, optional learning curves |
| `final_fit` | Fresh selection and one saved model per condition, optional target predictions |
| `full_run` | Both steps in order, with independent selection |
| `predict` | Score a target configuration using `--model` |

`fit` selects `final_fit` and `predict` selects `predict`. Use a separate
[target template](prediction.md) with `--model` for new samples.

With automatic splits, the final fit uses all labeled groups.
With `fixed_holdout` or `plan`, it uses the union of the listed training
groups. Validation-only groups remain held out. The condition's training
subset still applies. Set `final_fit.predict: false` to skip target scoring.
Use `cv_only` for studies with explicit training sizes.

## Defaults by mode

| Setting | Expression | Amino acid |
|---|---|---|
| Input representation | `log(1 + TPM/q)`, automatic q | `tpm_weighted_frequency` |
| Filter | `min_nonzero_fraction: 0.8` | `min_sample_fraction: 0.8` and `min_residue_states: 2` |
| Default model | Weighted Ridge | Weighted LASSO |
| Feature weighting | `cross` | `site_cross` |
| Scaling for all weight settings | L2 norm of each sample | Common training RMS norm |
| Training input reuse | `log_cache_mib: 256` | `input_cache_mib: 6144` |
| `model_selection.cache_mib` | 512 | 1536 |

Each entry in `conditions` defines a model with its own results.
PhenoRadar selects λ separately for each condition. If you omit
`regularization`, the mode determines the default penalty.

Both default models use [cross-block feature weights](methods.md#cross-block-feature-weights).
Every training set, including each inner CV split, needs at least one
group containing both states after subsetting.

To measure the effect of feature weighting, copy a condition, give it a
distinct name and set `feature_weighting: none`. Both conditions use the
same sample weights and normalization method. Tune λ for each because
feature weighting changes the scale of the predictors.

## Select groups

Set `dataset.metadata.split_group_col` to the column that defines a
validation group. Keep it fixed when comparing training subsets so that
the same labeled samples are held out in every condition.

For example, use `phylogenetic_block_id` to split by
[phylogenetic block](https://github.com/mkrg01/phenoradar_prep/blob/main/docs/methods/contrast_pairs.md#phylogenetic-blocks).
Each block from `phenoradar_prep` contains one contrast pair and can
include additional samples. Set `training_subset_col` on each condition
to choose which samples train the model.

| Training subset | `phenoradar_prep` column | [Study example](#learning-curves) column | Training rows |
|---|---|---|---|
| Block all | Omit | Omit | All eligible samples in the block |
| Pair all | `contrast_pair_id` | `pair` | All members of the contrast pair |
| Pair one | `representative_pair_id` | `representative` | One representative from each side of the pair |

Use pair IDs from the same tree as the blocks. PhenoRadar keeps every
eligible row with a nonempty value other than `NA`, including `0`.
Select representatives upstream. A display flag such as
`is_representative` can also mark unpaired samples.

In the [metadata example](input-format.md#metadata-and-training-subsets),
the final fits use 8, 7 and 6 samples, respectively. Outer CV evaluates
the same 8 samples in all three conditions. Within inner CV the subset
applies to both training and validation. Block IDs determine the splits
and sample weights.

Use `fixed_holdout` for explicit training and validation IDs, or
`split: {strategy: plan, path: plan.tsv}` for multiple partitions.
See [plan.tsv](../examples/plan.tsv) for the required columns. Training
and validation groups must be disjoint within each fold.
Automatic splits use all labeled groups.

- `logo` holds out one group at a time, in lexical ID order.
- `group_kfold` puts the largest remaining group in the smallest fold.
- `stratified_group_kfold` balances the fractions of each label across
  folds, with seeded tie ordering. Both k-fold strategies need `n_splits`.

For example, replace the entire `split` mapping to hold out two blocks.

```yaml
split:
  strategy: fixed_holdout
  training_group_ids: ["01", "02", "03"]
  validation_group_ids: ["04", "05"]
```

Use the exact metadata IDs, including leading zeros. A fixed holdout fixes
the **outer** partition. A grid still requires inner selection.

The bundled examples have three blocks. With three outer folds, two
blocks remain for inner leave-one-group-out CV. With two outer folds, or
in fold 2 of `plan.tsv`, only one block remains in one training set.
For the default λ grid, uncomment `model_selection.insufficient_groups_lambda`
to specify λ for that fit. Other fits still select λ by inner CV.

## Conditions and penalties

To search across penalties instead of fixing the model, use this expression
condition. For amino acids, change `feature_weighting` to `site_cross`.

```yaml
conditions:
  - name: Weighted Elastic Net
    regularization: elastic_net
    alpha: [0, 0.1, 0.5, 0.9, 1]
    feature_weighting: cross
    lambda_scale: absolute
    lambda: {min: 0.0000001, max: 1000, intervals_per_decade: 3}
```

Choose `regularization` per condition. See `examples/sparse.yml` to compare
all three penalties with the same folds and preprocessing.

| Value | Mixing fraction | Solver |
| --- | --- | --- |
| `ridge` (expression default) | α = 0 | Gram or feature-space Newton |
| `lasso` (amino-acid default) | α = 1 | Working-set proximal Newton |
| `elastic_net` | Supply `alpha` in [0, 1] | The same endpoint solvers at 0 and 1, dual Newton with proximal fallback otherwise |

Only `elastic_net` takes `alpha`. For example, `alpha: [0, 0.5, 1]` compares
three penalties in one search. With `alpha: 0`, results report `ridge`.
With `alpha: 1`, they report `lasso`. The condition name stays unchanged.
To run a prespecified penalty without model selection, use one α and one
absolute λ, for example `alpha: 0.5` and `lambda: 0.01`. With multiple
α values, even a single λ still requires inner CV.

Use positive `lambda` values. Absolute λ works for every penalty. Grids
including Ridge require `lambda_scale: absolute` and
`coefficient_constraint: none`. Ridge has no finite all-zero threshold
in general. When every α is positive, slopes can be restricted to
`nonnegative` or `nonpositive`, and `lambda_scale: ratio` is available.
A ratio in (0, 1] multiplies the training λ_max
for that α and sign constraint. Every inner fold, outer refit and final
fit computes its own maximum. A zero maximum requires an absolute grid.
With ratios, selection, the one-SE rule and fallback use the ratio.
Read `lambda_value` and `lambda_scale` in `selection.tsv`. The expression
`lambda` column there is blank for ratios. Inner and fitted model tables
give the actual λ.

## Lambda search

Both training templates use a fixed grid of 31 absolute λ values per α.

```yaml
lambda_scale: absolute
lambda:
  min: 0.0000001
  max: 1000
  intervals_per_decade: 3
```

For `m = intervals_per_decade`, adjacent values differ by a factor of
10^(1/m). Both endpoints are included. Set 0 < min < max and choose
bounds for which m × log₁₀(max/min) is an integer. From 10⁻⁷ to 10³,
m = 2, 3, 5 or 10 gives 21, 31, 51 or 101 values per α.
A list specifies the initial values directly. A positive scalar fixes λ.

Control expansion for all conditions at the top level.

```yaml
model_selection:
  lambda_search: fixed       # fixed (default) or auto
  max_lambda_extensions: 3   # positive integer, per alpha
  cache_mib: 512             # default 512 for expression, 1536 for amino acids
```

- `fixed` evaluates exactly the given grid or list.
- `auto` includes 1 for ratio grids with multiple λ values. For each α and training set, compare
  mean inner-fold scores. If the unique best λ is the lower endpoint,
  extend down by one decade. For an absolute grid with a unique upper
  optimum, extend up by one decade. Each extension adds m log-spaced
  values. Stop at an interior optimum, a tie, ratio 1 or a limit.
  One tie has a special meaning. For α > 0 and absolute λ, if all candidates
  have exactly zero slopes in every inner fold, extend down until a slope
  enters or the extension limit is reached. Then apply the usual score rule.
  This heuristic can miss a better minimum beyond the evaluated range.
  For explicit lists, extensions use three equal log intervals per decade.

For each outer fold and final fit, PhenoRadar warns if the selected λ
or ratio is the smallest or largest evaluated for the chosen α. This
includes ties and `one_se` choices. A single λ has no boundary warning.
Review warnings with `phenoradar inspect RUN --summary`. If needed, widen
the grid and rerun selection.

In `selection.tsv`, `lambda_extension` is 0 for the initial candidates,
negative for lower decades and positive for upper decades.
`lambda_search_status` is `fixed` for a fixed grid. In `auto`, a warning and
`lower_limit`, `upper_limit` or `numeric_limit` flag an unresolved edge.
The search follows the best mean for each α. The `one_se` rule runs
afterwards, so its selected λ can be inside the grid even when the best
mean is at a limit. The fitted λ is in the row where `selected` is `true`.

## Grouped model selection

With a grid, `run` performs inner CV separately within each outer training
set. Only eligible samples enter inner training and validation. Each inner
training set gets its own preprocessing and OG or site weights. A single
training group cannot support inner CV. When too few groups are available, specify
`model_selection.insufficient_groups_lambda` for a λ grid and
`insufficient_groups_alpha` for an α grid in advance, or omit them to stop.
These settings never mask fit errors.

By default, inner leave-one-group-out CV minimizes mean fold log loss.
Alternatively maximize balanced accuracy or MCC. `best` breaks exact ties
in YAML order. `one_se` picks the largest λ within one standard error of
the best mean, using the sample SD of fold scores divided by the square
root of the number scored. Equal λ values use the first qualifying α in
YAML order. The rule needs at least two scored folds.

Reusing a λ selected on all groups for a fixed-penalty study gives a
descriptive comparison. For independent outer evaluation, use nested
selection in `run`.

## Learning curves

For a learning curve, specify `study.training_group_counts`, `repeats`
and `seed` as in the [expression](../examples/expression_study.yml) or
[amino-acid](../examples/amino_acid_study.yml) example. Each repeat gives groups a common
deterministic order using the seed, repeat and group ID. Within each outer
fold, the first k available groups form the training set. Larger sizes
include the smaller ones. Conditions share this plan. Repeats can coincide,
especially at full training size. They are not independent replicates.

Run these examples on the same labels and groups. Each compares Block all,
Pair all and Pair one with and without weighting for the three penalties.

```sh
phenoradar run -c examples/expression_study.yml --out runs/expr-study
phenoradar run -c examples/amino_acid_study.yml --out runs/aa-study
```

Use the same metadata, split, study sizes, seed and repeats. Check
`cv/plan.tsv`, `cv/study_folds.tsv` and the validation IDs in
`cv/prediction_cv.tsv`. Match predictions by sample and fold. Repeated
training sets can share a fit.

A study requires a split. Grids trigger nested selection. Specify a
fallback in advance for sizes too small for inner CV. For a one-block
fit the examples use λ = 0.2 for Ridge and 0.2 × λ_max for sparse models.
Shared training sets keep separate scores for each requested holdout.
Replicates can have identical training groups.

For amino acids, `write_feature_reports` defaults to false in a study and
true otherwise. With it off, repeated fits can share the solve. Model
diagnostics and predictions remain available.

## Compute and reporting controls

Use `runtime.threads` for workers and `runtime.hash_inputs: true` for full
input hashing. The cache settings above apply to different buffers. They
do not impose a process-wide memory limit. See [resources and solvers](implementation.md).

- [Input fields and training subsets](input-format.md)
- [Output compression and importance reports](outputs.md)
- [Predictions and block removal](prediction.md)
- [Figure settings](figures.md), [enrichment](enrichment.md),
  [phylogeny](phylogeny.md) and [protein structures](structures.md)

[All guides](guide.md)
