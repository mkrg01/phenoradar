# Configure an analysis

The [expression](../config_expression.yml) and
[amino-acid](../config_amino_acid.yml) templates use C₄ photosynthesis as an
example. For another trait, change `dataset.metadata.trait_state_col` and
the [figure labels](#figure-labels-and-formats). To check a configuration and
see the defaults applied to omitted settings, run
`phenoradar config -c config.yml --out resolved.yml`.

## Choose groups for evaluation

Set `dataset.metadata.split_group_col` to the groups you want to predict
without training on any of their members. The default `logo` strategy holds
out one group per fold. With many groups, `group_kfold` and
`stratified_group_kfold` can hold out several groups together. Set
`outer_cv_n_splits` for either strategy. Stratification tries to keep the
trait proportions similar across folds.

`contrast_group_col` identifies groups used for paired feature ranking.
`summary_group_col` groups plotted results, for example by `family`. See the
[metadata example](data-format.md#metadata-tsv) for the reserved test set.

### Hold out specific groups

Use `fixed_holdout` to train on one list of groups and evaluate another in a
single outer fold. For example, to predict blocks 1–5 from blocks 6–20:

```yaml
dataset:
  metadata:
    split_group_col: phylogenetic_block_id
split:
  outer_cv_strategy: fixed_holdout
  training_group_ids: [6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20]
  validation_group_ids: [1, 2, 3, 4, 5]
```

Both lists use metadata IDs. Quote IDs with leading zeros. Leave
`outer_cv_n_splits` and `sampling.training_group_count` null. The lists must
be nonempty and disjoint, with no repeated IDs. Each group needs labeled
samples after exclusions. Unlisted groups, missing IDs and unlabeled samples
are excluded. Training subset filters and balanced sampling apply only to
the training groups. Set `require_both_trait_states_per_group: true` to
reject a split if any listed group has just one observed state.

Use `cv_only` to evaluate the holdout. Model selection uses inner folds of
the training groups. A `full_run` also exports a model refitted on the same
training groups. Validation labels are never included in the refit.

## Tune regularization

Larger values of `lambda` shrink coefficients more strongly. The settings
below use inner cross-validation to select one L₁-penalized model per training
partition.

```yaml
model_selection:
  selected_candidate_count: 1
  inner_cv_strategy: logo
  inner_cv_n_splits: null
  search_space:
    lambda: [0.0001, 0.001, 0.01, 0.1]
    alpha: [1]
```

The default score is mean inner-fold log loss. The `one_se` rule prefers
stronger regularization within one standard error of the best score.
For a fixed model, supply one value per parameter and turn off candidate
selection.

The expression template also filters OGs by how often TPM is nonzero. It
averages prevalence across training groups and keeps OGs that meet the cutoff
in either trait state. See [expression preprocessing](pipeline-details.md#expression-preprocessing)
for the calculation and optional feature ranking.

## Compare training conditions

The configurations in a study share the same validation samples. Here,
`training_group_count` varies the number of groups used for training. Within
those groups, the two conditions use either all samples or one sample per
trait state from the contrasting pairs. Each sampled group count is repeated
three times.

```yaml
sampling:
  training_group_count: [5, 10, 15, null]
  subsample_repeats: 3

study:
  conditions:
    - name: Whole blocks
      sampling:
        strategy: all_samples
    - name: One sample per state
      sampling:
        training_subset_col: contrast_pair_id
        strategy: group_balanced
        max_samples_per_trait_state_per_group: 1
```

The subset column marks eligible training samples with a nonempty value.
Balanced sampling requires both states in each sampled group. A group count
of `null` uses all available groups. Allow enough training groups for inner
cross-validation if you tune the model.

Run `phenoradar run -c study.yml`. To resume an interrupted study, re-run with
the same configuration and `--resume runs/STUDY_ID`.
See the [study tables](output-artifacts.md#studies) to check which conditions
used the same validation samples and how many training samples they used.

For an expression study, add `--skip-condition-figures` to keep the tables and
study comparison plots while skipping individual model and prediction plots.
A resumed study keeps this choice. Separate enrichment and phylogenetic
imputation reports still follow their own settings.

After comparing conditions, use a new output directory to draw core CV plots
(performance, feature importance, coefficients and OG expression) from saved
tables without retraining. Add `--species-evidence` for per-species plots.
This does not reproduce tree, external-test or inference plots.

```sh
phenoradar run -c study.yml --skip-condition-figures
phenoradar plot-cv runs/STUDY_ID/conditions/CONDITION_ID --out-dir selected
```

## Missing expression

Use neutral handling when a missing sample–OG pair represents an unavailable
measurement. Missing inputs then make zero contribution to the model.
A recorded TPM of zero counts as an observation by default.

```yaml
preprocess:
  expression:
    absent_feature_fill: nan
    missing_expression:
      method: neutral
    expression_transform:
      method: log1p
    feature_scaling:
      method: standard
abstention:
  enabled: true
  threshold: 0.8
```

The optional abstention rule withholds a call when information coverage is
below the threshold. If recorded zeros also represent missing measurements,
set `missing_expression.zero_as_missing: true`. The model bundle stores
these choices for prediction.

## Figure labels and formats

```yaml
report:
  figures:
    formats: [pdf, svg]
    trait_state_labels:
      0: "C₃"
      1: "C₄"
    group_display_name: Phylogenetic block
    group_short_display_name: Block
```

These names are for figures. Tables still encode the trait as 0 and 1.
Use `tree_axis: age` for a dated tree with branch lengths in millions of years.
The templates show the editable palette under `report.figures.colors`.

For additional reports, see [functional and cell-type analysis](functional-reports.md),
[phylogenetic imputation](phylogenetic-imputation.md), and
[protein structure annotation](site-structure-annotation.md).
