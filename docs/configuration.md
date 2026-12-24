# Configure an analysis

Start with [`config_expression.yml`](../config_expression.yml) or
[`config_amino_acid.yml`](../config_amino_acid.yml). The templates show the
settings and their choices. `phenoradar config -c your.yml --out resolved.yml`
fills in defaults and validates a single configuration. The templates describe
the C₄ analyses and include settings beyond the built-in defaults.

## Choose groups for evaluation

Set `dataset.metadata.split_group_col` to the unit you want to hold out.
Use phylogenetic blocks to ask how well the model predicts a block absent from
training. The default `split.outer_cv_strategy: logo` holds out one group at
a time. For many groups, `group_kfold` and `stratified_group_kfold` hold out
several groups per fold. Set `outer_cv_n_splits` for either K-fold strategy.
Stratification aims for similar class proportions across folds.

Set `contrast_group_col` separately if you use within-group feature ranking.
Set `summary_group_col` to a column such as `family` to group the prediction
plots. Neither column sets the validation folds. See
[how metadata determines the test set](data-format.md#metadata-tsv).

## Tune regularization

Use a short list of `lambda` values to see how model sparsity and validation
performance change. Larger values give stronger regularization. This example
selects a single L₁-penalized model in each training partition.

```yaml
model_selection:
  selected_candidate_count: 1
  inner_cv_strategy: logo
  inner_cv_n_splits: null
  search_space:
    lambda: [0.0001, 0.001, 0.01, 0.1]
    alpha: [1]
```

The default selection criterion is mean inner-fold log loss. The `one_se` rule
prefers stronger regularization within one standard error of the best score.
Use `model_selection_curve.pdf` to check the selected value against the search
range. For a fixed model, supply one value per parameter and leave candidate
selection off.

Expression models can filter OGs by the fraction of training samples with
nonzero TPM. The expression template averages these fractions across groups and keeps
OGs meeting the cutoff in either trait state. Optional
`preprocess.expression.ranked_feature_filter` can limit the retained OGs
further. For paired contrasts, set `method: within_contrast_group` and a
positive `max_features`. See [fitting and preprocessing](pipeline-details.md).

## Compare training conditions

A list where a setting normally takes one value creates a study on a shared
outer split. To vary the number of training groups and repeat the subsampling,
set `training_group_count` and `subsample_repeats` together. This example also
compares using all members of each training block with using one sample per
state from each contrasting pair.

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

The subset column must have a value for each sample eligible for that
condition's training set. Validation membership stays fixed. Balanced sampling
requires both labels in each selected group. `null` uses all available training
groups. The group limit also applies to the final refit. Allow enough training
groups for inner CV if you tune the model. For fivefold inner CV this means at
least five training groups in each outer fold.

Run `phenoradar run -c study.yml`. To resume an interrupted study, re-run with
the same configuration and `--resume runs/STUDY_ID`.
See the [study tables](output-artifacts.md#studies) to check which conditions
used the same validation samples and how many training samples they used.

## Missing expression

Use neutral handling when absent expression coordinates represent unknown
values. Neutral scaling gives missing inputs zero contribution. By default,
a recorded TPM of zero still counts as observed.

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

Abstention withholds calls below the minimum information coverage. Omit the
`abstention` block if you only want neutral handling. Set `zero_as_missing` to
`true` under `missing_expression` only when recorded zeros also represent
unavailable measurements. Apply the policy when training so the exported
bundle can use it at prediction time.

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
