# Results

PhenoRadar prints the output directory at the end of a run. Paths below are
relative to that directory.

## Prediction tables

| Samples | File |
| --- | --- |
| Samples held out in each cross-validation fold | `cv/tables/prediction_cv.tsv` |
| Reserved labeled test set | `external_test/tables/prediction_external_test.tsv` |
| Unlabeled samples in a full run or targets of `predict` | `inference/tables/prediction_inference.tsv` |

Use `sample_id` to join predictions to your metadata. The `true_label` column
contains the known state where available. The model assigns probability
`prob` to state 1, and `pred_label_fixed_threshold` uses a cutoff of 0.5.
Missing values are written as `NA`.

If abstention is enabled, `pred_label_selective` records calls that meet the
information threshold. Withheld calls have `NA` in that column, with the reason
and coverage in `decision_status` and `information_coverage`. Use
`abstention_summary.tsv` for the number of accepted samples. Figures and curve
tables restricted to accepted calls are under `accepted_only/`.

## Cross-validation

Start with `cv/figures/performance_metrics.pdf`. The accompanying
`cv/tables/metrics_cv.tsv` reports scores by fold, for all held-out predictions
pooled, and as a macro average. The macro average gives each fold with a
defined score equal weight. Log loss and Brier score are defined for
single-state folds. The other metrics require both states. Check
`n_valid_folds` before comparing macro scores.

For `fixed_holdout`, all validation groups share one fold. Use the pooled
rows in `cv/tables/metrics_cv.tsv` for the entire holdout and
`cv/tables/metrics_by_validation_group.tsv` for each group. The `group_id`
column in `cv/tables/prediction_cv.tsv` identifies the group of each sample.

To replot the curves, use `cv/tables/roc_curve_macro.tsv` and
`cv/tables/pr_curve_macro.tsv` and retain `point_index` within each curve.
Draw PR steps after each point for descending-recall fold curves and before
each point for the ascending-recall macro curve. The final model's test scores
are in `external_test/tables/metrics_external_test.tsv`.

## Features and individual predictions

For expression models, start with `cv/tables/feature_importance.tsv` and
`cv/tables/coefficients.tsv`. Importance ranks features by the relative
size of their coefficients. The sign indicates the direction of the effect.
Positive coefficients increase the probability of state 1 as the model
input increases. The `*_by_fold.tsv` tables show how results vary across folds.
For the final fit, look under `model/tables/` for
`final_refit_feature_importance.tsv` and `final_refit_coefficients.tsv`.
Residue-level results are covered in the [sequence guide](amino-acid.md#read-site-results).

For a misclassified sample, look under `cv/figures/species_evidence/` or
`external_test/figures/species_evidence/`. The manifest points to its figure.
For an unlabeled sample predicted as state 1, look under
`inference/figures/candidate_evidence/`. These figures show the features that
contributed to the call and compare the sample with labeled references.
For CV errors, the model and references come from the corresponding outer
training fold. For test and inference samples, they come from the final fit.

Use [functional and cell-type reports](functional-reports.md) to interpret
selected features and the [phylogenetic comparison](phylogenetic-imputation.md)
to find samples whose model and tree-based predictions differ.

## Studies

`condition_manifest.tsv` points to the run for each condition.
`tables/condition_metrics.tsv` compares pooled CV performance. In
`tables/pairwise_comparisons.tsv`, a positive `improvement_a_over_b` favors
condition A, including for loss metrics.

For training-size comparisons, read `tables/training_group_sensitivity.tsv`
for summary scores and `tables/training_group_sensitivity_by_repeat.tsv`
for individual repeats. `tables/training_set_composition_by_fold.tsv` records
how many groups and samples were used.

## Run records

`run_metadata.json` records completion status, warnings, software versions, and
input hashes. `resolved_config.yml` records the effective settings.
`split/tables/fold_validation_groups.tsv` lists the held-out groups, and
`training_group_subsets.tsv` in the model or CV tables records the training
subsets used when sampling.
