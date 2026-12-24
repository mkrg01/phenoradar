# Read the results

The CLI prints the new run directory under `runs/`. Open
`cv/figures/performance_metrics.pdf` for cross-validation and
`run_metadata.json` for completion status and warnings. The run's
`resolved_config.yml` records the settings used.

## Predictions and performance

| File | Predictions used |
| --- | --- |
| `cv/tables/prediction_cv.tsv` | Held-out predictions from the outer folds |
| `external_test/tables/prediction_external_test.tsv` | Final-model predictions for the reserved labeled test set |
| `inference/tables/prediction_inference.tsv` | Final-model predictions for unclassified samples, or predictions from a saved bundle |

`prob` is the probability assigned to state 1. The `true_label` column contains
the observed state when available. `pred_label_fixed_threshold` uses a threshold
of 0.5. Use `sample_id` to join these tables to your metadata or the `species`
column in `split/tables/split_manifest.tsv`. Read identifiers as strings.
Missing results are written as `NA`.

`cv/tables/metrics_cv.tsv` gives scores for each fold, for the pooled
held-out predictions, and for the macro mean. The pooled score is calculated
once from all held-out samples. The macro mean gives each fold with a defined
score equal weight. Log loss and Brier score are available for single-state
folds. PhenoRadar reports the other four metrics for folds with both states.
Check `n_valid_folds` when reporting macro scores.
`external_test/tables/metrics_external_test.tsv` gives
pooled test-set scores for the final model.

`cv/tables/roc_curve_macro.tsv` and `pr_curve_macro.tsv` save the plotted macro
and per-fold curves with their ROC AUC or average precision. Preserve
`point_index` within each curve. For PR curves, draw steps after each point for
the descending-recall fold curves and before each point for the ascending-recall
macro curve.

### Abstention

When the information gate is enabled, `pred_label_selective` is `NA` for
withheld calls. `decision_status` and `information_coverage` explain the
decision. Use `abstention_summary.tsv` in each stage's tables directory for
accepted counts and selective metrics. Accepted-only figures and macro curve
tables use an `accepted_only/` subdirectory where those results are defined.

## Feature importance and coefficients

Start with `cv/tables/feature_importance.tsv` and `coefficients.tsv` for
expression models. Importance measures the magnitude of a coefficient relative
to the other coefficients in its model. The signed coefficient gives its
direction. Positive coefficients favor state 1 as the model input increases.

CV summaries describe the outer-fold models. Use the `*_by_fold.tsv` tables
or `feature_stability_by_feature.tsv` to see how consistent a feature was
across folds. `model/tables/final_refit_feature_importance.tsv` and
`final_refit_coefficients.tsv` describe the separate final model. Use the
[sequence outputs](amino-acid.md#read-site-results) for residue-level results.

## Evidence for individual predictions

Look in `cv/figures/species_evidence/` or
`external_test/figures/species_evidence/` for misclassified samples. The
inference directory has `figures/candidate_evidence/` for accepted positive
calls. Use the manifest in each figure directory to find the sample's panels.
The matching tables hold contributions and reference measurements.

For CV errors, the contributing model and reference samples come from the
sample's outer training fold. Test and inference contributions come from
the final fit. Predictions from other folds in those plots show how the
probability varies with the training set. Ensemble spread measures model
disagreement. Tree annotations keep the fixed and selective calls in
`pred_label_fixed_threshold` and `pred_label_selective`.

See [functional reports](functional-reports.md) for annotations, or
[phylogenetic imputation](phylogenetic-imputation.md#read-the-comparison)
to compare expression or amino-acid predictions with the tree.

## Studies

Open `condition_manifest.tsv` in the study directory to find the run behind
each condition. `tables/condition_metrics.tsv` summarizes pooled CV scores.
A positive `improvement_a_over_b` in `tables/pairwise_comparisons.tsv` favors
condition A, including for loss metrics where smaller values are better.

For training-size comparisons, use `tables/training_group_sensitivity.tsv`
for summaries and `training_group_sensitivity_by_repeat.tsv` in the same directory
for individual scores. `training_set_composition_by_fold.tsv` gives actual
training group counts and sample counts by trait state, condition, repeat, and
outer fold. IQR bands in these figures describe variation across subsampling
repeats.

## Check or reproduce a run

Use `split/tables/fold_validation_groups.tsv` to verify which groups were held
out. Look for `training_group_subsets.tsv` in the model or CV tables to verify
which samples were actually used for training. `run_metadata.json` records input
hashes, software provenance, and any skipped reports. For elapsed time, use
the `total` stage of `runtime/tables/timing.tsv`. Individual stages can run concurrently.
