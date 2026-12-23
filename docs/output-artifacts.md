# Outputs and interpretation

Start with the files below in a run directory. Paths on this page describe
expression mode; [sequence and combined modes](amino-acid.md#outputs) add their
own tables and use different prediction filenames.

| Question | Read first |
| --- | --- |
| Did the run finish? | `run_metadata.json`: status and warnings |
| How well did it predict held-out species? | `cv/tables/metrics_cv.tsv` and `prediction_cv.tsv` |
| Which groups were held out? | `split/tables/fold_validation_groups.tsv` and `fold_diagnostics.tsv` |
| Are decisions withheld for missing information? | Each stage's `abstention_summary.tsv` |
| Which features mattered consistently? | `cv/tables/feature_importance.tsv` and `feature_stability_by_feature.tsv` |
| What did the final model predict? | `external_test/tables/prediction_external_test.tsv` and `inference/tables/prediction_inference.tsv` |
| What took the time? | `runtime/tables/timing.tsv` |

## Directory layout

```text
runs/<timestamp>_run_<id>/
  resolved_config.yml
  run_metadata.json
  split/tables/          # species pools and fold assignments
  cv/{tables,figures}/   # held-out evaluation and interpretation
  model/{tables,figures}/
  summary/tables/
  runtime/tables/
  external_test/{tables,figures}/  # full_run evaluation
  inference/{tables,figures}/      # full_run unknown-trait predictions
  model_bundle/                   # full_run reusable model
```

Stage directories may exist without data. Conditional tables and figures require
the corresponding pool, model support, or enabled setting. Missing or degenerate
plot inputs are recorded as warnings.

`predict` writes `runs/<timestamp>_predict_<id>/`;
`report` writes `reports/<timestamp>_report_<id>/`.
For multi-condition runs, see [studies](#studies).

## Predictions

| Table | Core columns | Meaning |
| --- | --- | --- |
| `cv/tables/prediction_cv.tsv` | `fold_id`, `species`, `label`, `prob` | One held-out prediction per CV species |
| `external_test/tables/prediction_external_test.tsv` | `species`, `true_label`, `prob`, `pred_label_fixed_threshold` | Final-model evaluation, `full_run` |
| `inference/tables/prediction_inference.tsv` | Same as external test; `true_label=NA` | Unknown-species predictions from `full_run` or expression `predict` |
| `inference/tables/prediction_inference_by_fold.tsv` | `fold_id`, `species`, `prob` | Unknown-species sensitivity to outer-fold training composition |
| `cv/tables/ensemble_model_probs.tsv` | `fold_id`, `model_index`, `species`, `prob` | Individual member probabilities when the ensemble has multiple models |

`prob` is class-1 probability. Hard labels use the fixed threshold 0.5;
`model/tables/thresholds.tsv` records `policy=fixed_constant` and
`derived_from_cv=false`.

Optional `uncertainty_std` is the standard deviation of member probabilities.
It measures ensemble disagreement, not a confidence interval. Unknown-species
predictions from outer folds are sensitivity diagnostics, not OOF performance
estimates for those species.

## Metrics

`cv/tables/metrics_cv.tsv` contains `aggregate_scope`, `fold_id`, `metric`,
`metric_value`, `n_pos`, `n_neg`, and `n_valid_folds`.

| Metric | Better | Interpretation |
| --- | --- | --- |
| `roc_auc` | Higher | Ranking across thresholds |
| `pr_auc` | Higher | Average Precision (`sklearn.metrics.average_precision_score`), not trapezoidal PR area |
| `balanced_accuracy` | Higher | Mean sensitivity and specificity at 0.5 |
| `mcc` | Higher | Matthews correlation coefficient at 0.5 |
| `brier` | Lower | Mean squared probability error |
| `log_loss` | Lower | Mean negative log probability assigned to the true label |

`model/tables/evaluation_contract.tsv` records exact implementations, directions,
input types, and threshold dependencies, including model-selection log loss.

| `aggregate_scope` | Meaning |
| --- | --- |
| `NA` | One fold, with a concrete `fold_id` |
| `macro` | Mean of defined fold scores; each fold has equal weight |
| `micro` | Recomputed from all pooled OOF predictions |

Single-label validation folds have `NA` for ROC AUC, Average Precision, balanced
accuracy, and MCC. Brier score and log loss remain defined. `n_valid_folds` shows
the number contributing to each aggregate; pooled micro metrics can remain
defined when individual folds are single-label.

`external_test/tables/metrics_external_test.tsv` uses the same six metrics and
schema for pooled external-test predictions in `full_run`. Its `n_valid_folds`
is `NA` because the predictions come from the final refit.

`summary/tables/classification_summary.tsv` gives pooled and per-fold OOF
confusion counts (`tp`, `fp`, `tn`, `fn`), the six metrics above, and accuracy,
precision, recall, and F1. `full_run` adds pooled external-test results. Precision is `NA` without predicted
positives; recall is `NA` without positive labels in the population; F1 is `NA`
when precision/recall is undefined or both are zero.

### Loss and group-bootstrap intervals

| Table | Content / condition |
| --- | --- |
| `cv/tables/loss_by_split_cv.tsv` | `fold_id`, `split`, `metric`, `metric_value`; train vs validation log loss |
| `external_test/tables/loss_by_split_final_refit.tsv` | Train vs external-test log loss in `full_run`; external row omitted if empty |
| `cv/tables/group_bootstrap_metrics.tsv` | Pooled OOF estimates, percentile bounds, confidence level, valid replicate counts, group and seed metadata |
| `cv/tables/group_bootstrap_replicates.tsv` | Per-replicate metric values, group counts, multiplicities, and label counts |

Loss diagnostics average sampled-set ensemble losses when multiple sampled sets
exist. Use the training/validation gap to inspect overfitting. The evaluation metrics
use the final aggregated predictions.

`performance_metrics` aligns the six metric values by held-out fold and includes
numerically labeled macro and pooled summary rows. `performance_metrics_cv_vs_external_test`
uses the same compact layout for the two CV summaries and external-test metrics.
Balanced accuracy, ROC AUC, and AP use the full 0–1 scale. The MCC axis includes
negative scores when present, and probability losses use their own scales.
The macro ROC curve averages true-positive rates at common false-positive rates.
The macro PR curve averages stepwise precision at common recall values, with the
mean positive prevalence of eligible folds as its baseline. Each curve weights
folds containing both labels equally and reports their mean AUC or AP.

Bootstrap tables require `report.group_bootstrap.enabled: true`. Each
replicate draws G groups with replacement from the G unique `dataset.metadata.split_group_col`
values, retaining every species and repeated-group multiplicity. Models are not
refitted. Check `n_valid_resamples` and `valid_resample_fraction`: single-label
replicates cannot support all metrics.

## Abstention

When enabled, prediction tables add:

| Column | Meaning |
| --- | --- |
| `information_coverage` | Model-weighted observation coverage, averaged across members |
| `abstention_threshold` | Saved fixed coverage threshold |
| `pred_label_selective` | Accepted fixed-0.5 label, or `NA` for abstention |
| `decision_status` | `accepted` or `abstained` |
| `abstention_reason` | `insufficient_information`, `no_informative_coefficients`, or `NA` |
| `missing_features_json` | Missing important features, ordered by coefficient weight |

Use `pred_label_selective` for downstream classification and candidate
selection. Coverage measures available information, not calibrated correctness;
see [coverage policies](configuration.md#missing-expression-and-abstention).

Each prediction stage also writes:

| Table under `<stage>/tables/` | Content |
| --- | --- |
| `abstention_summary.tsv` | Overall, label, fold, and available group summaries of accepted/abstained counts and selective performance |
| `abstention_features.tsv` | Missing evidence: `species`, `rank`, `feature`, `coefficient_fraction`; up to `report.figures.top_features` per species |
| `abstention_by_<group>.tsv` | Additional grouped decision summaries when metadata allows |

`decision_rate = n_accepted / n_species`. Selective metrics use accepted labeled
species only; all-abstained metrics are `NA`. `positive_error_rate` is
`FP / (TP + FP)` and `negative_error_rate` is `FN / (TN + FN)`; undefined ratios
are `NA`.

Raw metrics, loss, and classification summaries retain all species. Always
compare selective performance with decision rate. Grouped positive rates use
accepted species as the denominator, while probability summaries retain all
species. Candidate evidence includes accepted positives only.

Prediction/evaluation figures have all-species versions directly under
`<stage>/figures/` and accepted-only versions with the same names under
`<stage>/figures/accepted_only/`. These pairs are written even if nobody abstains;
empty accepted sets receive explanatory figures. Model interpretation, selection,
training loss, and bootstrap figures keep their original populations.

Neutral-expression evidence preserves raw TPM and adds `is_missing`. Missing
plot values appear unavailable rather than as zero expression. Missing inputs
and observations at the training mean both have zero standardized contribution,
but only the latter count as observed.

## Splits and model diagnostics

| Table | Content / use |
| --- | --- |
| `split/tables/split_manifest.tsv` | `species`, `pool`, `fold_id`, `fold_index`, `group_id`, `contrast_group_id`, `label` |
| `split/tables/fold_validation_groups.tsv` | Held-out groups per fold, species/label counts, and `validation_label_profile` |
| `split/tables/fold_diagnostics.tsv` | Train/validation group and label counts; `two_class_validation_metrics_defined` |
| `model/tables/training_group_subsets.tsv` | Requested/effective group counts, deterministic ranks, repeat index, selection flags |
| `model/tables/feature_filter_counts.tsv` | Feature counts before/after each filter by scope, fold, and sampled set |
| `model/tables/feature_filter_counts_summary.tsv` | Stage-wise count and retained-ratio summaries |
| `model/tables/ranked_feature_scores.tsv` | Signed effects, direction eligibility, errors/scores/ranks, retention flags, and skip reasons |
| `model/tables/retained_features.tsv` | Exact retained feature list per scope/fold/sampled set |
| `model/tables/retained_features_summary.tsv` | Retained counts and rates across sampled sets |
| `model/tables/model_sparsity.tsv` | Per-model nonzero counts, ratios, counting method, and unavailable reasons |
| `model/tables/model_sparsity_summary.tsv` | Sparsity summaries by scope and model |
| `model/tables/convergence_diagnostics.tsv` | Fit scope, candidate/model IDs, convergence status, iteration counts, warnings, and parameters |

Manifest pools are per-fold `train`/`validation`, held-out `external_test`, and
unknown `discovery_inference`. Excluded species are absent. `group_id` is the
CV group; `contrast_group_id` is the separately configured contrast pair.
External/inference rows have no fold ID.

For convergence diagnostics, `fit_scope=candidate_evaluation` identifies search
fits; `selected_model` identifies prediction models. `convergence_applicable=false`
means no iterative convergence contract, as for random forest. Logistic native
failures stop training; successful path counts include internal warm-start
points and are shared by candidates on that path. For SVM, `converged=false`
means at least one calibrated sub-estimator reached its iteration limit.

## Feature interpretation

| Table under `cv/tables/` | Content |
| --- | --- |
| `feature_importance.tsv` | `feature`, `importance_mean`, `importance_std`, model/fold counts, method |
| `feature_importance_by_fold.tsv` | Per-fold mean normalized importance |
| `coefficients.tsv` | Mean/std signed coefficients, counts, method, unavailable reason |
| `coefficients_by_fold.tsv` | Per-fold mean signed coefficients |
| `feature_stability_by_feature.tsv` | Preprocessing retention, nonzero selection, conditional selection, sign agreement |
| `feature_stability_by_fold_pair.tsv` | Nonzero-feature-set intersections, unions, and Jaccard similarity |
| `feature_stability_summary.tsv` | Overall selection, Jaccard, and sign-agreement summaries |

Importances are normalized per model, averaged within each fold, then across
folds. Standard deviations describe fold-level variation. Linear importance uses
absolute coefficients; random forest uses native feature importance. Signed
coefficients describe the configured transformed/scaled inputs; positive values
push toward class 1. Nonlinear coefficients are `NA` with an explanatory reason. Importance and signed-coefficient figures
use the same features in descending mean-importance order within each scope.

`selection_frequency` counts nonzero fold signals across all outer folds;
`selection_frequency_when_retained` conditions on surviving preprocessing.
`sign_agreement_rate` is the dominant nonzero sign fraction, reported for signed
features selected in at least two folds. Jaccard is intersection/union and is
`NA` for two empty sets. These diagnostics reuse fitted folds; changing the
evaluated feature set retrospectively would leak validation information.

`full_run` adds `model/tables/final_refit_feature_importance.tsv` and
`final_refit_coefficients.tsv`, plus corresponding `*_by_model.tsv` tables.
Their variation is across final ensemble members, not CV folds. A feature absent
from a member has zero importance/coefficient in that member's summary.

### GO enrichment

The `go_enrichment/` report uses the retained model-input OGs in each scope,
including OGs with zero coefficients. Both the background and selected sets
are restricted to OGs with a resolved GO annotation. Each OG is counted once
per term after propagation through `is_a` and `part_of`. The sign of the saved
mean coefficient defines the positive and negative sets; `all` contains their
union. One-sided hypergeometric p-values are BH-adjusted separately for each
scope and configured coefficient group.

| Path under `go_enrichment/` | Content |
| --- | --- |
| `coverage.tsv` | Model-input and selected OG counts before and after GO mapping, with tested and significant term counts |
| `cv/fold_<id>/<group>.tsv` | Per-term counts, fold enrichment, p-values, and matching selected OG IDs |
| `cv/summary_<group>.tsv` | Per-term significant and tested fold counts and median fold enrichment |
| `final_refit/<group>.tsv` | Per-term results for the model fit on all training data in a `full_run` |
| `metadata.json` | OrthoDB and GO versions and checksums, unresolved GO IDs, and test settings |

In these paths, replace `<group>` with a configured coefficient group (`positive`,
`negative`, or `all`) and `<format>` with the configured figure format.

| Figure path under the run directory | Content |
| --- | --- |
| `cv/figures/go_enrichment/fold_<id>/<group>.<format>` | Per-fold dot plots |
| `cv/figures/go_enrichment/summary_<group>.<format>` | Significant folds out of tested folds |
| `model/figures/go_enrichment/<group>.<format>` | Final-refit dot plots for a `full_run` |

Dot area encodes the selected OG count, and fill color encodes the BH-adjusted
p-value on a log scale. Both scales are shared across the report. Red labels
mark significant terms. Figure labels pair each GO term name with its ID.

CV summary bars count folds with significant enrichment. The label beside each
bar gives the number of significant folds out of the number tested for that
term. Positive and negative coefficient summaries use the trait 1 and trait 0
colors, respectively; `all` uses blue.

### KEGG enrichment

The `kegg_enrichment/` report uses accepted OG-to-KO assignments from
phenoradar_prep. Every scope uses its model-input OGs with an accepted KO
as the background for both collections, including OGs with no membership
in a tested module or pathway. An OG counts once per term even when it has
multiple contributing KOs. The one-sided hypergeometric p-values are
BH-adjusted separately within each collection, scope, and coefficient group.

The `kegg_enrichment/{module,pathway}/` directories each contain coverage,
per-fold tests, CV summary tables, and final-refit tests for a `full_run`.
The report's `metadata.json` records the annotation sources and their checksums.

| Figure path under the run directory | Content |
| --- | --- |
| `cv/figures/kegg_enrichment/{module,pathway}/fold_<id>/<group>.<format>` | Per-fold dot plots |
| `cv/figures/kegg_enrichment/{module,pathway}/summary_<group>.<format>` | Significant folds out of tested folds |
| `model/figures/kegg_enrichment/{module,pathway}/<group>.<format>` | Final-refit dot plots for a `full_run` |

Figure labels show term names and IDs when names are available. Module results
describe over-representation of membership. KEGG's logical module-completeness
evaluation is a separate analysis.

### MapMan enrichment

The `mapman_enrichment/` directory uses the same group-specific table and
figure paths as GO enrichment, with MapMan BIN identifiers and names. Tests
use retained OGs annotated at the configured BIN depth, counting an OG once
per distinct bin. `metadata.json` records the annotation method and Mercator
version. The combined `model/figures/mapman_enrichment/enrichment_summary.pdf`
shows bins significant in the final model or at least one outer fold, the number
of selected OGs in the final model, and the proportion of tested folds with
significant enrichment.

### Candidate selection diagnostics

| Table | Content / condition |
| --- | --- |
| `cv/tables/model_selection_trials.tsv` | Inner-fold scores and exact `params_json` per candidate/sample set |
| `cv/tables/model_selection_trials_summary.tsv` | Candidate mean, population std, SE, and valid fold counts |
| `model/tables/model_selection_selected.tsv` | Selected ranks, rule, source sample set, requested/effective counts |
| `model/tables/final_refit_model_selection_trials.tsv` and `*_summary.tsv` | Equivalent search evidence for final refit |

These require active candidate selection. Standard error is population standard
deviation divided by the square root of valid inner folds. The selected table
records `outer_fold` or `final_refit` scope and the rule used; percentage-based
selection records the derived requested count. See
[model selection](configuration.md#model_selection) for ranking rules.

## Figures and species evidence

Standard run, study, and prediction figures default to PDF under the matching
stage. Set `report.figures.formats` to `[svg]` or `[pdf, svg]` to request SVG.
`report.figures.top_features` limits global or species-local features; optional OG
annotations replace ID-only labels. Paths below use the default file extensions.

Figure filenames describe their content. The stage directory identifies the prediction
or training scope. Regenerating a figure removes its superseded filename in that
stage and population.

Artwork keeps axis labels, units, panel identifiers and graphical keys; explanatory
prose is omitted from the figure canvas.

Trait state 0 is dark blue, state 1 is green, and unannotated values are light
gray. In grouped probability plots, gray squares show abstained predictions.

| Purpose | Figures under `cv/figures/` |
| --- | --- |
| Performance | `performance_metrics.pdf`, `confusion_matrix.pdf`, `roc_curve_pooled.pdf`, `pr_curve_pooled.pdf`, `roc_curve_macro.pdf`, `pr_curve_macro.pdf`, optional `performance_metrics_group_bootstrap.pdf` |
| Training gap | `log_loss_by_split.pdf` |
| Probability distributions | `species_probability_by_trait.pdf`, `species_probability_by_fold_and_trait.pdf`, `probability_by_<group>.pdf` |
| Feature reliance | `feature_importance_top.pdf`, `feature_importance_by_fold_heatmap.pdf`, `feature_coefficients_signed_top.pdf`, `feature_importance_and_coefficients.pdf` (signed models with fold-level results) |
| Expression by TP/FN/TN/FP | `feature_expression_by_confusion.pdf` using `log2(TPM + 1)` |
| Stability | `feature_selection_jaccard_heatmap.pdf` |
| Filtering and sparsity | `feature_filter_funnel.pdf`, `nonzero_feature_count_by_fold.pdf` |
| Candidate selection | `model_selection_curve.pdf` |

`nonzero_feature_count_by_fold.pdf` uses bars when every group/fold has one model,
with the y-axis label `Number of non-zero features` and no repeated `n=1` labels.
With multiple models, it retains individual points, boxplots and model counts.
AA/combined runs save counts per fitted model in `cv/tables/model_sparsity.tsv`,
before any averaging of coefficients across models.

Selection curves show inner-CV means and SEs; only one-SE curves show the
one-SE eligibility threshold. Candidate details remain in tables.
Final-refit figures under `model/figures/` use the same filenames as their CV
counterparts and summarize final ensemble members.

External-test figures use `species_probability_by_trait.pdf`, `confusion_matrix.pdf`,
`roc_curve_pooled.pdf`, `pr_curve_pooled.pdf`, `performance_metrics_cv_vs_external_test.pdf`,
`feature_expression_by_confusion.pdf`, and `log_loss_by_split.pdf`. Inference figures include
`probability_distribution.pdf` and
`species_probability_cv_and_inference.pdf`. Group plots require the configured
metadata column; ROC/PR plots require a usable label population.

The confusion matrix shows cell counts and within-label percentages. Use the
classification or abstention summary tables for exact scores and decision counts.
These evaluation figures use the same implementation in expression, amino-acid,
and combined modes. Calibration uses ten equal-width probability bins and shows
the mean prediction, observed positive fraction, and species counts per bin.

### Cell-type expression

With [an atlas configured](configuration.md#cell-type-expression),
`cell_type_expression_cpm` and `cell_type_expression_zscore` are written
to `cv/figures/cell_type/` for CV-only runs and `model/figures/cell_type/` for full runs. Both use
`viridis` and label OGs with their IDs and any available OrthoDB annotations.
Expression mode ranks OGs by mean model feature importance. Amino-acid mode
sums within-model normalized position-specific scores (PSS) across sites and
fitted models for each OG. Only positive scores enter the ranking.
`report.figures.top_features` applies per modality. Combined mode lists the top
expression OGs followed by the top amino-acid OGs, with an overlapping OG shown
once. Runs with no positively ranked OGs record a warning.

For each cell type, CPM divides the sum of counts for the genes mapped to an OG
by the sum for all genes in that cell type and multiplies by one million. The
CPM figure uses `log1p` color scaling with a CPM colorbar scaled to the plotted
values. The z-score figure centers each OG across displayed cell types and
divides by the sample standard deviation. Unmapped OGs and zero-count libraries
are shown as NA. Rows with
fewer than two observed cell types or no variation also have NA z-scores.

In eligible full runs, `model/figures/cell_type/cell_type_enrichment_null_<group>` shows the
observed mean OG expression share (%) against the simulated null for each cell
type and configured coefficient group (`positive`, `negative`, or `all`). The
corresponding table is `model/tables/cell_type/cell_type_enrichment_<group>.tsv`. Figures
follow `report.figures.formats`. Tables record the observed and expected
shares, central 95% of the null distribution, and raw and Holm-adjusted one-sided
p values.

Expression mode groups OGs by the sign of the mean coefficient across final
model members. In amino-acid mode, any residue state with a coefficient of the
requested sign in any member selects its OG, so sign groups can overlap. `all`
is the union, counting every OG once. The common background includes all retained
OGs with positive atlas counts across the included cell types. For each of 50,000
draws, sample the observed number of OGs without replacement. Expression mode samples uniformly.
Amino-acid mode weights each draw by the number of distinct retained alignment
positions per OG. Each OG contributes equally when averaging its fractions of
total CPM. Types with zero library counts are excluded, and Holm correction
covers the tested cell types separately within each coefficient group.
Testing requires at least two cell types and both
selected and unselected OGs with atlas counts.

### Expression and residue frequency

Expression and residue-frequency distributions use the same two-column layout in
PDF and SVG. They show TP/FN/TN/FP in the same order as tree legends, with one point
per observed species and available / total counts. Expression uses `log2(TPM + 1)`
and AA uses residue frequency (0–1). Missing observations are excluded from the plotted
values. Boxes require at least three observations. Combined runs show both input
types; their expression plots use the existing raw-expression cache.

### Local evidence PDFs

Linear models can produce:

| Directory | Species / fitted models used |
| --- | --- |
| `cv/figures/species_evidence/{false_positive,false_negative}/` | Raw fixed-0.5 OOF errors; only their actual held-out-fold models |
| `cv/figures/species_evidence/abstained/` | The same OOF error diagnostics for withheld decisions |
| `external_test/figures/species_evidence/{false_positive,false_negative}/` | Fixed-0.5 final-refit errors; predictions from all outer-CV members on each external species |
| `external_test/figures/species_evidence/abstained/` | The same error diagnostics for withheld external decisions |
| `inference/figures/candidate_evidence/<phylo_group>/<probability_bin>/` | Accepted positive candidates; final models or loaded bundle members |

Inference candidates are grouped by phylogenetically imputed probability of
trait state 1: `phylo_0` for probabilities below 0.5, `phylo_1` for probabilities
at least 0.5, and `phylo_unclassified` when an imputed probability is unavailable.
With no phylogenetic imputation results, all candidates are under `all`.
Each group retains the existing model probability bins. The candidate manifest
records `phylo_group`, `phylo_prob`, and the relative PDF path.

Thin horizontal bars use the saved fold or model IDs. A dotted line marks 0.5.
On external-test figures, a solid red line marks the final-refit probability.
Signed contributions are shown with full feature annotations and identifiers.
Expression panels show individual reference values beside boxplots and mark the
target with a black diamond. Boxes span the interquartile range and mark the
median. Whiskers reach the most extreme observations within 1.5 times that
range. The number of observed reference values can vary by feature. Long labels
or larger feature sets can increase the page height to keep the text readable.
The model-input panel shows the values after the configured expression
transform, training-fitted scaling, and missing-value policy. With standard
scaling, these values are z-scores. Diamonds show the target species' actual
inputs for the models that retained the feature. The reference distributions
pool those models' inputs. PDFs with this panel are 245 mm wide.

Figures showing the binary trait use blue for label 1 and vermilion for label 0.
In the expression panels, triangles and circles also distinguish those labels. Use the
species manifest and reference-expression table for the species identity, exact
probabilities, and sample sizes in a manuscript caption.

Local features are ranked by mean absolute contribution. Absent member features
contribute zero. The line above the contribution panel adds the intercept,
shown OG contributions, and the sum for the remaining OGs. The result is the
positive trait's log-odds for logistic regression and the decision score for a
linear SVM. With multiple models, the equation uses the mean model score, while
the probability panel shows the configured aggregation of model probabilities.
The per-species tables record the score scale in `linear_score_kind`, the
intercept in `linear_score_intercept`, and the sum over all OGs in
`linear_score_feature_sum`. The equation rounds the displayed terms so they add
to the displayed total.

CV references include only species sampled for that target's training fold.
External-test contributions and model inputs come from the final refit, with
known-trait training/CV references. Each bar uses its outer-CV member's own
fitted preprocessing. Inference candidates can show outer-fold prediction
sensitivity alongside the final probability. Expression
`predict` shows bundle-member probabilities instead. Nonlinear models skip
local linear PDFs with a warning.

Underlying tables include `cv_species_evidence.tsv`,
`cv_species_feature_evidence.tsv`, and `cv_species_reference_expression.tsv`
under `cv/tables/`. The latter two record the plotted values in
`target_model_input` and `model_input` when one model retained the feature.
When several models retained it, the `target_model_inputs_by_member` and
`model_inputs_by_member` columns map model indices to their input values.
Candidates use `candidate_evidence_candidates.tsv`,
`candidate_feature_evidence.tsv`, and `candidate_reference_expression.tsv` under
`inference/tables/`. External test uses `species_evidence.tsv`,
`species_feature_evidence.tsv`, `species_reference_expression.tsv`, and
`species_model_probabilities.tsv` under `external_test/tables/`. The external
manifest includes the observed and predicted labels. Each PDF directory has a
species or candidate manifest with relative paths and probability summaries.

### Groups and trees

`<stage>/tables/group_summary_<group>.tsv` reports species/label counts, positive
decision rates, probability quantiles, uncertainty, and top species. Group names
come directly from `dataset.metadata.summary_group_col` in every feature mode. The matching figure
is `probability_by_<group>.pdf`; for example, `order` produces
`probability_by_order.pdf`. Filename suffixes are normalized to lowercase with
underscores for punctuation.

With `dataset.tree_path`, tree tables include `tree_prediction_cv_annotation.tsv`,
`tree_contrast_pairs_annotation.tsv`, `tree_feature_heatmap_annotation.tsv`, and
stage-specific external/predict annotations. They support ggtree reuse; predicted
species absent from the tree stay in annotation tables.

Toytree figures include `tree_feature_heatmap_log2_tpm.pdf` and
`tree_feature_heatmap_zscore.pdf` for CV, external-test and inference species.
Tree heatmaps rotate sibling subtrees to show ascending group IDs from the top
where the topology allows. Numeric IDs use numeric order. The figures retain the
tree's clades and use the same orientation for filtered species.
External/inference features are selected by the final trained models.
AA/combined runs instead write `tree_feature_heatmap_amino_acid.pdf`.
They also write `amino_acid_composition_by_group_trait.pdf` and the matching
`amino_acid_group_trait_composition.tsv`:
equal-species residue compositions at the same PSS-ranked sites, by split group and
observed trait, with species counts, mean OOF probability and observed-site fractions.
Groups follow ascending ID order (numeric for numeric IDs). Full annotation names are retained and
the legend groups residues sharing a Zappo color.

All feature modes also write CV OG-expression diagnostics when
`dataset.orthogroup_tpm.path` contains the selected species and OGs. Each OG
gets a plot per requested format under `cv/figures/og_expression_by_group_trait/`,
such as `01_17392at3193.pdf` or `01_17392at3193.svg`. The shared heatmap
`og_expression_by_group_trait_heatmap` is saved directly under `cv/figures/`.
The additional `og_expression_by_group_trait_contrast_heatmap` shows the
difference between trait 1 and trait 0 medians, with gray cells where either
median is unavailable.
Groups follow ascending ID order (numeric for numeric IDs) in all of these displays,
regardless of tree order.
Observed classes use the configured trait name in figure headings and legends,
such as `C4: 0` and `C4: 1`.
AA selects unique OGs among the PSS-ranked sites;
expression selects the top-importance OGs; combined uses their union. Distributions
show one point per species, sorted within group and observed trait, with boxes for
n ≥ 3. The heatmap shows median `log2(TPM + 1)` on a shared scale. Raw observed TPM
is used: duplicate coordinates are summed, explicit zeros retained, absent entries
excluded, and no imputation applied. OG TPM is distinct from sequence-level TPM;
AA runs without OG TPM omit these diagnostics. The matching tables are
`og_expression_species.tsv` and `og_expression_group_trait_summary.tsv`, including
total, observed, missing and zero counts. Accepted-only outputs use the existing
`accepted_only/` directories. Names wrap in full; no tree is required.

Feature heatmaps include colored trait and probability columns, split-group IDs,
and dashed boundaries between adjacent groups. Fold IDs and distinct fold boundaries
are also shown when groups and folds do not correspond one-to-one. Group labels
replace fold labels in CV figures only when that correspondence is verified.
Standalone group and prediction trees (`tree_group.svg`, `tree_prediction_cv.svg`,
`tree_prediction_external.svg`, `tree_prediction_predict.svg`) are retired across
stages; regenerating figures removes earlier full and accepted-only variants.
Annotation TSVs remain available.
Heatmap values and annotations are retained in
the long-form table. Top features follow importance ranking; z-scores are within
feature across included species. Optional
[phylogenetic outputs](phylogenetic-imputation.md#outputs) live under `inference/`.

## Timing and provenance

`runtime/tables/timing.tsv` has `scope`, `stage`, `fold_id`, `sample_set_id`,
`candidate_index`, `started_at_sec`, `ended_at_sec`, and `duration_sec`.

Start with `scope=run, stage=total` (or `scope=predict` for expression prediction).
Narrow to outer folds, sampled sets, candidate scoring, or figure jobs to locate
cost. All offsets use one monotonic clock. Nested and parallel durations overlap;
do not sum them as elapsed time. Logistic path-scoring rows may have no candidate
index because one interval covers a whole path.

`run_metadata.json` records status, warnings, timing, input hashes, seed policy,
PhenoRadar version/build, and dataset/split/experiment fingerprints. Git fields
describe the imported PhenoRadar checkout; installed distributions do not borrow
Git identity from the invocation directory. Prediction additionally records
source-bundle hashes and available exporting-build provenance.

Successful statuses are `cv_completed`, `full_run_completed`, and
`predict_completed`. Warnings include skipped figures and convergence diagnostics;
review them before interpreting missing results.

## `predict` artifacts

Expression prediction writes effective `resolved_config.yml`, `run_metadata.json`,
`runtime/tables/timing.tsv`, and the inference predictions described above.
Optional inference outputs include grouped summaries, abstention tables, tree
annotations, and local evidence PDFs.

`inference/tables/candidate_model_probabilities.tsv` contains `species`,
zero-based `model_index`, and `prob` for fitted bundle members. Its manifest
reports `n_bundle_models` and probability summaries. Missing reference expression
is marked unavailable; it is never inferred from predictions.

Main figures are `probability_distribution.pdf`, optional
`prediction_uncertainty.pdf`, `probability_by_<group>.pdf`, and
`tree_feature_heatmap_log2_tpm.pdf` and `tree_feature_heatmap_zscore.pdf` (when a
usable tree and expression profiles are supplied) under `inference/figures/`.

## Studies

Multi-condition runs write `runs/<timestamp>_study_<id>/` with an archived source
config, shared split, and full run artifacts under `conditions/`.

| File | Meaning |
| --- | --- |
| `condition_manifest.tsv`, `config_differences.tsv` | Ordered conditions and changed settings |
| `study_metadata.json` | Study status and provenance |
| `tables/condition_metrics.tsv` | Absolute OOF metrics and available bootstrap intervals |
| `tables/pairwise_comparisons.tsv` | Every unordered condition pair; positive `improvement_a_over_b` favors A, including losses |
| `tables/training_group_sensitivity.tsv` | Group-count study summaries across subset repeats |
| `figures/condition_metrics.pdf` | Metrics in configured condition order |
| `figures/training_group_sensitivity.pdf` | Mean, IQR, and min–max across subset repeats |

Pairwise intervals match bootstrap replicate IDs on the shared groups and seed.
Sensitivity plots use effective mean training groups per fold.

## `report` artifacts

| File | Meaning |
| --- | --- |
| `report_manifest.json` | Selection, options, skipped runs, comparison compatibility, and report-generating build |
| `report_runs.tsv` | Included runs, status/timing, software provenance, metric definitions/values, and fingerprints |
| `report_ranking.tsv` | Runs with valid metrics, sorted by the selected better direction and assigned ranks |
| `report_warnings.tsv` | `run_id`, `run_dir`, `warning_type`, `message` |
| `report.md`, `report.html`, or `report.json` | Optional narrative selected by `--output-format` |
| `figures/` | Metric ranking, comparison, and multi-stage breakdown in PDF by default |

Unknown metric definitions are recorded as `NA`. The manifest records experiment
compatibility and software version/build warnings. See [report controls](cli-reference.md#report).

## Model bundle

Expression `full_run` exports:

| File | Purpose |
| --- | --- |
| `bundle_manifest.json` | Format, file inventory/checksums, threshold policy, exporting-build provenance |
| `feature_schema.tsv` | Ordered union of model-consumed features |
| `transform_feature_schema.tsv` | Complete raw schema required before rank transforms |
| `preprocess_state.joblib` | Model-local selected features, transformations, scalers, missing/abstention policies |
| `model_state.joblib` | Fitted models |
| `thresholds.tsv`, `resolved_config.yml` | Saved decision contract and training settings |
| `reference_expression.parquet`, `orthogroup_annotations.parquet` | Optional portable interpretation snapshots |
| `observed_traits.parquet` | Optional known-trait references for phylogenetic context |

Loading validates format, required files, sizes/checksums, and schema/state
consistency.

Expression references cover nonzero final-model features and known-trait
training/CV species, excluding external-test and unknown species. Unavailable
references are marked in prediction outputs.
Sequence/combined bundles have [separate formats and alignment requirements](amino-acid.md#prediction).

When validation groups and folds have a one-to-one correspondence (including
LOGO), non-negative integer group IDs are reused as `fold_id`. For example,
held-out group `10` is fold `10`, including noncontiguous or zero-based IDs.
This applies to outer and inner CV in every feature mode. Other group labels or
multi-group validation folds retain sequential IDs and their group mapping.
`split_manifest.tsv` also records the original 1-based `fold_index` (null outside
CV). Execution and random seeds retain this index, so renaming IDs does not
change splits, sample selection or stochastic model initialization.
