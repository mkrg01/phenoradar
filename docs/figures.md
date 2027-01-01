# Figures and group profiles

Generate figures during training or redraw them from a saved run.
This example uses the [quickstart](quickstart.md) expression run.
Choose a new output directory for each redraw.

```sh
"$pr" plot runs/expression --out runs/redrawn
```

See [tree overlays](phylogeny.md#draw-a-tree-with-predictions) and
[protein structure views](structures.md#draw-the-selected-chain) for specialized plots.

## Figure labels and colors

PhenoRadar writes editable SVGs in `figures/` for each condition.
Open `figures/index.html` locally, filter by stage or type a sample ID,
collection or plot name. Click a thumbnail for the original SVG. Numbers
follow the data rows of `figures/index.tsv`. A redraw places both indexes
directly in the directory specified by `--out`. For the command above,
open `runs/redrawn/index.html`.

```yaml
orthogroup_names: annotations/orthodb/orthogroups.tsv
figures:
  enabled: true
  trait_state_labels: ["C₃", "C₄"]
  group_display_name: Block
  group_labels: {"01": "Poales"}
  profile_top_features: 6
  colors:
    trait_0: "#252B37"
    trait_1: "#00A878"
    accent: "#11678D"
```

Labels follow state order 0, 1. Keep them short for multi-panel figures.
Quote group IDs to preserve leading zeros. Group labels change only the
display of split groups. Tables retain the original IDs. Quote six-digit
hex colors. The accent marks OG importance, enrichment and unlabeled
prediction distributions. Set `enabled: false` to skip automatic rendering.

Use the matching ODB-mapper snapshot from phenoradar_prep. The TSV, TSV.gz or TSV.zst
needs unique `orthogroup` keys and `orthodb_name`. Optional `taxid` and
`orthodb_release` record provenance. Plots show the original name and ID,
or just the ID if the name is missing. The union of CV and final rankings is
saved in `model/orthogroup_names.tsv` (`cv/` for CV alone), even without
enrichment. Move this file with `model.prm` for automatic lookup in predict.

To redraw a completed run, omit `-c` to reuse its settings. A partial YAML
such as `figures: {colors: {accent: "#70529B"}}` changes only the accent.
Supplying `group_labels` or a list replaces that entire mapping or list.
Use `--kegg-dir annotations/kegg` to fill missing KEGG term labels.

```sh
"$pr" plot runs/expression -c colors.yml --out revised_figures
```

## Model selection and learning curves

With either default model, open `model_selection_curve.svg`. Each panel
in `cv/` shows selection within an outer training set. The curve in
`model/` uses the final training set. Points show inner CV means, bars
show one standard error when available and the diamond marks the selected
λ. A fixed penalty or a fallback for too few groups has no inner CV curve.

For a [search over multiple α values](configuration.md#conditions-and-penalties),
each α has its own curves. Only the winning α shows a diamond for a given
fit. Open `model_selection_grid.svg` to compare all α values together.
Each column is a tested λ or λ/λmax. White cells were never evaluated.
In `cv/`, numbers count outer folds choosing each pair. A shaded cell
without a number was evaluated but never selected. In `model/`, darker
cells indicate better mean inner CV scores (lower log loss or higher
balanced accuracy or MCC). The diamond marks the selected pair.

The curve and final grid use a log scale for log loss when all means
are positive and the largest is at least ten times the smallest. Curves stay
linear if any error bar reaches or crosses zero. Error limits are computed
on the original scale. Open the SVG and hover over a point or cell for
exact values.

![Optional Elastic Net grid on the bundled expression data](images/model_selection_grid.svg)

[Training-size studies](configuration.md#learning-curves) produce
`learning_curve_macro.svg` and `learning_curve_pooled.svg` per condition.
Pale dots show repeats and the line joins their means at each training
size. Each repeat uses separate scores for each size. Missing metrics
are omitted.

![Learning curves on the bundled expression study](images/learning_curve_macro.svg)

## Group profiles

Each condition has its own top OGs with positive importance. CV ranks by
mean outer-fold importance and counts each validation sample once. Final
profiles use the fitted ranking and actual training members. Each sample
counts equally. These plots describe observed values.

- Expression shows sorted dots, boxes for three or more observations, paired
  medians and the difference in medians (trait 1 minus trait 0). The display
  uses log₂(TPM + 1) regardless of the fitting pseudocount. Recorded zeros
  count. A dash means no observation or no estimable difference. Header
  counts describe the cohort. See `og_expression_group_trait.tsv` for
  observed and missing counts and `og_expression_group_contrast.tsv` for
  the differences.
- Amino acid shows the highest-importance site per OG (first position on
  ties). `residue_group_trait.tsv` averages sample frequencies at that site
  using the configured sequence aggregation within each sample. Gaps with
  no calls are excluded. `alignment_importance.tsv` covers every 1-based
  alignment column. CV averages site shares over all models, counting
  filtered positions as zero. The table includes population SD, selection
  frequencies over all models and over retained models, and global rank
  summaries for models with positive importance.
- `selected_site_sequence_map.tsv` maps up to `sequence_map_top_sites`
  positive sites per profiled amino-acid OG to every included input copy
  (default 10, zero disables). Ties use alignment order. Coordinates start at
  one. Gaps (`-`, `.`) have blank sequence positions. Ambiguous residues count
  toward position. `site_fraction` gives each copy's share of canonical calls
  within sample and site, using TPM or equal weights. Unsupported calls get
  zero. No structure download is required.

Set `figures.profile_top_features` to zero to skip these tables and plots.
With `figures.enabled: false`, the tables remain available for `plot`,
which can display fewer OGs than were saved. CV needs `cv_importance: true`.
Amino acid also needs `write_feature_reports: true`. Training-size studies
are skipped.

## Summarize predictions by a metadata column

Set `dataset.metadata.summary_group_col: family` in a run, or
`metadata.summary_group_col` for expression-only prediction. This column
is independent of the split and never used for fitting. Blank and `NA`
groups are omitted from these summaries with a warning.

`cv/group_summary.tsv` and `prediction/group_summary.tsv` report counts,
confusion cells, probability quantiles and the highest-probability sample
by condition and pool. Repeated validations use each sample's mean probability
before applying 0.5. Studies separate training sizes and repeats. The group
plot shows the median, interquartile range and range for up to 40 groups.
The counts on the right give the total number of samples and the number
predicted in each state at the 0.5 threshold.

## Prediction figures

In `confusion_matrix.svg`, rows are observed states and columns are
predicted states. Percentages use the observed row total. A dash means
that state has no observations. The matrix and probability plots count
each held-out prediction, including repeated validations of one sample.

Prediction dots run from low to high probability within each group. Each
prediction has its own rank, including ties and outliers. Boxes span the middle
50%, with a median line and whiskers to the furthest observations within
1.5 interquartile ranges. The dashed line marks 0.5. Diamonds mark means
in the trait summary. Fold panels show counts by observed trait above the
plot and omit means. They show boxes for groups with at least three samples.

CV panels use held-out group IDs when each identifies one fold, otherwise
fold IDs. Macro ROC and precision–recall curves average folds containing
both labels. Pooled curves use all labeled predictions together.

- `cv/loss_by_split_cv.tsv` pairs training and validation mean log loss for
  each selected outer fit. Each sample counts equally and penalties are excluded.
  Final training and test losses come from `model/metrics_final.tsv`.
- `performance_metrics_cv_vs_external_test.svg` compares CV macro and pooled
  results with labeled external samples. Hover over a column heading for
  counts by observed trait. Undefined metrics appear as dashes.
- `feature_counts.svg` lists exact counts per fit, separating retained sites
  from residue features in amino-acid mode. When nonzero coefficient counts
  vary, a dot plot compares them across fits. It uses a log scale if all
  counts are positive and the largest is at least ten times the smallest.
  `model_selection_feature_count.svg` plots inner-fold nonzero counts
  against λ where available. Amino-acid ridge avoids recovering inner slopes.
- `og_expression_by_confusion.svg` groups expression by TN, FP, FN and TP.
  CV uses mean held-out probability per sample. Labeled targets use the final
  model's ranking. Counts give recorded samples or recorded/total when
  incomplete. Measured zeros are included. Set `profile_top_features` to 0
  to skip these profiles.

The discovery robustness plot shows full-model probabilities of at least
0.5 and the range over completed block-removal refits.

The top 20 positive OG importances use outer-fold means for CV and the
fitted model for final importance. Signed OG coefficients are shown for
expression models. The heatmap shows importance in each outer fit.
The signed `cv_contribution_by_group_heatmap.svg` uses the same OG ranking.
Green (trait 1 color) indicates a larger mean contribution in trait 1,
dark gray (trait 0 color) the reverse. A dash marks an undefined contrast.
Repeated validations are averaged within group before the mean and positive
percentage are calculated.

Functional panels show up to 12 terms with positive members ordered by adjusted
P, raw P and descending enrichment. All cell types are shown. Filled dots
indicate adjusted P below 0.05. The vertical line marks enrichment of one.
Wide positive ranges use log₂ spacing. If the range includes zero and
extends above three, the axis uses log₂(1 + ratio) spacing. Tick labels
show the original ratios.
The OG column counts distinct background OGs in the term. `Eff. OGs`
measures how widely the observed signal is distributed. An asterisk flags
a raw P at the permutation limit, even though the column shows adjusted P.
See [enrichment methods](enrichment.md).

![Cell-type example](images/enrichment.svg)

Within each collection, the annotation matrix shows up to 20 OGs ranked
by importance among members of the displayed terms. Cell-type panels show
log₂(CPM + 1) and each cell type's percentage of an OG's total CPM.
The contribution heatmap ranks OGs by their largest share in any displayed
column. Each column partitions the observed numerator over contributing
OGs. The color scale uses the square root of the percentage, with ticks in
percent. The last row gives the combined share outside the top 20. A dash
marks an undefined share.

## Compare target predictions

In a `full_run`, `target_probability_by_fold.svg` compares [outer CV
predictions](prediction.md#compare-outer-models) with the final fit for each
target pool. Rows are ordered by final probability. Columns identify the
held-out group when each group corresponds to one fold, otherwise the fold
ID. Hover over a cell to see the probability.

## Individual prediction figures

With OG reports enabled, `figures/evidence.tsv` links each misclassification
and each unlabeled positive call to its SVG. The upper panel shows the
prediction and, when available, its range across block-removal refits
with the final penalty settings held fixed.

For targets scored during CV, each dot below the summary shows one outer
model's probability. The diamond shows the final fit. The count at the
right includes only outer models with probability ≥ 0.5. The OG panels
explain the final fit. A standalone `predict` or `final_fit` has no outer
models to display.

The second probability in the upper panel is a sensitivity check. It resets
the contributions of **all** OGs without observation support to their weighted means among
training samples with trait 0. The model and its reported prediction stay
unchanged. Open circles identify those OGs.

- In expression mode, a missing sample–OG record has no support.
  A recorded TPM of zero has support. The expression panel shows
  log₂(TPM + 1) before clipping or scaling for the model. Missing
  measurements are omitted from the boxes and shown as NA for the sample.
- In amino acid mode, an OG lacks support when none of its active sites
  have any residue mass matching a residue seen in training at that site.
  Its raw contribution is zero. Its Δ can still be positive if the trait-0
  mean is negative. Hover over an OG in the SVG to see both values.

For each OG, Δ is the sample's contribution minus the training trait-0
mean for that OG. The intercept plus all those means gives the baseline.
Adding the positive and negative Δ totals gives the predicted log odds.
**Share** is |Δ| divided by the sum of |Δ| over all OGs. Up to five OGs
per direction are shown. The “Other OGs” row combines the remaining signed Δ values
and their shares separately.

Colored points show individual training samples, ordered by value within
each trait. Boxes use the same quartiles and whiskers as the probability
plots. Each sample counts once. The reference means use fitting weights.
CV uses only the corresponding outer training set. Final predictions use
the final training set. Standalone prediction omits training distributions
when they are unavailable.

In `reference_distribution.tsv`, `training_delta` and `training_tpm` store
separate arrays for traits 0 and 1. Each array describes a distribution.
Their positions do not identify matched samples. CV saves points for
ranked OGs and quartiles for all active OGs. The final fit saves points
for all active OGs. The sample TPM is in `reference_og.tsv` or
`prediction_reference_og.tsv` for expression models.

For unlabeled positives with complete refits, `candidate_sensitivity.svg`
compares the minimum probability across the full and block-removal fits
with the probability after resetting unsupported contributions. Filled points
stay above 0.5 in every fit and at or above 0.5 after resetting. Neither check
changes the reported classification.

[All guides](guide.md)
