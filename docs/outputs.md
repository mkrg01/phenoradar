# Results and saved runs

Start with the expression run from the [quickstart](quickstart.md).
Paths below are relative to the run directory. Use `inspect --table`
with a table key to read a report as plain TSV, even when the file is
compressed.

```sh
phenoradar inspect runs/expression --summary --verify
phenoradar inspect runs/expression --table cv/condition_metrics
phenoradar inspect runs/expression --table model/selection
```

| Question | Start here |
|---|---|
| Which samples were used? | `cv/split_manifest`, `model/split_manifest` |
| What did the model predict for each held-out sample? | `cv/prediction_cv` |
| How well did held-out groups score? | `cv/condition_metrics`, `cv/metrics_by_validation_group` |
| Which penalty did each fit select? | Rows with `selected=true` in `cv/selection` and `model/selection` |
| How does each outer model score the same targets? | [`cv/target_predictions_by_fold`](prediction.md#compare-outer-models) |
| What did the final model predict for each target? | `prediction/prediction` and [sample pools](#sample-pools) |
| Which OGs and amino-acid sites mattered across samples? | `model/feature_importance`, `model/site_importance` and [fold stability](#outer-fold-og-importance-in-both-modes) |
| What supports one prediction? | [Contributions](prediction.md#interpret-predictions) and [sensitivity to block removal](prediction.md#sensitivity-to-individual-training-blocks) |
| How can I reuse this fit? | `model/model.prm` and [target inputs](prediction.md#score-a-new-dataset) |

## Feature weights, importance and contributions

- **Weight** describes how consistently a feature distinguishes the two
  trait states across training blocks. The default models use these
  [weights](methods.md#cross-block-feature-weights) to scale predictors
  before fitting.
- **Importance** measures how much a feature's contribution varies across
  training samples. Use the [normalized rankings](methods.md#importance-and-enrichment)
  to identify influential OGs or sites. A high rank alone gives no direction.
- **Contribution** shows how much a feature raises or lowers the log odds
  of state 1 for one sample. A highly ranked feature can contribute very
  little to an individual prediction.

Compare the final rankings in the [bundled runs](quickstart.md#fit-the-bundled-examples).

```sh
phenoradar inspect runs/expression --table model/feature_importance
phenoradar inspect runs/amino_acid --table model/site_importance
```

The expression model ranks `up` first. In the amino-acid model, the
top site is position 1 of `OG1`. Positions refer to alignment columns,
starting at 1. Use [structure mapping](structures.md) to locate a site
in a reference protein.

## Reuse a result directory

- `cv/` holds the split plan, scores, predictions, metrics and optional OG
  stability tables. Scores for evaluating generalization come from this step.
- `model/` holds `model.prm`, selection, `training_samples.tsv`,
  `metrics_final.tsv` and `feature_importance.tsv`. The last three tables
  have the same columns in both modes. Amino-acid OGs have no single
  coefficient, training SD or OG weight, so these fields are blank.
  `write_feature_reports: false` skips detailed amino-acid reports while
  preserving final OG importance.
- `prediction/` holds predictions and coverage when targets are scored.
  Join `targets.tsv` to identify holdout, external test and discovery
  samples. This directory is absent if no targets exist.
- `figures/index.html` opens an offline gallery. `figures/index.tsv`
  maps each SVG to its condition, stage and collection. Keep the directory
  together when copying it. See [redrawing figures](figures.md).
- `phylogeny/` holds optional tree inputs, ancestral states and comparisons.
- `config.yml` preserves the supplied text. To repeat a training run at the
  original input locations use `resolved_config.yml` with a fresh output path.
  To repeat a standalone prediction also supply the saved model.
- `inputs.tsv` lists input paths, sizes and modification times. Metadata,
  split plans, enrichment inputs and supplied models receive SHA-256 checksums. Set
  `runtime.hash_inputs: true` to hash the TPM and alignment files as well.
  Review absolute paths and sample identifiers before sharing a run.
- `run_metadata.json` records the status, software build, platform, timing,
  warnings and completed steps. Only `complete` identifies a finished run.
  Builds from Git record the commit and add `-dirty` for local source
  changes unless an explicit build revision was supplied.
  `artifacts.tsv` lists output keys, relative paths, sizes and checksums.
  Use `inspect RUN --verify` for the full inventory. `plot` checks the saved
  reports it reads, so a missing model or original alignment does not
  prevent redrawing. Restore missing or changed reports from the same run.
  Keep only one compression variant per table.

Use `inspect RUN --summary` to check the build, progress and key files.
While running, time since first launch includes pauses. Completed-step
time excludes the active step. The model step includes any automatic
predictions. The summary shows up to five warnings. See `run_metadata.json`
for all recorded warnings.

To continue an interrupted or failed run, repeat the same command with
the original output directory and add `--resume`. For a completed run,
use `inspect` to read the results or choose a new directory to rerun it.

```sh
phenoradar run -c analysis.yml --out runs/my-study --resume
```

Keep `.phenoradar/` in place. Resuming requires the same executable, YAML,
resolved settings and input inventory. It checks completed files by SHA-256
and moves partial outputs to `interrupted-*/`. Completed steps are reused.
An unfinished step starts over. Amino-acid tuning also reuses saved inner CV
scores and rebuilds solver state if a new λ extension needs it. A hard stop
can leave elapsed time for the interrupted step unrecorded.

Copy the directory as a unit. Sizes in the summary come from the saved
index. Add `--verify` to check all indexed files without reading the
training inputs. Use `inspect RUN` for all keys.
`inspect RUN --table KEY` accepts a key or the relative TSV path shown
in the summary. It checks the named table and streams plain TSV,
including compressed reports.

## Compress reports

Analysis reports default to Zstandard compression. Look for `.tsv.zst`
when a report is listed as `.tsv`. Index
files such as `artifacts.tsv` remain plain.
Set `output_compression: none` at the top level of the YAML to write plain
TSV and retain gzip for the optional site-means audit.
Model files and input caches keep their original formats. The binary
includes Zstandard and handles compressed plans directly, for example
`split: {strategy: plan, path: runs/demo/cv/plan.tsv.zst}`.
For other tools, use a reader that accepts consecutive Zstandard frames
or decompress with `zstd -dc report.tsv.zst > report.tsv`.

## Sample pools

By default the final fit also scores eligible targets in the supplied
inputs. Join `prediction/targets` to `prediction/prediction` on `sample_id`
for the pool and known label.

| Pool | Samples |
| --- | --- |
| `holdout` | Labeled groups used only for validation |
| `external_test` | Labeled samples with no group |
| `discovery_inference` | Samples with no label |

Other labeled groups omitted from an explicit plan are ignored. Set
`final_fit: {predict: false}` to train and save without reading targets.

`cv/split_manifest.tsv` and `model/split_manifest.tsv` list every metadata
sample per condition, its role and any exclusion or subset reason. Counts
cover outer train/validation assignments including repeats, or the one
final fit. Inner fits and block-removal refits do not count.
For each condition and outer fold, `cv/fold_diagnostics.tsv` counts groups
and samples by class after applying training subsets to the training side.

## Validation and selection

Expression `fit_id` identifies a unique training set. Amino-acid `fold_id`
identifies a split. Compare `training_group_ids` across modes. Numbers
can differ. A condition name can span many outer fits and one final fit.

- `plan.tsv` is a reusable split plan. Omit `study` when replaying it.
  `study_folds.tsv` maps expanded folds to the original fold, size and
  repeat. A replay reproduces individual fits and predictions. Reuse the
  original study configuration to reproduce the size and repeat summaries.
- `selection.tsv` gives the chosen λ and candidate scores per unique fit.
  Status is `fixed`, `cv` or `insufficient_groups`. `inner_scores.tsv` lists
  each inner split, penalty, validation size and score. Shared expression
  models have the same `inner_fit_id` within a condition and penalty.

- `metrics_cv.tsv` scores each fold. `metrics_by_validation_group.tsv`
  splits each fold by validation group. `n_pos` and `n_neg` count labeled
  prediction rows. `metric_support.tsv` counts valid folds per metric,
  training size and repeat. Outside training-size studies, `roc_curve.tsv`
  and `pr_curve.tsv` give ordered points per fold, macro and pooled curve.
- `condition_metrics.tsv` reports the
  equal-fold mean (`macro`) and all predictions together (`pooled`) per
  repeat and size. `study_summary.tsv` averages repeats. Without a study,
  `all` means every training group specified by each split.
- `pairwise_comparisons.tsv` subtracts the reference condition's macro
  scores from the named condition's scores per size and repeat. The
  earlier condition in YAML is the reference. Negative
  differences favor the named condition for log loss and Brier score.
- `timing.tsv` records elapsed seconds. The overall analysis time includes
  group summaries and parallel jobs. Shared work is timed under the first
  matching condition. Individual job times may overlap.

Metrics use unweighted validation rows. Log loss uses logits directly.
AUC counts a positive-negative pair as half a win when its logit difference
is at most `16 × f64::EPSILON × max(1, |z_pos|, |z_neg|)`. This comparison
is pairwise for AUC. Average precision (AP) sums precision times the
increase in recall, grouping scores within this tolerance of the highest
remaining score. Single-label folds have blank AUC, AP, balanced accuracy
and MCC. Sensitivity or specificity is blank if its
class is absent. A constant call with both labels present has MCC zero.
Means omit undefined values. If no inner fold supports the chosen metric,
selection stops.

## Solver diagnostics in both modes

Fit tables and `inner_scores.tsv` include the same convergence measures for
Ridge, Elastic Net and LASSO. Let $W$ be `weight_sum`, and $P$ and $D$ the
primal and dual objectives per unit of training weight.

| Column | Meaning |
|---|---|
| `objective` | Summed penalized loss $WP$ |
| `dual_gap` | $P-D$, with negative roundoff clipped to zero |
| `relative_gap` | $(P-D)/P$, blank if $P=0$ |
| `kkt_max` and `kkt_sum` | Maximum and sum of absolute KKT violations per unit weight for sparse fits |

Both [gap limits](implementation.md) must hold. `working_set_size` describes
the current working set. `gradient_scans`, `sweeps` and `expansions` count
work along a path. Inapplicable fields are blank.

`nonzero_ogs` (expression) and `nonzero` (amino acid) count slopes with
absolute value above 1e-12. This reporting threshold leaves predictions,
stored coefficients and importance unchanged. Inner amino-acid Ridge fits
skip coefficient recovery and leave this count blank.

## Expression fit tables

- `prediction_cv.tsv` gives logits, state-1 probabilities and calls at 0.5.
  Recompute ROC AUC from logits. Converting to probabilities can turn
  distinct logits into ties. Treat rankings at machine precision with caution.
- `fits.tsv` reports training sizes, preprocessing and solver diagnostics.
  `max_gradient` is the largest absolute gradient for Ridge or the maximum
  KKT violation for sparse fits, both on the summed scale.
- `training_samples.tsv` identifies the rows of each fit. Join on
  `condition` and `fit_id`.

- `fits_final.tsv` and `training_samples.tsv` describe each model and its
  training weights. `metrics_final.tsv` separates in-sample metrics from
  labeled target metrics. Use `run` for cross-validation.
- `feature_importance.tsv` ranks OGs by |coefficient| × training SD, divided
  by the sum over OGs. SD is the weighted population SD after all transforms,
  with the same weights as the fit. The table includes zero-weight OGs
  that passed prevalence. If the total is zero, all importances are zero.
  The coefficient supplies the sign. `og_weight` is the preprocessing
  weight. `cumulative_importance` gives the share through the current rank.
- `model.prm` stores all conditions, fitted transforms, OG IDs and parameters
  in one versioned file with a checksum. It contains no training samples.
  Even zero-coefficient OGs with positive preprocessing weights must be
  retained for row normalization. Keep `fits_final.tsv` for the penalty settings.

## Amino-acid outputs

Join the fit tables by `model_id` within each stage. For ordinary runs
`write_feature_reports: true` retains the site and OG rankings used in
group profiles and sequence maps. Choose when to save the larger
`amino_acid_coefficients.tsv` and `residue_effects.tsv` tables separately.

```yaml
output:
  residue_tables: final  # none, final (default) or all
```

`final` writes both tables under `model/` only. `all` includes outer CV
refits. `none` skips both tables and preserves site importance, group plots,
structure mapping and enrichment. Use `write_feature_reports: false` to omit
detailed site reports as well. In that case omit `residue_tables` or use
`none`. Set `cv_importance: true` for compact CV site scores and OG summaries.

Residue effects and importance are computed in parallel across bounded
batches of OGs. Output order and ranking tie breaks are independent of
the thread count.

- `amino_acid_models.tsv` records parameters, feature counts, objective,
  solver and diagnostics. `packed_bytes` measures the compact training
  payload. `solve_seconds` is per λ and excludes table writing.
  `gram_seconds` is charged once to the first fit using each new Gram matrix.
  `ridge_gradient_bound` bounds the maximum absolute gradient on the
  summed scale, including the intercept. QR reports the measured maximum.
  Sparse fits count a shared initial scan once per path.
- `amino_acid_coefficients.tsv` lists nonzero slopes with one-based
  alignment positions, residues, training means and the applied `feature_scale`.
- `amino_acid_predictions.tsv` separates training and validation logits
  and probabilities. Use the validation rows for held-out evaluation.
- `residue_effects.tsv` includes every training-supported residue at a
  retained site, even when its slope is zero. The effect is `feature_scale` times
  the difference between the slope and its mean under the site's observed
  training frequencies. A positive
  effect raises the log odds of state 1 relative to the training composition.
- `site_importance.tsv` ranks retained sites by the weighted population SD
  of each site's logit contribution across training samples. Sum the
  residue effects multiplied by their frequencies within a sample.
  Missing and unsupported residues contribute zero.
- `orthogroup_importance.tsv` ranks OGs with retained sites. Sum site
  contributions within each sample before taking the weighted SD, so
  opposing contributions can cancel.

Both rankings report the SD as `raw_importance`, its share of the total as
`importance`, and the running sum of shares as `cumulative_importance`.
They use the fit's training weights and normalize each model and ranking
separately. A zero total gives zero shares. These shares describe the
spread of contributions and do not partition explained variance.

In `feature_importance.tsv`, `site_importance.tsv` and `orthogroup_importance.tsv`,
`rank` is the integer display order. `midrank` averages exact ties in
positive raw importance and is blank for zero scores. Site stability
summaries use these average ranks.

## Outer-fold OG importance in both modes

With one refit per condition and fold, `cv_importance: true` writes two
tables. It defaults to true for expression `run` outside studies and follows
`write_feature_reports` for amino-acid training. Enable it independently to skip large
residue and site tables. Inner candidates never produce importance reports.

- `feature_importance_cv.tsv` gives each retained OG's training importance
  in the outer refit. Raw importance is |coefficient| × training SD for
  expression and the weighted SD of the OG's net logit contribution for
  amino acids. The single-coefficient fields apply only to expression.
  Shares sum to one per fold, or zero if all raw scores are zero.
  `rank` here is the statistical rank, averaging ties and excluding zeros.
- `feature_stability.tsv` groups OGs by condition and training size. It
  covers the union of retained OGs. Each requested fold and repeat has
  equal weight, including reused fits. Filtered OGs contribute zero to
  the mean and population SD of importance. `selection_frequency` is the
  fraction of folds with positive importance. Rank summaries include only
  those folds, using average ranks for ties. Repeated fits may share data.
  Expression also counts positive and negative slopes above the 1e-12
  absolute threshold.
  `sign_agreement_rate` is the larger count divided by their sum, blank
  if both are zero. `dominant_sign` is blank for ties.

[All guides](guide.md)
