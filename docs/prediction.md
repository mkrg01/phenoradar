# Predicting trait states

PhenoRadar estimates the probability that each sample has the trait
(state `1`). A high probability can point to a species in which the
trait has yet to be documented. Confirming it requires independent
observations.

- **Samples included in the original inputs.** Leave unknown trait states
  blank or use `NA`. By default, `full_run` and `final_fit` score these
  samples after training and check [sensitivity to each training block](#sensitivity-to-individual-training-blocks).
  See the [worked example](quickstart.md#follow-an-unlabeled-sample).
- **Samples added later.** Run `predict` with a saved model and new
  inputs. It scores the selected samples regardless of trait labels.
  It uses the saved model without refitting.

## Score a new dataset

Use `model/model.prm` from a `full_run` or `final_fit`. It contains the
transformations learned during training. These examples use the
[quickstart models](quickstart.md#fit-the-bundled-examples).

```sh
phenoradar predict -c examples/targets_expression.yml --model runs/expression/model/model.prm --out runs/new-expression
phenoradar predict -c examples/targets_amino_acid.yml --model runs/amino_acid/model/model.prm --out runs/new-aa
```

### Targets from phenoradar_prep

For a new [phenoradar_prep analysis](input-format.md#read-a-phenoradar_prep-analysis),
save the following as `targets.yml`. Match the feature mode and orthogroup
(OG) identifiers used in training. For proteins, verify that the
[alignment columns](#save-and-apply-amino-acid-models) still correspond.
Independent alignments can differ even when they have the same length.

```yaml
feature_mode: expression
runtime: {execution_stage: predict}
prep_run: path/to/new-analysis/run.json
```

### Targets from custom files

Generate a template and edit the paths. Use
`--feature-mode amino_acid` for proteins.

```sh
phenoradar config --feature-mode expression --execution-stage predict --out targets.yml
```

Expression targets use top-level `orthogroup_tpm` and optional `metadata`.
Amino-acid targets use `dataset.metadata` and `dataset.amino_acid`.

### Validate and predict

For either input format, validate the targets against the saved model
before scoring. These commands use the expression model.

```sh
phenoradar validate -c targets.yml --model runs/expression/model/model.prm
phenoradar predict -c targets.yml --model runs/expression/model/model.prm --out runs/targets
phenoradar inspect runs/targets --table prediction/prediction
```

## Expression targets

Use `examples/targets_expression.yml` for a new TPM table. No labels,
groups or training files are required. The optional
metadata file selects sample IDs in order. Otherwise all samples in the
TPM file are scored. Use the same TPM units and OG identifiers as training.
Only model OGs are retained and matched by ID. Models with identical OGs
and transforms share each normalized batch. Extra OGs are ignored.
Missing OGs enter as zero before any optional clipping. Prediction stops
if a nonempty model has no OGs in common with the entire target set.

Explicit zeros count as observed. Check the number of observed model OGs
for each sample, especially when some OGs are missing.

## Save and apply amino-acid models

```sh
phenoradar fit -c examples/amino_acid_final.yml --out runs/aa-final
phenoradar predict -c examples/amino_acid_predict.yml --model runs/aa-final/model/model.prm --out runs/aa-new
```

The final fit saves `model/model.prm`. Set `final_fit.predict: false`
to skip target scoring or use `cv_only` for evaluation without a saved model.

The model file contains one final fit per condition, keyed by `model_id`
from `amino_acid_models.tsv`. It stores training support, means and scaled
slopes at active sites. Prediction needs no training alignments or cache.

With multiple threads, `predict` and automatic target scoring decode
OGs in parallel and add their contributions in model order. Batches use
up to 192 MiB for model sites, contributions and counts, plus decoded
inputs per worker. A larger single OG is scored directly. Use `runtime.threads: 1`
to stream one OG at a time.

Use the same aggregation, OG filenames and alignment coordinates. New
sequences must be aligned to the original columns. Width mismatches fail,
but realignment at equal width cannot be detected. Target metadata needs
only sample IDs. Include every sample in the target FASTAs.

- `prediction.tsv` reports the logit, probability, call at 0.5 and site counts.
  `supported_sites` includes mixtures with partial support (`partial_sites`).
  Only the supported fraction contributes, without renormalization.
  Novel-only calls, missing sites and missing OGs contribute zero.
- `coverage.tsv` counts matched OGs and sites per model. At least one
  active OG must match unless the model has only an intercept. A sample
  with no supported calls receives the intercept alone.

## Compare outer models

With target prediction enabled, `full_run` applies each fitted outer CV model
to the same `discovery_inference` and `external_test` samples. Each model uses
its own preprocessing, feature weights and selected penalties. These samples
do not enter model selection or CV metrics.

Compare the probabilities in [the fold heatmap](figures.md#compare-target-predictions)
or export the scores. Join `fold_id` to `cv/plan` for the training and validation groups.

```sh
phenoradar inspect runs/expression --table cv/target_predictions_by_fold
```

The final model supplies the reported prediction. Agreement across folds
measures sensitivity to training data and model selection. The training
sets overlap, so the fraction of positive calls is not a probability estimate.

## Sensitivity to individual training blocks

In both modes, `final_fit` and `full_run` write
`prediction/prediction_robustness.tsv` for `external_test` and
`discovery_inference` targets. Each training block is omitted once.
Each refit recomputes preprocessing, weights and coefficients on the remaining
blocks. The selected penalty settings stay fixed, including the ratio to the
refit's own λ maximum when using `lambda_scale: ratio`. There is no new search.

- `prediction/prediction_robustness_by_block.tsv` lists the probability,
  logit and call for each target after each successful omission.
- `refit_prob_min` and `refit_prob_max` span the successful refits.
  `weakest_refit_block_id` identifies the omission giving least support to
  the full model's label (first in training order for ties).
- `agreement_fraction` counts strict agreement with that label among successful
  refits. A probability of 0.5 counts as a tie, never as agreement.
- `min_support` is the smallest probability assigned to that label across
  the full model and all refits. `robust` requires every probability to
  stay strictly on the same side of 0.5, including the full prediction.
  Both fields are blank for `partial` or `unavailable` results, including
  training with only one block. Check `n_refits` against `n_blocks`.

This measures sensitivity to block removal. It does not change predictions,
estimate a confidence interval or trigger abstention. Set
`final_fit.block_robustness: false` to skip the extra fits.
Standalone `predict` uses only the full models stored in `model.prm`.

## Interpret predictions

Start with `prediction/prediction`. Each row gives `prob` and a call of
`1` when `prob` is at least 0.5. For a training run, look up the sample
in [`prediction/targets`](outputs.md#sample-pools) to see whether it has
a known label. Use [`inspect --table`](outputs.md) to read compressed reports.

1. **Check coverage.** Compare `observed_ogs` with `model_ogs` for expression
   or `supported_sites` with `model_sites` for proteins. A high probability
   with little input support warrants closer inspection.
2. **Check stability.** If `prediction/prediction_robustness` is available,
   check `status` and `n_refits` before interpreting `robust`. A blank value
   means the check is incomplete or unavailable.
3. **Identify the evidence.** Open the [individual prediction figure](figures.md#individual-prediction-figures)
   for a misclassification or an unlabeled positive. Read `prediction/prediction_og_contribution`
   for signed contributions to this prediction. To compare the sample with
   training samples lacking the trait, use
   [`prediction/prediction_reference_og`](#og-contributions-relative-to-training-negatives).

To find features that matter across samples, see the
[model-wide importance rankings](outputs.md#feature-weights-importance-and-contributions).

### Contribution tables

PhenoRadar reports signed log-odds contributions for outer validation
(`cv/`), final training (`model/`) and targets (`prediction/`, filenames
prefixed with `prediction_`). Only selected models enter these reports.

- `og_contribution.tsv` ranks nonzero contributions separately for each
  direction, sample, condition and fold. Positive terms favor state 1.
  Amino-acid rows include the model ID from `amino_acid_models.tsv`.
  Expression uses the fitted coefficient times the transformed input.
  For amino acids, sum the centered, scaled residue terms at each alignment
  position, then sum positions within each OG. Opposing sites can cancel.
- `contribution_summary.tsv` gives the intercept and signed sums over all
  OGs. Add the displayed OGs and both signed `other_*` OG sums to the
  intercept to recover the logit. `reconstruction_error` compares the saved
  logit to the intercept plus all OG terms, including rounding differences.
- `site_contribution.tsv` is optional. Positions are 1-based within the OG.
  Use the two `other_site_*` sums for omitted sites. Site and OG tables
  describe the same prediction at different resolutions. Use one at a time.

`contribution_top_k` (default 20) and `site_contribution_top_k` (amino acids
only, default 0) limit rows per direction. Zero disables that level. Set a
limit at least as large as the feature count to retain all nonzero terms.
Memory and output scale with the number of retained terms.

### OG contributions relative to training negatives

With `contribution_top_k > 0`, both modes also write `reference_og.tsv`
and `reference_summary.tsv` for outer validation and final training.
Target reports have the `prediction_` prefix. The baseline for each OG
is its mean raw contribution among state-0 training samples, with fitting
weights renormalized over those samples. Each outer fit uses its own
training set. For amino acids, first sum the sites within the OG.

- `delta` = raw contribution − training negative mean. Positive values
  raise the logit relative to that baseline. The table ranks each direction
  separately. `support_count` is 1 for a recorded TPM (including zero)
  and 0 for an omitted value. For amino acids it counts active sites with
  some training-known residue mass. A mixture can provide partial support.
  With no support, the amino acid contribution is zero. For example, if
  the trait-0 mean is −2, the displayed delta is 0 − (−2) = +2. This
  reflects the choice of baseline and gives no evidence for a specific residue.
- `negative_reference_logit` is the intercept plus all OG baselines.
  Add `positive_delta` and `negative_delta` to recover the logit.
  The two `other_*` fields account for terms outside the displayed ranks.
- `unsupported_og_abs_fraction` is the share of absolute deltas from OGs
  with zero support. It is blank when all deltas vanish. The summary also
  counts supported OGs among the first ten nonzero deltas per direction.
  These diagnostics use all active OGs regardless of the display limit.
- `probability_if_unsupported_terms_at_reference` subtracts the signed
  sum of unsupported deltas from the logit before applying the sigmoid.
  `crosses_0_5_if_unsupported_at_reference` flags a change in the ≥0.5
  decision. The OG table gives the corresponding single-term probability.
  These are sensitivity checks with all other terms fixed. They do not
  impute inputs, renormalize rows or change predictions.

The saved model stores OG baselines even when training reports are disabled.

### Held-out group contrasts

With `cv_contribution: true` (default), `cv/cv_contribution_by_group.tsv`
gives the mean contribution in state 1 minus the mean in state 0 for each
held-out group and OG. Summing OGs recovers the difference in mean logits.
For each condition and training size, report OGs retained in at least one
fold. They contribute zero in folds that drop them. Single-state groups
have blank contrasts.
`cv/cv_contribution.tsv` averages repeats within each group, then averages
valid groups equally, separately by condition and training size.
`cv_positive_fraction` counts the fraction of those groups with a strictly
positive mean. Both statistics are blank without valid groups. The individual
ranking limits do not affect these estimates.

For learning curves, omitted contribution settings default
to off. To extract compressed reports, use the standard table keys.

```sh
phenoradar inspect runs/expression --table cv/cv_contribution > contrasts.tsv
phenoradar inspect runs/amino_acid --table model/og_contribution > training.tsv
```

See also [prediction figures](figures.md#prediction-figures) and
[training pool assignments](outputs.md#sample-pools).

[All guides](guide.md)
