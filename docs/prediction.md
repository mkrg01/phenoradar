# Scoring new samples and interpreting predictions

Use a Rust model from `full_run` or `final_fit`. Start with the
[quickstart](quickstart.md) outputs. The training files are unnecessary
for standalone scoring. Match the training mode and feature definitions.

```sh
./target/release/phenoradar predict -c examples/targets_expression.yml --model runs/expression/model/model.prm --out runs/new
./target/release/phenoradar predict -c examples/targets_amino_acid.yml --model runs/amino_acid/model/model.prm --out runs/new-aa
```

For your own samples, generate a separate YAML with `config --feature-mode
expression --execution-stage predict` or change the mode to `amino_acid`.
With explicit paths, expression targets use top-level `orthogroup_tpm`
and optional `metadata`. Amino-acid targets use `dataset.metadata` and
`dataset.amino_acid`. Both accept [`prep_run`](input-format.md).
Check the model and targets together with `validate -c targets.yml --model RUN/model/model.prm`.

## Expression targets

Use `examples/targets_expression.yml` for a new TPM table. No labels,
groups or training files are required. The optional
metadata file selects sample IDs in order. Otherwise all samples in the
TPM file are scored. Use the same TPM units and OG identifiers as training.
Only model OGs are retained and matched by ID. Models with identical OGs
and transforms share each normalized batch. Extra OGs are ignored.
Missing OGs enter as zero before any optional clipping. Prediction stops
if a nonempty model has no OGs in common with the entire target set.

Both `predict` and `fit` write `prediction/prediction.tsv` and `prediction/coverage.tsv` when scoring.
Explicit zeros count as observed. Check coverage before interpreting
predictions, especially for samples with no recorded model OGs. During
`fit`, join `targets.tsv` on `sample_id` for pool and known labels.

## Save and apply amino-acid models

```sh
./target/release/phenoradar fit -c examples/amino_acid_final.yml --out runs/aa-final
./target/release/phenoradar predict -c examples/amino_acid_predict.yml --model runs/aa-final/model/model.prm --out runs/aa-new
```

The final fit saves `model/model.prm` and scores eligible targets, including
holdouts. See `prediction/targets.tsv` for their IDs and labels. Set
`final_fit.predict: false` to skip target scoring. Use `cv_only` for
evaluation without a saved model.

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

The shared CLI reports signed log-odds contributions for outer validation
(`cv/`), final training (`model/`) and targets (`prediction/`, files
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

New models store OG baselines even when training reports are disabled.
Earlier model files still support ordinary predictions and raw contributions.
Refit to obtain the two reference reports.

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
./target/release/phenoradar inspect runs/expression --table cv/cv_contribution > contrasts.tsv
./target/release/phenoradar inspect runs/amino_acid --table model/og_contribution > training.tsv
```

See also [prediction figures](figures.md#prediction-figures) and
[training pool assignments](outputs.md#sample-pools).

[All guides](guide.md)
