# Amino-acid and combined modes

Use orthogroup (OG) amino-acid alignments alone or jointly with expression.
All modes share the YAML schema, grouped CV, sampling, weights, model
selection, logistic regression, and arithmetic-mean ensembles.

Training uses [packed column blocks or sparse CSC matrices](#caching-and-memory).
Both formats shift the exact mode learned from each training column to zero.
PhenoRadar converts the unpenalized intercept back to the original centered
basis before saving and reporting. Floating-point differences between solver
paths can affect coefficients or selected sites, especially with weak regularization.
Combined models keep the expression preprocessing and its separate penalty.

Grid-search inner folds share a memory-bounded process queue across outer scopes.
Refits use separate short-lived processes; final selection can overlap outer CV.
Scores and reports retain their original fold/candidate order. Source installs build optional
C kernels when a C compiler is available; otherwise the NumPy implementation
is used. Neither optimization needs configuration or changes the lambda path.

## Start a sequence run

Start with [config_amino_acid.yml](../config_amino_acid.yml) from the repository.
Run from the directory containing `c4_dataset/` or edit the input paths.
Use metadata, alignments and sequence TPMs from the same PhenoRadar Prep analysis.
If you have no dated tree, set `dataset.tree_path` to `null`.

```bash
phenoradar config -c config_amino_acid.yml --out resolved.yml
phenoradar run -c config_amino_acid.yml
```

The example runs grouped CV. Add `--execution-stage full_run` to the run
command to refit, export a model and predict held-out and unlabeled species.
Sequence TPMs weight residues within each species. The separate
`dataset.orthogroup_tpm` table is optional and supplies expression plots.
See the [metadata format](data-format.md#metadata-tsv) for required columns.

## Inputs

Each `.faa`, `.fa`, or `.fasta` file, optionally gzip-compressed (`.gz`),
directly in `dataset.amino_acid.alignment_dir` is one OG;
its name after removing the FASTA and optional `.gz` suffixes is the OG ID.
No manifest is needed. Records within each OG
must have unique IDs and equal alignment lengths.

The FASTA ID is the first header token. It must match an exact metadata species
ID or that ID followed by `_` and a gene suffix. Ambiguous matches fail.
Explicit sequence maps are unsupported.

Canonical residues are `ACDEFGHIKLMNPQRSTVWY`; `-` and `.` are gaps. Other
letters and `*` are unknown: preserved for coordinates, excluded from frequency
denominators. Invalid non-sequence characters fail validation. Missing
species/OG combinations remain unknown, not evidence of gene absence.

### Aggregation

| `preprocess.amino_acid.aggregation` | Species-level representation |
| --- | --- |
| `aa_frequency` | Equal-gene canonical-residue frequencies at each site |
| `best_covered` | One gene per species/OG, chosen on training-frozen quality-filtered columns |
| `tpm_weighted_frequency` (default) | Canonical-residue frequencies weighted by gene TPM |

Weighted mode additionally requires:

```yaml
dataset:
  amino_acid:
    sequence_tpm_path: data/sequence_tpm.tsv.gz

preprocess:
  amino_acid:
    aggregation: tpm_weighted_frequency
```

The TSV (optionally gzip-compressed) has `species`, `sequence_id`, `tpm`.
Every imported alignment record needs exactly one finite, non-negative TPM;
missing or duplicate matching keys and invalid matching values are errors.
Keys use complete FASTA IDs; extra rows are ignored. Other aggregation modes
ignore this input.

At each site, residue weights are divided by total TPM of genes with a canonical
residue. Gaps, unknowns, and zero-weight genes contribute nothing. A zero
denominator is missing, with no unweighted fallback. Scaling all TPMs within a
species/OG leaves the frequencies unchanged; total OG expression requires
[combined mode](#joint-expression-and-amino-acid-mode).

An aggregation list compares modes on the same alignments and split. Weighted
conditions retain the additional TPM hash, which must agree across those conditions.

## Preprocessing

Every sampled outer/inner training set and final refit learns its own site set,
representatives, major residues, scores, and means. Validation and inference rows
never determine them.

| Setting | Default | Meaning |
| --- | --- | --- |
| `preprocess.amino_acid.site_filter.min_sample_fraction` | `0.8` | Fraction in `(0, 1]` of all training species callable at a site |
| `preprocess.amino_acid.site_filter.min_residue_states` | `2` | Required distinct canonical states, from 2 to 20 |
| `preprocess.amino_acid.ranked_site_filter.method` | `none` | `none`, `within_contrast_group`, or `unpaired` |
| `preprocess.amino_acid.ranked_site_filter.max_sites` | `2000` | Retained-site limit for ranking; ignored with `none` |
| `preprocess.amino_acid.ranked_site_filter.min_contrast_groups` | `2` | Positive valid-group minimum for within-contrast-group ranking |

Processing order:

1. Screen callability using all training species, including those without the OG.
   Weighted mode requires a positive-TPM canonical residue.
2. Compute frequencies and screen residue variation.
3. For `best_covered`, select the gene with most canonical residues on the
   quality-filtered columns; ties use sequence ID, and zero coverage selects
   none. Freeze these scoring columns, then recheck coverage/variation on the
   representatives without selecting genes again.
4. Optionally rank sites. `within_contrast_group` takes the norm of equally averaged
   within-group phenotype-frequency contrasts and requires enough valid contrast groups
   per site. `unpaired` uses phenotype mean-composition differences. Neither
   imposes a direction. Ties use OG ID and input column order. With `none`,
   neither ranking nor the `max_sites` limit applies: all quality-passing sites
   are retained.
5. Freeze model sites, encode all training-observed residue states, and center
   frequencies on training means. Missing or previously unseen state mass receives
   the mean and has zero contribution; known mass in a partly novel composition
   retains its effect.

Sequence features are centered without variance scaling. `best_covered` uses the
same representatives for ranking and fitting, even after sites are removed.
Validation/prediction selects its genes on the training-frozen scoring columns.
Minor-sample/group counts remain descriptive QC fields, without filtering sites.

## Joint expression and amino-acid mode

Set `feature_mode: combined`, supply both `dataset.orthogroup_tpm.path` for OG expression
and `dataset.amino_acid.alignment_dir`, and use neutral expression preprocessing. The default
TPM-weighted aggregation also requires `dataset.amino_acid.sequence_tpm_path`:

```yaml
feature_mode: combined

dataset:
  metadata:
    path: data/species_metadata.tsv
  orthogroup_tpm:
    path: data/tpm.tsv
  amino_acid:
    alignment_dir: data/alignments
    sequence_tpm_path: data/sequence_tpm.tsv.gz

preprocess:
  expression:
    absent_feature_fill: nan
    missing_expression:
      method: neutral
    expression_transform:
      method: log1p
    feature_scaling:
      method: standard
model_selection:
  selected_candidate_count: 1
  inner_cv_strategy: logo
  search_space:
    lambda: [0.0001, 0.001, 0.01, 0.1]
    alpha: [1]
    amino_acid_penalty_ratio: [0.1, 0.3, 1, 3, 10]
```

Use `preprocess.expression` for expression and `preprocess.amino_acid` for sequences. All three
sequence aggregations are supported. Both blocks share species, sampling,
weights, and splits, with filters/scalers/representatives fitted separately in
each training fold. OGs need not occur in both modalities. Every training species
must occur in both input types; missing individual OGs/sites remain neutral.

Combined mode fixes `alpha=1` (LASSO). The objective is weighted logistic loss plus:

```text
lambda × (sum(abs(expression coefficients)) + ratio × sum(abs(AA coefficients)))
```

The positive AA/expression penalty ratio defaults to 1; larger values penalize
AA more. Inner CV can select both lambda and ratio. Native penalty normalization
is compensated so retained column counts do not change this definition.
The additive model may select only one modality; it has no expression-by-residue
interactions. Combined mode currently rejects phylogenetic imputation.

## Information coverage

When abstention is enabled, sequence coverage weights site observation fractions
by each site's PSS (sum of absolute fitted residue coefficients) and normalizes
within each model.
Frequency-mode observation combines callable-gene fraction and known residue
mass. Weighted mode uses callable OG-TPM fraction times known residue mass,
not a fraction of all transcriptome TPM. Intercept-only members contribute zero.

Combined models use absolute-coefficient expression coverage and PSS-weighted AA
coverage. Per-model joint coverage is the minimum over modalities with selected
coefficients; unused modalities impose no requirement. An intercept-only model
has zero coverage. Missing prediction evidence is neutralized and assessed
through this gate.

Ensemble coverage is the arithmetic mean of member coverages. It is an
information-availability measure, not calibrated correctness. Raw CV metrics
still include every OOF species, independently of selective decisions.

## Outputs

AA and combined runs write nonzero coefficients in Parquet and selected-site
details and summaries in TSV.

- `model_nonzero_coefficients.parquet` stores every exactly nonzero model coefficient,
  including values below the stability tolerance. `report_models.parquet` gives its
  scope, sample, candidate and modality-specific L1 normalization constants.
- `feature_dictionary.parquet` stores each retained feature once, using
  `report_orthogroups.tsv` for OG names. Each model has a dense `retention_index`
  `r` in `report_models.parquet`; bit `r % 64` of `retained_word_{r // 64}` records
  its retention. External `model_id` values remain unchanged. An unset bit denotes
  exclusion, rather than a fitted zero. `compact_report_manifest.json` describes the format.
- Coefficient/importance and feature-stability TSVs contain selected features plus
  plot padding. Fold averages still include all models and zero/absent folds;
  global stability summaries still count all evaluated features.
- `amino_acid_site_effects.tsv` keeps every observed residue at each model's selected
  sites, including zero coefficients, with training means, active-state flags and
  reference-residue effects. Site QC covers these sites. Unselected-site means and
  detailed QC are intentionally omitted. `amino_acid_site_qc_summary.tsv` retains
  all-site counts and QC means/minima/maxima for each training context.
- `amino_acid_site_scores.tsv` stores PSS, its per-model normalization and ranks.
  Rows with zero PSS are implicit. OG QC and
  global site/filter summaries remain available.
- `best_covered` includes the representative gene in each selected-site coordinate
  map row.

For Python analysis, `phenoradar.amino_acid_compact_reports.read_model_coefficients`
reads the coefficients and derives feature names and importance.

Standard split, CV metric, coefficient, and feature-stability
tables use the normal stage directories. Sequence-specific tables include:

| Table | Content |
| --- | --- |
| `alignment_inputs.tsv`, `sequence_correspondence.tsv` | Input hashes and sequence/species mapping |
| `sequence_tpm_input.tsv` | Weighted input identity, matched/zero counts, cache path/hit status |
| `amino_acid_og_qc.tsv`, `amino_acid_site_qc.tsv` | OG-level and selected-site coverage, variation, and scoring diagnostics |
| `amino_acid_site_qc_summary.tsv` | Aggregate diagnostics for all retained sites |
| `amino_acid_site_effects.tsv` | Effects versus training major residue and local contribution summaries |
| `amino_acid_site_scores.tsv` | Per-model/site sum of absolute residue coefficients for sites with nonzero scores |
| `amino_acid_site_stability.tsv`, `amino_acid_og_stability.tsv` | Selected-fold fractions, including fractions conditional on eligibility |
| `amino_acid_local_contributions.tsv` | Leading per-model site effects, observation fractions, and gene counts |
| `selected_site_sequence_map.tsv` | Original residues, sequence checksums, and coordinates; weighted mode adds gene TPM and callable-site weight fractions |

PSS scores are written in `cv/tables/`, `model/tables/` for
refits, and `inference/tables/` for bundle predictions. Keys include model scope,
sampled set, candidate, OG, and original alignment position. Scores are computed
per model, normalized by that model's total, and ranked with shared ranks for
ties. Site selection,
stability, and coverage use PSS. Selection and stability require PSS > `1e-12`.

Coordinates are one-based: alignment positions refer to the original MSA;
sequence positions count non-gap characters, including `X` and `*`. Gap coordinates
are empty.

### Functional enrichment

Enable `report.go_enrichment`, `report.kegg_enrichment` or
`report.mapman_enrichment` with `enabled: true`. Set the OrthoDB release
for GO and the respective annotation directories for KEGG and MapMan.
See [configuration](configuration.md#enrichment-coefficient-groups) and
[output tables](output-artifacts.md#go-enrichment).

Each outer fold and the final refit (in `full_run`) use their own retained
OGs as background, restricted to eligible annotations. Each OG with any
nonzero residue coefficient counts once in the default `all` group, even
across multiple sites and model members. Positive and negative groups
may overlap. The hypergeometric test gives each OG equal weight. OGs with
more retained sites have more opportunities to be selected.

For a completed run, keep `report_models.parquet`, `report_orthogroups.tsv`,
`feature_dictionary.parquet` and `model_nonzero_coefficients.parquet` in
`cv/tables/` and, for a full run, `model/tables/`. Use the
[standalone commands](cli-reference.md#go-enrichment) to rerun the reports
without alignments or refitting.

### Phylogenetic comparison

With `dataset.tree_path` and `report.phylogenetic_imputation.enabled: true`,
`full_run` compares final predictions for unknown species with estimates from
the tree and observed traits. See [setup and outputs](phylogenetic-imputation.md).
The comparison is separate from training, CV, external testing and abstention.

In `inference/tables/`, `phylogenetic_comparison.tsv` ranks unknowns by absolute
probability difference. `phylogenetic_positive_candidates.tsv` selects accepted
positives with a tree estimate below 0.5. The candidate stability figure shows
the final estimate, outer-fold predictions and tree estimate for each species.
Bundle `predict` writes comparisons under `inference/` without outer-fold estimates.

### Species and candidate evidence

Amino-acid runs report fixed-0.5 false positives and false negatives in
`cv/figures/species_evidence/` and `external_test/figures/species_evidence/`.
Withheld errors have a separate `abstained/` folder. Accepted positive predictions
go to `inference/figures/candidate_evidence/` by phylogenetic group and
probability bin. Groups are `phylo_0` (below 0.5), `phylo_1` (at least 0.5),
`phylo_unclassified` (unavailable) or `all` (no comparison).
See the manifest for paths. Formats and site count follow
`report.figures.formats` and `report.figures.top_features`.

The left panel shows the held-out prediction for a CV error. For external
errors and inference candidates, it shows predictions from each outer CV fold.
The red line marks the final refit used for the decision and site explanation.
The dotted line marks 0.5. Fold predictions do not affect model selection,
abstention or the final probability.

- `inference/tables/prediction_inference_by_fold.tsv` contains every discovery
  species, with member probabilities averaged within each fold.
- `external_test/tables/species_model_probabilities.tsv` contains one row per
  external error, fold and member. Final refit members are in
  `species_refit_model_probabilities.tsv`.
- `cv/tables/cv_species_model_probabilities.tsv` contains only the members
  that held out the misclassified species.

Each row identifies an OG, one-based alignment position and residue with the
largest mean absolute contribution. The bar sums signed contributions across
all residues at that site. Sites rank by mean absolute contribution, counting
omitted sites as zero.

For each training group, the stacked bar shows the percentages of species
with residue frequency `f = 0`, `0 < f < 1` and `f = 1` (light to dark).
Circles and triangles mark group means of the original frequencies. The black
diamond marks the focal species. TPM weighting, when enabled, applies within
a species. Only training species recorded in `training_group_subsets.tsv`
count, once each. Missing sites are excluded from both summaries.
An absent residue at an observed site counts as zero. A blank bar indicates
no observations for that group.

Each stage writes an abstention summary, plus evidence, feature and reference
tables when targets exist. Join frequencies by scope, OG, position and residue.
To redraw, keep the fold tables, split, resolved config, model reports,
training group audits with `sampled_species_json`, site effects and sequence
maps and run
`python -m phenoradar.amino_acid_evidence RUN_DIR NEW_OUTPUT_DIR`.
Use `--trait-state-labels C₃ C₄` to override display names for this export.

For frequency-mode runs with these audits but missing fold predictions, add
`--recover-fold-predictions` from the original working directory. This reads
the original metadata, alignments and any sequence TPM, checks input hashes
and reproduces held-out and refit probabilities within 1e-8 without training.
Older `best_covered` runs lack the representative selection masks needed for
recovery. New runs save fold predictions for all three aggregation methods.

### Combined outputs

Combined mode adds:

| Table | Content |
| --- | --- |
| `combined_coefficients.tsv` | Per-model coefficients in model/original units, standardized comparisons, and penalty factors |
| `expression_*`, `amino_acid_*` CV interpretation tables | Importance normalized within each modality; generic tables combine rows without a shared cross-modality ranking |
| `combined_modality_contributions.tsv` | Expression and AA contributions, intercept, total logit per species/model |
| `expression_local_contributions.tsv` | Leading local OG expression contributions |

Original expression units are `log1p(TPM / pseudocount)`. AA standard deviations
use observed training species and affect reporting only. Expression filter/ranking
and AA score/representative/coordinate tables are retained. Probabilities are
aggregated after the sigmoid, not by summing probability contributions.

## Prediction

Export with `--execution-stage full_run`, then predict using frozen alignments:

```bash
phenoradar predict --model-bundle runs/RUN_ID/model_bundle \
  --metadata-path data/prediction_species.tsv --alignment-dir data/alignments
```

For a combined bundle, also pass `--tpm-path data/tpm_predict.tsv` or provide
`dataset.orthogroup_tpm.path` through `-c`. Metadata is optional; without it, sequence/combined
prediction targets the bundle's original species. With it, targets must be a
subset of those species. Required OG alignments must match saved content hashes;
new sequences or alignments require retraining.

Predictions are written to `inference/tables/prediction_inference.tsv`. Full-run
external test predictions use `external_test/tables/prediction_external_test.tsv`.

Weighted bundles include gene TPMs for required OGs and original species. The
source TPM file is unnecessary for reproducing predictions. Override weights with
`--sequence-tpm-path new_tpm.tsv.gz` or `dataset.amino_acid.sequence_tpm_path` in `-c`; only
target species/required OGs need matching TPMs, and the actual hash is recorded.
Input overrides do not refit preprocessing.

Sequence bundles use `aa-5` and combined bundles use `combined-4`.
Representative bundles retain pre-ranking scoring masks.

## Caching and memory

Oversized sparse logistic fits use a working set of columns that fits into
glmnet's native 32-bit CSC format. Before accepting each positive lambda, the
solver checks all omitted columns against the KKT conditions. Its gradient
tolerance is capped at `1e-7`, scaled to the L1 penalty with a `1e-9` floor.
Native subproblems still use an objective-change threshold of at most `1e-12`,
retrying at `1e-15` when needed to pass the KKT check. This path requires
a positive L1 penalty. The full gradient from the preceding solution is reused
when starting the next lambda.

By default, `runtime.amino_acid_matrix: auto` selects `packed` for unranked
sites in amino-acid and combined runs when the native kernels match SciPy's
floating-point arithmetic. It selects `csc` for ranked sites or when compatible
kernels are unavailable. Set `csc` to use disk-backed matrices when memory
is limited. The run's `resolved_config.yml` records the selected format.

The packed format keeps the fold in memory. It builds compressible columns
directly from frequency masks, stores other columns in local CSC blocks, and
extracts the columns requested by the oversized solver and reports. When many
CSC entries repeat, a block can store indices into a table of exact float64
values. This preserves the order of operations and avoids rounding the values.
In combined mode the expression columns form separate blocks with their own
penalty factors.
Smaller folds use the native CSC fit. The worker planner sizes
concurrency from the pilot fold's observed matrix size and RSS. Combined CV
workers share the raw training expression matrix through a read-only temporary
file. Each fold still fits its own expression filters and scaling.

Prediction byte caches are temporary per run. Frequencies and centering are
computed in site blocks; large output matrices use temporary disk backing.
Unweighted and TPM-weighted raw residue compositions are cached per requested
OG/column across the species retained for training and reused across runs.
The persistent entries live under `runs/.phenoradar_cache/alignments/frequencies`.
Their identities include alignment content, species/gene correspondence, exact
TPM weights, NumPy version and the aggregation implementation. Only
columns requested after the callability screen are added. Only states present
in those raw compositions occupy disk; zero and missing frequencies are restored
exactly. This changes storage, not site or state selection. These per-species
compositions contain no fitted filter, phenotype score, or centering mean;
each training fold still learns those separately. Representative choices remain
fold-specific. Prediction stores compute only each requested batch and do not
build this training cache. Inner CV and frequency-mode AA-only refits omit
unused observation matrices; audit tables are written in columnar batches.
Matrices use column-major storage for block writes and glmnet input.

Callability and positive stored-frequency support use species bitsets; duplicate
sampling rows retain their multiplicity. Raw frequencies occupy immutable,
state-major file extents. Zero, one and canonical NaN values use bit planes;
other float32 bit patterns are stored exactly. Blocks with little compression
use dense storage. Signed zero and noncanonical NaNs also round-trip exactly.
For 0/1/missing compositions, training statistics and shifted CSC columns are
computed directly from bitsets. Mixed frequencies use the general numerical
path; validation-only states still contribute no known-residue mass.
Completed folds publish only newly computed segments atomically; concurrent
workers can extend the same cache without overwriting existing segments. Fold workers share existing extents and append only
new columns to private files, without copying an OG's earlier data.
Set `TMPDIR` to a location with enough space for temporary caches and matrices.
Validated training alignment bytes and presence masks are reused across runs
under `runs/.phenoradar_cache/alignments`. Source changes, changed species ID
resolution, changed retained species, or changed cache files invalidate entries.
A file-stat index avoids hashing unchanged inputs. Payload identity is based
on content, so moving an unchanged file can reuse it. A changed file identity
requires SHA-256 verification; arbitrary copies are not trusted from timestamps
alone. Cold imports record the hash while parsing. Format changes rebuild the
affected entries automatically. These caches contain no learned filters or means. Source alignments must remain
available; deleting the cache safely forces rebuilding.
Unranked preprocessing keeps fitted site statistics in columnar arrays and
computes quality and moments in the same pass. Filters and means remain
training-only. The default glmnet convergence threshold is `1e-7`.
Inner selection skips unused major-relative QC counts; full outer/final audit
tables retain them. Centering expands only model columns to float64.
Selected models refit along matching stronger lambdas on their own training
data, retaining the selected lambda and modality penalty factors.
CV interpretation is spooled to temporary Parquet parts as each model finishes.
Full feature eligibility, coefficients, PSS, and stability tables
are retained; completed folds do not accumulate Python feature dictionaries or
full fitted transforms in RAM. Fold means and feature eligibility are aggregated
one fold at a time; shared feature statistics are computed once for coefficient
and importance outputs. Summary aggregates can differ at float64 roundoff.
Fold coefficient and importance tables restore zero rows on a shared sorted
feature axis, without sorting or copying full temporary TSVs per fold. Worker
schema, site-QC and site-effect audits travel as ordered compressed Parquet
parts; the parent writes each public TSV once. All original audit rows remain.
Score ranking is performed one model context at a time. Heatmaps restore each
fold's original eligible sites from this audit,
including sites whose coefficient is zero in that fold.

Prediction constructs only exact nonzero coefficient columns. Zero-score sites
needed to preserve local-explanation ordering are also observed, and original
known states, training means, and representative scoring masks are preserved.
Prediction alignment identities and bundled TPMs cover these required OGs;
the model's complete training audit remains available. Prediction representative
tables describe the OGs actually evaluated. All-zero models use their intercept.
Heatmaps load only the displayed sites. Model fitting can still allocate
in-memory copies; disk backing does not cap total process memory. No sites are removed
to meet an internal matrix-size threshold.

Weighted mode converts sequence TPM once into compressed Parquet parts under
`runs/.phenoradar_cache/sequence_tpm`, relative to the working directory. The
persistent cache stores raw input only, with no labels or learned preprocessing,
and can be reused across metadata/CV changes. Changed sources or incomplete parts
are rebuilt; source files must remain available. Delete cache directories to
reclaim space or force rebuilding. Validated TPMs are additionally stored as float64 arrays in alignment record
order, with a shared packed positive-residue mask. This avoids repeated string
joins, number conversion and mask construction for the same alignment/species
axis. `aligned_cache_hit` and `aligned_cache_path` identify this layer in
`sequence_tpm_input.tsv`; no cache setting is needed. Missing TPMs are still
errors and zero TPM is retained. Content-identical relocated TPM inputs can
reuse both layers after identity verification.


AA grid selection consumes each inner fold once. With no site ranking, training
statistics and train/validation encoding share one residue-frequency read. Filters,
means and representative choices still use training species only. The first
inner fold sizes the shared scoring queue and refit budget from actual CSC sizes.
Completed scopes can refit while other scopes score; when scoring finishes, its
processes exit and available memory can support more refits. Random selection
retains the outer-fold scheduling path. Tables and warnings merge in fold order.
Interpretation aggregation runs in a separate process so its allocation arenas
are released before prediction and plotting.
No sites, candidates or CV folds are removed to reduce resource use.

AA runs also write the shared evaluation, model-selection, coefficient,
importance and stability SVGs under each stage's `figures/` directory.
`amino_acid_site_pss_top.pdf` shows
per-fold scores (blue points) and their mean (black diamonds). Scores describe
training coefficients: PSS sums absolute residue coefficients.
Models are averaged within folds, then folds receive equal weight; absent sites
count as zero. Bounded `*_top_summary.tsv` and `*_top_by_fold.tsv` tables save the
displayed values. `amino_acid_site_stability_top.pdf` shows the fractions of all
outer folds where each top-PSS site was a model input or selected.

The site-filter funnel counts sites, including the final sites with active encoded
residue features after ranking, when site QC is available. It excludes final-refit
and inner-CV records.

Evaluation and expression/residue distribution figures share the
[common figure implementation](output-artifacts.md#figures-and-species-evidence)
across all three feature modes. Combined runs additionally write expression
distributions for CV and external-test species, plus their bounded raw values in
`top_feature_expression.tsv` under the corresponding stage's tables.

Temporary arithmetic skips canonical states absent from the cached compositions.
Training means and known states use the same training-only statistics;
known-residue mass keeps the original 20-state reduction for partial sums and
rounding boundaries; provably clipped zero/one sums use compact arithmetic. Encoded columns retain
the original site/residue order. Wide-path scoring checks the full validation
matrix once, then uses the exact nonzero coefficient columns (floating-point
roundoff can differ from dense prediction).
Strict-majority modes skip sorting; unresolved modes retain the original sorting
and tie rules, including signed-zero handling.

Encoded fold matrices use RAM-buffered CSC arrays within an automatic process
budget and spill to temporary disk when that budget is exceeded. Sparse native fitting avoids input copies; its coefficient-path buffer
grows only if the active set needs more space, restarting the same complete path.
CSC sizes and site metadata bound process concurrency. Each worker has its own
matrix-buffer budget. Buffered CSC arrays grow incrementally without a full
end-of-fold data/index concatenation. Inner ratio paths
run sequentially within each AA worker, avoiding simultaneous full-matrix copies.

Unranked preprocessing also distributes independent OGs across the CPUs assigned
to each fold, using up to four threads. Initial composition-cache creation stays
serial; cached folds use parallel OG processing. Sparse OG workers build CSC blocks
directly, without assembling a dense matrix for the entire OG. Small blocks stay
in memory and larger blocks spill to temporary disk; the parent joins CSC arrays
without recomputing their training-only shifts. Results retain the original
OG/site/residue order; training reductions and representative choices are unchanged.
Audit and interpretation tables use columnar
blocks, including zero coefficients and all eligible sites.

## CV loss diagnostics

`cv/figures/log_loss_by_split.pdf` compares training and validation log loss for
each outer fold. Training loss uses only the species actually sampled for that
fit. Selected model probabilities are averaged before calculating loss, as in
expression mode. The values are saved in `cv/tables/loss_by_split_cv.tsv`; per-set training
losses and species counts are retained in `training_loss_by_sample_set.tsv`.

## Tree residue heatmap and annotation labels

External-test and inference outputs include `tree_feature_heatmap_amino_acid.pdf`
and the matching annotation TSV, restricted to that stage's predicted species.
Sites follow mean PSS across the final fitted models; target traits and expression
never select the displayed sites. Known traits, probabilities and available metadata
groups are shown together; unknown traits remain missing and no CV fold is assigned.
Single-species heatmaps are supported. Accepted-only variants use the same sites.
Combined models also show `tree_feature_heatmap_log2_tpm.pdf` and
`tree_feature_heatmap_zscore.pdf` for final-model expression features.
With observed labels, external tests also receive the residue-frequency confusion
plot and the group-by-trait composition summary. Without metadata groups, the
composition summary uses the whole stage population (`All`), split by observed trait.
Inference and standalone prediction instead write
`amino_acid_composition_by_group_prediction.pdf` (table: `amino_acid_group_prediction_composition.tsv`),
explicitly stratified by predicted
class at p >= 0.5. This is a descriptive summary of the model's predictions, not an
independent comparison of observed traits. Available metadata groups are retained;
otherwise it summarizes all predicted species. TSV columns distinguish observed
`trait` from `predicted_class` and record the prediction threshold.
Unknown-trait inference does not produce confusion-based evaluation plots.
Standalone amino-acid and combined predictions write these displays under `inference/`.

`cv/figures/amino_acid_composition_by_group_trait.pdf` (table: `amino_acid_group_trait_composition.tsv`)
summarizes the same PSS-ranked
sites by split group and observed trait. Each cell shows the mean residue frequencies,
giving equal weight to species with an observed site. TPM weights apply only within
species. Missing sites are excluded from the mean; the stripe below each cell shows
the observed fraction of species. Rows include the species count and mean OOF
probability. Groups follow ascending ID order (numeric for numeric IDs), and the
summary includes species absent from the tree. Full annotation names wrap, and the Zappo
legend combines residues sharing a color. The matching TSV retains all 20 residue
means, total/observed counts, group, trait, PSS and site identifiers. Accepted-only
figures and tables are written in their respective `accepted_only/` directories.
For `best_covered`, this descriptive summary uses the input-MSA coverage representative,
as in the residue tree; it does not replace training-frozen model representatives.

The feature heatmap includes colored trait and probability columns and group IDs
from `dataset.metadata.split_group_col`. Fold IDs are also shown when group and fold membership
do not correspond one-to-one. Dashed lines separate adjacent groups and folds.
Tree annotation TSVs are available. External-test predictions also receive a tree when at least two
predicted species occur in the tree. These plots use saved predictions; they do not refit models.

With `dataset.tree_path`, `cv/figures/tree_feature_heatmap_amino_acid.pdf` shows
OOF species and the top sites by mean outer-fold PSS (absent sites score zero),
up to `report.figures.top_features`. Each column is one original, 1-based MSA site.
Letters use the [Zappo physicochemical colors](https://www.jalview.org/help/html/colourSchemes/zappo.html).

This is a display of one sequence, rather than a frequency or local contribution:
TPM-weighted mode chooses the highest-TPM gene per species/OG; other modes choose
maximum canonical-residue coverage over the input MSA. Ties use the sequence ID.
This display choice does not replace training-frozen `best_covered` selection.
Gaps remain gaps, unknown letters remain unknown, and no different gene is chosen
at an individual site. Zero total TPM or no available sequence is shown as `?`.
The accompanying `cv/tables/tree_feature_heatmap_amino_acid_annotation.tsv` records
sequence IDs, TPM, selection rule, residue status, PSS and MSA/ungapped coordinates.
Species absent from the tree are omitted with a warning; accepted-only variants
follow the existing abstention figure policy.

When `dataset.orthodb_release` is supplied,
AA/combined importance,
coefficient, frequency and PSS figures include the annotation name
alongside the OG/site/residue ID. Tree headers may shorten the annotation text; OG IDs and input-MSA site numbers
are always kept in full. SVG tooltips and the annotation TSV retain the complete name. Missing annotations retain IDs.

`amino_acid_frequency_by_confusion` uses two columns of panels, with one point
per species having an available OOF residue frequency (0–1). Horizontal offsets
are fixed by species order. Each group reports available / total species, so
missing observations remain visible in the counts; missing values are excluded
from distributions. Boxes require at least three observations and show median,
IQR and 1.5-IQR whiskers. PDF and SVG use the same layout.
Abstention adds accepted-only variants. All-species groups use raw
fixed-0.5 decisions, including decisions withheld by abstention.

`top_amino_acid_frequencies.tsv` contains the OOF residue frequencies used in
`amino_acid_frequency_by_confusion.pdf`.

## Grouped probabilities

All feature modes use `dataset.metadata.summary_group_col` (default `family`) for grouped
probability figures and summary tables. For example, `dataset.metadata.summary_group_col: order`
uses metadata's `order` column and writes `probability_by_order.pdf` and
`group_summary_order.tsv`. Filename suffixes are lowercase, with punctuation
replaced by underscores. This setting is independent of `dataset.metadata.split_group_col`.

AA/combined runs write these under `cv`, plus `external_test` and `inference`
when those predictions are available. AA/combined `predict` writes them under
`predict`. A predict config can override the bundle's summary column. A missing
metadata column skips that summary with a warning; missing individual group
values are grouped as `unassigned`.

For whole-protein numbering, PyMOL sessions and six-view structure PDFs, see
[external site and structure annotation](site-structure-annotation.md).
