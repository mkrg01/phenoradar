# Configuration

All feature modes use the same YAML schema. Generate a commented config or
validate the repository's expression config before a long run:

```bash
phenoradar config --out defaults.yml
phenoradar config -c config_expression.yml --out resolved.yml
```

The run YAML requires `dataset.metadata.split_group_col`. Other omitted keys use built-in defaults,
and unknown keys are rejected. Generated configs list the settings for the selected feature mode, including
nullable fields and comments showing the available choices. Each run saves its effective settings in
`resolved_config.yml`.

The repository's `config_expression.yml` uses
[PhenoRadar Prep analysis outputs](https://github.com/mkrg01/phenoradar_prep/blob/v0.8.19/docs/phenoradar_inputs.md),
zero filling for absent expression values, an automatic pseudocount, and model
selection. Its sparse feature filter uses `split_group_equal` weighting and `any_trait`
scope with a threshold of `0.8`. It uses a parallelism budget of eight CPUs.
The defaults below describe `phenoradar config` without `-c`.

Use these sections to find settings:

- [Feature mode](#feature_mode), [runtime](#runtime), [dataset](#dataset), [splits](#split), and [sampling](#sampling)
- [Expression preprocessing](#preprocess) and [missing expression](#missing-expression-and-abstention)
- [Models](#model) and [model selection](#model_selection)
- [Report](#report) settings
- [Prediction settings](#prediction-settings) and [condition comparisons](#ordered-multi-condition-runs)

## `feature_mode`

Choose `expression` (default), `amino_acid`, or `combined`.

## `runtime`

| Key | Default | Purpose / accepted values |
| --- | --- | --- |
| `n_jobs` | `1` | Positive CPU upper bound for parallel work |
| `execution_stage` | `cv_only` | `cv_only` or `full_run`, with a CLI override |
| `amino_acid_matrix` | `auto` | Use `packed` for unranked sites in amino-acid and combined runs when compatible native kernels are available, otherwise use `csc`. Set `csc` to enable disk-backed matrices. |

The base random seed is fixed at 42 for reproducible splitting, sampling,
and model fitting.

Training parallelism shares the `n_jobs` budget across folds, candidates, and
supported model threads. Sequence grid CV uses a shared inner-fold queue and
separate refit processes within the available memory budget.
The CLI initializes Polars threads from this value unless `POLARS_MAX_THREADS`
is already set. Native BLAS/OpenMP threads are limited during execution. Direct
Python invocations must set Polars limits before import when a strict cap matters.

## `dataset`

Keys in each table are relative to the section heading.

| Key | Default | Purpose / accepted values |
| --- | --- | --- |
| `metadata.path` | `testdata/c4_tiny/species_metadata.tsv` | Species metadata TSV |
| `metadata.sample_id_col` | `species` | Species ID column in the metadata |
| `metadata.trait_state_col` | `C4` | Binary label column in the metadata |
| `metadata.split_group_col` | Required in run YAML | Metadata group kept intact during CV and used for sampling and weighting |
| `metadata.contrast_group_col` | `contrast_pair_id`, or `phylogenetic_block_id` when chosen in `dataset.metadata.split_group_col` | Metadata group for within-group trait comparisons. Use `null` to disable contrasts. |
| `metadata.summary_group_col` | `family` | Metadata column for grouped summaries and display labels |
| `metadata.exclude_col` | `null` | Optional column removing flagged species from every pool |
| `orthogroup_tpm.path` | `testdata/c4_tiny/tpm.tsv` | Long-format OG expression TSV or gzip-compressed TSV |
| `orthogroup_tpm.sample_id_col` | `species` | Species ID column in the expression table |
| `orthogroup_tpm.orthogroup_col` | `orthogroup` | Orthogroup ID column in the expression table |
| `orthogroup_tpm.value_col` | `tpm` | Expression value column |
| `tree_path` | `null` | Optional Newick tree for annotations and figures |
| `orthodb_release` | `null` | Optional exact OrthoDB release, such as `v12.2`. Downloads the orthogroup annotation table on first use and caches it. |
| `amino_acid.alignment_dir` | `null` | Required for sequence and combined modes |
| `amino_acid.sequence_tpm_path` | `null` | Gene-level TPM TSV/TSV.GZ for weighted sequence frequencies |

See [data format](data-format.md) for input validation and
[amino-acid and combined modes](amino-acid.md) for sequence-specific behavior.
Cache paths and matrix-construction chunk sizes are managed internally and
omitted from generated user configs. Expression runs reuse validated normalized
TPM under `runs/.phenoradar_cache/expression/`. Input contents, selected species,
column names, normalization code, and Polars version determine cache identity;
changed or damaged entries are rebuilt. Filters and scaling are fitted within
each training scope. Delete the cache directory between runs to reclaim disk space.

## `split`

| Key | Default | Purpose / accepted values |
| --- | --- | --- |
| `require_both_trait_states_per_group` | `false` | Reserve labeled single-label groups for external testing |
| `outer_cv_strategy` | `logo` | `logo`, `group_kfold`, or `stratified_group_kfold` |
| `outer_cv_n_splits` | `null` | Required integer ≥ 2 for either K-fold strategy; must be `null` for `logo` |

`logo` holds out one group at a time. `stratified_group_kfold` approximates the
label ratio while preserving groups and shuffling reproducibly with
the fixed random seed of 42.

Set `dataset.metadata.split_group_col` explicitly, including for condition studies. The repository
C4 configuration uses `phylogenetic_block_id`. Configurations generated by
`phenoradar config` for the bundled example specify `contrast_pair_id`.

With a contrast-pair or expanded-clade split, labeled species missing a group become external-test
species. For other split groups, missing groups are errors unless the species
is excluded or unlabeled. `require_both_trait_states_per_group: true` removes
single-label groups from both CV and final-refit training. See
[pool assignment](data-format.md#metadata-tsv) for all routing rules.

Every training fold must contain both labels. Validation folds may contain only
one label; metrics requiring both labels are then `NA`.

## `sampling`

| Key | Default | Purpose / accepted values |
| --- | --- | --- |
| `strategy` | `all_samples` | Use all eligible training samples, or choose `group_balanced` |
| `max_samples_per_trait_state_per_group` | `null` | Positive per-label cap for balanced sampling. Use `null` for no cap. |
| `sampled_set_count` | `1` | Positive number of sampled training sets |
| `training_group_count` | `null` | Exact positive number of training groups; `null` keeps all |
| `group_subsample_repeats` | `1` | Positive number of independent group-subset conditions |

`all_samples` uses one training set and requires a `null` per-label cap.
When you select `group_balanced`, the per-label cap defaults to 1 and the
number of sampled sets defaults to 10. Each training group must contain both labels.

`training_group_count` changes only the training side of each outer fold and is
also applied during final refit. It fails if any scope has too few groups.
With model selection, it must support at least two groups for inner `logo`, or
at least `inner_cv_n_splits` for inner K-fold CV.

Group-subset repeats are separate study conditions, not ensemble members. For a
fixed repeat index, smaller group counts are prefixes of the same deterministic
group ranking. Increasing the repeat count preserves existing subsets. The
all-groups (`null`) condition runs once. See [condition comparisons](#ordered-multi-condition-runs).

## `preprocess`

Expression preprocessing settings are under `preprocess.expression`.
Sequence-only runs use `preprocess.amino_acid`. Combined runs use both.

The settings below are relative to `preprocess.expression`; see the
[sequence guide](amino-acid.md#preprocessing) for `preprocess.amino_acid`.
Expression processing runs in this order:

1. Expression transform
2. Sparse and missing-observation eligibility filters
3. Low-variance filter
4. Ranked feature filter
5. Correlation filter
6. Clipping to the training range and feature scaling

Each model learns filters and scaling from its sampled training rows, including
within inner CV. Validation and prediction rows never fit preprocessing.
Expression preprocessing is inactive in sequence-only mode.

| Key | Default | Purpose / accepted values |
| --- | --- | --- |
| `absent_feature_fill` | `0` | `0` or `nan`; `nan` requires random forest or neutral logistic regression |
| `expression_transform.method` | `log1p` | `none`, `log1p`, `sample_rank`, `sample_percentile_rank` |
| `expression_transform.pseudocount` | `1.0` | Positive, finite TPM scale or `auto` for `log1p` |
| `feature_scaling.method` | `standard` | `standard` or `none` |
| `feature_scaling.clip_to_training_range` | `true` | Clip transformed values to each OG's training minimum and maximum |

`log1p` computes `log(1 + TPM / pseudocount)`. Larger pseudocounts reduce
differences among low TPM values while observed zeros still transform to zero.
The missing-expression policy is applied before transformation. For logistic
regression with `missing_expression.method: none`, use
`zero_as_missing: false` and `absent_feature_fill: 0`. The configured scale is
saved in model bundles and reused at inference. Rank transforms rank positive
features within each species and keep zeros at zero. Percentile ranks divide by
the number of positive features, so the largest positive feature is 1. Ranking
uses the full transform schema before feature filtering.

For `pseudocount: auto`, each training split takes the median of
`1,000,000 / OG count` across its training species. The count is the number of
distinct OGs in the input TPM table for the species, including explicit zeros
and before model feature filtering. Use the complete OG TPM table for this mode.
Inner CV estimates the scale from each inner training split. Expression-only
ensembles share a scale estimated from the union of their sampled training
species within each outer fold or final refit. Validation and prediction reuse
the corresponding fitted scale. Expression runs record outer and final-refit
scales in `run_metadata.json` and inner scales in the saved model-selection
trials when those trials are enabled.

`standard` fits training means and standard deviations, then reuses them for
validation and prediction. The absent-feature policy is also saved in bundles.
Training-range clipping fits separate bounds for each retained OG in each
model's training rows. It applies both bounds before scaling, including with
`method: none`. Bounds use observed values, and missing values keep their
configured handling. For `none` and `log1p` expression transforms, this is
equivalent to clipping the input TPM to its observed training range. For rank
transforms, the bounds apply to the ranks. Raw TPM in evidence tables keeps
the measured value. New model bundles save the fitted bounds. Earlier bundles
continue to use their original fitted preprocessing.

### Sparse feature filter

| Key under `sparse_feature_filter` | Default | Purpose / accepted values |
| --- | --- | --- |
| `enabled` | `true` | Enable prevalence filtering |
| `min_nonzero_fraction` | `0.8` | Required fraction in `[0, 1]` when enabled |
| `scope` | `any_trait` | `all_samples`, `any_trait`, `trait_0`, or `trait_1` |
| `weighting` | `species` | `species` gives equal weight to each training species. `split_group_equal` gives equal weight to each training split group. |

`all_samples` uses all sampled training species. `any_trait` keeps a feature if
at least one label class meets the threshold; `trait_0` and `trait_1` use only
that class. Zeros and missing values count in the denominator, never the
numerator. Model sample weights do not change these fractions.

With `weighting: split_group_equal`, calculate the nonzero fraction within each
training group defined by `dataset.metadata.split_group_col`, then average the group fractions.
For trait-specific fractions, average only groups containing the corresponding
trait. `any_trait` applies the threshold to the larger of the two trait averages.
Each inner fold, outer fold, and final refit uses its own training rows.

For example, a feature observed in all five trait-1 species and one of five
trait-0 species has prevalence 0.6 overall and 1.0 in trait 1. At a 0.8 threshold,
`all_samples` removes it; `any_trait` and `trait_1` retain it.

### Low-variance and correlation filters

| Key | Default | Rule |
| --- | --- | --- |
| `low_variance_filter.enabled` | `false` | Enable variance filtering |
| `low_variance_filter.min_variance` | `null` | Required value ≥ 0 when enabled |
| `correlation_filter.enabled` | `false` | Enable correlated-feature removal |
| `correlation_filter.method` | `pearson` | `pearson` or `spearman` |
| `correlation_filter.max_abs_correlation` | `null` | Required value in `(0, 1]` when enabled |

### Ranked feature filter

| Key under `ranked_feature_filter` | Default | Purpose / accepted values |
| --- | --- | --- |
| `method` | `none` | `none`, `within_contrast_group`, `unpaired`, or `variance` |
| `max_features` | `null` | Positive feature limit; `null` disables the entire ranked filter |
| `min_contrast_groups` | `1` | Positive minimum number of valid contrast groups for within-contrast-group scoring |
| `higher_in_trait` | `null` | Both directions (`null`), higher in trait `1`, or higher in trait `0` |

`within_contrast_group` ranks stabilized t-like scores from within-group trait-state contrasts.
It requires `dataset.metadata.contrast_group_col`, independently of `dataset.metadata.split_group_col`.
`unpaired` ranks label-mean differences divided by stabilized Welch standard
errors. Both fall back to effect magnitude when usable standard errors are
unavailable. `variance` ranks training sample variance without labels.

Direction applies only to `within_contrast_group` or `unpaired`: the signed effect is
`mean(trait 1) - mean(trait 0)`. Directional filters keep at most `max_features`
eligible features, never filling with opposite or zero effects. They fail if
no eligible features remain or direction cannot be verified. With too few
valid contrast groups, two-sided within-contrast-group filtering instead skips with a warning.

For positive trait-1 expression evidence:

```yaml
preprocess:
  expression:
    sparse_feature_filter:
      min_nonzero_fraction: 0.9
      scope: trait_1
    ranked_feature_filter:
      method: within_contrast_group
      max_features: 200
      higher_in_trait: 1
```

Prevalence in trait 1 alone does not establish higher expression than trait 0.
The ranking direction constrains univariate filtering, not the final model's
coefficient signs.

## Missing expression and abstention

Both features are disabled in built-in defaults. To make missing expression
neutral in a logistic model and withhold decisions with low information coverage:

```yaml
preprocess:
  expression:
    absent_feature_fill: nan
    missing_expression:
      method: neutral
      zero_as_missing: true
    expression_transform:
      method: log1p
    feature_scaling:
      method: standard
abstention:
  enabled: true
  threshold: 0.8
```

| Key | Default | Rule |
| --- | --- | --- |
| `preprocess.expression.missing_expression.method` | `none` | `neutral` requires logistic regression, `log1p`, standard scaling, and `absent_feature_fill: nan` |
| `preprocess.expression.missing_expression.zero_as_missing` | `false` | With `true`, treat summed numeric zeros as unknown; requires neutral mode for expression |
| `abstention.enabled` | `false` | Requires neutral mode for expression; sequence modes use site coverage |
| `abstention.threshold` | `0.8` | Fixed information-coverage threshold in `(0, 1]` |

Neutral mode fits means and population standard deviations on observed training
values. Unknown standardized inputs become zero, giving zero linear contribution.
All-missing, singleton, and constant-observation features are removed; supervised
filters require observations in both labels and, where applicable, valid contrast groups.
Retraining is required when enabling this policy.

Missing coordinates are unknown regardless of `zero_as_missing`. Enabling it
also discards measured zero-expression evidence; positive TPM remains observed.
Raw TPM and observation status remain available in evidence tables.

For each expression model, information coverage is:

```text
sum(abs(coefficient) × observed) / sum(abs(coefficient))
```

Ensemble coverage is the arithmetic mean of member coverages; intercept-only
members contribute zero. An observed value at its training mean still counts
as observed. Sequence and combined coverage are defined in the
[mode guide](amino-acid.md#information-coverage).

Coverage at or above the threshold accepts the fixed-0.5 decision; otherwise
`pred_label_selective` is null. Raw probabilities and fixed-threshold labels
remain available. This gate measures information availability; it is not a
calibrated probability of correctness and does not reject probabilities near
0.5. Removing negative evidence can still raise a probability.

The bundle freezes preprocessing, coverage policy, and threshold. See
[selective outputs](output-artifacts.md#abstention) for downstream use.

## `model`

`model.name` defaults to `logistic_elasticnet`. It uses native glmnet through
`python-glmnet`, with an unpenalized intercept and no internal standardization.
Scaling is controlled by `preprocess`. `linear_svm` and `random_forest` use
scikit-learn. Sequence and combined modes require logistic regression.

| Key | Default | Purpose / accepted values |
| --- | --- | --- |
| `coefficient_constraint` | `none` | Coefficient sign in expression-mode logistic regression (`none`, `nonnegative`, or `nonpositive`) |
| `weighting` | `none` | Training sample weights, either `none` or `split_group_trait_state_equal` |
| `probability_aggregation` | `mean` | `mean` or `median` of ensemble member probabilities |

`nonnegative` constrains every feature coefficient to ≥ 0. `nonpositive`
constrains every feature coefficient to ≤ 0. The constraint applies during
model selection and refitting, with an unconstrained intercept. Existing
`nonnegative_coefficients: true` and `false` map to `nonnegative` and `none`.

`split_group_trait_state_equal` weights each species by the inverse size of its group
and trait combination. Weights are normalized to mean 1 within each fit.
Every observed group–trait combination contributes the same total weight.

Hyperparameters belong in `model_selection.search_space`:

| Model | Parameters and defaults |
| --- | --- |
| `logistic_elasticnet` | `lambda=0.01`, `alpha=0.5`, `maxit=2000000`, `thresh=1e-7` |
| `linear_svm` | `C`, `max_iter` |
| `random_forest` | `n_estimators`, `max_depth`, `min_samples_split`, `min_samples_leaf` |
| Combined logistic model | Fixed `alpha=1`; optional positive `amino_acid_penalty_ratio=1` |

For logistic regression, `lambda ≥ 0` increases regularization strength.
`alpha` is the L1 fraction in `[0, 1]`: 0 gives L2, 1 gives L1. The objective is
sample-weighted mean binary log loss plus:

```text
lambda × alpha × sum(abs(beta)) + 0.5 × lambda × (1 − alpha) × sum(beta²)
```

`maxit` limits coordinate-descent passes for the entire native lambda path;
`thresh > 0` controls relative objective improvement. Native errors or incomplete
paths stop training. Increase `maxit` when its limit is reached. Path fitting is
automatic; see [solver behavior](pipeline-details.md#solver-behavior).

## `model_selection`

| Key | Default | Purpose / accepted values |
| --- | --- | --- |
| `selected_candidate_count` | `null` | Positive number to retain per sampled set |
| `selected_candidate_percent` | `null` | Percentage in `(0, 100]`; mutually exclusive with count |
| `candidate_source_policy` | `per_sample_set` | Select independently, or `reuse_first_sample_set` (set 0) |
| `search_strategy` | `grid` | `grid`, `random`, or `tpe` |
| `trial_count` | `null` | Required positive count for `random` and `tpe` |
| `search_space` | `{}` | Parameter lists or range specifications |
| `inner_cv_strategy` | `null` | `logo`, `group_kfold`, or `stratified_group_kfold` |
| `inner_cv_n_splits` | `null` | Integer ≥ 2 for K-fold strategies; `null` otherwise |
| `selection_metric` | `log_loss` | `log_loss` (lower), `mcc` or `balanced_accuracy` (higher) |
| `selection_rule` | `best` | Best mean inner-CV score, or `one_se` |

Selection is enabled only when count or percent is set, and then requires an
inner-CV strategy. Otherwise candidates are fitted directly as ensemble members.
An empty search space yields one default candidate; lists cannot be empty.
Selected hyperparameter sets are deduplicated.

`one_se` keeps candidates within one standard error of the best score and prefers
simpler models: larger `lambda`, then larger `alpha` for logistic regression;
smaller `C` for SVM; shallower trees, larger split/leaf minima, then fewer trees
for random forest.

The rule applies to outer-CV model selection and final refitting in expression,
amino-acid, and combined modes. The standard error is
the sample standard deviation of finite fold scores (`ddof=1`) divided by the
square root of their count. With fewer than two finite scores, no SE is available
and `one_se` permits no tolerance beyond the best score.

A complete selection example:

```yaml
model_selection:
  selected_candidate_count: 1
  inner_cv_strategy: logo
  selection_rule: best
  search_space:
    lambda: [0.0001, 0.001, 0.01, 0.1]
    alpha: [1]
```

To prefer a simpler model within one SE, change `selection_rule` to `one_se`.
Omitting the setting keeps `best`. Retain one candidate to select a single model;
larger counts retain multiple candidates in the rule's ranking order.

### Search-space formats

| Value / `type` | Fields | Behavior |
| --- | --- | --- |
| List, e.g. `[0.001, 0.01]` | Explicit values | One value fixes a parameter |
| `range` | `start`, `end`, `step` | Discrete float increments |
| `int_range` | `start`, `end`, `step` | Discrete integer increments |
| `log_range` | `base`, `start_exp`, `end_exp`, `step_exp` | Discrete `base ** exponent` values |
| `continuous_range` | `start`, `end` | Uniform sampling in the interval |
| `continuous_log_range` | `base`, `start_exp`, `end_exp` | Uniform exponent sampling, then exponentiation |

Discrete ranges exclude the endpoint unless `inclusive_end: true`. Steps must be
positive and bounds ordered; expansions must be non-empty. Log bases must be
positive and differ from 1. Continuous ranges require `random` or `tpe`.

For example, this produces nine lambda values from `1e-5` through `0.1`:

```yaml
model_selection:
  search_space:
    lambda:
      type: log_range
      base: 10
      start_exp: -5
      end_exp: -1
      step_exp: 0.5
      inclusive_end: true
    alpha: [1]
```

For a finer grid with a lower minimum lambda, use `start_exp: -6` and
`step_exp: 0.25` (21 candidates through `0.1`). Check whether selected values
reach either endpoint when deciding whether to expand the range.

## `report`

| Key | Default | Purpose / accepted values |
| --- | --- | --- |
| `report.group_bootstrap.enabled` | `false` | Group-resampled percentile intervals for pooled OOF metrics |
| `report.group_bootstrap.n_resamples` | `2000` | Positive replicate count |
| `report.group_bootstrap.confidence_level` | `0.95` | Value strictly between 0 and 1 |
| `report.figures.top_features` | `20` | Number of displayed global or species-local features, from 1 to 100 |
| `report.figures.formats` | `[pdf]` | Select `[pdf]`, `[svg]`, or `[pdf, svg]` |
| `report.figures.trait_state_labels` | `null` | Optional distinct display names for states 0 and 1 |
| `report.figures.group_display_name` | `null` (auto) | Display name of the CV split group |
| `report.figures.group_short_display_name` | `null` (auto) | Short display name for panel titles and compact columns |
| `report.figures.colors` | Standard PhenoRadar palette | Figure colors as quoted six-digit RGB hex codes |
| `report.phylogenetic_imputation` | Enabled for expression inference | [Dated-tree trait inference and comparison](phylogenetic-imputation.md) |

The group bootstrap resamples `dataset.metadata.split_group_col` from pooled out-of-fold (OOF)
predictions without refitting. Its seed derives from the fixed seed of 42.

Select output formats for figures from `run` (including studies) and `predict`:

```yaml
report:
  figures:
    formats: [pdf, svg]
    trait_state_labels:
      0: "C₃"
      1: "C₄"
    group_display_name: "Phylogenetic block"
    group_short_display_name: "Block"
```

Custom trait labels are used in categorical axes, probability axes, legends and
trait annotations across feature modes. They affect figures only. The binary encoding and predicted
probabilities retain their original meaning.

Split group labels default to `Phylogenetic block` / `Block` for
`phylogenetic_block_id` and `Sister-clade pair` / `Pair` for `contrast_pair_id`,
including their tree-specific column variants. Other split columns default to
`Group`. The labels affect figure display; split membership, sample counts, and
the separate `dataset.metadata.summary_group_col` remain governed by their own settings.

Set `report.figures.tree_axis: age` to show a present-at-zero age axis (Ma)
on trees with ultrametric branch lengths in Ma. The `default` setting retains
the standard axis display. Unit-length phylogenetic imputation uses branch counts.

The shared palette is listed under `report.figures.colors` in each mode's config.
Use `base: "#666666"` for the common color in single-series figures, including
model-selection curves and their error bars. The selected candidate retains its
gold star. Earlier configs using `neutral` are accepted as an alias for `base`.
For example, set `trait_0: "#293449"` and `trait_1: "#00865F"` to control both
trait labels and the corresponding colors in probability and coefficient figures.
The unclassified state, block boundaries, and false-negative and false-positive
markers can also be customized. The remaining rendering colors use fixed
defaults, including gray shades, the gold star, and heatmap scales.
Expression and standardized-expression heatmaps use viridis and coolwarm,
respectively. Amino acid residue colors use the Zappo palette.
Earlier configurations containing retired color keys remain readable.

Figures use the same layout and basename in both formats. OG expression
distributions are saved one file per OG and format under
`cv/figures/og_expression_by_group_trait/`. Candidate evidence and structure
reports use dedicated PDFs.

Candidate-evidence PDF rendering uses up to `runtime.n_jobs` workers, bounded by
the number of PDFs and 80% of the available memory budget at an estimated 1.5 GiB
per worker. When the budget is tight, rendering runs in the main process.

`report.phylogenetic_imputation` defaults to `enabled: true` for expression inference.
The other defaults are `branch_length_mode: input`, `model: ER`, and
`root_prior: equal`. The example `config_expression.yml` uses the input lengths of the
dated all-sample tree. See the
[phylogenetic guide](phylogenetic-imputation.md) for options and requirements.
Sequence and combined runs save nonzero model coefficients, feature membership,
selected-site details, and global summaries. Classification uses a fixed
probability threshold of 0.5.

### Enrichment coefficient groups

Set `coefficient_groups: [positive, negative]` in each of
`report.go_enrichment`, `report.kegg_enrichment`, `report.mapman_enrichment`,
and `report.cell_type_expression` to test positive and negative signed mean
coefficients independently in expression mode. Use `[all]` for their union
or `[positive, negative, all]` to run all three analyses. The background stays
the same across groups. Multiple-testing correction is applied separately to
each group within each analysis scope and collection.

For amino-acid cell-type enrichment, the default is `[all]`. An OG belongs to
a sign group when a retained residue state has a coefficient of that sign in
any final model member. An OG may belong to both groups. In `all` it is counted once.

### GO enrichment

Set `report.go_enrichment.enabled: true` to include a GO report in future
signed linear expression runs. Set `dataset.orthodb_release` to the exact
release used for the input OGs. The default `ontology_release: "2026-12-14"`
pins the GO ontology snapshot, and `fdr: 0.05` sets the BH-adjusted p-value
cutoff. Set `aspects` to any combination of `BP` (biological process), `MF`
(molecular function), and `CC` (cellular component). The default is
`[BP, MF, CC]`. Only terms from the selected aspects enter the tests and the
BH correction. The background and selected OGs are still defined using
annotations from all aspects.

The first analysis downloads the OrthoDB OG cross-references and GO ontology.
Both are reused from `${XDG_CACHE_HOME:-~/.cache}/phenoradar/`.

### KEGG enrichment

Set `report.kegg_enrichment.enabled: true` for signed linear expression runs.
Point `annotation_dir` to the dataset's phenoradar_prep KEGG output containing
`og_kos.tsv`, `ko_modules.tsv`, and `ko_pathways.tsv`. Set `fdr` to the desired
BH-adjusted p-value cutoff (default `0.05`). Optional `module_names.tsv` and
`pathway_names.tsv` are headerless KEGG REST name lists from `/list/module` and
`/list/pathway`. The report uses identifiers as labels when names are unavailable.

### MapMan enrichment

Set `report.mapman_enrichment.enabled: true` and point `annotation_dir` to the
phenoradar_prep Mercator annotation directory. Set `bin_depth` to the hierarchy
depth to test (default 2) and `fdr` to the BH-adjusted p-value cutoff
(default 0.05). Each scope uses its retained OGs with an assignment resolved to
at least that depth. An OG can belong to several distinct bins at the chosen depth,
and contributes once to each bin. One-sided enrichment tests run for the configured
coefficient groups.

### Structure annotation

Set `report.structure.enabled: true` to map sites after amino-acid or combined
runs. See [structure annotation](site-structure-annotation.md) for options and
PyMOL outputs.

### Cell-type expression

Install the optional AnnData reader with `pip install 'phenoradar[atlas]'` (or
`uv sync --extra atlas` from a checkout). Set the atlas inputs and enable the
report in the run YAML:

```yaml
report:
  cell_type_expression:
    enabled: true
    coefficient_groups: [positive, negative]
    atlas:
      h5ad_path: atlas.h5ad
      gene_to_orthogroup_path: gene_to_orthogroup.tsv.gz
      cell_type_col: cell_type
      counts_layer: null
    cell_types: [mesophyll, bundle_sheath, epidermis, guard, phloem, xylem]
```

The H5AD can contain individual cells or nuclei, or raw counts already summed
into pseudobulks. Put gene IDs in `var_names`, cell-type labels in
`obs[cell_type_col]` (default `cell_type`). With `counts_layer: null`, PhenoRadar
reads raw counts from `X`. Enter a layer name such as `counts` if the raw counts
are in `layers["counts"]`. The TSV or TSV.GZ must have `gene_id` and `orthogroup`
headers. Gene IDs must match `var_names` and OG IDs must use the same OrthoDB
release and level as the model. Each distinct gene–OG pair is counted once.
Omit `cell_types` to use first appearance order, excluding blank and `unknown`
labels. An explicit list sets both the subset and the order. Set `enabled: false`
to skip the report while keeping the input paths in the YAML.

With an atlas, full runs in expression mode with signed coefficients or in
amino-acid mode also test cell-type enrichment for the configured groups of
selected final-model OGs. The test uses the fixed seed of 42 for reproducible background draws.

See [cell-type expression outputs](output-artifacts.md#cell-type-expression)
for the ranking, scaling, and file names.

## Prediction settings

Expression `predict` requires a bundle and an explicit TPM path through
`--tpm-path` or `dataset.orthogroup_tpm.path`; it never falls back to example data. Config and
metadata are optional. CLI input paths and `--n-jobs` override config values.

| Setting | Prediction default / behavior |
| --- | --- |
| `dataset.orthogroup_tpm.path` | Required expression TSV or gzip-compressed TSV |
| `dataset.metadata.path` | `null`; predict all TPM species, or select metadata species |
| `dataset.metadata.sample_id_col` and `dataset.orthogroup_tpm.sample_id_col` | `species` in each table |
| `dataset.orthogroup_tpm.orthogroup_col`, `dataset.orthogroup_tpm.value_col` | `orthogroup`, `tpm` |
| `dataset.tree_path`, `dataset.orthodb_release` | `null`; optional tree and labels |
| `dataset.metadata.trait_state_col`, `dataset.metadata.contrast_group_col` | `C4`, `contrast_pair_id`; optional annotations |
| `runtime.n_jobs` | `1`; also overrides inherited `POLARS_MAX_THREADS` for expression prediction |
| `dataset.metadata.summary_group_col` | `family`; summaries require metadata with this column |
| `report.figures.top_features` | Saved training value if `report.figures` is omitted. If supplied, defaults to 20. |
| `report.figures.formats` | `[pdf]` |
| `report.phylogenetic_imputation` | Enabled for expression inference, with the same options as training |

For example:

```yaml
dataset:
  orthogroup_tpm:
    path: data/tpm_predict.tsv

runtime:
  n_jobs: 4
```

Training configs using the current schema are accepted: training-only fields are ignored and
cannot alter the learned model, transforms, scaling, aggregation, or decision
policies. Unknown prediction keys are rejected. Prediction is deterministic from
the bundle. Effective prediction settings and
input/bundle hashes are saved with the results.

For sequence and combined prediction inputs and supported overrides, see
[the mode guide](amino-acid.md#prediction).

## Ordered multi-condition runs

For `run`, an ordered list in a normally scalar field creates one condition per
value on a shared outer split:

```yaml
preprocess:
  expression:
    ranked_feature_filter:
      method: [none, within_contrast_group, unpaired, variance]
      max_features: 100
```

Only one field may contain multiple distinct values per study. Conditions keep
config order; comparisons are symmetric, with no reference condition. Lists in
`search_space` retain their normal meaning as hyperparameter candidates.

Inactive settings are canonicalized: `method: none` ignores `max_features`.
To compare no ranked filtering with several feature limits, keep the method
fixed and include `null`:

```yaml
preprocess:
  expression:
    ranked_feature_filter:
      method: within_contrast_group
      max_features: [null, 1000, 100]
```

The `null` condition disables the entire ranked filter, including direction and
pair-dependent eligibility, while other preprocessing remains active.

For training-group sensitivity:

```yaml
sampling:
  training_group_count: [5, 10, 15, null]
  group_subsample_repeats: 3
```

Each numeric count gets three independently ranked subsets; the all-groups
condition runs once. Generated repeat indices do not count as another varying
field and are recorded in each run's resolved config.

Condition lists are rejected for input data, outer and inner split controls,
runtime, evaluation, figures, summary/report controls, and operational preprocessing fields.
Use separate studies to compare datasets or generalization regimes.

Resume an interrupted study with the same source config:

```bash
phenoradar run -c study.yml --resume runs/STUDY_ID
```

See [study outputs](output-artifacts.md#studies) for tables and figures.
