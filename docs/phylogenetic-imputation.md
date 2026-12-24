# Phylogenetic imputation

Compare expression or amino-acid predictions for unknown-trait species with
binary-trait imputation from `nwkit asr`. For multicore expression runs, PhenoRadar can
start ASR from the tree and observed labels alongside model fitting. The
comparison uses the final predictions after fitting. Only observed labels
participate in model training, CV, and external-test evaluation.

## Installation and configuration

Install the optional reader and the nwkit version used by integration tests:

```bash
pip install 'phenoradar[phylogeny]'
pip install 'nwkit @ git+https://github.com/kfuku52/nwkit.git@76b7a1725072cb51a58c8ad43182fd5529d1b39f'
nwkit --version
nwkit asr --help
```

The pin is nwkit 0.43.21. A compatible nwkit may run in another environment if
its executable is on `PATH`; ETE4 must be in the PhenoRadar environment. A nwkit
executable alongside PhenoRadar is also detected. For a checkout, use
`uv sync --extra dev --extra phylogeny` to install the reader.

```yaml
dataset:
  tree_path: c4_dataset/phylogeny/all/dating/species_tree.dated.nwk

report:
  figures:
    tree_axis: age  # Use for dated trees with branch lengths in Ma.
  phylogenetic_imputation:
    enabled: true
    branch_length_mode: input
    model: ER
    root_prior: equal
```

| Setting | Default | Options |
| --- | --- | --- |
| `enabled` | `true` | Set to `false` to skip interpretation in `full_run` and `predict` |
| `branch_length_mode` | `input` | `input` or `unit` |
| `model` | `ER` | `ER` or `ARD`, with rates fitted by nwkit |
| `root_prior` | `equal` | `equal` or `empirical` observed-state frequencies |

Imputation runs only for unknown-trait targets in expression and amino-acid
`full_run` and `predict`. It is unavailable in combined mode and `cv_only` runs.

## Trees and reference traits

Supply a rooted Newick tree containing targets and known-trait references.
The supplied root and polytomies are preserved; an explicit `[&U]` marker is
rejected.

- `input` uses supplied non-root lengths. Missing lengths skip imputation.
  Negative or non-finite lengths are errors. Zero is valid, and the root stem
  length is ignored.
- `unit` assigns every non-root length 1 in an analysis copy. This suits taxonomy
  trees with absent/arbitrary lengths; distances are branch counts, not time.

Results are conditional on the tree and branch treatment; neither mode integrates
topology/length uncertainty. Taxonomic subdivisions can affect unit-length results.

Known traits come from metadata using `dataset.metadata.sample_id_col` and `dataset.metadata.trait_state_col`.
All observed, non-excluded species can serve as interpretation references,
including external-test species. No extra reference table is needed.

Expression and amino-acid `full_run` bundles save an integrity-verified
`observed_traits.parquet` even when imputation is disabled. `predict` merges it
with optional metadata traits; conflicting labels are errors. The saved trait
name is used unless `dataset.metadata.trait_state_col` is explicitly supplied. Species with known
traits in either source are excluded from discrepancy candidates.

With no known references, imputation is skipped
with a recorded reason and unavailable probabilities; no prior-only values are
substituted. Targets missing from the tree remain in comparison tables with `NA`.

## Outputs

Paths are relative to `inference/`. Predictions from a saved model omit
the outer-fold stability plot. For older bundles without
`observed_traits.parquet`, supply known traits in the prediction metadata.

| File | Content |
| --- | --- |
| `tables/phylogenetic_imputation.tsv` | Targets and references, observed traits, ASR probabilities, and status |
| `tables/phylogenetic_comparison.tsv` | Unknown targets ordered by absolute probability difference |
| `tables/phylogenetic_positive_candidates.tsv` | Accepted positive unknowns with `phylo_prob < 0.5` and positive signed difference |
| `figures/phylogenetic_imputation_tree.pdf` | Tree, ancestral and tip probabilities, and final-model predictions for inference and external test runs |
| `figures/model_vs_phylogenetic_probability.pdf` | Monochrome probability scatter with log-count marginal distributions |
| `figures/phylogenetic_candidate_stability.pdf` | Positive discordant candidates with final-model, outer-fold and phylogenetic probabilities when outer-fold predictions are available |
| `figures/phylogenetic_positive_candidates.pdf` | Upper-left quadrant (`phylo_prob < 0.5`, `prob ≥ 0.5`) with nearby species labels |
| `phylogenetic_imputation/{reference_traits,traits}.tsv` | All supplied references and the tree-matched nwkit input |
| `phylogenetic_imputation/{tree.nwk,annotated_tree.nhx}` | Analysis tree and nwkit annotations |
| `phylogenetic_imputation/{asr,model}.tsv` | Node probabilities and fitted-model diagnostics |
| `phylogenetic_imputation/metadata.json` | Settings, reference scope, hashes, command/version, status, and warnings |
| `phylogenetic_imputation/nwkit.{stderr,stdout}.txt` | External-command diagnostics |

Disabled imputation or no unknown targets produces no files. Amino-acid runs
also skip comparison when `dataset.tree_path` is null. When a configured tree,
ETE4, or nwkit is unavailable, PhenoRadar records a warning and completes
the prediction run. Incompatible nwkit or invalid input is an error. A numerical
fit failure retains model predictions, records the failure, and leaves
phylogenetic probabilities unavailable. Fit-dependent files may be absent.

| Column | Meaning |
| --- | --- |
| `observed_trait` | Actual known 0/1 state or `NA`; never overwritten |
| `phylo_prob` | ASR probability of state 1; known tips are conditioned on observed states |
| `phylo_status` | `observed`, `imputed`, `missing_tree_tip`, `missing_reference`, or `fit_failed` |
| `phylo_is_imputed` | True only for successfully imputed unknown tips |
| `is_prediction_target` | Distinguishes targets from reference-only species |
| `prob` | Original model probability |
| `prob_difference` | Model minus phylogenetic probability, for imputed unknown targets |
| `abs_prob_difference` | Absolute difference |

The labelled quadrant is drawn when comparable positive-quadrant predictions exist.
It shows all points in that quadrant, distinguishing abstained predictions when present.
Scientific names use metadata where available; conventional SRA run suffixes are
removed from fallback labels. Every point is labelled. The figure grows to fit
all names, with leader lines connecting displaced labels to their original points.
Both figures respect the configured figure formats.

Comparison tables retain abstained species. Positive candidates require an
accepted positive decision and phylogenetic probability strictly below 0.5;
equal-to-0.5 or unavailable values are excluded. Candidate evidence TSVs include
available phylogenetic values; evidence PDFs leave them to the dedicated plots.

Tree figures retain observed references around targets. Gray means unavailable;
species with observed traits are bold, and internal-node color
shows ASR state-1 probability. Differences and rankings are neither p-values nor
probabilities of a novel evolutionary origin. Existing prediction tables and
`true_label` values are unchanged.

For integration checks with a real executable:

```bash
PHENORADAR_TEST_NWKIT=/path/to/nwkit uv run --extra phylogeny pytest -q
```
