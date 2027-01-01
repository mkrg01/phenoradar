# Functional and cell-type enrichment

Enrichment tests ask whether a functional term or cell type accounts for
more feature importance than expected by chance. The units are orthogroups
(OGs) for expression and alignment sites for amino acids.

Add a top-level `enrichment` section to either training template. To run
the tests after fitting, put the same section in a separate YAML. Omit
unused sources.

```yaml
enrichment:
  scope: auto
  annotations: annotations.tsv
  cell_type_cpm: cell_type_cpm.tsv
  method: random_set
  n_draws: {cv: 199999, final: 999999}
  seed: 42
```

The defaults above give each outer fold 199,999 permutations and the final
fit 999,999. Set one positive integer (for example, `n_draws: 9999`) to use
the same count in both stages. A mapping must include both positive counts.
Cell types always use permutations, even with `method: hypergeometric`.

To try enrichment on the [quickstart](quickstart.md) expression run,
use the [bundled annotations and settings](../examples/enrichment.yml).

```sh
phenoradar enrich runs/expression -c examples/enrichment.yml --out runs/review
phenoradar inspect runs/review --table cv/enrichment_stability > stability.tsv
phenoradar plot runs/review --out revised_enrichment
```

- `scope: auto` uses the stages of the run. Choose `cv`, `final` or `both`
  to require specific stages. Prediction and training-size studies are excluded.
  The nested `final_fit.enrichment` setting runs only at final fitting. Choose
  one location for the settings.
- `enrich` checks the source index and input tables and writes a new directory.
  It does not read the TPM matrix, alignments or model bundle. Supply the
  annotation sources. The standalone YAML also accepts `threads` (default 1),
  `figures` and `output_compression` (inherited from the run).
- Expression CV needs `cv_importance: true`. Amino-acid fits use all rows
  of `site_importance.tsv`. With `write_feature_reports: false`, PhenoRadar
  saves `site_scores.tsv` for final models and for ordinary CV with
  `cv_importance: true`. Enabling CV enrichment sets that default.
  Standalone amino-acid enrichment requires site scores. OG ranks alone
  cannot recover them.
- CV tests use only the selected outer fits. Each fold has its own retained
  background, including zero scores, and its own multiple-testing correction.
  See `cv/enrichment_by_fold.tsv` and `cv/enrichment_background.tsv`.
  `cv/plan.tsv` maps fold IDs to training and validation groups.
- `cv/enrichment_stability.tsv` gives the minimum, median and maximum ratios,
  counts above one and counts with adjusted P below 0.05. Missing terms and
  skipped tests are excluded from `n_tested`. A tested term with zero hits
  remains in the denominator. Overlapping training sets make these descriptive
  sensitivity measures, not independent replication.
- In `enrichment_stability.svg`, gray dots are sorted fold ratios, diamonds
  show the final fit and the count is significant folds over tested folds.
  The terms follow the final panel when available. CV-only results rank by
  significant fold count then median ratio.

## Expression coefficient groups

The default `enrichment.coefficient_groups: [all]` pools both coefficient
signs. For expression, choose any nonempty subset of `[all, positive, negative]`
to test signs separately. Amino-acid models support only `[all]`.

Each fit uses its own coefficient signs. Positive coefficients increase the
fitted log odds of class 1 as expression rises, conditional on the other
features. The sign does not measure differential expression. Each group keeps
the same eligible OGs and sets importance to zero outside the requested sign.
`positive_features` counts nonzero weights after this step. Groups with no
remaining weight are skipped.

When a sign is requested, results include `coefficient_group` and figures use
separate group directories. Each group has its own tests and corrections
within each fit, condition and collection. These do not test a difference
between signs or adjust for searching across signs.

## Gene Ontology

Match the OrthoDB release used for OG assignment and pin the
[GO release](https://github.com/geneontology/go-ontology/releases).

```yaml
enrichment:
  scope: auto
  go:
    orthodb_release: v12.2
    ontology_release: "2026-12-14"
    aspects: [BP, MF, CC]
    cache_dir: .phenoradar-cache/annotations
```

The first run downloads the matching OrthoDB `OG_xrefs.tab.gz` and
`go-basic.obo` over HTTPS. For offline use, set `xrefs` and `ontology`
under `go` to the local gzip archive and plain OBO file, or copy the
populated cache. Reference checksums are in `inputs.tsv`. Replotting
does not need the references.

Aliases resolve to canonical IDs. PhenoRadar excludes obsolete terms and
roots and propagates `is_a` and `part_of` within each aspect. Any retained
OG with a resolved non-root term contributes to the background, even if
its only term belongs to another aspect. Choose any nonempty subset of BP
(biological process), MF (molecular function) and CC (cellular component).
BH adjustment covers all terms present in some but not all background OGs
across the chosen aspects together per condition, including zero hits.
`model/go_terms.tsv` gives names and aspects. `model/go_metadata.json`
records the releases and lists skipped IDs in `unresolved_go_ids`.
`obsolete_go_ids` shows the OBO file's `replaced_by` and `consider`
entries for each obsolete ID. Neither field changes term assignments.
`missing_go_ids` lists IDs absent from this release. The shared
report uses the union of retained OGs from the requested fits. A CV-only
report stores both GO files under `cv/`.

## Other sources and test statistics

Each collection uses only retained features with eligible annotations.

- `annotations` accepts a TSV, TSV.gz or TSV.zst with columns `orthogroup`,
  `collection`, `term`. Repeat an OG for multiple terms. Duplicate pairs
  count once. A blank term includes the OG in that collection's background.
- `kegg_dir` reads the prep files `og_kos.tsv`, `ko_modules.tsv` and
  `ko_pathways.tsv`. All OGs with an accepted KO are eligible for both
  collections, including OGs with no linked term. Optional `module_names.tsv`,
  `pathway_names.tsv` and `ko_names.tsv` contain the corresponding ID column
  (`module`, `pathway` or `ko`) and `name`. Each accepted OG–KO pair for a
  retained OG appears in `model/feature_ko.tsv` per condition.
- `mapman_dir` reads `og_mapman.tsv` and `bins.tsv`. Assignments must reach
  `bin_depth` (default 2). Check that all sources use the same OG release.
- `cell_type_cpm` accepts TSV, TSV.gz or TSV.zst columns `orthogroup`, `cell_type`,
  `cpm` with one nonnegative value per pair. Supply cell types to include.
  Missing pairs contribute zero. OGs with zero total CPM are excluded.
  Divide each OG's CPM by its sum over cell types to obtain its profile.
  To prepare this table once from an H5AD count atlas and a gene-to-OG
  mapping, use `workflow/scripts/prepare_cell_type_cpm.py` in `phenoradar_prep`.
  Reuse the same table for expression and amino-acid runs.

Expression uses one importance per OG. Amino acids use the training SD of
each retained site's logit contribution, including zero scores. Each site
inherits its OG's annotation. Enrichment sums these site scores, even when
opposing contributions cancel in the separate net OG ranking. This works
with `write_feature_reports: false`.

The observed statistic is the importance-weighted mean of membership
(0 or 1) or cell-type share. The expected value is its unweighted mean over
the same features. The ratio is observed divided by expected. Random-set
draws permute importance without replacement, using one permutation for
all terms within a collection. The upper-tail p-value is (1 + draws at
least as large as observed) / (1 + draws). For [numerical ties](methods.md#importance-and-enrichment)
a shortfall up to 1e-12 times the observed score counts as a match.
`hypergeometric` uses the exact upper tail for counts of features with
positive importance.

Choose the draw counts before testing. The smallest raw P is 1 / (1 + draws).
For 6,000 tests at a 5% false discovery rate, the first Benjamini–Hochberg
threshold is about 0.0000083. The default floors are 0.000005 for CV and
0.000001 for the final fit. More draws reduce Monte Carlo variation near a
threshold. Report the draw count and seed from each results table.

**Amino-acid tests assume exchangeable sites.** Correlated sites in one
OG can yield optimistic p-values. Treat results as exploratory and check
the contributing OGs. A long OG contributes more sites to both the
observed statistic and the background.

- `model/enrichment.tsv` reports one-sided tests with Benjamini–Hochberg
  adjustment per functional collection and Holm adjustment across cell
  types, separately for each condition.
- Both final and fold tests give `top_og`, `top_og_share` and `effective_ogs`.
  Let p be each OG's fraction of the observed numerator, summing sites within
  each OG first. Effective OG count is 1 / Σp². Cell types use the CPM profile
  and hypergeometric terms use hit counts. Ties use the first OG ID in lexical
  order. A zero numerator gives a blank ID and both numbers zero.
  For example, four equal contributors give `effective_ogs = 4`. A single
  contributing OG gives 1 regardless of its site count.
- `model/enrichment_background.tsv` records coverage, counts and reasons
  for skipped tests such as zero importance.
- `model/feature_annotation.tsv` links eligible OGs to terms and profiles.
  The OG's share of total retained importance repeats for each membership.
  `cell_type_cpm` gives the original positive CPM. `observed_share` gives
  the fraction of the term's observed numerator from this OG, based on
  importance times annotation weight or on positive feature counts for
  hypergeometric tests. It is blank for untested or zero denominators.

[All guides](guide.md)
