# Phylogenetic inference

## Binary ancestral states and unknown tips

Use a rooted species tree and known trait states to estimate the states of
ancestors and unlabeled tips. Enable `phylogeny` in either template for
`full_run`, `final_fit` or `predict`. PhenoRadar computes the tree
estimates separately and uses them only for comparison.

```yaml
phylogeny:
  tree_path: species.nwk
  model: ER
  root_prior: equal
  branch_length_mode: input
```

Use a rooted Newick tree with unique sample IDs and nonnegative lengths,
or choose `unit` for a length of one per edge. The root is used as supplied.
The two-state continuous-time model fits one rate (`ER`) or separate
gain and loss rates (`ARD`) by maximum likelihood in [1e-9, 1e3] per length
unit. The root prior is uniform (`equal`) or the observed tip frequencies
(`empirical`). Both states must occur on the tree. Node probabilities
condition on the fitted rates. Check `at_rate_bound` before interpreting them.

Known states from non-excluded metadata rows, including labeled holdouts
and external tests, are references for this separate analysis. An enabled final fit saves
`phylogenetic_references.tsv` beside `model.prm`. Keep them together for
`predict`. Add references using `metadata.trait_state_col` in target metadata
or `phylogeny.reference_traits` (TSV columns `leaf_name`, `state`). Use 0 or 1
for known states and blank or NA for missing states. Shared labels must agree.

To compare tree estimates with the [quickstart](quickstart.md) expression
predictions, supply a tree and a trait table with matching IDs.
Omit `--run` for reconstruction alone.

```sh
phenoradar asr --tree species.nwk --traits traits.tsv --model ER --run runs/expression --out runs/tree
```

Under `phylogeny/`, `model.tsv` gives the fitted rates and log likelihood.
`asr.tsv` gives the tree structure and marginal probabilities at all nodes.
`annotated_tree.nhx` contains the effective branch lengths and node probabilities.
`phylogenetic_comparison.tsv` compares unlabeled targets only. An absent
tip has status `missing_from_tree` and no estimate. The positive candidate
table lists molecular probabilities ≥ 0.5 with tree probabilities < 0.5.

- `model_vs_phylogenetic_probability.svg` plots all comparable targets.
- `phylogenetic_positive_candidates_scatter.svg` shows the upper-left
  quadrant and labels every candidate. Labels use `scientific_name`,
  then `species_id`, then the sample ID. Repeated names include a run
  accession or sample ID. The points retain their original coordinates.
- `phylogenetic_positive_candidates.svg` compares the two probabilities
  for up to 20 candidates ranked by their difference.

The two candidate plots appear only when a candidate qualifies. These
predictions identify species for follow-up. They do not validate the trait.

## Draw a tree with predictions

With `phylogeny` enabled, each condition gets a labeled `tree_prediction.svg`.
Above 80 tips, `tree_prediction_overview.svg` shows the same tree as compact
tracks without labels. Branch lengths use the units selected for ASR. Node
pies show the marginal state probabilities. In the overview, branch colour
encodes the child node probability.

- Black circles show held-out CV predictions. Repeated validations use the
  mean probability, recorded with the count in `phylogeny/tree_prediction.tsv`.
  CV takes precedence over a second prediction of the same holdout.
- Diamonds show target predictions. Whiskers span completed block-removal
  refits. The phylogenetic probability column appears only when the
  displayed tree contains tips with unknown trait states.
- Feature columns follow **final-fit** OG importance, even beside CV points.
  Expression colours show log₂(TPM + 1) for display only. The amino-acid
  view uses the most important site per OG (1-based alignment columns,
  earliest site on ties). Segment widths show residue frequencies under
  the configured aggregation. Letters indicate a majority above 50%.
  A dot means no majority, a gray dash means missing.

To add clades after fitting, run `phenoradar plot RUN -c tree.yml --out trees`.
Use either a workflow directory or the output of `phenoradar asr`. For example,
`tree.yml` can contain the following settings.

```yaml
figures:
  tree:
    enabled: true
    top_features: 6
    clades:
      - {name: example, branch_id: 12}
      - {name: relatives, tips: [sample_a, sample_b]}
```

Use an internal `branch_id` from `phylogeny/asr.tsv` or two or more exact tip
IDs. The latter selects all descendants of their most recent common ancestor.
Zooming keeps the full-tree estimates and expression scale.

Set `top_features` before fitting to save up to that many OGs, or 0 to omit
them. Plotting can show fewer. Keep `tree_feature_key.tsv` with `model.prm`
for new targets. The saved `tree_features.tsv` under `model/` or `prediction/`
provides the display values. If this table is absent, the tree shows
predictions without feature columns.

[All guides](guide.md)
