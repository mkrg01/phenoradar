# Amino-acid and combined models

Start with [`config_amino_acid.yml`](../config_amino_acid.yml) and set the
metadata, alignment, and gene TPM paths. The template weights residue
frequencies by gene TPM. The optional OG-level expression table is used for
additional plots in an amino-acid run.

```bash
phenoradar run -c config_amino_acid.yml
```

## Inputs

In `dataset.amino_acid.alignment_dir`, put one aligned protein FASTA per
orthogroup (OG), named for the OG. For example, `OG1.faa.gz` contains the
alignment for `OG1`. The supported extensions are `.faa`, `.fa`, and
`.fasta`, optionally gzipped. Every record in an alignment needs a unique
ID and the same aligned length.

The first word of the FASTA header identifies the sequence. Use the sample
ID alone or append an underscore and a gene suffix, as in `sample1_gene4`.
Every sequence ID must map to one sample in the
[metadata](data-format.md#metadata-tsv). Gaps and unknown residues retain
their alignment positions.

### Combining gene copies within a sample

- `tpm_weighted_frequency` weights each canonical residue by the gene's TPM.
  For this template default, set `dataset.amino_acid.sequence_tpm_path` to
  a TSV or TSV.GZ with `species`, `sequence_id`, and `tpm`. Give each
  alignment record one finite, nonnegative TPM, keyed by its full sequence
  ID. A site needs a canonical residue from a gene with positive TPM to
  count as observed.
- `aa_frequency` gives equal weight to genes with a canonical residue at the site.
- `best_covered` uses the gene with the most canonical residues over the
  quality-filtered columns. These scoring columns are learned on the training
  partition and used to choose representatives for predictions.

### Site filtering

Sites must meet the training-sample callability threshold and the minimum
number of canonical residue states in `site_filter`. With `best_covered`,
PhenoRadar checks coverage and variation again after selecting representatives.
Site ranking is optional. Use `within_contrast_group` to rank by paired trait
contrasts or `unpaired` to rank by differences in trait compositions.

The model encodes the residue states observed in training and centers their
frequencies on training means. Missing mass and new residue states have zero
contribution after centering. The corresponding known states in a partially
observed composition can still contribute. The site set, representatives, and
frequency means are fitted separately for each training partition.

## Add orthogroup expression

For a joint model, set `feature_mode: combined`. Supply the alignments and an
OG-level expression table. Include the sequence TPM table for TPM-weighted
aggregation. All training samples need input in both modalities. Individual
OGs and sites can be missing. Use neutral expression preprocessing and `alpha: [1]`
in the search space.

```yaml
feature_mode: combined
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
  search_space:
    lambda: [0.001, 0.01, 0.1]
    alpha: [1]
    amino_acid_penalty_ratio: [1]
report:
  phylogenetic_imputation:
    enabled: false
```

The model adds expression and residue contributions on the log-odds scale.
A larger `amino_acid_penalty_ratio` gives stronger relative shrinkage of
residue coefficients. To tune the ratio together with `lambda`, add it to the
search space and [enable inner CV](configuration.md#tune-regularization).

## Information coverage

Sequence coverage weights observed site fractions by the sum of absolute
residue coefficients at each site. For TPM-weighted frequencies, the observed
fraction uses the callable share of that OG's TPM and the mass of supported
residue states. For combined models, the coverage gate uses the smaller
coverage among the modalities with selected coefficients. The bundle stores
the gate used to accept or withhold calls.

## Read site results

Look for `amino_acid_site_scores.tsv` under `cv/tables/` for outer-fold
models or `model/tables/` for the final refit. A position-specific score (PSS)
is the sum of absolute residue coefficients at one alignment site. For signs
and training frequencies, use `amino_acid_site_effects.tsv`. Site stability
tables summarize how often a position had a nonzero effect across folds.

`selected_site_sequence_map.tsv` links one-based alignment positions to
one-based ungapped coordinates in the original input sequences. In a combined
run, `combined_modality_contributions.tsv` separates expression and residue
contributions. The two modalities have separate importance normalizations.

Evidence figures show the focal prediction and residue contributions alongside
frequencies in the actual training groups. Use the figure manifests and stage
tables to identify the models and reference samples. For a completed amino-acid
run, redraw those figures from its saved tables with
`python -m phenoradar.amino_acid_evidence RUN_DIR NEW_OUTPUT_DIR`.
For full-protein residue numbering, see [structure annotation](site-structure-annotation.md).
To interpret selected OGs or compare unclassified predictions, see the
[functional reports](functional-reports.md) and [phylogenetic comparison](phylogenetic-imputation.md).

## Prediction

Export a bundle with `--execution-stage full_run`. Keep the original
alignments and use them to score a subset of the original samples.

```bash
phenoradar predict --model-bundle runs/RUN_ID/model_bundle \
  --alignment-dir data/alignments --metadata-path data/targets.tsv
```

Without `--metadata-path`, the command scores all original samples.
New sequences or changed alignments require a new fit.

For a combined bundle, also supply `--tpm-path` for OG expression.
A weighted bundle already contains the sequence TPMs needed for prediction.
Use `--sequence-tpm-path` if you need to supply updated weights for the
same records. Results are written to `inference/tables/prediction_inference.tsv`.

## High system CPU time on Linux

If a large parallel run is unusually slow and `time` reports high system CPU
time (`sys`), try disabling NumPy's [transparent huge page requests][thp]
for that command.

```bash
time env NUMPY_MADVISE_HUGEPAGE=0 phenoradar run -c config_amino_acid.yml
```

Repeat with `time phenoradar run -c config_amino_acid.yml` on the same node
with the same inputs and worker count. Compare elapsed time and `sys`.
Keep the default unless the override reduces elapsed time.

[thp]: https://numpy.org/doc/stable/reference/global_state.html#madvise-hugepage-on-linux
