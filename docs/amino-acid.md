# Amino-acid and combined models

Use [`config_amino_acid.yml`](../config_amino_acid.yml) to predict a binary trait
from aligned orthogroup proteins. The template uses gene TPMs to weight residue
frequencies. Set the metadata, alignment, and TPM paths, then run
`phenoradar run -c config_amino_acid.yml`. The optional OG-level expression
table supplies additional plots.

## Inputs

Put one aligned protein FASTA per OG directly in `dataset.amino_acid.alignment_dir`.
Use `.faa`, `.fa`, or `.fasta`, with optional gzip compression. The filename
stem is the OG ID. Records within an alignment must have unique IDs and equal
lengths.

The first token of each header is the sequence ID. Use the exact sample ID or
append an underscore and a gene suffix, for example `sample1_gene4`. A sequence
ID must identify a single sample in the [metadata](data-format.md#metadata-tsv).
Canonical amino acids contribute to the features. Gaps and unknown residues
retain their positions in the alignment.

### Representing a sample at a site

Choose `preprocess.amino_acid.aggregation` according to the input and question.

- `tpm_weighted_frequency` weights each canonical residue by the gene's TPM.
  This is the template default. Set `dataset.amino_acid.sequence_tpm_path` to
  a TSV or TSV.GZ with `species`, `sequence_id`, and `tpm`. Each alignment record
  needs one finite, nonnegative TPM matched by its full sequence ID. A site
  with no positive-TPM canonical residue is missing for that sample.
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

Export a bundle with `--execution-stage full_run`. Apply the bundle using the
frozen training alignments.

```bash
phenoradar predict --model-bundle runs/RUN_ID/model_bundle \
  --alignment-dir data/alignments --metadata-path data/targets.tsv
```

Targets must be samples from the original bundle. If you omit the metadata
table, all original samples are scored. Keep the alignment files for the OGs
used by the model. New sequences or changed alignments require a new fit.

For a combined bundle, also supply `--tpm-path` for OG expression.
A weighted bundle already contains the sequence TPMs needed for prediction.
Use `--sequence-tpm-path` if you need to supply updated weights for the
same records. Results are written to `inference/tables/prediction_inference.tsv`.
