# Input formats

Use [phenoradar_prep](https://github.com/mkrg01/phenoradar_prep) to
process RNA-seq reads and [import the results](#read-a-phenoradar_prep-analysis).
If you already have processed data, supply
[sample metadata](#metadata-and-training-subsets) and either an
[expression table](#expression) or [protein alignments](#amino-acid-alignments).
Use one sample ID per run in every file. TSV and FASTA inputs can be
plain, gzip (`.gz`) or Zstandard (`.zst`).

## Read a phenoradar_prep analysis

In the [training YAML](quickstart.md#use-your-own-data), replace the
example `dataset` block with the following settings for a
[version 2 manifest](https://github.com/mkrg01/phenoradar_prep/blob/main/docs/guide/phenoradar.md)
from `phenoradar_prep`. Keep `feature_mode`, `conditions` and the other
analysis options. Replace `C4` with your binary trait column.

```yaml
prep_run: path/to/analysis/run.json
dataset:
  metadata:
    trait_state_col: C4
    split_group_col: phylogenetic_block_id
```

`prep_run` accepts the path to `run.json` or its directory. Paths in
the YAML are relative to the YAML file. Paths in the manifest are
relative to `run.json`. PhenoRadar reads `metadata/species_metadata.tsv`
and matches samples by `species`, which includes the run accession.

| `feature_mode` | Input from the manifest | Values |
|---|---|---|
| `expression` | `orthogroups/expression/tpm.tsv.zst` | Orthogroup (OG) TPMs rescaled over mapped targets |
| `amino_acid` | `orthogroups/alignments/{orthogroup}.faa.zst` | Aligned sequences with original per-copy TPMs in FASTA headers |

For custom data, KO tables or analyses without a version 2 manifest,
set the input paths explicitly. To apply a saved model to another
analysis, use a [prediction configuration](prediction.md#score-a-new-dataset).

## Metadata and training subsets

Set `trait_state_col` to the column containing the trait labels.
Use `1` for presence and `0` for known absence. When reusing archived
RNA-seq data, leave the label blank or use `NA` if the trait status
is unknown.

```tsv
species	C4	phylogenetic_block_id	contrast_pair_id	representative_pair_id
Plant_alpha_RUN1	0	A	A	A
Plant_alpha_RUN2	0	A	A	NA
Plant_beta_RUN3	1	A	A	A
Plant_gamma_RUN4	0	B	B	B
Plant_delta_RUN5	1	B	B	B
Plant_epsilon_RUN6	0	C	C	C
Plant_zeta_RUN7	1	C	C	C
Plant_eta_RUN8	0	C	NA	NA
Plant_theta_RUN9	NA	NA	NA	NA
Plant_iota_RUN10	1	NA	NA	NA
```

With the default split, the first eight samples enter grouped
cross-validation. Both runs of `Plant_alpha` stay together. The final
model scores `Plant_theta_RUN9` as an unlabeled candidate
(`discovery_inference`) and `Plant_iota_RUN10` as a labeled
`external_test` sample. Check the [sample pools](outputs.md#sample-pools)
with `validate` before training.

- Sample IDs must be unique. Keep all runs of a species in one group.
  Group IDs cannot contain whitespace. Quote numeric IDs in YAML to
  preserve their spelling.
- `split_group_col` defaults to `phylogenetic_block_id` with `prep_run`.
  If several trees are available, choose the [matching columns](https://github.com/mkrg01/phenoradar_prep/blob/main/docs/guide/phenoradar.md#validation-groups),
  for example `phylogenetic_block_id_phenotyped` and `contrast_pair_id_phenotyped`.
- The last two columns are optional. `Plant_eta_RUN8` belongs to block C
  but lies outside its contrast pair. Both `Plant_alpha` runs belong to
  pair A, but only RUN1 represents that side of the pair. See
  [training subsets](configuration.md#select-groups) to compare these choices.

In either mode, set `dataset.metadata.exclude_col: exclude` to use a TSV
flag before splitting or scoring. For standalone expression prediction use
`metadata.exclude_col`. Values 1, true and yes exclude a sample. Values 0,
false, no, NA and blank retain it (case insensitive). Other flags fail.
Keep unique IDs and valid input records, including sequence TPMs for
excluded copies. Single-state blocks remain in the specified split.

A summary column such as `family` can label plots independently of
the split.

## Expression

```tsv
species	orthogroup	tpm
Plant_alpha_RUN1	OG001	333333.333333
Plant_alpha_RUN1	OG002	666666.666667
Plant_alpha_RUN2	OG001	1000000
Plant_alpha_RUN2	OG002	0
```

Use a long TSV with a sample ID, OG and nonnegative TPM in each row.
When reshaping a wide matrix, keep explicit zeros and omit missing cells.
Coverage and group profiles count a recorded zero as an observation.
The regression uses zero for both cases. Duplicate sample–OG entries are
summed. Each sample needs at least one record.

Set `feature_weighting: cross` (default) or `none` on each expression
condition. With `none`, every retained OG has weight one. Filtering, log
transformation, row L2 normalization and sample weights are unchanged.
Every training split needs both labels. With `none`, the two labels can
occur in separate groups.
See [expression preprocessing](methods.md#expression-predictors) for the
pseudocount, prevalence filter and optional clipping.

## Amino-acid alignments

```fasta
>Plant_alpha_RUN1_g1 tpm=0
MVQAGLQMPNIFSWK
>Plant_alpha_RUN1_g2 tpm=250000
MVQAGLGMPNIFSWK
```

These two copies belong to one sample. Under TPM weighting, the
second copy supplies all the mass at each site in this example. Missing,
duplicate, negative and nonfinite `tpm=` fields fail validation in
header-weighted mode.

- Put one aligned FASTA per OG in `alignment_dir` (`.fa`, `.faa`, `.fasta`,
  optionally compressed with gzip or Zstandard). Within each OG, use
  unique IDs and align all sequences to the same length. The first word after `>` must match exactly one metadata ID,
  either alone or followed by an underscore and a suffix.
- `tpm_weighted_frequency` (default) reads a single `tpm=` field after the
  ID, for example `>Plant_alpha_RUN1_g2 tpm=250000`. Each value must be
  finite and nonnegative. Zero is valid. Only positive-weight copies with
  a canonical residue contribute at a site. No contributing copies means
  a missing observation.
- To supply copy weights in a [separate table](../examples/sequence_tpm.tsv),
  set `dataset.amino_acid.sequence_tpm_path` and omit `prep_run`.
  The table takes precedence over header tags and requires one `tpm` per
  matched `species`, `sequence_id` pair.
- `aa_frequency` gives each callable copy unit weight and ignores TPM.
  Gaps, stops and unknowns retain their positions.

`dataset.amino_acid.aggregation` controls the copy weights above.
`conditions[].feature_weighting` controls [site weighting](methods.md#amino-acid-predictors)
after aggregation. Either aggregation works with `site_cross` or `none`.

## Prepare amino-acid inputs

```sh
"$pr" prepare-aa -c examples/amino_acid.yml --out runs/amino
```

You can also pass a generated training or target YAML with
`feature_mode: amino_acid` directly to `prepare-aa`. It profiles input alignments and fills the cache without
fitting or preparing folds. Use `validate` to check the split or saved
model. The dedicated preparation format below also supports fold reports.

- `amino_acid_inputs.tsv` counts missing, single-residue and mixed cells per
  OG. `amino_acid_state_counts.tsv` counts sites by number of distinct
  residues. The optional `profile_samples` TSV restricts these counts to IDs
  in the metadata ID column. `passed_*` uses the configured site thresholds
  (defaults of 80% observed samples and two states). All sites stay in the cache.
- Byte counts compare site encodings across **all** input samples, including
  mixed frequencies. `packed_bytes` is the actual composition payload.
  Fixed-layout estimates exclude file headers and checksums, as does the
  packed size. Header TPMs and residues are read in one pass.
  External TPM tables use a separate cache for matched weights.
- The amino-acid cache stores alignments and site compositions as
  Zstandard files (`.bin.zst`). Compression is automatic and independent
  of `output_compression`. Matching TPM weights and projected training
  data can be reused.
- `timing.tsv` includes composition cache hits. Unchanged OGs are reusable
  across profiles. Disabling the cache uses temporary disk space for this
  command only.

### Check training and validation folds

```sh
"$pr" prepare-aa -c examples/amino_acid_folds.yml --out runs/aa-folds
```

Add `split`, `trait_state_col` and `split_group_col` as in the example.
The split, study and training subset rules match expression runs.
Without `conditions`, every labeled training member is eligible.
`profile_samples` only restricts the input summaries.

For each condition and distinct training set, require at least
`ceil(min_sample_fraction × training samples)` observed samples and
`min_residue_states` distinct residues. Average each residue frequency over
observed training samples. For a validation composition, subtract the training
mean multiplied by the total frequency of training-supported residues.
Missing calls and entirely novel compositions contribute zero.

- `plan.tsv` and `study_folds.tsv` record the splits.
- `amino_acid_folds.tsv` reports site and feature counts, validation cell
  counts and the sum of squared centered validation values. A cell is one
  sample at one retained site. Partial calls contain known and novel residues.
  Fit IDs are local to each condition.
- `write_site_means: true` streams `amino_acid_site_means.tsv.zst` in OG
  order. With `none`, the suffix is `.tsv.gz`. This file can be large. It lists
  one-based positions, training-supported residues and means per fit.
- `amino_acid_fold_timing.tsv` measures fold preprocessing and reporting.
  `timing.tsv` also includes input preparation.

See [prediction inputs](prediction.md) for alignment coordinates and
model requirements when scoring new samples.

[All guides](guide.md)
