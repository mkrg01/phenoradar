# Input formats

Use `feature_mode: expression` for one value per sample and orthogroup
(OG) or `feature_mode: amino_acid` for one aligned protein FASTA per OG.
Provide sample-level metadata in both modes. If a species has multiple
runs, include the run accession in each sample ID. Set input paths relative
to the [training YAML](quickstart.md#use-your-own-data). Paths inside
`run.json` are relative to that manifest.

## Read a phenoradar_prep analysis

For phenoradar_prep 0.9.0 (input version 2), replace the generated
`dataset` block with the following settings. Keep `feature_mode`,
`conditions` and other analysis options. Set the trait column for your data.

```yaml
prep_run: path/to/analysis/run.json
dataset:
  metadata:
    trait_state_col: C4
    split_group_col: phylogenetic_block_id
```

`prep_run` also accepts the analysis directory. The manifest supplies
the metadata, sample key and mode-specific file paths relative to
`run.json`. The default split column is `phylogenetic_block_id`.
Choose the correct suffixed column if several trees are available.
Keep all runs of a species in the same validation group. For prediction,
replace the explicit target inputs with `prep_run` alone. The selected
mode and the model's aggregation method must agree.

- Expression uses `orthogroups/expression/tpm.tsv.zst`. The long table
  contains `species`, `orthogroup` and `tpm`. Values already use the
  OG-mapped total as their denominator and are read unchanged.
- Amino acids use `orthogroups/alignments/{orthogroup}.faa.zst`.
  Copy weights come from the original target TPM in each FASTA header.
- Use explicit paths for custom files, KO tables or datasets without a
  version 2 manifest.
  TSV and FASTA readers stream plain, gzip (`.gz`) and Zstandard (`.zst`)
  inputs. Keep the run accession in every sample ID.

After editing the template, validate the matched sample IDs, trait counts
and split sizes before fitting. For example, with the YAML saved as
`analysis.yml`, run the following commands.

```sh
"$pr" validate -c analysis.yml
"$pr" run -c analysis.yml --out runs/my-study
```

For Pair one, also set `training_subset_col: representative_pair_id` in
the condition if that is the representative column in your metadata.

## Metadata and training subsets

In this tab-separated example, both runs of `Plant_alpha` belong to
block A. Only RUN1 represents that species in Pair one.

```tsv
species	C4	phylogenetic_block_id	representative_pair_id
Plant_alpha_RUN1	0	A	A1
Plant_alpha_RUN2	0	A	NA
Plant_beta_RUN3	1	A	A1
Plant_gamma_RUN4	0	B	B1
Plant_delta_RUN5	1	B	B1
```

This example illustrates column roles. The default nested
leave-one-group-out analysis needs at least three usable groups.

- Metadata is a TSV with unique sample IDs, a 0/1 trait and group IDs.
  Training requires a label and a group. Blank and NA mean missing.
  Group IDs must contain no whitespace. Quote numeric group IDs in YAML
  to preserve their spelling.
- A condition uses every training sample unless `training_subset_col` names
  a column. Only rows with nonempty values other than NA qualify. For
  Pair one, mark exactly one representative per block and state upstream.
  All conditions validate on the same labeled members of each held-out group.
  Each training group needs eligible rows. Both `cross` (expression) and
  `site_cross` (amino acids) require at least one training group with both
  labels in every fit, including inner CV.

In either mode, set `dataset.metadata.exclude_col: exclude` to use a TSV
flag before splitting or scoring. For standalone expression prediction use
`metadata.exclude_col`. Values 1, true and yes exclude a sample. Values 0,
false, no, NA and blank retain it (case insensitive). Other flags fail.
Keep unique IDs and valid input records, including sequence TPMs for
excluded copies. Single-state blocks remain in the specified split.

See [sample pools](outputs.md#sample-pools) for the roles of missing
labels and group IDs. A summary column such as `family` can label plots
independently of the split.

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
