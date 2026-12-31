<h1 align="center">
  <img src="docs/images/phenoradar-logo.svg" width="420" alt="PhenoRadar">
</h1>

PhenoRadar predicts a binary trait across species from gene expression
or aligned amino-acid sequences. It tests how well predictions generalize
to held-out groups of species and identifies the orthogroups or amino-acid
sites that contribute to a prediction.

Start with a sample table containing trait labels and group IDs. For
each orthogroup, supply expression values in transcripts per million
(TPM) or a protein sequence alignment. PhenoRadar can also
[read a phenoradar_prep analysis](docs/input-format.md#read-a-phenoradar_prep-analysis).

## Example results

| Expression · Held-out predictions by trait | Amino acids · Residue frequencies at selected sites |
| --- | --- |
| ![Held-out probabilities by observed trait](docs/images/species_probability_by_trait.svg) | ![Residue frequencies by group and trait](docs/images/site_residue_by_group_trait.svg) |

## Prebuilt downloads

Download the archive for your system and `SHA256SUMS` from the same
[GitHub release](https://github.com/mkrg01/phenoradar/releases).

| System | Archive suffix |
|---|---|
| Linux x86-64 | `linux-x86_64.tar.gz` |
| macOS, Apple Silicon or Intel | `macos-universal.tar.gz` |

In your download directory, set `archive` to the filename you downloaded.

```sh
archive=phenoradar-v0.11.0-linux-x86_64.tar.gz
grep -F "  $archive" SHA256SUMS | shasum -a 256 -c - && tar -xzf "$archive"
cd "${archive%.tar.gz}"
pr=./phenoradar
"$pr" --version
```

On Linux, keep `phenoradar-avx2` beside `phenoradar` and run `phenoradar`.
You can use `sha256sum -c -` for verification. On macOS, you may need to
approve the first launch because the binary is ad hoc signed and unnotarized.
Once the version appears, [try the example](#try-an-example).

## Build from source

For a source build, install stable Rust and a C toolchain. Some platforms
also need CMake. Run these commands from the repository root.

```sh
cargo build --release --locked
pr=./target/release/phenoradar
```

## Try an example

In the same shell, check the bundled expression data, fit a model and
display its cross-validation scores.

```sh
"$pr" validate -c examples/run_expression.yml
"$pr" run -c examples/run_expression.yml --out runs/demo
"$pr" inspect runs/demo --table cv/condition_metrics
```

On this small dataset, you can expect a warning that the model selected
the smallest λ in the [search range](docs/configuration.md#lambda-search).

Open `runs/demo/figures/index.html` to browse the [plots](docs/figures.md).
The confusion matrix shows how often the model predicted each trait
state correctly. Choose a fresh output directory for each run.

## Documentation

- [Run both examples and interpret the results](docs/quickstart.md)
- [Prepare your inputs](docs/input-format.md) and [configure training](docs/configuration.md)
- [Browse the user guide](docs/guide.md)
- [Review the statistical methods and reporting checklist](docs/methods.md)

[Companion data pipeline](https://github.com/mkrg01/phenoradar_prep) ·
[License](LICENSE)
