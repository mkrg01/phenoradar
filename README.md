<h1 align="center">
  <img src="docs/images/phenoradar-logo.svg" width="420" alt="PhenoRadar">
</h1>

PhenoRadar predicts a binary trait across species from orthogroup expression
or aligned amino-acid sequences. It evaluates predictions on held-out groups,
fits a final model and reports which features contribute to each prediction.

For the previous Python release, see [v0.10.0](https://github.com/mkrg01/phenoradar/tree/v0.10.0)
and the [migration guide](docs/migration.md).

## Example results

The default models are Weighted Ridge for expression and Weighted LASSO
for amino acids. Inner cross-validation selects λ separately for each model.
The left panel shows held-out predictions and the right panel shows
amino-acid frequencies at selected sites.

| Expression | Amino acid |
| --- | --- |
| ![Held-out probabilities by observed trait](docs/images/species_probability_by_trait.svg) | ![Residue frequencies by group and trait](docs/images/site_residue_by_group_trait.svg) |

Open `figures/index.html` in a completed run to browse the editable SVGs.
See [how to read the figures](docs/figures.md) and [use phenoradar_prep inputs](docs/input-format.md#read-a-phenoradar_prep-analysis).

## Prebuilt downloads

Choose an archive and `SHA256SUMS` from the same [GitHub release](https://github.com/mkrg01/phenoradar/releases).
Use the terminal in your download directory. Substitute your archive name.

| System | Archive suffix | Contents |
|---|---|---|
| Linux x86-64 | `linux-x86_64.tar.gz` | Portable binary and optional AVX2 companion |
| macOS, Apple Silicon or Intel | `macos-universal.tar.gz` | One universal binary |

```sh
archive=phenoradar-v0.11.0-linux-x86_64.tar.gz
grep -F "  $archive" SHA256SUMS | shasum -a 256 -c - && tar -xzf "$archive"
cd "${archive%.tar.gz}"
pr=./phenoradar
"$pr" --version
```

On Linux you can also use `sha256sum -c -` for verification. Keep
`phenoradar-avx2` beside `phenoradar` and start `phenoradar` on every CPU.
The macOS binary is ad hoc signed and has no Apple notarization. macOS
may request approval on first launch.

## Build and run

If building from source, use stable Rust and a C toolchain from the
repository root. Some platforms also need CMake.

```sh
cargo build --release --locked
pr=./target/release/phenoradar
```

With either installation, run the bundled examples in the same shell.
They need no Python, R or glmnet. PyMOL is optional for structure rendering.

```sh
"$pr" validate -c examples/run_expression.yml
"$pr" run -c examples/run_expression.yml --out runs/expression
"$pr" run -c examples/run_amino_acid.yml --out runs/amino_acid
"$pr" inspect runs/expression --summary --verify
"$pr" inspect runs/amino_acid --table cv/condition_metrics
```

Choose a new output directory for each run. To analyze your own data, create
a template with `"$pr" config --feature-mode expression --out analysis.yml`
or use `--feature-mode amino_acid`. Edit the paths and trait column, then
validate the YAML before training.

## Documentation

Start with the [quickstart](docs/quickstart.md) or browse the
[user guide](docs/guide.md).

- [Input formats and phenoradar_prep](docs/input-format.md)
- [Training, fixed holdouts and model selection](docs/configuration.md)
- [Results](docs/outputs.md) and [prediction on new samples](docs/prediction.md)
- [Combining expression and amino-acid predictions](docs/combine.md)
- [Statistical methods and reporting checklist](docs/methods.md)
- [Figures](docs/figures.md), [enrichment](docs/enrichment.md),
  [phylogeny](docs/phylogeny.md) and [protein structures](docs/structures.md)

[Companion data pipeline](https://github.com/mkrg01/phenoradar_prep) ·
[License](LICENSE)
