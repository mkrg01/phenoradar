# PhenoRadar user guide

Start with the [two runnable examples](quickstart.md). For an earlier
Python analysis, follow the [v0.10.0 migration guide](migration.md).

| Task | Guide |
|---|---|
| Supply metadata, TPM or aligned FASTA | [Input formats](input-format.md) and [phenoradar_prep imports](input-format.md#read-a-phenoradar_prep-analysis) |
| Define training groups, holdouts and learning curves | [Training and model selection](configuration.md) |
| Check a fit, export a table or resume a run | [Results and saved runs](outputs.md) |
| Score new samples and check sensitivity to individual blocks | [Predictions](prediction.md) |
| Compare and combine two matched full runs | [Combined predictions](combine.md) |
| Adjust labels and colors or redraw a figure | [Figures and group profiles](figures.md) |
| Test functional annotations and cell types | [Enrichment](enrichment.md) |
| Infer ancestral states and plot a species tree | [Phylogeny](phylogeny.md) |
| Map sites to reference structures and draw them with PyMOL | [Protein structures](structures.md) |
| Describe the analysis in a manuscript | [Statistical methods](methods.md) |
| Choose solvers or manage memory and disk caches | [Implementation notes](implementation.md) |

The templates tune λ for Weighted Ridge (expression) and Weighted LASSO
(amino acids). To search over both α and λ, set `regularization: elastic_net`
and supply an [α grid](configuration.md#conditions-and-penalties).

[Project overview](../README.md)
