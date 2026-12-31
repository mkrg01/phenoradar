# PhenoRadar user guide

To try PhenoRadar, [install it](install.md) and [run the examples](quickstart.md).
The walkthrough shows [how to interpret a prediction](quickstart.md#follow-an-unlabeled-sample)
for an unlabeled sample. Commands use [`"$pr"` for the executable](quickstart.md#set-up-the-command).

## Start with your own data

1. **Prepare the inputs.** Use [phenoradar_prep](https://github.com/mkrg01/phenoradar_prep)
   to turn archived RNA-seq reads into expression profiles and protein
   alignments, or supply [your own files](input-format.md). In the
   [metadata](input-format.md#metadata-and-training-subsets), record known
   trait states as `0` or `1` and leave unknown states blank.
2. **Train and evaluate a model.** [Configure a run](quickstart.md#use-your-own-data)
   for expression or amino acids. By default, PhenoRadar gives more weight
   to differences that recur across phylogenetic groups. It holds out each
   group in turn to test how well the model predicts known states.
3. **Investigate predictions.** The final model scores unlabeled samples
   automatically. [Check which orthogroups or sites contributed](prediction.md#interpret-predictions)
   and how the prediction changes when a training group is left out.
   If you ran both modes, [compare their predictions](combine.md).

## Find a guide

| Task | Guide |
|---|---|
| Supply metadata, TPM or aligned FASTA | [Input formats](input-format.md) and [phenoradar_prep imports](input-format.md#read-a-phenoradar_prep-analysis) |
| Define training groups, holdouts and learning curves | [Training and model selection](configuration.md) |
| Check a fit, export a table or resume a run | [Results and saved runs](outputs.md) |
| Apply a saved model to new samples | [Prediction inputs](prediction.md#score-a-new-dataset) |
| Distinguish feature weights, importance and individual contributions | [Interpreting features](outputs.md#feature-weights-importance-and-contributions) |
| Compare and combine two matched full runs | [Combined predictions](combine.md) |
| Adjust labels and colors or redraw a figure | [Figures and group profiles](figures.md) |
| Test functional annotations and cell types | [Enrichment](enrichment.md) |
| Infer ancestral states and plot a species tree | [Phylogeny](phylogeny.md) |
| Map sites to reference structures and draw them with PyMOL | [Protein structures](structures.md) |
| Describe the analysis in a manuscript | [Statistical methods](methods.md) |
| Choose solvers or manage memory and disk caches | [Implementation notes](implementation.md) |

[Project overview](../README.md)
