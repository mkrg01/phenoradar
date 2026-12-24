# How PhenoRadar fits and evaluates models

## Training, validation, and refitting

Each outer fold holds out whole groups of labeled samples. For example, if
the groups are phylogenetic blocks, the fold tests predictions on a block
whose members were absent from training. A study can vary the training
groups or their members while keeping the same validation samples.

When model selection is enabled, grouped inner cross-validation compares
candidate settings within each outer training set. Each inner fit learns its
own preprocessing. The selected model is then fit on the outer training set
with preprocessing fitted again. Each eligible sample contributes one
out-of-fold prediction to the pooled evaluation.

Expression grid searches can reuse fitted models within a single condition.
With a fixed training group count, outer folds can share selection and fitting
when their sampled rows, labels and groups match. Inner folds can share a
glmnet path when the ordered training rows, features, transformed values,
labels, weights and solver settings match. Each fold scores its own held-out
samples. In `runtime/tables/timing.tsv`, `training_reuse` and
`inner_training_reuse` identify outer and inner reuse. The latter is included
in `candidate_score`. The `validation_preprocessing` stage measures the time
to transform the outer validation samples.

A full run repeats selection and fitting on the eligible labeled pool with
the same sampling settings. The resulting model scores the reserved test
set and the unlabeled samples after fitting. The base random seed for
splitting, sampling, and fitting is 42.

## Expression preprocessing

For `log1p`, the transform is `log(1 + TPM/q)`. If `q` is automatic, each
training split takes the median of `1,000,000 / number of recorded OGs` across
its samples. The denominator includes explicitly recorded zeros and is
computed before filtering. This setting is intended for complete OG-level
TPM tables with abundances rescaled to sum to one million per sample.

The prevalence filter counts nonzero TPMs. With `split_group_equal`, it
averages the fractions calculated in each training group. For a trait-specific
fraction, only groups containing that state enter its average.
`any_trait` keeps an OG when either state passes. Before `log1p`, PhenoRadar
can skip OGs whose positive TPM counts already rule them out. It applies
the original nonzero threshold to the transformed values of the remaining OGs.
With automatic pseudocounts, folds can share a mask of positive TPM values.
Each fold uses only its training rows to decide which OGs pass.

Optional feature ranking follows prevalence filtering. The within-group method
uses signed contrasts averaged across comparable groups with stabilized
standard errors. The unpaired method uses the difference between trait means
with Welch-type standard errors. Variance ranking uses only the expression
values. A directional filter uses the sign of the training contrast to choose
eligible OGs. Model coefficients are estimated separately.

For retained OGs, standard scaling uses the training mean and standard
deviation. If clipping is enabled, transformed values are clipped to the
observed training range before scaling. Prediction uses the corresponding
training scale, filters, bounds, and intercept.

## Fitting and probabilities

PhenoRadar fits elastic-net logistic regression with glmnet and an unpenalized
intercept. The configured preprocessing supplies the scale used in fitting.
`alpha` is the L₁ fraction of the penalty. When
`split_group_trait_state_equal` weighting is enabled, each observed combination
of training group and trait state has equal total weight.

A probability refers to state 1. When several models are retained, PhenoRadar
averages their probabilities after the logistic transform. The hard call uses
the fixed threshold 0.5. Fold models may also score test or inference samples
for sensitivity plots. Their spread shows sensitivity to the training partition.

## Information coverage

Neutral expression models fit scaling on observed training values.
An unobserved feature receives its training mean on the transformed scale, so
its standardized contribution is zero. Expression coverage is the fraction of
the model's absolute coefficient weight supported by observed input. A model
with only an intercept has zero coverage. See [sequence coverage](amino-acid.md#information-coverage)
for amino-acid and combined models.

Coverage is averaged across ensemble members. An optional gate withholds
calls below the configured coverage threshold. The saved probability and
fixed-threshold call remain available. Report the fraction of accepted samples
alongside any metrics calculated on accepted calls.

## Attribution and reproducibility

A feature's signed contribution is its model input times its fitted
coefficient. The contributions plus the intercept give the log odds for
state 1. For ensembles, plots can show mean contributions alongside member
probabilities. For feature rankings, PhenoRadar divides the absolute value
of each coefficient by the sum of absolute feature coefficients in that
model. CV summaries average within folds and then across folds, counting an
omitted feature as zero in the corresponding model.

The [run records](output-artifacts.md#run-records) give the settings, input
hashes, and samples used in training and evaluation.
