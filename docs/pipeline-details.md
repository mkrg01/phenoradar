# How PhenoRadar fits and evaluates models

## Training, validation, and refitting

PhenoRadar separates eligible labeled samples, reserved labeled test samples,
and unclassified samples before training. Each outer fold holds out whole
groups. Training groups and their members can be subsampled while the held-out
population stays fixed.

When model selection is enabled, grouped inner cross-validation compares
candidate settings within each outer training set. Each inner fit learns its
own preprocessing. The selected model is then fit on the outer training set
with preprocessing fitted again. Each eligible sample contributes one
out-of-fold prediction to the pooled evaluation.

A full run repeats selection and fitting on the eligible labeled pool and
exports the resulting bundle. The same sampling settings apply to this refit.
The final model scores the reserved test set and unclassified samples. Their
expression or alignments can be used for prediction after fitting. Their trait
states play no part in model selection or training. The base random seed for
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
`any_trait` keeps an OG when either state passes.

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

Keep the run's `resolved_config.yml`, `run_metadata.json`, and split and training
membership tables with the input data. These record the effective settings,
input identity, and populations used to fit and evaluate the models.
[Output paths](output-artifacts.md) distinguish CV and final-model estimates.
