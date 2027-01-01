# Statistical methods

The [training templates](configuration.md#defaults-by-mode) define the
defaults used here. To report your analysis, use the saved settings and
selection tables with the [reporting checklist](#reporting-checklist).

## Samples and training weights

Each training sample $i$ has a binary label $y_i$, a block $b_i$ and an input
profile. Separate runs can be separate samples. Put all runs of one species
in the same block to prevent leakage across validation folds. Blocks
enter the split, loss and feature weights. The classifier does not use
branch lengths. [Ancestral reconstruction](phylogeny.md) is a separate step.

Apply exclusion flags before splitting. A condition can further restrict
training to samples with a nonmissing `training_subset_col` value.
For example, Pair one uses representatives already marked in the metadata.
This restriction applies to both sides of inner cross-validation (CV).
Outer validation uses all labeled samples in the held-out groups after
exclusions. A training set needs both labels and eligible samples in every
requested training group. Single-state blocks are allowed.

Let $n_{by}$ be the number of eligible training samples in block $b$ and
state $y$. Each observed block–state combination contributes unit mass.

$$
w_i = \frac{1}{n_{b_i y_i}}, \qquad W = \sum_i w_i .
$$

Thus a block with both states contributes twice the mass of a single-state
block. These observation weights enter the loss even with
`feature_weighting: none`. Feature weights act on predictors separately.

## Cross-block feature weights

The default models give more weight to expression differences or
residue shifts that recur in the same direction across blocks. For
example, an orthogroup (OG) can receive a high weight if its expression
is consistently **lower** in species with the trait. The fitted model
determines the [direction and size of each contribution](prediction.md#interpret-predictions).

For feature $j$ in block $b$, let $d_{bj}$ be the state-1 mean minus the
state-0 mean. Use transformed expression for an OG and a vector of residue
frequencies for a site. Average observations equally within each cell.
Only blocks with observations in both states contribute a contrast.
For $m$ such blocks, $m\ge 2$, use the positive part of the average
inner product over distinct pairs.

$$
u_j = \max\left(0,\frac{2}{m(m-1)}
\sum_{b\lt c} d_{bj}^{\top}d_{cj}\right).
$$

Let $\bar{d}_j$ be the mean of the $m$ contrasts. Before truncation,
the pair average equals

$$
\lVert\bar{d}_j\rVert_2^2 -
\frac{\sum_b\lVert d_{bj}-\bar{d}_j\rVert_2^2}{m(m-1)}.
$$

A large contrast in one block alone cannot give a positive pair average.
Two scalar contrasts of 0.5 give a weight of 0.25. Opposite contrasts
of 0.5 and −0.5 give zero. Weights measure concordance across blocks,
with the following conventions when replication is limited.

Count paired blocks **after** training subsetting and **before** site
masking, separately in every fit. A paired block contains both states.

| Paired training blocks | Contrasts observed for this feature | Weight |
|---|---|---|
| Two or more | Two or more | Positive part of the pair average |
| Two or more | Zero or one | Zero |
| One | One | $\lVert d_{1j}\rVert_2^2$ |
| One | Zero | Zero |
| None | None | Cross weighting requires a paired block |

With just one paired block, the squared contrast measures magnitude
alone. It cannot establish replication. If training includes multiple
paired blocks, missing calls at a site never trigger this rule.
Expression treats absent entries as zero, so all paired blocks
contribute to each retained OG.

The amino-acid calculation ignores contrast components smaller than
$10^{-13}$ in absolute value and sets scores below $10^{-14}$ to zero.

## Expression predictors

Sum duplicate sample–OG TPM entries to obtain $t_{ij}$ on the supplied
TPM scale. In `orthogroups/expression/tpm.tsv.zst`,
[phenoradar_prep](input-format.md#read-a-phenoradar_prep-analysis) rescales
TPMs over OG-mapped targets to sum to one million per sample.
Absent entries enter the regression as zero. For the automatic pseudocount, count the
distinct recorded OGs $m_i$ before filtering, including explicit zeros
and excluding absent entries. Use the training median, averaging the
middle two values for an even sample count. Set `preprocess.pseudocount`
to a fixed positive $q$ to override `auto`.

$$
q=\mathrm{median}_{i\in\mathrm{train}}\left(\frac{10^6}{m_i}\right),
\qquad a_{ij}=\ln(1+t_{ij}/q).
$$

For each state, calculate the fraction with $t_{ij}\gt 0$ in each block
containing that state and average those fractions equally over blocks.
Retain OGs reaching the threshold (default 0.8) in at least one state.
Compute $u_j$ on $a_{ij}$ or set $u_j=1$ for `none`. Form
$v_{ij}=\sqrt{u_j}a_{ij}$ and normalize each sample independently.

$$
x_i=\frac{v_i}{\lVert v_i\rVert_2}.
$$

A zero row stays zero. Enable `preprocess.clip_to_training_range`
(default off) to clamp held-out or target values to each OG's training
range before scaling and normalization. The saved model retains this
setting.

## Amino-acid predictors

At each alignment site $s$, sum copy weights by canonical residue and
divide by the total weight of callable copies in that sample. The default
weight is the copy's original TPM, before OG-level rescaling.
`aa_frequency` uses one per copy.
Gaps, stops and unknowns have no mass. A zero denominator means missing.
Retain sites observed in at least 80% of training samples with at least two
observed residue states by default.

Let $K_s$ contain training-supported residues. Let $\mu_s$ be the unweighted
mean frequency vector among observed training samples. For a sample with
frequency vector $f_{is}$, retain its supported mass $h_{is}$.

$$
h_{is}=\sum_{r\in K_s} f_{isr},\qquad
c_{is}=f_{is,K_s}-h_{is}\mu_s .
$$

Missing calls and calls with only novel residues contribute zero.
Partly supported calls keep their original supported mass. For
`site_cross`, compute $u_s$ from observed frequency contrasts at the site.
For `none`, set $u_s=1$ at every retained site. In both cases, compute
one root mean square (RMS) norm for the entire training design.

$$
R^2=\frac{1}{W}\sum_i w_i\sum_s u_s\lVert c_{is}\rVert_2^2,
\qquad x_{is}=\frac{\sqrt{u_s}}{R}c_{is}.
$$

Use divisor 1 when $R=0$. Apply the training means, support and scales
to every held-out sample. This keeps the sample-weighted mean squared
row norm at one for a nonzero training design. Tune λ separately for
each design because site weights change the relative contributions
of the columns.

## Logistic regression and regularization

Let $\eta_i=\beta_0+x_i^{\top}\beta$ and
$p_i=(1+\exp(-\eta_i))^{-1}$. Minimize the **summed** weighted logistic
loss plus an Elastic Net penalty. The intercept is unpenalized.

$$
\sum_i w_i\left[\ln(1+\exp(\eta_i))-y_i\eta_i\right]
+\lambda\left[\alpha\lVert\beta\rVert_1+
\frac{1-\alpha}{2}\lVert\beta\rVert_2^2\right].
$$

Both modes scale predictors by the square root of the feature weight,
then apply the mode-specific normalization above. The penalty
acts on individual slopes, including the separate residue coefficients
at a site. Internally the sparse solvers divide both terms by $W$.
With an absolute λ, the penalty relative to the mean loss is $\lambda/W$.
The fitted probabilities reflect the block–state weights. Calibration
to a population with a different trait prevalence requires separate evidence.

- $\alpha=0$ uses Ridge Newton steps in sample or feature space.
- $0\lt\alpha\lt 1$ uses working-set dual Newton with proximal Newton fallback.
- $\alpha=1$ uses working-set proximal Newton with coordinate descent.

Let $P$ and $D$ denote the primal and dual objectives per unit of training
weight. All three solvers require $P-D\leq\min(10^{-11},10^{-8}P)$ by
default. Ridge also checks the gradient against a residual-dependent
tolerance. For $\alpha\gt 0$, the maximum KKT residual per unit of weight
must be at most $10^{-9}$. In the [fit tables](outputs.md#solver-diagnostics-in-both-modes),
`objective` is $WP$ and `dual_gap` is $P-D$ after clipping negative
roundoff to zero. See [solver settings](implementation.md).
These bounds control optimization error in the objective. With redundant
predictors, LASSO can have multiple optimal coefficient vectors giving the
same training logits. Inspect stability across folds before interpreting
individual features.

For $\alpha\gt 0$, a ratio $r$ in $(0,1]$ can replace the absolute λ.
At the intercept-only fit define $\bar{y}_w=\sum_i w_i y_i/W$ and
$g=\sum_i w_i x_i(y_i-\bar{y}_w)$. With unrestricted slopes,

$$
\lambda_{\max}=\frac{\lVert g\rVert_\infty}{\alpha},\qquad
\lambda=r\lambda_{\max}.
$$

For nonnegative slopes use $\max(0,\max_j g_j)$ in the numerator.
For nonpositive slopes use $\max(0,\max_j(-g_j))$. Recompute the maximum
for each training set. A zero maximum or a grid including Ridge requires
absolute λ.

## Grouped model selection

1. Define outer folds by block. The templates leave out one block at a time.
   Each condition uses the same outer validation samples.
2. Within each outer training set, evaluate the candidates on common inner
   splits. Recompute filters, transforms, sample weights and feature weights
   from the training portion of each split. Score its validation rows
   without training weights. A fixed parameter pair skips inner selection.
3. Select one pair per condition and refit on the outer training rows.
   Score untouched outer validation rows. Feature reports describe refits.
4. For the saved model, repeat selection using all eligible training groups.
   With an explicit plan or fixed holdout, use the union of training IDs.
   Groups listed only for validation remain held out.

The templates fix $\alpha=0$ for expression (Weighted Ridge) and
$\alpha=1$ for amino acids (Weighted LASSO). Both evaluate the same fixed
grid of absolute penalties $\lambda_k=10^{3-k/3}$ for $k=0,\ldots,30$.
Each α in an optional Elastic Net grid has its own search. A
[boundary warning](configuration.md#lambda-search) identifies a selected
endpoint without changing the chosen model.

With `lambda_search: auto`, each α can expand its grid independently.
A ratio grid with multiple values includes 1 in this mode. Expansion
uses the best mean score even when the final rule is `one_se`.
For absolute λ and $\alpha\gt 0$, if every candidate has only an intercept
in every inner fold, extend the grid downward. Such candidates all
represent the same model within a fold. Otherwise extend only at a
unique endpoint optimum, in the direction of that endpoint. Each step
adds one decade at the configured log spacing (three intervals per
decade for explicit lists). Stop at an interior optimum,
any other tie, ratio 1, a numerical limit or three extensions by default.

For $K$ inner validation sets $V_k$, the default rule minimizes

$$
\frac{1}{K}\sum_{k=1}^K\frac{1}{|V_k|}
\sum_{i\in V_k}\left[\ln(1+\exp(\eta_{ik}))-y_i\eta_{ik}\right],
$$

where $\eta_{ik}$ is the logit from the model trained without fold $k$.
Each fold contributes equally, even when its sample count differs.
Alternatives maximize balanced accuracy or Matthews correlation coefficient
(MCC). Use only folds where the metric is defined. If none qualify, selection
stops. Exact ties retain the first candidate in the configured order.
The `one_se` rule takes the largest λ (or ratio) within
one standard error of the best mean, using the sample SD of its fold scores
divided by the square root of their count. At least two scores are needed.
Across α values, the largest λ need not select the fewest features.
If there are too few groups to form the inner splits, predeclare
[fallback values](configuration.md#grouped-model-selection) for tuned
parameters or the analysis stops.

## Evaluation and sensitivity

Call state 1 when $p_i\ge 0.5$. Calculate log loss, Brier score and accuracy
as row means. Balanced accuracy averages sensitivity and specificity.
ROC AUC ranks logits and awards half credit to ties, including differences
within $16\epsilon\max(1,|\eta_i|,|\eta_j|)$ for double precision machine
epsilon $\epsilon$. Average precision sums precision times the increase
in recall at each distinct score, grouping logits within the same
tolerance of the highest logit in each group.
A fold with only one observed state has undefined
balanced accuracy, MCC, ROC AUC and average precision. A constant call
with both states present has MCC zero.

Macro metrics give equal weight to each scorable outer fold. Pooled
metrics combine all validation rows. Repeated splits can include a sample
more than once. Use held-out metrics to estimate generalization. Final
training scores describe in-sample fit.

For external test and discovery samples, the default final fit removes
each training block in turn, recomputes preprocessing and refits with the
selected α and absolute λ or ratio. For a fixed ratio, recompute
$\lambda_{\max}$ after each omission. A robust call requires a complete set
of refits and all probabilities, including the full fit, strictly on the
same side of 0.5. This [sensitivity analysis](prediction.md#sensitivity-to-individual-training-blocks)
leaves the call unchanged and provides no confidence interval.

## Combining predictions

For each held-out observation, use the separately fitted expression and
amino-acid logits from the same outer split, including the intercepts.
The [paired comparison](combine.md) fixes both weights at one half.

$$
\eta_i = (\eta_{i,E} + \eta_{i,A})/2,\qquad
p_i = (1 + \exp(-\eta_i))^{-1}.
$$

This gives the geometric mean of the two predicted odds. Compute it on
the logit scale to retain information when probabilities round to zero or
one. Use both final fits for prediction targets. For block sensitivity,
combine the two refits omitting the same block before computing ranges.

The procedure estimates no mixing parameter. Equal weights can still
give a model with larger absolute logits more influence on the call.
Compare probability scores as well as classification errors. Preselect
the source conditions and pooling rule before assessing an independent
test set.

## Importance and enrichment

Feature importance measures how much an OG or site's contribution to
the predicted log odds varies across training samples. It is computed
after fitting. See [the output tables](outputs.md#feature-weights-importance-and-contributions)
to compare these rankings with the weights used during training.

For a unit $j$, let $S_j$ be its set of predictor columns. Sum their
contributions to the logit, $L_{ij}=\sum_{k\in S_j}x_{ik}\beta_k$.
Use the weighted population standard deviation on the training samples.

$$
\bar{L}_j=\frac{\sum_i w_i L_{ij}}{W},\qquad
I_j=\sqrt{\frac{\sum_i w_i(L_{ij}-\bar{L}_j)^2}{W}}.
$$

For an expression OG this is $|\beta_j|$ times the weighted SD of its
transformed predictor. For an amino-acid site, combine residue terms.
For an amino-acid OG, combine all its sites **before** taking the SD,
allowing cancellation. Divide by the sum of importances within each
model and ranking. A zero sum yields all zero shares.
For stability, rank positive importances in descending order within a
fit, assigning the average rank to exact ties. A zero has no statistical rank.

For [enrichment](enrichment.md), use eligible retained expression OGs or
amino-acid sites, including zero scores. Sites inherit their OG annotations.
For a term membership or within-OG cell-type share $a_j$, the statistic
is $T=\sum_j I_j a_j/\sum_j I_j$. The null expectation is the unweighted
mean of $a_j$ over the same units. Report $T$ divided by this mean as
the enrichment ratio. Skip tests with zero total importance. Permute
importance over eligible units within the collection, using the same draw
for every term. Of $B$ permutations, let $E$ count those with
$T_{\mathrm{perm}}\ge T_{\mathrm{obs}}$, including numerical ties.
The upper-tail p-value is $(1+E)/(1+B)$. Scores up to
$10^{-12}T_{\mathrm{obs}}$ below the observed value count as ties.
By default, $B$ is 199,999 per outer fold and 999,999 for the final fit.

Functional terms also allow an upper-tail hypergeometric test on counts
of positive-importance units. Apply Benjamini–Hochberg adjustment within
each functional collection and Holm adjustment across cell types.
Corrections are separate for each fit, condition and coefficient group.
The selected GO aspects form one family.

Site permutations account for the number of eligible sites per OG but
break within-OG correlations. Interpret their p-values as exploratory.

## Reporting checklist

- Record the build, input versions, sample and block counts, exclusions,
  representative rule and training subsets. Keep the [run metadata and
  split manifests](outputs.md).
- Report the mode, aggregation, filters, transformations, weighting,
  α and λ grids, scale, extensions, selection rule and fallback values.
  Distinguish the saved model's parameters from outer-fold selections.
- State which samples were held out, which metrics were averaged and how
  many folds contributed. For enrichment give the unit, background,
  annotation release, test, permutations, seed and correction.

Implementation references include [expression](../src/features.rs),
[site contrasts](../src/amino/contrast.rs), [site scaling](../src/amino/design/weighting.rs),
[selection](../src/selection.rs), [grid expansion](../src/selection/search.rs),
[metrics](../src/metrics.rs), [robustness](../src/robustness.rs),
[expression importance](../src/importance.rs), [amino-acid importance](../src/amino/design/importance.rs),
[random-set permutations](../src/enrichment/permutation.rs)
and [multiple testing](../src/enrichment/stats.rs).

[All guides](guide.md)
