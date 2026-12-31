# Solvers, caching and resource use

See [statistical methods](methods.md) for the model definitions.

Both modes use the same penalized loss and acceptance checks for a given α.
Screening, cached products, working-set sizes and the accuracy of intermediate
linear solves change the cost of finding a solution. No working-set size
limits the number of features in the fitted model. Floating-point differences
can affect near ties, particularly with redundant LASSO predictors.

## CPU support

On Linux x86-64, keep the bundled `phenoradar-avx2` next to `phenoradar`.
Always start `phenoradar`. Expression commands automatically use the
matching optimized binary on CPUs with AVX2 and POPCNT. Other CPUs,
missing or mismatched binaries, and amino-acid commands use the portable
implementation. To build the pair on Linux x86-64, run
`tools/build-linux-x86_64.sh` with the GNU Rust target installed.
For Linux hosts with an older glibc, build the pair with
`RUSTFLAGS="-C target-feature=+crt-static" tools/build-linux-x86_64.sh`.
Standard Cargo builds remain standalone.

## Elastic Net solver in both modes

For 0 < α < 1, Elastic Net defaults to `dual_newton` in `run` and `fit`.
Set `elastic_net: prox_newton` under `sparse_solver` to reproduce the
previous solver choice.

```yaml
sparse_solver:
  elastic_net: dual_newton  # dual_newton (default) or prox_newton
  thresh: 1e-11
  relative_thresh: 1e-8
  maxit: 2000000
```

- `prox_newton` solves Newton subproblems by coordinate descent on a
  working set. Every five sweeps, Elastic Net can refine the active
  slopes with up to 32 conjugate gradient (CG) steps. Expression LASSO
  tries the same correction every ten sweeps through sweep 90. A step
  must preserve the active signs or reach zero and reduce the quadratic.
- `dual_newton` solves the logistic dual on each working set by
  semismooth Newton. Projected CG keeps the intercept free and tightens
  its relative tolerance from 0.05 to 1e-6 after six Newton steps.
  Large matrix products share the configured threads across features
  and samples. During amino-acid tuning with at least 8,192 working
  columns and up to 65,535 samples, the solver samples five entries
  per column. If at least half the rows match their median, the solver
  stores that value and the differences from it. CG combines projection
  and accumulation in blocks of 512 columns, reduced in a fixed order.
  Roundoff can differ from dense products. The solver checks stationarity
  on the original columns.
  With at least 256 active expression features, CG uses a rank-32
  preconditioner based on the largest weighted centered column norms.
  Within a working set, Newton steps with identical active columns reuse
  the factor and project it onto the current intercept constraint.
  CG still multiplies by the full active Hessian. If preconditioning
  fails, it retries without the factor. Amino-acid CG skips this step.
  If the dual solve stalls or fails its numerical checks, proximal
  Newton resumes from the last valid coefficients for the rest of that λ.
  The next λ can use the dual solver again.

The choice applies to both tuning and refitting. LASSO always uses
proximal Newton. Ridge has its own setting below. In fitted model tables,
`solver` records `dual_newton` or `dual_newton_fallback` for the dual
option. Both modes label proximal Newton fits `prox_newton`.

Each tuning path starts at the largest λ and warm-starts smaller values
at fixed α. When an expression Elastic Net fit has nonzero slopes, dual
Newton scales the initial dual vector by λ_new/λ_old at the next smaller
λ in that path. This preserves the initial slopes as both penalties decrease.
During Elastic Net selection the initial batch of new features
is capped at the larger of ⌈n(1−α)/α⌉ and twice the previous support size,
clamped to 32–8192. Here n counts training samples. The working set
can grow beyond this batch. LASSO partial coordinate sweeps visit only
active slopes in column order. Every full sweep reconsiders the working
set. Outer and final fits start fresh.
The global check covers all features, including those outside the working set.
For LASSO and Elastic Net, let $P$ and $D$ be the primal and dual objectives
per unit of training weight. The maximum KKT residual must be at most 1e-9
on this scale. The duality gap $P-D$ must satisfy both limits below.

- `thresh` (default 1e-11) sets an absolute upper bound on the gap.
- `relative_thresh` (default 1e-8) sets an upper bound as a fraction of $P$.

Both settings must be finite and positive. With the defaults, the relative
limit is tighter when $P \lt 10^{-3}$. At $P=10^{-6}$ the gap must be at most
$10^{-14}$. This bound applies to the objective value. Individual coefficients
and probabilities can still vary, especially with weak regularization.

The `sweeps` counter combines coordinate sweeps and dual Newton steps.
Both share one `sparse_solver.maxit` budget (default 2,000,000 per path).
Exhaustion is an error, including during fallback. Inner CG steps do
not count toward this limit. Correlated features can exchange coefficient mass
with little change in predictions, especially near pure LASSO.

Identical training groups, membership and weights share preprocessing. A sample-space
solve reuses its Gram matrix across penalties. Ridge computes one triangle
of the Gram matrix. Cholesky uses the lower Hessian triangle and CG
applies the Hessian without materializing it. Expression CG reads four
Gram columns together and accumulates them in column order.
Identical inner fits can serve
multiple outer folds. Each inner score uses its own validation groups.
Expression candidates share the transformed validation matrix. During
Ridge tuning with a sample Gram matrix, up to four λ values share one
pass through the expression matrix to recover slopes. Each λ keeps
its own fit and validation score. On the same training data, LASSO and Elastic Net also share the intercept-only
gradient and weighted column norms. Each path keeps its own working set,
screening bounds and convergence checks. It reuses the current gradient
to prepare the next λ and predicts directly from nonzero slopes. The
reporting threshold never affects predictions.

## Ridge solver in both modes

Use this top-level setting for `run` and `fit`.

```yaml
ridge_solver:
  method: auto  # auto, cholesky, projected_cg
```

For each training set, `auto` uses Cholesky below 256 eligible training
samples and projected conjugate gradients (CG) from 256 onward for Gram
Newton steps. Validation rows do not count. The cutoff is a performance
choice. Use `cholesky` if CG is slower on your data. Expression fits with
fewer columns than rows keep the smaller feature-space Cholesky solve
unless `projected_cg` explicitly requests a sample Gram matrix.

CG leaves the intercept unpenalized. Ridge reuses the verified matrix
product for the line search and the converged product at the next λ
within the same training path. During model selection in both
modes, inexact Newton steps tighten the CG tolerance as the projected
residual decreases. Outer fits, final fits and explicit reporting grids
retain the fixed relative CG tolerance of 1e-10. A step that fails its residual check
or reaches 64 iterations without convergence falls back to Cholesky.

Every Ridge fit, including a QR retry, must pass both checks below.

- With $r_i=w_i(y_i-p_i)$, the maximum absolute gradient of the summed
  objective, including the intercept, must be below $10^{-11}\sum_i |r_i|$
  clamped to $[10^{-17},10^{-10}]$. Gram-based selection and packed fits
  use an upper bound. Expression refits check the gradient directly.
- Per unit of training weight, the duality gap must satisfy
  $P-D\leq\min(10^{-11},10^{-8}P)$. These limits are fixed for Ridge.
  The solver balances the positive and negative residual masses to
  respect the free intercept. Given this dual vector $u$, a cached Gram
  matrix $K=XX^\top$ supplies $\lVert X^\top u\rVert_2^2=u^\top K u$ without
  scanning the features again.

Gram solves allow up to 50 Newton steps per attempt. The gradient
tolerance depends only on the current residuals.

In fitted model tables, `solver` reports `gram` for direct Gram solves,
`gram_projected_cg` for CG and `gram_mixed` when both contributed steps.
`primal` and `qr` identify feature-space and QR solves.

## Amino-acid solver paths

`lambda_scale: absolute` is the default. When every α is positive,
`lambda_scale: ratio` interprets each `lambda` in (0, 1] as a fraction of
the smallest λ at which all slopes are zero. Compute this λ_max from
the intercept-only training fit. For a given training set, weighting and
sign constraint, Elastic Net and LASSO ratio grids share the initial
gradient scan and starting candidates. At ratio 1 the amino-acid solver
uses that scan to check the intercept-only fit. It rescans if the KKT
or duality gap check is inconclusive. With unrestricted signs λ_max
is the largest absolute summed-loss gradient divided by α.
If λ_max is zero, use an absolute λ. The models table
records the actual λ and, for ratios, both `lambda_max` and `lambda_ratio`.

In both modes, LASSO uses Gap Safe screening within each working set.
LASSO and Elastic Net check global KKT conditions and the duality gap.
Both modes skip gradients outside the working set only when a bound
rules out any effect on these checks and on candidates for the next λ.
Each scan reconsiders previously skipped features. Amino acid fits
share a bound across residues at a site and process up to four sites
together. With at least 512 training samples, a gradient scan can sum
one residue by subtracting exceptions from the total. For `site_cross`,
the training mean identifies a candidate. Both weighting modes require
that residue alone in at least 80% of all training rows. Mixed and
missing calls count as exceptions.

Amino acid LASSO, with or without site weighting, uses the tighter of
two bounds. One uses weighted Cauchy–Schwarz. The other uses the range
of residue frequencies and a weighted median of the ratios of current
to previous residuals. The weights are the absolute previous residuals.
As candidates accumulate, the solver can raise the screening threshold
to the weakest retained candidate for the next λ, capped at the current
penalty. These optimizations require no configuration.

The configured threads share work on large working sets and can fit up
to three independent α paths concurrently. Expression selection gives
priority to parallel training splits. Amino-acid selection shares the same
thread pool across independent inner folds. With eight threads, it runs
up to two folds for fewer than 64 eligible samples, four for 64–255 and
one for 256 or more. Fewer threads or wider alignments can lower these
limits. The log reports the limit for each training subset. Reduce
`runtime.threads` to limit peak memory. Each path visits λ in descending order.

Ridge uses Gram Newton. Fits reuse the training and validation Gram
matrices while the training subset and feature weighting stay unchanged.
Both Gram products skip zero-weight sites. Importance tables still
include these sites.
Sparse products with a centering correction retain the contributions
of rare residues. With at least 512 training samples,
a site can also use sparse centering or express the most frequent
residue relative to the observed mass. These shortcuts depend only on
the training data and apply to all Ridge solvers. Roundoff can reorder
numerically tied importances.
For unweighted inner Ridge, at least four training sets of 512 or more
samples that each omit at most two groups can share raw products for
sites guaranteed to pass every training filter. Each fold still computes
its own residue means and accounts for missing or unseen residues.
OGs are processed in parallel, then added in a fixed order.
From 512 samples, tuning can borrow 320 MiB of free model-selection
cache to increase the partial Gram matrix budget from 160 to 480 MiB.
During λ extensions, a cached pair of training and validation Gram
matrices lets Ridge score candidates without rebuilding the residue
columns. A QR retry reconstructs those columns on demand.
Gram storage grows quadratically with the training sample count. If the solve fails, a warm fit retries
from zero before falling back to a blockwise QR solve.

## Reuse across inner folds

Inner folds with the same training groups and subset share the fit.
Each requested validation set keeps its own score. Both modes share complete
descending λ paths during tuning when the training subset, weighting, α,
λ scale, coefficient constraint and initialization match. Each condition
keeps its own candidate order for tie breaks and its own refit.
Within each search round, sparse candidates for one path batch share
a validation pass over the active OGs.
This keeps their nonzero coefficients in memory until scoring finishes.

With caching enabled, amino-acid training reuses compressed projections for each
distinct sample set across runs. Changing the filter or penalty grid
preserves this cache. Changed inputs and damaged files trigger a rebuild
of the affected groups of OGs. With `cache.enabled: false`, files live in
a temporary directory until the run ends. Allow separate disk space for raw
alignments, per-site compositions and temporary files. Memory limits such as
`input_cache_mib` do not limit disk use.

Repeated folds can reuse per-block sample counts and residue masks.
Each fold uses only its training rows to select sites and compute means
and weights. Sparse validation reads only sites used by at least one
candidate and keeps all supported residues at those sites.

For Elastic Net batches with one active inner fold at a time, amino-acid training
can expand each OG once for two folds and decode shared sites together
when block summaries are available. Each fold still selects its own sites,
centers and weights them independently, and runs its own solver.
The second design uses free space in `model_selection.cache_mib`.
If it does not fit, the folds run separately. The log reports the number
of pairs that shared decoding. Set `cache_mib: 0` to disable this cache.

`input_cache_mib` is shared by input data and block summaries across
sample sets (default 6144 MiB, 0 for disk only). The cache grows on demand
up to this limit. Inner CV takes priority.
Repeated fits can reuse per-block residue sums. For `site_cross`-only
fits, cached class contrasts also let the solver skip decoding zero-weight
sites. Only training blocks contribute to a fold's means and weights.
OGs without a summary use the regular scan. Inputs stay expanded when
possible, then compressed in RAM, then on disk.
Allow extra memory for indexing, decoding, fold matrices, solvers and reports.

`inner_scores.tsv` keeps validation scores, actual λ and diagnostics.
`selection.tsv` marks one choice per fold and condition. For ratio grids
`lambda_value` is the fraction, also used by `one_se` and any fallback.
The refit recomputes λ_max on its training set. Gram-based Ridge candidates
use the validation cross-product directly. QR fallback needs primal slopes.
Only the independent refits produce coefficients, predictions, residue
effects and importance. Use `fold_id` in `amino_acid_models.tsv` to
identify each refit. No feature report is written for inner folds.

## Model selection cache

- On the first lower extension, both modes also score the next lower
  decade if the extension limit permits. Only candidates requested by
  the search enter selection or reports. If this batch fails, the solver
  restores its checkpoints and retries just the requested candidates.
- When extending Elastic Net
  toward smaller λ, resume from the last intercept and nonzero slopes
  for the same inner training set, condition and α. Upper extensions,
  outer refits and final refits start independently. Apply `best` or
  `one_se` jointly after all α searches finish.

### Memory budget

`model_selection.cache_mib` limits extra buffers retained for model selection across all
folds. The default is 512 MiB for expression and 1536 MiB for amino acids.
Set it to 0 to disable this cache. Across extensions of the same fold,
PhenoRadar reuses Gram matrices and initial gradients. When space permits,
it also keeps the training and validation data. If the estimated size of
all expression Ridge Gram matrices exceeds the remaining cache budget,
PhenoRadar prioritizes storing their lower triangles. It restores the
symmetric matrices only for folds that need more Ridge fits.

For cross-weighted expression, folds that cannot retain their full matrices
can instead retain OG indices, training bounds and scales. Later λ rounds
rebuild only the nonzero-weight columns. These values are specific to the
same training groups and eligible samples. This uses at most one eighth
of the configured selection cache, capped at 512 KiB per fold on average.
The limit applies to the shared cache, not total process memory. For large
nested CV runs, increase `model_selection.cache_mib` if the job has memory
to spare.

This budget also covers shared raw amino-acid products on fixed and
automatic grids. Elastic Net checkpoints that do not fit in this budget
use temporary files, including when `cache_mib: 0`. They are removed
when consumed or when the training set is released. Other uncached data
are recomputed. Input caches, active fits and solver workspaces use
separate memory.

## Reuse the expression matrix

Training stores a compressed, full-precision copy of the selected
samples' raw TPMs in `.phenoradar-cache` next to the configuration.
Target scoring in `fit` and `predict` uses a separate entry for the union
of model OGs. With no target metadata, the entry also stores sample IDs
in first-seen order. Keep the cache private. These top-level options
control both training and target files.

```yaml
cache:
  enabled: true  # true or false
  directory: .phenoradar-cache
runtime:
  threads: 2
```

With two or more threads, gzip or Zstandard decoding overlaps parsing. The same
thread budget controls training and target scoring. Both `fit` and
`predict` split target rows across workers while preserving sample and
feature order. The terminal reports
`Created`, `Hit`, `Rebuilt`, `Disabled` or `Unavailable`. A cache failure
falls back to the original table. The source must remain available.

Reuse requires the same TPM path, column mapping and ordered sample IDs.
On Linux and macOS the loader checks the source device, inode, size and
modification and change timestamps. Each entry also has a format version
and SHA-256 checksum. Writers lock each entry and publish it atomically.
Delete the cache directory between runs to reclaim space.

By default, `preprocess.pseudocount: auto` estimates q separately for each
training set. To use a fixed q for every fold and the final model, set a
positive finite number in the expression config.

```yaml
preprocess:
  pseudocount: 50
```

Changing q changes the transform and may change model selection and predictions.
With fixed q, repeated fits reuse log values, per-block ranges and, for
cross weighting, within-block contrasts across folds and lambda extensions.
With `auto`, sets can share unpacked TPM columns and reuse log values only
when q matches exactly. The top-level `log_cache_mib` limits this workspace
to 256 MiB by default. Set it to 0 to disable reuse. Columns that do not
fit are computed on demand.

Expression prevalence counts are calculated in parallel over OG tiles.
Adjacent weighting batches with identical sample eligibility share these
counts. Filtering, clipping limits, OG weights and normalization remain specific
to each training set.

The matrix stores a bit per sample for positive TPM, the corresponding
double-precision values and the indices of explicit zeros. Group prevalence
uses bit counts. Filters, OG weights and scalers are fitted on training
rows for each distinct fit. Changing labels or model settings does not
invalidate a raw matrix with the same samples.

Block robustness runs up to four expression refits at once. Concurrency
depends on the thread count and an upper bound on the number of OGs that
can pass the prevalence filter after omitting one block. Results are
written in block order, including ties between omitted blocks.

Expression enrichment visits drawn OGs in order when fewer than one in
six has positive importance. Otherwise it scores 16 permutations together.
Both paths preserve the seeded draws and the order of sums for each term.

Run `cargo test --release --locked` for the synthetic reference, solver
and partition checks.

[All guides](guide.md)
