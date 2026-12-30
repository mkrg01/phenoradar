# Combining expression and amino-acid predictions

Pair two `full_run` directories for the same samples and trait. Use the
same split plan and training subset.

## Try the bundled example

Start with `pr` and `runs/amino_acid` from the
[quickstart](quickstart.md#fit-the-bundled-examples). The companion
[expression example](../examples/paired_expression.yml) uses the same
six samples and three blocks. The main expression example uses different IDs.

```sh
"$pr" run -c examples/paired_expression.yml --out runs/paired_expression
"$pr" combine runs/paired_expression runs/amino_acid --out runs/combined
"$pr" inspect runs/combined --summary --verify
"$pr" inspect runs/combined --table cv/condition_metrics
"$pr" inspect runs/combined --table cv/logit_components
```

Look for three pooled rows, each with six validation observations.
This example has no prediction targets, so only CV metrics are available.

## Choose conditions

With one condition per source, `combine` uses that pair automatically.
The training defaults pair Weighted Ridge with Weighted LASSO, each with
its own selected λ. Existing runs keep the models they were trained with.

If a source contains multiple conditions, add `-c pair.yml` to `combine`
and select one exact name per source. See the [example YAML](../examples/combine.yml).
Without a `figures` section the display settings come from the expression run.

```yaml
expression_condition: Weighted Ridge
amino_acid_condition: Weighted LASSO
```

The command verifies the source indexes and the files it reads. It checks
the sample, trait and split column names, active sample IDs, groups, labels,
training and validation counts, fold IDs and group assignments. It pairs
validation predictions by fold and sample, including repeated observations
in explicit plans. Learning-curve studies are unsupported.

## Reading the comparison

- `Expression`, `Amino acid` and `Combined` use the same observations.
  Check `cv/condition_metrics` for macro and pooled performance. With
  paired labeled targets, see `model/metrics_final` for separate holdout
  and external test results.
- `prediction/target_pairing` lists paired and single-source targets.
  Only paired IDs enter predictions and metrics. Different labels or pools
  for the same ID stop the comparison. Runs without targets still support CV.
- `cv/logit_components` and `prediction/logit_components` give both original
  logits, their half-weight terms including intercepts, the combined logit
  and probability, and whether the source calls disagree at 0.5.
- `prediction/prediction_robustness` uses matched block omissions. A partial
  or unavailable result leaves the stability call blank.
- `model/feature_importance_by_mode` retains each source's final OG ranks,
  importance and definition. Interpret each ranking within its own model.
- Open `figures/index.html` and filter by condition, or redraw the
  [figures](figures.md) with `plot`.

The [pooling rule](methods.md#combining-predictions) uses saved logits.
There is no refit, in-sample loss estimate or combined model file. Keep
both original runs for model reuse and for OG or site-level interpretation.
