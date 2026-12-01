# Changelog

## Unreleased

### Breaking Changes

* restrict each new condition study to one varying configuration field;
  fixed single-value lists, inner model-selection search spaces, and generated
  group-subsample repeats remain supported

* replace scikit-learn logistic elastic net with glum's weighted binomial GLM;
  replace logistic `C` with native `alpha`, add `gradient_tol`, and remove
  `model.logistic_solver`; use defaults `alpha=0.01`, `l1_ratio=0.5`,
  `max_iter=100`, and `gradient_tol=1e-6`
* fit optional logistic warm-start paths in descending `alpha` order and prefer
  larger `alpha` under one-SE selection; regenerate previous logistic configs
  and model bundles for the new backend

### Features

* add optional, post-fit species-balanced external reference selection and
  residue-level PDB/AlphaFold mapping, with frozen resource provenance, PyMOL
  sessions and six-view PDF reports

* reuse successful phylogenetic ASR outputs across runs with identical analysis
  inputs and software; verify cached output integrity, retain source-command
  provenance, and recompute expression comparisons for each run

* allow `ranked_feature_filter.max_features: [null, 1000, 100]` to compare
  no ranked filtering with numeric feature limits in one study; a null or omitted
  limit resolves to `method: none`, including disabling directional selection
  and pair-dependent neutral preprocessing

* label condition-metric axes with the varying field name and ticks with its
  values; qualify generic names such as `method` and `enabled` with their parent

* retire model-selection trials SVGs and emit one curve per stage: `model_selection.svg`
  for `best`, or `model_selection_one_se_curve.svg` for `one_se`; show one-SE
  thresholds and eligibility only for the corresponding rule, including final refit

* omit supplementary configuration and numeric-summary text from bootstrap,
  expression, and species-evidence figures; use legends for ROC/PR statistics
  and the plotted probability-distribution encodings

* group abstention-filtered SVGs under `figures/accepted_only/` with the same
  basenames as all-species figures; separate abstained CV evidence PDFs under
  `species_evidence/abstained/` and retain their paths in the manifest
* measure figure decorations at export for consistent margins, panel spacing,
  and colorbar placement; wrap long feature labels, move legends outside data,
  and keep model-selection panels within a double-column page width
* align tree annotations independently of branch lengths, reserve a legend
  sidebar, and place phylogenetic disagreement labels in a separate callout column

* add optional nwkit ASR interpretation for unknown-species predictions in
  `full_run` and `predict`, with explicit input/unit branch lengths, disagreement
  candidate tables, annotated trees, probability comparison plots, and bundled
  observed-trait references; keep model fitting and evaluation unchanged

* build bundle prediction matrices directly in the required feature schema and
  reuse prediction inputs and member probabilities for candidate interpretation
* compute candidate contributions in bounded row blocks with deterministic
  top-feature selection, avoiding model-by-species-by-feature cubes
* reuse figure workers across run stages and record figure-category/job timings;
  write a timing trace for prediction and interpretation
* generate per-species local contribution and expression-reference PDFs from
  `predict`, with fitted-member probability tables, coverage labels, and honest
  unavailable-reference markers; preserve training reference/annotation snapshots
  in new model bundles and support original-run references for legacy bundles

* stream expression-cache normalization and duplicate aggregation without
  whole-input materialization for missing-feature handling or invalid-row
  diagnostics, preserving input validation and coordinate sums
* predict directly from a model bundle and TPM without metadata or config;
  add `--tpm-path`, optional `--metadata-path`, and `--n-jobs` overrides with
  prediction-only resolved settings, legacy config compatibility, optional
  species-subset annotations, and inference worker/native thread controls

* defer outer-CV inference for none/log1p transforms until all folds are fitted,
  build its matrix from the retained-feature union, and reuse the narrow raw
  matrix for abstention and figure data while preserving rank-transform behavior
* time shared input preparation separately from CV and expose normalization,
  validation, schema reads, expression reads, and dense matrix assembly timings
* reuse one run-scoped normalized expression cache across outer CV and final
  refit, preserving stage-local feature schemas and cleaning up on success or
  failure without caching external/inference rows for `cv_only`
* compute abstention coverage and missing-feature evidence only from features
  with positive coefficient weight, with bounded observation masks and full-input
  validation; record inference preprocessing, prediction, and abstention timings
* preprocess inner CV from shared transformed matrices and fold row indices,
  gathering training and validation matrices only for selected features while
  preserving fold-local statistics, numerical results, and candidate caches
* screen sparse features before neutral eligibility statistics, bound filtering
  workspaces in column blocks, avoid full-width row copies in supervised feature
  filters, and skip unused inner-CV diagnostic rows while preserving
  feature-selection criteria and reported counts
* reuse stronger candidate lambdas as native paths for selected logistic models
  in outer CV and final refit, preserving the exact selected lambda and fitting
  each path on that refit's own training data
* enable logistic grid-search warm starts by default, configurable with
  `model.logistic_warm_start_path`; parallelize independent fold/parameter
  paths while fitting each alpha path from strongest to weakest regularization
* add optional `split.require_both_labels_per_group` filtering before CV,
  routing single-label groups to external test and keeping them out of CV
  and final-refit training; support family-level eligibility from existing
  metadata annotations without rewriting holdout columns
* generate all-species and `_accepted_only` prediction/evaluation SVGs when
  abstention is enabled, with recomputed selective metrics and explicit messages
  for empty or single-label accepted populations; preserve publication layouts
  without added population subtitles
* add `sparse_feature_filter.scope` with `all_samples`, `any_trait`, `trait_0`,
  and `trait_1` populations; support label-independent pooled nonzero fractions
  and read legacy `within_trait` settings as the corresponding explicit scope
* add observed-only standardization and neutral missing-expression inputs for
  logistic regression, with optional zero-as-missing handling and fixed 0.8
  coefficient-weight coverage abstention; persist policies in version 3 model
  bundles and report selective decisions, missing evidence, and accepted-only
  evaluation alongside raw predictions
* add one candidate-evidence-style PDF per misclassified OOF species, with
  held-out-fold ensemble probabilities, signed local linear contributions, and
  expression references restricted to species sampled for that fold's training
* allow random-forest runs to preserve absent orthogroup coordinates as `NA`
  with `preprocess.absent_feature_fill=nan`, including model-bundle prediction
* add trait-targeted sparse filtering and direction-aware ranked filtering so
  models can retain only features with higher train-fold expression in trait 1
  (or symmetrically trait 0)
* add final-refit feature-importance, signed-coefficient, feature-filter, and
  model-selection artifacts under `model/`, plus external-test top-feature
  expression grouped by final-model confusion status
* add a top-feature `log2(TPM + 1)` small-multiple view with species points grouped by
  OOF TP, FN, TN, and FP status
* allow single-label outer-CV validation groups while keeping two-label training folds mandatory;
  emit undefined two-class fold metrics as `NA`, write split diagnostics for every fold, and add
  reproducible `stratified_group_kfold` for outer and inner CV
* add optional group-level bootstrap confidence intervals for pooled OOF metrics,
  with auditable replicate tables and an interval figure
* add monotonic stage/fold/sample-set/candidate timing traces and top-level run
  timing metadata for performance profiling

### Bug Fixes

* correct `group_label_inverse` sample weights from `1 / (N_g * N_{g,y})` to
  `1 / N_{g,y}`, giving equal total weight to each observed group-label
  combination while preserving training-subset counts and mean-one normalization;
  retraining can change results, but predictions from existing fitted bundles
  are unchanged
* omit the internal group-subsampling repeat index from config templates so
  increasing `group_subsample_repeats` works without removing internal fields
* preserve the complete pre-transform feature schema in model bundles so sample-rank predictions
  are invariant to unrelated input features

### Performance

* reuse exact sparse-feature counts across inner LOGO and group-kfold splits;
  subtract validation counts from the actual sampled source with bounded memory,
  preserving training-only feature selection and falling back for unsupported splits

* reuse row-local expression transforms across inner-CV folds and vectorize pair-aware feature
  ordering; expose inner-CV preprocessing as a dedicated timing stage
* scan and normalize outer-CV expression rows once through a temporary Parquet cache, then build
  dense matrices by integer-coordinate accumulation instead of a wide dataframe pivot
* parse orthogroup annotations only for features used in figures, reuse validated top-feature
  expression values for tree heatmaps, and share one nonzero mask across trait-level sparse counts

## [0.7.0](https://github.com/mkrg01/phenoradar/compare/v0.6.0...v0.7.0) (2026-12-01)


### Features

* add annotated amino-acid tree heatmaps ([c08bf64](https://github.com/mkrg01/phenoradar/commit/c08bf645ff552557358e9fb4d807f1f7e623a46f))
* add group and CV prediction trees to sequence modes ([b54c32f](https://github.com/mkrg01/phenoradar/commit/b54c32f31449bd645f2952085a41eb406fb4d841))
* add group-by-trait amino-acid composition summaries ([6883558](https://github.com/mkrg01/phenoradar/commit/6883558e6eeace9ba81d87b8ef781bb1a7f5d5ce))
* add group-wise OG expression figures across feature modes ([9899468](https://github.com/mkrg01/phenoradar/commit/98994682b4bbd717345482583d721f50457c09da))
* add joint expression and amino-acid LASSO ([c1841a7](https://github.com/mkrg01/phenoradar/commit/c1841a7bb853af00e208f23d131565689d89f545))
* add orthogroup amino-acid phenotype prediction ([cbf958b](https://github.com/mkrg01/phenoradar/commit/cbf958be47551a3881d0be7623b3e91ce6c76c29))
* annotate amino-acid sites with external references and structures ([ebb16e1](https://github.com/mkrg01/phenoradar/commit/ebb16e140b1317988b91f66746a99d5291a6f231))
* automate structure mapping from training alignments ([7f695f6](https://github.com/mkrg01/phenoradar/commit/7f695f6ffba46c3cfea4f9d23b593697df7d282d))
* enable phylogenetic imputation by default ([5720366](https://github.com/mkrg01/phenoradar/commit/57203669972b9978661567b13370848a60d6c2a0))
* integrate prediction context into tree heatmaps ([42796c8](https://github.com/mkrg01/phenoradar/commit/42796c82eaa1923a40aab52ecd7d43a51eae782c))
* prioritize experimental structures at selected amino acid sites ([3167293](https://github.com/mkrg01/phenoradar/commit/31672931a99d809b5d9908e258406675d712295e))
* share grouped probability plots across feature modes ([32a3814](https://github.com/mkrg01/phenoradar/commit/32a3814e124d175e1c2c022c136884ad8b2fd8e2))
* share interpretation heatmaps across prediction stages ([00dc3e7](https://github.com/mkrg01/phenoradar/commit/00dc3e7d9dd0ff75a0ede80962a568d126997faf))
* unify publication figures and retain observed amino-acid states ([1c25b71](https://github.com/mkrg01/phenoradar/commit/1c25b71b5fcbff428eaeb3e05a348976175036ee))
* visualize UniProt functional sites and deposited ligands ([d428bbb](https://github.com/mkrg01/phenoradar/commit/d428bbbcdd0e842af83c89c448233895ec9903bf))


### Bug Fixes

* align amino-acid filtering and TPM-weighted defaults ([df1be51](https://github.com/mkrg01/phenoradar/commit/df1be5153d7b90a7af043257ee545c28c2b730c4))
* align fold IDs with numeric validation groups ([85dd487](https://github.com/mkrg01/phenoradar/commit/85dd4870cca7cb35370558c5060e76995871b6d5))
* align one-SE selection and figure standard errors ([ebb615e](https://github.com/mkrg01/phenoradar/commit/ebb615ea8ec49c6681a71abe2f2b6b6f06960175))
* balance sample weights across group-label combinations ([509bcf7](https://github.com/mkrg01/phenoradar/commit/509bcf76a6e8ff473b1504d49644c3014cefeae1))
* bound compact retention bitmaps by model count ([c4f353c](https://github.com/mkrg01/phenoradar/commit/c4f353cd9d2d8635de018101b187ab24ea6d472b))
* cache phylogenetic ASR results across runs ([0d76daa](https://github.com/mkrg01/phenoradar/commit/0d76daa8a2304911f628c9e0f662deaa9ce82e15))
* clarify condition labels in study metric plots ([7e40ea2](https://github.com/mkrg01/phenoradar/commit/7e40ea2b963300ac8e760863b9f823887f85f1e1))
* clarify model-input label in site stability figures ([64e38bd](https://github.com/mkrg01/phenoradar/commit/64e38bd5aa1cd50bc9134eaed369590b7d756f21))
* complete residue composition outputs across stages ([a600c8d](https://github.com/mkrg01/phenoradar/commit/a600c8d653ecc59711e30c0ed20f5092594c3ae1))
* force protein scoring when projecting site references ([d6db1b6](https://github.com/mkrg01/phenoradar/commit/d6db1b65f3e20e488e7e27cdf840b62f740df1df))
* include training loss in amino-acid cross-validation ([9ec004d](https://github.com/mkrg01/phenoradar/commit/9ec004dd21ef2b998c339f354a925c2ad264ae2e))
* initialize empty amino-acid worker caches privately ([d436faa](https://github.com/mkrg01/phenoradar/commit/d436faa825615f3f5d0996556d533c06da998622))
* keep pre-1.0 breaking releases on 0.x ([9a95afe](https://github.com/mkrg01/phenoradar/commit/9a95afe5e5ebe721cc536cb1b1afd746b5d21872))
* preserve amino-acid site numbers in feature labels ([0d7d21d](https://github.com/mkrg01/phenoradar/commit/0d7d21d0beba35ba51c3d4ad0e02481b88fe82c3))
* preserve Newick tip order in tree heatmaps ([33afc16](https://github.com/mkrg01/phenoradar/commit/33afc16e15a64e58bbb95469982180090d53276f))
* recover verified PDB references and declutter site figures ([6e2c7f4](https://github.com/mkrg01/phenoradar/commit/6e2c7f4de8d3fa238eccbe183ae7e6013a4afea6))
* require phylo_prob &lt; 0.5 for positive candidates ([543a74c](https://github.com/mkrg01/phenoradar/commit/543a74cd6571c83323c79e21a5ee7c19f7c6f072))
* restrict condition studies to one varying parameter ([7fc04a1](https://github.com/mkrg01/phenoradar/commit/7fc04a1e689ce72c930bdeafe3cc5b9d2ebe4ad9))
* right-align filter funnel legends ([ba42bbe](https://github.com/mkrg01/phenoradar/commit/ba42bbe74bdab03b087cb3996b7a99b86acfcbbf))
* select PDB structures without requiring OrthoDB membership ([023dcf1](https://github.com/mkrg01/phenoradar/commit/023dcf17317d2189f98e8e9969338bcd5652fc26))
* separate site coordinates from orthogroup labels ([b927f0f](https://github.com/mkrg01/phenoradar/commit/b927f0fa77bed19f456647ef5eef8c2716b45b64))
* show only explicit amino-acid filtering stages ([b06d404](https://github.com/mkrg01/phenoradar/commit/b06d4043173d13bf3374c4155f2ffba288c5b87f))
* show species points in amino-acid confusion plots ([afe8b38](https://github.com/mkrg01/phenoradar/commit/afe8b381e716126e8eab23244a8febac9094afad))
* simplify single-model feature count figures ([9730022](https://github.com/mkrg01/phenoradar/commit/97300222ecc21bbabd52f3328f7433bcfb602ab8))
* simplify tree heatmap legends and boundaries ([54c9b0c](https://github.com/mkrg01/phenoradar/commit/54c9b0c65950e20bd5c5d20669b1ba89e07e8717))
* sort residue composition figures by group ID ([4c67605](https://github.com/mkrg01/phenoradar/commit/4c676056cc430017c57973619689164e34f7df52))
* split OG expression SVGs and sort groups by ID ([1199fb2](https://github.com/mkrg01/phenoradar/commit/1199fb2524f8a4c4ecf9ad21edbec901d7f9d487))
* strengthen group boundaries in tree heatmaps ([90ed57d](https://github.com/mkrg01/phenoradar/commit/90ed57dbba4d536ef227a0b35ce48eed5b5c8b22))


### Performance Improvements

* accelerate amino-acid prediction and reporting ([38f65bf](https://github.com/mkrg01/phenoradar/commit/38f65bf12a7c850365c3cbf3f688d559463d1223))
* admit three packed AA scoring workers with measured headroom ([7744816](https://github.com/mkrg01/phenoradar/commit/7744816d50db9811c84e5505ed62987de05584b2))
* allocate spare CPU slots to refit OG preparation ([3268fc6](https://github.com/mkrg01/phenoradar/commit/3268fc6e79a176251c70c20d3edd2fc6e8e94b0f))
* avoid full CSC expansion for wide packed AA fits ([3f88ceb](https://github.com/mkrg01/phenoradar/commit/3f88cebdf0d15bc886361b3f9acc140f38771c76))
* batch amino-acid validation during alignment import ([f355435](https://github.com/mkrg01/phenoradar/commit/f3554354d28aadb5af75059cb4f9e904ffd997c7))
* buffer AA matrices and bound fold aggregation ([397bf21](https://github.com/mkrg01/phenoradar/commit/397bf21c6a97b5354dfe2d209fa61c89300c423b))
* build amino acid CSC blocks directly from packed frequencies ([6207e43](https://github.com/mkrg01/phenoradar/commit/6207e4319368d43f718afe6327c2a3c6711a2393))
* build CSC blocks in workers and keep outer folds scheduled ([34a3e34](https://github.com/mkrg01/phenoradar/commit/34a3e340f4b700b2b170a1e4e31da05937027a42))
* build packed AA validation columns after fitting ([5f62eed](https://github.com/mkrg01/phenoradar/commit/5f62eedcf35bb247afb40244b56c0d0b2c6abd6d))
* combine exact AA statistics with compact reports ([83621af](https://github.com/mkrg01/phenoradar/commit/83621afcec77d2656caacf06ef79e6d55fa94d15))
* compact AA caches and stream sequence reports ([2aaba54](https://github.com/mkrg01/phenoradar/commit/2aaba5461417c46e6e512cd7bdb83bb766b1d9ef))
* compact amino-acid interpretation reports by default ([6a1e45a](https://github.com/mkrg01/phenoradar/commit/6a1e45a7be68a8b05fb08222339b3b7f0ea7d9aa))
* compact neutral expression inference and stream annotations ([ca29522](https://github.com/mkrg01/phenoradar/commit/ca29522a55c070a99bcb85b1a6be07a5aa5e5288))
* compute amino-acid refit QC from compact frequencies ([a9dc49b](https://github.com/mkrg01/phenoradar/commit/a9dc49baeccf24893d22b06f1686d67a2d3e440a))
* compute fractional AA statistics without dense temporaries ([67f37e9](https://github.com/mkrg01/phenoradar/commit/67f37e9a95f3b591ed4d6478efc904e69f137698))
* concatenate combined model blocks in CSC format ([b4335c4](https://github.com/mkrg01/phenoradar/commit/b4335c40cb0e9d9bdc18cda145e010ce879ee565))
* consolidate AA frequency inputs before worker snapshots ([40c91ca](https://github.com/mkrg01/phenoradar/commit/40c91cab0d82f198cbd671ba5364fcb83b0829d9))
* defer AA refit input initialization until task dispatch ([8090618](https://github.com/mkrg01/phenoradar/commit/80906180cc34a3e9c2ad33b93bc8425419f6f70e))
* defer frequency cache restore until OG coverage passes ([730da48](https://github.com/mkrg01/phenoradar/commit/730da4841d1e7c86dd9e95002ffb3807510dbeda))
* encode best_covered features from residue masks ([45e9bf3](https://github.com/mkrg01/phenoradar/commit/45e9bf33d2c81ad1527b93a84372e7a08dafd161))
* fit amino-acid folds from packed column blocks ([6b58e58](https://github.com/mkrg01/phenoradar/commit/6b58e584e1386f594f82ac54add2f3a14f36b95f))
* integrate completion-driven OG scheduling with compact reports ([ebddc8c](https://github.com/mkrg01/phenoradar/commit/ebddc8ccb302ab628d4cf1c92fed7ab2ff8f7b58))
* load cached alignment strings on demand in AA grid workers ([fca6de1](https://github.com/mkrg01/phenoradar/commit/fca6de173c6594475a08713b67b4ff5f1bc836f5))
* optimize amino-acid CV and add evaluation figures ([c8d1c69](https://github.com/mkrg01/phenoradar/commit/c8d1c6961ea47c6c4e3edb80320db8fc6f3adf5a))
* pack amino-acid presence and share columnar frequency extents ([16d70e4](https://github.com/mkrg01/phenoradar/commit/16d70e4600070a6dc16ced927094b14cf38ff730))
* parallelize AA inner CV and keep compact glmnet paths ([99ee8dc](https://github.com/mkrg01/phenoradar/commit/99ee8dc581e6c45f2f43e8f8df81681d377c6e6e))
* parallelize packed gradients and cached amino-acid startup ([9d3b36c](https://github.com/mkrg01/phenoradar/commit/9d3b36c1267b9fd0beb3b83ce3c0342bab3fc9cf))
* reduce AA decode copies and parallelize OG preprocessing ([6fd52a7](https://github.com/mkrg01/phenoradar/commit/6fd52a7e1ade94c35eab7c9bdfebdb2e2a3411b4))
* reduce amino-acid training memory and preprocessing overhead ([9d386ca](https://github.com/mkrg01/phenoradar/commit/9d386cab12baf15da715d31dfc8026932458abe2))
* reduce exact amino-acid mass allocations ([b209fb5](https://github.com/mkrg01/phenoradar/commit/b209fb53cde6b7f85dfe6e259382f0a31cfbe1e9))
* reduce working-set candidate batch to 1024 ([c294878](https://github.com/mkrg01/phenoradar/commit/c294878325c59544862e1c684c0ffd5325ffcc05))
* refill bounded OG workers as tasks complete ([0db423a](https://github.com/mkrg01/phenoradar/commit/0db423a06d27f9759cb2cf537035859fbc6a3b98))
* relax oversized solver KKT tolerance to 1e-7 ([59af69c](https://github.com/mkrg01/phenoradar/commit/59af69cd79ba47e9269679f5851ad71d4e80b220))
* reuse candidate expression and overlap phylogenetic fitting ([cd65bfc](https://github.com/mkrg01/phenoradar/commit/cd65bfc3c6e632a0e5970d51bfdedf48a448bbf1))
* reuse expression input caches and bound prediction memory ([eeb8484](https://github.com/mkrg01/phenoradar/commit/eeb8484734fc6caf93aafde642c985a9fe88947c))
* reuse expression input hashes and batch parquet reads ([b0f2f8a](https://github.com/mkrg01/phenoradar/commit/b0f2f8ae28ed3fc74b84772b35df061d34d552fe))
* reuse packed amino-acid blocks and shared expression in combined mode ([5b807d2](https://github.com/mkrg01/phenoradar/commit/5b807d235dd0aaa65316fdcc73e5f35075e63329))
* reuse projected expression prediction matrices ([4add2aa](https://github.com/mkrg01/phenoradar/commit/4add2aa33afb7657c088636c209a0c18edf30096))
* reuse sparse feature counts across inner CV folds ([1ea88e3](https://github.com/mkrg01/phenoradar/commit/1ea88e32420bdb465a3ac59411a72f2850160761))
* reuse validated indices in packed KKT scans ([dcff756](https://github.com/mkrg01/phenoradar/commit/dcff75674ccf5ead48e6eb0a407bed23586d8d08))
* schedule AA grid folds globally and isolate aggregation ([b02b935](https://github.com/mkrg01/phenoradar/commit/b02b935e69f9e6cf531bf90ff75c68d386c6a9fb))
* size candidate PDF workers to available resources ([7798ecf](https://github.com/mkrg01/phenoradar/commit/7798ecfedcbe2b14ca0a3c798a35d02cdc3ff0d6))
* skip representative audits in compact amino-acid runs ([3c7b803](https://github.com/mkrg01/phenoradar/commit/3c7b803c15d09907c012d2816a22ef7797ba8635))
* speed up evidence PDFs and external test trees ([8b596f5](https://github.com/mkrg01/phenoradar/commit/8b596f54159c8117cfbe62ed2d49092807196a23))
* stream expression species summaries and default ranked filter to none ([88cacd5](https://github.com/mkrg01/phenoradar/commit/88cacd59ec8bfa386a5907e415b6aadde60dda1e))
* streamline amino-acid preprocessing and use glmnet default tolerance ([54f3bb4](https://github.com/mkrg01/phenoradar/commit/54f3bb4bf8e3ea42c5deffda19da0cd4d59dc5ed))
* streamline fractional AA statistics buffer access ([f0d0e97](https://github.com/mkrg01/phenoradar/commit/f0d0e9701b3253f37f97042385ff7d6764564334))
* streamline phylogenetic reporting and require explicit CV groups ([e3019ec](https://github.com/mkrg01/phenoradar/commit/e3019ec2d8f1b5941dc459401eecea093cb43d05))

## [0.6.0](https://github.com/mkrg01/phenoradar/compare/v0.5.0...v0.6.0) (2026-09-18)


### Features

* add phylogenetic imputation for unknown-species predictions ([99ac754](https://github.com/mkrg01/phenoradar/commit/99ac754749e66ff747098f9231a03cbfcb892e0b))
* add prediction evidence and stream expression caching ([199417b](https://github.com/mkrg01/phenoradar/commit/199417beb66aa4ee76d9c1670964a68cf12c3a13))
* replace glum with native glmnet backend ([ce5672c](https://github.com/mkrg01/phenoradar/commit/ce5672c463470dc4b12ee85513c1d96c40047cf1))
* simplify prediction inputs and optimize CV inference ([bfe3370](https://github.com/mkrg01/phenoradar/commit/bfe3370d05094386d72e6181ea0d8a82a4e28862))


### Bug Fixes

* improve glmnet convergence with denser warm-start paths ([877a433](https://github.com/mkrg01/phenoradar/commit/877a4334c4dd53d446587f0996ddcb7a8386f9a1))
* omit internal subsampling repeat index from config templates ([1eccc01](https://github.com/mkrg01/phenoradar/commit/1eccc01b5313151659dd49edb2ebee4e5ce26e4e))


### Performance Improvements

* avoid full-width matrix copies in inner CV ([3c90e1e](https://github.com/mkrg01/phenoradar/commit/3c90e1edd2a8b47e6aae6a524d66408e97dec3f7))
* enable logistic warm-start paths by default ([25a249e](https://github.com/mkrg01/phenoradar/commit/25a249ed573cfaed44f19d15fb0c4424ec2cc7ac))
* optimize prediction evidence and reuse figure workers ([0a864b0](https://github.com/mkrg01/phenoradar/commit/0a864b00ac51608b5337cffefb881eb6d3070bc6))
* reduce abstention memory use with active-feature blocks ([f2e2755](https://github.com/mkrg01/phenoradar/commit/f2e2755e3597ed54f849ae12bf76dfd668024ed8))
* reduce preprocessing work and temporary memory ([fe85335](https://github.com/mkrg01/phenoradar/commit/fe85335ed39a0858a99c6d74a3bc2ac7867dba67))
* share expression cache between CV and final refit ([a03dd1a](https://github.com/mkrg01/phenoradar/commit/a03dd1ab586849703f1eedf5bded8910da3ed3e3))
* use lambda paths for selected logistic refits ([39b7d8a](https://github.com/mkrg01/phenoradar/commit/39b7d8a74eb381f5e0d4b8aba8a426c4a672ece2))

## [0.5.0](https://github.com/mkrg01/phenoradar/compare/v0.4.0...v0.5.0) (2026-09-16)


### Features

* add candidate-level evidence reports for positive predictions ([62d62a9](https://github.com/mkrg01/phenoradar/commit/62d62a994aed0eef194f3629dec4ea1ce88049aa))
* add config sweeps and ranked feature filter comparisons ([c29569f](https://github.com/mkrg01/phenoradar/commit/c29569fa01bf44ae89320bc8fb570e36c859ce4e))
* add convergence diagnostics and logistic solver options ([b1c8a7d](https://github.com/mkrg01/phenoradar/commit/b1c8a7da59fb8a645b76052c175baae59ddf213e))
* add CV vs external metric comparison figure ([b774642](https://github.com/mkrg01/phenoradar/commit/b7746429be4ad4edd44b323274c635d87503e7ba))
* add detailed pipeline timing instrumentation ([4605414](https://github.com/mkrg01/phenoradar/commit/4605414bb546295c6a60ef427e2edc9e64290670))
* add explicit scopes for sparse feature filtering ([985403a](https://github.com/mkrg01/phenoradar/commit/985403a728fd512b11853e29128a8dafc5854b1c))
* add external test validation figures ([aebaa00](https://github.com/mkrg01/phenoradar/commit/aebaa00b38cd74064a946978e7a9e98dafe59545))
* add final-refit model interpretation artifacts ([a636249](https://github.com/mkrg01/phenoradar/commit/a636249f632395a2444f440908a226cb8fdf3a84))
* add fold-wise feature importance heatmap figure ([8e1abca](https://github.com/mkrg01/phenoradar/commit/8e1abca80abee480c24b0373bf66c8fe70c44239))
* add full-run inference probability distribution figure ([818b023](https://github.com/mkrg01/phenoradar/commit/818b023e0c338d3959ed7a322fb954a0ff173fa8))
* add group bootstrap CIs for OOF metrics ([ee7ed71](https://github.com/mkrg01/phenoradar/commit/ee7ed71225ffdc9c9df321961ee93215dd5b1053))
* add one-SE model selection and diagnostic curve ([b7426e1](https://github.com/mkrg01/phenoradar/commit/b7426e1668871381b0f976771644189d5af092f9))
* add orthogroup annotation labels ([3d76526](https://github.com/mkrg01/phenoradar/commit/3d76526902e9d47357b4bbbdef6c8f43fff58bed))
* add outer-CV feature stability diagnostics ([c565667](https://github.com/mkrg01/phenoradar/commit/c5656677e7b44f59ca557be1e8a5136c568532d6))
* add per-species CV misclassification evidence ([c257f20](https://github.com/mkrg01/phenoradar/commit/c257f20e7bc8cd25c53cb8141388e135f08cc318))
* add selected feature count by fold ([f3b691c](https://github.com/mkrg01/phenoradar/commit/f3b691cfd84c968c59e81519cfc632ca65039e53))
* add stratified group CV and single-label fold support ([11cbf10](https://github.com/mkrg01/phenoradar/commit/11cbf109e2c3107e41ca3cb35bb5c9d715d03ac4))
* add taxon group summaries and probability figures ([7f9b73c](https://github.com/mkrg01/phenoradar/commit/7f9b73c1b17d7d2dca7ce34bdccf893959e5aa08))
* add top-feature expression plots by confusion group ([f06ad71](https://github.com/mkrg01/phenoradar/commit/f06ad715c07abcdd924b4debba28988dcee6a7c5))
* add training-group count sensitivity experiments ([7c1f1ac](https://github.com/mkrg01/phenoradar/commit/7c1f1aca5f1dfec4c129d89a2d1d2d5dfe56093a))
* add trait-specific feature filtering ([5b7b692](https://github.com/mkrg01/phenoradar/commit/5b7b692baa590f92c8967360c21003187138bb84))
* allow pair-aware filtering with taxonomic ran ([3e3e650](https://github.com/mkrg01/phenoradar/commit/3e3e650f62c4d78bcb1947420dc429051aa6c5f7))
* change low prevalence filter to trait-aware sparse feature filter ([e552370](https://github.com/mkrg01/phenoradar/commit/e5523700f0b2318c5f4f92206f7c5c96273a54cf))
* color tree heatmap species labels by confusion group ([2296e57](https://github.com/mkrg01/phenoradar/commit/2296e575a3ea6016bdf15af9b2c724b6bad0899f))
* enable group-bootstrap evaluation workflow ([e2f35f6](https://github.com/mkrg01/phenoradar/commit/e2f35f6939f7943881108e90c6814241c369a029))
* expand model evaluation and migrate elastic net to glum ([e005ce1](https://github.com/mkrg01/phenoradar/commit/e005ce1bbe389301b99e40084ffcadc3e92e7852))
* generate all-species and accepted-only figures for abstention ([e662a27](https://github.com/mkrg01/phenoradar/commit/e662a27e9ab00c65bf72e311614c7af5c4db6ff7))
* migrate elastic net logistic regression to glum ([a407638](https://github.com/mkrg01/phenoradar/commit/a40763841059981c16343dabca953b8852ae8b72))
* neutralize missing expression and add fixed abstention ([89a987f](https://github.com/mkrg01/phenoradar/commit/89a987f5dc1937716fc3d7a0f6fbdb351afc959a))
* optionally restrict CV to groups containing both labels ([539fad3](https://github.com/mkrg01/phenoradar/commit/539fad3920a4f1c4c02f176e1fb3d29b88da2471))
* organize output artifacts by stage directories ([3beff1e](https://github.com/mkrg01/phenoradar/commit/3beff1e97bcaa750b0cc548bc5df6ef05213a156))
* support NA filling for absent orthogroups in random forests ([420cc10](https://github.com/mkrg01/phenoradar/commit/420cc103d5f5fd82c6fdb9b39285b5e108e65ac4))


### Bug Fixes

* add annotated orthogroup figure variants ([6c647dc](https://github.com/mkrg01/phenoradar/commit/6c647dcac3cbaadbb92ad9331b64d3191f35d6ea))
* add configurable top feature count for figures ([801baa4](https://github.com/mkrg01/phenoradar/commit/801baa410e56f8be32de753e3827b39320dd7fea))
* add white background to tree SVG outputs ([160db0d](https://github.com/mkrg01/phenoradar/commit/160db0d101c3063765e0a1031ac083d3db28e665))
* align vertical tree heatmap labels ([0bc9a6f](https://github.com/mkrg01/phenoradar/commit/0bc9a6fa0dae76de15d0aea97aece65517e426ee))
* bundle c4_tiny dataset with the package ([8788083](https://github.com/mkrg01/phenoradar/commit/8788083260e2f77b31384cfa241a5acf351fc0ef))
* correct y axis labels ([47188a7](https://github.com/mkrg01/phenoradar/commit/47188a73710c64881b49c7d97c459c1376391ccf))
* define schema for CV valid fold counts ([46b8756](https://github.com/mkrg01/phenoradar/commit/46b8756340f667cf8512628db863140e5d3c89e0))
* fix slow feature membership check in matrix pivot ([150aed0](https://github.com/mkrg01/phenoradar/commit/150aed08265f80fa7a7aefa3967b937b04e4b595))
* fix threshold selection curve axis and legend ([9199076](https://github.com/mkrg01/phenoradar/commit/9199076fdf793a8afab369cebefa61136cc7efc0))
* format feature filter funnel stage labels ([6d53222](https://github.com/mkrg01/phenoradar/commit/6d53222188d1885c0b14dc633ce2416f5525c647))
* guard report rankings with experiment fingerprints ([5da7d40](https://github.com/mkrg01/phenoradar/commit/5da7d401c056f8414bcc2dedd3141000bd592059))
* improve condition metrics figure readability ([1aead0b](https://github.com/mkrg01/phenoradar/commit/1aead0be250cbe28eff19988a5a1444e698c8ce8))
* improve feature filter funnel summary display ([d8bffb4](https://github.com/mkrg01/phenoradar/commit/d8bffb4a643ac8cb0e2f8c3cd6ad2e4fe22c382f))
* improve feature heatmap annotations and legend ([4a8541b](https://github.com/mkrg01/phenoradar/commit/4a8541bb2da2c3c4763f86f77a1fb8c9f96bee69))
* improve figure label and legend spacing ([f43f497](https://github.com/mkrg01/phenoradar/commit/f43f4977dcd64b5d353b5de5eb77cd3dc3026957))
* improve figures and feature filter funnel stage display ([ecc7ccf](https://github.com/mkrg01/phenoradar/commit/ecc7ccfd30d2e498d5dda5df8b2d0f4997a49b13))
* improve fold separation in CV trait probability plot ([997307d](https://github.com/mkrg01/phenoradar/commit/997307db31c38cba916975a51299d9cf4097bc99))
* improve tree_prediction_cv.svg readability and group labels ([7508206](https://github.com/mkrg01/phenoradar/commit/7508206fd368bc012a323a3776c19ade807c15ba))
* label annotations before orthogroup ids ([f70d3fd](https://github.com/mkrg01/phenoradar/commit/f70d3fddaea2e3797b6b1f126c15a6285605b492))
* label CV loss axis as Log loss ([0d12a5e](https://github.com/mkrg01/phenoradar/commit/0d12a5ef773a6033bd34aa6581659454749aa845))
* make evaluation metric and threshold contracts explicit ([95a41d4](https://github.com/mkrg01/phenoradar/commit/95a41d483dc6fc2a7d14a415f6034f9a7220ba00))
* make training group count exact and improve sensitivity plots ([b048189](https://github.com/mkrg01/phenoradar/commit/b048189373f97317db1b7fcc79f317160b86b00a))
* make training group subsampling repeats count-based ([58c7873](https://github.com/mkrg01/phenoradar/commit/58c78733f30e0806d811ba1f12f8d7bdc81d3cd2))
* parallelize run artifact figure generation ([6758453](https://github.com/mkrg01/phenoradar/commit/67584531c9ea90f0db8474c0deb804a862101d91))
* place metric x-axes at zero baseline ([4f64ce3](https://github.com/mkrg01/phenoradar/commit/4f64ce3243e3f996f4c03a004961a85e4b4bc616))
* preserve plot width for annotated labels ([56a9d38](https://github.com/mkrg01/phenoradar/commit/56a9d381509033a99aa5f123176185802b6b6636))
* preserve PR curve plotting order ([b04411e](https://github.com/mkrg01/phenoradar/commit/b04411e4e098ce553c0f5433ac72280687f55599))
* preserve raw feature schema for rank transforms ([8539424](https://github.com/mkrg01/phenoradar/commit/85394249af0baeccee7ea1d104cbb24f76027cb7))
* reduce outer-CV inference memory usage ([95e19b1](https://github.com/mkrg01/phenoradar/commit/95e19b11d79b6f4c1ca2f0cb74c8ee3a5ed46b03))
* refine coefficients figure ([f6e7b6e](https://github.com/mkrg01/phenoradar/commit/f6e7b6e442bd66102ccb3fe5525201cf09bd98dd))
* refine coefficients signed top figure layout and labels ([3b869cc](https://github.com/mkrg01/phenoradar/commit/3b869cca8a43e8b1d98541c985e786bf88c272e3))
* refine condition metrics figure axes and styling ([8610473](https://github.com/mkrg01/phenoradar/commit/861047346f217f42207f8819435b2b59a734c291))
* reject invalid TPM values and enforce sample weighting ([6dfa5e1](https://github.com/mkrg01/phenoradar/commit/6dfa5e1575a5a5d1ac10f31de9eafd0ed9ebc536))
* remove CV-derived threshold selection ([215f95b](https://github.com/mkrg01/phenoradar/commit/215f95b14d988ccdc24359b848da274e206988ed))
* remove metadata tree rank override ([c6680cd](https://github.com/mkrg01/phenoradar/commit/c6680cd69f3f8501caaf6dae8e674aa55c7acc6a))
* remove model_sparsity_scatter.svg ([cc3623b](https://github.com/mkrg01/phenoradar/commit/cc3623b9b6e8559d2c99105a294c4c8132e95a9c))
* remove pairwise improvement figures from multi-condition studies ([85fab64](https://github.com/mkrg01/phenoradar/commit/85fab64ac1092264097bdcc16f40f3ae94df55a9))
* remove selected-features-by-fold preprocessing SVG output ([00b6c86](https://github.com/mkrg01/phenoradar/commit/00b6c860a388eb9619cd296b31749e1a07d4756f))
* rename tree contrast pair SVG to tree_group ([42fbb65](https://github.com/mkrg01/phenoradar/commit/42fbb658cff4d6673f2ef35cd43a09f4e9b29ae9))
* render probability histograms with contiguous bins ([3b5fc69](https://github.com/mkrg01/phenoradar/commit/3b5fc69fcfc0c74e5a08dbac2a6169ecbb6cf264))
* respect metric direction in report rankings ([23edc6c](https://github.com/mkrg01/phenoradar/commit/23edc6ced1604a7f3a7d34fa9faeb776d845343d))
* scope build provenance to the PhenoRadar installation ([047d8d4](https://github.com/mkrg01/phenoradar/commit/047d8d48c56325d1b348dba510958be8d6cb3f70))
* show final refit loss x-axis label ([29301e5](https://github.com/mkrg01/phenoradar/commit/29301e5915524fd161366270d64e2d77b921af68))
* simplify metadata inputs and expose all configuration options ([e3b80c2](https://github.com/mkrg01/phenoradar/commit/e3b80c2a0084e162d805bd8578635c4fc18e907f))
* skip redundant max_features conditions for none filter ([98c6d19](https://github.com/mkrg01/phenoradar/commit/98c6d19c8a9cb6b0bdf6d0ce0325c0a969df204b))
* split CV ROC and PR curve figures ([1d256e0](https://github.com/mkrg01/phenoradar/commit/1d256e06a8e49f9688e1ef4c2888d00c97c641c5))
* split feature filter funnel by scope ([f41c014](https://github.com/mkrg01/phenoradar/commit/f41c014dccb87f421f19bf390e40f79ddead02a2))
* update feature filter funnel labeling ([a03c280](https://github.com/mkrg01/phenoradar/commit/a03c280182ffb18d1dddbd0ffc934b4d34cc888a))
* use 1-based fold identifiers ([77b6b61](https://github.com/mkrg01/phenoradar/commit/77b6b61217a789e6a01655dc9ddd98192cf02a76))
* use annotations in standard outputs ([b88a7e5](https://github.com/mkrg01/phenoradar/commit/b88a7e571ab229f6c1710214c30a14029ce9d854))
* use id-first labels for annotated heatmaps ([aed9bf7](https://github.com/mkrg01/phenoradar/commit/aed9bf710356ea1632962ec31dac85348c8182c6))
* use sentence case for one-SE log loss label ([554e347](https://github.com/mkrg01/phenoradar/commit/554e347756c186abbd4499f4615a3414b13c4af9))
* use square panels for CV ROC and PR curves ([6aa4ed2](https://github.com/mkrg01/phenoradar/commit/6aa4ed23ca8c39183a97a32858af31ea0710fd44))


### Performance Improvements

* accelerate CV preprocessing and expression matrix construction ([23785c4](https://github.com/mkrg01/phenoradar/commit/23785c437398dbd90ee044bb81011638c18030a4))
* reduce figure and inner-CV preprocessing overhead ([85bcfb5](https://github.com/mkrg01/phenoradar/commit/85bcfb5a525253ac27006008e4b8f758cc2fd6a0))
* reduce repeated TPM scans during run preparation ([7b26e9e](https://github.com/mkrg01/phenoradar/commit/7b26e9e17edc2ab0bdb9a5af4b521a0cb0ecaa47))


### Dependencies

* install tree libraries by default ([cd6d248](https://github.com/mkrg01/phenoradar/commit/cd6d248eed3cad334069b7f8b4abfde506f68e5d))


### Documentation

* annotate available choices in sample config ([878b301](https://github.com/mkrg01/phenoradar/commit/878b301dee66b226d64a11e9a121356f199f8587))

## [0.4.0](https://github.com/mkrg01/phenoradar/compare/v0.3.0...v0.4.0) (2026-05-19)


### Features

* add automatic species taxid generation ([173725e](https://github.com/mkrg01/phenoradar/commit/173725e2544d8b105d1727d482212d9fa9f79f23))
* add configurable expression transforms and feature scaling ([8f69178](https://github.com/mkrg01/phenoradar/commit/8f69178d2857b074964949a5730e7ecad2228b1e))
* add contrast-pair tree visualization ([910599d](https://github.com/mkrg01/phenoradar/commit/910599d5ce4af455b3693ef5061aad53ceb18a50))
* add explicit holdout and taxonomic rank blocking ([1fc142b](https://github.com/mkrg01/phenoradar/commit/1fc142be34cdaa3f9594580502e54b6fd232af43))
* add fold-to-validation-group mapping artifact ([a267610](https://github.com/mkrg01/phenoradar/commit/a26761082e408dc79e4a55eb37ae5df270e6a4e9))
* add NCBI tree-backed metadata generation ([af70b4c](https://github.com/mkrg01/phenoradar/commit/af70b4c0221dda38f4c8b4ca933cda2895e662c2))
* add pair-aware feature filtering to preprocessing ([06e9db9](https://github.com/mkrg01/phenoradar/commit/06e9db9a467e6e6f9d94480ac9facee140f9441f))
* add retained-feature artifacts and fold heatmap ([bdcdf91](https://github.com/mkrg01/phenoradar/commit/bdcdf91625847c8cf48e7dfa4d66f0b54e2b0c22))
* add tree feature heatmap artifacts ([22b6c31](https://github.com/mkrg01/phenoradar/commit/22b6c31310ba3e12186899c352ec2c23b178acbf))
* add tree prediction annotations and Toytree figures ([f34b953](https://github.com/mkrg01/phenoradar/commit/f34b9535d6025e060bfa4ef4a4b36f0832192679))
* cache inner-CV preprocessing for candidate scoring ([178b78b](https://github.com/mkrg01/phenoradar/commit/178b78b69eb15e1efb7b12904902785fc8eb4afa))
* show fold-level interpretation variation ([e0038c6](https://github.com/mkrg01/phenoradar/commit/e0038c61bddb689292ba86943c40e70a98a50ae4))


### Bug Fixes

* require scikit-learn 1.8+ for logistic l1_ratio semantics ([4210253](https://github.com/mkrg01/phenoradar/commit/421025354e6b2109b67bfd39bededb7e3228adc2))
* run model selection per sampled set instead of mixing hyperparameter and species-set combinations ([8cf248f](https://github.com/mkrg01/phenoradar/commit/8cf248f0ed1e9da259f4a4a5eca9bbe122ce0126))
* standardize model selection ranges on end/end_exp ([5cec7eb](https://github.com/mkrg01/phenoradar/commit/5cec7ebebe82077b6bb98b4a252addd7297e8d5e))
* type optional ete4 taxonomy integration for mypy ([d88e575](https://github.com/mkrg01/phenoradar/commit/d88e5755854bbee70e1dde9be2f6b7a04fe3af44))


### Documentation

* clarify model selection search space range semantics ([cc56b66](https://github.com/mkrg01/phenoradar/commit/cc56b664f24f9d434d026d37217ef2b17f971b4c))

## [0.3.0](https://github.com/mkrg01/phenoradar/compare/v0.2.0...v0.3.0) (2026-03-11)


### Features

* add feature-filter/sparsity artifacts and visualization ([a05b6ac](https://github.com/mkrg01/phenoradar/commit/a05b6ac937aa7023d0091fb4a026400d4c5593b4))
* add feature-filter/sparsity artifacts and visualization ([8e423c5](https://github.com/mkrg01/phenoradar/commit/8e423c52587cdbd92497cc62a639ab6dab864717))


### Documentation

* remove release automation documentation ([98029bb](https://github.com/mkrg01/phenoradar/commit/98029bb6c3bf2ed532dddadb9dadf947c667ee2c))

## [0.2.0](https://github.com/mkrg01/phenoradar/compare/v0.1.0...v0.2.0) (2026-03-10)


### Features

* add CV train/validation log-loss artifact and visualization ([f86083f](https://github.com/mkrg01/phenoradar/commit/f86083fd444b5831eb3c22f298726ffda5a9d05e))
* **figures:** add model selection trials panel visualization ([45f2929](https://github.com/mkrg01/phenoradar/commit/45f2929208b1a374608288fac920535487b2a73e))
* **figures:** add species-level CV/external probability plots ([281d99e](https://github.com/mkrg01/phenoradar/commit/281d99e9c5b804ae1ddcd561d9921f908d1512f4))
* make log_loss the default selection metric and add split-level loss diagnostics/figures ([e54a0f5](https://github.com/mkrg01/phenoradar/commit/e54a0f585f4e392ae16f3dabaf032ce9daf0509d))
* **model-selection:** add log_loss as selectable metric and make it the default ([ffc1524](https://github.com/mkrg01/phenoradar/commit/ffc15243e51da35ce26cdfd947abee057aa1fa90))
* **run:** add split-level loss artifacts and figures for final refit ([a9b9476](https://github.com/mkrg01/phenoradar/commit/a9b9476c834c0671ce5c6963b0f2512d3bd22333))


### Documentation

* add active-development warning callout ([32461e0](https://github.com/mkrg01/phenoradar/commit/32461e041d68e324e0edd4e7aebbd285e6787275))

## 0.1.0 (2026-02-28)


### Features

* PhenoRadar baseline ([0081f23](https://github.com/mkrg01/phenoradar/commit/0081f2384339810ec449288c5532dad5ad104338))


### Documentation

* update Python badge for supported versions ([c9f9417](https://github.com/mkrg01/phenoradar/commit/c9f9417516f4b840d029460828f000ea6977ccf8))
