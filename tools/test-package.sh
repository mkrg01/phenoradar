#!/bin/sh
# Run inside a freshly extracted package. The CLI must work without host tools.
set -eu
label=$1
bindir=$PWD
run_cli() { PATH="$bindir" phenoradar "$@"; }
test "$(run_cli --version)" = "phenoradar $label"
for doc in README.md docs/quickstart.md docs/guide.md docs/images/model_selection_grid.svg LICENSE THIRD_PARTY_NOTICES.txt; do
    test -s "$doc"
done
if grep -En '\$pr("|`|$)|^pr=|\./target/release/phenoradar' README.md docs/*.md; then
    echo 'Use phenoradar on PATH in command examples' >&2
    exit 1
fi
if test "$(uname -s)" = Darwin; then
    lipo "$bindir/phenoradar" -verify_arch arm64 x86_64
    codesign --verify --strict --all-architectures "$bindir/phenoradar"
fi
for mode in expression amino_acid; do
    config="examples/run_$mode.yml"
    grep -Fxq "phenoradar validate -c $config" docs/quickstart.md
    targets="examples/targets_$mode.yml"
    model="runs/$mode/model/model.prm"
    run_cli config --feature-mode "$mode" > template.yml
    cmp template.yml "$config"
    run_cli config --feature-mode "$mode" --execution-stage predict > template.yml
    cmp template.yml "$targets"
    run_cli validate -c "$config"
    run_cli run -c "$config" --out "runs/$mode"
    run_cli inspect "runs/$mode" --verify --summary
    test -s "runs/$mode/figures/index.html"
    for stage in cv model; do
        test -s "runs/$mode/figures/condition_01/$stage/model_selection_curve.svg"
    done
    run_cli validate -c "$targets" --model "$model"
    run_cli predict -c "$targets" --model "$model" --out "runs/$mode-new"
    run_cli inspect "runs/$mode-new" --verify --summary
    run_cli plot "runs/$mode" --out "runs/$mode-plots"
    test -n "$(find "runs/$mode-plots" -name '*.svg' -print -quit)"
    echo "Verified $mode"
done
run_cli run -c examples/paired_expression.yml --out runs/paired_expression
run_cli combine runs/paired_expression runs/amino_acid --out runs/combined
run_cli inspect runs/combined --summary --verify
run_cli inspect runs/combined --table cv/condition_metrics > metrics.tsv
awk -F '\t' '$4 == "pooled" && $5 == 3 && $6 == 6 {seen[$1] = 1}
    END {exit !(seen["Expression"] && seen["Amino acid"] && seen["Combined"])}' metrics.tsv
run_cli inspect runs/combined --table cv/logit_components > logits.tsv
test "$(wc -l < logits.tsv)" -eq 7
echo "Verified paired comparison"
if test -f phenoradar-avx2; then
    # Check actual dispatch using the executable hashes saved by the CLI.
    expected=phenoradar
    if grep -qw avx2 /proc/cpuinfo && grep -qw popcnt /proc/cpuinfo; then
        expected=phenoradar-avx2
    fi
    check_binary() {
        hash=$(sha256sum "$2")
        grep -Fq "\"binary_sha256\": \"${hash%% *}\"" "runs/$1/run_metadata.json"
    }
    check_binary expression "$expected"
    check_binary amino_acid phenoradar
    mkdir portable
    cp phenoradar portable/
    bindir=$PWD/portable
    run_cli run -c examples/run_expression.yml --out runs/portable
    run_cli inspect runs/portable --verify --summary
    check_binary portable phenoradar
    for kind in portable expression; do
        run_cli inspect "runs/$kind" --table cv/prediction_cv > "$kind.tsv"
    done
    cmp portable.tsv expression.tsv
    echo "Verified Linux dispatch ($expected) and portable fallback"
fi
