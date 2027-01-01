#!/bin/sh
# Build a portable CLI and its optional accelerated sibling. Only our crate
# gets the extra target features. Keep dependencies and generic code portable.
set -eu
cd "$(dirname "$0")/.."
target=x86_64-unknown-linux-gnu
out=${CARGO_TARGET_DIR:-target}/$target/release
unset PHENORADAR_AVX2_SHA256 RUSTC_WORKSPACE_WRAPPER
# Cargo invokes the wrapper with the compiler path as its first argument.
wrapper=$(mktemp -d)
trap 'rm -f "$wrapper/avx2"; rmdir "$wrapper"' EXIT
printf '%s\n' '#!/bin/sh' 'exec "$@" -C target-feature=+avx2,+popcnt' > "$wrapper/avx2"
chmod +x "$wrapper/avx2"
build() {
    cargo build --release --locked --target "$target" "$@"
}
RUSTC_WORKSPACE_WRAPPER="$wrapper/avx2" build "$@"
cp "$out/phenoradar" "$out/phenoradar-avx2"
hash=$(sha256sum "$out/phenoradar-avx2")
PHENORADAR_AVX2_SHA256=${hash%% *} build "$@"
