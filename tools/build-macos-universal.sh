#!/bin/sh
# Build both slices before signing the combined executable.
set -eu
cd "$(dirname "$0")/.."
out=${CARGO_TARGET_DIR:-target}
for arch in aarch64 x86_64; do
    cargo build --release --locked --target "$arch-apple-darwin" "$@"
done
mkdir -p "$out/universal/release"
bin="$out/universal/release/phenoradar"
lipo -create "$out/aarch64-apple-darwin/release/phenoradar" \
    "$out/x86_64-apple-darwin/release/phenoradar" -output "$bin"
codesign --force --sign - --identifier phenoradar --timestamp=none "$bin"
lipo "$bin" -verify_arch arm64 x86_64
codesign --verify --strict --all-architectures "$bin"
