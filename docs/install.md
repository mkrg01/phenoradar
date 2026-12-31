# Install PhenoRadar

Download a prebuilt archive or [build from source](#build-from-source).
Both options set `pr` to the executable for the current shell.

## Prebuilt downloads

Download the archive for your system and `SHA256SUMS` from the same
[GitHub release](https://github.com/mkrg01/phenoradar/releases).

| System | Archive suffix |
|---|---|
| Linux x86-64 | `linux-x86_64.tar.gz` |
| macOS, Apple Silicon or Intel | `macos-universal.tar.gz` |

In your download directory, replace the example filename with the one
you downloaded. Verify the checksum before extracting the archive.

```sh
archive=phenoradar-v0.11.0-linux-x86_64.tar.gz
grep -F "  $archive" SHA256SUMS | shasum -a 256 -c - &&
  tar -xzf "$archive" &&
  cd "${archive%.tar.gz}" &&
  pr=./phenoradar &&
  "$pr" --version
```

On Linux, keep `phenoradar-avx2` beside `phenoradar` and run `phenoradar`.
You can use `sha256sum -c -` for verification. On macOS, you may need to
approve the first launch because the binary is ad hoc signed and unnotarized.

## Build from source

Install stable Rust and a C toolchain. Some platforms also need CMake.
Run these commands from the root of the [source repository](https://github.com/mkrg01/phenoradar).

```sh
cargo build --release --locked
pr="${CARGO_TARGET_DIR:-target}/release/phenoradar"
"$pr" --version
```

## Next steps

In the same shell, [run the examples](quickstart.md#fit-the-bundled-examples)
or [configure your own analysis](quickstart.md#use-your-own-data).
