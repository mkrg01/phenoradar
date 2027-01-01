# Install PhenoRadar

Download a prebuilt archive or [build from source](#build-from-source).
Both methods install the command in `~/.local/bin`.

## Prebuilt downloads

Download the archive for your system and `SHA256SUMS` from the same
[GitHub release](https://github.com/mkrg01/phenoradar/releases) (v0.11.0 or later).

| System | Archive suffix |
|---|---|
| Linux x86-64 | `linux-x86_64.tar.gz` |
| macOS, Apple Silicon or Intel | `macos-universal.tar.gz` |

In your download directory, replace the example filename with the one
you downloaded. Verify the checksum and open the extracted directory.

```sh
archive=phenoradar-v0.11.0-linux-x86_64.tar.gz
grep -F "  $archive" SHA256SUMS | shasum -a 256 -c - &&
  tar -xzf "$archive" &&
  cd "${archive%.tar.gz}"
```

After verification succeeds, install the executable and the optional
Linux accelerator. PhenoRadar selects the appropriate binary automatically.

```sh
mkdir -p "$HOME/.local/bin"
install -m 755 phenoradar "$HOME/.local/bin/"
if [ -f phenoradar-avx2 ]; then
  install -m 755 phenoradar-avx2 "$HOME/.local/bin/"
fi
```

On Linux you can use `sha256sum -c -` in place of `shasum -a 256 -c -`.
On macOS you may need to approve the first launch because the binary
is ad hoc signed and unnotarized.

## Build from source

Install stable Rust and a C toolchain. Some platforms also need CMake.
Run this command from the root of the [source repository](https://github.com/mkrg01/phenoradar).

```sh
cargo install --path . --locked --root "$HOME/.local"
```

## Check the installation

```sh
export PATH="$HOME/.local/bin:$PATH"
phenoradar --version
```

If `~/.local/bin` is missing from your usual `PATH`, add the `export` line
to your shell startup file, such as `~/.zshrc` or `~/.bashrc`.

[Run the examples](quickstart.md#fit-the-bundled-examples) or
[configure your own analysis](quickstart.md#use-your-own-data).
