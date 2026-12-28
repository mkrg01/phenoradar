# Distribution builds

Run `python3 tools/package.py` from a clean checkout to build and test a
commit preview in `dist/`. This uses Python 3 only at packaging time.
On Linux x86-64 install the GNU Rust target and `readelf`. On macOS install
both `aarch64-apple-darwin` and `x86_64-apple-darwin` Rust targets and
Xcode command line tools. The [package workflow](../.github/workflows/package.yml)
also accepts a manual run. Preview builds never publish.

Release Please updates the Cargo version, lockfile and release manifest.
Check these in the release PR. On merge, the [release workflow](../.github/workflows/release-please.yml)
builds from the draft's commit, verifies both packages and the Intel Mac
run, then attaches the archives and `SHA256SUMS` before publishing.
If a job fails, inspect the draft and rerun the failed jobs in the same
workflow run. Existing uploads must match the local digests.

`python3 tools/test_publish.py` tests the publication checks without network
access. When updating dependencies, check `THIRD_PARTY_NOTICES.txt` in the
archive and update `tools/notices/` for workspace licenses missing from
published crates.
