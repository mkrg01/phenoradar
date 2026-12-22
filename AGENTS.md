# AGENTS.md

## Commits and releases

- Use Conventional Commits for the subjects that reach `main`. Use `feat: add ...`
  for features, `fix: ...` for bug fixes, and `perf: ...` for performance
  improvements. Use `docs:`, `refactor:`, or `chore:` when those describe the change.
- Add `!` to a subject or a `BREAKING CHANGE:` footer only when the user explicitly
  requests a breaking-change marker.
- Push development commits to `dev` and open a PR from `dev` to `main` at a
  checkpoint. Preserve Conventional Commit subjects when merging into `main`.
- Let Release Please determine and update the release version from Conventional
  Commits on `main`. Do not manually bump package versions on `dev`. Keep
  `pyproject.toml` and `uv.lock` consistent with the latest released version.
- Release Please uses those commits to publish notes in GitHub Releases.

## Figure filenames

- Use the same descriptive basename for equivalent figures across stages. The
  stage directory identifies the scope. Include qualifiers for comparisons or
  variants that need distinct files in the same directory.
