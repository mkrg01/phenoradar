"""A small synthetic expression dataset for the documented example."""

from __future__ import annotations

from math import exp
from pathlib import Path
from random import Random

EXAMPLE_DIRECTORY = Path("demo")

_EXAMPLE_CONFIG = """\
dataset:
  metadata:
    path: species_metadata.tsv
    trait_state_col: trait
    split_group_col: block
    contrast_group_col: block
  orthogroup_tpm:
    path: tpm.tsv

model_selection:
  search_space:
    lambda: [0.1]

report:
  phylogenetic_imputation:
    enabled: false
  figures:
    formats: [pdf, svg]
    trait_state_labels: {0: "State 0", 1: "State 1"}
    group_display_name: Block
"""


def _synthetic_tables() -> tuple[str, str]:
    rng = Random(42)
    effects = (1.5, 1.2, -1.4, -1.1, 0, 0, 0, 0, 0, 0, 0, 0)
    means = [rng.gauss(4.0, 0.6) for _ in effects]
    block_offsets = [[rng.gauss(0, 0.4) for _ in effects] for _ in range(7)]
    samples: list[tuple[int, int | None, int]] = [
        (block, state, state)
        for block in range(1, 7)
        for state in (0, 1)
        for _ in range(4)
    ]
    samples.extend((0, state, state) for state in (0, 1, 0, 1))
    samples.extend((0, None, state) for state in (0, 1, 0, 1))

    metadata = ["species\ttrait\tblock\tfamily\n"]
    expression = ["species\torthogroup\ttpm\n"]
    for number, (block, label, state) in enumerate(samples, start=1):
        sample = f"sample_{number:02d}"
        trait_text = "" if label is None else str(label)
        block_text = str(block) if block else ""
        family = (block + 1) // 2 if block else 4
        metadata.append(f"{sample}\t{trait_text}\t{block_text}\tFamily {family}\n")

        abundances = [
            exp(mean + offset + effect * state + rng.gauss(0, 0.8))
            for mean, offset, effect in zip(means, block_offsets[block], effects, strict=True)
        ]
        total = sum(abundances)
        for feature, abundance in enumerate(abundances, start=1):
            expression.append(f"{sample}\tOG{feature:02d}\t{1e6 * abundance / total:.6f}\n")

    return "".join(metadata), "".join(expression)


def write_example_data(out_dir: Path, *, overwrite: bool = False) -> list[Path]:
    """Write deterministic inputs and their configuration in one directory."""
    metadata, expression = _synthetic_tables()
    outputs = {
        out_dir / "species_metadata.tsv": metadata,
        out_dir / "tpm.tsv": expression,
        out_dir / "config.yml": _EXAMPLE_CONFIG,
    }
    pending = {}
    for path, content in outputs.items():
        if path.exists() or path.is_symlink():
            if not path.is_file() or path.is_symlink():
                raise ValueError(f"Example path is not a regular file: {path}")
            if path.read_bytes() == content.encode("utf-8"):
                continue
            if not overwrite:
                raise ValueError(f"Use --force to replace the edited file: {path}")
        pending[path] = content

    out_dir.mkdir(parents=True, exist_ok=True)
    for path, content in pending.items():
        with path.open("w" if overwrite else "x", encoding="utf-8", newline="") as handle:
            handle.write(content)
    return list(outputs)
