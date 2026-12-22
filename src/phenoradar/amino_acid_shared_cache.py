"""Share immutable frequency-cache arrays across spawned AA workers."""
from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np


@dataclass(frozen=True)
class SharedFrequencySnapshot:
    """Protocol-5 buffers share immutable NumPy bytes across spawned workers."""

    metadata: Path
    data: Path
    extents: tuple[tuple[int, int], ...]

    @classmethod
    def create(cls, caches: dict[Any, Any], directory: Path) -> SharedFrequencySnapshot:
        metadata = directory / "frequency_snapshot.pkl"
        data = directory / "frequency_snapshot.bin"
        extents = []
        with metadata.open("wb") as index, data.open("wb") as handle:
            def write_buffer(buffer: pickle.PickleBuffer) -> None:
                raw = buffer.raw()
                padding = (-handle.tell()) % 64
                handle.write(b"\0" * padding)
                start = handle.tell()
                handle.write(raw)
                extents.append((start, raw.nbytes))

            pickle.dump(caches, index, protocol=5, buffer_callback=write_buffer)
        return cls(metadata, data, tuple(extents))

    def load(self) -> dict[Any, Any]:
        buffer = (memoryview(np.memmap(self.data, dtype=np.uint8, mode="r"))
                  if self.data.stat().st_size else memoryview(b""))
        with self.metadata.open("rb") as handle:
            return cast(dict[Any, Any], pickle.load(
                handle, buffers=(buffer[start:start + length] for start, length in self.extents),
            ))
