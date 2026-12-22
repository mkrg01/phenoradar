"""Immutable integer counts and presence of residue states across complete groups."""
from __future__ import annotations

import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from phenoradar.amino_acid_presence import count_presence
from phenoradar.resource_budget import memory_budget

if TYPE_CHECKING:
    from phenoradar.amino_acid import AlignmentStore
    from phenoradar.amino_acid_frequency_cache import AminoAcidFrequencyCache
    from phenoradar.amino_acid_group_presence import GroupSelection


@dataclass(frozen=True)
class GroupStateCounts:
    support: np.ndarray
    positives: np.ndarray
    observed: np.ndarray | None

    def present(self, selection: GroupSelection) -> np.ndarray:
        subtract, indices = selection
        mask = sum(1 << (i - 1) for i in indices)
        if subtract:
            mask ^= (1 << (len(self.positives) - 1)) - 1
        return np.asarray((self.support & np.uint64(mask)) != 0, dtype=bool)

    @staticmethod
    def counts(values: np.ndarray, selection: GroupSelection, indices: np.ndarray) -> np.ndarray:
        subtract, groups = selection
        result = (values[0, indices].astype(np.int32) if subtract else
                  np.zeros(len(indices), dtype=np.int32))
        for group in groups:
            if subtract:
                result -= values[group, indices]
            else:
                result += values[group, indices]
        return result


def prepare_frequency_caches(store: AlignmentStore, weighted: bool, n_jobs: int) -> None:
    """Restore only OGs that can qualify in some planned training scope."""
    presence = store._group_presence
    if presence is None or store._frequency_directory is None:
        return
    missing = [store.ogs[key] for key in presence.entries
               if (key, weighted) not in store._frequency_caches]
    start = time.monotonic()
    with ThreadPoolExecutor(max_workers=n_jobs) as executor:
        for _ in executor.map(lambda og: store._frequency_cache(og, weighted), missing):
            pass
    print(f"AA frequency prewarm: {len(missing)} additional OG caches, "
          f"{sum(c.length for c in store._frequency_caches.values()) / 1024**3:.2f} GiB; "
          f"elapsed={time.monotonic() - start:.3f}s", flush=True)


def prepare_group_states(store: AlignmentStore, n_jobs: int) -> None:
    """Validate the common binary classification and share group integers once per run."""
    from phenoradar.amino_acid_binary import _chunk_binary_eligible, _planes

    presence = store._group_presence
    if presence is None:
        return
    groups = presence.groups
    group_states = 0 < len(groups) <= 64
    dtype = np.uint16 if sum(map(len, groups)) <= np.iinfo(np.uint16).max else np.int32
    started = time.monotonic()
    estimated = 0
    count_bytes = (len(groups) + 1) * np.dtype(dtype).itemsize
    for cache in store._frequency_caches.values():
        for index in np.unique(cache._chunk_ids):
            chunk = cache._chunks[int(index)]
            estimated += (len(chunk.positive) + chunk.columns) * count_bytes
            estimated += len(chunk.positive) * np.dtype(np.uint64).itemsize
    budget = min(memory_budget() // 8, shutil.disk_usage(store._temp.name).free // 3)
    if estimated > budget:
        print(f"AA group state allocation estimate {estimated / 1024**3:.2f} GiB exceeds "
              f"{budget / 1024**3:.2f} GiB budget; use ordinary state masks.", flush=True)
        group_states = False

    def prepare(cache: AminoAcidFrequencyCache) -> int:
        rows = [np.array([cache.species_rows[s] for s in sorted(group) if s in cache.species_rows],
                         dtype=np.int64) for group in groups]
        stats = {}
        for chunk_id in np.unique(cache._chunk_ids):
            index = int(chunk_id)
            chunk = cache._chunks[index]
            binary = _chunk_binary_eligible(cache, chunk)
            if not group_states:
                continue
            n = len(chunk.positive)
            positive = np.empty((len(groups) + 1, n), dtype=dtype)
            support = np.zeros(n, dtype=np.uint64)
            observed = (np.empty((len(groups) + 1, chunk.columns), dtype=dtype)
                        if binary.any() else None)
            masks = ~_planes(cache, chunk)[:chunk.columns, 1] if observed is not None else None
            for i, members in enumerate(rows, 1):
                positive[i] = count_presence(chunk.positive, members)
                support[positive[i] > 0] |= np.uint64(1 << (i - 1))
                if observed is not None:
                    assert masks is not None
                    observed[i] = count_presence(masks, members)
            positive[0] = positive[1:].sum(axis=0, dtype=np.int32)
            if observed is not None:
                observed[0] = observed[1:].sum(axis=0, dtype=np.int32)
            stats[index] = GroupStateCounts(support, positive, observed)
        cache._group_state_counts = stats
        return sum(s.support.nbytes + s.positives.nbytes +
                   (s.observed.nbytes if s.observed is not None else 0) for s in stats.values())

    with ThreadPoolExecutor(max_workers=n_jobs) as executor:
        size = sum(executor.map(prepare, store._frequency_caches.values()))
    print(f"AA shared state metadata: {size / 1024**3:.2f} GiB; "
          f"elapsed={time.monotonic() - started:.3f}s", flush=True)
