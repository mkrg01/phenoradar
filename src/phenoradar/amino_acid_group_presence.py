"""Immutable per-group coverage counts for complete-group CV training sets."""
from __future__ import annotations

import errno
import shutil
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import batched
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from phenoradar.resource_budget import memory_budget

if TYPE_CHECKING:
    from phenoradar.amino_acid import AlignmentOG, AlignmentStore

GroupSelection = tuple[bool, tuple[int, ...]]


@dataclass
class GroupPresenceCache:
    path: Path
    groups: tuple[frozenset[str], ...]
    weighted: bool
    dtype: np.dtype
    entries: dict[str, tuple[int, int]]

    def selection(self, species: list[str]) -> GroupSelection | None:
        members = frozenset(species)
        if len(members) != len(species):
            return None
        included = tuple(i + 1 for i, group in enumerate(self.groups) if group <= members)
        if sum(len(self.groups[i - 1]) for i in included) != len(members):
            return None
        excluded = tuple(i for i in range(1, len(self.groups) + 1) if i not in included)
        return (True, excluded) if len(excluded) < len(included) else (False, included)

    def counts(self, og: AlignmentOG, selection: GroupSelection,
               weighted: bool) -> np.ndarray | None:
        entry = self.entries.get(og.orthogroup)
        if entry is None or self.weighted != weighted:
            return None
        offset, width = entry
        if not width:
            return np.zeros(0, dtype=np.int32)
        subtract, indices = selection
        values = np.memmap(self.path, mode="r", offset=offset, dtype=self.dtype,
                           shape=(len(self.groups) + 1, width))
        if subtract:
            result = np.array(values[0], dtype=np.int32)
            for i in indices:
                result -= values[i]
        else:
            result = np.zeros(width, dtype=np.int32)
            for i in indices:
                result += values[i]
        return result

    @classmethod
    def build(cls, store: AlignmentStore, path: Path, groups: tuple[frozenset[str], ...],
              weighted: bool, min_fraction: float, train_sets: list[list[str]],
              n_jobs: int) -> GroupPresenceCache | None:
        n_species = sum(map(len, groups))
        if not groups or not all(groups) or n_species != len(frozenset().union(*groups)):
            return None
        dtype = np.dtype(np.uint16 if n_species <= np.iinfo(np.uint16).max else np.int32)
        cache = cls(path, groups, weighted, dtype, {})
        group_lists = [sorted(group) for group in groups]
        planned = {}
        for training in train_sets:
            selection = cache.selection(training)
            if selection is None:
                continue
            members = frozenset(training)
            mask = tuple(int(group <= members) for group in groups)
            planned[mask] = int(np.ceil(min_fraction * len(training)))
        # Building the cache reads each group's presence once. It is useful
        # when there are more distinct complete-group fits than those reads.
        if len(planned) <= len(groups):
            return None
        masks = np.asarray(list(planned), dtype=np.int32)
        required = np.asarray(list(planned.values()), dtype=np.int32)

        def eligible(og: AlignmentOG) -> bool:
            # Match the cheap orthogroup-level coverage gate before building site counts.
            available = np.array([sum(s in og.species_rows for s in names)
                                  for names in group_lists], dtype=np.int32)
            return bool(og.width and np.any(masks @ available >= required))

        ogs = [og for og in store.ogs.values() if eligible(og)]
        if not ogs:
            return None
        row_bytes = (len(groups) + 1) * dtype.itemsize
        largest = max(og.width for og in ogs) * row_bytes
        # Bound both queued arrays and the scratch needed for the group cache
        # and any not-yet-created packed presence extents.
        working_memory = memory_budget() // 4
        if 2 * largest > working_memory:
            return None
        workers = max(1, min(n_jobs, working_memory // (2 * largest)))
        scratch = sum(og.width * row_bytes for og in ogs)
        scratch += sum(og.width * ((len(og.mask_rows) + 7) // 8) for og in ogs
                       if (og.orthogroup, weighted) not in store._site_presence.entries)
        if scratch + 64 * 1024**2 > shutil.disk_usage(path.parent).free:
            return None

        def prepare(og: AlignmentOG) -> tuple[str, np.ndarray]:
            values = np.empty((len(groups) + 1, og.width), dtype=dtype)
            for index, names in enumerate(group_lists, 1):
                values[index] = store.call_counts(og, names, weighted=weighted)
            values[0] = values[1:].sum(axis=0, dtype=np.int32)
            return og.orthogroup, values

        try:
            with path.open("wb") as handle, ThreadPoolExecutor(max_workers=workers) as executor:
                for batch in batched(ogs, 2 * workers):
                    for name, values in executor.map(prepare, batch):
                        offset = handle.tell()
                        handle.write(memoryview(values))
                        cache.entries[name] = offset, values.shape[1]
        except OSError as exc:
            if exc.errno not in (errno.ENOSPC, errno.EDQUOT):
                raise
            path.unlink(missing_ok=True)
            return None
        return cache
