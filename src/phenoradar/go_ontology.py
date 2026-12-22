"""Cached GO snapshots and OrthoDB orthogroup-to-term mappings."""

from __future__ import annotations

import gzip
import os
import shutil
from collections import defaultdict
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

from phenoradar.cache_identity import cache_lock

_ROOTS = {"GO:0003674", "GO:0005575", "GO:0008150"}


@dataclass(frozen=True)
class GOTerm:
    name: str
    namespace: str
    parents: tuple[str, ...]


@dataclass(frozen=True)
class GOOntology:
    data_version: str
    terms: dict[str, GOTerm]
    aliases: dict[str, str]


def ontology_url(release: str) -> str:
    return f"https://github.com/geneontology/go-ontology/releases/download/v{release}/go-basic.obo"


def fetch_go_ontology(release: str, *, progress: Callable[[str], None] | None = None) -> Path:
    """Cache a dated go-basic.obo snapshot from the Gene Ontology project."""
    cache_home = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    path = cache_home.expanduser().resolve() / "phenoradar" / "go" / f"go-basic.{release}.obo"
    if path.is_file():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    with cache_lock(path.with_suffix(".obo.lock")):
        if path.is_file():
            return path
        if progress is not None:
            progress(f"Download Gene Ontology release {release}.")
        temporary: Path | None = None
        try:
            with NamedTemporaryFile(dir=path.parent, suffix=".part", delete=False) as handle:
                temporary = Path(handle.name)
                with urlopen(ontology_url(release), timeout=60) as response:
                    shutil.copyfileobj(response, handle)
                    length = response.headers.get("Content-Length")
                    if length is not None and handle.tell() != int(length):
                        raise ValueError("Incomplete Gene Ontology download.")
            read_ontology(temporary)
            temporary.replace(path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
    return path


def _obo_stanzas(lines: Iterable[str]) -> Iterable[tuple[str, dict[str, list[str]]]]:
    name = "header"
    fields: dict[str, list[str]] = defaultdict(list)
    keys = {
        "data-version",
        "id",
        "name",
        "namespace",
        "alt_id",
        "is_obsolete",
        "is_a",
        "relationship",
    }
    for line in lines:
        if line.startswith("["):
            yield name, fields
            name = line.strip()
            fields = defaultdict(list)
        else:
            key, _, value = line.partition(": ")
            if key in keys:
                fields[key].append(value.strip())
    yield name, fields


def read_ontology(path: Path) -> GOOntology:
    terms: dict[str, GOTerm] = {}
    aliases: dict[str, str] = {}
    version = ""
    with path.open(encoding="utf-8") as handle:
        for stanza, fields in _obo_stanzas(handle):
            if stanza == "header":
                version = fields.get("data-version", [""])[0]
            if stanza != "[Term]" or fields.get("is_obsolete") == ["true"]:
                continue
            term_id = fields["id"][0]
            parents = [value.split()[0] for value in fields["is_a"]]
            parents.extend(
                value.split()[1] for value in fields["relationship"] if value.startswith("part_of ")
            )
            terms[term_id] = GOTerm(fields["name"][0], fields["namespace"][0], tuple(parents))
            aliases.update((alias, term_id) for alias in fields["alt_id"])
    if not version or not _ROOTS.issubset(terms):
        raise ValueError(f"Expected a versioned go-basic.obo with all three GO namespaces: {path}")
    return GOOntology(version, terms, aliases)


def read_og_go_annotations(
    xrefs: Path,
    ontology: GOOntology,
    orthogroups: set[str],
) -> tuple[dict[str, set[str]], set[str]]:
    """Resolve only requested OGs and propagate is_a and part_of within each namespace."""
    lookup = {og.encode(): og for og in orthogroups}
    annotations: dict[str, set[str]] = defaultdict(set)
    unresolved: set[str] = set()

    @cache
    def ancestors(term_id: str) -> frozenset[str]:
        term = ontology.terms[term_id]
        result = {term_id} - _ROOTS
        for parent in term.parents:
            parent_term = ontology.terms.get(parent)
            if parent_term is not None and parent_term.namespace == term.namespace:
                result.update(ancestors(parent))
        return frozenset(result)

    with gzip.open(xrefs, "rb") as handle:
        for line in handle:
            raw_og, _, rest = line.partition(b"\t")
            if raw_og not in lookup:
                continue
            fields = rest.rstrip(b"\r\n").split(b"\t")
            if len(fields) != 3:
                raise ValueError(f"Malformed OrthoDB OG cross-reference: {line!r}")
            if not fields[1].startswith(b"GO:"):
                continue
            go_id = fields[1].decode("ascii")
            term_id = ontology.aliases.get(go_id, go_id)
            if term_id not in ontology.terms:
                unresolved.add(go_id)
            elif terms := ancestors(term_id):
                annotations[lookup[raw_og]].update(terms)
    return dict(annotations), unresolved
