"""The systems the benchmark scores, read from ``configs/models.yaml``.

A spec is a plain dict, because that is what ``build_retriever`` takes. Hybrid and
translate specs name other specs; ``load_specs`` replaces those names with the
specs themselves, so one dict is always enough to build a retriever.

Two rules are checked here, so that a hand edit cannot quietly break them:

* No Cohere model may appear. Its terms forbid benchmarking (see docs/DECISIONS.md).
* An API system is never open-weight, and neither is anything built on one.
  Training may only learn from open-weight rankings, and it trusts this flag.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import yaml

from hinglish_search.paths import CONFIGS

SPECS_PATH = CONFIGS / "models.yaml"
REQUIRED_FIELDS = ("name", "kind", "open_weight")
API_KINDS = frozenset({"openai", "google"})
REFERENCE_FIELDS = ("first", "second", "inner")

# Cohere's model names need not contain the word "cohere", as in "embed-v4.0".
_COHERE = re.compile(r"cohere|\bembed-(english|multilingual|v\d)", re.IGNORECASE)


def _check_required(spec: dict[str, Any]) -> None:
    missing = [field for field in REQUIRED_FIELDS if field not in spec]
    if missing:
        raise ValueError(f"spec {spec.get('name', spec)} is missing {missing}")
    if not isinstance(spec["open_weight"], bool):
        raise TypeError(f"spec {spec['name']}: open_weight must be true or false")


def _check_no_cohere(spec: dict[str, Any]) -> None:
    for value in spec.values():
        if isinstance(value, str) and _COHERE.search(value):
            raise ValueError(
                f"spec {spec['name']} uses Cohere ({value}), whose terms forbid benchmarking"
            )


def _check_open_weight(spec: dict[str, Any], by_name: dict[str, dict[str, Any]]) -> None:
    parts = [by_name[spec[field]] for field in REFERENCE_FIELDS if field in spec]
    closed = spec["kind"] in API_KINDS or any(not part["open_weight"] for part in parts)
    if closed and spec["open_weight"]:
        raise ValueError(f"spec {spec['name']} depends on an API, so open_weight must be false")


def _resolved(spec: dict[str, Any], by_name: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Copy a spec with each reference replaced by the spec it names."""
    resolved = dict(spec)
    for field in REFERENCE_FIELDS:
        if field in spec:
            resolved[field] = _resolved(by_name[spec[field]], by_name)
    return resolved


def load_specs(path: Path = SPECS_PATH) -> list[dict[str, Any]]:
    """Read and check every spec, in file order."""
    specs = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    by_name: dict[str, dict[str, Any]] = {}
    for spec in specs:
        _check_required(spec)
        _check_no_cohere(spec)
        if spec["name"] in by_name:
            raise ValueError(f"duplicate spec name: {spec['name']}")
        by_name[spec["name"]] = spec

    for spec in specs:
        unknown = [
            spec[field]
            for field in REFERENCE_FIELDS
            if field in spec and spec[field] not in by_name
        ]
        if unknown:
            raise ValueError(f"spec {spec['name']} refers to unknown specs: {unknown}")
        _check_open_weight(spec, by_name)

    return [_resolved(spec, by_name) for spec in specs]


def get_spec(name: str, path: Path = SPECS_PATH) -> dict[str, Any]:
    """The one spec with this name."""
    specs = {spec["name"]: spec for spec in load_specs(path)}
    if name not in specs:
        raise KeyError(f"no spec named {name}; known specs: {sorted(specs)}")
    return specs[name]
