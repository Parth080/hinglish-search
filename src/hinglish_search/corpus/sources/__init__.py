"""Source adapters. Each module here describes one source and collects its documents.

An adapter module defines a module-level ``ADAPTER``. Discovery is automatic, so
adding a source means adding one file. ``ENABLED_BY_DEFAULT`` in ``configs`` terms
lives on the adapter: a source only joins the corpus if its licence has been read
and recorded, so sources with unclear or restricted terms must not be enabled.
"""

from __future__ import annotations

import importlib
import pkgutil
from abc import ABC, abstractmethod
from collections.abc import Iterable

from hinglish_search.corpus.fetch import PoliteClient
from hinglish_search.schema import Doc, Source


class SourceAdapter(ABC):
    """One document source and the evidence that we may use it."""

    source: Source
    enabled_by_default: bool = True
    # Environment variables needed to run; the adapter is skipped if any is unset.
    requires_env: tuple[str, ...] = ()

    @abstractmethod
    def collect(self, client: PoliteClient) -> Iterable[Doc]:
        """Yield this source's documents. Text must stay verbatim."""


def discover_adapters() -> dict[str, SourceAdapter]:
    """Find every adapter module in this package, keyed by source id."""
    adapters: dict[str, SourceAdapter] = {}
    for module_info in pkgutil.iter_modules(__path__):
        if module_info.name.startswith("_"):
            continue
        module = importlib.import_module(f"{__name__}.{module_info.name}")
        adapter = getattr(module, "ADAPTER", None)
        if adapter is None:
            continue
        source_id = adapter.source.source_id
        if source_id in adapters:
            raise ValueError(f"two adapters claim source id {source_id}")
        adapters[source_id] = adapter
    return adapters
