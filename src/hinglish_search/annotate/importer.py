"""Import queries from a Google Form, so friends can contribute without running anything.

A form's CSV export is cumulative, so people will import the same file again next
week. Rows already in the set are skipped quietly, which makes that safe. Rows that
break a rule are skipped loudly, with their line number.

Only the columns named here are ever read. A form may also collect email addresses
or a timestamp, and those must not reach the set.
"""

from __future__ import annotations

import csv
import io
from dataclasses import dataclass, field

from hinglish_search.annotate.store import Refused, Store
from hinglish_search.annotate.writing import (
    TAG_LABELS,
    Duplicate,
    check_text,
    clean_pseudonym,
    new_query,
    refuse_duplicate,
)
from hinglish_search.schema import Query
from hinglish_search.testset import QUERIES_NAME

_QUERY_HINTS = ("query", "search")
_WRITER_HINTS = ("writer", "pseudonym")
_TAG_HINTS = ("tags",)
_GRANT_HINTS = ("grant", "cc by", "licence", "license", "consent")

_NOT_TICKED = {"", "no", "n", "false", "0"}
_TAG_BY_LABEL = {label.casefold(): tag for tag, label in TAG_LABELS.items()}


@dataclass
class ImportReport:
    added: int = 0
    already_in_set: int = 0
    blank: int = 0
    rejected: list[str] = field(default_factory=list)  # "line 7: why"

    def summary(self) -> str:
        counts = (
            f"Added {self.added}, already in the set {self.already_in_set}, "
            f"blank {self.blank}, rejected {len(self.rejected)}."
        )
        return "\n".join([counts, *self.rejected])


def _find_column(headers: list[str], hints: tuple[str, ...]) -> str | None:
    for header in headers:
        if any(hint in header.casefold() for hint in hints):
            return header
    return None


def _tags_from_cell(cell: str) -> list[str]:
    """Read a form's tick boxes, whose answers arrive joined in one cell."""
    tags = []
    for part in cell.split(","):
        name = part.strip()
        if name:
            tags.append(_TAG_BY_LABEL.get(name.casefold(), name))
    return tags


def _take_row(
    store: Store,
    written: list[Query],
    writer_cell: str,
    query_cell: str,
    tags_cell: str,
    grant_ticked: bool,
    grants_held: bool,
) -> None:
    """Add one row, or raise ``Refused`` naming the reason."""
    writer = clean_pseudonym(writer_cell)
    text = check_text(query_cell)
    refuse_duplicate(written, text)
    query = new_query(written, writer, text, _tags_from_cell(tags_cell))
    if grants_held:
        store.record_grant(writer, via="held")
    elif grant_ticked:
        store.record_grant(writer, via="form")
    store.require_grant(writer)
    store.append(QUERIES_NAME, query)
    written.append(query)


def import_csv(store: Store, content: str, grants_held: bool = False) -> ImportReport:
    """Add a form's rows to the set.

    ``grants_held`` says the owner holds a written CC BY 4.0 grant from every writer
    in the file. Without it, each writer needs a ticked grant column in the file or
    a grant already on record.
    """
    reader = csv.DictReader(io.StringIO(content.lstrip("\ufeff"), newline=""))
    headers = list(reader.fieldnames or [])
    writer_column = _find_column(headers, _WRITER_HINTS)
    others = [header for header in headers if header != writer_column]
    query_column = _find_column(others, _QUERY_HINTS)
    if writer_column is None or query_column is None:
        raise Refused(f"The CSV needs a query and a writer column. Found: {headers}")
    tags_column = _find_column(others, _TAG_HINTS)
    grant_column = _find_column(others, _GRANT_HINTS)

    report = ImportReport()
    with store.locked():
        store.require_writing()
        written = store.written()
        for row in reader:
            query_cell = row[query_column] or ""
            if not query_cell.strip():
                report.blank += 1
                continue
            grant_cell = row[grant_column] or "" if grant_column else ""
            try:
                _take_row(
                    store,
                    written,
                    row[writer_column] or "",
                    query_cell,
                    row[tags_column] or "" if tags_column else "",
                    grant_cell.strip().casefold() not in _NOT_TICKED,
                    grants_held,
                )
            except Duplicate:
                report.already_in_set += 1
            except Refused as problem:
                report.rejected.append(f"line {reader.line_num}: {problem}")
            else:
                report.added += 1
    return report
