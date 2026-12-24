"""HTML cleaning shared by the small adapters."""

from __future__ import annotations

from bs4 import Comment, NavigableString, Tag

_BLOCK_TAGS = frozenset({"div", "li", "ol", "p", "table", "td", "tr", "ul"})


def block_lines(element: Tag) -> list[str]:
    """The text of an element, one line per block, with whitespace collapsed.

    Only layout goes: runs of spaces, ``&nbsp;`` spacer paragraphs and comments.
    Text sitting loose between blocks counts as a line of its own, because the
    parser ends a ``<p>`` at any ``<ul>`` inside it and strands what follows.
    """
    lines: list[str] = []
    pieces: list[str] = []

    def end_line() -> None:
        line = " ".join("".join(pieces).split())
        if line:
            lines.append(line)
        pieces.clear()

    def walk(node: Tag) -> None:
        for child in node.children:
            if isinstance(child, Comment):
                continue
            if isinstance(child, NavigableString):
                pieces.append(child)
            elif child.name == "br":
                end_line()
            elif child.name in _BLOCK_TAGS:
                end_line()
                walk(child)
                end_line()
            else:
                walk(child)

    walk(element)
    end_line()
    return lines
