"""Give each writer a random set of situations, and bring their Google Form answers in.

Every writer gets the same number of situations, none of them twice. Each situation
goes to two or three writers, so the same need is written in several people's words.
The split comes from a seed that is saved next to it, so anyone can reproduce it.

Each writer has their own Google Form (one per writer code A to E). The form shows
only their situations, two boxes per situation, and a pseudonym and grant at the top.
The forms are created by a script the owner runs once. Their answers are imported
with ``import_form``, which checks every row against the writer's own situations.
"""

from __future__ import annotations

import csv
import io
import json
import random
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from hinglish_search.annotate.store import Refused, Store
from hinglish_search.annotate.topics import TOPICS, Topic, topic_by_id
from hinglish_search.annotate.writing import Duplicate, add_query, clean_pseudonym
from hinglish_search.paths import TESTSET_DIR

WRITER_CODES: tuple[str, ...] = ("A", "B", "C", "D", "E")
PER_WRITER = 50
PAGE_SIZE = 10  # situations per page of a form
ALLOCATION_NAME = "allocation.json"
FORMS_DIR_NAME = "forms"

PSEUDONYM_TITLE = "Your pseudonym (one made-up word, the same every time)"
GRANT_TITLE = "CC BY 4.0 grant (required)"
GRANT_CHOICE = "I agree: my questions are CC BY 4.0, credited to my pseudonym"

_ITEM = re.compile(r"^\[(?P<topic>[a-z0-9-]+)\] question (?P<n>[12])$")


class AllocationError(Exception):
    pass


def allocate(
    topic_ids: list[str],
    seed: int,
    writers: tuple[str, ...] = WRITER_CODES,
    per_writer: int = PER_WRITER,
) -> dict[str, list[str]]:
    """Random, fixed by ``seed``: each writer gets ``per_writer`` distinct situations.

    Each situation is given to two or three writers. The total of ``len(writers) *
    per_writer`` places must sit between two and three times the number of situations.
    """
    ids = sorted(topic_ids)
    places = len(writers) * per_writer
    extra = places - 2 * len(ids)  # situations that go to three writers
    if not 0 <= extra <= len(ids):
        raise AllocationError(
            f"{places} places cannot give each of {len(ids)} situations two or three writers."
        )
    rng = random.Random(seed)
    rng.shuffle(ids)
    remaining = {topic: (3 if index < extra else 2) for index, topic in enumerate(ids)}
    assignment: dict[str, list[str]] = {}
    for code in writers:
        candidates = [topic for topic, count in remaining.items() if count > 0]
        # Most remaining places first keeps the counts even; a random tie-break spreads them.
        candidates.sort(key=lambda topic: (-remaining[topic], rng.random()))
        picked = candidates[:per_writer]
        if len(picked) < per_writer:
            raise AllocationError(f"Could not fill writer {code}. Try another seed.")
        for topic in picked:
            remaining[topic] -= 1
        assignment[code] = sorted(picked)
    if any(remaining.values()):
        raise AllocationError("Some places were left unfilled. Try another seed.")
    return assignment


def allocation_path(data_dir: Path = TESTSET_DIR) -> Path:
    return data_dir / ALLOCATION_NAME


def write_allocation(data_dir: Path, seed: int) -> dict:
    path = allocation_path(data_dir)
    if path.exists():
        raise Refused(
            f"{path} already exists. Delete it by hand if you really mean to redo the split."
        )
    assignment = allocate([topic.topic_id for topic in TOPICS], seed)
    record = {"seed": seed, "per_writer": PER_WRITER, "assignment": assignment}
    data_dir.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return record


def read_allocation(data_dir: Path = TESTSET_DIR) -> dict[str, list[str]]:
    path = allocation_path(data_dir)
    if not path.exists():
        raise Refused("Run the split first: hs annotate allocate.")
    return json.loads(path.read_text(encoding="utf-8"))["assignment"]


def coverage_counts(assignment: dict[str, list[str]]) -> dict[str, int]:
    """How many writers each situation went to."""
    counts: dict[str, int] = {topic.topic_id: 0 for topic in TOPICS}
    for topics in assignment.values():
        for topic_id in topics:
            counts[topic_id] += 1
    return counts


INTRO = (
    "Think of a real need, the way you would search for it on your phone. "
    "For each situation, write TWO different questions: two different real needs, "
    "not the same question twice. Type as you normally do, with your usual mix of Hindi "
    "and English in English letters. Keep your typos. Do not use any AI, do not paste, "
    "and do not look anything up first. Leave out phone, account and ID numbers. "
    "Leave a box empty if a situation does not feel real to you."
)


def _hints_text(hints: tuple[str, ...]) -> str:
    lines = ["It could be something like:"] + [f"- {hint}" for hint in hints]
    return "\n".join(
        [*lines, "...or anything like it that really happened to you or someone you know."]
    )


def apps_script(assignment: dict[str, list[str]], title_prefix: str = "Hinglish Search") -> str:
    """A Google Apps Script that creates one form per writer code. The owner runs it once."""
    sets = {}
    for code, topic_ids in assignment.items():
        items = []
        for topic_id in topic_ids:
            topic: Topic = topic_by_id(topic_id)
            items.append({"id": topic.topic_id, "prompt": topic.prompt, "hints": list(topic.hints)})
        sets[code] = items
    return f"""// Creates one Google Form per writer. Run createAllForms() once from script.google.com.
// Each form asks only for that writer's situations. Nothing is shared automatically.
const TITLE_PREFIX = {json.dumps(title_prefix)};
const INTRO = {json.dumps(INTRO)};
const PSEUDONYM_TITLE = {json.dumps(PSEUDONYM_TITLE)};
const GRANT_TITLE = {json.dumps(GRANT_TITLE)};
const GRANT_CHOICE = {json.dumps(GRANT_CHOICE)};
const PAGE_SIZE = {PAGE_SIZE};
const SETS = {json.dumps(sets, ensure_ascii=False, indent=1)};

function hintsText(hints) {{
  const lines = ['It could be something like:'].concat(hints.map((hint) => '- ' + hint));
  return lines.concat(['...or anything like it that really happened to you or someone you know.']).join('\\n');
}}

function buildForm(code, items) {{
  const form = FormApp.create(TITLE_PREFIX + ' · writer ' + code);
  form.setDescription(INTRO);
  form.setCollectEmail(false);
  form.setLimitOneResponsePerUser(false);
  form.addTextItem().setTitle(PSEUDONYM_TITLE).setRequired(true);
  form.addMultipleChoiceItem().setTitle(GRANT_TITLE).setChoiceValues([GRANT_CHOICE]).setRequired(true);
  items.forEach((item, index) => {{
    if (index % PAGE_SIZE === 0) {{
      const last = Math.min(index + PAGE_SIZE, items.length);
      form.addPageBreakItem().setTitle('Situations ' + (index + 1) + ' to ' + last + ' of ' + items.length);
    }}
    form.addSectionHeaderItem()
      .setTitle((index + 1) + '. ' + item.prompt)
      .setHelpText(hintsText(item.hints));
    [1, 2].forEach((n) => {{
      form.addParagraphTextItem().setTitle('[' + item.id + '] question ' + n).setRequired(false);
    }});
  }});
  Logger.log('writer ' + code + ' | open: ' + form.getPublishedUrl() + ' | edit: ' + form.getEditUrl());
  return form;
}}

function createAllForms() {{
  Object.keys(SETS).forEach((code) => buildForm(code, SETS[code]));
}}
"""


@dataclass
class FormReport:
    writer: str
    submissions: int = 0
    added: int = 0
    already_in_set: int = 0
    blank: int = 0
    rejected: list[str] = field(default_factory=list)

    def summary(self) -> str:
        counts = (
            f"Writer {self.writer}: {self.submissions} submission(s). Added {self.added}, "
            f"already in the set {self.already_in_set}, blank {self.blank}, "
            f"rejected {len(self.rejected)}."
        )
        return "\n".join([counts, *self.rejected])


def _column(headers: list[str], start: str) -> str | None:
    return next((header for header in headers if header.startswith(start)), None)


def _when(value: str) -> datetime:
    for pattern in ("%m/%d/%Y %H:%M:%S", "%m/%d/%Y %H:%M"):
        try:
            return datetime.strptime(value.strip(), pattern)
        except ValueError:
            continue
    return datetime.min


def import_form(
    store: Store, code: str, content: str, assignment: dict[str, list[str]]
) -> FormReport:
    """Import one writer's form export. Only that writer's situations are accepted.

    If a person submitted more than once, only their latest submission counts. The
    others are reported, so nothing is added twice by accident.
    """
    if code not in assignment:
        raise Refused(f"There is no writer {code}. Codes are {', '.join(assignment)}.")
    allowed = set(assignment[code])
    report = FormReport(writer=code)
    rows = list(csv.DictReader(io.StringIO(content)))
    if not rows:
        return report
    headers = list(rows[0].keys())
    pseudonym_column = _column(headers, "Your pseudonym")
    grant_column = _column(headers, "CC BY 4.0 grant")
    timestamp_column = _column(headers, "Timestamp")
    if pseudonym_column is None or grant_column is None:
        raise Refused("This is not a writer form export: the pseudonym or grant column is missing.")
    question_columns = {}
    for header in headers:
        match = _ITEM.match(header)
        if match:
            question_columns[(match["topic"], int(match["n"]))] = header

    if timestamp_column:
        rows.sort(key=lambda row: _when(row[timestamp_column]))
    latest: dict[str, dict] = {}
    for row in rows:
        report.submissions += 1
        try:
            name = clean_pseudonym(row[pseudonym_column])
        except Refused as error:
            report.rejected.append(f"a submission with an invalid pseudonym: {error}")
            continue
        latest[name] = row  # the last one in time wins
    if len(rows) > len(latest):
        report.rejected.append(
            f"{len(rows) - len(latest)} earlier submission(s) ignored: a person may submit only once."
        )

    for name, row in latest.items():
        if not row[grant_column].strip():
            report.rejected.append(f"{name}: the grant tick box is empty, so nothing was added.")
            continue
        with store.locked():
            store.record_grant(name, via="form")
        for (topic_id, number), column in sorted(question_columns.items()):
            text = row[column].strip()
            if not text:
                report.blank += 1
                continue
            if topic_id not in allowed:
                report.rejected.append(
                    f"{name}: '{topic_id}' is not one of writer {code}'s situations."
                )
                continue
            try:
                add_query(store, name, text, topic_id=topic_id)
                report.added += 1
            except Duplicate:
                report.already_in_set += 1
            except Refused as error:
                report.rejected.append(f"{name}, {topic_id} question {number}: {error}")
    return report
