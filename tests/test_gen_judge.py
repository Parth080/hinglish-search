import json

import pytest

from hinglish_search.gen.judge import (
    JudgeReply,
    Judgment,
    build_messages,
    control_partner,
    filter_rows,
    judge_run,
    summarize,
    verdicts_in_order,
)
from hinglish_search.gen.ollama import ChatReply
from hinglish_search.gen.prompts import MAX_DOC_CHARS
from hinglish_search.schema import Doc, TrainQuery, read_jsonl


def doc(doc_id: str, source: str = "tax", text: str = "Refunds arrive in 30 days.") -> Doc:
    return Doc(
        doc_id=doc_id,
        source_id=source,
        domain="tax",
        lang="en",
        title=f"Title {doc_id}",
        text=text,
        url=f"https://example.gov.in/{doc_id}",
        group_id=doc_id,
        split="train",
    )


def row(doc_id: str, text: str) -> TrainQuery:
    return TrainQuery(
        text=text, doc_id=doc_id, style="casual", generator="gen@1", prompt_version="v1"
    )


class FakeClient:
    """Answers from a script: a function of (document id, query texts) to verdicts."""

    def __init__(self, decide):
        self.decide = decide
        self.calls: list[tuple[str, list[str]]] = []

    def model_digest(self, model: str) -> str:
        return "sha256:abcdef0123456789"

    def chat(self, model, messages, response_model, options):
        user = messages[-1]["content"]
        doc_id = user.split("Title ", 1)[1].split("\n", 1)[0]
        texts = [
            line.split(". ", 1)[1]
            for line in user.splitlines()
            if line[:1].isdigit() and ". " in line
        ]
        self.calls.append((doc_id, texts))
        verdicts = self.decide(doc_id, texts)
        parsed = response_model.model_validate(
            {"verdicts": [{"n": i, "verdict": v} for i, v in enumerate(verdicts, 1)]}
        )
        return ChatReply(parsed=parsed, seconds=0.1, prompt_tokens=1, output_tokens=1)


def test_prompt_numbers_queries_and_cuts_the_document_like_the_generator():
    long_doc = doc("d1", text="x" * (MAX_DOC_CHARS * 2))
    messages = build_messages(long_doc, ["refund kab aayega", "pan card kho gaya"])
    user = messages[-1]["content"]
    assert "1. refund kab aayega\n2. pan card kho gaya" in user
    assert "x" * (MAX_DOC_CHARS + 10) not in user


def test_verdicts_come_back_in_query_order():
    reply = JudgeReply.model_validate(
        {"verdicts": [{"n": 2, "verdict": "no"}, {"n": 1, "verdict": "yes"}]}
    )
    assert verdicts_in_order(reply, 2) == ["yes", "no"]


@pytest.mark.parametrize(
    "items",
    [
        [{"n": 1, "verdict": "yes"}],
        [{"n": 1, "verdict": "yes"}, {"n": 1, "verdict": "no"}],
        [{"n": 1, "verdict": "yes"}, {"n": 2, "verdict": "no"}, {"n": 3, "verdict": "no"}],
    ],
)
def test_a_reply_that_skips_repeats_or_invents_a_query_is_refused(items):
    with pytest.raises(ValueError):
        verdicts_in_order(JudgeReply.model_validate({"verdicts": items}), 2)


def test_controls_pair_documents_from_the_same_source_and_never_themselves():
    docs = {d.doc_id: d for d in [doc("a"), doc("b"), doc("c"), doc("z", source="pib")]}
    partner = control_partner(list(docs), docs)
    assert partner["a"] == "b" and partner["b"] == "c" and partner["c"] == "a"
    assert partner["z"] != "z"
    assert all(shown != source for shown, source in partner.items())


def test_run_writes_real_and_control_verdicts_and_resumes(tmp_path):
    docs = {d.doc_id: d for d in [doc("a"), doc("b")]}
    rows = [row("a", "refund kab"), row("a", "refund status"), row("b", "pan card")]
    # The judge says yes only when the query was written for the document shown.
    own = {"a": {"refund kab", "refund status"}, "b": {"pan card"}}
    client = FakeClient(lambda d, texts: ["yes" if t in own[d] else "no" for t in texts])
    out = tmp_path / "verdicts.jsonl"

    counts = judge_run(rows, docs, client, "judge:1b", out, controls=True)
    assert counts[("real", "yes")] == 3
    assert counts[("control", "no")] == 3

    written = read_jsonl(out, Judgment)
    assert {(j.doc_id, j.query_doc_id) for j in written if j.control} == {("a", "b"), ("b", "a")}
    assert all(j.judge == "judge:1b@abcdef012345" for j in written)

    calls = len(client.calls)
    judge_run(rows, docs, client, "judge:1b", out, controls=True)
    assert len(client.calls) == calls  # nothing judged twice


def test_a_page_cut_off_mid_write_is_judged_again(tmp_path):
    docs = {d.doc_id: d for d in [doc("a"), doc("b")]}
    rows = [row("a", "a1"), row("a", "a2"), row("b", "b1"), row("b", "b2")]
    client = FakeClient(lambda d, texts: ["yes"] * len(texts))
    out = tmp_path / "verdicts.jsonl"
    judge_run(rows, docs, client, "judge:1b", out)
    lines = out.read_text().splitlines()
    # Keep page a whole, keep half of page b, and leave a broken line as a crash would.
    b_lines = [line for line in lines if '"doc_id":"b"' in line]
    a_lines = [line for line in lines if '"doc_id":"a"' in line]
    out.write_text("\n".join([*a_lines, b_lines[0]]) + '\n{"doc_id": "b", "tex')

    client.calls.clear()
    judge_run(rows, docs, client, "judge:1b", out)
    assert [doc_id for doc_id, _ in client.calls] == ["b"]
    written = read_jsonl(out, Judgment)
    assert sorted((j.doc_id, j.text) for j in written) == [
        ("a", "a1"),
        ("a", "a2"),
        ("b", "b1"),
        ("b", "b2"),
    ]


def test_a_bad_reply_is_retried_then_fails_loudly(tmp_path):
    client = FakeClient(lambda d, texts: ["yes"])  # always one verdict short
    with pytest.raises(ValueError, match="missing"):
        judge_run(
            [row("a", "x"), row("a", "y")], {"a": doc("a")}, client, "j", tmp_path / "v.jsonl"
        )
    assert len(client.calls) == 3


def judgment(text: str, judge: str, verdict: str, control: bool = False) -> Judgment:
    return Judgment(
        doc_id="a",
        query_doc_id="a",
        text=text,
        generator="gen@1",
        judge=judge,
        judge_prompt_version="j1",
        control=control,
        verdict=verdict,
    )


def test_filter_needs_a_yes_from_every_judge():
    rows = [row("a", "both yes"), row("a", "one partly"), row("a", "one judge only")]
    judgments = [
        judgment("both yes", "j1", "yes"),
        judgment("both yes", "j2", "yes"),
        judgment("one partly", "j1", "yes"),
        judgment("one partly", "j2", "partly"),
        judgment("one judge only", "j1", "yes"),
        judgment("both yes", "j1", "no", control=True),  # controls never decide
    ]
    kept, reasons = filter_rows(rows, judgments)
    assert [r.text for r in kept] == ["both yes"]
    assert reasons == {"kept": 1, "rejected": 1, "not judged by every judge": 1}


def test_summary_separates_real_pairs_from_controls():
    report = summarize(
        [
            judgment("q1", "j1", "yes"),
            judgment("q2", "j1", "no"),
            judgment("q3", "j1", "no", control=True),
        ]
    )
    assert report["j1"]["real"] == {"n": 2, "yes": 0.5, "partly": 0.0, "no": 0.5}
    assert report["j1"]["control"]["no"] == 1.0
    json.dumps(report)
