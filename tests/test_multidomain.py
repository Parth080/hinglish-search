import re
from pathlib import Path

import numpy as np
import pytest
from experiments.controlled.controls import summary
from experiments.multidomain.collect import DOMAINS, Entry, Submission, progress, receive
from pydantic import ValidationError

from hinglish_search.annotate.store import Refused, StageError, Store
from hinglish_search.gen.clean import load_protected_texts
from hinglish_search.schema import write_jsonl
from hinglish_search.testset import freeze_queries


@pytest.fixture
def packet():
    return Submission(
        writer="panda",
        consent=True,
        independent=True,
        entries=[Entry(text="train kab aayegi", domain="travel", tags=["code_mixed"])],
    )


def test_import_and_freeze(tmp_path, packet):
    folder = tmp_path / "testset"
    store = Store(folder / "multidomain")
    assert receive(store, packet) == 1
    assert receive(store, packet) == 0
    assert store.granted() == {"panda"}
    (q,) = store.queries()
    assert q.domain == "travel" and q.provenance == "human" and q.split is None
    assert "code_mixed" in q.tags
    assert progress(store)["by_domain"]["travel"] == {"count": 1, "remaining": 49, "writers": 1}
    proxy = tmp_path / "proxy"
    write_jsonl(proxy / "queries.jsonl", [q.model_copy(update={"text": "proxy"})])
    with pytest.raises(ValueError, match="testset"):
        load_protected_texts(folder, proxy)
    write_jsonl(folder / "queries.jsonl", [q.model_copy(update={"text": "primary"})])
    write_jsonl(
        store.directory / "no_answer.jsonl",
        [q.model_copy(update={"query_id": "x", "text": "unanswered"})],
    )
    assert set(load_protected_texts(folder, proxy)["testset"]) == {"primary", "unanswered", q.text}
    freeze_queries("unit", store.directory)
    with pytest.raises(StageError):
        receive(store, packet)


@pytest.mark.parametrize("field", ["consent", "independent"])
def test_attestation(tmp_path, packet, field):
    with pytest.raises(ValidationError):
        Submission.model_validate({**packet.model_dump(), field: "yes"})
    with pytest.raises(Refused):
        receive(Store(tmp_path), packet.model_copy(update={field: False}))


@pytest.mark.parametrize(
    "bad",
    [Entry(domain="unknown", text="test"), Entry(domain="travel", text="private@example.com")],
)
def test_bad_packet_does_not_partially_import(tmp_path, packet, bad):
    store = Store(tmp_path)
    packet.entries.append(bad)
    with pytest.raises(Refused):
        receive(store, packet)
    assert not store.written() and not store.granted()


def test_writer_sheet_matches_domains():
    page = (Path(__file__).parents[1] / "experiments/multidomain/write.html").read_text()
    assert tuple(re.findall(r'<option value="(\w+)">', page)) == DOMAINS


def test_domain_scores_keep_cross_domain_distractors():
    facts = [{"brand": x, "family": x} for x in ("a", "b")]
    scores = np.zeros((2, 6, 2, 3))
    scores[:, :, 1, :] = 1
    report = summary(scores, facts)
    assert report["overall"]["chat"]["top1"] == 0.5
    assert report["by_family"]["a"]["chat"] == 0
    assert report["by_family"]["b"]["chat"] == 1
