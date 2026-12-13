import json
import math

import pytest

from hinglish_search.eval import public
from hinglish_search.gen.clean import load_protected_texts
from hinglish_search.schema import Query, write_jsonl
from hinglish_search.serve.encoder import OnnxEncoder
from test_serve_helpers import write_word_model


def test_bharat_cli_and_training_guard(tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    (data / "indic_cross_script.jsonl").write_text(
        '{"query":"refund kab","query_devanagari":"कब","passage":"refund"}\n'
        '{"query":"cancel","passage":"flight"}\n'
    )
    model = write_word_model(tmp_path / "model")
    proxy = tmp_path / "proxy"
    monkeypatch.setattr(public, "PROXY_DIR", proxy)
    args = ["bharat", str(model), "--local", str(tmp_path), "--output", str(tmp_path / "results")]
    with pytest.raises(ValueError, match="size changed"):
        public.main(args)
    monkeypatch.setitem(public.COUNTS, "bharat", (2, 2))
    public.main(args)
    result = json.loads(next((tmp_path / "results").rglob("*.json")).read_text())
    assert result["overall"]["top1"] == 1
    assert result["hit_at_5"] == 1
    assert not result["publishable"]
    assert not list(proxy.rglob("qrels.jsonl"))
    write_jsonl(
        tmp_path / "human" / "queries.jsonl", [Query(query_id="1", text="test", provenance="human")]
    )
    assert load_protected_texts(tmp_path / "human", proxy)["proxy"] == ["refund kab", "cancel"]


@pytest.mark.parametrize("lang", ["hinglish", "hindi", "english"])
def test_beir_preserves_partial_credit(tmp_path, lang):
    (tmp_path / "corpus.jsonl").write_text(
        '{"_id":"a","text":"flight"}\n{"_id":"b","text":"refund"}\n'
    )
    (tmp_path / f"queries_{lang}.jsonl").write_text('{"_id":"q","text":"refund"}\n')
    labels = tmp_path / f"qrels_{lang}.tsv"
    labels.write_text("query-id\tcorpus-id\tscore\nq\ta\t2\nq\tb\t1\n")
    task = public.load_task(lang, tmp_path)
    result = public.evaluate(task, OnnxEncoder(write_word_model(tmp_path / "model")))
    discount = 1 / math.log2(3)
    assert result["overall"]["ndcg"] == pytest.approx((1 + 3 * discount) / (3 + discount))
    assert result["overall"]["top1"] == 1
    labels.write_text(labels.read_text() + "q\ta\t2\n")
    with pytest.raises(ValueError, match="Duplicate"):
        public.load_task(lang, tmp_path)


@pytest.mark.parametrize("gold", [{}, {"q": {"a": 1}}, {"q": {"missing": 2}}, {"q": {"a": 3}}])
def test_invalid_judgments_are_rejected(gold):
    with pytest.raises(ValueError):
        public.Task({"a": "text"}, {"q": "question"}, gold).validate()
