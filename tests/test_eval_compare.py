from types import SimpleNamespace

import pytest

from hinglish_search.eval.compare import clusters, paired


def test_clustered_pairs_preserve_each_query_and_transitive_links():
    task = SimpleNamespace(
        queries=[SimpleNamespace(query_id=q) for q in "abcd"],
        judgments={"a": {"1": 2}, "b": {"2": 1, "3": 2}, "c": {"3": 1}, "d": {"4": 2, "3": 0}},
        doc_groups={"1": "same", "2": "same", "3": "other", "4": "different"},
    )
    assert clusters(task) == {"a": 0, "b": 0, "c": 0, "d": 1}
    base = {q: {"mrr": 0, "top1": 0} for q in "abcd"}
    tuned = base | {"d": {"mrr": 1, "top1": 1}}
    assert paired(task, base, tuned) == {
        "groups": 2,
        "delta": 0.25,
        "low": 0,
        "high": 1,
        "fixed": 1,
        "lost": 0,
    }
    with pytest.raises(ValueError, match="same nonempty"):
        paired(task, base, {})
