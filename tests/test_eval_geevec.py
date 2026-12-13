from pathlib import Path

import pytest

from hinglish_search.eval import geevec
from hinglish_search.eval.geevec import (
    PROJECTION_KEY,
    QWEN3_CONFIG,
    TOKENIZER_FILES,
    WEIGHTS_NAME,
    plain_model_path,
    plain_state_dict,
)


class Tensor:
    """Stands in for a torch tensor, recording that it was turned into float32."""

    def __init__(self, label: str) -> None:
        self.label = label
        self.is_float32 = False

    def float(self) -> "Tensor":
        converted = Tensor(self.label)
        converted.is_float32 = True
        return converted


RAW = {
    "model.embed_tokens.weight": Tensor("embed"),
    "model.layers.0.self_attn.q_proj.weight": Tensor("q"),
    "model.layers.0.self_attn.q_proj.lora_A.coding.weight": Tensor("adapter"),
    "model.layers.0.self_attn.q_proj.lora_B.reasoning.weight": Tensor("adapter"),
    "proj_linear.weight": Tensor("projection"),
    "proj_linear.lora_A.coding.weight": Tensor("adapter"),
}


def test_state_dict_strips_the_prefix_and_drops_every_adapter() -> None:
    base, projection = plain_state_dict(RAW)
    assert set(base) == {"embed_tokens.weight", "layers.0.self_attn.q_proj.weight"}
    assert projection.label == "projection"


def test_state_dict_is_all_float32() -> None:
    base, projection = plain_state_dict(RAW)
    assert all(tensor.is_float32 for tensor in base.values())
    assert projection.is_float32


def test_projection_key_matches_the_general_route() -> None:
    assert PROJECTION_KEY in RAW


def test_stock_config_names_no_custom_class() -> None:
    assert QWEN3_CONFIG["model_type"] == "qwen3"
    assert QWEN3_CONFIG["architectures"] == ["Qwen3Model"]
    assert "auto_map" not in QWEN3_CONFIG


@pytest.fixture()
def conversions(monkeypatch: pytest.MonkeyPatch) -> list[tuple[Path, Path]]:
    done: list[tuple[Path, Path]] = []

    def convert(source: Path, target: Path) -> None:
        done.append((source, target))
        (target / "model").mkdir(parents=True)

    monkeypatch.setattr(geevec, "_convert", convert)
    return done


def test_a_local_copy_converts_once(tmp_path: Path, conversions: list) -> None:
    source = tmp_path / "copy"
    source.mkdir()
    cache = tmp_path / "cache"
    first = plain_model_path(str(source), None, cache)
    second = plain_model_path(str(source), None, cache)
    assert first == second == cache / "copy" / "model"
    assert len(conversions) == 1


def test_a_revision_keys_the_conversion(tmp_path: Path, conversions: list) -> None:
    source = tmp_path / "copy"
    source.mkdir()
    cache = tmp_path / "cache"
    assert plain_model_path(str(source), "abc", cache) == cache / "abc" / "model"
    plain_model_path(str(source), "def", cache)
    assert len(conversions) == 2


def test_a_killed_conversion_is_redone_and_never_used(tmp_path: Path, conversions: list) -> None:
    source = tmp_path / "copy"
    source.mkdir()
    leftover = tmp_path / "cache" / "abc.partial"
    (leftover / "half-written").mkdir(parents=True)
    path = plain_model_path(str(source), "abc", tmp_path / "cache")
    assert not leftover.exists()
    assert path.exists()
    assert not (tmp_path / "cache" / "abc" / "half-written").exists()


def test_a_failed_conversion_leaves_nothing_that_looks_finished(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(source: Path, target: Path) -> None:
        target.mkdir(parents=True)
        raise RuntimeError("out of disk")

    monkeypatch.setattr(geevec, "_convert", fail)
    source = tmp_path / "copy"
    source.mkdir()
    with pytest.raises(RuntimeError):
        plain_model_path(str(source), "abc", tmp_path / "cache")
    assert not (tmp_path / "cache" / "abc").exists()


def test_a_hub_download_never_fetches_repository_code(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, conversions: list
) -> None:
    import huggingface_hub

    asked: dict = {}

    def download(repo: str, revision: str, allow_patterns: list[str]) -> str:
        asked.update(repo=repo, revision=revision, patterns=allow_patterns)
        return str(tmp_path / "snapshot")

    monkeypatch.setattr(huggingface_hub, "snapshot_download", download)
    plain_model_path("geevec-ai/geevec-embeddings-1.0-lite", "abc123", tmp_path / "cache")

    assert asked["repo"] == "geevec-ai/geevec-embeddings-1.0-lite"
    assert asked["revision"] == "abc123"
    assert set(asked["patterns"]) == {WEIGHTS_NAME, *TOKENIZER_FILES}
    assert not any(pattern.endswith(".py") or "*" in pattern for pattern in asked["patterns"])
    assert conversions[0][0] == tmp_path / "snapshot"
