"""The fine-tuning path, end to end on a tiny random model."""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from pydantic import ValidationError
from sentence_transformers import SentenceTransformer
from sentence_transformers.base.sampler import NoDuplicatesBatchSampler
from sentence_transformers.sentence_transformer.losses import MultipleNegativesRankingLoss
from transformers import TrainerCallback

from hinglish_search.eval import querysets
from hinglish_search.eval.retrievers import DenseRetriever
from hinglish_search.eval.specs import get_spec
from hinglish_search.schema import doc_to_text, write_jsonl
from hinglish_search.train import finetune as finetune_module
from hinglish_search.train import selection
from hinglish_search.train.config import Prompts
from hinglish_search.train.finetune import (
    BestEpoch,
    EmbeddingSample,
    NanGuard,
    answer_safe_sampler,
    finetune,
    load_base_model,
    pick_device,
    serving_length,
    to_dataset,
    training_arguments,
    verify_saved,
)
from hinglish_search.train.prepare import TrainRow
from hinglish_search.train.safety import NanEmbeddingError
from test_train_support import (
    SERVE_LENGTH,
    TRAIN_LENGTH,
    build_tiny_model,
    make_doc,
    tiny_config,
    tiny_spec,
    write_dev_and_test,
    write_query_set,
)


@pytest.fixture(scope="module")
def tiny_model(tmp_path_factory) -> str:
    return build_tiny_model(tmp_path_factory.mktemp("tiny"))


class StubEnglishEvaluator:
    """Stands in for NanoBEIR, whose data would need a download."""

    primary_metric = "ndcg"

    def __call__(self, model) -> dict[str, float]:
        return {"ndcg": 0.5}


def corpus() -> list:
    return [
        make_doc("doc-a", "refund takes four weeks"),
        make_doc("doc-b", "pan card reissue steps"),
        make_doc("doc-c", "air ticket refund rules"),
        make_doc("doc-d", "filing a return online"),
        make_doc("doc-e-hi", "रिफंड चार सप्ताह में आता है"),
    ]


def row_for(doc, negative, anchor: str) -> TrainRow:
    return TrainRow(
        anchor=anchor,
        positive=doc_to_text(doc),
        doc_id=doc.doc_id,
        group_id=doc.group_id,
        negatives=[doc_to_text(negative)],
        negative_doc_ids=[negative.doc_id],
        negative_group_ids=[negative.group_id],
    )


@pytest.fixture
def project(tmp_path, tiny_model, monkeypatch):
    """A small project on disk: rows, a corpus, one proxy set and one model spec."""
    docs = corpus()
    docs_path = tmp_path / "docs.jsonl"
    write_jsonl(docs_path, docs)
    rows_path = tmp_path / "rows.jsonl"
    write_jsonl(
        rows_path,
        [
            row_for(docs[0], docs[1], "refund kab aayega"),
            row_for(docs[1], docs[2], "pan card kho gaya"),
            row_for(docs[2], docs[3], "flight refund"),
            row_for(docs[3], docs[0], "return kaise bharein"),
        ],
    )
    proxy = tmp_path / "proxy" / "one"
    write_query_set(proxy, None, "doc-a", "refund kab", "paisa kab")
    write_jsonl(proxy / "docs.jsonl", docs)

    spec = tiny_spec(tiny_model)
    monkeypatch.setattr(finetune_module, "get_spec", lambda name: spec)
    monkeypatch.setattr(finetune_module, "english_evaluator", lambda *args: StubEnglishEvaluator())
    return tmp_path


def run_tiny(project, config=None) -> dict:
    return finetune(
        config or tiny_config(),
        rows_path=project / "rows.jsonl",
        docs_path=project / "docs.jsonl",
        testset_dir=project / "testset",
        proxy_dir=project / "proxy",
        models_dir=project / "models",
        runs_dir=project / "runs",
    )


def log_lines(project) -> list[dict]:
    lines = (project / "runs" / "log.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines]


def test_a_run_saves_the_model_and_logs_it(project):
    metrics = run_tiny(project)

    assert (project / "models" / "tiny-run" / "modules.json").exists()
    assert metrics["best_epoch"] == 1.0
    assert metrics["selection_sets"] == ["one"]
    assert np.isfinite(metrics["train_loss"])
    [line] = log_lines(project)
    assert line["status"] == "ok"
    assert line["metrics"]["best_score"] == metrics["best_score"]


def test_no_generated_model_card_lands_in_the_model(project):
    """The library's card quotes training text. The project writes its own."""
    run_tiny(project)
    assert not (project / "models" / "tiny-run" / "README.md").exists()


def test_a_run_where_no_epoch_gets_a_usable_score_fails(project, monkeypatch):
    monkeypatch.setattr(finetune_module, "selection_score", lambda *args: float("nan"))
    with pytest.raises(RuntimeError, match="no epoch produced a usable score"):
        run_tiny(project)
    assert not (project / "models" / "tiny-run").exists()


def test_work_files_do_not_outlive_the_run(project):
    run_tiny(project)
    assert not (project / "runs" / "tiny-run").exists()


def test_the_saved_model_keeps_the_prompts_and_the_serving_length(project):
    run_tiny(project)
    model = SentenceTransformer(str(project / "models" / "tiny-run"), device="cpu")
    assert model.prompts["query"] == "query: "
    assert model.prompts["document"] == "doc: "
    assert model.max_seq_length == SERVE_LENGTH


def test_training_runs_at_the_training_length_even_after_scoring(project):
    lengths = []

    class Watch(TrainerCallback):
        def on_step_begin(self, args, state, control, model=None, **kwargs):
            lengths.append(model.max_seq_length)

    run = finetune_module.SentenceTransformerTrainer

    def trainer_with_watch(*args, callbacks, **kwargs):
        return run(*args, callbacks=[Watch(), *callbacks], **kwargs)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(finetune_module, "SentenceTransformerTrainer", trainer_with_watch)
        run_tiny(project, tiny_config(epochs=2))

    assert set(lengths) == {TRAIN_LENGTH}


def test_a_run_name_in_use_is_refused(project):
    (project / "models" / "tiny-run").mkdir(parents=True)
    with pytest.raises(FileExistsError):
        run_tiny(project)


@pytest.mark.parametrize(
    ("scores", "best_epoch", "saves"), [((0.9, 0.2), 1.0, 1), ((0.2, 0.9), 2.0, 2)]
)
def test_the_best_epoch_is_kept_not_the_last(project, monkeypatch, scores, best_epoch, saves):
    feed = iter([*scores, 0.1])  # the base model is scored for the record at the end
    monkeypatch.setattr(finetune_module, "selection_score", lambda *args: next(feed))
    saved: list[str] = []
    real_save = SentenceTransformer.save_pretrained

    def count_saves(self, path, **kwargs):
        saved.append(path)
        real_save(self, path, **kwargs)

    monkeypatch.setattr(SentenceTransformer, "save_pretrained", count_saves)
    metrics = run_tiny(project, tiny_config(epochs=2))

    assert metrics["best_epoch"] == best_epoch
    assert [item["score"] for item in metrics["epochs"]] == list(scores)
    assert len(saved) == saves


def test_a_nan_during_training_fails_the_run_and_saves_nothing(project, monkeypatch):
    class Poison(TrainerCallback):
        def on_step_end(self, args, state, control, model=None, **kwargs):
            next(model.parameters()).data.fill_(float("nan"))

    run = finetune_module.SentenceTransformerTrainer

    def poisoned(*args, callbacks, **kwargs):
        return run(*args, callbacks=[Poison(), *callbacks], **kwargs)

    monkeypatch.setattr(finetune_module, "SentenceTransformerTrainer", poisoned)
    with pytest.raises(NanEmbeddingError, match="training step 1"):
        run_tiny(project)

    assert not (project / "models" / "tiny-run").exists()
    [line] = log_lines(project)
    assert line["status"] == "failed"
    assert "NanEmbeddingError" in line["error"]


def test_a_nan_after_the_last_guard_step_is_caught_on_the_reloaded_model(project, monkeypatch):
    """The final check must not rely on the checks made during training."""
    real_save = SentenceTransformer.save_pretrained

    def save_broken(self, path, **kwargs):
        real_save(self, path, **kwargs)
        weights = next(self.parameters()).data
        saved = weights.clone()
        weights.fill_(float("nan"))
        real_save(self, path, **kwargs)
        weights.copy_(saved)

    monkeypatch.setattr(SentenceTransformer, "save_pretrained", save_broken)
    with pytest.raises(NanEmbeddingError, match="reloaded model"):
        run_tiny(project)
    assert not (project / "models" / "tiny-run").exists()


def test_a_nan_loss_fails_the_run_even_with_healthy_embeddings(project, monkeypatch):
    run = finetune_module.SentenceTransformerTrainer

    class NanLossTrainer(run):
        def train(self, *args, **kwargs):
            outcome = super().train(*args, **kwargs)
            return outcome._replace(training_loss=float("nan"))

    monkeypatch.setattr(finetune_module, "SentenceTransformerTrainer", NanLossTrainer)
    with pytest.raises(NanEmbeddingError, match="training loss"):
        run_tiny(project)


def test_the_guard_checks_on_its_schedule_only(tiny_model):
    calls = []

    class Counting(EmbeddingSample):
        def embed(self, model, where):
            calls.append(where)

    guard = NanGuard(Counting(["q"], ["d"], Prompts("", ""), 2), every_steps=5)
    for step in range(1, 11):
        state = type("State", (), {"global_step": step})
        guard.on_step_end(None, state, None, model=None)
    assert calls == ["training step 5", "training step 10"]


def test_a_base_model_in_float16_is_refused(tiny_model, monkeypatch):
    half = SentenceTransformer(tiny_model, device="cpu").half()
    monkeypatch.setattr(DenseRetriever, "_load_encoder", lambda self: half)
    with pytest.raises(ValueError, match="float32"):
        load_base_model(tiny_spec(tiny_model), "cpu")


def test_the_loader_gives_float32_even_from_a_float16_checkpoint(tmp_path):
    path = build_tiny_model(tmp_path / "half")
    SentenceTransformer(path, device="cpu").half().save_pretrained(path, create_model_card=False)
    loaded = load_base_model(tiny_spec(path), "cpu")
    assert {weight.dtype for weight in loaded.parameters()} == {torch.float32}


def test_verify_saved_refuses_weights_saved_in_float16(tmp_path, tiny_model):
    sample = sample_for(good_rows())
    model = saved_copy(tiny_model, tmp_path / "saved")
    reference = sample.embed(model, "before")
    model.half().save_pretrained(str(tmp_path / "saved"), create_model_card=False)
    with pytest.raises(ValueError, match="float32"):
        verify_saved(
            tmp_path / "saved", SERVE_LENGTH, Prompts("q: ", "d: "), sample, reference, "cpu"
        )


def test_the_trainer_really_samples_with_answer_groups(project, monkeypatch):
    columns: list[list[str]] = []

    class Recording(NoDuplicatesBatchSampler):
        def __init__(self, dataset, **kwargs):
            columns.append(dataset.column_names)
            super().__init__(dataset, **kwargs)

    monkeypatch.setattr(finetune_module, "NoDuplicatesBatchSampler", Recording)
    run_tiny(project)
    assert columns
    assert all("positive_group" in names for names in columns)
    assert all("negative_group_1" in names for names in columns)


def test_precision_flags_are_off_and_a_nan_loss_is_not_hidden(tmp_path):
    rows = [row_for(*corpus()[:2], "q")]
    dataset = to_dataset(rows)
    args = training_arguments(
        tiny_config(), tmp_path, Prompts("q: ", "d: "), dataset, answer_safe_sampler(rows), "cpu"
    )
    assert args.fp16 is False
    assert args.bf16 is False
    assert args.logging_nan_inf_filter is False
    assert args.save_strategy == "no"


@pytest.mark.parametrize(
    ("device", "use_cpu", "pin_memory"),
    [("cpu", True, False), ("mps", False, False), ("cuda", False, True)],
)
def test_each_device_gets_the_right_trainer_settings(tmp_path, device, use_cpu, pin_memory):
    rows = [row_for(*corpus()[:2], "q")]
    dataset = to_dataset(rows)
    args = training_arguments(
        tiny_config(), tmp_path, Prompts("", ""), dataset, answer_safe_sampler(rows), device
    )
    assert args.use_cpu is use_cpu
    assert args.dataloader_pin_memory is pin_memory


@pytest.mark.parametrize(
    ("cuda", "mps", "expected"),
    [(True, True, "cuda"), (False, True, "mps"), (False, False, "cpu")],
)
def test_auto_prefers_cuda_then_mps_then_cpu(monkeypatch, cuda, mps, expected):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: mps)
    assert pick_device("auto") == expected


def test_a_named_device_is_taken_at_its_word():
    assert pick_device("cpu") == "cpu"


def test_the_prompts_reach_the_right_columns(tmp_path):
    docs = corpus()
    rows = [row_for(docs[0], docs[1], "q")]
    dataset = to_dataset(rows)
    args = training_arguments(
        tiny_config(), tmp_path, Prompts("q: ", "d: "), dataset, answer_safe_sampler(rows), "cpu"
    )
    assert args.prompts == {"anchor": "q: ", "positive": "d: ", "negative_1": "d: "}


def test_columns_come_in_the_order_the_loss_reads_them():
    docs = corpus()
    rows = [row_for(docs[0], docs[1], "q")]
    assert to_dataset(rows).column_names == ["anchor", "positive", "negative_1"]
    assert to_dataset(rows)[0]["negative_1"] == doc_to_text(docs[1])


def test_the_model_trains_with_the_loss_the_project_chose(project, monkeypatch):
    seen = []
    run = finetune_module.SentenceTransformerTrainer

    def spy(*args, **kwargs):
        seen.append(kwargs["loss"])
        return run(*args, **kwargs)

    monkeypatch.setattr(finetune_module, "SentenceTransformerTrainer", spy)
    run_tiny(project)
    assert isinstance(seen[0], MultipleNegativesRankingLoss)


def batches_of(sampler_factory, rows, batch_size) -> list[list[int]]:
    dataset = to_dataset(rows)
    sampler = sampler_factory(
        dataset, batch_size=batch_size, drop_last=False, valid_label_columns=[], seed=13
    )
    assert isinstance(sampler, NoDuplicatesBatchSampler)
    return [list(batch) for batch in sampler]


def test_stock_sampler_lets_a_translation_share_a_batch():
    """Shows why the sampler is extended. If this fails, the extension can go."""
    english = make_doc("doc", "the answer", group="g")
    hindi = make_doc("doc-hi", "वही उत्तर", group="g")
    other = make_doc("other", "another answer")
    rows = [row_for(english, other, "first"), row_for(hindi, make_doc("x", "x" * 50), "second")]
    columns = to_dataset(rows)
    stock = NoDuplicatesBatchSampler(columns, batch_size=2, drop_last=False, seed=13)
    assert sorted(next(iter(stock))) == [0, 1]


def test_a_translation_never_shares_a_batch_with_its_twin():
    english = make_doc("doc", "the answer", group="g")
    hindi = make_doc("doc-hi", "वही उत्तर", group="g")
    other = make_doc("other", "another answer")
    rows = [row_for(english, other, "first"), row_for(hindi, make_doc("x", "x" * 50), "second")]
    for batch in batches_of(answer_safe_sampler(rows), rows, 2):
        assert len(batch) == 1


def test_a_hard_negative_never_shares_a_batch_with_a_query_it_answers():
    answer = make_doc("answer", "the answer", group="g")
    twin = make_doc("twin-hi", "वही उत्तर", group="g")
    rows = [
        row_for(answer, make_doc("x", "x" * 50), "wants the answer"),
        row_for(make_doc("other", "another"), twin, "wants something else"),
    ]
    for batch in batches_of(answer_safe_sampler(rows), rows, 2):
        assert len(batch) == 1


def test_two_queries_for_one_document_never_share_a_batch():
    docs = corpus()
    rows = [row_for(docs[0], docs[1], "first"), row_for(docs[0], docs[2], "second")]
    for batch in batches_of(answer_safe_sampler(rows), rows, 2):
        assert len(batch) == 1


def test_unrelated_rows_still_fill_a_batch():
    docs = corpus()
    rows = [row_for(docs[0], docs[1], "first"), row_for(docs[2], docs[3], "second")]
    assert sorted(batches_of(answer_safe_sampler(rows), rows, 2)[0]) == [0, 1]


def test_group_columns_stay_out_of_what_the_trainer_reads():
    docs = corpus()
    rows = [row_for(docs[0], docs[1], "first")]
    dataset = to_dataset(rows)
    answer_safe_sampler(rows)(dataset, batch_size=1, drop_last=False)
    assert dataset.column_names == ["anchor", "positive", "negative_1"]


def test_the_length_setting_really_truncates_what_the_model_reads(tiny_model):
    model = SentenceTransformer(tiny_model, device="cpu")
    model.max_seq_length = TRAIN_LENGTH
    assert model.preprocess(["word " * 100])["input_ids"].shape[1] == TRAIN_LENGTH


def test_serving_length_restores_the_training_length(tiny_model):
    model = SentenceTransformer(tiny_model, device="cpu")
    model.max_seq_length = TRAIN_LENGTH
    with serving_length(model, SERVE_LENGTH):
        assert model.max_seq_length == SERVE_LENGTH
    assert model.max_seq_length == TRAIN_LENGTH


def test_serving_length_restores_after_an_error(tiny_model):
    model = SentenceTransformer(tiny_model, device="cpu")
    model.max_seq_length = TRAIN_LENGTH
    with pytest.raises(RuntimeError), serving_length(model, SERVE_LENGTH):
        raise RuntimeError
    assert model.max_seq_length == TRAIN_LENGTH


def sample_for(rows) -> EmbeddingSample:
    return EmbeddingSample.from_rows(rows, 2, Prompts("q: ", "d: "), 4)


def saved_copy(tiny_model, directory, length=SERVE_LENGTH, prompts=("q: ", "d: ")):
    model = SentenceTransformer(tiny_model, device="cpu")
    model.prompts.update({"query": prompts[0], "document": prompts[1]})
    model.max_seq_length = length
    model.save_pretrained(str(directory), create_model_card=False)
    return model


def good_rows() -> list[TrainRow]:
    docs = corpus()
    return [row_for(docs[0], docs[1], "first"), row_for(docs[2], docs[3], "second")]


def test_verify_saved_accepts_a_faithful_save(tmp_path, tiny_model):
    sample = sample_for(good_rows())
    model = saved_copy(tiny_model, tmp_path / "saved")
    reference = sample.embed(model, "before")
    verify_saved(tmp_path / "saved", SERVE_LENGTH, Prompts("q: ", "d: "), sample, reference, "cpu")


def test_verify_saved_refuses_lost_prompts(tmp_path, tiny_model):
    sample = sample_for(good_rows())
    model = saved_copy(tiny_model, tmp_path / "saved", prompts=("", ""))
    reference = sample.embed(model, "before")
    with pytest.raises(ValueError, match="prompts"):
        verify_saved(
            tmp_path / "saved", SERVE_LENGTH, Prompts("q: ", "d: "), sample, reference, "cpu"
        )


def test_verify_saved_refuses_a_saved_training_length(tmp_path, tiny_model):
    sample = sample_for(good_rows())
    model = saved_copy(tiny_model, tmp_path / "saved", length=TRAIN_LENGTH)
    reference = sample.embed(model, "before")
    with pytest.raises(ValueError, match="truncate"):
        verify_saved(
            tmp_path / "saved", SERVE_LENGTH, Prompts("q: ", "d: "), sample, reference, "cpu"
        )


def test_verify_saved_refuses_weights_that_changed(tmp_path, tiny_model):
    sample = sample_for(good_rows())
    model = saved_copy(tiny_model, tmp_path / "saved")
    reference = sample.embed(model, "before") + 0.5
    with pytest.raises(ValueError, match="different embeddings"):
        verify_saved(
            tmp_path / "saved", SERVE_LENGTH, Prompts("q: ", "d: "), sample, reference, "cpu"
        )


def test_the_sample_spreads_across_the_rows():
    rows = [row_for(*corpus()[:2], f"query {index}") for index in range(10)]
    assert EmbeddingSample.from_rows(rows, 2, Prompts("", ""), 4).queries == ["query 0", "query 5"]


def test_the_sample_embeds_with_each_side_of_the_prompts(tiny_model):
    calls = []

    class Spy:
        def encode(self, texts, prompt, **kwargs):
            calls.append((texts, prompt))
            return np.ones((len(texts), 2), dtype=np.float32)

    sample = EmbeddingSample(["a query"], ["a document"], Prompts("q: ", "d: "), 4)
    sample.embed(Spy(), "test")
    assert calls == [(["a query"], "q: "), (["a document"], "d: ")]


def test_no_rows_is_an_error(project):
    (project / "rows.jsonl").write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="no training rows"):
        run_tiny(project)


def test_rows_on_a_document_moved_out_of_train_are_refused_before_training(project):
    docs = corpus()
    docs[0] = make_doc("doc-a", "refund takes four weeks", split="heldout")
    write_jsonl(project / "docs.jsonl", docs)
    with pytest.raises(ValueError, match="not split=train"):
        run_tiny(project)


def test_no_selection_set_is_an_error(project, monkeypatch):
    with pytest.raises(ValueError, match="nothing can select a model"):
        finetune(
            tiny_config(),
            rows_path=project / "rows.jsonl",
            docs_path=project / "docs.jsonl",
            testset_dir=project / "none",
            proxy_dir=project / "none",
            models_dir=project / "models",
            runs_dir=project / "runs",
        )


def test_a_full_run_never_evaluates_a_test_query(project, monkeypatch):
    """Spies on the one function that scores, through a complete training run."""
    write_dev_and_test(project / "testset", "doc-a", "dev question", "secret test question")
    write_jsonl(project / "testset" / "docs.jsonl", corpus())

    searched: list[str] = []
    real_evaluate = selection.evaluate

    def spy(retriever, query_set, *args, **kwargs):
        searched.extend(query.text for query in query_set.queries)
        return real_evaluate(retriever, query_set, *args, **kwargs)

    monkeypatch.setattr(selection, "evaluate", spy)
    run_tiny(project)

    assert "dev question" in searched
    assert "secret test question" not in searched


def test_training_code_never_asks_for_the_test_split(project, monkeypatch):
    asked: list[str | None] = []
    real_load = querysets.load_query_set

    def spy(directory, split=None):
        asked.append(split)
        return real_load(directory, split)

    monkeypatch.setattr(selection, "load_query_set", spy)
    write_dev_and_test(project / "testset", "doc-a", "dev question", "secret test question")
    write_jsonl(project / "testset" / "docs.jsonl", corpus())
    run_tiny(project)
    assert asked == ["dev"]


def test_english_evaluator_is_built_before_any_training_starts(project, monkeypatch):
    def no_download(*args):
        raise ConnectionError("no network")

    monkeypatch.setattr(finetune_module, "english_evaluator", no_download)

    def trainer_must_not_start(*args, **kwargs):
        raise AssertionError("training started")

    monkeypatch.setattr(finetune_module, "SentenceTransformerTrainer", trainer_must_not_start)
    with pytest.raises(ConnectionError):
        run_tiny(project)


def test_best_epoch_scores_at_the_serving_length(tiny_model, tmp_path, monkeypatch):
    model = SentenceTransformer(tiny_model, device="cpu")
    model.max_seq_length = TRAIN_LENGTH
    lengths: list[int] = []

    def fake_score(scored_model, *args):
        lengths.append(scored_model.max_seq_length)
        return {}

    monkeypatch.setattr(finetune_module, "score_model", fake_score)
    monkeypatch.setattr(finetune_module, "selection_score", lambda *args: 0.5)
    selector = BestEpoch(
        tiny_config(), Prompts("", ""), [], sample_for(good_rows()), SERVE_LENGTH, tmp_path / "best"
    )
    state = type("State", (), {"epoch": 1.0, "global_step": 3})
    selector.on_epoch_end(None, state, None, model=model)

    assert lengths == [SERVE_LENGTH]
    assert model.max_seq_length == TRAIN_LENGTH


def first_weight(model: SentenceTransformer) -> torch.Tensor:
    return next(model.parameters()).detach().cpu()


def test_the_regression_check_compares_the_base_with_the_tuned_model(
    project, monkeypatch, tiny_model
):
    """Handing it the tuned model twice would make every run pass."""
    compared = {}

    def capture(base, tuned, *args):
        compared.update(base=base, tuned=tuned)
        return {}

    monkeypatch.setattr(finetune_module, "check_regression", capture)
    run_tiny(project)

    original = SentenceTransformer(tiny_model, device="cpu")
    assert torch.equal(first_weight(compared["base"]), first_weight(original))
    assert not torch.equal(first_weight(compared["tuned"]), first_weight(original))


def test_scoring_time_stays_out_of_the_training_time(project, monkeypatch):
    """Timing an epoch is the point of the Kaggle route, so it must be training alone."""
    ticks = iter([100.0, 110.0, 150.0, 160.0])  # start, scoring starts, scoring ends, end
    monkeypatch.setattr(finetune_module, "time", SimpleNamespace(monotonic=lambda: next(ticks)))
    metrics = run_tiny(project)
    assert metrics["train_seconds"] == 20.0
    assert metrics["seconds_per_step"] == 10.0  # four rows at batch size two is two steps


def test_the_run_passes_the_whole_regression_check_through(project, monkeypatch):
    def report(*args):
        return {"flagged": ["english_nanobeir"]}

    monkeypatch.setattr(finetune_module, "check_regression", report)
    metrics = run_tiny(project)
    assert metrics["regression"] == {"flagged": ["english_nanobeir"]}
    assert log_lines(project)[0]["metrics"]["regression"]["flagged"] == ["english_nanobeir"]


def test_a_stray_fp16_setting_is_refused():
    settings = tiny_config().model_dump()
    with pytest.raises(ValidationError):
        type(tiny_config()).model_validate(settings | {"fp16": True})


def test_spec_supplies_both_prompts():
    assert Prompts.from_spec(tiny_spec("path")) == Prompts("query: ", "doc: ")


def test_an_empty_prompt_means_none():
    assert Prompts.from_spec({"query_prompt": "", "document_prompt": None}) == Prompts("", "")


def test_a_spec_without_a_length_is_refused(project, monkeypatch, tiny_model):
    spec = tiny_spec(tiny_model)
    del spec["max_seq_length"]
    monkeypatch.setattr(finetune_module, "get_spec", lambda name: spec)
    with pytest.raises(ValueError, match="max_seq_length"):
        run_tiny(project)


@pytest.mark.parametrize("name", ["bm25-char", "text-embedding-3-large"])
def test_a_spec_that_is_not_a_dense_model_cannot_be_a_base(name):
    with pytest.raises(ValueError, match="only dense models"):
        load_base_model(get_spec(name), "cpu")


def test_the_base_loads_through_the_benchmarks_own_loader(tiny_model, monkeypatch):
    calls: list[str] = []
    real = DenseRetriever._load_encoder

    def spy(self):
        calls.append(self.model)
        return real(self)

    monkeypatch.setattr(DenseRetriever, "_load_encoder", spy)
    model = load_base_model(tiny_spec(tiny_model), "cpu")
    assert calls == [tiny_model]
    assert model.max_seq_length == SERVE_LENGTH
    assert model.device.type == "cpu"


def test_a_mini_batch_size_switches_to_the_cached_loss_with_that_size(monkeypatch):
    from hinglish_search.train import finetune as module

    made = []
    monkeypatch.setattr(
        module,
        "CachedMultipleNegativesRankingLoss",
        lambda model, mini_batch_size: made.append(("cached", mini_batch_size)),
    )
    monkeypatch.setattr(
        module, "MultipleNegativesRankingLoss", lambda model: made.append(("plain", None))
    )
    module.ranking_loss(object(), 8)
    module.ranking_loss(object(), None)
    assert made == [("cached", 8), ("plain", None)]


def test_a_crashing_regression_check_keeps_the_trained_model(project, monkeypatch, capsys):
    """The first real run lost a finished model this way: the check ran out of memory."""

    def crash(*args):
        raise torch.OutOfMemoryError("CUDA out of memory")

    monkeypatch.setattr(finetune_module, "check_regression", crash)
    metrics = run_tiny(project)
    assert "OutOfMemoryError" in metrics["regression"]["error"]
    assert metrics["regression"]["flagged"] is None
    assert "REGRESSION CHECK FAILED" in capsys.readouterr().out
    saved = list((project / "models").iterdir())
    assert len(saved) == 1 and (saved[0] / "config.json").exists()
