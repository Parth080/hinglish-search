"""Check that quantizing did not cost accuracy.

Run ``python -m hinglish_search.serve.verify EXPORT_DIR SPEC_NAME SET_DIR``, where
SPEC_NAME is the float model in ``configs/models.yaml``. It exits with status 1 if
any check fails.

Both sides go through the benchmark's own ``evaluate``, and they must differ in one
way only. The float side takes its length limit from the export, because a spec
may allow 8192 tokens while the export stops at 512, and that gap would look like a
quantization effect. Prompts must already agree, or the int8 side refuses to load.

Two choices protect the result:

* Mixed-language scores alone are not enough. Answer groups credit either language
  copy, so damage to Hindi could hide behind an English twin. The EN-only and
  HI-only views are held to the same tolerance.
* This always runs on dev. Keeping or rejecting a quantized model is a decision, and
  every decision is made on dev, so no option here can reach the test split.

Each row also carries a paired 95% interval. On a small set one query can move a
mean by more than the tolerance, and the interval shows when that has happened.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Annotated, Any

import typer

from hinglish_search.eval.querysets import load_query_set
from hinglish_search.eval.retrievers import build_retriever
from hinglish_search.eval.runner import evaluate
from hinglish_search.eval.specs import get_spec
from hinglish_search.metrics import paired_bootstrap
from hinglish_search.serve.encoder import MODEL_NAME, check_files, read_manifest

HEADLINE_METRICS = ("mrr", "ndcg", "top1")
# The largest drop seen in pilots was 0.008. Regression checks use the same value.
DEFAULT_TOLERANCE = 0.01
DROP_DECIMALS = 9
SHARED_FIELDS = ("open_weight", "query_prompt", "document_prompt", "cache_dir")


def side_specs(export_dir: str | Path, float_spec: Mapping[str, Any]) -> tuple[dict, dict]:
    """The float and int8 specs, identical in everything but the quantization."""
    shared = {key: float_spec[key] for key in SHARED_FIELDS if key in float_spec}
    shared |= {"max_seq_length": read_manifest(export_dir)["max_seq_length"], "baseline": False}
    name = float_spec["name"]
    float_side = dict(float_spec) | shared | {"name": f"{name}-float"}
    int8_side = shared | {"name": f"{name}-int8", "kind": "onnx", "model": str(export_dir)}
    return float_side, int8_side


def _view_rows(
    float_view: Mapping[str, Any],
    int8_view: Mapping[str, Any],
    float_scores: Mapping[str, Mapping[str, float]],
    int8_scores: Mapping[str, Mapping[str, float]],
    tolerance: float,
) -> dict[str, Any]:
    rows: dict[str, Any] = {"n": float_view["n"]}
    query_ids = sorted(float_scores)
    for metric in HEADLINE_METRICS:
        before, after = float_view[metric]["mean"], int8_view[metric]["mean"]
        # Rounded because 0.80 - 0.79 is 0.0100...09, which would fail a drop of exactly 0.01.
        drop = round(before - after, DROP_DECIMALS)
        gain = paired_bootstrap(
            [int8_scores[query_id][metric] for query_id in query_ids],
            [float_scores[query_id][metric] for query_id in query_ids],
        )
        rows[metric] = {
            "float": before,
            "int8": after,
            "drop": drop,
            "gain_ci_low": gain["ci_low"],
            "gain_ci_high": gain["ci_high"],
            "within_tolerance": drop <= tolerance,
        }
    return rows


def compare_results(
    float_result: Mapping[str, Any], int8_result: Mapping[str, Any], tolerance: float
) -> dict[str, Any]:
    """Compare two ``evaluate`` results on every view that has queries."""
    views = {
        "overall": _view_rows(
            float_result["overall"],
            int8_result["overall"],
            float_result["per_query"],
            int8_result["per_query"],
            tolerance,
        )
    }
    for lang, float_view in float_result["language"].items():
        if float_view["n"]:
            int8_view = int8_result["language"][lang]
            views[lang] = _view_rows(
                float_view,
                int8_view,
                float_view["per_query"],
                int8_view["per_query"],
                tolerance,
            )
    failures = [
        f"{view}: {metric} dropped {rows[metric]['drop']:.4f}, tolerance {tolerance}"
        for view, rows in views.items()
        for metric in HEADLINE_METRICS
        if not rows[metric]["within_tolerance"]
    ]
    return {
        "set": float_result["set"],
        "tolerance": tolerance,
        "views": views,
        "failures": failures,
        "passed": not failures,
    }


def verify_quantization(
    export_dir: str | Path,
    float_spec: Mapping[str, Any],
    set_dir: str | Path,
    tolerance: float = DEFAULT_TOLERANCE,
) -> dict[str, Any]:
    """Score both sides on a set's dev queries. Read ``passed`` in the returned report."""
    check_files(export_dir)
    query_set = load_query_set(set_dir, split="dev")
    float_side, int8_side = side_specs(export_dir, float_spec)
    float_result = evaluate(build_retriever(float_side), query_set)
    int8_result = evaluate(build_retriever(int8_side), query_set)

    manifest = read_manifest(export_dir)
    return compare_results(float_result, int8_result, tolerance) | {
        "model": manifest["source_model"],
        "model_sha256": manifest["files"][MODEL_NAME]["sha256"],
        "truncated_documents": int8_result["truncated_documents"],
    }


def main(
    export_dir: Annotated[Path, typer.Argument(help="Folder written by export.py.")],
    spec_name: Annotated[str, typer.Argument(help="The float model in configs/models.yaml.")],
    set_dir: Annotated[Path, typer.Argument(help="A query set folder.")],
    tolerance: float = DEFAULT_TOLERANCE,
) -> None:
    report = verify_quantization(export_dir, get_spec(spec_name), set_dir, tolerance)
    print(json.dumps(report, indent=2))
    if not report["passed"]:
        raise typer.Exit(code=1)


if __name__ == "__main__":
    typer.run(main)
