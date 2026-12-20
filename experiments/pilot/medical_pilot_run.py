"""Run a five-item local pilot with CPU and memory-pressure monitoring."""

import argparse
import json
import multiprocessing as mp
import queue as queue_module
import re
import subprocess
import time
from pathlib import Path

import httpx
import psutil
from experiments.pilot.general_quality import check as check_general
from experiments.pilot.medical_quality import check
from experiments.pilot.source_holds import held_source_ids

ROOT = Path(__file__).resolve().parents[2] / "data/train/code-clean-v2"
MODEL = "qwen3:8b"
STYLES = (
    "a concise search question",
    "an everyday question beginning with the condition name",
    "an everyday question beginning with the question word",
    "a short natural question without formal words",
    "a complete conversational question",
    "a short search query",
    "a natural question mixing Hindi and English",
    "a casual search question",
)


def validate_judge_output(row):
    """Reject missing or malformed judge decisions instead of recording them as valid."""
    if row.get("hinglish") not in {"PASS", "REJECT"}:
        raise ValueError("Judge returned a missing or invalid decision")
    if not isinstance(row.get("reason"), str) or not row["reason"].strip():
        raise ValueError("Judge returned a missing reason")


def translation_review_is_paused(input_path, folder=ROOT):
    return (input_path.parent.name.startswith('hinglish-local-review-') and
            (folder / 'pause-translation-review-v1').exists())


def memory_free_percent():
    result = subprocess.run(
        ["memory_pressure"], capture_output=True, text=True, timeout=5, check=True
    )
    match = re.search(r"System-wide memory free percentage:\s*(\d+)%", result.stdout)
    if not match:
        raise RuntimeError("Cannot read memory pressure")
    return int(match.group(1))


def generate(rows, queue, model, mode, use_context, literal, preserve_terms=False):
    try:
        specifics = (
            "Keep its exact meaning and medical condition. "
            "Preserve the type of question: symptoms means lakshan or symptoms, causes means wajah or cause, "
            "treatment means ilaaj or treatment, risk means risk; never swap these meanings. "
            "A definition question asks kya hai, never why it happens; for who is at risk ask kis ko risk hai. "
            "If asking how many are affected, say kitne log affected hain. "
            if mode == "medical"
            else "Keep its exact meaning, service name, numbers, and any negation. "
            "If it asks how long, ask about duration using kitni der or kitne din; "
            "do not change it into how to do something. Preserve who did what to whom, "
            "and keep question words and objects such as when, where, who and book. "
            "Do not invent a new action, cause, event or person. "
        )
        prompt = (
            "Rewrite each question as a natural Roman-script Hinglish search query. "
            + specifics
            + "Do not write an answer or add facts. "
            "Use everyday Hindi words where they are clear; keep names unchanged. "
            "Vary sentence openings and avoid using technical terms like prognosis when simpler wording works. "
            "For children use the word children, never approximate its spelling. Avoid slang and profanity. "
            "Follow the style provided for each item; do not add personal stories or new facts. "
            "Any context is only for understanding; do not include the answer in the rewrite. "
            "Return JSON with a questions array of objects, each with id and hinglish.\n"
            + json.dumps(
                [
                    {
                        "id": str(i),
                        "question": r["question"],
                        "style": STYLES[i],
                        **({"context": r.get("passage", "")[:500]} if use_context else {}),
                    }
                    for i, r in enumerate(rows)
                ],
                ensure_ascii=False,
            )
        )
        if mode == "judge":
            prompt = (
                "Compare each original English question with its Roman Hinglish rewrite. "
                "Decide if the rewrite asks the same specific thing. Reject if it changes "
                "duration into waiting time or length into storage time, changes names, adds questions, "
                "or is nonsensical. Return JSON object with questions array: each item has id, "
                "hinglish set to PASS or REJECT, and reason. Items:\n"
                + json.dumps(
                    [
                        {"id": str(i), "original": r["question"], "rewrite": r["rewrite"]}
                        for i, r in enumerate(rows)
                    ],
                    ensure_ascii=False,
                )
            )
        elif mode == "general" and literal:
            prompt = (
                "Translate each English question into casual Roman-script Hinglish. "
                "Translate the question only. Preserve the subject, action, object, negation, "
                "names, numbers and question type. Do not add answers, people or events. "
                "Keep ordinal words like first, second and fourth in English. "
                "Translate where as kahan; do not add a country, city or other detail. "
                "For what ask kya, for when ask kab. Keep planned events distinct from completed ones. "
                "Keep who caused an action distinct from who did the action; "
                "translate received as receive kiya, not milaya. Keep every step in a chain of orders. "
                "Examples: Which book did Riya write? -> Riya ne kaunsi kitab likhi? "
                "When did Veno open? -> Veno kab khula? "
                "Return JSON with a questions array of objects, each with id and hinglish.\n"
                + json.dumps(
                    [{"id": str(i), "question": r["question"]} for i, r in enumerate(rows)],
                    ensure_ascii=False,
                )
            )
        elif mode == "general" and preserve_terms:
            prompt = (
                "Rewrite each English question as a Roman-script Hinglish search question. "
                "Keep important English nouns, names, numbers and technical terms unchanged. "
                "Translate the question frame into natural Hindi in Roman letters. "
                "Preserve exactly what is being asked, including who, what, when, where, "
                "how much, duration, negation and any qualifiers. Do not answer or add facts. "
                "Return JSON with a questions array of objects, each with id and hinglish.\n"
                + json.dumps(
                    [{"id": str(i), "question": r["question"]} for i, r in enumerate(rows)],
                    ensure_ascii=False,
                )
            )
        elif mode == "romanize":
            prompt = (
                "Rewrite each Hindi sentence using Roman letters as someone might type it. "
                "Keep every important word, name, negation and qualifier. Do not translate "
                "into English, add facts, or change the meaning. "
                "Example: क्या पानी ठंडा है -> kya paani thanda hai. "
                "Return JSON with a questions array of objects, each with id and hinglish.\n"
                + json.dumps(
                    [{"id": str(i), "question": r["question"]} for i, r in enumerate(rows)],
                    ensure_ascii=False,
                )
            )
        with httpx.Client(
            base_url="http://127.0.0.1:11434", timeout=180, trust_env=False
        ) as client:
            tags = client.get("/api/tags")
            tags.raise_for_status()
            models = [m for m in tags.json()["models"] if m["name"] == model]
            if len(models) != 1 or models[0].get("remote_host") or models[0].get("remote_model"):
                raise ValueError("Local model unavailable")
            response = client.post(
                "/api/chat",
                json={
                    "model": model,
                    "stream": False,
                    "think": False,
                    "keep_alive": 0,
                    "format": "json",
                    "options": {
                        "num_ctx": 2048,
                        "num_predict": 640,
                        "num_thread": 2,
                        "num_gpu": 0,
                        "temperature": 0.3,
                    },
                    "messages": [{"role": "user", "content": prompt}],
                },
            )
            response.raise_for_status()
            generated = json.loads(response.json()["message"]["content"])
            queue.put({"output": generated, "digest": models[0]["digest"]})
    except (httpx.HTTPError, ValueError, KeyError, TypeError, OSError) as exc:
        queue.put({"error": str(exc)})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=ROOT / "medical-pilot-input.json")
    parser.add_argument("--output", type=Path, default=ROOT / "medical-pilot-output-v2.json")
    parser.add_argument("--model", choices=["qwen3:8b", "qwen3.5:9b"], default=MODEL)
    parser.add_argument(
        "--mode", choices=["medical", "general", "romanize", "judge"], default="medical"
    )
    parser.add_argument("--context", action="store_true")
    parser.add_argument("--literal", action="store_true")
    parser.add_argument("--preserve-terms", action="store_true")
    parser.add_argument(
        "--allow-held-for-test",
        action="store_true",
        help="Use held sources only for diagnostic tests",
    )
    args = parser.parse_args()
    if translation_review_is_paused(args.input):
        raise RuntimeError('Machine is too busy: another project review is using the local model')
    rows = json.loads(args.input.read_text(encoding="utf-8"))
    if not 1 <= len(rows) <= 8:
        raise ValueError("Expected between one and eight examples")
    held = held_source_ids(rows)
    if args.mode != "judge" and not args.allow_held_for_test and held:
        raise ValueError(
            "Input includes a locally held source; remove it or use a diagnostic override"
        )
    target = args.output
    if target.exists():
        raise FileExistsError(target)
    if memory_free_percent() < 65 or psutil.cpu_percent(interval=1) > 60:
        raise RuntimeError("Machine is too busy to start the pilot")
    with httpx.Client(base_url="http://127.0.0.1:11434", timeout=5, trust_env=False) as client:
        active = client.get("/api/ps")
        active.raise_for_status()
        if active.json().get("models"):
            raise RuntimeError("Another local model is loaded")
    queue = mp.Queue()
    worker = mp.Process(
        target=generate,
        args=(rows, queue, args.model, args.mode, args.context, args.literal, args.preserve_terms),
    )
    worker.start()
    readings, abort = [], None
    start = time.monotonic()
    while worker.is_alive():
        try:
            cpu = psutil.cpu_percent(interval=2)
            free = memory_free_percent()
            readings.append({"cpu_percent": cpu, "memory_free_percent": free})
            if free < 50 or cpu > 80 or time.monotonic() - start > 180:
                abort = "Resource limit or timeout reached"
                break
        except (OSError, RuntimeError, subprocess.SubprocessError, psutil.Error) as exc:
            abort = f"Monitoring failed: {exc}"
            break
    if abort:
        worker.terminate()
        worker.join(timeout=5)
        subprocess.run(
            ["ollama", "stop", args.model], capture_output=True, text=True, timeout=15, check=False
        )
        raise RuntimeError(abort)
    worker.join()
    try:
        result = queue.get(timeout=5)
    except queue_module.Empty as exc:
        raise RuntimeError("Model returned no result") from exc
    if "error" in result:
        raise RuntimeError(result["error"])
    generated = result["output"].get("questions", [])
    if len(generated) != len(rows) or {str(r.get("id")) for r in generated} != {
        str(i) for i in range(len(rows))
    }:
        raise ValueError("Model did not return exactly the requested IDs")
    for row in generated:
        row["id"] = rows[int(row["id"])]["source_id"]
        source = next(item for item in rows if item["source_id"] == row["id"])
        if args.mode == "medical":
            row["quality_flags"] = check(source["question"], row.get("hinglish"))
        elif args.mode in {"general", "romanize"}:
            service = source.get("service", "")
            if not service and source["source_id"].startswith("seed-"):
                service = source.get("passage", "").split("\n", 1)[0].strip()
            row["quality_flags"] = check_general(
                source["question"], row.get("hinglish"), service, source.get("answer_spans", [])
            )
        else:
            validate_judge_output(row)
            row["quality_flags"] = ["judge_result_requires_review"]
    with target.open("x", encoding="utf-8") as stream:
        json.dump(
            {
                "model": args.model,
                "mode": args.mode,
                "context_used": args.context,
                "literal_prompt": args.literal,
                "preserve_terms_prompt": args.preserve_terms,
                "locally_held_source_count": len(held),
                "local_hold_files_found": sum(
                    (ROOT / name).exists()
                    for name in (
                        "general-source-hold.jsonl",
                        "medical-source-hold.jsonl",
                        "scienceqa-translation-hold.jsonl",
                        "source-quality-flags-v1.jsonl",
                        "quality-sample-holds-v1.jsonl",
                        "quality-sample-holds-v2.jsonl",
                        "full-number-holds-v1.jsonl",
                        "model-review-holds-v1.jsonl",
                        "qa-model-holds-v1.jsonl",
                    )
                ),
                "held_source_diagnostic_override": args.allow_held_for_test,
                "digest": result["digest"],
                "questions": generated,
                "input": rows,
                "monitor": readings,
                "status": "needs_review",
            },
            stream,
            ensure_ascii=False,
            indent=2,
        )
    print(
        f"Saved {len(generated)} generated questions; peak CPU",
        max(r["cpu_percent"] for r in readings),
        "%, minimum memory free",
        min(r["memory_free_percent"] for r in readings),
        "%",
    )


if __name__ == "__main__":
    main()
