"""The single Modal app for Hinglish Search; idle resources scale to zero."""

import modal

app = modal.App("hinglish-search", image=modal.Image.debian_slim(python_version="3.11"))

MODEL = "qwen3.5:9b-q4_K_M"
MODEL_DIGEST_PREFIX = "56671c2ab938"
model_volume = modal.Volume.from_name("hinglish-search-models", create_if_missing=True)
ollama_image = modal.Image.from_registry("ollama/ollama:0.40.23", add_python="3.11")


@app.function(
    cpu=0.125, memory=128, timeout=30, min_containers=0, max_containers=1, scaledown_window=2
)
def science_context_summary(rows):
    """Count potential missing question context; this does not approve training data."""
    if len(rows) > 1000:
        raise ValueError("At most 1,000 questions per check")
    result = {"questions": len(rows), "with_hint": 0, "with_choices": 0, "with_blank": 0}
    for row in rows:
        result["with_hint"] += bool(row.get("hint_en"))
        result["with_choices"] += bool(row.get("choices_en"))
        result["with_blank"] += "()" in row.get("question_hi", "")
    return result


def _start_ollama():
    import os
    import subprocess
    import time
    import urllib.error
    import urllib.request

    os.environ["OLLAMA_MODELS"] = "/models"
    process = subprocess.Popen(
        ["ollama", "serve"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
    )
    for _ in range(60):
        if process.poll() is not None:
            raise RuntimeError("Ollama failed to start")
        try:
            with urllib.request.urlopen("http://127.0.0.1:11434/api/tags", timeout=1) as response:
                if response.status == 200:
                    return process
        except (OSError, urllib.error.URLError):
            time.sleep(1)
    process.terminate()
    raise RuntimeError("Ollama startup timed out")


def _model_info():
    import json
    import urllib.request

    with urllib.request.urlopen("http://127.0.0.1:11434/api/tags", timeout=10) as response:
        models = json.load(response)["models"]
    matches = [model for model in models if model["name"] == MODEL]
    if len(matches) != 1 or not matches[0]["digest"].startswith(MODEL_DIGEST_PREFIX):
        raise RuntimeError("Missing model or unexpected model digest")
    return matches[0]


@app.function(
    image=ollama_image,
    volumes={"/models": model_volume},
    cpu=1,
    memory=2048,
    timeout=900,
    min_containers=0,
    max_containers=1,
    scaledown_window=2,
)
def prepare_qwen():
    """Download model on CPU, so the GPU is not billed during the download."""
    import subprocess

    server = _start_ollama()
    try:
        subprocess.run(
            ["ollama", "pull", MODEL],
            check=True,
            timeout=780,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        info = _model_info()
        model_volume.commit()
        return {"model": MODEL, "digest": info["digest"], "bytes": info["size"]}
    finally:
        server.terminate()
        server.wait(timeout=10)


@app.function(
    image=ollama_image,
    volumes={"/models": model_volume},
    gpu="T4",
    cpu=2,
    memory=8192,
    timeout=300,
    min_containers=0,
    max_containers=1,
    scaledown_window=2,
)
def qwen_small_pilot(questions):
    """Generate at most four experimental rewrites; outputs require review."""
    import json
    import subprocess
    import urllib.request

    if not 1 <= len(questions) <= 4 or any(
        not isinstance(q, str) or len(q) > 500 for q in questions
    ):
        raise ValueError("Only 1-4 short questions are allowed")
    subprocess.run(["nvidia-smi"], check=True, capture_output=True, timeout=10)
    server = _start_ollama()
    try:
        info = _model_info()
        prompt = (
            "Rewrite each English question as a Roman-script Hinglish search question. "
            "Keep important English nouns, names, numbers, and technical terms unchanged. "
            "Preserve exactly what is asked, including negation and qualifiers. "
            "Do not answer or add facts. Return JSON with a questions array of objects, "
            "each with id and hinglish.\n"
            + json.dumps([{"id": str(i), "question": q} for i, q in enumerate(questions)])
        )
        payload = {
            "model": MODEL,
            "stream": False,
            "think": False,
            "format": "json",
            "keep_alive": "1m",
            "options": {"num_ctx": 2048, "num_predict": 512, "temperature": 0.2},
            "messages": [{"role": "user", "content": prompt}],
        }
        request = urllib.request.Request(
            "http://127.0.0.1:11434/api/chat",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=240) as response:
            result = json.load(response)
        with urllib.request.urlopen("http://127.0.0.1:11434/api/ps", timeout=10) as response:
            running = json.load(response)["models"]
        if not any(m.get("name") == MODEL and m.get("size_vram", 0) > 0 for m in running):
            raise RuntimeError("Model did not use GPU memory")
        generated = json.loads(result["message"]["content"])["questions"]
        if len(generated) != len(questions) or {str(x["id"]) for x in generated} != {
            str(i) for i in range(len(questions))
        }:
            raise ValueError("Unexpected model output IDs")
        return {
            "model": MODEL,
            "digest": info["digest"],
            "status": "needs_review",
            "questions": generated,
            "total_duration_ns": result.get("total_duration"),
        }
    finally:
        server.terminate()
        server.wait(timeout=10)
