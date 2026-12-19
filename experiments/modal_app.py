"""The single Modal app for Hinglish Search; idle resources scale to zero."""

import modal

app = modal.App("hinglish-search", image=modal.Image.debian_slim(python_version="3.11"))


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
