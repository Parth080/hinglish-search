"""Build source-linked, unapproved text-only science candidates.

Original train provenance, non-image status, and a matching answer string are
necessary checks, not evidence that the translation or passage is correct.
"""

import csv
import json
import re
from collections import Counter
from pathlib import Path

from experiments.pilot.clean_collection import PLACEHOLDER, PRIVATE
from experiments.pilot.match_and_screen import index_questions, similar
from experiments.pilot.scienceqa_translation_screen import flags as translation_flags
from experiments.pilot.scienceqa_verify import SHA256, SOURCE, matches_official

from hinglish_search.gen.clean import load_protected_texts
from hinglish_search.text import normalize, phonetic_tokens

ROOT = Path(__file__).resolve().parents[2]
FOLDER = ROOT / "data/train/code-clean-v2"
VISUAL_REFERENCE = re.compile(
    r"\b(?:images?|pictures?|diagrams?|photos?|photographs?|illustrations?|graphs?|charts?|maps?|shown|pictured)\b|\b(?:the|this|following)\s+figure\b",
    re.IGNORECASE,
)
COLOR_PHRASES = {
    ("a copper statue turning green", "एक तांबे की मूर्ति हरी मोड़"): "तांबे की एक मूर्ति का हरा होना",
    (
        "a piece of avocado turning brown",
        "एवोकैडो का एक टुकड़ा भूरा मोड़",
    ): "एवोकैडो के एक टुकड़े का भूरा होना",
    ("a slice of banana turning brown", "केले का एक टुकड़ा भूरा मोड़ना"): "केले के एक टुकड़े का भूरा होना",
    ("a piece of apple turning brown", "सेब का एक टुकड़ा भूरा मोड़"): "सेब के एक टुकड़े का भूरा होना",
    (
        "a piece of pear turning brown",
        "नाशपाती का एक टुकड़ा भूरा मोड़ना",
    ): "नाशपाती के एक टुकड़े का भूरा होना",
    (
        "A piece of pear turning brown is a ().",
        "नाशपाती का एक टुकड़ा भूरा मोड़ एक () है।",
    ): "नाशपाती के एक टुकड़े का भूरा होना एक () है।",
    (
        "A copper statue turning green is a ().",
        "एक तांबे की मूर्ति हरी मोड़ एक () है।",
    ): "तांबे की एक मूर्ति का हरा होना एक () है।",
}
OTHER_PHRASES = {
    (
        "The air was muggy and humid today where Bill lives.",
        "हवा आज मग्गी और आर्द्र थी जहां बिल रहता है।",
    ): (
        "बिल जहाँ रहता है, वहाँ आज हवा उमस भरी और नम थी।",
        "correct_humidity_phrase",
    ),
    ("Lola has two arms and two legs.", "लोला के दो हथियार और दो पैर हैं।"): (
        "लोला के दो हाथ और दो पैर हैं।",
        "correct_body_part_phrase",
    ),
    ("Karen has two arms and two legs.", "करेन के दो हथियार और दो पैर हैं।"): (
        "करेन के दो हाथ और दो पैर हैं।",
        "correct_body_part_phrase",
    ),
    ("Lighting a match is a ().", "एक मैच प्रकाश करना एक () है।"): (
        "माचिस जलाना एक () है।",
        "correct_matchstick_phrase",
    ),
    ("a puddle freezing into ice on a cold night", "एक ठंडी रात में बर्फ में एक पोखर ठंड"): (
        "ठंडी रात में पानी के एक गड्ढे का जमकर बर्फ बनना",
        "correct_known_process_phrase",
    ),
    ("baking a loaf of bread", "रोटी की एक पाव रोटी"): (
        "एक पाव रोटी सेंकना",
        "correct_known_process_phrase",
    ),
    ("cooking a pancake", "एक पैनकेक खाना बनाना"): (
        "पैनकेक पकाना",
        "correct_known_process_phrase",
    ),
    ("dry ice sublimating and becoming a gas", "सूखी बर्फ का उदात्त और गैस बन जाता है"): (
        "सूखी बर्फ का सीधे गैस में बदलना",
        "correct_known_process_phrase",
    ),
    ("compost rotting", "कम्पोस्ट रोटिंग"): (
        "कम्पोस्ट का सड़ना",
        "correct_known_process_phrase",
    ),
    ("chicken cooking in an oven", "एक ओवन में चिकन खाना बनाना"): (
        "ओवन में चिकन का पकना",
        "correct_known_process_phrase",
    ),
    ("acid rain weathering a marble statue", "एसिड वर्षा एक संगमरमर की मूर्ति"): (
        "अम्लीय वर्षा से संगमरमर की मूर्ति का घिसना",
        "correct_known_process_phrase",
    ),
    ("water freezing into ice", "बर्फ में पानी जमना"): (
        "पानी का जमकर बर्फ बनना",
        "correct_known_process_phrase",
    ),
    ("a penny tarnishing", "एक पैसा कलंकित"): (
        "एक पेनी सिक्के का धूमिल होना",
        "correct_known_process_phrase",
    ),
    ("boiling sugar to make caramel", "कारमेल बनाने के लिए उबलते चीनी"): (
        "कैरेमल बनाने के लिए चीनी उबालना",
        "correct_known_process_phrase",
    ),
    ("sewing an apron", "एक एप्रन सिलाई"): (
        "एप्रन सिलना",
        "correct_known_process_phrase",
    ),
    ("melting wax", "पिघलने वाला मोम"): (
        "मोम का पिघलना",
        "correct_known_process_phrase",
    ),
    ("melting glass", "पिघलने वाला कांच"): (
        "काँच का पिघलना",
        "correct_known_process_phrase",
    ),
    ("carving a piece of wood", "लकड़ी का एक टुकड़ा नक्काशी करना"): (
        "लकड़ी के टुकड़े पर नक्काशी करना",
        "correct_known_process_phrase",
    ),
}


def clean_question_hi(english, hindi):
    english_prefix = "What do these two changes have in common?"
    hindi_prefix = "इन दोनों परिवर्तनों में क्या आम है?"
    changes = []
    if english.startswith(english_prefix) and hindi.startswith(hindi_prefix):
        hindi = hindi.replace(hindi_prefix, "इन दोनों परिवर्तनों में क्या समानता है?", 1)
        changes.append("clarify_commonality_question")
    if english.startswith(
        "Does this passage describe the weather or the climate?"
    ) and hindi.startswith("क्या यह मार्ग मौसम या जलवायु का वर्णन करता है?"):
        hindi = hindi.replace(
            "क्या यह मार्ग मौसम या जलवायु का वर्णन करता है?",
            "क्या यह अनुच्छेद मौसम या जलवायु का वर्णन करता है?",
            1,
        )
        changes.append("correct_passage_question")
    english_lines, hindi_lines = english.split("\n"), hindi.split("\n")
    if len(english_lines) == len(hindi_lines):
        for index, (english_line, hindi_line) in enumerate(
            zip(english_lines, hindi_lines, strict=True)
        ):
            replacement = COLOR_PHRASES.get((english_line, hindi_line))
            if replacement:
                hindi_lines[index] = replacement
                changes.append("correct_color_change_phrase")
            other = OTHER_PHRASES.get((english_line, hindi_line))
            if other:
                hindi_lines[index] = other[0]
                changes.append(other[1])
        hindi = "\n".join(hindi_lines)
    return hindi, changes


def candidate(row, problem, heldout_stems):
    if (
        problem.get("split") != "train"
        or problem.get("image")
        or problem.get("subject") != "natural science"
        or normalize(problem["question"]) in heldout_stems
    ):
        return None
    choices = problem.get("choices") or []
    index = problem.get("answer")
    if not isinstance(index, int) or not 0 <= index < len(choices):
        return None
    answer = choices[index]
    solution = problem.get("solution") or ""
    hint = problem.get("hint") or ""
    if VISUAL_REFERENCE.search(row["question_en"] + " " + hint):
        return None
    if not isinstance(answer, str) or not isinstance(solution, str):
        return None
    if normalize(answer) in {"yes", "no", "true", "false"} or len(normalize(answer)) < 3:
        return None
    if not 15 <= len(solution) <= 1400 or not row["question_hi"].strip():
        return None
    if not re.search(r"(?<!\w)" + re.escape(normalize(answer)) + r"(?!\w)", normalize(solution)):
        return None
    values = [row["question_en"], row["question_hi"], hint, solution, *choices]
    if any(not isinstance(v, str) or PRIVATE.search(v) or PLACEHOLDER.search(v) for v in values):
        return None
    cleaned_question, transformations = clean_question_hi(row["question_en"], row["question_hi"])
    return {
        "source": "scienceqa_natural_science_train",
        "subject": problem.get("subject", ""),
        "topic": problem.get("topic", ""),
        "category": problem.get("category", ""),
        "grade": problem.get("grade", ""),
        "question_en": row["question_en"],
        "question_hi": cleaned_question,
        "question_hi_source": row["question_hi"],
        "question_transformations": transformations,
        "hint_en": hint,
        "choices_en": choices,
        "answer_en": answer,
        "passage_en": solution,
        "has_image": False,
        "original_split": "train",
        "training_approved": False,
    }


def has_holdout_overlap(item, heldout_texts):
    return any(
        item[key] and normalize(item[key]) in heldout_texts
        for key in ("question_en", "question_hi", "question_hi_source", "hint_en", "passage_en")
    )


def has_exact_protected_context(item, protected_texts):
    return any(
        item[key] and normalize(item[key]) in protected_texts for key in ("hint_en", "passage_en")
    )


def has_known_inconsistent_solution(solution):
    text = normalize(solution)
    return "water freezing into ice" in text and "water changes from solid to liquid" in text


def blocking_translation_flags(item):
    review_only = {"may_require_question_context"}
    return [
        flag
        for flag in translation_flags(item["question_en"], item["question_hi"])
        if flag not in review_only
    ]


def main():
    import hashlib

    output_path = FOLDER / "scienceqa-text-candidates.jsonl"
    held_path = FOLDER / "scienceqa-translation-hold.jsonl"
    if output_path.exists() or held_path.exists():
        raise FileExistsError("Candidate or hold output already exists")
    for name, expected in SHA256.items():
        if hashlib.sha256((SOURCE / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Unexpected hash for {name}")
    problems = json.loads((SOURCE / "official-problems.json").read_text(encoding="utf-8"))
    splits = json.loads((SOURCE / "official-splits.json").read_text(encoding="utf-8"))
    with (SOURCE / "scienceqa.csv").open(encoding="utf-8-sig", newline="") as src:
        rows = list(csv.DictReader(src))
    if len(rows) != len(splits["train"]):
        raise ValueError("Unexpected train split size")
    holdout = splits["val"] + splits["test"]
    if set(splits["train"]) & set(holdout):
        raise ValueError("Original train and holdout IDs overlap")
    stems = {normalize(problems[pid]["question"]) for pid in holdout}
    holdout_texts = {
        normalize(problems[pid][key])
        for pid in holdout
        for key in ("question", "hint", "solution", "lecture")
        if isinstance(problems[pid].get(key), str) and problems[pid][key].strip()
    }
    protected = [
        x for group in load_protected_texts(public_benchmarks=True).values() for x in group if x
    ]
    passages = set()
    for base in (ROOT / "data/proxy", ROOT.parent / "data/proxy"):
        for path in base.rglob("queries.jsonl"):
            with path.open(encoding="utf-8") as src:
                protected.extend(json.loads(line).get("text", "") for line in src)
        for path in base.rglob("docs.jsonl"):
            with path.open(encoding="utf-8") as src:
                for line in src:
                    document = json.loads(line)
                    passages.update(
                        normalize(document[k]) for k in ("text", "title") if document.get(k)
                    )
    exact = {normalize(q) for q in protected if q}
    if len(exact) < 1000 or len(passages) < 1000:
        raise ValueError("Protected benchmark registry is incomplete")
    sets, index = index_questions(protected)
    sounds = {"".join(phonetic_tokens(q)) for q in protected if q}
    sounds.discard("")
    protected_exact = exact | passages
    allowed = set()
    with (FOLDER / "refined-candidates.jsonl").open(encoding="utf-8") as src:
        for line in src:
            row = json.loads(line)
            if row["source"] == "scienceqa_quarantine":
                allowed.add(row["source_id"])
    results, held_translations, counts = [], [], Counter()
    for row_index, (row, pid) in enumerate(zip(rows, splits["train"], strict=True)):
        problem = problems[pid]
        if not matches_official(row, problem, row_index):
            raise ValueError(f"Official train alignment failed at row {row_index}")
        if row["question_id"] not in allowed:
            continue
        item = candidate(row, problem, stems)
        if item is None:
            continue
        if has_holdout_overlap(item, holdout_texts):
            counts["official_holdout_overlap"] += 1
            continue
        if has_known_inconsistent_solution(item["passage_en"]):
            counts["inconsistent_source"] += 1
            continue
        if any(
            normalize(item[key]) in exact
            or "".join(phonetic_tokens(item[key])) in sounds
            or similar(item[key], sets, index)
            for key in ("question_en", "question_hi", "question_hi_source")
        ) or has_exact_protected_context(item, protected_exact):
            counts["protected_overlap"] += 1
            continue
        item.update(source_id=pid, translated_row_id=row["question_id"])
        translation_issues = blocking_translation_flags(item)
        if translation_issues:
            counts["translation_held"] += 1
            held_translations.append({"source_id": pid, "flags": translation_issues})
            continue
        results.append(item)
    with output_path.open("x", encoding="utf-8") as dst:
        for row in results:
            dst.write(json.dumps(row, ensure_ascii=False) + "\n")
    with held_path.open("x", encoding="utf-8") as dst:
        for row in held_translations:
            dst.write(json.dumps(row, ensure_ascii=False) + "\n")
    counts["candidates"] = len(results)
    print(json.dumps(counts))


if __name__ == "__main__":
    main()
