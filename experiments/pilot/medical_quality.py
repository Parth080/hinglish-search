"""Conservative automated checks for a generated medical search question."""

import re

INTENTS = {
    "symptoms": (r"\bsymptoms?\b", r"\b(?:symptoms?|lakshan|nishani|nishaniya)\b"),
    "cause": (r"\bcauses?\b", r"\b(?:cause|causes|wajah|karan|vajah)\b"),
    "treatment": (r"\btreatments?\b", r"\b(?:treatment|treatments|ilaaj|ilaj|upchar)\b"),
    "risk": (r"\brisk\b", r"\b(?:risk|khatra|jokhim)\b"),
    "diagnose": (r"\bdiagnos\w*\b", r"\b(?:diagnosis|diagnose|diagnos|pata|janch|jaanch)\b"),
    "affected_count": (
        r"\bhow many people are affected\b",
        r"\b(?:affected|affect|prabhavit|shikar)\b",
    ),
}
PROFANITY = re.compile(
    r"\b(?:bachod\w*|bhosd\w*|madarchod\w*|behenchod\w*|fuck\w*)\b", re.IGNORECASE
)
CHILD_SOURCE = re.compile(r"\b(?:child|children|childhood|pediatric|paediatric)\b", re.IGNORECASE)
CHILD_QUERY = re.compile(
    r"\b(?:child|children|childhood|pediatric|paediatric|bach(?:ch)?(?:a|e|o|on|onke|onmein)|bache|bachche)\b",
    re.IGNORECASE,
)
CONDITION_PATTERNS = (
    r"^what is \(are\) (.+?)\s*\?+\s*$",
    r"^what are the symptoms of (.+?)\s*\?+\s*$",
    r"^what causes (.+?)\s*\?+\s*$",
    r"^what are the treatments for (.+?)\s*\?+\s*$",
    r"^who is at risk for (.+?)\s*\?+\s*$",
    r"^how to diagnose (.+?)\s*\?+\s*$",
    r"^what is the outlook for (.+?)\s*\?+\s*$",
    r"^how many people are affected by (.+?)\s*\?+\s*$",
)


def check(source, generated):
    """Return reasons for review, not a guarantee of correctness."""
    reasons = []
    if not isinstance(generated, str) or not 5 <= len(generated.strip()) <= 250:
        return ["invalid_length"]
    if re.search(r"[\u0900-\u097f]", generated):
        reasons.append("non_roman_script")
    if PROFANITY.search(generated):
        reasons.append("possible_profanity")
    if CHILD_SOURCE.search(source) and not CHILD_QUERY.search(generated):
        reasons.append("missing_child_reference")
    if re.search(r"\bwho is at risk\b", source, re.IGNORECASE) and not re.search(
        r"\b(?:who|kis|kise|kisko|kaun|kon)\b", generated, re.IGNORECASE
    ):
        reasons.append("missing_who")
    for pattern in CONDITION_PATTERNS:
        match = re.match(pattern, source.strip(), re.IGNORECASE)
        if match:
            condition = [
                token
                for token in re.sub(r"[^\w]+", " ", match.group(1).casefold()).split()
                if token not in {"in", "of", "for", "and", "or", "children", "child"}
            ]
            output = set(re.sub(r"[^\w]+", " ", generated.casefold()).split())
            if not set(condition).issubset(output):
                reasons.append("condition_changed_or_missing")
            break
    else:
        reasons.append("unrecognized_question_type")
    if re.search(r"\boutlook\b", source, re.IGNORECASE):
        reasons.append("outlook_requires_review")
    for name, (source_pattern, query_pattern) in INTENTS.items():
        if re.search(source_pattern, source, re.IGNORECASE) and not re.search(
            query_pattern, generated, re.IGNORECASE
        ):
            reasons.append("missing_" + name)
        if re.search(query_pattern, generated, re.IGNORECASE) and not re.search(
            source_pattern, source, re.IGNORECASE
        ):
            reasons.append("extra_" + name)
    source_numbers = set(re.findall(r"\d+(?:[.\-]\d+)*", source))
    if not source_numbers.issubset(set(re.findall(r"\d+(?:[.\-]\d+)*", generated))):
        reasons.append("missing_number")
    return reasons
