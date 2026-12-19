"""Conservative flags for question/passage relevance; never certify medical correctness."""

import re

from experiments.pilot.medical_quality import CONDITION_PATTERNS

STOP = {"the", "and", "for", "with", "what", "about", "including", "also", "known", "are"}


def flags(question, passage):
    result = []
    condition = None
    for pattern in CONDITION_PATTERNS:
        match = re.match(pattern, question.strip(), re.IGNORECASE)
        if match:
            condition = match.group(1)
            break
    if condition is None:
        return ["unrecognized_question"]
    tokens = {x for x in re.findall(r"[a-z0-9]{4,}", condition.lower()) if x not in STOP}
    text = set(re.findall(r"[a-z0-9]{4,}", passage.lower()))
    if tokens and len(tokens & text) / len(tokens) < 0.5:
        result.append("low_condition_overlap")
    if re.search(r"who is at risk", question, re.IGNORECASE) and re.search(
        r"\b(?:no serious risks|no significant risks|harmless.{0,30}test)\b", passage, re.IGNORECASE
    ):
        result.append("procedure_risk_not_who")
    if re.search(r"what is \(are\)", question, re.IGNORECASE) and re.match(
        r"there are (?:different|several|many) types", passage, re.IGNORECASE
    ):
        result.append("types_may_not_define")
    if re.search(r"what is \(are\)", question, re.IGNORECASE) and tokens:
        first_sentence = re.split(r"(?<=[.!?।])\s+", passage, maxsplit=1)[0]
        first_words = set(re.findall(r"[a-z0-9]{4,}", first_sentence.lower()))
        if len(tokens & first_words) / len(tokens) < 0.5:
            result.append("definition_may_be_indirect")
    return result
