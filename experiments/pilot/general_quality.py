"""Guard obvious meaning changes in fictional multi-domain examples."""

import re

from experiments.pilot.medical_quality import PROFANITY


def check(source, generated, service="", answers=()):
    if not isinstance(generated, str) or not 5 <= len(generated.strip()) <= 250:
        return ["invalid_length"]
    issues = []
    if re.search(r"[\u0900-\u097f]", generated):
        issues.append("non_roman_script")
    if PROFANITY.search(generated):
        issues.append("possible_profanity")
    source_folded = source.casefold()
    generated_folded = generated.casefold()
    if re.search(
        r"\b(?:chahiye|chaahiye|chaiye|should|must|ought)\b", generated_folded
    ) and not re.search(
        r"\b(?:should|must|ought|needs?|requires?|necessary)\b|चाहिए", source_folded
    ):
        issues.append("possible_added_obligation")
    if re.search(r"\b(?:who|what person|which person)\b", source_folded) and not re.search(
        r"\b(?:who|which person|what person|kaun|kon|kis|kisne|kisko|kise|kaunse)\b",
        generated_folded,
    ):
        issues.append("person_question_may_have_changed")
    if (
        re.search(r"\bclimate\b", source_folded)
        and re.search(r"\b(?:mausam|mosam)\b", generated_folded)
        and not re.search(r"\b(?:climate|jalvayu|jalvayoo)\b", generated_folded)
    ):
        issues.append("climate_may_have_changed_to_weather")
    if re.search(r"\bplethora\b", source_folded) and not re.search(
        r"\b(?:plethora|many|numerous|bahut|bohot|bohat|kai|dher)\b", generated_folded
    ):
        issues.append("quantity_qualifier_may_be_missing")
    if re.search(r"\bmore common\b", source_folded) and not re.search(
        r"\b(?:more|zyada|zyadaatar|adhik|zyaada)\b", generated_folded
    ):
        issues.append("comparative_may_be_missing")
    for answer in answers:
        if not isinstance(answer, str):
            continue
        answer = " ".join(answer.casefold().split())
        if len(answer) >= 4 and answer not in source_folded and answer in generated_folded:
            issues.append("possible_answer_leak")
            break
    source_tokens = {token.casefold() for token in re.findall(r"\b[A-Za-z]+\b", source)}
    added_caps = {
        token.casefold()
        for token in re.findall(r"\b[A-Z][a-z][A-Za-z-]*\b", generated)
        if token.casefold()
        not in {
            "kis",
            "kaun",
            "kaunsa",
            "kaunsi",
            "kya",
            "kahan",
            "kitne",
            "kitni",
            "kitna",
            "kab",
            "jab",
            "is",
            "har",
            "pehla",
            "pehli",
            "pehle",
            "ab",
            "zyadatar",
            "kuch",
        }
    }
    if any(
        any(part not in source_tokens for part in re.findall(r"[a-z]+", token))
        for token in added_caps
    ):
        issues.append("possible_added_name")
    hindi_terms = (
        ("नहीं", r"\b(?:nahi|nahin|nhi|no|not)\b", "missing_negation"),
        ("खराब", r"\b(?:kharaab|kharab|kharap|bura|buri|bad)\b", "missing_bad_condition"),
        ("पैसे", r"\b(?:paisa|paise|pese|money|cash)\b", "missing_money"),
    )
    for original, variants, reason in hindi_terms:
        if original in source and not re.search(variants, generated, re.IGNORECASE):
            issues.append(reason)
    if re.search(r"(?<!\w)दर(?!\w)", source) and not re.search(
        r"\b(?:dar|rate|rates)\b", generated, re.IGNORECASE
    ):
        issues.append("missing_rate")
    if service and not re.search(
        r"(?<!\w)" + re.escape(service) + r"(?!\w)", generated, re.IGNORECASE
    ):
        issues.append("missing_service")
    for name in re.findall(r"\b[A-Z][a-zA-Z]+(?:[ -][A-Z][a-zA-Z]+)+\b", source):
        if name.casefold() == "united states" and re.search(
            r"\b(?:usa|us)\b", generated, re.IGNORECASE
        ):
            continue
        name_tokens = {t.casefold() for t in re.findall(r"[A-Za-z]+", name)}
        output_tokens = {t.casefold() for t in re.findall(r"[A-Za-z]+", generated)}
        if not name_tokens.issubset(output_tokens):
            issues.append("proper_name_changed_or_missing")
            break
    markers = (
        (r"^who\b", r"\b(?:kaun|kon|kis|kise|kisne|kisko|kiske|who)\b", "missing_who"),
        (r"^when\b", r"\b(?:kab|when|kis saal|kaunse saal|jab)\b", "missing_when"),
        (r"^where\b", r"\b(?:kahan|kaha|kidhar|where|kis rank)\b", "missing_where"),
        (r"^how many\b", r"\b(?:kitne|kitni|kitna|how many)\b", "missing_quantity"),
    )
    for source_pattern, query_pattern, name in markers:
        if re.search(source_pattern, source.strip(), re.IGNORECASE) and not re.search(
            query_pattern, generated, re.IGNORECASE
        ):
            issues.append(name)
    numbers = set(re.findall(r"\d+(?:[.\-]\d+)*", source))
    if not numbers.issubset(set(re.findall(r"\d+(?:[.\-]\d+)*", generated))):
        issues.append("missing_number")
    if re.search(r"\bfourth\b", source, re.IGNORECASE) and re.search(
        r"\b(?:chaudha|chaudah|chaudaha)\b", generated, re.IGNORECASE
    ):
        issues.append("ordinal_mistranslation")
    if re.search(r"\bwho was responsible for getting\b", source, re.IGNORECASE):
        issues.append("causative_requires_review")
    if len(re.findall(r"\border(?:ed|s|ing)?\b", source, re.IGNORECASE)) >= 2:
        issues.append("multiple_orders_require_review")
    if re.search(r"\bcover(?:ed|s|ing)?\b", source, re.IGNORECASE) and not re.search(
        r"\b(?:cover\w*|dhak\w*|dhakaa|dhaka|covered)\b", generated, re.IGNORECASE
    ):
        issues.append("covering_action_requires_review")
    if re.search(r"\b(?:received|recieved)\b", source, re.IGNORECASE) and not re.search(
        r"\b(?:receive|received|mila|mili|mile|prapt)\b", generated, re.IGNORECASE
    ):
        issues.append("receiving_action_missing")
    if (
        re.match(r"^what\b", source.strip(), re.IGNORECASE)
        and re.search(r"\b(?:kahan|kaha|kidhar)\b", generated, re.IGNORECASE)
        and not re.search(r"\bwhere\b", source, re.IGNORECASE)
    ):
        issues.append("what_changed_to_where")
    if (
        re.match(r"^what\b", source.strip(), re.IGNORECASE)
        and re.search(r"\bkab\b", generated, re.IGNORECASE)
        and not re.search(r"\bwhen\b", source, re.IGNORECASE)
    ):
        issues.append("what_changed_to_when")
    if re.search(r"\b(?:set to|scheduled to|planned to)\b", source, re.IGNORECASE):
        issues.append("planned_event_requires_review")
    if re.search(r"\bhow long\b", source, re.IGNORECASE) and not re.search(
        r"\b(?:how long|kitni der|kitna time|kitne din|kitni dair|kitni muddat|kitne samay|kab tak)\b",
        generated,
        re.IGNORECASE,
    ):
        issues.append("missing_duration")
    if re.search(r"\bhow long\b", source, re.IGNORECASE) and re.search(
        r"\b(?:kaise|how to)\b", generated, re.IGNORECASE
    ):
        issues.append("added_how_to")
    if re.search(r"\bhow long can i access\b", source, re.IGNORECASE) and re.search(
        r"\b(?:karne mein|karne me|lagti|lagta|takes?)\b", generated, re.IGNORECASE
    ):
        issues.append("access_window_changed_to_latency")
    if re.search(r"\bhow long can .+ be\b", source, re.IGNORECASE):
        issues.append("length_requires_review")
    if re.search(r"^what book\b", source.strip(), re.IGNORECASE) and not re.search(
        r"\b(?:book|kitab|kitaab|pustak)\b", generated, re.IGNORECASE
    ):
        issues.append("missing_book")
    if re.search(r"\b(?:bhaag|fled|flee|escape)\b", generated, re.IGNORECASE) and not re.search(
        r"\b(?:fled|flee|escape|ran away)\b", source, re.IGNORECASE
    ):
        issues.append("possible_added_fleeing")
    return issues
