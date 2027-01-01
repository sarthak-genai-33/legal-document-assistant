"""Rule-based checks on questions and answers."""

import re

DISCLAIMER = (
    "This is general information from the uploaded document, not legal advice. "
    "Please consult a qualified lawyer."
)

SENSITIVE = {
    "payment card number": re.compile(r"\b(?:\d{4}[ -]?){3}\d{4}\b"),
    "Aadhaar number": re.compile(r"(?<!\d)(?<!\d[ -])\d{4}[ -]?\d{4}[ -]?\d{4}(?![ -]?\d)"),
    "PAN": re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b"),
    "US Social Security number": re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
}

PREDICTION = re.compile(r"\b(will i win|should i sue|guarantee|chances of winning)\b", re.IGNORECASE)


def check_question(question: str) -> str | None:
    """Return the reason a question is blocked, or None when it is fine."""
    for label, pattern in SENSITIVE.items():
        if pattern.search(question):
            return f"Please remove the {label} from your question and try again."
    if PREDICTION.search(question):
        return "I can explain what the document says, but I cannot predict or advise on a case."
    return None


def cited_ids(answer: str) -> set[int]:
    return {int(n) for n in re.findall(r"\[(\d+)\]", answer)}


def citations_valid(answer: str, allowed: set[int]) -> bool:
    """An answer needs at least one citation, and only to chunks that were retrieved."""
    cited = cited_ids(answer)
    return bool(cited) and cited <= allowed
