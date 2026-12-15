"""Boxed final answers for preprocessing and held-out evaluation only."""

import re
from functools import lru_cache

_BOX = re.compile(r"\\boxed\s*\{")


def last_box(text: str) -> str | None:
    """Read balanced braces, including nested fractions. Reject a malformed last box."""
    start = None
    for match in _BOX.finditer(text):
        start = match.end()
    if start is None:
        return None
    depth = 1
    escaped = False
    for i in range(start, len(text)):
        c = text[i]
        if not escaped:
            depth += (c == "{") - (c == "}")
            if depth == 0:
                return text[start:i].strip() or None
        escaped = c == "\\" and not escaped
    return None


@lru_cache(maxsize=1024)
def _parse(value: str):
    from math_verify import LatexExtractionConfig, parse

    value = (last_box(value) or value).strip().strip("$")
    return parse(
        r"\boxed{" + value + "}",
        extraction_config=[LatexExtractionConfig()],
        fallback_mode="no_fallback",
        extraction_mode="first_match",
    )


def math_correct(reference: str, completion: str) -> bool:
    from math_verify import verify

    predicted = last_box(completion)
    if not predicted:
        return False
    gold, candidate = _parse(str(reference)), _parse(predicted)
    return bool(gold and candidate and verify(gold, candidate))
