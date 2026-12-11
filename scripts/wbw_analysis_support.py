"""CPU dependencies for the WBW release editions.

The two internal self-check functions are extracted from the project comparison script.
The answer extractor implements the recorded strict v2 grammar. This module excludes
the historical generation engine and cannot launch inference.
"""
from math import comb
import re


# Historical precedence: bare answer, explicit answer, boxed answer, bracketed answer.
ALONE = re.compile(r"^\W*\(?([A-E])\)?\W*$")
EXPLICIT = re.compile(
    r"answer\s*(?:is|:)\s*(?:indeed|still|clearly|definitely)?\s*[:\-]?\s*[\*\s\\\(\[\{]*"
    r"(?:boxed\{)?\s*(?:\\text\{)?\s*\(?([A-E])\b",
    re.I,
)
BOXED = re.compile(r"\\boxed\{\s*(?:\\text\{)?\s*\(?([A-E])\b")
BRACKET = re.compile(r"\(([A-E])\)")


def extract_letter(text):
    cleaned = text.strip()
    bare = ALONE.match(cleaned)
    if bare:
        return bare[1]
    for expression in (EXPLICIT, BOXED, BRACKET):
        matches = expression.findall(cleaned)
        if matches:
            return matches[-1].upper()
    return None


def mcnemar(x, y):
    b = sum(p and not q for p, q in zip(x, y)); c = sum(q and not p for p, q in zip(x, y)); n = b + c
    return b, c, (min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) * 0.5 ** n) if n else 1.0)


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i]); adj = [0.0] * len(ps); run = 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - k) * ps[i])); adj[i] = run
    return adj
