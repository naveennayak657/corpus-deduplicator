"""Text normalisation and hashed k-gram shingles."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable, Sequence
from hashlib import blake2b

_WORD = re.compile(r"\w+")
_SPACE = re.compile(r"\s+")

# Sign-offs appended by help-desk tooling. Pass to `normalise` to ignore them.
DEFAULT_SIGNATURE_PATTERNS: tuple[str, ...] = (
    r"(?:thanks for contacting|best regards from|sent by the support desk)[^.]*\.?\s*$",
)


def normalise(text: str, strip_patterns: Iterable[str] = ()) -> str:
    """NFKC, case-fold, optional boilerplate stripping, whitespace collapse.

    Patterns are applied to the case-folded text, so write them in lower case.
    """
    out = unicodedata.normalize("NFKC", text).casefold()
    for pattern in strip_patterns:
        out = re.sub(pattern, " ", out)
    return _SPACE.sub(" ", out).strip()


def tokens(text: str) -> list[str]:
    """Word tokens of already-normalised text (punctuation is dropped)."""
    return _WORD.findall(text)


def _hash64(gram: str) -> int:
    return int.from_bytes(blake2b(gram.encode("utf-8"), digest_size=8).digest(), "big")


def shingles(
    text: str,
    k: int = 3,
    unit: str = "word",
    strip_patterns: Sequence[str] = (),
) -> frozenset[int]:
    """Set of 64-bit hashes of the word (or character) k-grams of `text`.

    A document shorter than k units yields one shingle covering all of it, so short
    documents are comparable instead of empty. Blank documents yield the empty set.
    """
    if k < 1:
        raise ValueError("k must be at least 1")
    if unit not in ("word", "char"):
        raise ValueError("unit must be 'word' or 'char'")
    clean = normalise(text, strip_patterns)
    if unit == "word":
        units: Sequence[str] = tokens(clean)
        joiner = " "
    else:
        units = clean
        joiner = ""
    if not units:
        return frozenset()
    if len(units) < k:
        return frozenset({_hash64(joiner.join(units))})
    return frozenset(_hash64(joiner.join(units[i : i + k])) for i in range(len(units) - k + 1))


def jaccard(a: frozenset[int] | set[int], b: frozenset[int] | set[int]) -> float:
    """Exact Jaccard similarity. Two empty sets are identical, so 1.0."""
    if not a and not b:
        return 1.0
    inter = len(a & b)
    return inter / (len(a) + len(b) - inter)
