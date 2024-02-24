from hypothesis import given
from hypothesis import strategies as st

from corpus_deduplicator.shingle import (
    DEFAULT_SIGNATURE_PATTERNS,
    jaccard,
    normalise,
    shingles,
)


def test_word_trigram_fixture():
    a = shingles("the cat sat on the mat")
    b = shingles("the cat sat on a mat")
    assert len(a) == 4
    assert len(b) == 4
    assert len(a & b) == 2
    assert jaccard(a, b) == 1 / 3


def test_shingles_are_64_bit_and_stable():
    s = shingles("the cat sat on the mat")
    assert all(0 <= h < 2**64 for h in s)
    assert s == shingles("the cat sat on the mat")


def test_case_whitespace_and_punctuation_do_not_matter():
    assert shingles("The  CAT sat\non the mat!") == shingles("the cat sat on the mat")


def test_nfkc_folds_compatibility_characters():
    assert normalise("ＡＢＣ ｆｉｌｅ   x") == "abc file x"
    assert shingles("ＡＢＣ　ｄｅｆ ghi") == shingles("abc def ghi")


def test_strip_patterns_remove_signatures():
    body = "reset your password from the account page"
    signed = body + ". Thanks for contacting the Helpdesk Team"
    assert jaccard(shingles(body), shingles(signed)) < 1.0
    assert shingles(signed, strip_patterns=DEFAULT_SIGNATURE_PATTERNS) == shingles(body)


def test_char_shingles():
    assert len(shingles("abcdef", k=3, unit="char")) == 4
    assert shingles("ab cd", k=2, unit="char") == shingles("ab  cd", k=2, unit="char")


def test_short_and_blank_documents():
    assert len(shingles("two words")) == 1
    assert shingles("") == frozenset()
    assert shingles("   ") == frozenset()


def test_invalid_arguments():
    import pytest

    with pytest.raises(ValueError):
        shingles("a b c", k=0)
    with pytest.raises(ValueError):
        shingles("a b c", unit="byte")


def test_jaccard_edge_cases():
    assert jaccard(frozenset(), frozenset()) == 1.0
    assert jaccard(frozenset({1}), frozenset()) == 0.0
    assert jaccard(frozenset({1, 2}), frozenset({1, 2})) == 1.0


@given(st.sets(st.integers(0, 40)), st.sets(st.integers(0, 40)))
def test_jaccard_symmetric_and_bounded(a, b):
    assert jaccard(a, b) == jaccard(b, a)
    assert 0.0 <= jaccard(a, b) <= 1.0
