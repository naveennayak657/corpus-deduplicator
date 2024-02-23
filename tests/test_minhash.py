import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from corpus_deduplicator import synth
from corpus_deduplicator.minhash import PRIME, MinHasher, estimate_jaccard, mulmod
from corpus_deduplicator.shingle import jaccard, shingles

residue = st.integers(0, PRIME - 1)


@settings(deadline=None)
@given(st.lists(st.tuples(residue, residue), min_size=1, max_size=20))
def test_mulmod_matches_python_integers(pairs):
    a = np.array([p[0] for p in pairs], dtype=np.uint64)
    x = np.array([p[1] for p in pairs], dtype=np.uint64)
    expected = [(p[0] * p[1]) % PRIME for p in pairs]
    assert mulmod(a, x).tolist() == expected


def test_mulmod_extremes():
    top = np.array([PRIME - 1, 0, 1, PRIME - 1], dtype=np.uint64)
    other = np.array([PRIME - 1, PRIME - 1, PRIME - 1, 1], dtype=np.uint64)
    assert mulmod(top, other).tolist() == [
        (int(a) * int(b)) % PRIME for a, b in zip(top, other, strict=True)
    ]


def test_signature_is_the_minimum_of_the_hash_family():
    hasher = MinHasher(8, seed=3)
    xs = [5, 12345678901234567, 2**63 + 9]
    sig = hasher.signature(frozenset(xs))
    for k in range(8):
        a, b = int(hasher.a[k]), int(hasher.b[k])
        assert int(sig[k]) == min((a * (x % PRIME) + b) % PRIME for x in xs)


def test_same_seed_same_signatures_and_different_seed_differs():
    s = shingles("the cat sat on the mat and then went home")
    assert np.array_equal(MinHasher(64, 5).signature(s), MinHasher(64, 5).signature(s))
    assert not np.array_equal(MinHasher(64, 5).signature(s), MinHasher(64, 6).signature(s))


def test_identical_sets_agree_everywhere_and_disjoint_sets_rarely():
    hasher = MinHasher(256, 1)
    a = shingles("one two three four five six seven")
    b = shingles("alpha beta gamma delta epsilon zeta eta")
    assert estimate_jaccard(hasher.signature(a), hasher.signature(a)) == 1.0
    assert estimate_jaccard(hasher.signature(a), hasher.signature(b)) < 0.03


def test_empty_set_maps_to_the_sentinel():
    sig = MinHasher(4, 0).signature(frozenset())
    assert sig.tolist() == [PRIME] * 4


def test_estimator_error_with_512_permutations():
    rng = synth.Rng(77)
    hasher = MinHasher(512, 11)
    errors = []
    for n in range(200):
        base = synth.make_doc(rng, synth.TOPICS[n % 6], 100, 200)
        target = 0.1 + 0.8 * n / 199
        variant, _ = synth.derive(base, target, rng, "substitute", tol=0.05)
        a, b = synth._shingle_set(base), synth._shingle_set(variant)
        exact = jaccard(a, b)
        errors.append(estimate_jaccard(hasher.signature(a), hasher.signature(b)) - exact)
    assert float(np.mean(np.abs(errors))) <= 0.025
    assert abs(float(np.mean(errors))) <= 0.01
