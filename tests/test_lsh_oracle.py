import numpy as np
import pytest

from corpus_deduplicator.lsh import LSHIndex, build_index, verify_pairs
from corpus_deduplicator.minhash import MinHasher
from corpus_deduplicator.oracle import all_pairs, pairs_above
from corpus_deduplicator.shingle import shingles


def test_identical_documents_collide_and_unrelated_ones_do_not():
    texts = [
        "reset your password from the account page and sign in again",
        "reset your password from the account page and sign in again",
        "invoices are generated on the first day of the month and listed",
    ]
    sets = [shingles(t) for t in texts]
    sigs = MinHasher(64, 0).signatures(sets)
    assert build_index(sigs, 16, 4).candidate_pairs() == [(0, 1)]


def test_query_returns_documents_sharing_a_bucket():
    index = LSHIndex(2, 2)
    index.add(7, np.array([1, 2, 3, 4], dtype=np.uint64))
    index.add(9, np.array([1, 2, 9, 9], dtype=np.uint64))
    assert len(index) == 2
    assert index.query(np.array([1, 2, 0, 0], dtype=np.uint64)) == {7, 9}
    assert index.query(np.array([0, 0, 3, 4], dtype=np.uint64)) == {7}
    assert index.query(np.array([5, 5, 5, 5], dtype=np.uint64)) == set()


def test_index_validates_shapes():
    with pytest.raises(ValueError):
        LSHIndex(0, 3)
    with pytest.raises(ValueError):
        LSHIndex(4, 4).add(0, np.zeros(8, dtype=np.uint64))


def test_verify_drops_candidates_below_threshold():
    sets = [frozenset({1, 2, 3, 4}), frozenset({1, 2, 3, 5}), frozenset({9})]
    kept = verify_pairs([(0, 1), (0, 2)], sets, 0.5)
    assert kept == [(0, 1, 3 / 5)]


def test_oracle_all_pairs_hand_values():
    sets = [frozenset({1, 2, 3}), frozenset({2, 3, 4}), frozenset(), frozenset()]
    i, j, jac = all_pairs(sets)
    got = {(a, b): v for a, b, v in zip(i.tolist(), j.tolist(), jac.tolist(), strict=True)}
    assert got[(0, 1)] == 0.5
    assert got[(0, 2)] == 0.0
    assert got[(2, 3)] == 1.0
    assert pairs_above(sets, 0.5) == {(0, 1), (2, 3)}


def test_oracle_refuses_large_samples():
    with pytest.raises(ValueError):
        all_pairs([frozenset({1})] * 1001)
