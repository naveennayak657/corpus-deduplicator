from hypothesis import given
from hypothesis import strategies as st

from corpus_deduplicator.cluster import (
    UnionFind,
    chaining_report,
    choose_representative,
    star_clusters,
    union_clusters,
)


def test_union_find_components():
    uf = UnionFind(6)
    uf.union(0, 1)
    uf.union(1, 2)
    uf.union(4, 5)
    assert uf.find(0) == uf.find(2) != uf.find(3)
    assert uf.find(4) == uf.find(5)


def test_representative_is_longest_then_lowest_id():
    ids = ["d", "b", "a", "c"]
    assert choose_representative([0, 1, 2, 3], [5, 9, 9, 2], ids) == 2
    assert choose_representative([0, 3], [5, 0, 0, 5], ids) == 3


CHAIN_EDGES = [(0, 1, 0.75), (1, 2, 0.75)]  # A~B, B~C; A and C are 0.55 apart


def test_union_puts_chain_in_one_cluster_and_star_splits_it():
    lengths, ids = [10, 10, 10], ["a", "b", "c"]
    union = union_clusters(3, CHAIN_EDGES, lengths, ids)
    assert [c.members for c in union] == [(0, 1, 2)]
    star = star_clusters(3, CHAIN_EDGES, lengths, ids)
    assert [(c.representative, c.members) for c in star] == [(0, (0, 1)), (2, (2,))]


def test_star_representative_follows_length_not_position():
    star = star_clusters(3, CHAIN_EDGES, [5, 9, 5], ["a", "b", "c"])
    assert [(c.representative, c.members) for c in star] == [(1, (0, 1, 2))]


def test_chaining_report_lists_pairs_below_threshold():
    sets = [frozenset(range(0, 10)), frozenset(range(3, 13)), frozenset(range(6, 16))]
    clusters = union_clusters(3, [(0, 1, 0.54), (1, 2, 0.54)], [1, 1, 1], ["a", "b", "c"])
    chains, skipped = chaining_report(clusters, sets, 0.5)
    assert skipped == 0
    assert len(chains) == 1
    ((i, j, sim),) = chains[0].weak_pairs
    assert (i, j) == (0, 2)
    assert abs(sim - 4 / 16) < 1e-12


def test_chaining_report_skips_oversized_clusters():
    sets = [frozenset({i}) for i in range(5)]
    clusters = union_clusters(5, [(i, i + 1, 1.0) for i in range(4)], [1] * 5, list("abcde"))
    assert chaining_report(clusters, sets, 0.9, max_cluster=4) == ([], 1)


@given(
    st.integers(2, 12).flatmap(
        lambda n: st.tuples(
            st.just(n),
            st.lists(st.tuples(st.integers(0, n - 1), st.integers(0, n - 1)), max_size=25),
        )
    )
)
def test_star_clusters_partition_and_every_member_touches_its_representative(case):
    n, raw = case
    edges = [(min(a, b), max(a, b), 1.0) for a, b in raw if a != b]
    ids = [f"d{i:02d}" for i in range(n)]
    clusters = star_clusters(n, edges, [1] * n, ids)
    seen = sorted(m for c in clusters for m in c.members)
    assert seen == list(range(n))
    linked = {frozenset((a, b)) for a, b, _ in edges}
    for c in clusters:
        for m in c.members:
            assert m == c.representative or frozenset((m, c.representative)) in linked
