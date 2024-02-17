"""Union-find and star clustering, representative choice and the chaining report."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import combinations

from .shingle import jaccard

Edge = tuple[int, int, float]


class UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))
        self.size = [1] * n

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.size[ra] < self.size[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        self.size[ra] += self.size[rb]


def choose_representative(
    members: Sequence[int], lengths: Sequence[int], ids: Sequence[str]
) -> int:
    """Longest document first, then lowest id."""
    return min(members, key=lambda m: (-lengths[m], ids[m]))


@dataclass(frozen=True)
class Cluster:
    representative: int
    members: tuple[int, ...]  # sorted, includes the representative


def union_clusters(
    n: int, edges: Sequence[Edge], lengths: Sequence[int], ids: Sequence[str]
) -> list[Cluster]:
    """Connected components of the similarity graph (transitive closure)."""
    uf = UnionFind(n)
    for i, j, _ in edges:
        uf.union(i, j)
    groups: dict[int, list[int]] = {}
    for doc in range(n):
        groups.setdefault(uf.find(doc), []).append(doc)
    clusters = [Cluster(choose_representative(m, lengths, ids), tuple(m)) for m in groups.values()]
    return sorted(clusters, key=lambda c: c.members[0])


def star_clusters(
    n: int, edges: Sequence[Edge], lengths: Sequence[int], ids: Sequence[str]
) -> list[Cluster]:
    """Greedy star clustering: every member has an edge to its representative.

    Documents are visited longest first (then lowest id). An unassigned document becomes
    a representative and claims all its unassigned neighbours. A member never becomes a
    representative, so two documents share a cluster only if one of them is within the
    threshold of the representative.
    """
    adjacent: list[list[int]] = [[] for _ in range(n)]
    for i, j, _ in edges:
        adjacent[i].append(j)
        adjacent[j].append(i)
    assigned = [False] * n
    clusters: list[Cluster] = []
    for rep in sorted(range(n), key=lambda d: (-lengths[d], ids[d])):
        if assigned[rep]:
            continue
        assigned[rep] = True
        members = [rep]
        for other in sorted(adjacent[rep]):
            if not assigned[other]:
                assigned[other] = True
                members.append(other)
        clusters.append(Cluster(rep, tuple(sorted(members))))
    return sorted(clusters, key=lambda c: c.members[0])


@dataclass(frozen=True)
class Chain:
    """A union-find cluster holding member pairs below the threshold."""

    members: tuple[int, ...]
    weak_pairs: tuple[Edge, ...]  # (i, j, exact jaccard), i < j, sorted by (i, j)


def chaining_report(
    clusters: Sequence[Cluster],
    shingle_sets: Sequence[frozenset[int]],
    threshold: float,
    max_cluster: int = 400,
) -> tuple[list[Chain], int]:
    """Clusters where transitive closure joined documents that are not similar.

    Clusters larger than `max_cluster` are not examined pairwise; their count is returned
    as the second value so the caller can say so.
    """
    chains: list[Chain] = []
    skipped = 0
    for cluster in clusters:
        if len(cluster.members) < 3:
            continue
        if len(cluster.members) > max_cluster:
            skipped += 1
            continue
        weak = []
        for i, j in combinations(cluster.members, 2):
            sim = jaccard(shingle_sets[i], shingle_sets[j])
            if sim < threshold:
                weak.append((i, j, sim))
        if weak:
            chains.append(Chain(cluster.members, tuple(weak)))
    return chains, skipped
