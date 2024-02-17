"""Near-duplicate removal: shingle, MinHash, LSH candidates, exact verification, cluster."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

from .cluster import Chain, Cluster, chaining_report, star_clusters, union_clusters
from .io import Doc
from .lsh import build_index, verify_pairs
from .minhash import MinHasher
from .shingle import shingles
from .tune import RECALL_NUM_PERM, recall_weighted


@dataclass(frozen=True)
class ShingleConfig:
    k: int = 3
    unit: str = "word"
    strip_patterns: tuple[str, ...] = ()

    def shingle_all(self, docs: Sequence[Doc]) -> list[frozenset[int]]:
        return [shingles(d.text, self.k, self.unit, self.strip_patterns) for d in docs]


def similar_pairs(
    shingle_sets: Sequence[frozenset[int]],
    threshold: float,
    num_perm: int = RECALL_NUM_PERM,
    seed: int = 0,
) -> list[tuple[int, int, float]]:
    """Pairs with exact Jaccard >= threshold among LSH candidates (recall-weighted bands)."""
    bands, rows = recall_weighted(threshold, num_perm)
    sigs = MinHasher(num_perm, seed).signatures(shingle_sets)
    candidates = build_index(sigs, bands, rows).candidate_pairs()
    return verify_pairs(candidates, shingle_sets, threshold)


@dataclass
class DedupResult:
    clusters: list[Cluster]
    kept: list[int]  # input indices of the representatives, ascending
    edges: int
    chains: list[Chain] = field(default_factory=list)
    chains_skipped: int = 0


def dedup(
    docs: Sequence[Doc],
    threshold: float = 0.8,
    mode: str = "star",
    shingling: ShingleConfig | None = None,
    num_perm: int = RECALL_NUM_PERM,
    seed: int = 0,
) -> DedupResult:
    """Cluster near-duplicates and keep one representative per cluster.

    `star` keeps every member within `threshold` of its representative. `union` merges
    transitively and reports where that chained dissimilar documents together.
    Deterministic: the same documents and seed give the same result, and deduplicating
    the survivors again removes nothing.
    """
    if mode not in ("star", "union"):
        raise ValueError("mode must be 'star' or 'union'")
    shingling = shingling or ShingleConfig()
    sets = shingling.shingle_all(docs)
    ids = [d.id for d in docs]
    lengths = [len(d.text.split()) for d in docs]
    edges = similar_pairs(sets, threshold, num_perm, seed)
    if mode == "star":
        clusters = star_clusters(len(docs), edges, lengths, ids)
        result = DedupResult(clusters, [], len(edges))
    else:
        clusters = union_clusters(len(docs), edges, lengths, ids)
        chains, skipped = chaining_report(clusters, sets, threshold)
        result = DedupResult(clusters, [], len(edges), chains, skipped)
    result.kept = sorted(c.representative for c in clusters)
    return result
