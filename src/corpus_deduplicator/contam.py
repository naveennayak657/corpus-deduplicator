"""Eval-contamination report: nearest training document for every evaluation item."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from .dedup import ShingleConfig
from .io import Doc
from .lsh import build_index
from .minhash import MinHasher
from .shingle import jaccard
from .tune import RECALL_NUM_PERM, recall_weighted

CONTAMINATED = "contaminated"
CLEAN = "clean"


@dataclass(frozen=True)
class ContamItem:
    eval_id: str
    train_id: str | None  # None when no training document was even a candidate
    jaccard: float
    verdict: str


@dataclass(frozen=True)
class ContamReport:
    threshold: float
    bands: int
    rows: int
    items: tuple[ContamItem, ...]

    @property
    def contaminated(self) -> tuple[ContamItem, ...]:
        return tuple(i for i in self.items if i.verdict == CONTAMINATED)

    @property
    def rate(self) -> float:
        return len(self.contaminated) / len(self.items) if self.items else 0.0


def contamination_report(
    train: Sequence[Doc],
    evals: Sequence[Doc],
    threshold: float = 0.7,
    shingling: ShingleConfig | None = None,
    num_perm: int = RECALL_NUM_PERM,
    seed: int = 0,
) -> ContamReport:
    """For each eval item find its best-matching training item by exact Jaccard.

    Candidates come from an LSH index tuned for recall at `threshold - 0.1` (weights 0.1 and
    0.9). Every candidate is verified exactly; the best is the highest Jaccard, ties to the
    lowest training id. An item is `contaminated` when that Jaccard reaches `threshold`.
    """
    shingling = shingling or ShingleConfig()
    bands, rows = recall_weighted(threshold, num_perm)
    hasher = MinHasher(num_perm, seed)
    train_sets = shingling.shingle_all(train)
    eval_sets = shingling.shingle_all(evals)
    index = build_index(hasher.signatures(train_sets), bands, rows)
    items = []
    for doc, shingle_set in zip(evals, eval_sets, strict=True):
        best_id: str | None = None
        best = 0.0
        for cand in index.query(hasher.signature(shingle_set)):
            sim = jaccard(shingle_set, train_sets[cand])
            tid = train[cand].id
            if best_id is None or sim > best or (sim == best and tid < best_id):
                best_id, best = tid, sim
        verdict = CONTAMINATED if best_id is not None and best >= threshold else CLEAN
        items.append(ContamItem(doc.id, best_id, best, verdict))
    return ContamReport(threshold, bands, rows, tuple(items))


def format_report(report: ContamReport, limit: int = 40) -> str:
    flagged = report.contaminated
    lines = [
        f"threshold {report.threshold:.2f}, candidates from {report.bands} bands x "
        f"{report.rows} rows",
        f"eval items {len(report.items)}, contaminated {len(flagged)}, rate {report.rate:.4f}",
        "",
        "  eval id       best training id   jaccard  verdict",
    ]
    ranked = sorted(flagged, key=lambda i: (-i.jaccard, i.eval_id))
    for item in ranked[:limit]:
        lines.append(
            f"  {item.eval_id:<12}  {item.train_id or '-':<17}  {item.jaccard:7.3f}  {item.verdict}"
        )
    if len(ranked) > limit:
        lines.append(f"  ... {len(ranked) - limit} more contaminated items")
    return "\n".join(lines)
