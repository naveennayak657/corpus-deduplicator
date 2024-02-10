"""Near-duplicate removal and eval-contamination checks built on MinHash LSH."""

from .contam import ContamReport, contamination_report
from .dedup import DedupResult, ShingleConfig, dedup
from .io import Doc
from .minhash import MinHasher, estimate_jaccard
from .shingle import jaccard, shingles
from .tune import tune

__version__ = "0.1.0"

__all__ = [
    "ContamReport",
    "DedupResult",
    "Doc",
    "MinHasher",
    "ShingleConfig",
    "contamination_report",
    "dedup",
    "estimate_jaccard",
    "jaccard",
    "shingles",
    "tune",
]
