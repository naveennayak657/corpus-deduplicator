"""Command line interface: gen, tune, dedup, contam, audit."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from . import synth
from .audit import TOLERANCE, format_audit, run_audit
from .cluster import Chain
from .contam import contamination_report, format_report
from .dedup import ShingleConfig, dedup
from .io import Doc, read_jsonl, write_json, write_jsonl
from .shingle import DEFAULT_SIGNATURE_PATTERNS
from .tune import RECALL_NUM_PERM, format_curve, tune, tune_detail


def _add_shingle_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--k", type=int, default=3, help="shingle size (default 3)")
    p.add_argument("--unit", choices=["word", "char"], default="word")
    p.add_argument(
        "--strip",
        action="append",
        default=[],
        metavar="REGEX",
        help="lower-case regex removed before shingling (repeatable)",
    )
    p.add_argument(
        "--strip-signatures",
        action="store_true",
        help="remove common help-desk sign-offs before shingling",
    )


def _shingling(args: argparse.Namespace) -> ShingleConfig:
    patterns = tuple(args.strip)
    if args.strip_signatures:
        patterns += DEFAULT_SIGNATURE_PATTERNS
    return ShingleConfig(args.k, args.unit, patterns)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="corpus-deduplicator", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    g = sub.add_parser("gen", help="write the seeded synthetic corpus")
    g.add_argument("--seed", type=int, default=9)
    g.add_argument("--out", type=Path, default=Path(".tmp/data"))

    t = sub.add_parser("tune", help="choose bands and rows and print the S-curve")
    t.add_argument("--threshold", type=float, default=0.7)
    t.add_argument("--perms", type=int, default=128)
    t.add_argument("--fp-weight", type=float, default=0.5)
    t.add_argument("--fn-weight", type=float, default=0.5)

    d = sub.add_parser("dedup", help="remove near-duplicates from a JSONL corpus")
    d.add_argument("corpus", type=Path)
    d.add_argument("--threshold", type=float, default=0.8)
    d.add_argument("--mode", choices=["star", "union"], default="star")
    d.add_argument("--perms", type=int, default=RECALL_NUM_PERM)
    d.add_argument("--seed", type=int, default=0)
    d.add_argument(
        "--out",
        type=Path,
        help="kept documents (default: the corpus path with its suffix replaced by .dedup.jsonl)",
    )
    d.add_argument("--clusters", type=Path, help="write clusters as JSON")
    _add_shingle_args(d)

    c = sub.add_parser("contam", help="report eval items that have near-copies in training")
    c.add_argument("train", type=Path)
    c.add_argument("eval", type=Path)
    c.add_argument("--threshold", type=float, default=0.7)
    c.add_argument("--perms", type=int, default=RECALL_NUM_PERM)
    c.add_argument("--seed", type=int, default=0)
    c.add_argument("--report", type=Path, help="write every eval item as JSON")
    _add_shingle_args(c)

    a = sub.add_parser("audit", help="empirical candidate rate versus the S-curve")
    a.add_argument("--threshold", type=float, default=0.7)
    a.add_argument("--perms", type=int, default=128)
    a.add_argument("--seeds", type=int, default=20)
    a.add_argument("--sample", type=int, default=1000)
    a.add_argument("--data-seed", type=int, default=9)
    return parser


def _cmd_gen(args: argparse.Namespace) -> int:
    corpus = synth.generate(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.out / "train.jsonl", corpus.train)
    write_jsonl(args.out / "eval.jsonl", corpus.evals)
    write_json(args.out / "truth.json", corpus.truth)
    print(f"wrote {len(corpus.train)} train and {len(corpus.evals)} eval documents to {args.out}")
    return 0


def _cmd_tune(args: argparse.Namespace) -> int:
    result = tune_detail(args.threshold, args.perms, args.fp_weight, args.fn_weight)
    print(format_curve(result, args.perms))
    return 0


def _name(docs: Sequence[Doc], idx: int) -> str:
    return docs[idx].id


def _print_chains(
    docs: Sequence[Doc], chains: Sequence[Chain], skipped: int, top: int = 10
) -> None:
    if not chains and not skipped:
        print("chaining report: no cluster joins documents below the threshold")
        return
    print(f"chaining report: {len(chains)} union-find clusters contain pairs below the threshold")
    for chain in sorted(chains, key=lambda c: (-len(c.weak_pairs), c.members))[:top]:
        weakest = min(chain.weak_pairs, key=lambda p: (p[2], p[0], p[1]))
        print(
            f"  cluster of {len(chain.members)} (first {_name(docs, chain.members[0])}): "
            f"{len(chain.weak_pairs)} weak pairs, weakest "
            f"({_name(docs, weakest[0])}, {_name(docs, weakest[1])}) = {weakest[2]:.3f}"
        )
    if skipped:
        print(f"  {skipped} clusters too large to examine pairwise")


def _cmd_dedup(args: argparse.Namespace) -> int:
    docs = read_jsonl(args.corpus)
    result = dedup(docs, args.threshold, args.mode, _shingling(args), args.perms, args.seed)
    out = args.out or args.corpus.with_suffix(".dedup.jsonl")
    write_jsonl(out, [docs[i] for i in result.kept])
    dup_clusters = [c for c in result.clusters if len(c.members) > 1]
    print(
        f"mode {args.mode}, threshold {args.threshold:.2f}: {len(docs)} documents in, "
        f"{len(result.kept)} kept, {len(docs) - len(result.kept)} removed"
    )
    print(
        f"{result.edges} verified similar pairs, {len(dup_clusters)} clusters with duplicates, "
        f"largest {max((len(c.members) for c in result.clusters), default=0)}"
    )
    if args.mode == "union":
        _print_chains(docs, result.chains, result.chains_skipped)
    if args.clusters:
        write_json(
            args.clusters,
            [
                {
                    "representative": docs[c.representative].id,
                    "members": [docs[m].id for m in c.members],
                }
                for c in dup_clusters
            ],
        )
    print(f"kept documents written to {out}")
    return 0


def _cmd_contam(args: argparse.Namespace) -> int:
    train, evals = read_jsonl(args.train), read_jsonl(args.eval)
    report = contamination_report(
        train, evals, args.threshold, _shingling(args), args.perms, args.seed
    )
    print(format_report(report))
    if args.report:
        write_json(
            args.report,
            [
                {
                    "eval_id": i.eval_id,
                    "train_id": i.train_id,
                    "jaccard": round(i.jaccard, 6),
                    "verdict": i.verdict,
                }
                for i in report.items
            ],
        )
    return 0


def _cmd_audit(args: argparse.Namespace) -> int:
    docs = synth.audit_sample(args.data_seed, args.sample)
    sets = ShingleConfig().shingle_all(docs)
    bands, rows = tune(args.threshold, args.perms)
    table = run_audit(sets, bands, rows, args.perms, args.seeds)
    print(format_audit(table, bands, rows, args.perms, args.seeds))
    failed = [r for r in table if r.tested and r.gap > TOLERANCE]
    return 1 if failed else 0


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    handler = {
        "gen": _cmd_gen,
        "tune": _cmd_tune,
        "dedup": _cmd_dedup,
        "contam": _cmd_contam,
        "audit": _cmd_audit,
    }[args.command]
    try:
        return handler(args)
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
