"""Seeded synthetic help-desk corpus with planted near-duplicates and a contamination set.

Every random choice comes from `random.Random.random()` through small helpers, so the same
seed gives the same bytes on every Python version.

Planted structure, all recorded in the returned truth dictionary:

* families: a base document plus 2-5 variants made by token substitution, a sentence swap or
  an appended signature, tuned (by exact Jaccard on word 3-gram shingles) to sit at 0.95, 0.85
  or 0.75 of the base;
* a chain A~B~C where A and B, and B and C, are 0.75 similar but A and C are not;
* eval near-copies (0.75-0.95 of a training document) and same-topic non-copies (about 0.3).
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass

from .io import Doc
from .shingle import jaccard, shingles
from .synth_text import FILLERS, SIGNATURES, SLOTS, TEMPLATES, TOPICS

Sentence = list[str]
Document = list[Sentence]

FAMILY_LEVELS = (0.95, 0.85, 0.75)
CHAIN_LEVEL = 0.75
_SLOT = re.compile(r"\{(\w+)\}")
KINDS = ("substitute", "reorder", "signature")


class Rng:
    """Version-stable helpers on top of `random.Random`."""

    def __init__(self, seed: int) -> None:
        self._r = random.Random(seed)

    def below(self, n: int) -> int:
        return int(self._r.random() * n)

    def uniform(self, lo: float, hi: float) -> float:
        return lo + (hi - lo) * self._r.random()

    def pick(self, seq):
        return seq[self.below(len(seq))]

    def shuffle(self, items: list) -> None:
        for i in range(len(items) - 1, 0, -1):
            j = self.below(i + 1)
            items[i], items[j] = items[j], items[i]


def render(doc: Document) -> str:
    return " ".join(" ".join(s) + "." for s in doc)


def _word_count(doc: Document) -> int:
    return sum(len(s) for s in doc)


def _fill(template: str, rng: Rng) -> Sentence:
    return _SLOT.sub(lambda m: rng.pick(SLOTS[m.group(1)]), template).split()


def make_doc(rng: Rng, topic: str, min_words: int = 80, max_words: int = 300) -> Document:
    """A support article: templated sentences until a random target length is reached."""
    target = min_words + rng.below(max_words - min_words + 1)
    templates = TEMPLATES[topic]
    doc: Document = []
    fresh = list(range(len(templates)))
    rng.shuffle(fresh)
    while _word_count(doc) < target:
        if not fresh:
            fresh = list(range(len(templates)))
            rng.shuffle(fresh)
        sentence = _fill(templates[fresh.pop()], rng)
        if _word_count(doc) + len(sentence) > max_words and _word_count(doc) >= min_words:
            break
        doc.append(sentence)
    return doc


def _flatten(doc: Document) -> list[str]:
    return [w for s in doc for w in s]


def _rebuild(doc: Document, words: list[str]) -> Document:
    out, pos = [], 0
    for s in doc:
        out.append(words[pos : pos + len(s)])
        pos += len(s)
    return out


def _shingle_set(doc: Document) -> frozenset[int]:
    return shingles(render(doc))


def _substitution_plan(doc: Document, rng: Rng, stride: int, offset: int) -> list[tuple[int, str]]:
    """Positions on a strided grid, shuffled, each with a fixed replacement word.

    Grid positions are at least `stride` apart, so with stride 3 or more each substitution
    destroys its own three word 3-grams and none of a neighbour's.
    """
    words = _flatten(doc)
    grid = [p for p in range(offset, len(words) - 1, stride) if p >= 1]
    rng.shuffle(grid)
    plan = []
    for p in grid:
        choice = rng.pick(FILLERS)
        while choice == words[p].casefold():
            choice = rng.pick(FILLERS)
        plan.append((p, choice))
    return plan


def _apply(doc: Document, plan: list[tuple[int, str]], m: int) -> Document:
    words = _flatten(doc)
    for p, w in plan[:m]:
        words[p] = w
    return _rebuild(doc, words)


def tune_substitution(
    doc: Document,
    reference: frozenset[int],
    target: float,
    rng: Rng,
    stride: int = 3,
    offset: int = 0,
) -> tuple[Document, float]:
    """Substitute tokens in `doc` until its Jaccard with `reference` is closest to `target`."""
    plan = _substitution_plan(doc, rng, stride, offset)
    lo, hi = 0, len(plan)
    # Jaccard falls as substitutions are added: find the first m at or below the target.
    while lo < hi:
        mid = (lo + hi) // 2
        if jaccard(reference, _shingle_set(_apply(doc, plan, mid))) > target:
            lo = mid + 1
        else:
            hi = mid
    best_m, best_err = lo, float("inf")
    for m in (lo - 1, lo):
        if 0 <= m <= len(plan):
            err = abs(jaccard(reference, _shingle_set(_apply(doc, plan, m))) - target)
            if err < best_err:
                best_m, best_err = m, err
    out = _apply(doc, plan, best_m)
    return out, jaccard(reference, _shingle_set(out))


def derive(
    base: Document, target: float, rng: Rng, kind: str = "substitute", tol: float = 0.02
) -> tuple[Document, float]:
    """A variant of `base` at about `target` Jaccard similarity (word 3-grams).

    `reorder` swaps two adjacent sentences first and `signature` appends a sign-off; either
    is dropped again when it alone would already fall more than `tol` below the target.
    Token substitution then lowers the similarity to the target.
    """
    ref = _shingle_set(base)
    start = [list(s) for s in base]
    if kind == "reorder" and len(start) > 3:
        i = rng.below(len(start) - 1)
        start[i], start[i + 1] = start[i + 1], start[i]
    elif kind == "signature":
        start.append(rng.pick(SIGNATURES).split())
    if jaccard(ref, _shingle_set(start)) < target - tol:
        start = [list(s) for s in base]
    return tune_substitution(start, ref, target, rng, stride=3, offset=rng.below(3))


def _doc(doc_id: str, doc: Document) -> Doc:
    return Doc(doc_id, render(doc))


@dataclass
class Corpus:
    train: list[Doc]
    evals: list[Doc]
    truth: dict


def _chain(rng: Rng, topic: str) -> tuple[Document, Document, Document]:
    """A, B, C with J(A,B) = J(B,C) = 0.75 and J(A,C) as low as that allows (about 0.55).

    B's substitutions sit on every sixth word and C's on the words three places along, so
    the two edit sets never share a shingle. Jaccard distance is a metric, so A~B and B~C at
    0.75 force A~C to at least 0.5; disjoint edits get close to that bound.
    """
    a = make_doc(rng, topic, 160, 260)
    offset = 1 + rng.below(3)
    b, _ = tune_substitution(a, _shingle_set(a), CHAIN_LEVEL, rng, stride=6, offset=offset)
    c, _ = tune_substitution(b, _shingle_set(b), CHAIN_LEVEL, rng, stride=6, offset=offset + 3)
    return a, b, c


def generate(
    seed: int = 9,
    n_train: int = 3000,
    n_eval: int = 200,
    n_families: int = 40,
    n_copies: int = 25,
    n_noncopies: int = 10,
) -> Corpus:
    """Training corpus, eval set and the truth about everything planted in them."""
    rng = Rng(seed)
    entries: list[tuple[str, Document]] = []  # (key, document); key is a fixed id or ""
    families = []
    topic_i = 0
    for f in range(n_families):
        level = FAMILY_LEVELS[f % len(FAMILY_LEVELS)]
        size = 3 + f % 4
        topic = TOPICS[topic_i % len(TOPICS)]
        topic_i += 1
        base = make_doc(rng, topic, 150, 280)
        base_set = _shingle_set(base)
        members = [(f"f{f}.0", base, 1.0)]
        for j in range(1, size):
            variant, sim = derive(base, level, rng, KINDS[(j - 1) % len(KINDS)])
            members.append((f"f{f}.{j}", variant, sim))
        families.append({"level": level, "members": members, "base_set": base_set})
        entries.extend((key, doc) for key, doc, _ in members)
    chain_a, chain_b, chain_c = _chain(rng, TOPICS[topic_i % len(TOPICS)])
    chain_ids = ("chain-a", "chain-b", "chain-c")
    chain_docs = (chain_a, chain_b, chain_c)
    n_unique = n_train - len(entries) - 3
    unique_keys = []
    for u in range(n_unique):
        key = f"u{u}"
        unique_keys.append(key)
        entries.append((key, make_doc(rng, TOPICS[u % len(TOPICS)])))
    rows: list[tuple[str, Document]] = list(entries) + [
        (cid, d) for cid, d in zip(chain_ids, chain_docs, strict=True)
    ]
    rng.shuffle(rows)
    assigned: dict[str, str] = {}
    train: list[Doc] = []
    docs_by_key: dict[str, Document] = {}
    for n, (key, doc) in enumerate(rows, 1):
        doc_id = key if key.startswith("chain-") else f"doc-{n:05d}"
        assigned[key] = doc_id
        docs_by_key[key] = doc
        train.append(_doc(doc_id, doc))

    truth_families = []
    for f, fam in enumerate(families):
        truth_families.append(
            {
                "level": fam["level"],
                "base": assigned[f"f{f}.0"],
                "members": [
                    {"id": assigned[key], "jaccard_to_base": round(sim, 4)}
                    for key, _, sim in fam["members"]
                ],
            }
        )
    chain_sets = [_shingle_set(d) for d in chain_docs]
    truth_chain = {
        "ids": list(chain_ids),
        "jaccard_ab": round(jaccard(chain_sets[0], chain_sets[1]), 4),
        "jaccard_bc": round(jaccard(chain_sets[1], chain_sets[2]), 4),
        "jaccard_ac": round(jaccard(chain_sets[0], chain_sets[2]), 4),
    }

    # Eval set: planted near-copies and non-copies of unique training documents, rest fresh.
    sources = list(unique_keys)
    rng.shuffle(sources)
    eval_rows: list[tuple[str, Document]] = []
    copies: dict[str, dict] = {}
    non_copies: dict[str, dict] = {}
    for n, key in enumerate(sources[:n_copies]):
        target = 0.75 + 0.2 * n / max(n_copies - 1, 1)
        doc, sim = derive(docs_by_key[key], target, rng, KINDS[n % len(KINDS)])
        eval_rows.append((f"copy{n}", doc))
        copies[f"copy{n}"] = {"train": assigned[key], "jaccard": round(sim, 4)}
    for n, key in enumerate(sources[n_copies : n_copies + n_noncopies]):
        doc, sim = derive(docs_by_key[key], 0.3, rng, "substitute", tol=0.05)
        eval_rows.append((f"non{n}", doc))
        non_copies[f"non{n}"] = {"train": assigned[key], "jaccard": round(sim, 4)}
    for n in range(n_eval - len(eval_rows)):
        eval_rows.append((f"fresh{n}", make_doc(rng, TOPICS[n % len(TOPICS)])))
    rng.shuffle(eval_rows)
    evals = []
    eval_ids: dict[str, str] = {}
    for n, (key, doc) in enumerate(eval_rows, 1):
        eval_ids[key] = f"eval-{n:04d}"
        evals.append(_doc(eval_ids[key], doc))
    truth = {
        "seed": seed,
        "families": truth_families,
        "chain": truth_chain,
        "copies": {eval_ids[k]: v for k, v in sorted(copies.items())},
        "non_copies": {eval_ids[k]: v for k, v in sorted(non_copies.items())},
    }
    return Corpus(train, evals, truth)


def audit_sample(
    seed: int = 9, n: int = 1000, n_families: int = 80, family_size: int = 6
) -> list[Doc]:
    """A sample whose pairs cover the whole Jaccard range, for `audit`.

    `n_families` families of `family_size` documents, each variant at a random similarity
    between 0.3 and 0.98 of its base, plus unrelated documents up to `n`.
    """
    rng = Rng(seed + 1_000)
    rows: list[tuple[str, Document]] = []
    for f in range(n_families):
        base = make_doc(rng, TOPICS[f % len(TOPICS)], 100, 220)
        rows.append((f"a{f}.0", base))
        for j in range(1, family_size):
            variant, _ = derive(base, rng.uniform(0.3, 0.98), rng, KINDS[j % len(KINDS)], tol=0.05)
            rows.append((f"a{f}.{j}", variant))
    for u in range(n - len(rows)):
        rows.append((f"u{u}", make_doc(rng, TOPICS[u % len(TOPICS)], 80, 220)))
    rng.shuffle(rows)
    return [_doc(f"audit-{i:04d}", doc) for i, (_, doc) in enumerate(rows, 1)]
