# corpus-deduplicator

[![CI](https://github.com/naveennayak657/corpus-deduplicator/actions/workflows/ci.yml/badge.svg)](https://github.com/naveennayak657/corpus-deduplicator/actions/workflows/ci.yml)

![corpus-deduplicator](assets/hero.png)

corpus-deduplicator removes near-duplicate documents from fine-tuning corpora and reports which evaluation items have near-copies in the training set. It shingles text, builds MinHash signatures with NumPy, finds candidates with banded LSH whose bands and rows are derived from the S-curve rather than guessed, and verifies every candidate with exact Jaccard similarity. An `audit` command compares the empirical candidate rate with the analytical curve on a sample whose exact similarities are known. All data in this repository is synthetic.

## The problem

A team fine-tuning a customer-support assistant assembles training data from help-centre articles, community-forum answers and ticket replies. Those sources are full of near-duplicates: templated macros, reposted answers, articles copied between product versions. Duplicates skew training, and near-copies of held-out evaluation items inside the training set inflate the reported score.

Exact hashing misses near-duplicates, all-pairs comparison does not scale, and LSH band settings copied from a blog post give unknown recall at the threshold that matters. Here the banding is chosen by minimising stated error areas, and its behaviour is measured against exact Jaccard.

## How it works

```mermaid
flowchart LR
    A[Training and eval documents] --> B[Normalise and shingle<br/>NFKC, case, k-grams, blake2b 64-bit]
    B --> C[MinHash signatures<br/>seeded a*x+b mod 2^61-1]
    C --> D[LSH bands b x r<br/>tuned from the S-curve]
    D --> E[Candidate pairs]
    E --> F[Exact Jaccard verification]
    F --> G[Union-find or star clusters<br/>plus chaining report]
    F --> H[Contamination table<br/>best training match per eval item]
```

* `shingle`: NFKC, case folding, optional regex removal of boilerplate signatures, word or character k-grams hashed to 64 bits.
* `minhash`: `h(x) = (a*x + b) mod (2^61 - 1)` for 128 or 256 seeded `(a, b)` pairs, vectorised with 31/30-bit limbs so products never overflow `uint64`.
* `tune`: picks `(b, r)` with `b*r <= num_perm` minimising `w_fp * integral_0^t S(s) ds + w_fn * integral_t^1 (1 - S(s)) ds` for `S(s) = 1 - (1 - s^r)^b`, trapezoid rule on 10,001 points.
* `lsh`: one dict per band, candidate pairs, exact verification on shingle sets.
* `cluster`: union-find (transitive closure), star clustering (every member within the threshold of its representative), representative = longest document then lowest id, and a chaining report of union-find clusters that contain pairs below the threshold.
* `contam`: candidates at `threshold - 0.1` with 256 permutations and weights 0.1/0.9, every candidate verified exactly.
* `oracle`: exact all-pairs Jaccard for up to 1,000 documents, used by tests and `audit`.
* `synth`: seeded support-corpus generator with planted structure.

## Quick start

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"

.venv/bin/corpus-deduplicator gen                      # writes .tmp/data/{train,eval}.jsonl and truth.json
.venv/bin/corpus-deduplicator tune --threshold 0.7 --perms 128
.venv/bin/corpus-deduplicator dedup .tmp/data/train.jsonl --threshold 0.5 --mode star
.venv/bin/corpus-deduplicator dedup .tmp/data/train.jsonl --threshold 0.7 --mode union
.venv/bin/corpus-deduplicator contam .tmp/data/train.jsonl .tmp/data/eval.jsonl --threshold 0.7
.venv/bin/corpus-deduplicator audit
```

Input files are JSON lines with `id` and `text` fields. `--strip REGEX` (repeatable, lower case) and `--strip-signatures` remove boilerplate before shingling; `--unit char --k 5` switches to character shingles. `dedup` writes the kept documents to the corpus path with its final suffix replaced by `.dedup.jsonl` (`train.jsonl` becomes `train.dedup.jsonl`) unless `--out` is given.

## Example output

The data is synthetic (seed 9): 3,000 training documents of 80-300 words over six support topics, 40 planted near-duplicate families of 3-6 members at 0.95, 0.85 and 0.75 Jaccard to the family base, one planted chain, and a 200-item eval set with 25 planted near-copies and 10 same-topic non-copies at about 0.3.

`corpus-deduplicator tune --threshold 0.7 --perms 128`

```text
threshold 0.70, 128 permutations, b=14 bands x r=9 rows (126 used)
false-positive area 0.03464, false-negative area 0.03787, objective 0.03625

  jaccard  P(candidate)
     0.00        0.0000
     0.05        0.0000
     0.10        0.0000
     0.15        0.0000
     0.20        0.0000
     0.25        0.0001
     0.30        0.0003
     0.35        0.0011
     0.40        0.0037
     0.45        0.0105
     0.50        0.0270
     0.55        0.0626
     0.60        0.1322
     0.65        0.2540
     0.70        0.4382  <- threshold
     0.75        0.6647
     0.80        0.8670
     0.85        0.9750
     0.90        0.9990
     0.95        1.0000
     1.00        1.0000
```

`corpus-deduplicator audit` (1,000 documents, 499,500 pairs, 20 hash seeds)

```text
b=14 bands x r=9 rows, 128 permutations, 20 hash seeds
bins with at least 50 pairs are checked against a 0.05 tolerance

  jaccard bin     pairs  empirical  analytical    gap  checked
  0.0 - 0.1    461242     0.0000      0.0000  0.000  ok
  0.1 - 0.2     35097     0.0000      0.0000  0.000  ok
  0.2 - 0.3      2208     0.0000      0.0000  0.000  ok
  0.3 - 0.4       292     0.0015      0.0012  0.000  ok
  0.4 - 0.5       213     0.0127      0.0108  0.002  ok
  0.5 - 0.6       134     0.0679      0.0682  0.000  ok
  0.6 - 0.7       119     0.2290      0.2448  0.016  ok
  0.7 - 0.8        81     0.6426      0.6484  0.006  ok
  0.8 - 0.9        72     0.9632      0.9563  0.007  ok
  0.9 - 1.0        42     1.0000      0.9999  0.000  -
```

`corpus-deduplicator contam .tmp/data/train.jsonl .tmp/data/eval.jsonl --threshold 0.7`

```text
threshold 0.70, candidates from 42 bands x 6 rows
eval items 200, contaminated 25, rate 0.1250

  eval id       best training id   jaccard  verdict
  eval-0076     doc-02070            0.965  contaminated
  eval-0156     doc-02170            0.949  contaminated
  eval-0099     doc-02708            0.929  contaminated
  eval-0114     doc-01827            0.919  contaminated
  eval-0062     doc-02085            0.911  contaminated
  ...
```

`corpus-deduplicator dedup .tmp/data/train.jsonl --threshold 0.5 --mode star`

```text
mode star, threshold 0.50: 3000 documents in, 2858 kept, 142 removed
343 verified similar pairs, 41 clusters with duplicates, largest 6
```

`corpus-deduplicator dedup .tmp/data/train.jsonl --threshold 0.7 --mode union`

```text
mode union, threshold 0.70: 3000 documents in, 2858 kept, 142 removed
276 verified similar pairs, 41 clusters with duplicates, largest 6
chaining report: 14 union-find clusters contain pairs below the threshold
  cluster of 6 (first doc-00241): 10 weak pairs, weakest (doc-00383, doc-00751) = 0.570
  ...
```

The 142 removed documents are the 140 extra family members plus the two extra members of the planted chain.

## Design decisions

* **Bands from an objective, not a rule of thumb.** `tune` searches every `(b, r)` with `b*r <= num_perm`. The cost is the weighted area where the S-curve is wrongly high below the threshold or wrongly low above it. Tuning is exhaustive (a few thousand candidates at 256 permutations) and runs in well under a second. The cost is that the weights are a judgement: 0.5/0.5 for a balanced curve, 0.1/0.9 for candidate generation.
* **Recall-weighted candidates, exact verification.** `contam` and `dedup` centre the curve 0.1 below the report threshold and weight misses nine times as heavily as extra candidates. Precision costs only verification time because every candidate is checked exactly. The price is more candidate pairs, which is quadratic in the worst case for very large buckets (boilerplate shared by thousands of documents).
* **Star clustering as the strict mode.** Union-find is transitive, so A~B and B~C merge A and C even when they are dissimilar. The planted chain has A~B at 0.739, B~C at 0.739 and A~C at 0.538; union puts all three together and the chaining report lists (A, C). Star clustering only joins a document to a representative it is within the threshold of. It can leave more clusters and its result depends on the representative order, which is fixed (longest, then lowest id).
* **Idempotent by construction.** Signatures depend only on a document and the seed, so any pair of survivors was already a candidate pair in the first pass; if it had met the threshold one of the two would have been absorbed. Re-running `dedup` on its own output removes nothing (tested in both modes).
* **Pure-NumPy modular hashing.** A 61-bit Mersenne prime keeps the universal hash family exact without Python integers in the hot loop; the limb arithmetic is tested against Python big integers. The trade-off is the cost of the extra array operations compared with a simple 32-bit multiply, and signature building dominates the run time.
* **Planted chain bound.** Jaccard distance is a metric, so two 0.75-similar links force A~C to at least 0.5. The generator uses disjoint edit positions to stay near that bound (0.538) instead of the lower figure a looser chain would suggest.

## Testing

```bash
.venv/bin/python -m pytest -q
```

71 tests (including parametrised and property-based cases) pass. They cover the shingle fixture, a brute-force check of the tuned bands, the estimator error with 512 permutations, the audit tolerance on 1,000 documents over 20 seeds, contamination recall on the planted copies, the planted chain in both clustering modes, idempotence, determinism, and byte-identical output across runs. The full suite takes a few minutes on a busy machine because several tests deduplicate the 3,000 document corpus.

## Project layout

```text
src/corpus_deduplicator/
  shingle.py     normalisation and hashed k-gram shingles
  minhash.py     seeded universal hash family, signatures, estimator
  tune.py        S-curve, (b, r) minimiser, curve table
  lsh.py         banded index, candidate pairs, exact verification
  cluster.py     union-find, star clusters, chaining report
  dedup.py       the deduplication pipeline
  contam.py      contamination report
  oracle.py      exact all-pairs Jaccard
  audit.py       empirical versus analytical candidate rate
  synth.py       seeded corpus generator
  synth_text.py  templates and vocabularies
  io.py          JSON-lines helpers
  cli.py         command line
tests/           pytest suite
```

## License

MIT

## Maintainer

This project was originally published under [naveennayak657](https://github.com/naveennayak657) and is currently maintained by **NAVEEN V**, Software Developer.

- GitHub: [naveennayak657](https://github.com/naveennayak657)
- Email: [naveenvishla@gmail.com](mailto:naveenvishla@gmail.com)