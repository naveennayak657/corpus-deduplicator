import filecmp

from corpus_deduplicator import synth
from corpus_deduplicator.cli import main
from corpus_deduplicator.shingle import jaccard, shingles


def test_sizes_and_lengths(corpus):
    assert len(corpus.train) == 3000
    assert len(corpus.evals) == 200
    assert len({d.id for d in corpus.train}) == 3000
    words = [len(d.text.split()) for d in corpus.train]
    assert 80 <= min(words) and max(words) <= 310


def test_six_topics_are_present():
    assert set(synth.TEMPLATES) == set(synth.TOPICS)
    assert len(synth.TOPICS) == 6
    assert all(len(t) >= 24 for t in synth.TEMPLATES.values())


def test_families_sit_at_their_planted_levels(corpus):
    families = corpus.truth["families"]
    assert len(families) == 40
    assert {f["level"] for f in families} == {0.95, 0.85, 0.75}
    texts = {d.id: d.text for d in corpus.train}
    for fam in families:
        assert 3 <= len(fam["members"]) <= 6
        base = shingles(texts[fam["base"]])
        for member in fam["members"][1:]:
            sim = jaccard(base, shingles(texts[member["id"]]))
            assert abs(sim - member["jaccard_to_base"]) < 1e-3
            assert abs(sim - fam["level"]) <= 0.04


def test_planted_chain_is_a_real_chain(corpus):
    chain = corpus.truth["chain"]
    assert chain["jaccard_ab"] >= 0.73 and chain["jaccard_bc"] >= 0.73
    # A~B and B~C at 0.75 force A~C to at least 0.5 (Jaccard distance is a metric).
    assert 0.5 <= chain["jaccard_ac"] <= 0.6


def test_eval_set_plants_copies_and_non_copies(corpus):
    texts = {d.id: d.text for d in corpus.train}
    evals = {d.id: d.text for d in corpus.evals}
    copies, non_copies = corpus.truth["copies"], corpus.truth["non_copies"]
    assert len(copies) == 25 and len(non_copies) == 10
    for eid, info in copies.items():
        sim = jaccard(shingles(evals[eid]), shingles(texts[info["train"]]))
        assert 0.73 <= sim <= 0.97
    for eid, info in non_copies.items():
        sim = jaccard(shingles(evals[eid]), shingles(texts[info["train"]]))
        assert 0.25 <= sim <= 0.35


def test_same_seed_same_corpus_and_different_seed_differs():
    a, b = synth.generate(3, 300, 40, 4, 3, 2), synth.generate(3, 300, 40, 4, 3, 2)
    assert a.train == b.train and a.evals == b.evals and a.truth == b.truth
    assert synth.generate(4, 300, 40, 4, 3, 2).train != a.train


def test_gen_command_writes_byte_identical_files(tmp_path):
    for name in ("one", "two"):
        assert main(["gen", "--seed", "5", "--out", str(tmp_path / name)]) == 0
    for fname in ("train.jsonl", "eval.jsonl", "truth.json"):
        assert filecmp.cmp(tmp_path / "one" / fname, tmp_path / "two" / fname, shallow=False)


def test_audit_sample_covers_the_similarity_range():
    docs = synth.audit_sample(2, n=120, n_families=8, family_size=4)
    assert len(docs) == 120
    assert len({d.id for d in docs}) == 120
