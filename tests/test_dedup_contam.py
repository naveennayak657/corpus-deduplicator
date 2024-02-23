import pytest

from corpus_deduplicator.contam import CLEAN, CONTAMINATED, contamination_report, format_report
from corpus_deduplicator.dedup import ShingleConfig, dedup
from corpus_deduplicator.io import Doc
from corpus_deduplicator.shingle import DEFAULT_SIGNATURE_PATTERNS


def index_of(docs):
    return {d.id: i for i, d in enumerate(docs)}


def test_contamination_flags_all_planted_copies_and_no_non_copies(corpus):
    report = contamination_report(corpus.train, corpus.evals, 0.7)
    assert (report.bands, report.rows) == (42, 6)
    flagged = {i.eval_id for i in report.contaminated}
    copies = corpus.truth["copies"]
    assert flagged == set(copies)
    assert not flagged & set(corpus.truth["non_copies"])
    by_eval = {i.eval_id: i for i in report.items}
    for eid, info in copies.items():
        assert by_eval[eid].train_id == info["train"]
        assert by_eval[eid].verdict == CONTAMINATED
        assert by_eval[eid].jaccard >= 0.7
    assert report.rate == 25 / 200


def test_non_copies_report_their_low_similarity(corpus):
    report = contamination_report(corpus.train, corpus.evals, 0.7)
    by_eval = {i.eval_id: i for i in report.items}
    for eid in corpus.truth["non_copies"]:
        assert by_eval[eid].verdict == CLEAN
        assert by_eval[eid].jaccard < 0.5


def test_contamination_report_text_and_empty_inputs(corpus):
    text = format_report(contamination_report(corpus.train, corpus.evals[:50], 0.7))
    assert "contaminated" in text and "rate" in text
    empty = contamination_report(corpus.train[:5], [], 0.7)
    assert empty.rate == 0.0 and empty.items == ()


def test_eval_item_without_candidates_is_clean():
    train = [Doc("t1", "alpha beta gamma delta epsilon zeta eta theta")]
    evals = [Doc("e1", "completely different words appear in this evaluation item here")]
    (item,) = contamination_report(train, evals, 0.7).items
    assert item.train_id is None and item.verdict == CLEAN and item.jaccard == 0.0


def test_planted_chain_union_versus_star(corpus, dedup_run):
    a, b, c = corpus.truth["chain"]["ids"]
    docs = corpus.train
    idx = index_of(docs)
    union = dedup_run(0.7, "union")
    cluster = next(cl for cl in union.clusters if idx[a] in cl.members)
    assert {idx[a], idx[b], idx[c]} <= set(cluster.members)
    weak_pairs = {(docs[i].id, docs[j].id) for ch in union.chains for i, j, _ in ch.weak_pairs}
    assert (a, c) in weak_pairs
    star = dedup_run(0.7, "star")
    for cl in star.clusters:
        assert not {idx[a], idx[c]} <= set(cl.members)


@pytest.mark.parametrize("mode", ["star", "union"])
def test_dedup_is_idempotent_and_deterministic(corpus, dedup_run, mode):
    first = dedup_run(0.7, mode)
    kept = [corpus.train[i] for i in first.kept]
    second = dedup(kept, 0.7, mode)
    assert len(second.kept) == len(kept)
    assert [kept[i] for i in second.kept] == kept
    if mode == "star":  # one fresh re-run is enough to show determinism
        assert dedup(corpus.train, 0.7, mode).kept == first.kept


def test_star_keeps_exactly_one_representative_per_planted_family(corpus, dedup_run):
    result = dedup_run(0.5, "star")
    kept = {corpus.train[i].id for i in result.kept}
    for fam in corpus.truth["families"]:
        members = {m["id"] for m in fam["members"]}
        assert len(members & kept) == 1
    removed = len(corpus.train) - len(kept)
    assert removed == sum(len(f["members"]) - 1 for f in corpus.truth["families"]) + 2


def test_every_star_member_is_within_threshold_of_its_representative(corpus, train_sets, dedup_run):
    from corpus_deduplicator.shingle import jaccard

    result = dedup_run(0.5, "star")
    for cl in result.clusters:
        for m in cl.members:
            assert jaccard(train_sets[m], train_sets[cl.representative]) >= 0.5


def test_representative_is_the_longest_document():
    base = "reset your password from the account page and then sign in again with it today"
    docs = [Doc("b", base), Doc("a", base + " please"), Doc("c", base + " please now ok")]
    result = dedup(docs, 0.5, "star")
    assert result.kept == [2]


def test_signature_stripping_turns_near_duplicates_into_duplicates():
    body = "you can export your invoices from the billing page in csv format at any time " * 2
    docs = [Doc("x", body + "Thanks for contacting the Helpdesk Team"), Doc("y", body)]
    plain = dedup(docs, 0.99, "star")
    stripped = dedup(docs, 0.99, "star", ShingleConfig(strip_patterns=DEFAULT_SIGNATURE_PATTERNS))
    assert len(plain.kept) == 2 and len(stripped.kept) == 1


def test_invalid_mode():
    with pytest.raises(ValueError):
        dedup([Doc("a", "x y z")], 0.8, "mesh")
