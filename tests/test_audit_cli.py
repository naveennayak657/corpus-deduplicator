import json
import re

from corpus_deduplicator import synth
from corpus_deduplicator.audit import MIN_PAIRS, TOLERANCE, run_audit
from corpus_deduplicator.cli import main
from corpus_deduplicator.dedup import ShingleConfig
from corpus_deduplicator.io import read_jsonl
from corpus_deduplicator.tune import s_curve, tune


def clean(text):
    text = re.sub(r"\x1b\[[0-9;]*m", "", text)
    return re.sub(r"\s+", " ", text).strip()


def test_candidate_rate_tracks_the_analytical_s_curve_on_1000_documents():
    sets = ShingleConfig().shingle_all(synth.audit_sample(9, 1000))
    bands, rows = tune(0.7, 128)
    table = run_audit(sets, bands, rows, 128, seeds=20)
    checked = [r for r in table if r.pairs >= MIN_PAIRS]
    assert len(checked) >= 6
    for row in checked:
        assert row.gap <= TOLERANCE, row
    assert sum(r.pairs for r in table) == 1000 * 999 // 2
    top = next(r for r in table if r.low >= 0.8)
    assert top.empirical > 0.9


def test_audit_analytical_value_is_the_mean_s_of_the_pairs():
    docs = synth.audit_sample(1, n=60, n_families=3, family_size=4)
    sets = ShingleConfig().shingle_all(docs)
    from corpus_deduplicator.oracle import all_pairs

    _, _, jac = all_pairs(sets)
    table = run_audit(sets, 14, 9, 128, seeds=1)
    first = table[0]
    mask = jac < 0.1
    assert first.pairs == int(mask.sum())
    assert abs(first.analytical - float(s_curve(jac[mask], 14, 9).mean())) < 1e-12


def test_tune_command_prints_the_curve(capsys):
    assert main(["tune", "--threshold", "0.7", "--perms", "128"]) == 0
    out = clean(capsys.readouterr().out)
    assert "b=14 bands x r=9 rows (126 used)" in out
    assert "0.70 0.4382 <- threshold" in out
    assert (
        main(
            [
                "tune",
                "--threshold",
                "0.7",
                "--perms",
                "128",
                "--fp-weight",
                "0.1",
                "--fn-weight",
                "0.9",
            ]
        )
        == 0
    )
    assert "b=20 bands x r=6 rows" in clean(capsys.readouterr().out)


def test_dedup_and_contam_commands_end_to_end(cli_runs):
    root = cli_runs["root"]
    code, text = cli_runs["star"]
    text = clean(text)
    assert code == 0
    assert "3000 documents in, 2858 kept, 142 removed" in text
    assert len(read_jsonl(root / "kept.jsonl")) == 2858
    assert len(json.loads((root / "clusters.json").read_text())) == 41
    code, text = cli_runs["contam"]
    assert code == 0
    assert "eval items 200, contaminated 25, rate 0.1250" in clean(text)
    assert len(json.loads((root / "r.json").read_text())) == 200


def test_union_mode_prints_the_chaining_report(cli_runs):
    code, text = cli_runs["union"]
    text = clean(text)
    assert code == 0
    assert "chaining report:" in text and "weak pairs" in text


def test_audit_command_on_a_small_sample(capsys):
    code = main(["audit", "--sample", "150", "--seeds", "2"])
    out = clean(capsys.readouterr().out)
    assert code == 0
    assert "jaccard bin" in out and "2 hash seeds" in out


def test_errors_are_reported_without_a_traceback(tmp_path, capsys):
    assert main(["dedup", str(tmp_path / "missing.jsonl")]) == 2
    assert "error:" in capsys.readouterr().err


def test_non_object_jsonl_line_is_an_error_not_a_traceback(tmp_path, capsys):
    bad = tmp_path / "bad.jsonl"
    bad.write_text("[1, 2]\n", encoding="utf-8")
    assert main(["dedup", str(bad)]) == 2
    assert "error:" in capsys.readouterr().err
