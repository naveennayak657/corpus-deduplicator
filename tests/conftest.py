import pytest

from corpus_deduplicator import synth
from corpus_deduplicator.dedup import ShingleConfig, dedup


@pytest.fixture(scope="session")
def corpus():
    return synth.generate(9)


@pytest.fixture(scope="session")
def train_sets(corpus):
    return ShingleConfig().shingle_all(corpus.train)


@pytest.fixture(scope="session")
def dedup_run(corpus):
    """Deduplicate the 3,000 document corpus once per (threshold, mode) and share the result."""
    cache = {}

    def run(threshold, mode):
        key = (threshold, mode)
        if key not in cache:
            cache[key] = dedup(corpus.train, threshold, mode)
        return cache[key]

    return run


@pytest.fixture(scope="session")
def cli_runs(tmp_path_factory):
    """Run gen, dedup (star and union) and contam through the CLI once for the whole session."""
    import contextlib
    import io

    from corpus_deduplicator.cli import main

    root = tmp_path_factory.mktemp("cli")
    data = root / "data"

    def run(*argv):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = main([str(a) for a in argv])
        return code, buf.getvalue()

    out = {"data": data, "root": root}
    out["gen"] = run("gen", "--out", data)
    out["star"] = run(
        "dedup", data / "train.jsonl", "--threshold", "0.5", "--mode", "star",
        "--out", root / "kept.jsonl", "--clusters", root / "clusters.json",
    )  # fmt: skip
    out["union"] = run(
        "dedup", data / "train.jsonl", "--threshold", "0.7", "--mode", "union",
        "--out", root / "k.jsonl",
    )  # fmt: skip
    out["contam"] = run(
        "contam", data / "train.jsonl", data / "eval.jsonl", "--report", root / "r.json"
    )
    return out
