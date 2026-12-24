"""Extra WP2.2 tests: the domain runner end to end on a fake tokenizer.

No dump, no Hub, no checkpoint. The fake tokenizer gives one token per
character, so every expected number is countable by hand.
"""

import importlib.util
import json
import sys
from pathlib import Path

import pandas as pd
import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
DOMAINS = (
    "encyclopedic", "news", "legal", "medical",
    "conversational", "code_mixed", "niqqud",
)
SKIP_404 = "HTTP Error 404: Not Found"
PLAIN = {"1": "אב גד", "2": "אבג"}  # 5 and 3 tokens
NIQQUD = {"1_niqqud": "אְבְ גְדְ", "2_niqqud": "אְבְגְ"}  # 9 and 6 tokens


class FakeBackend:
    def __call__(self, texts, **_kwargs):
        return {
            "input_ids": [[ord(c) for c in text] for text in texts],
            "offset_mapping": [
                [(i, i + 1) for i in range(len(text))] for text in texts
            ],
        }

    def convert_ids_to_tokens(self, ids):
        return [chr(i) for i in ids]


class FakeAdapter:
    def __init__(self):
        self._row = {"loader": "hf"}
        self._backend = FakeBackend()

    def decode(self, ids):
        return "".join(chr(i) for i in ids)


def _write(folder, domain, texts):
    """Write one jsonl and record its length in ``fetch_counts.json``."""
    path = folder / "fetch_counts.json"
    counts = json.loads(path.read_text()) if path.is_file() else {}
    counts[domain] = {"accepted": len(texts), "skipped": None}
    path.write_text(json.dumps(counts))
    rows = [json.dumps({"id": k, "text": v}) for k, v in texts.items()]
    folder.joinpath(domain + ".jsonl").write_text(
        "\n".join(rows) + "\n", encoding="utf-8"
    )


@pytest.fixture
def env(monkeypatch, tmp_path):
    """Return a runner on fake data, plus a function that runs it."""
    spec = importlib.util.spec_from_file_location(
        "m2_runner", ROOT / "scripts" / "run_m2_domains.py"
    )
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    data = tmp_path / "data"
    data.mkdir()
    for domain in DOMAINS:
        if domain not in ("conversational", "niqqud"):
            _write(data, domain, PLAIN)
    _write(data, "niqqud", NIQQUD)
    counts_path = data / "fetch_counts.json"
    counts = json.loads(counts_path.read_text())
    counts["conversational"] = {"accepted": 0, "skipped": SKIP_404}
    counts_path.write_text(json.dumps(counts))
    registry = [
        {"id": name, "family": "f", "loader": "hf", "revision": "a" * 40,
         "pair_with": None}
        for name in ("good", "broken")
    ]
    tokenizers = tmp_path / "tokenizers.yaml"
    tokenizers.write_text(yaml.safe_dump({"tokenizers": registry}))
    m1_table = tmp_path / "table_m1.csv"
    m1_table.write_text("id,R\n")
    config = yaml.safe_load((ROOT / "configs" / "m2.yaml").read_text())
    config.update(
        tokenizers=str(tokenizers), m1_table=str(m1_table),
        output_dir=str(tmp_path / "out"),
    )
    config_path = tmp_path / "m2.yaml"
    config_path.write_text(yaml.safe_dump(config))

    def fake_load(row):
        if row["id"] == "broken":
            raise RuntimeError("no file")
        return FakeAdapter()

    monkeypatch.setattr(runner, "load_tokenizer", fake_load)
    monkeypatch.setattr(runner, "PASSAGE_DIR", data)
    monkeypatch.setattr(runner, "SMOKE_DIR", tmp_path / "smoke")

    def run(*args):
        monkeypatch.setattr(
            sys, "argv", ["run", "--config", str(config_path), *args]
        )
        runner.main()

    return runner, data, tmp_path, run


def _table(folder):
    return pd.read_csv(folder / "domains_m2.csv").set_index(["domain", "id"])


def test_claim_run_numbers(env):
    _, _, tmp, run = env
    run()
    table = _table(tmp / "out")
    assert len(table) == len(DOMAINS) * 2
    assert "R" not in table.columns
    row = table.loc[("encyclopedic", "good")]
    assert (row.n_passages, row.tokens, row.chars, row.words) == (2, 8, 8, 3)
    assert row.tokens_per_word == pytest.approx(8 / 3)
    assert row.split_word_share == 1.0
    assert (row.round_trip_fail, row.offset_align_fail) == (0, 0)
    assert pd.isna(row.niqqud_multiplier)
    assert table.loc[("niqqud", "good")].niqqud_multiplier == 15 / 8
    assert table.loc[("conversational", "good")].skip_reason == SKIP_404
    broken = table.xs("broken", level="id")
    assert broken.skipped.all()
    assert set(broken.skip_reason) == {"no file"}
    counts = pd.read_parquet(tmp / "out" / "counts_per_passage.parquet")
    assert list(counts.columns) == ["domain", "passage_id", "good"]
    assert len(counts) == 6 * 2


def test_second_claim_run_writes_nothing(env):
    _, _, tmp, run = env
    run()
    before = {p.name: p.read_bytes() for p in (tmp / "out").iterdir()}
    with pytest.raises(SystemExit):
        run()
    assert before == {p.name: p.read_bytes() for p in (tmp / "out").iterdir()}


def test_smoke_keeps_first_8_and_leaves_the_claim_folder(env):
    _, data, tmp, run = env
    _write(data, "news", {str(i): "אב" for i in range(20)})
    run("--smoke", "--output-dir", str(tmp / "out"))
    assert not (tmp / "out").exists()
    assert _table(tmp / "smoke").loc[("news", "good")].n_passages == 8


def test_smoke_shortfall_uses_the_smoke_target(env):
    _, data, tmp, run = env
    _write(data, "news", {str(i): "אב" for i in range(20)})
    run("--smoke")
    meta = json.loads((tmp / "smoke" / "run_meta.json").read_text())
    assert meta["n_passages_target"] == 8
    assert meta["domains"]["news"]["shortfall"] == 0


def test_missing_cache_is_not_frozen_as_a_claim(env):
    _, data, tmp, run = env
    for path in data.iterdir():
        path.unlink()
    with pytest.raises(SystemExit):
        run()
    assert not (tmp / "out" / "domains_m2.csv").exists()


def test_unpaired_niqqud_passage_is_refused(env):
    _, data, tmp, run = env
    _write(data, "niqqud", {**NIQQUD, "3_niqqud": "אְ"})
    with pytest.raises((SystemExit, ValueError)):
        run()


def test_truncated_domain_file_is_refused(env):
    _, data, tmp, run = env
    path = data / "news.jsonl"
    path.write_text(path.read_text(encoding="utf-8").splitlines()[0] + "\n",
                    encoding="utf-8")
    with pytest.raises(SystemExit):
        run()


def test_rows_follow_the_domain_order(env):
    _, _, tmp, run = env
    run()
    table = pd.read_csv(tmp / "out" / "domains_m2.csv")
    assert tuple(table[table.id == "good"].domain) == DOMAINS


def test_counts_are_written_as_whole_numbers(env):
    _, _, tmp, run = env
    run()
    table = pd.read_csv(tmp / "out" / "domains_m2.csv", dtype=str)
    row = table[(table.id == "good") & (table.domain == "news")].iloc[0]
    assert (row.n_passages, row.tokens) == ("2", "8")
