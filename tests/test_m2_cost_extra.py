"""Runner and number checks for the M2 cost tables.

The runner tests use a temporary folder and need the M1 claim table. The
last test compares ``docs/m2_results.md`` with ``artifacts/m2_final/``.
Tests that need a gitignored artifact are skipped on a clone without it.

Tests
-----
test_cost_only_tables_match_hand_formula
    Cost, context, and scenario cells equal the formula written out here.
test_cost_only_records_its_own_commit
    The domain run's git fields stay, and the cost run adds its own.
test_cost_only_refuses_any_existing_table
    One existing cost, context, or scenario table stops the run unchanged.
test_cost_only_refuses_incomplete_fx
    A missing or empty FX key exits before any table is written.
test_config_names_claim_folder
    ``m2.yaml`` points at the locked claim folder.
test_results_tables_match_claim_folder
    Each displayed number equals the CSV value at the displayed precision.
"""

import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
M1_TABLE = ROOT / "artifacts" / "m1_final" / "table_m1.csv"
CLAIM_DIR = ROOT / "artifacts" / "m2_final"
RESULTS = ROOT / "docs" / "m2_results.md"
NEW_TABLES = ("cost_m2.csv", "context_m2.csv", "scenario_m2.csv")
META = {"git_hash": "domain-run", "git_dirty": False}
WORDS_EN = 21887
USD_ILS = 4.0
PRICES = {
    "read_date": "2026-12-24",
    "currency": "USD",
    "usd_ils": USD_ILS,
    "fx_source_url": "https://example.org/fx",
    "fx_date": "2026-12-24",
    "models": [
        {
            "api_model": name,
            "tokenizer_id": tokenizer_id,
            "input_per_million": price_in,
            "output_per_million": price_out,
            "source_url": "https://example.org/prices",
            "context_window": 100000,
        }
        for name, tokenizer_id, price_in, price_out in (
            ("dear-o200k", "o200k_base", 2.0, 8.0),
            ("cheap-o200k", "o200k_base", 1.0, 3.0),
            ("cl100k", "cl100k_base", 5.0, 7.0),
        )
    ],
}
needs_m1 = pytest.mark.skipif(
    not M1_TABLE.is_file(), reason="M1 claim table is not on this machine"
)


def _read(path):
    """Return a CSV with every float digit kept."""
    return pd.read_csv(path, float_precision="round_trip")


def _run(tmp_path, prices):
    """Run ``--cost-only`` on a small domain folder and return the result."""
    out = tmp_path / "out"
    out.mkdir(exist_ok=True)
    (out / "domains_m2.csv").write_text("domain,id\n", encoding="utf-8")
    (out / "run_meta.json").write_text(json.dumps(META), encoding="utf-8")
    price_path = tmp_path / "prices.yaml"
    price_path.write_text(yaml.safe_dump(prices), encoding="utf-8")
    config_path = ROOT / "configs" / "m2.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    config.update(prices=str(price_path), output_dir=str(out))
    run_config = tmp_path / "m2.yaml"
    run_config.write_text(yaml.safe_dump(config), encoding="utf-8")
    done = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "run_m2_domains.py"),
            "--config",
            str(run_config),
            "--cost-only",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    return out, done


@needs_m1
def test_cost_only_tables_match_hand_formula(tmp_path) -> None:
    out, done = _run(tmp_path, PRICES)
    assert done.returncode == 0, done.stderr
    m1 = _read(M1_TABLE).set_index("id")
    cost = _read(out / "cost_m2.csv").set_index("api_model")
    context = _read(out / "context_m2.csv")
    for model in PRICES["models"]:
        row = cost.loc[model["api_model"]]
        source = m1.loc[model["tokenizer_id"]]
        english = (
            400 * model["input_per_million"] + 200 * model["output_per_million"]
        )
        assert row.R == source.R
        assert row.english_cost_usd == pytest.approx(english)
        assert row.hebrew_cost_usd == pytest.approx(english * source.R)
        assert row.hebrew_cost_ils == pytest.approx(
            english * source.R * USD_ILS
        )
        windows = context[context.api_model == model["api_model"]]
        assert sorted(windows.n_tokens) == [8192, 100000]
        for window in windows.itertuples():
            assert window.english_words == pytest.approx(
                window.n_tokens * WORDS_EN / source.tokens_en
            )
            assert window.hebrew_english_equivalent_words == pytest.approx(
                window.n_tokens * WORDS_EN / source.tokens_he
            )
    scenario = _read(out / "scenario_m2.csv")
    assert list(scenario.api_model) == ["cheap-o200k", "cl100k"]
    assert list(scenario.hebrew_cost_usd) == list(
        cost.loc[scenario.api_model].hebrew_cost_usd
    )


@needs_m1
def test_cost_only_records_its_own_commit(tmp_path) -> None:
    out, done = _run(tmp_path, PRICES)
    assert done.returncode == 0, done.stderr
    meta = json.loads((out / "run_meta.json").read_text(encoding="utf-8"))
    assert meta["git_hash"] == META["git_hash"]
    assert meta["git_dirty"] == META["git_dirty"]
    assert "cost_git_hash" in meta
    assert isinstance(meta["cost_git_dirty"], bool)


@needs_m1
@pytest.mark.parametrize("name", NEW_TABLES)
def test_cost_only_refuses_any_existing_table(tmp_path, name) -> None:
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / name).write_text("keep", encoding="utf-8")
    out, done = _run(tmp_path, PRICES)
    assert done.returncode != 0
    assert (out / name).read_text(encoding="utf-8") == "keep"
    assert [item for item in NEW_TABLES if (out / item).exists()] == [name]


@needs_m1
@pytest.mark.parametrize("key", ["usd_ils", "fx_source_url", "fx_date"])
@pytest.mark.parametrize("empty", [True, False])
def test_cost_only_refuses_incomplete_fx(tmp_path, key, empty) -> None:
    prices = dict(PRICES)
    if empty:
        prices[key] = None
    else:
        del prices[key]
    out, done = _run(tmp_path, prices)
    assert done.returncode != 0
    assert f"missing {key}" in done.stderr
    assert not any((out / item).exists() for item in NEW_TABLES)


def test_config_names_claim_folder() -> None:
    path = ROOT / "configs" / "m2.yaml"
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert config["output_dir"] == "artifacts/m2_final"


def _doc_rows(first_header, second_header):
    """Return the body rows of the table with these two headers."""
    lines = RESULTS.read_text(encoding="utf-8").splitlines()
    start = next(
        index
        for index, line in enumerate(lines)
        if line.startswith(f"| {first_header} | {second_header} |")
    )
    rows = []
    for line in lines[start + 2:]:
        if not line.startswith("|"):
            break
        rows.append([cell.strip(" `") for cell in line.strip("|").split("|")])
    return rows


def _shown(value, text):
    """Assert that ``text`` is ``value`` rounded to the digits it shows."""
    digits = len(text.partition(".")[2])
    assert f"{value:.{digits}f}" == text


@pytest.mark.skipif(
    not all((CLAIM_DIR / name).is_file() for name in NEW_TABLES),
    reason="M2 claim folder is not on this machine",
)
def test_results_tables_match_claim_folder() -> None:
    domains = _read(CLAIM_DIR / "domains_m2.csv").set_index(["domain", "id"])
    names = ("encyclopedic", "news", "legal", "medical", "code_mixed")
    rows = _doc_rows("id", "encyclopedic")
    assert len(rows) == 12
    for row in rows:
        for name, text in zip(names, row[1:], strict=True):
            _shown(domains.loc[(name, row[0]), "tokens_per_char"], text)
    rows = _doc_rows("id", "niqqud_multiplier")
    assert len(rows) == 12
    for name, text in rows:
        _shown(domains.loc[("niqqud", name), "niqqud_multiplier"], text)

    cost = _read(CLAIM_DIR / "cost_m2.csv").set_index("api_model")
    columns = (
        "input_per_million", "output_per_million", "english_cost_usd",
        "hebrew_cost_usd", "english_cost_ils", "hebrew_cost_ils",
    )
    rows = _doc_rows("api_model", "input $/MTok")
    assert [row[0] for row in rows] == list(cost.index)
    for row in rows:
        for column, text in zip(columns, row[1:], strict=True):
            _shown(cost.loc[row[0], column], text)

    context = _read(CLAIM_DIR / "context_m2.csv")
    for name, window, english, hebrew in _doc_rows("api_model", "n_tokens"):
        picked = context[context.n_tokens == int(window)]
        if name != "every priced model":
            picked = picked[picked.api_model == name]
        assert len(picked)
        for item in picked.itertuples():
            _shown(item.english_words, english)
            _shown(item.hebrew_english_equivalent_words, hebrew)

    scenario = _read(CLAIM_DIR / "scenario_m2.csv").iloc[0]
    for side, *cells in _doc_rows("side", "input tokens"):
        prefix = side.lower()
        for suffix, text in zip(
            ("input_tokens", "output_tokens", "cost_usd", "cost_ils"),
            cells,
            strict=True,
        ):
            _shown(scenario[f"{prefix}_{suffix}"], text)
