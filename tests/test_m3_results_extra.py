"""Extra WP3.3 checks on ``--claims-only`` and the results document.

The runner tests call ``_run_claims`` on temporary frozen tables. Nothing
here starts llama.cpp, opens FLORES, or uses the network. Document checks
skip on a clone that does not have the gitignored claim folder.

Tests
-----
test_claims_keep_every_digit_of_the_inputs
    ``R`` and the ``tg128`` median equal the stored text, digit for digit.
test_claims_leave_the_frozen_files_alone
    Every file that was in the folder keeps its bytes.
test_claims_refuse_bad_inputs
    An empty ``R``, a skipped ``tg128`` row, or a missing frozen table
    stops the run and writes nothing.
test_estimate_refuses_nan_and_infinity
    ``generation_estimate`` raises on a value that is not finite.
test_doc_manifest_matches_hardware_json
    The hardware table has every manifest field with its full value.
test_doc_throughput_shows_the_range
    The throughput table has the claim-run min and max.
test_doc_prose_numbers_match_the_tables
    The time ratios and the rounded headline sentence follow the CSV.
test_doc_explains_steps_and_noise
    The document says why the time ratio is below R, and that the
    ``english_seconds`` gap is noise.
"""

import importlib.util
import json
from argparse import Namespace
from pathlib import Path

import pandas as pd
import pytest

from hebtax.timing import generation_estimate

ROOT = Path(__file__).resolve().parent.parent
CLAIM_DIR = ROOT.joinpath("artifacts", "m3")
DOC = ROOT.joinpath("docs", "m3_results.md")
PAIR = ("mistral_7b_v0_1", "dictalm_2_0")
# The default pandas parser reads the second ratio one digit off.
RATIOS = ("3.409007567423409", "1.5298529852985299")
MEDIANS = ("16.5305", "15.1457")


@pytest.fixture(scope="module")
def runner():
    """Return the runner script as a module."""
    path = ROOT.joinpath("scripts", "run_m3_timing.py")
    spec = importlib.util.spec_from_file_location("m3_runner_wp33", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def frozen(tmp_path):
    """Write frozen inputs and return the config and output folder."""
    out = tmp_path.joinpath("out")
    out.mkdir()
    tmp_path.joinpath("m1.csv").write_text(
        "id,R\n" + "".join(f"{i},{r}\n" for i, r in zip(PAIR, RATIOS)),
        encoding="utf-8",
    )
    lines = ["id,pair_role,test,tps_median,skipped,skip_reason"]
    for model_id, role, median in zip(PAIR, ("base", "adapted"), MEDIANS):
        lines.append(f"{model_id},{role},pp512,999.0,False,")
        lines.append(f"{model_id},{role},tg128,{median},False,")
    out.joinpath("throughput_m3.csv").write_text("\n".join(lines) + "\n")
    out.joinpath("time_per_content_m3.csv").write_text("id,language\n")
    out.joinpath("hardware_m3.json").write_text("{}\n")
    out.joinpath("run_meta.json").write_text("{}\n")
    config = {
        "m1_table": str(tmp_path.joinpath("m1.csv")),
        "pair": {"base_id": PAIR[0], "adapted_id": PAIR[1]},
        "l_en": 200,
        "output_dir": str(out),
    }
    return config, out


def _claims(runner, config) -> None:
    """Run the claims path on a temporary config."""
    runner._run_claims(Namespace(output_dir=None), config)


def test_claims_keep_every_digit_of_the_inputs(runner, frozen) -> None:
    config, out = frozen
    _claims(runner, config)
    table = pd.read_csv(out.joinpath("generation_m3.csv"), dtype=str)
    assert tuple(table["id"]) == PAIR
    assert tuple(table["R"]) == RATIOS
    assert tuple(table["tg_tps_median"]) == MEDIANS


def test_claims_leave_the_frozen_files_alone(runner, frozen) -> None:
    config, out = frozen
    before = {path.name: path.read_bytes() for path in out.iterdir()}
    _claims(runner, config)
    after = {path.name: path.read_bytes() for path in out.iterdir()}
    assert after.pop("generation_m3.csv")
    assert after == before


@pytest.mark.parametrize(
    "case", ["empty_r", "skipped_tg", "no_time_table", "no_throughput"]
)
def test_claims_refuse_bad_inputs(runner, frozen, case) -> None:
    config, out = frozen
    m1_path = Path(config["m1_table"])
    throughput = out.joinpath("throughput_m3.csv")
    if case == "empty_r":
        m1_path.write_text(m1_path.read_text().replace(RATIOS[1], ""))
    elif case == "skipped_tg":
        throughput.write_text(
            throughput.read_text().replace(
                f"tg128,{MEDIANS[1]},False,", "tg128,,True,out of memory"
            )
        )
    elif case == "no_time_table":
        out.joinpath("time_per_content_m3.csv").unlink()
    else:
        throughput.unlink()
    with pytest.raises(SystemExit) as stopped:
        _claims(runner, config)
    assert stopped.value.code
    assert not out.joinpath("generation_m3.csv").exists()


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_estimate_refuses_nan_and_infinity(bad) -> None:
    with pytest.raises(ValueError):
        generation_estimate(200, bad, 20.0)
    with pytest.raises(ValueError):
        generation_estimate(200, 1.5, bad)


@pytest.fixture
def doc() -> str:
    """Return the results document, or skip without the claim folder."""
    if not CLAIM_DIR.joinpath("hardware_m3.json").is_file():
        pytest.skip("M3 claim folder is not on this machine")
    return DOC.read_text(encoding="utf-8")


def test_doc_manifest_matches_hardware_json(doc) -> None:
    path = CLAIM_DIR.joinpath("hardware_m3.json")
    for key, value in json.loads(path.read_text(encoding="utf-8")).items():
        if isinstance(value, list):
            value = ", ".join(str(item) for item in value)
        assert f"| {key} | {value} |" in doc


def test_doc_throughput_shows_the_range(doc) -> None:
    table = pd.read_csv(CLAIM_DIR.joinpath("throughput_m3.csv"))
    for row in table.itertuples():
        assert (
            f"| `{row.id}` | `{row.test}` | {row.tps_median:.6f} "
            f"| {row.tps_min:.6f} | {row.tps_max:.6f} |"
        ) in doc


def test_doc_prose_numbers_match_the_tables(doc) -> None:
    prose = " ".join(doc.split())
    table = pd.read_csv(CLAIM_DIR.joinpath("time_per_content_m3.csv"))
    hebrew = table[table["language"] == "he"].set_index("id")
    for model_id in PAIR:
        row = hebrew.loc[model_id]
        assert f"`{model_id}` {row['time_ratio_he_en']:.6f}" in prose
        assert f"{row['seconds_per_100']:.1f} s with `{model_id}`" in prose


def test_doc_explains_steps_and_noise(doc) -> None:
    prose = " ".join(doc.split())
    assert "goes up in steps" in prose
    assert "differ by 9% for the same 200 tokens" in prose
