"""Throughput-parser tests for M3 WP3.1.

The tests call ``hebtax.timing`` on a saved ``llama-bench`` fixture and
on hand-computed numbers, and they read ``configs/m3.yaml``. They do not
start llama.cpp, open FLORES, or use the network.

Tests
-----
test_parse_llama_bench_fixture
    Fixture JSON yields ``pp512`` and ``tg128`` rows with ``samples_ts``
    of length ≥ 5.
test_median_range_hand_case
    Samples ``[1, 2, 3, 4, 100]`` give median 3, min 1, max 100.
test_mixed_quant_refused
    ``["Q4_K_M", "Q5_K_M"]`` raises.
test_same_quant_accepted
    ``["Q4_K_M", "Q4_K_M"]`` returns.
test_generation_seconds_hand_case
    200 tokens at 20 tok/s take 10 s.
test_m3_yaml_pair_and_quant
    Pair ids, ``quant == Q4_K_M``, ``repetitions >= 5``, ``threads == 8``.
"""

BASE_ID = "mistral_7b_v0_1"
ADAPTED_ID = "dictalm_2_0"
PAIR_KEY = "pair"
BASE_ID_KEY = "base_id"
ADAPTED_ID_KEY = "adapted_id"
QUANT_KEY = "quant"
QUANT_Q4_K_M = "Q4_K_M"
QUANT_Q5_K_M = "Q5_K_M"
REPETITIONS_KEY = "repetitions"
THREADS_KEY = "threads"
MIN_REPETITIONS = 5
LOCKED_THREADS = 8
TEST_KEY = "test"
SAMPLES_KEY = "samples_ts"
TEST_PP512 = "pp512"
TEST_TG128 = "tg128"
HAND_SAMPLES = (1, 2, 3, 4, 100)
HAND_MEDIAN = 3.0
HAND_MIN = 1.0
HAND_MAX = 100.0
HAND_N_TOKENS = 200
HAND_TOKENS_PER_SECOND = 20.0
HAND_GENERATION_SECONDS = 10.0
MIXED_QUANTS = (QUANT_Q4_K_M, QUANT_Q5_K_M)
SAME_QUANTS = (QUANT_Q4_K_M, QUANT_Q4_K_M)
M3_YAML_PARTS = ("configs", "m3.yaml")
BENCH_FIXTURE_PARTS = ("tests", "fixtures", "m3", "llama_bench.json")


def _repo_root(path_cls):
    """Return the repository root.

    Parameters
    ----------
    path_cls : type
        ``pathlib.Path``.

    Returns
    -------
    Path
        Absolute repository root.
    """
    return path_cls(__file__).resolve().parent.parent


def _repo_file(path_cls, parts):
    """Return a repo path. The file may be absent on the current tree.

    Parameters
    ----------
    path_cls : type
        ``pathlib.Path``.
    parts : tuple[str, ...]
        Path parts relative to the repository root.

    Returns
    -------
    Path
        Absolute path.
    """
    return _repo_root(path_cls).joinpath(*parts)


def _row_for_test(rows, test_name: str) -> dict:
    """Return the parsed row named ``test_name``.

    Parameters
    ----------
    rows : list[dict]
        Parsed ``llama-bench`` rows.
    test_name : str
        ``pp512`` or ``tg128``.

    Returns
    -------
    dict
        Matching row.

    Raises
    ------
    AssertionError
        No row carries that test name.
    """
    for row in rows:
        if row.get(TEST_KEY) == test_name:
            return row
    raise AssertionError(f"missing {test_name} row")


def test_parse_llama_bench_fixture() -> None:
    from pathlib import Path

    from hebtax.timing import parse_llama_bench_json

    path = _repo_file(Path, BENCH_FIXTURE_PARTS)
    rows = parse_llama_bench_json(path.read_text(encoding="utf-8"))
    prompt_row = _row_for_test(rows, TEST_PP512)
    gen_row = _row_for_test(rows, TEST_TG128)
    assert len(prompt_row[SAMPLES_KEY]) >= MIN_REPETITIONS
    assert len(gen_row[SAMPLES_KEY]) >= MIN_REPETITIONS


def test_median_range_hand_case() -> None:
    from hebtax.timing import median_range

    median, low, high = median_range(HAND_SAMPLES)
    assert median == HAND_MEDIAN
    assert low == HAND_MIN
    assert high == HAND_MAX


def test_mixed_quant_refused() -> None:
    import pytest

    from hebtax.timing import refuse_mixed_quant

    with pytest.raises(ValueError):
        refuse_mixed_quant(list(MIXED_QUANTS))


def test_same_quant_accepted() -> None:
    from hebtax.timing import refuse_mixed_quant

    refuse_mixed_quant(list(SAME_QUANTS))


def test_generation_seconds_hand_case() -> None:
    from hebtax.timing import generation_seconds

    seconds = generation_seconds(HAND_N_TOKENS, HAND_TOKENS_PER_SECOND)
    assert seconds == HAND_GENERATION_SECONDS


def test_m3_yaml_pair_and_quant() -> None:
    from pathlib import Path

    import yaml

    path = _repo_file(Path, M3_YAML_PARTS)
    assert path.is_file()
    document = yaml.safe_load(path.read_text(encoding="utf-8"))
    pair = document[PAIR_KEY]
    assert pair[BASE_ID_KEY] == BASE_ID
    assert pair[ADAPTED_ID_KEY] == ADAPTED_ID
    assert document[QUANT_KEY] == QUANT_Q4_K_M
    assert document[REPETITIONS_KEY] >= MIN_REPETITIONS
    assert document[THREADS_KEY] == LOCKED_THREADS
    assert type(document[REPETITIONS_KEY]) is int
    assert type(document[THREADS_KEY]) is int
