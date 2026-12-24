"""Domain-metric tests for M2 WP2.2.

The tests call metric helpers on in-memory counts, read ``configs/m2.yaml``,
and run the domain runner on temporary YAML. They do not load a checkpoint,
open a dump, or use the network.

Tests
-----
test_tokens_per_char_is_tokens_over_chars
    10 tokens and 20 chars: ``0.5``.
test_domain_ratio_refused
    Asking for R on one Hebrew domain raises.
test_runner_refuses_unpinned_revision
    A temp registry with ``revision: main`` exits non-zero and writes no
    domain table.
test_counts_schema_has_no_text_column
    The parquet writer rejects a ``text`` column.
test_m2_yaml_seed_and_bounds
    ``configs/m2.yaml`` has ``seed == 0``, ``n_passages == 200``,
    ``min_chars == 200``, and ``max_chars == 800``.
test_runner_refuses_existing_domains_table
    An existing ``domains_m2.csv`` makes the claim runner exit non-zero and
    leaves the file unchanged.
test_niqqud_multiplier_is_token_sum_ratio
    Paired sums ``[4, 2]`` niqqud and ``[1, 2]`` plain: ``2.0``, not the
    mean of per-passage ratios ``2.5``.
test_skipped_domain_still_has_tokenizer_rows
    A skipped conversational domain still writes one row per tokenizer.
"""

SEED = 0
N_PASSAGES = 200
MIN_CHARS = 200
MAX_CHARS = 800
TOKENS_TOTAL = 10
CHARS_TOTAL = 20
TOKENS_PER_CHAR_EXPECTED = 0.5
DOMAIN_TOKENS = (4, 7, 5)
UNPINNED_REVISION = "main"
PINNED_REVISION = "27d67f1b5f57dc0953326b2601d68371d40ea8da"
TOKENIZER_ID = "mistral_7b_v0_1"
TOKENIZER_FAMILY = "mistral"
TOKENIZER_LOADER = "hf"
TOKENIZER_SOURCE = "mistralai/Mistral-7B-v0.1"
TOKENIZER_VOCAB_SIZE = 32000
SECOND_TOKENIZER_ID = "o200k_base"
SECOND_TOKENIZER_FAMILY = "openai"
TEXT_COLUMN = "text"
DOMAIN_COLUMN = "domain"
PASSAGE_ID_COLUMN = "passage_id"
COUNT_COLUMN = "mistral_7b_v0_1"
SAMPLE_DOMAIN = "encyclopedic"
SAMPLE_PASSAGE_ID = "1"
SAMPLE_COUNT = 4
SKIPPED_DOMAIN = "conversational"
SKIP_REASON = "HTTP Error 404: Not Found"
NIQQUD_TOKENS = (4, 2)
PLAIN_TOKENS = (1, 2)
NIQQUD_MULTIPLIER_EXPECTED = 2.0
NIQQUD_MEAN_OF_RATIOS = 2.5
TABLE_NAME = "domains_m2.csv"
EXISTING_TABLE_TEXT = "domain,id\nencyclopedic,mistral_7b_v0_1\n"
UNPINNED_MARK = "40-hex"
FREEZE_MARK = "already exists"
CONFIG_FLAG = "--config"
OUTPUT_FLAG = "--output-dir"
RUNNER_PARTS = ("scripts", "run_m2_domains.py")
M2_YAML_PARTS = ("configs", "m2.yaml")
M1_TABLE_PARTS = ("artifacts", "m1_final", "table_m1.csv")
DATA_YAML_PARTS = ("configs", "data.yaml")
SRC_PARTS = ("src",)
REGISTRY_KEY = "tokenizers"
YAML_TOKENIZERS = "tokenizers"
YAML_DATA = "data"
YAML_M1_TABLE = "m1_table"
YAML_PRICES = "prices"
YAML_SEED = "seed"
YAML_N_PASSAGES = "n_passages"
YAML_MIN_CHARS = "min_chars"
YAML_MAX_CHARS = "max_chars"
YAML_CONTEXT_N = "context_n"
YAML_SCENARIO_CHATS = "scenario_chats"
YAML_SCENARIO_L_IN = "scenario_l_in"
YAML_SCENARIO_L_OUT = "scenario_l_out"
YAML_OUTPUT_DIR = "output_dir"
PRICES_PLACEHOLDER = "configs/prices_YYYY-MM-DD.yaml"
CONTEXT_N = 8192
SCENARIO_CHATS = 1000000
SCENARIO_L_IN = 400
SCENARIO_L_OUT = 200
OFFLINE_FLAGS = (
    "HF_HUB_OFFLINE",
    "HF_DATASETS_OFFLINE",
    "TRANSFORMERS_OFFLINE",
)
OFFLINE_VALUE = "1"
SKIPPED_COLUMN = "skipped"
SKIP_REASON_COLUMN = "skip_reason"
ID_COLUMN = "id"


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


def _offline_env(os_module, src_path):
    """Return an environment that cannot reach the Hub.

    Parameters
    ----------
    os_module : module
        The ``os`` module.
    src_path : Path
        ``src`` directory placed on ``PYTHONPATH``.

    Returns
    -------
    dict
        Copied environment with offline flags.
    """
    env = os_module.environ.copy()
    env["PYTHONPATH"] = str(src_path)
    for flag in OFFLINE_FLAGS:
        env[flag] = OFFLINE_VALUE
    return env


def _write_yaml(yaml_module, path, document) -> None:
    """Write one YAML document.

    Parameters
    ----------
    yaml_module : module
        The ``yaml`` module.
    path : Path
        Destination file.
    document : dict
        Mapping to dump.
    """
    path.write_text(
        yaml_module.safe_dump(document, sort_keys=False),
        encoding="utf-8",
    )


def _registry_row(revision: str) -> dict:
    """Return one Hugging Face registry row.

    Parameters
    ----------
    revision : str
        Revision field. ``main`` is the unpinned case.

    Returns
    -------
    dict
        Registry row with the eight M0 keys.
    """
    return {
        "id": TOKENIZER_ID,
        "family": TOKENIZER_FAMILY,
        "loader": TOKENIZER_LOADER,
        "source": TOKENIZER_SOURCE,
        "revision": revision,
        "vocab_size": TOKENIZER_VOCAB_SIZE,
        "pair_with": None,
        "notes": "",
    }


def _m2_document(paths: dict) -> dict:
    """Return a temporary ``m2.yaml`` mapping.

    Parameters
    ----------
    paths : dict
        Absolute paths for tokenizers, data, M1 table, and output.

    Returns
    -------
    dict
        Config mapping with the locked seed and passage bounds.
    """
    return {
        YAML_TOKENIZERS: paths[YAML_TOKENIZERS],
        YAML_DATA: paths[YAML_DATA],
        YAML_M1_TABLE: paths[YAML_M1_TABLE],
        YAML_PRICES: PRICES_PLACEHOLDER,
        YAML_SEED: SEED,
        YAML_N_PASSAGES: N_PASSAGES,
        YAML_MIN_CHARS: MIN_CHARS,
        YAML_MAX_CHARS: MAX_CHARS,
        YAML_CONTEXT_N: CONTEXT_N,
        YAML_SCENARIO_CHATS: SCENARIO_CHATS,
        YAML_SCENARIO_L_IN: SCENARIO_L_IN,
        YAML_SCENARIO_L_OUT: SCENARIO_L_OUT,
        YAML_OUTPUT_DIR: paths[YAML_OUTPUT_DIR],
    }


def _write_run_tree(yaml_module, root, revision):
    """Write a temporary runner config tree.

    Parameters
    ----------
    yaml_module : module
        The ``yaml`` module.
    root : Path
        Temporary directory.
    revision : str
        Registry revision for the single HF row.

    Returns
    -------
    tuple[Path, Path]
        Config path and output directory.
    """
    from pathlib import Path

    tokenizers_path = root.joinpath("tokenizers.yaml")
    config_path = root.joinpath("m2.yaml")
    output_dir = root.joinpath("out")
    output_dir.mkdir()
    data_path = _repo_file(Path, DATA_YAML_PARTS)
    m1_table = _repo_file(Path, M1_TABLE_PARTS)
    _write_yaml(
        yaml_module,
        tokenizers_path,
        {REGISTRY_KEY: [_registry_row(revision)]},
    )
    _write_yaml(
        yaml_module,
        config_path,
        _m2_document({
            YAML_TOKENIZERS: str(tokenizers_path),
            YAML_DATA: str(data_path),
            YAML_M1_TABLE: str(m1_table),
            YAML_OUTPUT_DIR: str(output_dir),
        }),
    )
    return config_path, output_dir


def _run_runner(subprocess_module, sys_module, os_module, path_cls, args):
    """Run ``scripts/run_m2_domains.py`` offline.

    Parameters
    ----------
    subprocess_module : module
        The ``subprocess`` module.
    sys_module : module
        The ``sys`` module.
    os_module : module
        The ``os`` module.
    path_cls : type
        ``pathlib.Path``.
    args : list[str]
        Arguments after the script path.

    Returns
    -------
    subprocess.CompletedProcess
        Captured runner result.
    """
    root = _repo_root(path_cls)
    script = _repo_file(path_cls, RUNNER_PARTS)
    src_path = _repo_file(path_cls, SRC_PARTS)
    return subprocess_module.run(
        [sys_module.executable, str(script), *args],
        cwd=str(root),
        env=_offline_env(os_module, src_path),
        capture_output=True,
        text=True,
        check=False,
    )


def _combined_output(completed) -> str:
    """Return stdout and stderr as one lowercase string.

    Parameters
    ----------
    completed : subprocess.CompletedProcess
        Runner result.

    Returns
    -------
    str
        Combined output, lowercased.
    """
    stdout = completed.stdout or ""
    stderr = completed.stderr or ""
    return (stdout + "\n" + stderr).lower()


def _skipped_row(tokenizer_id: str, family: str) -> dict:
    """Return one skipped conversational row.

    Parameters
    ----------
    tokenizer_id : str
        Registry id.
    family : str
        Registry family.

    Returns
    -------
    dict
        Domain-table mapping with empty metric cells.
    """
    return {
        DOMAIN_COLUMN: SKIPPED_DOMAIN,
        ID_COLUMN: tokenizer_id,
        "family": family,
        "pair_with": None,
        SKIPPED_COLUMN: True,
        SKIP_REASON_COLUMN: SKIP_REASON,
        "n_passages": None,
        "tokens": None,
        "chars": None,
        "words": None,
        "tokens_per_char": None,
        "tokens_per_word": None,
        "chars_per_token": None,
        "split_word_share": None,
        "round_trip_fail": None,
        "offset_align_fail": None,
        "niqqud_multiplier": None,
    }


def test_tokens_per_char_is_tokens_over_chars() -> None:
    from hebtax.metrics import tokens_per_char

    actual = tokens_per_char(TOKENS_TOTAL, CHARS_TOTAL)
    assert actual == TOKENS_PER_CHAR_EXPECTED


def test_domain_ratio_refused() -> None:
    import pytest

    from hebtax.metrics import domain_ratio

    with pytest.raises(ValueError):
        domain_ratio(DOMAIN_TOKENS)


def test_runner_refuses_unpinned_revision() -> None:
    import os
    import subprocess
    import sys
    from pathlib import Path
    from tempfile import TemporaryDirectory

    import yaml

    with TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        config_path, output_dir = _write_run_tree(
            yaml,
            tmp_path,
            UNPINNED_REVISION,
        )
        completed = _run_runner(
            subprocess,
            sys,
            os,
            Path,
            [
                CONFIG_FLAG,
                str(config_path),
                OUTPUT_FLAG,
                str(output_dir),
            ],
        )
        output = _combined_output(completed)
        table_path = output_dir.joinpath(TABLE_NAME)
        assert completed.returncode != 0
        assert UNPINNED_MARK in output
        assert not table_path.is_file()


def test_counts_schema_has_no_text_column() -> None:
    import pandas as pd
    import pytest

    from hebtax.report import write_counts_parquet

    frame = pd.DataFrame(
        {
            DOMAIN_COLUMN: [SAMPLE_DOMAIN],
            PASSAGE_ID_COLUMN: [SAMPLE_PASSAGE_ID],
            COUNT_COLUMN: [SAMPLE_COUNT],
            TEXT_COLUMN: ["unused"],
        },
    )
    from pathlib import Path
    from tempfile import TemporaryDirectory

    with TemporaryDirectory() as tmp:
        path = Path(tmp).joinpath("counts.parquet")
        with pytest.raises(ValueError):
            write_counts_parquet(path, frame)


def test_m2_yaml_seed_and_bounds() -> None:
    from pathlib import Path

    import yaml

    path = _repo_file(Path, M2_YAML_PARTS)
    assert path.is_file()
    document = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert document[YAML_SEED] == SEED
    assert document[YAML_N_PASSAGES] == N_PASSAGES
    assert document[YAML_MIN_CHARS] == MIN_CHARS
    assert document[YAML_MAX_CHARS] == MAX_CHARS
    assert type(document[YAML_SEED]) is int
    assert type(document[YAML_N_PASSAGES]) is int
    assert type(document[YAML_MIN_CHARS]) is int
    assert type(document[YAML_MAX_CHARS]) is int


def test_runner_refuses_existing_domains_table() -> None:
    import os
    import subprocess
    import sys
    from pathlib import Path
    from tempfile import TemporaryDirectory

    import yaml

    with TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        config_path, output_dir = _write_run_tree(
            yaml,
            tmp_path,
            PINNED_REVISION,
        )
        table_path = output_dir.joinpath(TABLE_NAME)
        table_path.write_text(EXISTING_TABLE_TEXT, encoding="utf-8")
        completed = _run_runner(
            subprocess,
            sys,
            os,
            Path,
            [
                CONFIG_FLAG,
                str(config_path),
                OUTPUT_FLAG,
                str(output_dir),
            ],
        )
        output = _combined_output(completed)
        assert completed.returncode != 0
        assert FREEZE_MARK in output
        assert table_path.read_text(encoding="utf-8") == EXISTING_TABLE_TEXT


def test_niqqud_multiplier_is_token_sum_ratio() -> None:
    from hebtax.metrics import niqqud_multiplier

    actual = niqqud_multiplier(NIQQUD_TOKENS, PLAIN_TOKENS)
    assert actual == NIQQUD_MULTIPLIER_EXPECTED
    assert actual != NIQQUD_MEAN_OF_RATIOS


def test_skipped_domain_still_has_tokenizer_rows() -> None:
    import pandas as pd

    from hebtax.report import write_domains

    from pathlib import Path
    from tempfile import TemporaryDirectory

    rows = [
        _skipped_row(TOKENIZER_ID, TOKENIZER_FAMILY),
        _skipped_row(SECOND_TOKENIZER_ID, SECOND_TOKENIZER_FAMILY),
    ]
    with TemporaryDirectory() as tmp:
        path = Path(tmp).joinpath(TABLE_NAME)
        write_domains(path, rows)
        frame = pd.read_csv(path)
        assert list(frame[DOMAIN_COLUMN]) == [SKIPPED_DOMAIN, SKIPPED_DOMAIN]
        assert list(frame[ID_COLUMN]) == [TOKENIZER_ID, SECOND_TOKENIZER_ID]
        assert list(frame[SKIPPED_COLUMN]) == [True, True]
        assert list(frame[SKIP_REASON_COLUMN]) == [SKIP_REASON, SKIP_REASON]
