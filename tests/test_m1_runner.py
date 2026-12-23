"""Runner refusal tests for the M1 claim table.

The tests call the runner on temporary YAML and call the parquet writer
on in-memory frames. They do not open FLORES, load a checkpoint, or use
the network.

Tests
-----
test_runner_refuses_unpinned_revision
    A temp registry with ``revision: main`` exits non-zero and writes no
    claim table.
test_runner_refuses_dev_without_smoke
    Config ``split: dev`` without ``--smoke`` exits non-zero.
test_runner_allows_dev_with_smoke
    ``--smoke`` accepts ``dev``. The process may stop later on a missing
    cache. The split check itself passes.
test_m1_yaml_seed_and_n_boot
    ``configs/m1.yaml`` has ``seed == 0``, ``n_boot == 2000``, and
    ``split == devtest``.
test_counts_schema_has_no_text_column
    The parquet writer rejects a ``text`` column.
test_runner_refuses_existing_claim_table
    An existing ``table_m1.csv`` makes the claim runner exit non-zero and
    leaves the file unchanged.
test_join_refuses_missing_id
    An id present only on the Hebrew side raises.
test_parquet_writer_keeps_id_and_counts
    A frame with ``id`` and count columns is written, and those columns
    are kept.
"""

SEED = 0
N_BOOT = 2000
CLAIM_SPLIT = "devtest"
DEV_SPLIT = "dev"
UNPINNED_REVISION = "main"
PINNED_REVISION = "27d67f1b5f57dc0953326b2601d68371d40ea8da"
TOKENIZER_ID = "mistral_7b_v0_1"
TOKENIZER_FAMILY = "mistral"
TOKENIZER_LOADER = "hf"
TOKENIZER_SOURCE = "mistralai/Mistral-7B-v0.1"
TOKENIZER_VOCAB_SIZE = 32000
TEXT_COLUMN = "text"
ID_COLUMN = "id"
HE_COUNT_COLUMN = "mistral_7b_v0_1_he"
EN_COUNT_COLUMN = "mistral_7b_v0_1_en"
SAMPLE_ID = 1
SAMPLE_HE_COUNT = 4
SAMPLE_EN_COUNT = 3
MISSING_ID = 2
TABLE_NAME = "table_m1.csv"
EXISTING_TABLE_TEXT = "id,R\nmistral_7b_v0_1,1.0\n"
UNPINNED_MARK = "40-hex"
DEV_REFUSAL_MARK = "unless --smoke"
FREEZE_MARK = "already exists"
SCRIPT_MISSING_MARK = "can't open file"
CONFIG_FLAG = "--config"
SMOKE_FLAG = "--smoke"
OUTPUT_FLAG = "--output-dir"
RUNNER_PARTS = ("scripts", "run_m1_counts.py")
M1_YAML_PARTS = ("configs", "m1.yaml")
SRC_PARTS = ("src",)
REGISTRY_KEY = "tokenizers"
DATA_REPO = "openlanguagedata/flores_plus"
DATA_REVISION = "cc95975e3c0cf80679291780d5f9ce9eb73ba2de"
HEBREW_CONFIG = "heb_Hebr"
ENGLISH_CONFIG = "eng_Latn"
TEXT_FIELD = "text"
ID_FIELD = "id"
OFFLINE_FLAGS = (
    "HF_HUB_OFFLINE",
    "HF_DATASETS_OFFLINE",
    "TRANSFORMERS_OFFLINE",
)
OFFLINE_VALUE = "1"
YAML_TOKENIZERS = "tokenizers"
YAML_DATA = "data"
YAML_PAIR_CHECK = "pair_check"
YAML_SPLIT = "split"
YAML_SEED = "seed"
YAML_N_BOOT = "n_boot"
YAML_OUTPUT_DIR = "output_dir"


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


def _data_manifest() -> dict:
    """Return a stub parallel manifest. Native Wikipedia is omitted.

    Returns
    -------
    dict
        Data config with the parallel track only.
    """
    return {
        "parallel": {
            "repo": DATA_REPO,
            "revision": DATA_REVISION,
            "license": "CC-BY-SA-4.0",
            "gated": True,
            "hebrew_config": HEBREW_CONFIG,
            "english_config": ENGLISH_CONFIG,
            "text_field": TEXT_FIELD,
            "id_field": ID_FIELD,
            "claim_split": CLAIM_SPLIT,
            "dev_split": DEV_SPLIT,
        },
    }


def _write_run_tree(path_cls, yaml_module, root, revision, split):
    """Write a temporary runner config tree.

    Parameters
    ----------
    path_cls : type
        ``pathlib.Path``.
    yaml_module : module
        The ``yaml`` module.
    root : Path
        Temporary directory.
    revision : str
        Registry revision for the single HF row.
    split : str
        Split written into ``m1.yaml``.

    Returns
    -------
    tuple[Path, Path]
        Config path and output directory.
    """
    tokenizers_path = root.joinpath("tokenizers.yaml")
    data_path = root.joinpath("data.yaml")
    pair_path = root.joinpath("pair_check.yaml")
    config_path = root.joinpath("m1.yaml")
    output_dir = root.joinpath("out")
    output_dir.mkdir()
    _write_yaml(
        yaml_module,
        tokenizers_path,
        {REGISTRY_KEY: [_registry_row(revision)]},
    )
    _write_yaml(yaml_module, data_path, _data_manifest())
    _write_yaml(yaml_module, pair_path, {"pairs": []})
    _write_yaml(
        yaml_module,
        config_path,
        {
            YAML_TOKENIZERS: str(tokenizers_path),
            YAML_DATA: str(data_path),
            YAML_PAIR_CHECK: str(pair_path),
            YAML_SPLIT: split,
            YAML_SEED: SEED,
            YAML_N_BOOT: N_BOOT,
            YAML_OUTPUT_DIR: str(output_dir),
        },
    )
    return config_path, output_dir


def _run_runner(subprocess_module, sys_module, os_module, path_cls, args):
    """Run ``scripts/run_m1_counts.py`` offline.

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
            Path,
            yaml,
            tmp_path,
            UNPINNED_REVISION,
            CLAIM_SPLIT,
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


def test_runner_refuses_dev_without_smoke() -> None:
    import os
    import subprocess
    import sys
    from pathlib import Path
    from tempfile import TemporaryDirectory

    import yaml

    with TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        config_path, output_dir = _write_run_tree(
            Path,
            yaml,
            tmp_path,
            PINNED_REVISION,
            DEV_SPLIT,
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
        assert DEV_SPLIT in output
        assert DEV_REFUSAL_MARK in output
        assert not table_path.is_file()


def test_runner_allows_dev_with_smoke() -> None:
    import os
    import subprocess
    import sys
    from pathlib import Path
    from tempfile import TemporaryDirectory

    import yaml

    script = _repo_file(Path, RUNNER_PARTS)
    assert script.is_file()
    with TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        config_path, output_dir = _write_run_tree(
            Path,
            yaml,
            tmp_path,
            PINNED_REVISION,
            DEV_SPLIT,
        )
        completed = _run_runner(
            subprocess,
            sys,
            os,
            Path,
            [
                CONFIG_FLAG,
                str(config_path),
                SMOKE_FLAG,
                OUTPUT_FLAG,
                str(output_dir),
            ],
        )
        output = _combined_output(completed)
        assert SCRIPT_MISSING_MARK not in output
        assert DEV_REFUSAL_MARK not in output


def test_m1_yaml_seed_and_n_boot() -> None:
    from pathlib import Path

    import yaml

    path = _repo_file(Path, M1_YAML_PARTS)
    assert path.is_file()
    document = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert document[YAML_SEED] == SEED
    assert document[YAML_N_BOOT] == N_BOOT
    assert document[YAML_SPLIT] == CLAIM_SPLIT
    assert type(document[YAML_SEED]) is int
    assert type(document[YAML_N_BOOT]) is int


def test_counts_schema_has_no_text_column() -> None:
    import pandas as pd
    import pytest

    from hebtax.report import write_counts_parquet

    frame = pd.DataFrame(
        {
            ID_COLUMN: [SAMPLE_ID],
            HE_COUNT_COLUMN: [SAMPLE_HE_COUNT],
            EN_COUNT_COLUMN: [SAMPLE_EN_COUNT],
            TEXT_COLUMN: ["unused"],
        },
    )
    from pathlib import Path
    from tempfile import TemporaryDirectory

    with TemporaryDirectory() as tmp:
        path = Path(tmp).joinpath("counts.parquet")
        with pytest.raises(ValueError):
            write_counts_parquet(path, frame)


def test_runner_refuses_existing_claim_table() -> None:
    import os
    import subprocess
    import sys
    from pathlib import Path
    from tempfile import TemporaryDirectory

    import yaml

    with TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        config_path, output_dir = _write_run_tree(
            Path,
            yaml,
            tmp_path,
            PINNED_REVISION,
            CLAIM_SPLIT,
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


def test_join_refuses_missing_id() -> None:
    import pytest

    from hebtax.data import join_parallel

    hebrew = [
        {ID_COLUMN: SAMPLE_ID, TEXT_COLUMN: "שלום"},
        {ID_COLUMN: MISSING_ID, TEXT_COLUMN: "עולם"},
    ]
    english = [
        {ID_COLUMN: SAMPLE_ID, TEXT_COLUMN: "hello"},
    ]
    with pytest.raises(ValueError):
        join_parallel(hebrew, english)


def test_parquet_writer_keeps_id_and_counts() -> None:
    import pandas as pd
    from pathlib import Path
    from tempfile import TemporaryDirectory

    from hebtax.report import write_counts_parquet

    frame = pd.DataFrame(
        {
            ID_COLUMN: [SAMPLE_ID],
            HE_COUNT_COLUMN: [SAMPLE_HE_COUNT],
            EN_COUNT_COLUMN: [SAMPLE_EN_COUNT],
        },
    )
    with TemporaryDirectory() as tmp:
        path = Path(tmp).joinpath("counts.parquet")
        write_counts_parquet(path, frame)
        written = pd.read_parquet(path)
        assert list(written.columns) == [
            ID_COLUMN,
            HE_COUNT_COLUMN,
            EN_COUNT_COLUMN,
        ]
        assert TEXT_COLUMN not in written.columns
