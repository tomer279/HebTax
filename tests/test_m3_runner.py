"""Time-per-content parser and runner refusal tests for M3 WP3.2.

The tests call ``hebtax.timing`` on a saved ``/completion`` fixture and
on hand-computed numbers, call the timings parquet writer on an
in-memory frame, and call the runner on temporary YAML. They do not
open FLORES, start ``llama-server``, or use the network.

Tests
-----
test_parse_completion_timings_fixture
    Fixture object yields ``prompt_ms`` and the prompt token count.
test_seconds_per_100_hand_case
    1,012 sentences totaling 10,120 ms give 1.0 s per 100.
test_runner_refuses_dev_without_smoke
    Config ``split: dev`` without ``--smoke`` exits non-zero.
test_runner_refuses_mixed_quant
    A temp config with two quant strings exits non-zero.
test_timings_schema_has_no_text_column
    The timings parquet writer rejects a ``text`` column.
test_runner_refuses_overwrite
    An existing ``time_per_content_m3.csv`` in the claim folder exits
    non-zero and leaves the file unchanged.
"""

BASE_ID = "mistral_7b_v0_1"
ADAPTED_ID = "dictalm_2_0"
CLAIM_SPLIT = "devtest"
DEV_SPLIT = "dev"
QUANT_Q4_K_M = "Q4_K_M"
QUANT_Q5_K_M = "Q5_K_M"
MIXED_QUANTS = (QUANT_Q4_K_M, QUANT_Q5_K_M)
BACKEND_VULKAN = "vulkan"
THREADS = 8
N_GPU_LAYERS = -1
CTX_SIZE = 2048
REPETITIONS = 5
N_PROMPT = 512
N_GEN = 128
L_EN = 200
SEED = 0
TEXT_COLUMN = "text"
ID_COLUMN = "id"
SAMPLE_ID = 1
SAMPLE_PROMPT_TOKENS = 12
SAMPLE_PROMPT_MS = 40.0
SAMPLE_M1_TOKENS = 11
HE_PROMPT_TOKENS_COLUMN = "mistral_7b_v0_1_he_prompt_tokens"
HE_PROMPT_MS_COLUMN = "mistral_7b_v0_1_he_prompt_ms"
HE_M1_TOKENS_COLUMN = "mistral_7b_v0_1_he_m1_tokens"
TIME_TABLE_NAME = "time_per_content_m3.csv"
THROUGHPUT_NAME = "throughput_m3.csv"
HARDWARE_NAME = "hardware_m3.json"
EXISTING_TIME_TABLE_TEXT = "id,language\nmistral_7b_v0_1,he\n"
EXISTING_THROUGHPUT_TEXT = "id,test\nmistral_7b_v0_1,pp512\n"
EXISTING_HARDWARE_TEXT = "{}\n"
DEV_REFUSAL_MARK = "unless --smoke"
MIXED_QUANT_MARK = "quant"
FREEZE_MARK = "already exists"
CONFIG_FLAG = "--config"
OUTPUT_FLAG = "--output-dir"
RUNNER_PARTS = ("scripts", "run_m3_timing.py")
SRC_PARTS = ("src",)
COMPLETION_FIXTURE_PARTS = (
    "tests",
    "fixtures",
    "m3",
    "completion_timings.json",
)
FIXTURE_PROMPT_MS = 40.0
FIXTURE_PROMPT_TOKENS = 12
HAND_N_SENTENCES = 1012
HAND_PROMPT_MS_SUM = 10120.0
HAND_SECONDS_PER_100 = 1.0
PROMPT_MS_KEY = "prompt_ms"
TIMINGS_KEY = "timings"
OFFLINE_FLAGS = (
    "HF_HUB_OFFLINE",
    "HF_DATASETS_OFFLINE",
    "TRANSFORMERS_OFFLINE",
)
OFFLINE_VALUE = "1"
YAML_TOKENIZERS = "tokenizers"
YAML_DATA = "data"
YAML_PAIR_CHECK = "pair_check"
YAML_M1_TABLE = "m1_table"
YAML_PAIR = "pair"
YAML_BASE_ID = "base_id"
YAML_ADAPTED_ID = "adapted_id"
YAML_QUANT = "quant"
YAML_BACKEND = "backend"
YAML_THREADS = "threads"
YAML_N_GPU_LAYERS = "n_gpu_layers"
YAML_CTX_SIZE = "ctx_size"
YAML_REPETITIONS = "repetitions"
YAML_N_PROMPT = "n_prompt"
YAML_N_GEN = "n_gen"
YAML_L_EN = "l_en"
YAML_SPLIT = "split"
YAML_SEED = "seed"
YAML_LLAMA_DIR = "llama_dir"
YAML_GGUF_DIR = "gguf_dir"
YAML_OUTPUT_DIR = "output_dir"
TOKENIZERS_PATH = "configs/tokenizers.yaml"
DATA_PATH = "configs/data.yaml"
PAIR_CHECK_PATH = "configs/pair_check.yaml"
M1_TABLE_PATH = "artifacts/m1_final/table_m1.csv"
LLAMA_RELEASE = "v1.2.0"
LLAMA_BUILD = "b13368"
LLAMA_COMMIT = "7b923e60af99239b876f33c192b736623ab573cf"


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


def _m3_document(split, quant, llama_dir, gguf_dir, output_dir) -> dict:
    """Return a temporary ``m3.yaml`` mapping.

    Parameters
    ----------
    split : str
        Claim or development split.
    quant
        Quant string, or a two-item list for the mixed-quant case.
    llama_dir : str
        Directory that would hold ``llama-server``.
    gguf_dir : str
        Directory that would hold the pair GGUF files.
    output_dir : str
        Artifact directory for this temp run.

    Returns
    -------
    dict
        Config mapping with the locked pair ids.
    """
    return {
        YAML_TOKENIZERS: TOKENIZERS_PATH,
        YAML_DATA: DATA_PATH,
        YAML_PAIR_CHECK: PAIR_CHECK_PATH,
        YAML_M1_TABLE: M1_TABLE_PATH,
        YAML_PAIR: {
            YAML_BASE_ID: BASE_ID,
            YAML_ADAPTED_ID: ADAPTED_ID,
        },
        YAML_QUANT: quant,
        YAML_BACKEND: BACKEND_VULKAN,
        YAML_THREADS: THREADS,
        YAML_N_GPU_LAYERS: N_GPU_LAYERS,
        YAML_CTX_SIZE: CTX_SIZE,
        YAML_REPETITIONS: REPETITIONS,
        YAML_N_PROMPT: N_PROMPT,
        YAML_N_GEN: N_GEN,
        YAML_L_EN: L_EN,
        YAML_SPLIT: split,
        YAML_SEED: SEED,
        YAML_LLAMA_DIR: llama_dir,
        YAML_GGUF_DIR: gguf_dir,
        YAML_OUTPUT_DIR: output_dir,
        "llama_release": LLAMA_RELEASE,
        "llama_build": LLAMA_BUILD,
        "llama_commit": LLAMA_COMMIT,
    }


def _write_run_tree(path_cls, yaml_module, root, split, quant):
    """Write a temporary runner config tree.

    Parameters
    ----------
    path_cls : type
        ``pathlib.Path``.
    yaml_module : module
        The ``yaml`` module.
    root : Path
        Temporary directory.
    split : str
        Split written into the temp config.
    quant
        Quant field written into the temp config.

    Returns
    -------
    tuple[Path, Path]
        Config path and output directory.
    """
    llama_dir = root.joinpath("llama")
    gguf_dir = root.joinpath("gguf")
    output_dir = root.joinpath("out")
    llama_dir.mkdir()
    gguf_dir.mkdir()
    output_dir.mkdir()
    config_path = root.joinpath("m3.yaml")
    _write_yaml(
        yaml_module,
        config_path,
        _m3_document(
            split,
            quant,
            str(llama_dir),
            str(gguf_dir),
            str(output_dir),
        ),
    )
    return config_path, output_dir


def _run_runner(subprocess_module, sys_module, os_module, path_cls, args):
    """Run ``scripts/run_m3_timing.py`` offline on the time path.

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


def test_parse_completion_timings_fixture() -> None:
    import json
    from pathlib import Path

    from hebtax.timing import parse_completion_timings

    path = _repo_file(Path, COMPLETION_FIXTURE_PARTS)
    payload = json.loads(path.read_text(encoding="utf-8"))
    prompt_ms, prompt_tokens = parse_completion_timings(payload)
    assert prompt_ms == FIXTURE_PROMPT_MS
    assert prompt_tokens == FIXTURE_PROMPT_TOKENS
    assert payload[TIMINGS_KEY][PROMPT_MS_KEY] == FIXTURE_PROMPT_MS


def test_seconds_per_100_hand_case() -> None:
    from hebtax.timing import seconds_per_100

    seconds = seconds_per_100(HAND_PROMPT_MS_SUM, HAND_N_SENTENCES)
    assert seconds == HAND_SECONDS_PER_100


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
            DEV_SPLIT,
            QUANT_Q4_K_M,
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
        table_path = output_dir.joinpath(TIME_TABLE_NAME)
        assert completed.returncode != 0
        assert DEV_SPLIT in output
        assert DEV_REFUSAL_MARK in output
        assert not table_path.is_file()


def test_runner_refuses_mixed_quant() -> None:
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
            CLAIM_SPLIT,
            list(MIXED_QUANTS),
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
        table_path = output_dir.joinpath(TIME_TABLE_NAME)
        assert completed.returncode != 0
        assert MIXED_QUANT_MARK in output
        assert not table_path.is_file()


def test_timings_schema_has_no_text_column() -> None:
    import pandas as pd
    import pytest
    from pathlib import Path
    from tempfile import TemporaryDirectory

    from hebtax.report import write_timings_parquet

    frame = pd.DataFrame(
        {
            ID_COLUMN: [SAMPLE_ID],
            HE_PROMPT_TOKENS_COLUMN: [SAMPLE_PROMPT_TOKENS],
            HE_PROMPT_MS_COLUMN: [SAMPLE_PROMPT_MS],
            HE_M1_TOKENS_COLUMN: [SAMPLE_M1_TOKENS],
            TEXT_COLUMN: ["unused"],
        },
    )
    with TemporaryDirectory() as tmp:
        path = Path(tmp).joinpath("timings.parquet")
        with pytest.raises(ValueError):
            write_timings_parquet(path, frame)


def test_runner_refuses_overwrite() -> None:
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
            CLAIM_SPLIT,
            QUANT_Q4_K_M,
        )
        table_path = output_dir.joinpath(TIME_TABLE_NAME)
        table_path.write_text(EXISTING_TIME_TABLE_TEXT, encoding="utf-8")
        output_dir.joinpath(THROUGHPUT_NAME).write_text(
            EXISTING_THROUGHPUT_TEXT,
            encoding="utf-8",
        )
        output_dir.joinpath(HARDWARE_NAME).write_text(
            EXISTING_HARDWARE_TEXT,
            encoding="utf-8",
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
        assert completed.returncode != 0
        assert FREEZE_MARK in output
        assert table_path.read_text(encoding="utf-8") == EXISTING_TIME_TABLE_TEXT
