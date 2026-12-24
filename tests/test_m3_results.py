"""Generation-estimate and claim-checklist tests for M3 WP3.3.

The tests read ``docs/m3_results.md``, call ``hebtax.timing`` and
``hebtax.report`` on hand-computed numbers, and call the runner on
temporary YAML and frozen tables. They do not open FLORES, start
llama.cpp, or use the network. Artifact checks skip on a clone that
does not have the gitignored claim folder.

Tests
-----
test_results_names_the_pair
    ``mistral_7b_v0_1`` and ``dictalm_2_0`` appear.
test_results_states_backend
    The backend string from ``hardware_m3.json`` appears.
test_results_labels_generation_estimate
    The doc labels the generation figure as an estimate.
test_results_states_non_claims
    ``DictaLM is faster`` in general and any quality claim are denied.
test_results_states_translationese
    The doc says FLORES Hebrew is translated.
test_results_seconds_per_100_unit
    The doc uses seconds per 100 sentences.
test_generation_estimate_hand_case
    ``l_en=200``, ``R=1.5``, ``tg=20`` give 300 tokens, 10 s, 15 s.
test_generation_csv_schema
    The generation writer uses the locked columns and ``estimate``.
test_claims_only_writes_generation_from_frozen_tables
    Two rows, full CSV ``R``, ``tg128`` median, time table unchanged.
test_claims_only_refuses_overwrite
    An existing ``generation_m3.csv`` exits non-zero and stays unchanged.
test_default_run_still_refuses_frozen_time_table
    The default command still refuses an existing time-per-content table.
test_results_states_bos_finding
    The doc records the BOS probe finding.
test_results_tables_match_claim_folder
    Each displayed cell equals the CSV value at the displayed precision.
"""

BASE_ID = "mistral_7b_v0_1"
ADAPTED_ID = "dictalm_2_0"
PAIR_IDS = (BASE_ID, ADAPTED_ID)
RESULTS_DOC_PARTS = ("docs", "m3_results.md")
CLAIM_DIR_PARTS = ("artifacts", "m3")
HARDWARE_NAME = "hardware_m3.json"
THROUGHPUT_NAME = "throughput_m3.csv"
TIME_TABLE_NAME = "time_per_content_m3.csv"
GENERATION_NAME = "generation_m3.csv"
META_NAME = "run_meta.json"
BACKEND_KEY = "backend"
FASTER_CLAIM = "DictaLM is faster"
QUALITY_CLAIM = "quality claim"
NOT_ALLOWED_MARK = "not allowed"
TRANSLATIONESE_MARK = "FLORES Hebrew is translated"
SECONDS_PER_100_MARK = "seconds per 100 sentences"
ESTIMATE_MARK = "estimate"
BOS_MARK = "BOS"
HAND_L_EN = 200
HAND_RATIO = 1.5
HAND_TG_TPS = 20.0
HAND_HEBREW_TOKENS = 300.0
HAND_ENGLISH_SECONDS = 10.0
HAND_HEBREW_SECONDS = 15.0
GENERATION_COLUMNS = (
    "id",
    "pair_role",
    "R",
    "l_en",
    "hebrew_tokens",
    "tg_tps_median",
    "english_seconds",
    "hebrew_seconds",
    "label",
)
LABEL_ESTIMATE = "estimate"
PAIR_ROLE_BASE = "base"
PAIR_ROLE_ADAPTED = "adapted"
TEST_PP512 = "pp512"
TEST_TG128 = "tg128"
QUANT_Q4_K_M = "Q4_K_M"
BACKEND_VULKAN = "vulkan"
THREADS = 8
N_GPU_LAYERS = -1
CTX_SIZE = 2048
REPETITIONS = 5
N_PROMPT = 512
N_GEN = 128
SEED = 0
CLAIM_SPLIT = "devtest"
BASE_RATIO = 3.409007567423409
ADAPTED_RATIO = 1.5298529852985299
BASE_TG_MEDIAN = 20.0
ADAPTED_TG_MEDIAN = 10.0
PP512_MEDIAN = 999.0
TG_MEAN_DECOY = 1.0
EXISTING_TIME_TABLE_TEXT = "id,language\nmistral_7b_v0_1,he\n"
EXISTING_GENERATION_TEXT = "id,label\nmistral_7b_v0_1,estimate\n"
EXISTING_HARDWARE_TEXT = '{"backend": "vulkan"}\n'
EXISTING_META_TEXT = "{}\n"
FREEZE_MARK = "already exists"
CONFIG_FLAG = "--config"
OUTPUT_FLAG = "--output-dir"
CLAIMS_FLAG = "--claims-only"
RUNNER_PARTS = ("scripts", "run_m3_timing.py")
SRC_PARTS = ("src",)
OFFLINE_FLAGS = (
    "HF_HUB_OFFLINE",
    "HF_DATASETS_OFFLINE",
    "TRANSFORMERS_OFFLINE",
)
OFFLINE_VALUE = "1"
TOKENIZERS_PATH = "configs/tokenizers.yaml"
DATA_PATH = "configs/data.yaml"
PAIR_CHECK_PATH = "configs/pair_check.yaml"
LLAMA_RELEASE = "v1.2.0"
LLAMA_BUILD = "b13368"
LLAMA_COMMIT = "7b923e60af99239b876f33c192b736623ab573cf"
M1_HEADER = "id,R\n"
RATIO_ATOL = 1e-12
SECONDS_ATOL = 1e-12
DISPLAY_HEADER_THROUGHPUT = ("id", "test")
DISPLAY_HEADER_TIME = ("id", "language")
DISPLAY_HEADER_GENERATION = ("id", "R")
TPS_MEDIAN_KEY = "tps_median"
SECONDS_PER_100_KEY = "seconds_per_100"
RATIO_KEY = "R"
HEBREW_TOKENS_KEY = "hebrew_tokens"
TG_MEDIAN_KEY = "tg_tps_median"
ENGLISH_SECONDS_KEY = "english_seconds"
HEBREW_SECONDS_KEY = "hebrew_seconds"
L_EN_KEY = "l_en"
SKIP_CLAIM_FOLDER = "M3 claim folder is not on this machine"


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


def _repo_path(path_cls, parts):
    """Return a repo file that must already exist.

    Parameters
    ----------
    path_cls : type
        ``pathlib.Path``.
    parts : tuple[str, ...]
        Path parts relative to the repository root.

    Returns
    -------
    Path
        Absolute path to the file.

    Raises
    ------
    AssertionError
        The file is missing.
    """
    path = _repo_file(path_cls, parts)
    if not path.is_file():
        raise AssertionError(f"missing {path}")
    return path


def _results_text(path_cls):
    """Return the results document text.

    Parameters
    ----------
    path_cls : type
        ``pathlib.Path``.

    Returns
    -------
    str
        Full ``docs/m3_results.md`` contents.
    """
    path = _repo_path(path_cls, RESULTS_DOC_PARTS)
    return path.read_text(encoding="utf-8")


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


def _m3_document(m1_table, llama_dir, gguf_dir, output_dir) -> dict:
    """Return a temporary ``m3.yaml`` mapping.

    Parameters
    ----------
    m1_table : str
        Path to the temporary M1 table.
    llama_dir : str
        Directory that would hold llama.cpp binaries.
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
        "tokenizers": TOKENIZERS_PATH,
        "data": DATA_PATH,
        "pair_check": PAIR_CHECK_PATH,
        "m1_table": m1_table,
        "pair": {
            "base_id": BASE_ID,
            "adapted_id": ADAPTED_ID,
        },
        "quant": QUANT_Q4_K_M,
        "backend": BACKEND_VULKAN,
        "threads": THREADS,
        "n_gpu_layers": N_GPU_LAYERS,
        "ctx_size": CTX_SIZE,
        "repetitions": REPETITIONS,
        "n_prompt": N_PROMPT,
        "n_gen": N_GEN,
        "l_en": HAND_L_EN,
        "split": CLAIM_SPLIT,
        "seed": SEED,
        "llama_dir": llama_dir,
        "gguf_dir": gguf_dir,
        "output_dir": output_dir,
        "llama_release": LLAMA_RELEASE,
        "llama_build": LLAMA_BUILD,
        "llama_commit": LLAMA_COMMIT,
    }


def _throughput_csv() -> str:
    """Return a throughput table with decoy ``pp512`` and mean values.

    Returns
    -------
    str
        CSV text. The estimate must use ``tg128`` ``tps_median``.
    """
    header = (
        "id,pair_role,quant,backend,device,n_gpu_layers,threads,test,"
        "n_prompt,n_gen,repetitions,tps_median,tps_min,tps_max,tps_mean,"
        "tps_stddev,skipped,skip_reason\n"
    )
    rows = []
    specs = (
        (BASE_ID, PAIR_ROLE_BASE, BASE_TG_MEDIAN),
        (ADAPTED_ID, PAIR_ROLE_ADAPTED, ADAPTED_TG_MEDIAN),
    )
    for model_id, pair_role, tg_median in specs:
        rows.append(
            f"{model_id},{pair_role},{QUANT_Q4_K_M},{BACKEND_VULKAN},"
            f"Vulkan0,{N_GPU_LAYERS},{THREADS},{TEST_PP512},{N_PROMPT},0,"
            f"{REPETITIONS},{PP512_MEDIAN},{PP512_MEDIAN},{PP512_MEDIAN},"
            f"{PP512_MEDIAN},0,False,\n"
        )
        rows.append(
            f"{model_id},{pair_role},{QUANT_Q4_K_M},{BACKEND_VULKAN},"
            f"Vulkan0,{N_GPU_LAYERS},{THREADS},{TEST_TG128},0,{N_GEN},"
            f"{REPETITIONS},{tg_median},{tg_median},{tg_median},"
            f"{TG_MEAN_DECOY},0,False,\n"
        )
    return header + "".join(rows)


def _write_frozen_tree(path_cls, yaml_module, root):
    """Write a temporary claims-only config and frozen tables.

    Parameters
    ----------
    path_cls : type
        ``pathlib.Path``.
    yaml_module : module
        The ``yaml`` module.
    root : Path
        Temporary directory.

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
    m1_table = root.joinpath("table_m1.csv")
    m1_table.write_text(
        M1_HEADER
        + f"{BASE_ID},{BASE_RATIO}\n"
        + f"{ADAPTED_ID},{ADAPTED_RATIO}\n",
        encoding="utf-8",
    )
    output_dir.joinpath(THROUGHPUT_NAME).write_text(
        _throughput_csv(),
        encoding="utf-8",
    )
    output_dir.joinpath(TIME_TABLE_NAME).write_text(
        EXISTING_TIME_TABLE_TEXT,
        encoding="utf-8",
    )
    output_dir.joinpath(HARDWARE_NAME).write_text(
        EXISTING_HARDWARE_TEXT,
        encoding="utf-8",
    )
    output_dir.joinpath(META_NAME).write_text(
        EXISTING_META_TEXT,
        encoding="utf-8",
    )
    config_path = root.joinpath("m3.yaml")
    _write_yaml(
        yaml_module,
        config_path,
        _m3_document(
            str(m1_table),
            str(llama_dir),
            str(gguf_dir),
            str(output_dir),
        ),
    )
    return config_path, output_dir


def _run_runner(subprocess_module, sys_module, os_module, path_cls, args):
    """Run ``scripts/run_m3_timing.py`` offline.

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


def _expected_generation(ratio, tg_median):
    """Return the locked estimate for one model.

    Parameters
    ----------
    ratio : float
        Full M1 ``R``.
    tg_median : float
        ``tg128`` median tokens per second.

    Returns
    -------
    tuple[float, float, float]
        Hebrew tokens, English seconds, Hebrew seconds.
    """
    hebrew_tokens = float(HAND_L_EN) * float(ratio)
    english_seconds = float(HAND_L_EN) / float(tg_median)
    hebrew_seconds = hebrew_tokens / float(tg_median)
    return hebrew_tokens, english_seconds, hebrew_seconds


def _doc_table(text, first_header, second_header):
    """Return headers and body rows of the table with these two headers.

    Parameters
    ----------
    text : str
        Full results document.
    first_header : str
        First column title.
    second_header : str
        Second column title.

    Returns
    -------
    tuple[list[str], list[list[str]]]
        Header cells and body cells, backticks stripped.
    """
    lines = text.splitlines()
    start = next(
        index
        for index, line in enumerate(lines)
        if line.startswith(f"| {first_header} | {second_header} |")
    )
    headers = [
        cell.strip(" `") for cell in lines[start].strip("|").split("|")
    ]
    rows = []
    for line in lines[start + 2:]:
        if not line.startswith("|"):
            break
        rows.append([cell.strip(" `") for cell in line.strip("|").split("|")])
    return headers, rows


def _column(headers, rows, name):
    """Return one named column from a parsed markdown table.

    Parameters
    ----------
    headers : list[str]
        Header cells.
    rows : list[list[str]]
        Body rows.
    name : str
        Column title.

    Returns
    -------
    list[str]
        Cells in that column.
    """
    index = headers.index(name)
    return [row[index] for row in rows]


def _shown(value, text) -> None:
    """Assert that ``text`` is ``value`` rounded to the digits it shows.

    Parameters
    ----------
    value
        CSV number.
    text : str
        Displayed cell.
    """
    digits = len(text.partition(".")[2])
    assert f"{float(value):.{digits}f}" == text


def _skip_without_claim_folder(pytest_module, path_cls) -> None:
    """Skip when the gitignored M3 claim folder is absent.

    Parameters
    ----------
    pytest_module : module
        The ``pytest`` module.
    path_cls : type
        ``pathlib.Path``.
    """
    hardware = _repo_file(path_cls, CLAIM_DIR_PARTS).joinpath(HARDWARE_NAME)
    if not hardware.is_file():
        pytest_module.skip(SKIP_CLAIM_FOLDER)


def test_results_names_the_pair() -> None:
    from pathlib import Path

    text = _results_text(Path)
    for model_id in PAIR_IDS:
        assert model_id in text


def test_results_states_backend() -> None:
    import json
    from pathlib import Path

    import pytest

    text = _results_text(Path)
    _skip_without_claim_folder(pytest, Path)
    hardware_path = _repo_file(Path, CLAIM_DIR_PARTS).joinpath(HARDWARE_NAME)
    hardware = json.loads(hardware_path.read_text(encoding="utf-8"))
    assert hardware[BACKEND_KEY] in text


def test_results_labels_generation_estimate() -> None:
    from pathlib import Path

    text = _results_text(Path)
    assert ESTIMATE_MARK in text.lower()


def test_results_states_non_claims() -> None:
    from pathlib import Path

    text = _results_text(Path)
    lowered = text.lower()
    assert FASTER_CLAIM.lower() in lowered
    assert QUALITY_CLAIM in lowered
    assert NOT_ALLOWED_MARK in lowered


def test_results_states_translationese() -> None:
    from pathlib import Path

    text = _results_text(Path)
    assert TRANSLATIONESE_MARK in text


def test_results_seconds_per_100_unit() -> None:
    from pathlib import Path

    text = _results_text(Path)
    assert SECONDS_PER_100_MARK in text


def test_generation_estimate_hand_case() -> None:
    from hebtax.timing import generation_estimate

    hebrew_tokens, english_seconds, hebrew_seconds = generation_estimate(
        HAND_L_EN,
        HAND_RATIO,
        HAND_TG_TPS,
    )
    assert hebrew_tokens == HAND_HEBREW_TOKENS
    assert english_seconds == HAND_ENGLISH_SECONDS
    assert hebrew_seconds == HAND_HEBREW_SECONDS


def test_generation_csv_schema() -> None:
    import pandas as pd
    from pathlib import Path
    from tempfile import TemporaryDirectory

    from hebtax.report import write_generation

    row = {
        "id": BASE_ID,
        "pair_role": PAIR_ROLE_BASE,
        "R": HAND_RATIO,
        "l_en": HAND_L_EN,
        "hebrew_tokens": HAND_HEBREW_TOKENS,
        "tg_tps_median": HAND_TG_TPS,
        "english_seconds": HAND_ENGLISH_SECONDS,
        "hebrew_seconds": HAND_HEBREW_SECONDS,
        "label": LABEL_ESTIMATE,
    }
    with TemporaryDirectory() as tmp:
        path = Path(tmp).joinpath(GENERATION_NAME)
        write_generation(path, [row])
        frame = pd.read_csv(path)
        assert list(frame.columns) == list(GENERATION_COLUMNS)
        assert frame.loc[0, "label"] == LABEL_ESTIMATE
        assert frame.loc[0, "id"] == BASE_ID


def test_claims_only_writes_generation_from_frozen_tables() -> None:
    import os
    import subprocess
    import sys
    from pathlib import Path
    from tempfile import TemporaryDirectory

    import pandas as pd
    import pytest
    import yaml

    with TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        config_path, output_dir = _write_frozen_tree(
            Path,
            yaml,
            tmp_path,
        )
        time_path = output_dir.joinpath(TIME_TABLE_NAME)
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
                CLAIMS_FLAG,
            ],
        )
        generation_path = output_dir.joinpath(GENERATION_NAME)
        assert completed.returncode == 0
        assert time_path.read_text(encoding="utf-8") == EXISTING_TIME_TABLE_TEXT
        frame = pd.read_csv(generation_path)
        assert list(frame.columns) == list(GENERATION_COLUMNS)
        assert list(frame["id"]) == [BASE_ID, ADAPTED_ID]
        expected = {
            BASE_ID: (BASE_RATIO, BASE_TG_MEDIAN, PAIR_ROLE_BASE),
            ADAPTED_ID: (ADAPTED_RATIO, ADAPTED_TG_MEDIAN, PAIR_ROLE_ADAPTED),
        }
        for row in frame.itertuples(index=False):
            ratio, tg_median, pair_role = expected[row.id]
            hebrew_tokens, english_seconds, hebrew_seconds = (
                _expected_generation(ratio, tg_median)
            )
            assert row.pair_role == pair_role
            assert row.R == pytest.approx(ratio, abs=RATIO_ATOL)
            assert int(row.l_en) == HAND_L_EN
            assert row.tg_tps_median == pytest.approx(
                tg_median,
                abs=SECONDS_ATOL,
            )
            assert row.hebrew_tokens == pytest.approx(
                hebrew_tokens,
                abs=RATIO_ATOL,
            )
            assert row.english_seconds == pytest.approx(
                english_seconds,
                abs=SECONDS_ATOL,
            )
            assert row.hebrew_seconds == pytest.approx(
                hebrew_seconds,
                abs=SECONDS_ATOL,
            )
            assert row.label == LABEL_ESTIMATE


def test_claims_only_refuses_overwrite() -> None:
    import os
    import subprocess
    import sys
    from pathlib import Path
    from tempfile import TemporaryDirectory

    import yaml

    with TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        config_path, output_dir = _write_frozen_tree(
            Path,
            yaml,
            tmp_path,
        )
        generation_path = output_dir.joinpath(GENERATION_NAME)
        generation_path.write_text(
            EXISTING_GENERATION_TEXT,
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
                CLAIMS_FLAG,
            ],
        )
        output = _combined_output(completed)
        assert completed.returncode != 0
        assert FREEZE_MARK in output
        assert (
            generation_path.read_text(encoding="utf-8")
            == EXISTING_GENERATION_TEXT
        )


def test_default_run_still_refuses_frozen_time_table() -> None:
    import os
    import subprocess
    import sys
    from pathlib import Path
    from tempfile import TemporaryDirectory

    import yaml

    with TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        config_path, output_dir = _write_frozen_tree(
            Path,
            yaml,
            tmp_path,
        )
        table_path = output_dir.joinpath(TIME_TABLE_NAME)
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
        assert not output_dir.joinpath(GENERATION_NAME).is_file()


def test_results_states_bos_finding() -> None:
    from pathlib import Path

    text = _results_text(Path)
    assert BOS_MARK in text


def test_results_tables_match_claim_folder() -> None:
    from pathlib import Path

    import pandas as pd
    import pytest

    text = _results_text(Path)
    _skip_without_claim_folder(pytest, Path)
    claim_dir = _repo_file(Path, CLAIM_DIR_PARTS)
    generation_path = claim_dir.joinpath(GENERATION_NAME)
    if not generation_path.is_file():
        raise AssertionError(f"missing {generation_path}")
    throughput = pd.read_csv(claim_dir.joinpath(THROUGHPUT_NAME))
    time_table = pd.read_csv(claim_dir.joinpath(TIME_TABLE_NAME))
    generation = pd.read_csv(generation_path)
    throughput_headers, throughput_rows = _doc_table(
        text,
        *DISPLAY_HEADER_THROUGHPUT,
    )
    time_headers, time_rows = _doc_table(text, *DISPLAY_HEADER_TIME)
    generation_headers, generation_rows = _doc_table(
        text,
        *DISPLAY_HEADER_GENERATION,
    )
    assert len(throughput_rows) == len(throughput)
    assert len(time_rows) == len(time_table)
    assert len(generation_rows) == len(generation)
    throughput_index = throughput.set_index(["id", "test"])
    throughput_ids = _column(throughput_headers, throughput_rows, "id")
    throughput_tests = _column(throughput_headers, throughput_rows, "test")
    throughput_medians = _column(
        throughput_headers,
        throughput_rows,
        TPS_MEDIAN_KEY,
    )
    for model_id, test_name, cell in zip(
        throughput_ids,
        throughput_tests,
        throughput_medians,
        strict=True,
    ):
        _shown(throughput_index.loc[(model_id, test_name), TPS_MEDIAN_KEY], cell)
    time_index = time_table.set_index(["id", "language"])
    time_ids = _column(time_headers, time_rows, "id")
    time_languages = _column(time_headers, time_rows, "language")
    time_seconds = _column(time_headers, time_rows, SECONDS_PER_100_KEY)
    for model_id, language, cell in zip(
        time_ids,
        time_languages,
        time_seconds,
        strict=True,
    ):
        _shown(time_index.loc[(model_id, language), SECONDS_PER_100_KEY], cell)
    generation_index = generation.set_index("id")
    generation_ids = _column(generation_headers, generation_rows, "id")
    value_keys = (
        RATIO_KEY,
        L_EN_KEY,
        HEBREW_TOKENS_KEY,
        TG_MEDIAN_KEY,
        ENGLISH_SECONDS_KEY,
        HEBREW_SECONDS_KEY,
    )
    for key in value_keys:
        cells = _column(generation_headers, generation_rows, key)
        for model_id, cell in zip(generation_ids, cells, strict=True):
            if key == L_EN_KEY:
                assert int(generation_index.loc[model_id, key]) == int(cell)
            else:
                _shown(generation_index.loc[model_id, key], cell)
