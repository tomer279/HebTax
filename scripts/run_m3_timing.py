"""Run M3 llama-bench throughput and FLORES prefill timings.

``--bench-only`` is the WP3.1 path and freezes on ``throughput_m3.csv``.
The default path times FLORES and freezes on ``time_per_content_m3.csv``.
``--claims-only`` reads the frozen tables and writes ``generation_m3.csv``.
``--smoke`` forces ``dev``, times the first 8 ids, and writes
``artifacts/m3_smoke/``.

Functions
---------
main
    Parse arguments, refuse illegal runs, bench or time, and write
    artifacts.
"""

import argparse
import hashlib
import json
import platform
import re
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
# shortcut: src is inserted because this file is run directly; remove once the package install is the run path.
sys.path.insert(0, str(ROOT / "src"))

from hebtax.data import load_data_config, load_parallel_split  # noqa: E402
from hebtax.protocol import (  # noqa: E402
    CLAIM_SPLIT,
    DEV_SPLIT,
    normalize_sentence,
)
from hebtax.report import (  # noqa: E402
    write_generation,
    write_run_meta,
    write_throughput,
    write_time_per_content,
    write_timings_parquet,
)
from hebtax.timing import (  # noqa: E402
    LABEL_ESTIMATE,
    TEST_PP512,
    TEST_TG128,
    generation_estimate,
    median_range,
    parse_completion_timings,
    parse_llama_bench_json,
    refuse_mixed_quant,
    seconds_per_100,
    time_ratio,
)
from hebtax.tokenizers import load_tokenizer  # noqa: E402

BENCH_NAME = "llama-bench.exe"
SERVER_NAME = "llama-server.exe"
HARDWARE_NAME = "hardware_m3.json"
THROUGHPUT_NAME = "throughput_m3.csv"
SAMPLES_NAME = "throughput_samples_m3.json"
TIME_TABLE_NAME = "time_per_content_m3.csv"
GENERATION_NAME = "generation_m3.csv"
TIMINGS_NAME = "timings_per_sentence.parquet"
META_NAME = "run_meta.json"
PAIR_ROLES = (("base_id", "base"), ("adapted_id", "adapted"))
DEVICE_MARK = "780M"
BACKEND_VULKAN = "vulkan"
BACKEND_CPU = "cpu"
OFFLOAD_STEPS = (-1, 24, 16, 8, 0)
JSON_FLAG = "json"
NO_DEVICE = "none"
QUANT_LABELS = {"Q4_K - Medium": "Q4_K_M"}
VULKANINFO_TIMEOUT = 60
SMOKE_DIR = ROOT.joinpath("artifacts", "m3_smoke")
CLAIM_DIR = ROOT.joinpath("artifacts", "m3")
SMOKE_N = 8
HOST = "127.0.0.1"
HEALTH_PATH = "/health"
COMPLETION_PATH = "/completion"
TOKENIZE_PATH = "/tokenize"
PROPS_PATH = "/props"
PROBE_EN = "The child went to school."
PROBE_HE = "הילד הלך לבית הספר."
# The default pandas parser can move the last digit of a stored float.
EXACT_FLOATS = "round_trip"
LABEL_PREFILL = "prefill seconds per 100 sentences"
LANG_EN = "en"
LANG_HE = "he"
TEXT_EN_KEY = "text_en"
TEXT_HE_KEY = "text_he"
N_PREDICT_NONE = 0
N_PREDICT_ONE = 1
READY_TIMEOUT = 180
READY_POLL = 0.5
HTTP_TIMEOUT = 120
STOP_TIMEOUT = 30
LOG_TAIL_LINES = 8
FIT_OFF = "off"
PARALLEL_SLOTS = 1
LIBRARY_NAMES = (
    "transformers",
    "tiktoken",
    "datasets",
    "numpy",
    "pandas",
)
M1_META_PATH = ROOT.joinpath("artifacts", "m1_final", "run_meta.json")


def _load_yaml(path: Path) -> dict:
    """Return a YAML mapping.

    Parameters
    ----------
    path : Path
        YAML file.

    Returns
    -------
    dict
        Parsed document.

    Raises
    ------
    SystemExit
        The document is not a mapping.
    """
    document = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(document, dict):
        raise SystemExit(f"{path} must be a mapping")
    return document


def _resolve(path_text: str) -> Path:
    """Return an absolute path, relative to the repo root when needed.

    Parameters
    ----------
    path_text : str
        Config path.

    Returns
    -------
    Path
        Absolute path.
    """
    path = Path(path_text)
    if path.is_absolute():
        return path
    return ROOT.joinpath(path)


def _parse_args():
    """Return parsed command-line arguments.

    Returns
    -------
    argparse.Namespace
        ``config``, ``bench_only``, ``smoke``, ``claims_only``, and
        ``output_dir``.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--bench-only", action="store_true")
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--claims-only", action="store_true")
    parser.add_argument("--output-dir")
    return parser.parse_args()


def _output_dir(args, config: dict) -> Path:
    """Return the artifact directory for this run.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed flags.
    config : dict
        ``m3.yaml`` mapping.

    Returns
    -------
    Path
        Output directory.
    """
    if args.output_dir:
        return Path(args.output_dir)
    return _resolve(config["output_dir"])


def _find_file(root: Path, name: str) -> Path:
    """Return the first file named ``name`` under ``root``.

    Parameters
    ----------
    root : Path
        Search root.
    name : str
        File name.

    Returns
    -------
    Path
        Matching path.

    Raises
    ------
    SystemExit
        The file is absent.
    """
    matches = list(root.rglob(name))
    if not matches:
        raise SystemExit(f"missing {name} under {root}")
    return matches[0]


def _run_capture(command: list[str]) -> subprocess.CompletedProcess:
    """Return a captured process result.

    Parameters
    ----------
    command : list[str]
        Argument vector.

    Returns
    -------
    subprocess.CompletedProcess
        Completed process with text stdout and stderr.
    """
    return subprocess.run(
        command,
        capture_output=True,
        text=True,
        errors="replace",
        check=False,
    )


def _powershell(command: str) -> str:
    """Return stdout from a PowerShell command.

    Parameters
    ----------
    command : str
        PowerShell source.

    Returns
    -------
    str
        Stripped stdout.
    """
    completed = _run_capture(
        ["powershell", "-NoProfile", "-Command", command],
    )
    return completed.stdout.strip()


def _cim(class_name: str):
    """Return one CIM instance or a list of instances.

    Parameters
    ----------
    class_name : str
        CIM class name.

    Returns
    -------
    dict or list
        Parsed JSON.
    """
    text = _powershell(
        f"Get-CimInstance {class_name} | ConvertTo-Json -Compress"
    )
    if not text:
        return {}
    return json.loads(text)


def _first_cim(payload):
    """Return the first CIM mapping.

    Parameters
    ----------
    payload
        CIM JSON object or list.

    Returns
    -------
    dict
        One instance, or empty.
    """
    if isinstance(payload, list):
        if not payload:
            return {}
        return payload[0]
    if isinstance(payload, dict):
        return payload
    return {}


def _video_for_igpu(payload) -> dict:
    """Return the CIM video controller for the 780M when present.

    Parameters
    ----------
    payload
        ``Win32_VideoController`` JSON.

    Returns
    -------
    dict
        Matching controller, or the first controller.
    """
    rows = payload if isinstance(payload, list) else [payload]
    for row in rows:
        name = str(row.get("Name", ""))
        if DEVICE_MARK in name:
            return row
    return _first_cim(payload)


def _power_scheme() -> str:
    """Return the active Windows power scheme name.

    Returns
    -------
    str
        Scheme name, or the raw ``powercfg`` line.
    """
    completed = _run_capture(["powercfg", "/getactivescheme"])
    line = completed.stdout.strip()
    if "(" in line and line.endswith(")"):
        return line[line.rfind("(") + 1:-1]
    return line


def _driver_date(value) -> str:
    """Return a CIM driver date as ``YYYY-MM-DD``.

    Parameters
    ----------
    value
        ``DriverDate`` as PowerShell prints it, ``/Date(ms)/``.

    Returns
    -------
    str
        ISO date, or the raw text when it has another form.
    """
    text = str(value or "")
    match = re.fullmatch(r"/Date\((-?\d+)\)/", text)
    if match is None:
        return text
    moment = datetime.fromtimestamp(int(match.group(1)) / 1000, timezone.utc)
    return moment.date().isoformat()


def _vulkaninfo_text() -> str:
    """Return full ``vulkaninfo`` stdout. ``--summary`` omits the heaps.

    Returns
    -------
    str
        Text output, or empty when ``vulkaninfo`` cannot run.
    """
    try:
        completed = subprocess.run(
            ["vulkaninfo"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            errors="replace",
            check=False,
            timeout=VULKANINFO_TIMEOUT,
        )
    except (OSError, subprocess.TimeoutExpired):
        return ""
    return completed.stdout


def _vulkan_facts(text: str) -> tuple[str, list[int]]:
    """Return the 780M driver string and its heap sizes in bytes.

    Parameters
    ----------
    text : str
        Full ``vulkaninfo`` output.

    Returns
    -------
    tuple[str, list[int]]
        ``driverInfo`` and one size per memory heap.
    """
    driver = ""
    heaps = []
    on_device = False
    in_heap = False
    for line in text.splitlines():
        name, _, value = (part.strip() for part in line.partition("="))
        if name == "deviceName":
            on_device = DEVICE_MARK in value
        elif name.startswith("memoryHeaps["):
            in_heap = True
        elif on_device and name == "driverInfo" and not driver:
            driver = value
        elif in_heap and name == "size":
            in_heap = False
            if on_device:
                heaps.append(int(value.split()[0]))
    return driver, heaps


def _list_devices(bench: Path) -> str:
    """Return ``llama-bench --list-devices`` text.

    Parameters
    ----------
    bench : Path
        ``llama-bench`` executable.

    Returns
    -------
    str
        Combined stdout and stderr.
    """
    completed = _run_capture([str(bench), "--list-devices"])
    return completed.stdout + completed.stderr


def _vulkan_device_name(listing: str) -> str | None:
    """Return the listed device name that contains ``780M``.

    Parameters
    ----------
    listing : str
        ``--list-devices`` text.

    Returns
    -------
    str or None
        Device token for ``-dev``, or ``None``.
    """
    for line in listing.splitlines():
        stripped = line.strip()
        if stripped.startswith("Vulkan") and DEVICE_MARK in stripped:
            return stripped.split(":", 1)[0]
    return None


def _gguf_path(gguf_dir: Path, model_id: str, quant: str) -> Path:
    """Return the quantized GGUF path for ``model_id``.

    Parameters
    ----------
    gguf_dir : Path
        GGUF directory.
    model_id : str
        Pair id.
    quant : str
        Quant name.

    Returns
    -------
    Path
        ``{id}-{quant}.gguf``.
    """
    return gguf_dir.joinpath(f"{model_id}-{quant}.gguf")


def _bench_command(bench_args: dict) -> list[str]:
    """Return one ``llama-bench`` argument vector.

    Parameters
    ----------
    bench_args : dict
        Executable, model, threads, offload, device, and test sizes.

    Returns
    -------
    list[str]
        Argument vector.
    """
    command = [
        str(bench_args["bench"]),
        "-m",
        str(bench_args["model"]),
        "-p",
        str(bench_args["n_prompt"]),
        "-n",
        str(bench_args["n_gen"]),
        "-d",
        "0",
        "-r",
        str(bench_args["repetitions"]),
        "-o",
        JSON_FLAG,
        "-t",
        str(bench_args["threads"]),
        "-ngl",
        str(bench_args["n_gpu_layers"]),
    ]
    # Without -dev none, a Vulkan build still runs big batches on the GPU.
    command.extend(["-dev", bench_args.get("device") or NO_DEVICE])
    return command


def _bench_quant(parsed: list[dict]) -> str:
    """Return the quant that ``llama-bench`` read from the GGUF file.

    Parameters
    ----------
    parsed : list[dict]
        Parsed bench rows.

    Returns
    -------
    str
        Quant name, or the raw ``model_type`` when it is not a known one.
    """
    model_type = str(parsed[0].get("model_type", ""))
    for label, quant in QUANT_LABELS.items():
        if model_type.endswith(label):
            return quant
    return model_type


def _check_bench(model_id: str, config: dict, parsed, commit: str) -> None:
    """Stop when the GGUF quant or the llama.cpp build is not the pinned one.

    Parameters
    ----------
    model_id : str
        Pair id.
    config : dict
        ``m3.yaml`` mapping.
    parsed : list[dict]
        Parsed bench rows.
    commit : str
        ``build_commit`` printed by ``llama-bench``.

    Raises
    ------
    SystemExit
        The quant or the commit differs from the config.
    """
    quant = _bench_quant(parsed)
    try:
        refuse_mixed_quant([config["quant"], quant])
    except ValueError as exc:
        raise SystemExit(
            f"{model_id} GGUF is {quant!r}, config says {config['quant']}"
        ) from exc
    pin = str(config["llama_commit"])
    if not commit or not pin.startswith(commit):
        raise SystemExit(f"llama-bench commit {commit!r} is not the pin {pin}")


def _parse_bench(stdout: str) -> list[dict]:
    """Parse bench stdout, allowing leading log lines.

    Parameters
    ----------
    stdout : str
        Process stdout.

    Returns
    -------
    list[dict]
        Parsed rows.

    Raises
    ------
    ValueError
        No JSON array is present.
    """
    start = stdout.find("[")
    if start < 0:
        raise ValueError("llama-bench stdout has no JSON array")
    return parse_llama_bench_json(stdout[start:])


def _throughput_row(model_id, pair_role, config, run, parsed) -> list[dict]:
    """Return throughput rows for one loaded model.

    Parameters
    ----------
    model_id : str
        Pair id.
    pair_role : str
        ``base`` or ``adapted``.
    config : dict
        ``m3.yaml`` mapping.
    run : dict
        Backend, device, and offload used.
    parsed : list[dict]
        Parsed bench rows.

    Returns
    -------
    list[dict]
        ``pp512`` and ``tg128`` rows.
    """
    rows = []
    by_test = {row.get("test"): row for row in parsed}
    for test_name, n_prompt, n_gen in (
        (TEST_PP512, config["n_prompt"], 0),
        (TEST_TG128, 0, config["n_gen"]),
    ):
        bench_row = by_test[test_name]
        samples = bench_row["samples_ts"]
        median, low, high = median_range(samples)
        rows.append({
            "id": model_id,
            "pair_role": pair_role,
            "quant": config["quant"],
            "backend": run["backend"],
            "device": run["device"],
            "n_gpu_layers": run["n_gpu_layers"],
            "threads": config["threads"],
            "test": test_name,
            "n_prompt": n_prompt,
            "n_gen": n_gen,
            "repetitions": len(samples),
            "tps_median": median,
            "tps_min": low,
            "tps_max": high,
            "tps_mean": bench_row.get("avg_ts"),
            "tps_stddev": bench_row.get("stddev_ts"),
            "skipped": False,
            "skip_reason": "",
        })
    return rows


def _skip_rows(model_id, pair_role, config, run, reason: str) -> list[dict]:
    """Return skipped throughput rows for one model.

    Parameters
    ----------
    model_id : str
        Pair id.
    pair_role : str
        ``base`` or ``adapted``.
    config : dict
        ``m3.yaml`` mapping.
    run : dict
        Backend, device, and offload.
    reason : str
        Skip reason.

    Returns
    -------
    list[dict]
        Two skip rows.
    """
    rows = []
    for test_name, n_prompt, n_gen in (
        (TEST_PP512, config["n_prompt"], 0),
        (TEST_TG128, 0, config["n_gen"]),
    ):
        rows.append({
            "id": model_id,
            "pair_role": pair_role,
            "quant": config["quant"],
            "backend": run["backend"],
            "device": run["device"],
            "n_gpu_layers": run["n_gpu_layers"],
            "threads": config["threads"],
            "test": test_name,
            "n_prompt": n_prompt,
            "n_gen": n_gen,
            "repetitions": config["repetitions"],
            "tps_median": None,
            "tps_min": None,
            "tps_max": None,
            "tps_mean": None,
            "tps_stddev": None,
            "skipped": True,
            "skip_reason": reason,
        })
    return rows


def _bench_model(bench_args: dict) -> tuple[list[dict], int, str]:
    """Bench one GGUF, stepping down offload after a load failure.

    Parameters
    ----------
    bench_args : dict
        Shared bench settings. ``n_gpu_layers`` is overwritten per try.

    Returns
    -------
    tuple[list[dict], int, str]
        Parsed rows, offload used, and ``build_commit``.

    Raises
    ------
    RuntimeError
        Every offload try failed.
    """
    last_error = "llama-bench failed"
    start = bench_args["n_gpu_layers"]
    steps = [start]
    for step in OFFLOAD_STEPS:
        if step >= 0 and (start < 0 or step < start):
            steps.append(step)
    for n_gpu_layers in steps:
        trial = dict(bench_args)
        trial["n_gpu_layers"] = n_gpu_layers
        if n_gpu_layers == 0:
            trial["device"] = None
        completed = _run_capture(_bench_command(trial))
        if completed.returncode != 0:
            last_error = (completed.stderr or completed.stdout).strip()
            print(f"ngl={n_gpu_layers} failed: {last_error}", file=sys.stderr)
            continue
        try:
            rows = _parse_bench(completed.stdout)
        except (ValueError, json.JSONDecodeError) as exc:
            last_error = str(exc)
            continue
        tests = {row.get("test") for row in rows}
        if TEST_PP512 not in tests or TEST_TG128 not in tests:
            last_error = "llama-bench JSON missing pp512 or tg128"
            continue
        commit = str(rows[0].get("build_commit", ""))
        return rows, n_gpu_layers, commit
    raise RuntimeError(last_error)


def _hardware(config, run, llama_commit: str) -> dict:
    """Return the hardware manifest read from this machine.

    Parameters
    ----------
    config : dict
        ``m3.yaml`` mapping.
    run : dict
        Backend, device, and offload.
    llama_commit : str
        Commit printed by ``llama-bench``, or the config pin.

    Returns
    -------
    dict
        ``hardware_m3.json`` mapping.
    """
    cpu = _first_cim(_cim("Win32_Processor"))
    system = _first_cim(_cim("Win32_ComputerSystem"))
    video = _video_for_igpu(_cim("Win32_VideoController"))
    listing = run.get("device_listing", "")
    vulkan_driver, vulkan_heaps = _vulkan_facts(_vulkaninfo_text())
    vulkan_device = ""
    for line in listing.splitlines():
        if DEVICE_MARK in line:
            vulkan_device = line.strip()
            break
    return {
        "cpu": cpu.get("Name", platform.processor()),
        "cpu_cores": cpu.get("NumberOfCores"),
        "cpu_logical": cpu.get("NumberOfLogicalProcessors"),
        "ram_bytes": system.get("TotalPhysicalMemory"),
        "igpu": video.get("Name"),
        "driver_version": video.get("DriverVersion"),
        "driver_date": _driver_date(video.get("DriverDate")),
        "uma_adapter_ram_bytes": video.get("AdapterRAM"),
        "vulkan_device": vulkan_device,
        "vulkan_driver": vulkan_driver,
        "vulkan_heap_sizes": vulkan_heaps,
        "llama_release": config.get("llama_release"),
        "llama_build": config.get("llama_build"),
        "llama_commit": llama_commit,
        "backend": run["backend"],
        "device": run["device"],
        "threads": config["threads"],
        "quant": config["quant"],
        "n_gpu_layers": run["n_gpu_layers"],
        "power_scheme": _power_scheme(),
        "os": platform.platform(),
    }


def _select_backend(bench: Path, config: dict) -> dict:
    """Return backend, device, and offload from ``--list-devices``.

    Parameters
    ----------
    bench : Path
        ``llama-bench`` executable.
    config : dict
        ``m3.yaml`` mapping.

    Returns
    -------
    dict
        Run backend fields.
    """
    listing = _list_devices(bench)
    device_name = _vulkan_device_name(listing)
    if device_name is None or config["backend"] == BACKEND_CPU:
        return {
            "backend": BACKEND_CPU,
            "device": "cpu",
            "n_gpu_layers": 0,
            "bench_device": None,
            "device_listing": listing,
        }
    return {
        "backend": BACKEND_VULKAN,
        "device": device_name,
        "n_gpu_layers": config["n_gpu_layers"],
        "bench_device": device_name,
        "device_listing": listing,
    }


def _bench_pair(
    config: dict, bench: Path, run: dict
) -> tuple[list[dict], str, dict]:
    """Bench every pair model that has a GGUF file.

    Parameters
    ----------
    config : dict
        ``m3.yaml`` mapping.
    bench : Path
        ``llama-bench`` executable.
    run : dict
        Backend fields, updated with the offload actually used.

    Returns
    -------
    tuple[list[dict], str, dict]
        Throughput rows, llama.cpp commit, and raw ``samples_ts`` by
        model id and test.
    """
    gguf_dir = _resolve(config["gguf_dir"])
    table_rows = []
    samples = {}
    llama_commit = str(config.get("llama_commit", ""))
    for role_key, pair_role in PAIR_ROLES:
        model_id = config["pair"][role_key]
        model_path = _gguf_path(gguf_dir, model_id, config["quant"])
        if not model_path.is_file():
            table_rows.extend(
                _skip_rows(
                    model_id,
                    pair_role,
                    config,
                    run,
                    f"missing {model_path.name}",
                )
            )
            continue
        try:
            parsed, used_ngl, commit = _bench_model({
                "bench": bench,
                "model": model_path,
                "n_prompt": config["n_prompt"],
                "n_gen": config["n_gen"],
                "repetitions": config["repetitions"],
                "threads": config["threads"],
                "n_gpu_layers": run["n_gpu_layers"],
                "device": run["bench_device"],
            })
        except RuntimeError as exc:
            table_rows.extend(
                _skip_rows(model_id, pair_role, config, run, str(exc))
            )
            continue
        _check_bench(model_id, config, parsed, commit)
        run["n_gpu_layers"] = used_ngl
        if used_ngl == 0:
            run["backend"] = BACKEND_CPU
            run["device"] = "cpu"
        llama_commit = commit
        samples[model_id] = {
            row["test"]: row["samples_ts"] for row in parsed if "test" in row
        }
        table_rows.extend(
            _throughput_row(model_id, pair_role, config, run, parsed)
        )
        print(f"{model_id} ngl={used_ngl} backend={run['backend']}")
    return table_rows, llama_commit, samples


def _pair_quant(config: dict) -> str:
    """Return the pair quant, refusing a mixed list.

    Parameters
    ----------
    config : dict
        ``m3.yaml`` mapping.

    Returns
    -------
    str
        Shared quant string.

    Raises
    ------
    SystemExit
        The quant field is mixed or not a string or list.
    """
    quant = config["quant"]
    if isinstance(quant, list):
        try:
            refuse_mixed_quant([str(item) for item in quant])
        except ValueError as exc:
            raise SystemExit(f"quant strings differ: {exc}") from exc
        return str(quant[0])
    if not isinstance(quant, str) or quant == "":
        raise SystemExit("quant must be a string")
    return quant


def _timing_output_dir(args, config: dict) -> Path:
    """Return the time-path artifact directory.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed flags.
    config : dict
        ``m3.yaml`` mapping.

    Returns
    -------
    Path
        ``artifacts/m3_smoke`` when ``--smoke``, else the claim folder.
    """
    if args.smoke:
        return SMOKE_DIR
    return _output_dir(args, config)


def _refuse_split(split: str, smoke: bool) -> str:
    """Return the split to time, refusing ``dev`` without ``--smoke``.

    Parameters
    ----------
    split : str
        Config split, ignored when ``smoke`` is true.
    smoke : bool
        Whether ``--smoke`` was passed.

    Returns
    -------
    str
        ``dev`` or ``devtest``.

    Raises
    ------
    SystemExit
        ``dev`` without ``--smoke``, or an unknown split.
    """
    chosen = DEV_SPLIT if smoke else split
    if chosen == DEV_SPLIT and not smoke:
        raise SystemExit("refuses dev as the claim split unless --smoke")
    if chosen not in (CLAIM_SPLIT, DEV_SPLIT):
        raise SystemExit(f"unsupported split {chosen}")
    return chosen


def _read_hardware(output_dir: Path) -> dict:
    """Return the WP3.1 hardware manifest for this time run.

    Parameters
    ----------
    output_dir : Path
        Claim folder, or ``artifacts/m3`` for a smoke run.

    Returns
    -------
    dict
        Hardware mapping.

    Raises
    ------
    SystemExit
        The folder has no manifest.
    """
    path = output_dir.joinpath(HARDWARE_NAME)
    if not path.is_file():
        raise SystemExit(f"{path} is missing; run --bench-only first")
    return json.loads(path.read_text(encoding="utf-8"))


def _check_gguf(model_path: Path, model_id: str, config: dict) -> None:
    """Stop when a GGUF file is not the one pinned in the config.

    Parameters
    ----------
    model_path : Path
        Quantized GGUF file.
    model_id : str
        Pair id.
    config : dict
        ``m3.yaml`` mapping.

    Raises
    ------
    SystemExit
        The SHA-256 differs from ``gguf_sha256``.
    """
    pin = config["gguf_sha256"][model_id]
    with model_path.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    if digest != pin:
        raise SystemExit(f"{model_path.name} sha256 {digest} is not the pin {pin}")


def _free_port() -> int:
    """Return a free localhost TCP port.

    Returns
    -------
    int
        Port number.
    """
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((HOST, 0))
        return int(sock.getsockname()[1])


def _http_json(url: str, payload: dict | None, timeout: float):
    """Return a JSON HTTP response.

    Parameters
    ----------
    url : str
        Absolute URL.
    payload : dict or None
        POST body, or ``None`` for GET.
    timeout : float
        Seconds.

    Returns
    -------
    dict or list
        Parsed JSON.
    """
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    headers = {} if payload is None else {"Content-Type": "application/json"}
    request = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def _wait_ready(base_url: str, process) -> None:
    """Block until ``/health`` answers or the timeout expires.

    Parameters
    ----------
    base_url : str
        Server origin.
    process
        ``Popen`` handle.

    Raises
    ------
    RuntimeError
        The server exited while loading.
    TimeoutError
        The server did not become ready.
    """
    deadline = time.perf_counter() + READY_TIMEOUT
    health = base_url + HEALTH_PATH
    while time.perf_counter() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"llama-server exited with {process.returncode}")
        try:
            _http_json(health, None, READY_POLL)
            return
        except (OSError, json.JSONDecodeError):
            time.sleep(READY_POLL)
    raise TimeoutError("llama-server did not become ready")


def _server_command(server_args: dict) -> list[str]:
    """Return one ``llama-server`` argument vector.

    Parameters
    ----------
    server_args : dict
        Executable, model, threads, offload, device, context, and port.

    Returns
    -------
    list[str]
        Argument vector.
    """
    return [
        str(server_args["server"]),
        "-m",
        str(server_args["model"]),
        "-c",
        str(server_args["ctx_size"]),
        "-t",
        str(server_args["threads"]),
        "-ngl",
        str(server_args["n_gpu_layers"]),
        "-dev",
        server_args["device"],
        "--host",
        HOST,
        "--port",
        str(server_args["port"]),
        # shortcut: cache and fit stay off so each sentence is an independent
        # prefill at ctx 2048; upgrade if a later pin needs the server defaults.
        "--fit",
        FIT_OFF,
        "--no-cache-prompt",
        # The server also copies every finished prompt to RAM, up to 8 GiB,
        # even with the prompt cache off.
        "--cache-ram",
        "0",
        "-np",
        str(PARALLEL_SLOTS),
    ]


def _complete(base_url: str, prompt: str) -> tuple[dict, float]:
    """POST one prompt and return the body plus HTTP wall milliseconds.

    Parameters
    ----------
    base_url : str
        Server origin.
    prompt : str
        Normalized sentence.

    Returns
    -------
    tuple[dict, float]
        Response body and wall-clock milliseconds.
    """
    url = base_url + COMPLETION_PATH
    last_error = None
    for n_predict in (N_PREDICT_NONE, N_PREDICT_ONE):
        payload = {
            "prompt": prompt,
            "n_predict": n_predict,
            "cache_prompt": False,
            "stream": False,
        }
        started = time.perf_counter()
        try:
            body = _http_json(url, payload, HTTP_TIMEOUT)
        except urllib.error.HTTPError as exc:
            last_error = exc
            continue
        wall_ms = (time.perf_counter() - started) * 1000.0
        return body, wall_ms
    raise RuntimeError(f"/completion refused n_predict 0 and 1: {last_error}")


def _tokenize_count(base_url: str, text: str, add_special: bool) -> int:
    """Return the engine token count for ``text``.

    Parameters
    ----------
    base_url : str
        Server origin.
    text : str
        Normalized sentence.
    add_special : bool
        Whether the server should insert BOS.

    Returns
    -------
    int
        Token count.
    """
    body = _http_json(
        base_url + TOKENIZE_PATH,
        {"content": text, "add_special": add_special},
        HTTP_TIMEOUT,
    )
    return len(body["tokens"])


def _bos_probe(base_url: str, data_manifest: dict) -> dict:
    """Return whether BOS is added on the first English ``dev`` sentence.

    Parameters
    ----------
    base_url : str
        Server origin.
    data_manifest : dict
        Data manifest from ``load_data_config``.

    Returns
    -------
    dict
        Probe id and token counts with and without special tokens.
    """
    joined = load_parallel_split(data_manifest, DEV_SPLIT)
    row = joined[0]
    text = normalize_sentence(row[TEXT_EN_KEY])
    with_special = _tokenize_count(base_url, text, True)
    without_special = _tokenize_count(base_url, text, False)
    return {
        "id": int(row["id"]),
        "n_with_special": with_special,
        "n_without_special": without_special,
        "bos_present": with_special > without_special,
    }


def _start_server(server_args: dict):
    """Start ``llama-server`` and wait until it is ready.

    Parameters
    ----------
    server_args : dict
        Command fields, including ``server`` path.

    Returns
    -------
    tuple
        Process and base URL.
    """
    command = _server_command(server_args)
    base_url = f"http://{HOST}:{server_args['port']}"
    # Keep the log open for the life of the process. Closing it at ready
    # drops the server's stdout handle, which kills llama-server on Windows.
    log = tempfile.TemporaryFile()
    process = subprocess.Popen(
        command,
        cwd=str(Path(server_args["server"]).parent),
        stdout=log,
        stderr=subprocess.STDOUT,
    )
    process._m3_log = log
    try:
        _wait_ready(base_url, process)
        _check_build(base_url, server_args["llama_commit"])
    except BaseException as exc:
        tail = _log_tail(log)
        _stop_server(process)
        if isinstance(exc, (RuntimeError, TimeoutError)):
            raise RuntimeError(f"{exc}: {tail}") from exc
        raise
    return process, base_url


def _log_tail(log) -> str:
    """Return the last lines of a server log.

    Parameters
    ----------
    log
        Open binary file.

    Returns
    -------
    str
        Last lines joined by `` | ``.
    """
    log.seek(0)
    text = log.read().decode("utf-8", errors="replace")
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return " | ".join(lines[-LOG_TAIL_LINES:])


def _check_build(base_url: str, pin: str) -> None:
    """Stop when the running server is not the pinned llama.cpp commit.

    Parameters
    ----------
    base_url : str
        Server origin.
    pin : str
        Full commit from the config.

    Raises
    ------
    SystemExit
        ``build_info`` names another commit.
    """
    build = str(_http_json(base_url + PROPS_PATH, None, HTTP_TIMEOUT)["build_info"])
    commit = build.rpartition("-")[2]
    if not commit or not pin.startswith(commit):
        raise SystemExit(f"llama-server build {build!r} is not the pin {pin}")


def _stop_server(process) -> None:
    """Stop a ``llama-server`` process.

    Parameters
    ----------
    process
        ``Popen`` handle.
    """
    process.terminate()
    try:
        process.wait(timeout=STOP_TIMEOUT)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=STOP_TIMEOUT)
    log = getattr(process, "_m3_log", None)
    if log is not None:
        log.close()


def _warmup(base_url: str) -> None:
    """Discard one prefill of each locked probe sentence.

    Parameters
    ----------
    base_url : str
        Server origin.
    """
    _complete(base_url, PROBE_EN)
    _complete(base_url, PROBE_HE)


def _time_sentence(base_url: str, text: str) -> tuple[float, int, float]:
    """Return prompt_ms, engine tokens, and HTTP wall ms for one sentence.

    Parameters
    ----------
    base_url : str
        Server origin.
    text : str
        Normalized sentence.

    Returns
    -------
    tuple[float, int, float]
        Claim timing, engine prompt tokens, and wall milliseconds.
    """
    body, wall_ms = _complete(base_url, text)
    prompt_ms, prompt_tokens = parse_completion_timings(body)
    return prompt_ms, prompt_tokens, wall_ms


def _registry_row(config: dict, model_id: str) -> dict:
    """Return the tokenizer registry row for ``model_id``.

    Parameters
    ----------
    config : dict
        ``m3.yaml`` mapping.
    model_id : str
        Pair id.

    Returns
    -------
    dict
        Registry row.

    Raises
    ------
    SystemExit
        The id is absent.
    """
    registry = _load_yaml(_resolve(config["tokenizers"]))
    for row in registry.get("tokenizers", []):
        if row.get("id") == model_id:
            return row
    raise SystemExit(f"missing tokenizer {model_id}")


def _m1_counts(adapter, texts: list[str]) -> list[int]:
    """Return M1 adapter counts for normalized ``texts``.

    Parameters
    ----------
    adapter
        Loaded tokenizer adapter.
    texts : list[str]
        Normalized sentences.

    Returns
    -------
    list[int]
        Token counts.
    """
    return [int(count) for count in adapter.count(texts)]


def _column(model_id: str, language: str, suffix: str) -> str:
    """Return a timings parquet column name.

    Parameters
    ----------
    model_id : str
        Pair id.
    language : str
        ``he`` or ``en``.
    suffix : str
        Field suffix.

    Returns
    -------
    str
        Column name.
    """
    return f"{model_id}_{language}_{suffix}"


def _time_model(time_args: dict) -> dict:
    """Time every joined sentence on one loaded model.

    Parameters
    ----------
    time_args : dict
        Server, sentences, M1 counts, and data manifest.

    Returns
    -------
    dict
        Per-language sums, per-sentence columns, and the BOS probe.
    """
    process, base_url = _start_server(time_args["server_args"])
    timed = {
        LANG_EN: {"prompt_tokens": 0, "prompt_ms": 0.0},
        LANG_HE: {"prompt_tokens": 0, "prompt_ms": 0.0},
        "columns": {},
    }
    try:
        timed["bos_probe"] = _bos_probe(base_url, time_args["data_manifest"])
        _warmup(base_url)
        en_texts = time_args["en_texts"]
        he_texts = time_args["he_texts"]
        m1_en = time_args["m1_en"]
        m1_he = time_args["m1_he"]
        model_id = time_args["model_id"]
        series = {
            LANG_EN: {"prompt_tokens": [], "prompt_ms": [], "wall_ms": [], "m1": m1_en},
            LANG_HE: {"prompt_tokens": [], "prompt_ms": [], "wall_ms": [], "m1": m1_he},
        }
        for en_text, he_text in zip(en_texts, he_texts):
            for language, text in ((LANG_EN, en_text), (LANG_HE, he_text)):
                prompt_ms, prompt_tokens, wall_ms = _time_sentence(
                    base_url,
                    text,
                )
                timed[language]["prompt_tokens"] += prompt_tokens
                timed[language]["prompt_ms"] += prompt_ms
                series[language]["prompt_tokens"].append(prompt_tokens)
                series[language]["prompt_ms"].append(prompt_ms)
                series[language]["wall_ms"].append(wall_ms)
        for language in (LANG_EN, LANG_HE):
            timed["columns"][_column(model_id, language, "prompt_tokens")] = (
                series[language]["prompt_tokens"]
            )
            timed["columns"][_column(model_id, language, "prompt_ms")] = (
                series[language]["prompt_ms"]
            )
            timed["columns"][_column(model_id, language, "m1_tokens")] = (
                series[language]["m1"]
            )
            timed["columns"][_column(model_id, language, "wall_ms")] = (
                series[language]["wall_ms"]
            )
    finally:
        _stop_server(process)
    return timed


def _time_rows(model_id, pair_role, timed, hardware, quant) -> list[dict]:
    """Return Hebrew and English time-per-content rows.

    Parameters
    ----------
    model_id : str
        Pair id.
    pair_role : str
        ``base`` or ``adapted``.
    timed : dict
        Per-language sums.
    hardware : dict
        Backend fields.
    quant : str
        Pair quant.

    Returns
    -------
    list[dict]
        English row then Hebrew row.
    """
    n_sentences = timed["n_sentences"]
    ratio = time_ratio(
        timed[LANG_HE]["prompt_ms"],
        timed[LANG_EN]["prompt_ms"],
    )
    rows = []
    for language, ratio_value in ((LANG_EN, ""), (LANG_HE, ratio)):
        prompt_ms_sum = timed[language]["prompt_ms"]
        rows.append({
            "id": model_id,
            "pair_role": pair_role,
            "language": language,
            "n_sentences": n_sentences,
            "prompt_tokens": timed[language]["prompt_tokens"],
            "prompt_ms_sum": prompt_ms_sum,
            "seconds_per_100": seconds_per_100(prompt_ms_sum, n_sentences),
            "time_ratio_he_en": ratio_value,
            "backend": hardware["backend"],
            "quant": quant,
            "label": LABEL_PREFILL,
        })
    return rows


def _git_meta() -> tuple[str, bool]:
    """Return git hash and dirty flag.

    Returns
    -------
    tuple[str, bool]
        ``HEAD`` hash and whether the tree is dirty.
    """
    hash_run = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    dirty_run = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    return hash_run.stdout.strip(), bool(dirty_run.stdout.strip())


def _m1_git_hash() -> str:
    """Return the M1 claim git hash when the frozen meta file exists.

    Returns
    -------
    str
        Hash, or empty.
    """
    if not M1_META_PATH.is_file():
        return ""
    meta = json.loads(M1_META_PATH.read_text(encoding="utf-8"))
    return str(meta.get("git_hash", ""))


def _run_timing(args, config: dict) -> None:
    """Time the pair and write WP3.2 artifacts.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed flags.
    config : dict
        ``m3.yaml`` mapping.
    """
    started = time.perf_counter()
    quant = _pair_quant(config)
    split = _refuse_split(config["split"], args.smoke)
    output_dir = _timing_output_dir(args, config)
    table_path = output_dir.joinpath(TIME_TABLE_NAME)
    # shortcut: time-path freeze is time_per_content_m3.csv, matching the
    # WP3.2 Done-when paragraph; upgrade if the claim lock stays on throughput.
    if not args.smoke and table_path.is_file():
        raise SystemExit(f"{table_path} already exists")
    if not args.smoke and not output_dir.joinpath(THROUGHPUT_NAME).is_file():
        raise SystemExit(f"{output_dir.joinpath(THROUGHPUT_NAME)} is missing")
    hardware = _read_hardware(CLAIM_DIR if args.smoke else output_dir)
    data_manifest = load_data_config(_resolve(config["data"]))
    try:
        joined = load_parallel_split(data_manifest, split)
    except (ValueError, OSError) as exc:
        raise SystemExit(str(exc)) from exc
    if args.smoke:
        joined = joined[:SMOKE_N]
    en_texts = [normalize_sentence(row[TEXT_EN_KEY]) for row in joined]
    he_texts = [normalize_sentence(row[TEXT_HE_KEY]) for row in joined]
    server = _find_file(_resolve(config["llama_dir"]), SERVER_NAME)
    gguf_dir = _resolve(config["gguf_dir"])
    device = hardware.get("device", "cpu")
    if hardware.get("backend") == BACKEND_CPU:
        device = NO_DEVICE
    table_rows = []
    parquet = {"id": [int(row["id"]) for row in joined]}
    skipped = []
    bos_probe = {}
    # Tokenizers and GGUF hashes come first, so a bad file cannot throw away
    # the minutes already spent timing the other model.
    m1_counts = {}
    for role_key, _ in PAIR_ROLES:
        model_id = config["pair"][role_key]
        adapter = load_tokenizer(_registry_row(config, model_id))
        m1_counts[model_id] = (
            _m1_counts(adapter, en_texts),
            _m1_counts(adapter, he_texts),
        )
        model_path = _gguf_path(gguf_dir, model_id, quant)
        if model_path.is_file():
            _check_gguf(model_path, model_id, config)
    for role_key, pair_role in PAIR_ROLES:
        model_id = config["pair"][role_key]
        model_path = _gguf_path(gguf_dir, model_id, quant)
        if not model_path.is_file():
            skipped.append({"id": model_id, "reason": f"missing {model_path.name}"})
            continue
        m1_en, m1_he = m1_counts[model_id]
        try:
            timed = _time_model({
                "server_args": {
                    "server": server,
                    "model": model_path,
                    "ctx_size": config["ctx_size"],
                    "threads": config["threads"],
                    "n_gpu_layers": hardware.get(
                        "n_gpu_layers",
                        config["n_gpu_layers"],
                    ),
                    "device": device if device != "cpu" else NO_DEVICE,
                    "port": _free_port(),
                    "llama_commit": str(config["llama_commit"]),
                },
                "data_manifest": data_manifest,
                "en_texts": en_texts,
                "he_texts": he_texts,
                "m1_en": m1_en,
                "m1_he": m1_he,
                "model_id": model_id,
            })
        except (RuntimeError, OSError, ValueError) as exc:
            skipped.append({"id": model_id, "reason": str(exc)})
            print(f"{model_id} skipped: {exc}", file=sys.stderr)
            continue
        bos_probe[model_id] = timed["bos_probe"]
        timed["n_sentences"] = len(joined)
        table_rows.extend(
            _time_rows(model_id, pair_role, timed, hardware, quant)
        )
        parquet.update(timed["columns"])
        print(f"{model_id} n={len(joined)} backend={hardware.get('backend')}")
    if not table_rows:
        raise SystemExit(f"no model was timed, nothing written: {skipped}")
    output_dir.mkdir(parents=True, exist_ok=True)
    write_timings_parquet(
        output_dir.joinpath(TIMINGS_NAME),
        pd.DataFrame(parquet),
    )
    git_hash, git_dirty = _git_meta()
    parallel = data_manifest["parallel"]
    write_run_meta(
        output_dir.joinpath(META_NAME),
        {
            "git_hash": git_hash,
            "git_dirty": git_dirty,
            "python": sys.version,
            "library_versions": {
                name: version(name) for name in LIBRARY_NAMES
            },
            "seed": config["seed"],
            "split": split,
            "dataset_repo": parallel["repo"],
            "dataset_revision": parallel["revision"],
            "m1_git_hash": _m1_git_hash(),
            "pair": config["pair"],
            "weight_revisions": {
                model_id: _registry_row(config, model_id).get("revision")
                for model_id in config["pair"].values()
            },
            "gguf_sha256": config.get("gguf_sha256"),
            "llama_release": config.get("llama_release"),
            "llama_commit": config.get("llama_commit"),
            "backend": hardware.get("backend"),
            "device": hardware.get("device"),
            "n_gpu_layers": hardware.get("n_gpu_layers"),
            "power_scheme": _power_scheme(),
            "quant": quant,
            "runtime_seconds": time.perf_counter() - started,
            "skipped": skipped,
            "bos_probe": bos_probe,
        },
    )
    # Last, because this file is what freezes the folder.
    write_time_per_content(table_path, table_rows)
    print(f"wrote {output_dir}")


def _run_bench(args, config: dict) -> None:
    """Bench both pair models and write WP3.1 artifacts.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed flags.
    config : dict
        ``m3.yaml`` mapping.
    """
    output_dir = _output_dir(args, config)
    table_path = output_dir.joinpath(THROUGHPUT_NAME)
    if table_path.is_file():
        raise SystemExit(f"{table_path} already exists")
    bench = _find_file(_resolve(config["llama_dir"]), BENCH_NAME)
    run = _select_backend(bench, config)
    table_rows, llama_commit, samples = _bench_pair(config, bench, run)
    output_dir.mkdir(parents=True, exist_ok=True)
    write_run_meta(
        output_dir.joinpath(HARDWARE_NAME),
        _hardware(config, run, llama_commit),
    )
    write_run_meta(output_dir.joinpath(SAMPLES_NAME), samples)
    write_throughput(table_path, table_rows)
    print(f"wrote {output_dir}")


def _m1_ratio(table, model_id: str) -> float:
    """Return the full M1 ``R`` for ``model_id``.

    Parameters
    ----------
    table
        M1 claim table.
    model_id : str
        Pair id.

    Returns
    -------
    float
        Point estimate ``R``.

    Raises
    ------
    SystemExit
        The id is absent, or its ``R`` is empty.
    """
    matched = table.loc[table["id"] == model_id, "R"]
    if matched.empty or pd.isna(matched.iloc[0]):
        raise SystemExit(f"missing M1 R for {model_id}")
    return float(matched.iloc[0])


def _tg_median(throughput, model_id: str) -> tuple[str, float]:
    """Return ``pair_role`` and ``tg128`` median for ``model_id``.

    Parameters
    ----------
    throughput
        Throughput table.
    model_id : str
        Pair id.

    Returns
    -------
    tuple[str, float]
        Pair role and generation median.

    Raises
    ------
    SystemExit
        The ``tg128`` row is missing, skipped, or has no median.
    """
    rows = throughput.loc[
        (throughput["id"] == model_id) & (throughput["test"] == TEST_TG128)
    ]
    if rows.empty:
        raise SystemExit(f"missing {TEST_TG128} row for {model_id}")
    row = rows.iloc[0]
    skipped = row["skipped"]
    if str(skipped).lower() in ("true", "1"):
        raise SystemExit(f"{model_id} {TEST_TG128} skipped: {row['skip_reason']}")
    median = row["tps_median"]
    if pd.isna(median):
        raise SystemExit(f"{model_id} {TEST_TG128} median is missing")
    return str(row["pair_role"]), float(median)


def _run_claims(args, config: dict) -> None:
    """Write the labeled generation estimate from the frozen tables.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed flags.
    config : dict
        ``m3.yaml`` mapping.
    """
    output_dir = _output_dir(args, config)
    generation_path = output_dir.joinpath(GENERATION_NAME)
    # shortcut: claims-only freeze is generation_m3.csv; upgrade if a
    # later lock names a different file.
    if generation_path.is_file():
        raise SystemExit(f"{generation_path} already exists")
    throughput_path = output_dir.joinpath(THROUGHPUT_NAME)
    time_path = output_dir.joinpath(TIME_TABLE_NAME)
    if not throughput_path.is_file():
        raise SystemExit(f"{throughput_path} is missing")
    if not time_path.is_file():
        raise SystemExit(f"{time_path} is missing")
    m1_table = pd.read_csv(
        _resolve(config["m1_table"]),
        float_precision=EXACT_FLOATS,
    )
    throughput = pd.read_csv(throughput_path, float_precision=EXACT_FLOATS)
    l_en = config["l_en"]
    rows = []
    for role_key, _pair_role in PAIR_ROLES:
        model_id = config["pair"][role_key]
        pair_role, tg_median = _tg_median(throughput, model_id)
        ratio = _m1_ratio(m1_table, model_id)
        hebrew_tokens, english_seconds, hebrew_seconds = generation_estimate(
            l_en,
            ratio,
            tg_median,
        )
        rows.append({
            "id": model_id,
            "pair_role": pair_role,
            "R": ratio,
            "l_en": l_en,
            "hebrew_tokens": hebrew_tokens,
            "tg_tps_median": tg_median,
            "english_seconds": english_seconds,
            "hebrew_seconds": hebrew_seconds,
            "label": LABEL_ESTIMATE,
        })
    write_generation(generation_path, rows)
    print(f"wrote {generation_path}")


def main() -> None:
    """Bench, time, or estimate the pair and write the matching artifacts."""
    args = _parse_args()
    config = _load_yaml(_resolve(args.config))
    if args.bench_only:
        _run_bench(args, config)
        return
    if args.claims_only:
        _run_claims(args, config)
        return
    _run_timing(args, config)


if __name__ == "__main__":
    main()
