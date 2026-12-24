"""Run M3 llama-bench throughput and write the hardware manifest.

WP3.1 implements ``--bench-only``. FLORES timing is WP3.2. The claim
folder is frozen once ``throughput_m3.csv`` exists.

Functions
---------
main
    Parse arguments, refuse illegal runs, bench, and write artifacts.
"""

import argparse
import json
import platform
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
# shortcut: src is inserted because this file is run directly; remove once the package install is the run path.
sys.path.insert(0, str(ROOT / "src"))

from hebtax.report import write_run_meta, write_throughput  # noqa: E402
from hebtax.timing import (  # noqa: E402
    TEST_PP512,
    TEST_TG128,
    median_range,
    parse_llama_bench_json,
    refuse_mixed_quant,
)

BENCH_NAME = "llama-bench.exe"
HARDWARE_NAME = "hardware_m3.json"
THROUGHPUT_NAME = "throughput_m3.csv"
SAMPLES_NAME = "throughput_samples_m3.json"
PAIR_ROLES = (("base_id", "base"), ("adapted_id", "adapted"))
DEVICE_MARK = "780M"
BACKEND_VULKAN = "vulkan"
BACKEND_CPU = "cpu"
OFFLOAD_STEPS = (-1, 24, 16, 8, 0)
JSON_FLAG = "json"
NO_DEVICE = "none"
QUANT_LABELS = {"Q4_K - Medium": "Q4_K_M"}
VULKANINFO_TIMEOUT = 60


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
        ``config``, ``bench_only``, and ``output_dir``.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--bench-only", action="store_true")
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


def main() -> None:
    """Bench both pair models and write WP3.1 artifacts."""
    args = _parse_args()
    if not args.bench_only:
        raise SystemExit("WP3.1 requires --bench-only")
    config = _load_yaml(_resolve(args.config))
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


if __name__ == "__main__":
    main()
