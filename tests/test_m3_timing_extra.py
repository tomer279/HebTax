"""Extra WP3.1 checks on the bench runner and the setup script.

``llama-bench`` and the machine probes are replaced by stand-ins. Nothing
here starts llama.cpp, needs Windows, or uses the network.

Tests
-----
test_table_uses_median_not_mean_and_keeps_raw_samples
    The CSV headline is the median of ``samples_ts``, and the raw
    samples are written.
test_missing_780m_runs_with_no_gpu_device
    A listing without the 780M uses ``backend=cpu`` and ``-dev none``.
test_cpu_after_failed_offload_runs_with_no_gpu_device
    After every GPU offload fails, the CPU retry uses ``-dev none``.
test_config_backend_cpu_is_honored
    ``backend: cpu`` in the config forces the CPU path.
test_offload_only_steps_down
    A later model starts from the offload the first model used.
test_wrong_gguf_quant_or_build_writes_nothing
    A Q5 GGUF, a foreign commit, or an empty commit writes no artifacts.
test_existing_table_is_frozen
    A second claim run leaves the existing folder unchanged.
test_manifest_driver_date_and_heaps
    CIM ``/Date(ms)/`` becomes ``YYYY-MM-DD``, and heap sizes come from
    the 780M block.
test_interrupted_quantize_leaves_no_final_file
    A killed quantize does not leave a cut GGUF under the final name.
"""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
LISTING = (
    "Available devices:\n"
    "  Vulkan0: AMD Radeon 780M Graphics (17834 MiB, 16942 MiB free)\n"
)
COMMIT = "7b923e60a"
VULKANINFO = """\
GPU0:
\tdeviceName        = Other GPU
\tdriverInfo = other
memoryHeaps: count = 1
\tmemoryHeaps[0]:
\t\tsize   = 111 (0x6f) (111.00 B)
GPU1:
\tdeviceName        = AMD Radeon 780M Graphics
\tdriverInfo = 26.12.1 (LLPC)
memoryHeaps: count = 2
\tmemoryHeaps[0]:
\t\tsize   = 222 (0xde) (222.00 B)
\t\tbudget = 200 (0xc8) (200.00 B)
\tmemoryHeaps[1]:
\t\tsize   = 333 (0x14d) (333.00 B)
"""


def _load(name):
    spec = importlib.util.spec_from_file_location(
        name, ROOT.joinpath("scripts", f"{name}.py")
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _bench_text(commit=COMMIT, model_type="llama 7B Q4_K - Medium"):
    shared = {"build_commit": commit, "model_type": model_type}
    return json.dumps([
        {**shared, "n_prompt": 512, "n_gen": 0, "avg_ts": 31.0,
         "stddev_ts": 9.0, "samples_ts": [10.0, 40.0, 30.0, 35.0, 40.0]},
        {**shared, "n_prompt": 0, "n_gen": 128, "avg_ts": 3.0,
         "stddev_ts": 1.0, "samples_ts": [1.0, 2.0, 3.0, 4.0, 5.0]},
    ])


@pytest.fixture
def bench(tmp_path, monkeypatch):
    """Return a runner whose llama-bench calls go to ``answer(ngl, model)``."""
    module = _load("run_m3_timing")
    config = yaml.safe_load(
        ROOT.joinpath("configs", "m3.yaml").read_text(encoding="utf-8")
    )
    config["llama_dir"] = str(tmp_path)
    config["gguf_dir"] = str(tmp_path)
    config["output_dir"] = str(tmp_path.joinpath("out"))
    tmp_path.joinpath(module.BENCH_NAME).write_bytes(b"")
    for model_id in config["pair"].values():
        tmp_path.joinpath(f"{model_id}-Q4_K_M.gguf").write_bytes(b"")

    class Bench:
        listing = LISTING
        commands = []
        out = tmp_path.joinpath("out")

        @staticmethod
        def answer(ngl, model):
            return 0, _bench_text()

        def run(self, *flags):
            path = tmp_path.joinpath("m3.yaml")
            path.write_text(yaml.safe_dump(self.config), encoding="utf-8")
            monkeypatch.setattr(
                sys, "argv",
                ["run", "--config", str(path), "--bench-only", *flags],
            )
            module.main()
            return pd.read_csv(self.out.joinpath("throughput_m3.csv"))

        def ngls(self):
            return [c[c.index("-ngl") + 1] for c in self.commands]

    state = Bench()
    state.config = config
    state.commands = []

    def fake_capture(command):
        if "--list-devices" in command:
            return subprocess.CompletedProcess(command, 0, state.listing, "")
        if "-ngl" not in command:
            return subprocess.CompletedProcess(command, 0, "", "")
        state.commands.append(command)
        code, text = state.answer(
            int(command[command.index("-ngl") + 1]),
            command[command.index("-m") + 1],
        )
        return subprocess.CompletedProcess(command, code, text, "log line")

    monkeypatch.setattr(module, "_run_capture", fake_capture)
    monkeypatch.setattr(module, "_cim", lambda name: {})
    if hasattr(module, "_vulkaninfo_text"):
        monkeypatch.setattr(module, "_vulkaninfo_text", lambda: VULKANINFO)
    return state


def _device(command):
    return command[command.index("-dev") + 1] if "-dev" in command else None


def test_table_uses_median_not_mean_and_keeps_raw_samples(bench) -> None:
    table = bench.run()
    assert table["test"].tolist() == ["pp512", "tg128"] * 2
    assert table["tps_median"].tolist() == [35.0, 3.0] * 2
    assert table["tps_mean"].tolist() == [31.0, 3.0] * 2
    assert {_device(command) for command in bench.commands} == {"Vulkan0"}
    samples = json.loads(
        bench.out.joinpath("throughput_samples_m3.json").read_text("utf-8")
    )
    assert samples["dictalm_2_0"]["pp512"] == [10.0, 40.0, 30.0, 35.0, 40.0]


def test_missing_780m_runs_with_no_gpu_device(bench) -> None:
    bench.listing = "Available devices:\n"
    table = bench.run()
    assert set(table["backend"]) == {"cpu"}
    assert {_device(command) for command in bench.commands} == {"none"}


def test_cpu_after_failed_offload_runs_with_no_gpu_device(bench) -> None:
    bench.answer = lambda ngl, model: (0 if ngl == 0 else 1, _bench_text())
    table = bench.run()
    assert set(table["backend"]) == {"cpu"}
    assert _device(bench.commands[-1]) == "none"


def test_config_backend_cpu_is_honored(bench) -> None:
    bench.config["backend"] = "cpu"
    assert set(bench.run()["backend"]) == {"cpu"}


def test_offload_only_steps_down(bench) -> None:
    bench.answer = lambda ngl, model: (
        (0 if ngl == 24 and "mistral" in model else 1), _bench_text()
    )
    table = bench.run()
    assert bench.ngls() == ["-1", "24", "24", "16", "8", "0"]
    assert table["skipped"].tolist() == [False, False, True, True]


@pytest.mark.parametrize("change", [
    {"model_type": "llama 7B Q5_K - Medium"},
    {"commit": "deadbeef0"},
    {"commit": ""},
])
def test_wrong_gguf_quant_or_build_writes_nothing(bench, change) -> None:
    bench.answer = lambda ngl, model: (0, _bench_text(**change))
    with pytest.raises(SystemExit):
        bench.run()
    assert not bench.out.exists()


def test_existing_table_is_frozen(bench) -> None:
    bench.run()
    before = {p.name: p.read_bytes() for p in bench.out.iterdir()}
    bench.commands.clear()
    with pytest.raises(SystemExit):
        bench.run()
    assert bench.commands == []
    assert before == {p.name: p.read_bytes() for p in bench.out.iterdir()}


def test_manifest_driver_date_and_heaps() -> None:
    module = _load("run_m3_timing")
    assert module._driver_date("/Date(1797120000000)/") == "2026-12-13"
    assert module._driver_date(None) == ""
    assert module._vulkan_facts(VULKANINFO) == ("26.12.1 (LLPC)", [222, 333])
    assert module._vulkan_facts("") == ("", [])


def test_interrupted_quantize_leaves_no_final_file(tmp_path, monkeypatch) -> None:
    module = _load("setup_m3")
    f16 = tmp_path.joinpath("m-f16.gguf")
    q4 = tmp_path.joinpath("m-Q4_K_M.gguf")
    f16.write_bytes(b"full")
    paths = {"convert": "c", "quantize": "q", "weights": "w",
             "f16": f16, "q4": q4}

    def cut(command):
        Path(command[2]).write_bytes(b"cut")
        raise SystemExit("killed")

    monkeypatch.setattr(module, "_run", cut)
    with pytest.raises(SystemExit):
        module._convert_and_quantize(paths, "Q4_K_M")
    assert not q4.exists()
    monkeypatch.setattr(
        module, "_run", lambda command: Path(command[2]).write_bytes(b"ok")
    )
    module._convert_and_quantize(paths, "Q4_K_M")
    assert q4.read_bytes() == b"ok"
