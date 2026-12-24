"""Extra WP3.2 checks on the time path of the M3 runner.

``llama-server``, FLORES, and the tokenizers are replaced by stand-ins.
Nothing here starts llama.cpp, needs Windows, or uses the network.

Tests
-----
test_smoke_times_eight_ids_and_writes_the_tables
    Eight ids, English before Hebrew, engine counts beside M1 counts,
    and sums that match the parquet.
test_no_timed_model_writes_nothing
    A run in which both servers fail exits non-zero and does not freeze
    the folder.
test_one_failed_model_keeps_the_other
    A bad response on the second model keeps the first model's rows.
test_wrong_gguf_hash_stops_before_any_server
    A GGUF that is not the pinned file stops the run.
test_dead_server_is_noticed_at_once
    A server that exits while loading does not wait for the timeout, and
    its last log line is in the error.
test_failed_start_stops_the_server
    A dropped connection or a wrong build does not leave a server running.
test_server_command_keeps_no_prompt_copies
    The prompt cache and the RAM copies of old prompts are both off.
test_smoke_and_bench_only_are_exclusive
    The two flags together are refused.
test_timings_parquet_refuses_any_text
    A string column under another name is refused too.
test_time_ratio_is_hebrew_over_english
    30 ms over 10 ms is 3.
"""

import hashlib
import importlib.util
import json
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd
import pytest
import yaml

from hebtax.report import write_timings_parquet
from hebtax.timing import time_ratio

ROOT = Path(__file__).resolve().parent.parent
GGUF_BYTES = b"gguf"
PIDS = ("mistral_7b_v0_1", "dictalm_2_0")


def _load_runner():
    spec = importlib.util.spec_from_file_location(
        "run_m3_timing", ROOT.joinpath("scripts", "run_m3_timing.py")
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _Adapter:
    def count(self, texts):
        return [len(text.split()) for text in texts]


@pytest.fixture
def runner(tmp_path, monkeypatch):
    """Return the runner module wired to stand-ins and temp folders."""
    module = _load_runner()
    out = tmp_path.joinpath("out")
    out.mkdir()
    out.joinpath("throughput_m3.csv").write_text("id\n", encoding="utf-8")
    out.joinpath("hardware_m3.json").write_text(
        json.dumps({"backend": "vulkan", "device": "Vulkan0", "n_gpu_layers": -1}),
        encoding="utf-8",
    )
    tmp_path.joinpath(module.SERVER_NAME).write_bytes(b"")
    config = yaml.safe_load(
        ROOT.joinpath("configs", "m3.yaml").read_text(encoding="utf-8")
    )
    config["llama_dir"] = config["gguf_dir"] = str(tmp_path)
    config["output_dir"] = str(out)
    for model_id in PIDS:
        tmp_path.joinpath(f"{model_id}-Q4_K_M.gguf").write_bytes(GGUF_BYTES)
        config["gguf_sha256"][model_id] = hashlib.sha256(GGUF_BYTES).hexdigest()
    rows = [
        {"id": i, "text_en": f"en {i}", "text_he": f"he a b {i}"}
        for i in range(12)
    ]
    module.prompts = []
    module.config = config
    module.out = out

    def complete(base_url, prompt):
        module.prompts.append(prompt)
        n_tokens = len(prompt.split()) + 1
        timings = {"prompt_n": n_tokens, "prompt_ms": 10.0 * n_tokens}
        return {"timings": timings, "tokens_evaluated": 999}, 1.0

    def run(*flags):
        path = tmp_path.joinpath("m3.yaml")
        path.write_text(yaml.safe_dump(module.config), encoding="utf-8")
        monkeypatch.setattr(sys, "argv", ["run", "--config", str(path), *flags])
        module.main()

    module.run = run
    module.SMOKE_DIR = tmp_path.joinpath("smoke")
    module.CLAIM_DIR = out
    monkeypatch.setattr(module, "load_parallel_split", lambda *_: rows)
    monkeypatch.setattr(module, "load_tokenizer", lambda row: _Adapter())
    monkeypatch.setattr(module, "_power_scheme", lambda: "Balanced")
    monkeypatch.setattr(module, "_start_server", lambda args: (None, "url"))
    monkeypatch.setattr(module, "_stop_server", lambda process: None)
    monkeypatch.setattr(
        module, "_tokenize_count", lambda url, text, special: 5 + special
    )
    monkeypatch.setattr(module, "_complete", complete)
    return module


def test_smoke_times_eight_ids_and_writes_the_tables(runner):
    runner.run("--smoke")
    table = pd.read_csv(runner.SMOKE_DIR.joinpath("time_per_content_m3.csv"))
    frame = pd.read_parquet(
        runner.SMOKE_DIR.joinpath("timings_per_sentence.parquet")
    )
    meta = json.loads(
        runner.SMOKE_DIR.joinpath("run_meta.json").read_text(encoding="utf-8")
    )
    assert list(frame["id"]) == list(range(8))
    # Two warmup probes, then English before Hebrew for each id.
    assert runner.prompts[2:6] == ["en 0", "he a b 0", "en 1", "he a b 1"]
    assert set(frame["dictalm_2_0_he_m1_tokens"]) == {4}
    assert set(frame["dictalm_2_0_he_prompt_tokens"]) == {5}
    assert list(table["language"]) == ["en", "he", "en", "he"]
    assert list(table["prompt_ms_sum"]) == [240.0, 400.0, 240.0, 400.0]
    assert list(table["seconds_per_100"]) == [3.0, 5.0, 3.0, 5.0]
    assert table["time_ratio_he_en"].isna().tolist() == [True, False] * 2
    assert table["time_ratio_he_en"][1] == pytest.approx(5 / 3)
    assert meta["split"] == "dev"
    assert all(meta["bos_probe"][model_id]["bos_present"] for model_id in PIDS)
    assert not runner.out.joinpath("time_per_content_m3.csv").exists()


def test_no_timed_model_writes_nothing(runner, monkeypatch):
    def fail(args):
        raise RuntimeError("no memory")

    monkeypatch.setattr(runner, "_start_server", fail)
    before = sorted(path.name for path in runner.out.iterdir())
    with pytest.raises(SystemExit, match="no memory"):
        runner.run()
    assert sorted(path.name for path in runner.out.iterdir()) == before


def test_one_failed_model_keeps_the_other(runner, monkeypatch):
    good = runner._complete

    def complete(base_url, prompt):
        # 2 warmup probes and 24 sentences belong to the first model.
        if len(runner.prompts) >= 26:
            return {}, 1.0
        return good(base_url, prompt)

    monkeypatch.setattr(runner, "_complete", complete)
    runner.run()
    table = pd.read_csv(runner.out.joinpath("time_per_content_m3.csv"))
    meta = json.loads(
        runner.out.joinpath("run_meta.json").read_text(encoding="utf-8")
    )
    assert set(table["id"]) == {"mistral_7b_v0_1"}
    assert [row["id"] for row in meta["skipped"]] == ["dictalm_2_0"]


def test_wrong_gguf_hash_stops_before_any_server(runner):
    runner.config["gguf_sha256"]["dictalm_2_0"] = "0" * 64
    with pytest.raises(SystemExit, match="is not the pin"):
        runner.run()
    assert runner.prompts == []
    assert not runner.out.joinpath("time_per_content_m3.csv").exists()


@pytest.fixture
def popen(monkeypatch):
    """Return a runner whose server is a small Python process."""
    module = _load_runner()
    module.started = []
    module.code = "import time; time.sleep(60)"
    real_popen = subprocess.Popen

    def start(command, **kwargs):
        module.started.append(real_popen(command, **kwargs))
        return module.started[-1]

    monkeypatch.setattr(
        module, "_server_command", lambda args: [sys.executable, "-c", module.code]
    )
    monkeypatch.setattr(module.subprocess, "Popen", start)
    module.args = {"server": sys.executable, "port": 9, "llama_commit": "7b923e60af"}
    yield module
    for process in module.started:
        process.kill()
        process.wait()


def test_dead_server_is_noticed_at_once(popen):
    popen.code = "print('no such device'); raise SystemExit(3)"
    started = time.perf_counter()
    with pytest.raises(RuntimeError, match="exited with 3: no such device"):
        popen._start_server(popen.args)
    assert time.perf_counter() - started < 30


@pytest.mark.parametrize("case", ["dropped", "wrong build"])
def test_failed_start_stops_the_server(popen, monkeypatch, case):
    def answer(url, payload, timeout):
        if case == "dropped":
            raise ConnectionResetError("closed")
        return {"build_info": "b1-abcdef012"}

    monkeypatch.setattr(popen, "_http_json", answer)
    monkeypatch.setattr(popen, "READY_TIMEOUT", 1)
    with pytest.raises((RuntimeError, SystemExit)):
        popen._start_server(popen.args)
    assert popen.started[0].poll() is not None


def test_server_command_keeps_no_prompt_copies():
    command = _load_runner()._server_command({
        "server": "s", "model": "m", "ctx_size": 2048, "threads": 8,
        "n_gpu_layers": -1, "device": "Vulkan0", "port": 1,
    })
    assert "--no-cache-prompt" in command
    assert command[command.index("--cache-ram") + 1] == "0"


def test_smoke_and_bench_only_are_exclusive(runner):
    with pytest.raises(SystemExit):
        runner.run("--smoke", "--bench-only")


def test_timings_parquet_refuses_any_text(tmp_path):
    frame = pd.DataFrame({"id": [1], "sentence": ["x"]})
    with pytest.raises(ValueError):
        write_timings_parquet(tmp_path.joinpath("t.parquet"), frame)


def test_time_ratio_is_hebrew_over_english():
    assert time_ratio(30.0, 10.0) == 3.0
