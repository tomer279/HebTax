# Milestone 3 Walkthrough — Wall time on the Radeon 780M

**Status:** CLOSED (walkthrough closed 2026-12-24)
**Plan reference:** `plan.md`, section "M3: Wall Time on My Own Hardware (Radeon 780M)"
**This file is the lock.** There is no `ASSUMPTIONS.md`. When a later step
asks for the milestone's assumptions, read this file.

M0 froze the registry, the data pins, the measurement contract, and H1–H4.
M1 froze the FLORES+ `devtest` headline table in `artifacts/m1_final/` and
`docs/m1_results.md`. M2 froze domain, cost, context, and scenario tables
in `artifacts/m2_final/` and `docs/m2_results.md`. M3 measures whether the
token tax is also a time tax on this mini PC, for one same-size base vs
Hebrew-adapted pair.

---

## 0. Goal and exit

### Goal

Leave `artifacts/m3/` with a hardware manifest, a throughput table, and a
time-per-content table, plus `docs/m3_results.md`. The headline unit is
seconds per 100 FLORES `devtest` sentences, Hebrew vs English, for each
model in the pair.

### Exit checklist

- [x] `configs/m3.yaml` — pair ids, quant, llama.cpp pin, seed, paths
- [x] `artifacts/m3/hardware_m3.json` — CPU, RAM, UMA, driver, llama.cpp
      commit, backend, threads, quantization, power mode
- [x] `artifacts/m3/throughput_m3.csv` — prompt-processing and generation
      tokens/s, median and range, ≥ 5 repetitions
- [x] `artifacts/m3/time_per_content_m3.csv` — prefill seconds per 100
      sentences, Hebrew and English, per model
- [x] `artifacts/m3/generation_m3.csv` — labeled generation-time estimate
- [x] `artifacts/m3/timings_per_sentence.parquet` — ids and timings, no text
- [x] `artifacts/m3/run_meta.json` — git hash, library versions, revisions,
      llama.cpp pin, GGUF hashes, seed, runtime
- [x] `docs/m3_results.md` — claim checklist, backend label, what the
      tables do not say
- [x] `py -3 -m pytest -q` green
- [x] This walkthrough's close log has one entry per WP

### Proving check

`py -3 scripts/run_m3_timing.py --config configs/m3.yaml` writes
`artifacts/m3/` and exits 0. A second run against the same folder exits
non-zero. `--smoke` writes `artifacts/m3_smoke/` from the first 8 `dev`
ids and is not a claim.

If the pair cannot load at the locked quantization, M3 still writes the
hardware manifest and a throughput table for every model that loaded, and
`docs/m3_results.md` reports "no pair available" for the time-per-content
claim.

---

## 1. Out of scope

| Belongs to | What |
|---|---|
| M0 | Registry pins, pair check, protocol, guesses. M3 does not edit them. |
| M1 | Headline FLORES table, CIs, H1–H4, ablations. M3 reads `artifacts/m1_final/` and does not overwrite it. |
| M2 | Domain slices, prices, cost, context, scenario. M3 does not overwrite `artifacts/m2_final/`. |
| Stretch | Quality, bits-per-character, tokenizer training, other scripts, a web page |
| Nowhere in M3 | "DictaLM is faster" in general; any quality claim; chat-template latency; ranking models |

A model that does not load is a skip with a reason in the tables and in
the close log. Native Wikipedia and M2 domain passages stay closed.
Guesses in `docs/PROTOCOL.md` stay as committed.

---

## 2. Decisions locked

The plan is silent on these. They are the contract. M0 locks in
`docs/milestone_0_walkthrough.md` §2, M1 locks in
`docs/milestone_1_walkthrough.md` §2, M2 locks in
`docs/milestone_2_walkthrough.md` §2, and `docs/PROTOCOL.md` still apply.

| Topic | Lock |
|---|---|
| M2 precondition | WP2.3 is closed and `artifacts/m2_final/` is the claim folder before WP3.2 times FLORES. WP3.1 may install llama.cpp, convert GGUF, and run `llama-bench` earlier. |
| Pair rule | Plan: Qwen3-1.7B vs DictaLM-3.0-1.7B only if WP0.2 shows their tokenizers differ. `configs/pair_check.yaml` marks `dictalm_3_0_1_7b` / `qwen3_1_7b` as `identical: true`. That pair is out. |
| Claim pair | `mistral_7b_v0_1` vs `dictalm_2_0`. Same size, same Mistral-7B-v0.1 architecture, tokenizers differ (`added: 1152`, `identical: false`). Base checkpoint flavor stays the M0 pins: `mistralai/Mistral-7B-v0.1` at `27d67f1b5f57dc0953326b2601d68371d40ea8da` and `dicta-il/dictalm2.0` at `f8ab3208e95a7b44a9a2fbb9bbbdd8ea11be509d`. Instruct and Thinking checkpoints are unused. |
| Other pairs | DictaLM 3.0 24B and 12B stay out. The 12B pair is regular-identical; the 24B pair does not fit this iGPU as a same-size claim pair. The 1.7B pair is not timed as a tokenizer comparison. |
| Why not official Dicta GGUF alone | `dicta-il/dictalm2.0-GGUF` publishes F16 and Q4_K_M (repo SHA `3a46db021e604287369f98759cb1b39f92518105` on 2026-12-24). Mistral did not publish an official GGUF for Mistral-7B-v0.1. Community quants (TheBloke and others) stay unused. Both sides of the pair are converted from the M0-pinned base weights with one llama.cpp converter, so the quant recipe matches. |
| Weights | WP3.1 downloads the two pinned base checkpoints. M0/M1/M2 cached tokenizer files only. GGUF and weights stay under `data/m3/` (gitignored). Git gets hashes, not weights. |
| Quantization | `Q4_K_M` for both models. The runner refuses a pair whose GGUF quant strings differ. |
| Convert path | F16 GGUF via `convert_hf_to_gguf.py` at the pinned llama.cpp commit, then `llama-quantize` to `Q4_K_M`. Record converter commit, command lines, and SHA-256 of each GGUF. |
| llama.cpp | Official Windows Vulkan zip from `ggml-org/llama.cpp` releases. WP3.1 pins the release tag and the commit printed by `llama-bench`. Starting observation on 2026-12-24: latest tagged release `v1.2.0`; nightly `bNNNN` zips also exist. The pin is whichever zip WP3.1 actually downloads. A source build is unused: this machine has no CMake and no Visual Studio. |
| Backend | Vulkan. `llama-bench --list-devices` must show the 780M. The claim run passes that device explicitly. If Vulkan fails to start or the 780M is absent, the run uses the CPU backend and every table carries `backend=cpu`. |
| Offload | Claim path: all layers on the selected device (`n_gpu_layers = -1` or the llama.cpp equivalent). If a model loads only with partial offload, record `n_gpu_layers` and still run, with that value in every table. If one side of the pair cannot load at `Q4_K_M`, the time-per-content claim is "no pair available". Do not drop one side to a different quant. |
| Threads | 8, the physical core count of this CPU. Record logical processors (16) in the hardware manifest. |
| Power | Record the active Windows power scheme at run time. Starting observation: `Balanced`. Do not change the scheme for the claim run. |
| Hardware re-read | WP3.1 writes the manifest from the machine at run time. §3 is a starting observation, not the claim record. Windows `AdapterRAM` reports 3 GiB; the manifest also records Vulkan heap sizes when `vulkaninfo` prints them. |
| Import the contract | M3 calls `hebtax.protocol.normalize_sentence` and `hebtax.data.load_parallel_split`. It does not copy them. |
| Who normalizes | The runner normalizes. llama.cpp tokenizes the string it is given. Claim path: NFC via `normalize_sentence`. |
| Claim split | `devtest`. The runner refuses `dev` as the claim split unless `--smoke`. |
| Alignment | Same as M1: join `heb_Hebr` and `eng_Latn` on `id`, sort by `id` ascending. A missing id stops the run. |
| Sentence unit | One FLORES sentence per prefill. No concatenation. No chat template. |
| BOS / special tokens | llama.cpp uses the GGUF tokenizer metadata. M3 does not add a chat template. The run records whether a BOS id is present on a probe encode of one English `dev` sentence. Prefill time includes whatever tokens the engine actually processes. `timings_per_sentence.parquet` stores those engine token counts next to the M1 adapter counts. A BOS difference is a finding in `docs/m3_results.md`, not a silent correction. |
| WP3.1 tests | `llama-bench` defaults: prompt `pp512`, generation `tg128`, depth 0. `-r 5` or more. JSON stdout (`-o json`). Warmup stays at the llama-bench default (on). |
| Throughput summary | Median and range (min, max) of `samples_ts`. llama-bench mean and stddev are stored and are not the headline. |
| WP3.2 timing | `llama-server` `/completion` with `n_predict = 0` when the server accepts it; otherwise `n_predict = 1` and the generated token is discarded. The claim number is `timings.prompt_ms`. Wall-clock of the HTTP request is stored and is not the headline. |
| Warmup WP3.2 | One discarded prefill of a fixed non-FLORES probe (`הילד הלך לבית הספר.` / `The child went to school.`) after the server is ready, before the first timed sentence. |
| Headline | `seconds_per_100 = (Σ prompt_ms / 1000) × 100 / n_sentences`, separately for Hebrew and English, per model. Also write the Hebrew/English time ratio of those two sums. |
| Order | Ids ascending. For each id, English then Hebrew, so a thermal drift hits both languages. One model fully finished before the next model loads. |
| Context size | 2048. FLORES sentences fit. |
| Generation estimate | `hebrew_tokens = L_en × R`, `seconds = hebrew_tokens / tg_median`. `L_en = 200`, matching M2 `L_out`. `R` is the M1 point estimate from `artifacts/m1_final/table_m1.csv` for that model's tokenizer. English estimate uses `L_en / tg_median`. Every row is labeled `estimate`. This is not a measured Hebrew answer. |
| R values used | `mistral_7b_v0_1` `R = 3.409008`; `dictalm_2_0` `R = 1.529853`. WP3.3 copies the full CSV floats. |
| Frozen folder | `--bench-only` refuses when `artifacts/m3/throughput_m3.csv` already exists. The time path refuses when `artifacts/m3/time_per_content_m3.csv` already exists, and writes into the same claim folder without deleting the throughput table. `--claims-only` refuses when `artifacts/m3/generation_m3.csv` already exists, and writes into the same claim folder without deleting the throughput or time-per-content tables. A rerun uses a new folder named on the command line. |
| Smoke | `--smoke` forces split `dev`, times the first 8 joined ids, and writes `artifacts/m3_smoke/`. It does not write `artifacts/m3/`. Smoke numbers are not claims. |
| No text in git | Timing parquet has `id` and numeric columns only. FLORES text stays in the local cache. |
| Parser fixtures | Saved `llama-bench` JSON and one saved `/completion` timings object under `tests/fixtures/m3/`. Unit tests do not start llama.cpp and do not open FLORES. |
| Secrets | `HF_TOKEN` from the environment. Never written to config, artifacts, or docs. |
| Dependencies | Added in the WP that imports them. Prefer the standard library for HTTP to `llama-server`. No `llama-cpp-python` unless a later close log records why the server path failed. |

**2026-12-24, walkthrough lock.** The 1.7B pair is out because WP0.2
found identical tokenizers. M3 uses Mistral-7B-v0.1 vs DictaLM 2.0 at
`Q4_K_M`, converted locally from the M0 pins.

**2026-12-24, walkthrough lock.** Windows reports 3 GiB of adapter
memory for the 780M. A `Q4_K_M` 7B file is about 4.4 GB. Whether full
offload works is a WP3.1 measurement, not a walkthrough assumption.

---

## 3. What M3 inherits

Pair facts, from `configs/pair_check.yaml`:

| id | pair_with | identical | M3 consequence |
|---|---|---|---|
| `dictalm_2_0` | `mistral_7b_v0_1` | false | claim pair |
| `dictalm_3_0_24b` | `mistral_small_3_1` | false (`identical_regular: true`) | out of M3 |
| `dictalm_3_0_12b` | `nemotron_nano_12b_v2` | false (`identical_regular: true`) | out of M3 |
| `dictalm_3_0_1_7b` | `qwen3_1_7b` | true | out of M3 |

M1 claim R, from `artifacts/m1_final/table_m1.csv` (point estimates):

| id | tokens_he | tokens_en | R |
|---|---:|---:|---:|
| `mistral_7b_v0_1` | 102260 | 29997 | 3.409008 |
| `dictalm_2_0` | 45891 | 29997 | 1.529853 |

English token totals match. Hebrew totals do not. That is the token tax
M3 asks the clock about.

Parallel data stays the M0/M1 pin: `openlanguagedata/flores_plus`,
revision `cc95975e3c0cf80679291780d5f9ce9eb73ba2de`, claim split
`devtest` (1,012 sentences).

### Machine, observed 2026-12-24 (not the claim manifest)

| Field | Value |
|---|---|
| Chassis | GMKtec NucBox K11 |
| CPU | AMD Ryzen 9 8945HS, 8 cores, 16 logical processors |
| RAM | 30959534080 bytes |
| iGPU | AMD Radeon 780M Graphics |
| Driver | `32.0.32031.5009`, date 2026-12-13 |
| Vulkan | instance 1.4.363; device `AMD Radeon 780M Graphics`; driverInfo `26.12.1 (LLPC)` |
| Windows AdapterRAM | 3221225472 (3 GiB) |
| OS | Windows 11 Pro, 10.0.26300 |
| Power scheme | Balanced |
| llama.cpp | not installed |
| Vulkan loader | `vulkan-1.dll` and `vulkaninfo.exe` present |

---

## 4. Measurement

### WP3.1 Throughput

For each model in the pair:

1. Load the `Q4_K_M` GGUF on the locked backend and device.
2. Run `llama-bench` for `pp512` and `tg128`, ≥ 5 repetitions, JSON.
3. Parse `samples_ts`. Write median, min, max, and the raw samples.

`llama-bench` excludes tokenization and sampling. That table is hardware
throughput, not time per Hebrew content.

### WP3.2 Time per content

For each model and each aligned `devtest` id:

1. `he = normalize_sentence(text_he)`, `en = normalize_sentence(text_en)`.
2. POST each string to `/completion`. Record `prompt_ms` and engine
   prompt token count.
3. Store `id`, model, language, token count, `prompt_ms`. Do not store
   text.

Then compute `seconds_per_100` and the Hebrew/English time ratio.

### WP3.3 Generation estimate

Read `tg128` median from the throughput table. Read R from
`artifacts/m1_final/`. Write the labeled estimate. Write
`docs/m3_results.md` from `artifacts/m3/`.

FLORES Hebrew is translated. Every time-per-content figure carries that
translationese limit.

---

## 5. Artifact shapes

### `configs/m3.yaml`

```yaml
tokenizers: configs/tokenizers.yaml
data: configs/data.yaml
pair_check: configs/pair_check.yaml
m1_table: artifacts/m1_final/table_m1.csv
pair:
  base_id: mistral_7b_v0_1
  adapted_id: dictalm_2_0
quant: Q4_K_M
backend: vulkan
threads: 8
n_gpu_layers: -1
ctx_size: 2048
repetitions: 5
n_prompt: 512
n_gen: 128
l_en: 200
split: devtest
seed: 0
llama_dir: data/m3/llama
gguf_dir: data/m3/gguf
output_dir: artifacts/m3
```

WP3.1 fills `llama_release`, `llama_commit`, and GGUF SHA-256 values
after the pin is known. Those pins also go in `run_meta.json`.

### `hardware_m3.json`

`cpu`, `cpu_cores`, `cpu_logical`, `ram_bytes`, `igpu`, `driver_version`,
`driver_date`, `uma_adapter_ram_bytes`, `vulkan_device`, `vulkan_driver`,
`llama_release`, `llama_commit`, `backend`, `device`, `threads`,
`quant`, `n_gpu_layers`, `power_scheme`, `os`.

### `throughput_m3.csv`

One row per model and test (`pp512`, `tg128`).

`id`, `pair_role`, `quant`, `backend`, `device`, `n_gpu_layers`,
`threads`, `test`, `n_prompt`, `n_gen`, `repetitions`, `tps_median`,
`tps_min`, `tps_max`, `tps_mean`, `tps_stddev`, `skipped`, `skip_reason`.

`pair_role` is `base` or `adapted`.

### `time_per_content_m3.csv`

One row per model and language.

`id`, `pair_role`, `language`, `n_sentences`, `prompt_tokens`,
`prompt_ms_sum`, `seconds_per_100`, `time_ratio_he_en`, `backend`,
`quant`, `label`.

`label` is `prefill seconds per 100 sentences`. `time_ratio_he_en` is
filled on the Hebrew row and empty on the English row.

### `generation_m3.csv`

`id`, `pair_role`, `R`, `l_en`, `hebrew_tokens`, `tg_tps_median`,
`english_seconds`, `hebrew_seconds`, `label`.

`label` is `estimate`.

### `timings_per_sentence.parquet`

Columns: `id`, then `{model_id}_{he|en}_prompt_tokens`,
`{model_id}_{he|en}_prompt_ms`, `{model_id}_{he|en}_m1_tokens`. No text
columns.

### `run_meta.json`

`git_hash`, `git_dirty`, `python`, library versions, `seed`, `split`,
`dataset_repo`, `dataset_revision`, `m1_git_hash`, pair ids, weight
revisions, GGUF SHA-256, `llama_release`, `llama_commit`, `backend`,
`quant`, `runtime_seconds`, `skipped`, `bos_probe`.

### `docs/m3_results.md`

Hardware manifest, throughput table, time-per-content table, generation
estimates with the estimate label, backend actually used, skip reasons,
BOS probe finding, translationese limitation, and the not-allowed claims
from `plan.md`.

A post-M3 sentence such as "reading the same 100 Hebrew sentences took
X s with the base tokenizer and Y s with the Hebrew-adapted one" is
allowed only when `time_per_content_m3.csv` supports it, and only for
this machine and this pair.

---

## 6. Files M3 creates

```text
docs/
  milestone_3_walkthrough.md             # this file
  m3_results.md                          # WP3.3
configs/
  m3.yaml                                # WP3.1
src/hebtax/
  timing.py                              # WP3.1 parser, median/range,
                                         #   quant refusal, generation estimate
  report.py                              # WP3.1 / WP3.2 / WP3.3 writers
scripts/
  setup_m3.py                            # WP3.1 llama.cpp zip, weights, GGUF
  run_m3_timing.py                       # WP3.1 bench, WP3.2 timings, WP3.3 tables
tests/
  fixtures/m3/                           # WP3.1 saved llama-bench JSON and
                                         #   one completion timings object
  test_m3_timing.py                      # WP3.1
  test_m3_runner.py                      # WP3.2
  test_m3_results.py                     # WP3.3
```

`artifacts/`, `data/`, and the downloaded llama.cpp zip stay gitignored.
Unit tests use fixtures and hand-computed numbers. They do not download
weights and they do not start `llama-server`. Runner refusal tests use
temporary YAML.

`.gitignore` gains `data/m3/` only if `data/` does not already cover it.
`data/` is already ignored.

---

## 7. Work packages

Branch names: `m3/wp3.1-throughput`, `m3/wp3.2-time`, `m3/wp3.3-claims`.
Cut each branch from `master`.

The loop for each WP is `plan.md` "Workflow": plan, review the plan, tests
first, implement, review the diff, close. Close entries go in §8.

WP3.1 does not time FLORES. The first FLORES prefill is WP3.2, on `dev`
if `--smoke`, otherwise on `devtest`.

### WP3.1 — Throughput

**Files.** NEW: `src/hebtax/timing.py`, `scripts/setup_m3.py`,
`scripts/run_m3_timing.py`, `configs/m3.yaml`, `tests/test_m3_timing.py`,
`tests/fixtures/m3/`. EDIT: `src/hebtax/report.py`.

Install the pinned Windows Vulkan zip under `data/m3/llama`. Download
the two pinned base checkpoints. Convert both to F16, quantize both to
`Q4_K_M`, record SHA-256. Write `hardware_m3.json`. Run `llama-bench`
and write `throughput_m3.csv`.

`timing.py` exposes:

- `parse_llama_bench_json(text: str) -> list[dict]`
- `median_range(samples) -> tuple[float, float, float]`
- `refuse_mixed_quant(quants: list[str]) -> None`
- `generation_seconds(n_tokens, tokens_per_second) -> float`

**Tests:**

| Test | Expect |
|---|---|
| `test_parse_llama_bench_fixture` | fixture JSON yields `pp512` and `tg128` rows with `samples_ts` of length ≥ 5 |
| `test_median_range_hand_case` | samples `[1, 2, 3, 4, 100]` → median 3, min 1, max 100 |
| `test_mixed_quant_refused` | `["Q4_K_M", "Q5_K_M"]` raises |
| `test_same_quant_accepted` | `["Q4_K_M", "Q4_K_M"]` returns |
| `test_generation_seconds_hand_case` | 200 tokens at 20 tok/s → 10 s |
| `test_m3_yaml_pair_and_quant` | pair ids, `quant == Q4_K_M`, `repetitions >= 5`, `threads == 8` |

**Done when:** the tests pass, both GGUF files exist locally, a
`llama-bench` run has written throughput rows for every model that
loaded, and `hardware_m3.json` names the backend actually used.

**Command.** `py -3 -m pytest -q tests/test_m3_timing.py`

Then:

```text
py -3 scripts/setup_m3.py --config configs/m3.yaml
py -3 scripts/run_m3_timing.py --config configs/m3.yaml --bench-only
```

Paste median `pp512` and `tg128` into §8. Those numbers are throughput,
not the time-per-content claim.

### WP3.2 — Time per content

**Files.** NEW: `tests/test_m3_runner.py`. EDIT:
`scripts/run_m3_timing.py`, `src/hebtax/timing.py`, `src/hebtax/report.py`.

Start `llama-server` for one model, time every claim-split sentence in
both languages, stop the server, then the other model. Write
`time_per_content_m3.csv` and `timings_per_sentence.parquet`.

**Tests** (no FLORES encode, no live server):

| Test | Expect |
|---|---|
| `test_parse_completion_timings_fixture` | fixture object yields `prompt_ms` and prompt token count |
| `test_seconds_per_100_hand_case` | 1,012 sentences totaling 10,120 ms → 1.0 s per 100 |
| `test_runner_refuses_dev_without_smoke` | config `split: dev` without `--smoke` exits non-zero |
| `test_runner_refuses_mixed_quant` | temp config with two quants exits non-zero |
| `test_timings_schema_has_no_text_column` | the parquet writer rejects a `text` column |
| `test_runner_refuses_overwrite` | existing `time_per_content_m3.csv` in the claim folder exits non-zero |

**Done when:** the tests pass, a `--smoke` run has written
`artifacts/m3_smoke/`, and the claim run has written time-per-content
rows for every model that loaded.

**Command.** `py -3 -m pytest -q tests/test_m3_runner.py tests/test_m3_timing.py`

Then:

```text
py -3 scripts/run_m3_timing.py --config configs/m3.yaml --smoke
py -3 scripts/run_m3_timing.py --config configs/m3.yaml
```

If WP3.1 already wrote `artifacts/m3/throughput_m3.csv`, the claim
time run uses `--output-dir` only when that folder is a new rerun
folder; otherwise WP3.2 writes the time tables into the same claim
folder without deleting the throughput table. The freeze check is:
refuse when `time_per_content_m3.csv` already exists. WP3.1's freeze
check stays on `throughput_m3.csv`.

Paste smoke `seconds_per_100` into §8. Smoke numbers are not claims.

### WP3.3 — Generation estimate and claims

**Files.** NEW: `docs/m3_results.md`, `tests/test_m3_results.py`.
EDIT: `scripts/run_m3_timing.py`, `src/hebtax/timing.py`,
`src/hebtax/report.py`.

Compute the labeled generation estimate. Write `docs/m3_results.md`
from `artifacts/m3/`.

**Tests:**

| Test | Expect |
|---|---|
| `test_results_names_the_pair` | `mistral_7b_v0_1` and `dictalm_2_0` appear |
| `test_results_states_backend` | the backend string from `hardware_m3.json` appears |
| `test_results_labels_generation_estimate` | the doc labels the generation figure as an estimate |
| `test_results_states_non_claims` | "DictaLM is faster" in general and any quality claim are denied |
| `test_results_states_translationese` | the doc says FLORES Hebrew is translated |
| `test_results_seconds_per_100_unit` | the doc uses seconds per 100 sentences |

**Done when:** the tests pass, `artifacts/m3/` has the hardware
manifest and the three tables, `docs/m3_results.md` is written from
those tables, and `py -3 -m pytest -q` is green.

**Command.** `py -3 -m pytest -q`

---

## 8. Close log

Filled by the WP-close step. One block per finished WP.

- **WP3.1 (done).** New files: `src/hebtax/timing.py`, `scripts/setup_m3.py`, `scripts/run_m3_timing.py`, `configs/m3.yaml`, `tests/test_m3_timing.py`, `tests/test_m3_timing_extra.py`, and `tests/fixtures/m3/`. Edited `src/hebtax/report.py`.
- **Decision.** Pin is `v1.2.0` / `b13368`, commit `7b923e60a` from `llama-bench`. Converter source is the matching zip; only the converter files are extracted. CPU fallback uses `-dev none`. `artifacts/m3/` is the claim run. A gap under about 10% between the two models is noise. Convert and quantize, once per model: `py -3 convert_hf_to_gguf.py data/m3/weights/<id> --outfile data/m3/gguf/<id>-f16.gguf --outtype f16` then `llama-quantize.exe data/m3/gguf/<id>-f16.gguf data/m3/gguf/<id>-Q4_K_M.gguf Q4_K_M`.
- **Command.** `py -3 -m pytest -q tests/test_m3_timing.py tests/test_m3_timing_extra.py` — `17 passed in 0.89s`. `py -3 -m pytest -q` — `190 passed in 45.96s`. `py -3 scripts/setup_m3.py --config configs/m3.yaml`. `py -3 scripts/run_m3_timing.py --config configs/m3.yaml --bench-only`.
- **Numbers.** Claim run, Vulkan, `ngl=-1`: `mistral_7b_v0_1` pp512 281.408, tg128 16.5305; `dictalm_2_0` pp512 291.364, tg128 15.1457. First run: `mistral_7b_v0_1` 287.445 / 16.1743; `dictalm_2_0` 301.64 / 16.4891. The bench ran just before the commit. These are throughput tokens/s, not time per content.

- **WP3.2 (done).** New files: `tests/test_m3_runner.py` and `tests/test_m3_runner_extra.py`. Edited `scripts/run_m3_timing.py`, `src/hebtax/timing.py`, `src/hebtax/report.py`, and this walkthrough.
- **Decision.** Time-path freeze is `time_per_content_m3.csv`. The server runs with `--fit off`, `--no-cache-prompt`, and `--cache-ram 0`. Claim run commit is `f795d0d`. WP3.3 must add a mode that reads the frozen tables, because the default command now refuses.
- **Command.** `py -3 -m pytest -q` — `207 passed in 45.87s`. `py -3 scripts/run_m3_timing.py --config configs/m3.yaml --smoke`. `py -3 scripts/run_m3_timing.py --config configs/m3.yaml`.
- **Numbers.** Smoke `dev` n=8, not a claim: Mistral 29.546 / 56.051 s per 100 English/Hebrew; DictaLM 23.087 / 29.305. Claim `devtest` n=1012, Vulkan: Mistral 23.232 / 46.326, time ratio 1.994; DictaLM 22.533 / 23.897, time ratio 1.061.

- **WP3.3 (done).** New files: `docs/m3_results.md`, `tests/test_m3_results.py`, and `tests/test_m3_results_extra.py`. Edited `scripts/run_m3_timing.py`, `src/hebtax/timing.py`, and `src/hebtax/report.py`.
- **Decision.** `--claims-only` is the frozen-table mode, and it refuses to run when `generation_m3.csv` exists. `run_meta.json` stays as the WP3.2 record, so it does not cover the estimate. Claims reads use `float_precision="round_trip"` so the full M1 `R` is copied.
- **Command.** `py -3 scripts/run_m3_timing.py --config configs/m3.yaml --claims-only`. `py -3 -m pytest -q` — `232 passed in 58.07s`.
- **Numbers.** Generation estimates, English / Hebrew: Mistral 12.099 / 41.245 s, DictaLM 13.205 / 20.202 s. These rows are labeled `estimate`.

<!--
- **WP3.x (done).** What changed, by file.
- **Decision.** Choices made where the spec was silent.
- **Command.** The pytest command and its summary line.
- **Numbers.** Throughput, seconds per 100, generation estimate, or None.
-->

---

## 9. Before the first WP

1. Commit the open M2 WP2.4 skip entry in
   `docs/milestone_2_walkthrough.md` on `master`. M3 does not start
   from a dirty M2 tree.
2. Confirm `py -3 -m pytest -q` is green on that commit.
3. Keep `HF_TOKEN` in the environment. FLORES+ terms stay accepted.
   Accept any remaining gate on `mistralai/Mistral-7B-v0.1` if the
   weight download asks.
4. Commit this walkthrough on `master`.
5. Branch `m3/wp3.1-throughput`. Open the WP3.1 plan step. Implement
   only that WP's files.

---

## 10. Allowed claims after M3

Allowed: on this mini PC with a Radeon 780M, reading the same 100
Hebrew sentences took X s with the base tokenizer and Y s with the
Hebrew-adapted one, for the named pair, quant, backend, and llama.cpp
commit. Throughput tokens/s for that pair on this machine.

Not allowed: "DictaLM is faster" in general; any quality claim; a
time comparison of the 1.7B pair as a tokenizer win; quoting a CPU
fallback run as a Vulkan result; treating `llama-bench` tokens/s as
seconds per Hebrew content.
