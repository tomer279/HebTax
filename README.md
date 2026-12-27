# hebtax

Hebrew token tax: how many extra tokens Hebrew costs versus English for
the same content, and what that costs in API spend, usable context, and
wall time.

The headline number is the parallel ratio
`R = Σ tokens_he / Σ tokens_en` on FLORES+ `devtest`. A lower `R` is
cheaper tokenization. It is not a better model.

## What this repo measures

| Milestone | Question | Claim checklist |
|---|---|---|
| M1 | Token ratio per tokenizer, with CIs | [`docs/m1_results.md`](docs/m1_results.md) |
| M2 | Domain mix, API cost, usable context | [`docs/m2_results.md`](docs/m2_results.md) |
| M3 | Prefill time on one Radeon 780M mini PC | [`docs/m3_results.md`](docs/m3_results.md) |

On 1,012 professionally translated sentence pairs, Hebrew costs about
1.47–3.64× more tokens than English, depending on the tokenizer.
DictaLM 2.0's extended vocabulary cuts that ratio from 3.409008 on
`mistral_7b_v0_1` to 1.529853.

On this mini PC, reading the same 100 Hebrew sentences took 46.3 s
with Mistral-7B-v0.1 and 23.9 s with DictaLM 2.0, at `Q4_K_M` on
Vulkan. That time claim is for this machine and this pair only.

## What it does not claim

- Model quality in Hebrew
- "DictaLM is faster" in general
- A tokenizer win for any DictaLM 3.0 pair (those vocabs match the base)
- Dollar figures without the price date
- A Hebrew/English ratio from unpaired native text

FLORES Hebrew is translated. Every parallel ratio and every M3
time-per-content figure carries that translationese limit.

## Layout

```text
configs/     tokenizer registry, data pins, milestone configs, dated prices
docs/        protocol, data licenses, claim checklists, walkthroughs
scripts/     fetch, count, cost, and timing runners
src/hebtax/  protocol, loaders, metrics, cost, timing helpers
tests/       offline unit tests and saved M3 fixtures
```

`artifacts/` and `data/` stay local. Git keeps ids, counts, hashes, and
the claim docs. It does not keep FLORES sentences, Wikipedia passages,
GGUF files, or llama.cpp.

## Setup

Python 3.10 or later.

```text
py -3 -m pip install PyYAML transformers tiktoken huggingface_hub numpy datasets pandas pyarrow matplotlib pytest
```

Put a Hugging Face token in the environment. Do not write it into a
config or a doc.

```text
$env:HF_TOKEN = "..."
```

Accept the FLORES+ terms on
[openlanguagedata/flores_plus](https://huggingface.co/datasets/openlanguagedata/flores_plus)
while logged in. Llama 3.1 and Gemma 3 tokenizer repos are gated the
same way. Mistral-7B-v0.1 may also ask for access when M3 downloads
weights.

Pins, licenses, and dump dates are in [`docs/DATA.md`](docs/DATA.md).
The encode contract is in [`docs/PROTOCOL.md`](docs/PROTOCOL.md).

## Tests

```text
py -3 -m pytest -q
```

Unit tests stay offline. They do not open FLORES, load a checkpoint, or
start llama.cpp. A few claim-checklist tests skip when the gitignored
`artifacts/` folders are absent.

## Reproduce the claim runs

These commands write under `artifacts/`. A second claim run into a
frozen folder exits non-zero. Use `--output-dir` for a rerun.

```text
py -3 scripts/fetch_data.py
py -3 scripts/run_m1_counts.py --config configs/m1.yaml --output-dir artifacts/m1_final

py -3 scripts/fetch_m2_data.py
py -3 scripts/run_m2_domains.py --config configs/m2.yaml
py -3 scripts/run_m2_domains.py --config configs/m2.yaml --cost-only
```

M3 needs the Windows Vulkan build of llama.cpp, the two pinned 7B
checkpoints, and a machine that can load `Q4_K_M`. The claim pair is
Mistral-7B-v0.1 vs DictaLM 2.0. Setup and pins are in
[`configs/m3.yaml`](configs/m3.yaml) and
[`docs/milestone_3_walkthrough.md`](docs/milestone_3_walkthrough.md).

```text
py -3 scripts/setup_m3.py --config configs/m3.yaml
py -3 scripts/run_m3_timing.py --config configs/m3.yaml --bench-only
py -3 scripts/run_m3_timing.py --config configs/m3.yaml
py -3 scripts/run_m3_timing.py --config configs/m3.yaml --claims-only
```

`--smoke` is a development run. Smoke numbers are not claims.

## License

The code and documentation in this repository are under the MIT License.
See [`LICENSE`](LICENSE). Dataset and model licenses stay with their
sources, listed in [`docs/DATA.md`](docs/DATA.md).
