# M3 results — wall time on the Radeon 780M

Numbers below are copied from `artifacts/m3/`. Throughput is the
WP3.1 `llama-bench` claim run. Time per content is the WP3.2
`devtest` prefill run at commit `f795d0dbe4422739aae4880c5667552c133467f4`.
The generation table is the WP3.3 estimate from those frozen files
and from `artifacts/m1_final/table_m1.csv`. Displayed figures use six
decimal places. The CSV files keep the full float.

The claim pair is `mistral_7b_v0_1` vs `dictalm_2_0`, both `Q4_K_M`,
llama.cpp `v1.2.0` commit `7b923e60af99239b876f33c192b736623ab573cf`.
The backend actually used is `vulkan` on `Vulkan0`. `n_gpu_layers`
is `-1`. Threads are 8. Power scheme is `Balanced`.

FLORES Hebrew is translated. Every time-per-content figure carries
that translationese limit. So does every Hebrew generation estimate,
because `R` was counted on the same sentences.

## Hardware manifest

| field | value |
|---|---|
| cpu | AMD Ryzen 9 8945HS w/ Radeon 780M Graphics |
| cpu_cores | 8 |
| cpu_logical | 16 |
| ram_bytes | 30959534080 |
| igpu | AMD Radeon 780M Graphics |
| driver_version | 32.0.32031.5009 |
| driver_date | 2026-12-13 |
| uma_adapter_ram_bytes | 3221225472 |
| vulkan_device | Vulkan0: AMD Radeon 780M Graphics (17834 MiB, 16942 MiB free) |
| vulkan_driver | 26.12.1 (LLPC) |
| vulkan_heap_sizes | 12288393216, 6144131072, 268435456 |
| llama_release | v1.2.0 |
| llama_build | b13368 |
| llama_commit | 7b923e60a |
| backend | vulkan |
| device | Vulkan0 |
| threads | 8 |
| quant | Q4_K_M |
| n_gpu_layers | -1 |
| power_scheme | Balanced |
| os | Windows-11-10.0.26300-SP0 |

## Throughput table

Median and range of `samples_ts` from `llama-bench`, 5 repetitions.
These tokens/s figures are hardware throughput. They are not seconds
per Hebrew content.

| id | test | tps_median | tps_min | tps_max |
|---|---|---:|---:|---:|
| `mistral_7b_v0_1` | `pp512` | 281.408000 | 274.019000 | 285.099000 |
| `mistral_7b_v0_1` | `tg128` | 16.530500 | 16.121200 | 16.629700 |
| `dictalm_2_0` | `pp512` | 291.364000 | 269.873000 | 299.352000 |
| `dictalm_2_0` | `tg128` | 15.145700 | 14.838400 | 15.722400 |

A gap under about 10% between the two models is noise. The `tg128`
medians differ by less than that. In an earlier run the order was the
other way round: 16.1743 for `mistral_7b_v0_1` and 16.4891 for
`dictalm_2_0`.

## Time per content

Headline unit: seconds per 100 sentences. `n_sentences` is 1012.
The claim number is the sum of `timings.prompt_ms`. Label:
`prefill seconds per 100 sentences`.

| id | language | seconds_per_100 |
|---|---|---:|
| `mistral_7b_v0_1` | `en` | 23.232019 |
| `mistral_7b_v0_1` | `he` | 46.326006 |
| `dictalm_2_0` | `en` | 22.532606 |
| `dictalm_2_0` | `he` | 23.897117 |

Hebrew/English time ratio of the millisecond sums: `mistral_7b_v0_1`
1.994059, `dictalm_2_0` 1.060557.

These time ratios are lower than the token ratios `R`, 3.409008 and
1.529853. Prefill time on this iGPU goes up in steps, not token by
token. Median `prompt_ms` over all timed sentences, BOS included:

| prompt tokens | median ms |
|---|---:|
| 1-32 | 234 |
| 33-64 | 212 |
| 65-96 | 391 |
| 97-128 | 455 |
| 129-192 | 702 |
| 193-256 | 835 |

Up to 64 tokens is one step. 99% of the English sentences fit in it
for both models. So do 88% of the Hebrew sentences with `dictalm_2_0`, and 12% with
`mistral_7b_v0_1`. A sentence of 20 tokens and one of 60 tokens cost
about the same, so short sentences hide part of the token tax. The
likely cause is that the Vulkan backend works on fixed-width blocks.
That is inferred from the llama.cpp source and was not tested.

The two English rows have identical token counts and differ by 3%.
Read that as run-to-run noise, not as a model difference.

On this mini PC with a Radeon 780M, reading the same 100 Hebrew
sentences took 46.3 s with `mistral_7b_v0_1` and 23.9 s with
`dictalm_2_0` (average over 1,012 sentences), at `Q4_K_M`, backend
`vulkan`, llama.cpp commit
`7b923e60af99239b876f33c192b736623ab573cf`.

## Generation estimate

This is not a measured Hebrew answer. `hebrew_tokens = L_en × R`,
`hebrew_seconds = hebrew_tokens / tg_tps_median`,
`english_seconds = L_en / tg_tps_median`. `L_en = 200`. `R` is the
full M1 point estimate. `tg_tps_median` is the `tg128` median.
Every row is labeled `estimate`.

The two `english_seconds` values differ by 9% for the same 200
tokens. That gap is the `tg128` noise described above, and it is also
inside the Hebrew rows. The estimate applies the `tg128` rate, measured
over 128 tokens from an empty context, to longer answers. A rate at
longer context was not measured.

| id | R | l_en | hebrew_tokens | tg_tps_median | english_seconds | hebrew_seconds |
|---|---:|---:|---:|---:|---:|---:|
| `mistral_7b_v0_1` | 3.409008 | 200 | 681.801513 | 16.530500 | 12.098848 | 41.245063 |
| `dictalm_2_0` | 1.529853 | 200 | 305.970597 | 15.145700 | 13.205068 | 20.201813 |

## BOS probe

The probe encodes one English `dev` sentence, id 0. Both models add
BOS: 53 tokens with special tokens and 52 without. Prefill time
includes the tokens the engine actually processed. Engine prompt
counts sit 1012 above the M1 adapter counts, one BOS per sentence.
That difference is a finding. It is not a silent correction.

## Skip reasons

No pair model was skipped. `run_meta.json` has `skipped: []`. Both
GGUF files loaded at `Q4_K_M` with full offload.

## What these tables do not say

Not allowed: "DictaLM is faster" in general; any quality claim; a
time comparison of the 1.7B pair as a tokenizer win; quoting a CPU
fallback run as a Vulkan result; treating `llama-bench` tokens/s as
seconds per Hebrew content.

This is no quality ranking. The generation figures are estimates.
They are not a measured Hebrew answer.
