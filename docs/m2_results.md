# M2 results — domains, cost, context, scenario

Numbers below are copied from `artifacts/m2_final/`. Domain rows come
from the WP2.2 claim run. Cost, context, and scenario rows were added
without recounting domains. Prices are Standard short-context rates
from `configs/prices_2026-12-24.yaml`, read on `2026-12-24` from
`https://developers.openai.com/api/docs/pricing`. Shekel figures use
the Bank of Israel USD representative rate `3.309` on `2026-12-24`
(`RER_USD_ILS`). Displayed ratios use six decimal places. The CSV
files keep the full float.

`R` is the M1 FLORES+ `devtest` point estimate. Cost tables do not
invent a new CI. Hebrew output tokens use the same R:
`hebrew output tokens = english-equivalent output tokens × R`.

FLORES Hebrew is translated. Every R and every English-equivalent
context figure reused from M1 carries that translationese limit.

## Domain table

Language-internal `tokens_per_char`. Native slices do not produce a
Hebrew/English ratio. Conversational is skipped: talk dump HTTP 404.
Medical shortfall is 62 (138 accepted passages). Other counted
domains have 200 passages.

| id | encyclopedic | news | legal | medical | code_mixed |
|---|---:|---:|---:|---:|---:|
| `o200k_base` | 0.410681 | 0.395540 | 0.409665 | 0.385567 | 0.408653 |
| `cl100k_base` | 0.929355 | 0.955707 | 0.939112 | 0.954615 | 0.929394 |
| `llama3_1_8b` | 0.928841 | 0.955685 | 0.938169 | 0.954255 | 0.928468 |
| `qwen3_1_7b` | 0.427295 | 0.405536 | 0.426180 | 0.392170 | 0.427688 |
| `gemma3_4b` | 0.481268 | 0.471321 | 0.497869 | 0.456298 | 0.479311 |
| `mistral_7b_v0_1` | 0.966942 | 0.988577 | 0.983148 | 0.982810 | 0.967367 |
| `mistral_small_3_1` | 0.456833 | 0.446782 | 0.477065 | 0.437591 | 0.453720 |
| `nemotron_nano_12b_v2` | 0.456826 | 0.446782 | 0.477065 | 0.437591 | 0.453688 |
| `dictalm_2_0` | 0.481646 | 0.452536 | 0.493890 | 0.455799 | 0.479784 |
| `dictalm_3_0_24b` | 0.456833 | 0.446782 | 0.477065 | 0.437591 | 0.453720 |
| `dictalm_3_0_12b` | 0.456833 | 0.446782 | 0.477065 | 0.437591 | 0.453720 |
| `dictalm_3_0_1_7b` | 0.427295 | 0.405536 | 0.426180 | 0.392170 | 0.427688 |

The highest `tokens_per_char` is not the same domain for every
tokenizer. This table does not support a single "most expensive
domain" sentence.

## Niqqud multipliers

`N = Σ tokens_niqqud / Σ tokens_plain` on the paired encyclopedic ids.
This is not a Hebrew/English ratio.

| id | niqqud_multiplier |
|---|---:|
| `o200k_base` | 3.165349 |
| `cl100k_base` | 2.251602 |
| `llama3_1_8b` | 2.252294 |
| `qwen3_1_7b` | 4.367595 |
| `gemma3_4b` | 2.644194 |
| `mistral_7b_v0_1` | 1.593927 |
| `mistral_small_3_1` | 3.328371 |
| `nemotron_nano_12b_v2` | 3.326966 |
| `dictalm_2_0` | 2.759316 |
| `dictalm_3_0_24b` | 3.328371 |
| `dictalm_3_0_12b` | 3.328371 |
| `dictalm_3_0_1_7b` | 4.367595 |

## Cost table

Default rows use the scenario volumes: 1,000,000 chats, 400
English-equivalent input tokens, 200 English-equivalent output
tokens. Every priced row maps to `o200k_base`, so every row uses
`R = 1.483310`. GPT-6 names are omitted: tiktoken 0.14.0 has no
official encoding map. `gpt-4` and `gpt-3.5-turbo` are omitted:
those APIs shut down on 2026-10-23. Anthropic and Google stay out
until WP2.4. `gpt-5.3-codex` and `gpt-5-search-api` are still priced and
also map to `o200k_base`; they are left out as special-purpose models.

| api_model | input $/MTok | output $/MTok | english USD | hebrew USD | english ILS | hebrew ILS |
|---|---:|---:|---:|---:|---:|---:|
| `gpt-5.6-sol` | 5.00 | 30.00 | 8000.00 | 11866.48 | 26472.00 | 39266.19 |
| `gpt-5.6-terra` | 2.00 | 12.00 | 3200.00 | 4746.59 | 10588.80 | 15706.48 |
| `gpt-5.6-luna` | 0.20 | 1.20 | 320.00 | 474.66 | 1058.88 | 1570.65 |
| `gpt-5.5` | 5.00 | 30.00 | 8000.00 | 11866.48 | 26472.00 | 39266.19 |
| `gpt-5.5-pro` | 30.00 | 180.00 | 48000.00 | 71198.90 | 158832.00 | 235597.16 |
| `gpt-5.4` | 2.50 | 15.00 | 4000.00 | 5933.24 | 13236.00 | 19633.10 |
| `gpt-5.4-pro` | 30.00 | 180.00 | 48000.00 | 71198.90 | 158832.00 | 235597.16 |
| `gpt-5.4-mini` | 0.75 | 4.50 | 1200.00 | 1779.97 | 3970.80 | 5889.93 |
| `gpt-5.4-nano` | 0.20 | 1.25 | 330.00 | 489.49 | 1091.97 | 1619.73 |
| `gpt-5.2` | 1.75 | 14.00 | 3500.00 | 5191.59 | 11581.50 | 17178.96 |
| `gpt-5.2-pro` | 21.00 | 168.00 | 42000.00 | 62299.04 | 138978.00 | 206147.51 |
| `gpt-5.1` | 1.25 | 10.00 | 2500.00 | 3708.28 | 8272.50 | 12270.69 |
| `gpt-4.1` | 2.00 | 8.00 | 2400.00 | 3559.94 | 7941.60 | 11779.86 |
| `gpt-4.1-mini` | 0.40 | 1.60 | 480.00 | 711.99 | 1588.32 | 2355.97 |
| `gpt-4o` | 2.50 | 10.00 | 3000.00 | 4449.93 | 9927.00 | 14724.82 |
| `gpt-4o-mini` | 0.15 | 0.60 | 180.00 | 267.00 | 595.62 | 883.49 |

## Context table

English-equivalent words that fit in N tokens. English:
`N × Σ words_en / Σ tokens_en` on FLORES `devtest` (`Σ words_en`
recovers as 21887 from the M1 table). Hebrew: that English figure
divided by R. Label: `english-equivalent words from parallel ratio`.
Every priced model uses `o200k_base`, so the N = 8192 rows share one
pair of figures. Each model also has a row at its own
`context_window`.

| api_model | n_tokens | english_words | hebrew_english_equivalent_words |
|---|---:|---:|---:|
| every priced model | 8192 | 6672.061325 | 4498.088457 |
| `gpt-4o-mini` | 128000 | 104250.958211 | 70282.632147 |
| `gpt-4.1` | 1047576 | 853209.389052 | 575206.239482 |

The remaining per-model windows are in `context_m2.csv`.

## Scenario

Worked model: `gpt-4o-mini`, the priced `o200k_base` API model with
the lowest Standard input price still listed. No `cl100k_base` API
model is still priced, so the scenario table has one row. OpenAI lists
`gpt-4o-mini` as deprecated, with shutdown on 2027-01-14.

Inputs: `chats_per_month = 1000000`, `L_in = 400`, `L_out = 200`,
`R = 1.4833103858891825`, input `$0.15` / MTok, output `$0.60` /
MTok, `usd_ils = 3.309`, price date `2026-12-24`.

Formula: `cost = input_tokens × input_price/1e6 + output_tokens ×
output_price/1e6`; Hebrew tokens = English-equivalent tokens × R.

| side | input tokens | output tokens | USD | ILS |
|---|---:|---:|---:|---:|
| English | 400000000 | 200000000 | 180.00 | 595.62 |
| Hebrew | 593324154.355673 | 296662077.1778365 | 266.995869 | 883.489332 |

Under these assumptions, Hebrew costs ₪883.49 per month vs ₪595.62
in English on `gpt-4o-mini` (prices as of 2026-12-24).

## Skip reasons

Conversational domain skipped: `HTTP Error 404: Not Found`. No
tokenizer row was skipped. `run_meta.json` has `skipped: []`.

## What these tables do not say

This is no quality ranking. It does not say that model A is better
at Hebrew. A DictaLM 3.0 row is not a tokenizer win. A price without
its date is not a claim. A Hebrew/English ratio from Wikipedia,
Wikinews, law, talk pages, or any other unpaired native slice is not
a claim. Cached, batch, and long-context rates are unused.
