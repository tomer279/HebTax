# M1 results — headline table

Numbers below are copied from `artifacts/m1_final/`. That folder is the
claim table named in the milestone walkthrough lock of 2026-12-23.
`run_meta.json` records git hash `786197781a946b6d452d0def8f4dc8db07c49020`,
`git_dirty: false`, split `devtest`, `n_sentences` 1012, seed `0`,
`n_boot` 2000, dataset `openlanguagedata/flores_plus` revision
`cc95975e3c0cf80679291780d5f9ce9eb73ba2de`. Displayed ratios use six
decimal places. The CSV files keep the full float.

`R` is the corpus ratio `Σ tokens_he / Σ tokens_en`. The CI is the paired
percentile bootstrap of that ratio. Every claim-split CI contains its
point estimate.

## Claim table

| id | tokens_he | tokens_en | R | R_ci_low | R_ci_high | median_sentence_R | iqr_sentence_R |
|---|---:|---:|---:|---:|---:|---:|---:|
| `o200k_base` | 39861 | 26873 | 1.483310 | 1.470115 | 1.497111 | 1.479130 | 0.317591 |
| `cl100k_base` | 99031 | 27182 | 3.643257 | 3.604382 | 3.681864 | 3.680000 | 0.842860 |
| `llama3_1_8b` | 99031 | 27171 | 3.644732 | 3.606322 | 3.683395 | 3.680909 | 0.845782 |
| `qwen3_1_7b` | 40708 | 27621 | 1.473806 | 1.460089 | 1.488038 | 1.473684 | 0.324675 |
| `gemma3_4b` | 46995 | 27114 | 1.733237 | 1.716622 | 1.750082 | 1.733333 | 0.361388 |
| `mistral_7b_v0_1` | 102260 | 29997 | 3.409008 | 3.371177 | 3.445519 | 3.449138 | 0.834409 |
| `mistral_small_3_1` | 45409 | 27827 | 1.631832 | 1.616619 | 1.646668 | 1.636364 | 0.326316 |
| `nemotron_nano_12b_v2` | 45409 | 27827 | 1.631832 | 1.616619 | 1.646668 | 1.636364 | 0.326316 |
| `dictalm_2_0` | 45891 | 29997 | 1.529853 | 1.515959 | 1.544322 | 1.535714 | 0.349352 |
| `dictalm_3_0_24b` | 45409 | 27827 | 1.631832 | 1.616619 | 1.646668 | 1.636364 | 0.326316 |
| `dictalm_3_0_12b` | 45409 | 27827 | 1.631832 | 1.616619 | 1.646668 | 1.636364 | 0.326316 |
| `dictalm_3_0_1_7b` | 40708 | 27621 | 1.473806 | 1.460089 | 1.488038 | 1.473684 | 0.324675 |

On these 1,012 professionally translated sentence pairs, Hebrew costs
about 1.47–3.64 times more tokens than English, depending on the
tokenizer. Those figures are point estimates; 95% CIs are in the table.
The intervals run from 1.460089 to 3.683395. DictaLM 2.0's extended
vocabulary cuts that ratio from 3.409008 on `mistral_7b_v0_1` to
1.529853.

## Language-internal metrics

These columns are language-internal. Tokens per word is not comparable
across Hebrew and English. Bytes per token is for byte-fallback analysis,
not a cross-language score. Offset-align failures in `run_meta.json` are
0 for every tokenizer and language, so every sentence entered the
split-word share.

Byte-fallback rate counts pieces that match `^<0x[0-9A-Fa-f]{2}>$`.
tiktoken and byte-level tokenizers do not emit that piece form, so a
rate of 0 on those rows is the only value the check can report. A 0
does not mean letters stay whole.

| id | tok/word he | tok/word en | chars/tok he | chars/tok en | bytes/tok he | bytes/tok en | split he | split en | unk he | unk en | byte-fb he | byte-fb en |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `o200k_base` | 2.297464 | 1.227806 | 2.560247 | 4.910728 | 4.592986 | 4.915566 | 0.682075 | 0.069402 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| `cl100k_base` | 5.707839 | 1.241924 | 1.030526 | 4.854904 | 1.848724 | 4.859687 | 0.991239 | 0.077992 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| `llama3_1_8b` | 5.707839 | 1.241422 | 1.030526 | 4.856869 | 1.848724 | 4.861654 | 0.991239 | 0.077946 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| `qwen3_1_7b` | 2.346282 | 1.261982 | 2.506977 | 4.777742 | 4.497421 | 4.782448 | 0.650720 | 0.082241 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| `gemma3_4b` | 2.708646 | 1.238818 | 2.171593 | 4.867080 | 3.895755 | 4.871874 | 0.798271 | 0.058391 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| `mistral_7b_v0_1` | 5.893948 | 1.370540 | 0.997986 | 4.399307 | 1.790348 | 4.403640 | 0.996081 | 0.145429 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| `mistral_small_3_1` | 2.617233 | 1.271394 | 2.247440 | 4.742373 | 4.031822 | 4.747044 | 0.777291 | 0.089916 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| `nemotron_nano_12b_v2` | 2.617233 | 1.271394 | 2.247440 | 4.742373 | 4.031822 | 4.747044 | 0.777291 | 0.089916 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| `dictalm_2_0` | 2.645014 | 1.370540 | 2.223835 | 4.399307 | 3.989475 | 4.403640 | 0.767378 | 0.145429 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| `dictalm_3_0_24b` | 2.617233 | 1.271394 | 2.247440 | 4.742373 | 4.031822 | 4.747044 | 0.777291 | 0.089916 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| `dictalm_3_0_12b` | 2.617233 | 1.271394 | 2.247440 | 4.742373 | 4.031822 | 4.747044 | 0.777291 | 0.089916 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| `dictalm_3_0_1_7b` | 2.346282 | 1.261982 | 2.506977 | 4.777742 | 4.497421 | 4.782448 | 0.650720 | 0.082241 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |

## Pair table

`delta_R = R_left − R_right`. Left wins a sentence when its per-sentence
ratio is strictly lower.

| left_id | right_id | kind | R_left | R_right | delta_R | delta_ci_low | delta_ci_high | win | tie | loss | verdict |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `dictalm_2_0` | `mistral_7b_v0_1` | pair_with | 1.529853 | 3.409008 | -1.879155 | -1.904544 | -1.852123 | 1.000000 | 0.000000 | 0.000000 | confirmed |
| `dictalm_3_0_24b` | `mistral_small_3_1` | pair_with | 1.631832 | 1.631832 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 1.000000 | 0.000000 | not applicable |
| `dictalm_3_0_12b` | `nemotron_nano_12b_v2` | pair_with | 1.631832 | 1.631832 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 1.000000 | 0.000000 | not applicable |
| `dictalm_3_0_1_7b` | `qwen3_1_7b` | pair_with | 1.473806 | 1.473806 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 1.000000 | 0.000000 | not applicable |
| `o200k_base` | `cl100k_base` | h3 | 1.483310 | 3.643257 | -2.159946 | -2.187294 | -2.130440 | 1.000000 | 0.000000 | 0.000000 | confirmed |
| `o200k_base` | `mistral_7b_v0_1` | h3 | 1.483310 | 3.409008 | -1.925697 | -1.955639 | -1.893498 | 1.000000 | 0.000000 | 0.000000 | confirmed |
| `gemma3_4b` | `cl100k_base` | h3 | 1.733237 | 3.643257 | -1.910019 | -1.934460 | -1.883694 | 1.000000 | 0.000000 | 0.000000 | confirmed |
| `gemma3_4b` | `mistral_7b_v0_1` | h3 | 1.733237 | 3.409008 | -1.675770 | -1.701819 | -1.647853 | 1.000000 | 0.000000 | 0.000000 | confirmed |
| `mistral_small_3_1` | `cl100k_base` | h3 | 1.631832 | 3.643257 | -2.011424 | -2.036682 | -1.984139 | 1.000000 | 0.000000 | 0.000000 | confirmed |
| `mistral_small_3_1` | `mistral_7b_v0_1` | h3 | 1.631832 | 3.409008 | -1.777175 | -1.804145 | -1.748431 | 1.000000 | 0.000000 | 0.000000 | confirmed |

## H1

H1: every row with `pair_with: null` has R > 1. Confirmed only when every
such row has a CI entirely above 1.0.

| id | R_ci_low | R_ci_high | verdict |
|---|---:|---:|---|
| `o200k_base` | 1.470115 | 1.497111 | confirmed |
| `cl100k_base` | 3.604382 | 3.681864 | confirmed |
| `llama3_1_8b` | 3.606322 | 3.683395 | confirmed |
| `qwen3_1_7b` | 1.460089 | 1.488038 | confirmed |
| `gemma3_4b` | 1.716622 | 1.750082 | confirmed |
| `mistral_7b_v0_1` | 3.371177 | 3.445519 | confirmed |
| `mistral_small_3_1` | 1.616619 | 1.646668 | confirmed |
| `nemotron_nano_12b_v2` | 1.616619 | 1.646668 | confirmed |

H1 verdict: confirmed. The deciding floor is `qwen3_1_7b` CI low
1.460089, which is above 1.0. `mistral_small_3_1` and
`nemotron_nano_12b_v2` have identical token counts on every sentence in
both languages, so the eight H1 rows give seven distinct results.

## H2

H2: `dictalm_2_0` has a lower R than `mistral_7b_v0_1`. Predicted side is
`delta_R < 0`.

The pair CI is [-1.904544, -1.852123], entirely below 0. Win rate
1.000000. H2 verdict: confirmed.

## H3

H3: each of `o200k_base`, `gemma3_4b`, and `mistral_small_3_1` has a
lower R than each of `cl100k_base` and `mistral_7b_v0_1`. Confirmed only
when each newer-minus-older CI is entirely below 0.

| left_id | right_id | delta_ci_low | delta_ci_high | verdict |
|---|---|---:|---:|---|
| `o200k_base` | `cl100k_base` | -2.187294 | -2.130440 | confirmed |
| `o200k_base` | `mistral_7b_v0_1` | -1.955639 | -1.893498 | confirmed |
| `gemma3_4b` | `cl100k_base` | -1.934460 | -1.883694 | confirmed |
| `gemma3_4b` | `mistral_7b_v0_1` | -1.701819 | -1.647853 | confirmed |
| `mistral_small_3_1` | `cl100k_base` | -2.036682 | -1.984139 | confirmed |
| `mistral_small_3_1` | `mistral_7b_v0_1` | -1.804145 | -1.748431 | confirmed |

H3 verdict: confirmed. The CI closest to 0 is `gemma3_4b` minus
`mistral_7b_v0_1`, high end -1.647853.

## H4

H4 is not applicable: all three DictaLM 3.0 pairs are regular-identical.
Expected `delta_R` is 0. The run still wrote the pair rows.

- `dictalm_3_0_24b` vs `mistral_small_3_1`: not applicable. Measured `delta_R` 0.000000, CI [0.000000, 0.000000].
- `dictalm_3_0_12b` vs `nemotron_nano_12b_v2`: not applicable. Measured `delta_R` 0.000000, CI [0.000000, 0.000000].
- `dictalm_3_0_1_7b` vs `qwen3_1_7b`: not applicable. Measured `delta_R` 0.000000, CI [0.000000, 0.000000].

H4 verdict: not applicable. The finding is that DictaLM 3.0 kept its base
vocab. `dictalm_3_0_12b` and `nemotron_nano_12b_v2` ship different
splitting patterns, so some ordinary text encodes differently
(`'The'`, with the quotes: 4 tokens against 3). On this split, the token
counts are equal on all 1,012 sentences in both languages.

## Guesses versus measured R

Guesses were written before any FLORES encode. They are not an input to
the verdict.

| id | guessed R | measured R |
|---|---|---:|
| `cl100k_base` | 2.4 | 3.643257 |
| `o200k_base` | 1.7 | 1.483310 |
| `llama3_1_8b` | 2.0 | 3.644732 |
| `qwen3_1_7b` | 1.8 | 1.473806 |
| `gemma3_4b` | 1.6 | 1.733237 |
| `mistral_7b_v0_1` | 3.0 | 3.409008 |
| `mistral_small_3_1` | 1.8 | 1.631832 |
| `nemotron_nano_12b_v2` | 1.9 | 1.631832 |
| `dictalm_2_0` | 1.6 | 1.529853 |
| `dictalm_3_0_24b` | 1.0 (regular-identical; H4 not applicable) | 1.631832 |
| `dictalm_3_0_12b` | 1.0 (regular-identical; H4 not applicable) | 1.631832 |
| `dictalm_3_0_1_7b` | 1.0 (regular-identical; H4 not applicable) | 1.473806 |

The DictaLM 3.0 guess of 1.0 is a parallel-ratio guess. The H4 quantity
is the pair ratio, which measured 1.0 on all three pairs.

## Ablations

`delta_R` is ablation R minus the NFC claim R. No CI.

NFD does not change Hebrew, including niqqud. The NFD delta is not a
Hebrew effect. `run_meta.json` records NFD changed 1 Hebrew sentence and
17 English sentences. The geresh ablation was not tested on this split:
no Hebrew sentence contained U+05F3 or U+05F4. The English geresh change
count is 0 by design, because English is left unchanged.

| id | nfd R | nfd delta_R | geresh R | geresh delta_R |
|---|---:|---:|---:|---:|
| `o200k_base` | 1.482134 | -0.001176 | 1.483310 | 0.000000 |
| `cl100k_base` | 3.641053 | -0.002204 | 3.643257 | 0.000000 |
| `llama3_1_8b` | 3.643062 | -0.001669 | 3.644732 | 0.000000 |
| `qwen3_1_7b` | 1.473806 | 0.000000 | 1.473806 | 0.000000 |
| `gemma3_4b` | 1.732061 | -0.001177 | 1.733237 | 0.000000 |
| `mistral_7b_v0_1` | 3.407597 | -0.001410 | 3.409008 | 0.000000 |
| `mistral_small_3_1` | 1.629400 | -0.002433 | 1.631832 | 0.000000 |
| `nemotron_nano_12b_v2` | 1.629400 | -0.002433 | 1.631832 | 0.000000 |
| `dictalm_2_0` | 1.529257 | -0.000596 | 1.529853 | 0.000000 |
| `dictalm_3_0_24b` | 1.629400 | -0.002433 | 1.631832 | 0.000000 |
| `dictalm_3_0_12b` | 1.629400 | -0.002433 | 1.631832 | 0.000000 |
| `dictalm_3_0_1_7b` | 1.473806 | 0.000000 | 1.473806 | 0.000000 |

`qwen3_1_7b` and `dictalm_3_0_1_7b` have NFD `delta_R` 0.000000, matching
the pre-run note that those two encode composed and decomposed `é` the
same.

## Round-trip failures

Failures are listed even when the count is zero. A failed sentence stays
in every headline sum.

| id | round_trip_fail_he | round_trip_fail_en |
|---|---:|---:|
| `o200k_base` | 0 | 0 |
| `cl100k_base` | 0 | 0 |
| `llama3_1_8b` | 0 | 0 |
| `qwen3_1_7b` | 0 | 0 |
| `gemma3_4b` | 0 | 0 |
| `mistral_7b_v0_1` | 0 | 0 |
| `mistral_small_3_1` | 0 | 0 |
| `nemotron_nano_12b_v2` | 0 | 0 |
| `dictalm_2_0` | 0 | 0 |
| `dictalm_3_0_24b` | 0 | 0 |
| `dictalm_3_0_12b` | 0 | 0 |
| `dictalm_3_0_1_7b` | 0 | 0 |

## Skip reasons

No registry row was skipped. `run_meta.json` has `skipped: []`. Every
tokenizer produced a claim-split R.

## What this table does not say

FLORES Hebrew is translated. The dataset card describes the English side
as source text, translated into the other languages. The headline is
still this parallel ratio.

This table is no quality ranking. It does not say that model A is better
at Hebrew. It reports no dollar savings. It reports no native-track
ratio. A DictaLM 3.0 row is not a tokenizer win.
