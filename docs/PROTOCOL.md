# Protocol

The code contract is `src/hebtax/protocol.py`. M1 imports those functions and does not reimplement them.

## Encode

`normalize_sentence` applies Unicode NFC, then `str.strip()`. Internal whitespace stays, including repeated spaces. Punctuation stays.

Encode that string alone. `add_special_tokens` is false. No chat template, no BOS, no EOS.

`NORMALIZE_FORM` is `NFC`. NFD is an M1 ablation, not a second M0 mode.

## Round trip

A round trip passes when `normalize_sentence` of the decoded string equals the normalized sentence. A leading or trailing space that `str.strip()` removes passes. SentencePiece decodes often add that space. A missing character fails. An inserted internal space fails.

Failures are counted per tokenizer. The sentence stays in the table.

## Word

`split_words` runs on the normalized sentence. It drops characters whose Unicode category starts with `P`, then splits on whitespace. Empty pieces are dropped.

`don't` becomes one word, `dont`. `ג'ון` becomes `גון`. A prefixed Hebrew token such as `והילד` is one word. Hebrew therefore has fewer whitespace words than English for the same meaning. Fertility is language-internal. The headline number is the parallel token ratio.

## Bytes

Hebrew letters are 2 bytes in UTF-8. English letters are 1. Bytes per token is for byte-fallback analysis in M1. It is not a cross-language score.

## Splits

The claim split is `devtest`. The dev split is `dev`, for development and smoke only.

## Alignment

M1 joins `heb_Hebr` and `eng_Latn` on `id` inside one split. Ids missing on one side are counted and stop the run.

## H1

Every general-purpose tokenizer (rows with `pair_with: null`) has R > 1. H1 is confirmed only when every such row is confirmed.

## H2

`dictalm_2_0` has a lower R than `mistral_7b_v0_1`.

## H3

Each of `o200k_base`, `gemma3_4b`, and Tekken (`mistral_small_3_1`) has a lower R than each of `cl100k_base` and `mistral_7b_v0_1`. Llama, Qwen, and Nemotron are outside H3. Confirmed only when each newer minus each older has a CI entirely below 0.

## H4

Each DictaLM 3.0 row has a lower R than its base. An identical vocab (regular-identical) makes H4 not applicable and the expected ratio 1.0. Control strings do not decide this. All three DictaLM 3.0 pairs are regular-identical, so H4 has no applicable row. The finding is that DictaLM 3.0 kept its base vocab.

## Verdict

Confirmed when the 95% paired-bootstrap CI lies entirely on the predicted side. Unclear when the CI covers the boundary (1.0 for a ratio, 0 for a difference). Rejected when the CI lies entirely on the other side.

## Sanity anchors

Dicta's Hebrew corpus was about 204B tokens with the Mistral tokenizer, about 196B with the GPT-4 tokenizer, and about 95B with DictaLM 2.0 (arXiv 2407.07080, §4). Their card also reports fertility of 5.78 tokens per word falling to 2.76 after the extension. Both numbers are about their corpus and their word definition. Neither number is a FLORES parallel ratio, so the anchors are not divided into a fake R.

## Guesses

Written 2026-12-14, before any FLORES encode. Each value is a guessed parallel ratio R = tokens_he / tokens_en on `devtest`. One decimal, round on purpose.

| id | Guessed R |
|---|---|
| `cl100k_base` | 2.4 |
| `o200k_base` | 1.7 |
| `llama3_1_8b` | 2.0 |
| `qwen3_1_7b` | 1.8 |
| `gemma3_4b` | 1.6 |
| `mistral_7b_v0_1` | 3.0 |
| `mistral_small_3_1` | 1.8 |
| `nemotron_nano_12b_v2` | 1.9 |
| `dictalm_2_0` | 1.6 |
| `dictalm_3_0_24b` | 1.0 (regular-identical; H4 not applicable) |
| `dictalm_3_0_12b` | 1.0 (regular-identical; H4 not applicable) |
| `dictalm_3_0_1_7b` | 1.0 (regular-identical; H4 not applicable) |
