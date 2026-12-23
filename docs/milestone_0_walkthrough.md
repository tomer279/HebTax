# Milestone 0 Walkthrough — Contract, data, hypotheses

**Status:** NOT STARTED (walkthrough written 2026-12-14)
**Plan reference:** `plan.md`, section "Phase 0 / M0"
**This file is the lock.** There is no `ASSUMPTIONS.md`. When a later step
asks for the milestone's assumptions, read this file.

M0 measures nothing. It freezes what M1 is allowed to count, on which text,
with which tokenizer revisions, and which hypotheses those counts will be
judged against. Parallel ratios, confidence intervals, and plots belong to M1.

---

## 0. Goal and exit

### Goal

Leave a committed registry, data manifest, measurement contract, and
pre-registered hypotheses, with every listed tokenizer loading from local
cache.

### Exit checklist

- [ ] `configs/tokenizers.yaml` — every row pinned (HF commit SHA, or a
      tiktoken encoding name)
- [ ] `configs/data.yaml` — FLORES+ and Hebrew Wikipedia revisions pinned
- [ ] `configs/pair_check.yaml` — vocab diff for every `pair_with`
- [ ] `docs/PROTOCOL.md` — contract plus H1–H4 and the guess table below
- [ ] `docs/DATA.md` — sources, revisions, licenses, seed
- [ ] Every registry row loads on this machine (tokenizer files only)
- [ ] `py -3 -m pytest -q` green
- [ ] This walkthrough's close log has one entry per WP

### Proving check

`scripts/check_pairs.py` loads every row, writes `configs/pair_check.yaml`,
and exits 0. It encodes only the probe sentences in this file. It does not
open FLORES.

---

## 1. Out of scope

| Belongs to | What |
|---|---|
| M1 | Adapters, ratios, bootstrap, ablations, plots, `docs/m1_results.md` |
| M2 | Domain slices, prices, cost, context, API tokenizers (Anthropic, Google) |
| M3 | llama.cpp, Vulkan, wall time |
| Stretch | Quality, tokenizer training, other scripts, a web page |
| Nowhere in M0 | Model weights, chat templates, README claims |

A skipped gated repo is removed from the registry and named in the close log,
with the reason. A row that did not load is not a finished M0.

---

## 2. Decisions locked

The plan is silent on these. They are the contract.

| Topic | Lock |
|---|---|
| One row per vocabulary | Llama 3.x is `meta-llama/Llama-3.1-8B` only. Gemma 3 is `google/gemma-3-4b-pt` only. Sibling sizes are extra rows only if a load shows a different vocab. |
| Qwen2.5 | Provisional row `Qwen/Qwen2.5-1.5B`. WP0.2 drops it when its regular vocab and probe encodes match Qwen3-1.7B. Every `added_tokens_decoder` string is excluded from that match. |
| Checkpoint flavor | Base / pretrained repos, not Instruct, Thinking, or quantized. |
| Remote code | Load `tokenizer.json` through `transformers`. Do not pass `trust_remote_code=True`. A tokenizer that refuses without it is a skip. |
| Weights | Never downloaded. Tokenizer files only. |
| tiktoken pin | `revision` is null. `source` is the encoding name (`o200k_base` or `cl100k_base`). |
| HF pin | `revision` is the full 40-hex commit from the repo at pin time. The branch name `main` is not a pin. |
| `vocab_size` | Null until WP0.2 fills it from the loaded tokenizer. The exit test requires a positive int. |
| `pair_with` | Null, or the `id` of a row whose own `pair_with` is null. |
| API rows | `loader: api` is a legal enum value and is unused in M0. Zero such rows. |
| Identical vocab | Same vocab strings once control strings are excluded, nothing else added or removed, and `encode` of every probe matches. A control string is any `added_tokens_decoder` entry, whatever its `special` flag says. Same regular strings with different encodes are **not** identical. H4's "exactly 1.0 / not applicable" keys off this regular match (`identical_regular`). The strict string-set match, control strings included, is recorded separately and does not by itself make H4 not applicable. |
| Added token | A vocab string present in the adapted tokenizer and absent from the base. |
| Hebrew letter | A character in U+05D0–U+05EA. Niqqud (U+0591–U+05C7) and presentation forms (U+FB1D–U+FB4F) are counted in their own fields and do not increment the Hebrew-letter field. |
| Probes | The six sentences in §5. They are the only texts encoded in M0. |
| Claim split | `devtest` is named in the manifest and not loaded in M0. A smoke read, if one is needed to confirm the config, uses `dev` and writes no sentence text. |
| Alignment | M1 joins `heb_Hebr` and `eng_Latn` on `id` inside one split. Ids missing on one side are counted and stop the run. |
| Guesses | The table in §6 is copied into `PROTOCOL.md` as written. Editing a guess after that file is committed is a new pre-registration, dated in this close log, and it happens before any FLORES encode. |
| Pair-check record | Machine-readable result in `configs/pair_check.yaml`. The close log for WP0.2 quotes the identical/differ row for each pair. |
| Verdict rule (used in M1, frozen now) | Confirmed when the 95% paired-bootstrap CI lies entirely on the predicted side. Unclear when the CI covers the boundary (1.0 for a ratio, 0 for a difference). Rejected when the CI lies entirely on the other side. |
| H1 population | Every row with `pair_with: null`. H1 is confirmed only when every such row is confirmed. |
| H3 population | Newer: `o200k_base`, `gemma3_4b`, `mistral_small_3_1`. Older: `cl100k_base`, `mistral_7b_v0_1`. Confirmed only when each newer minus each older has a CI entirely below 0. Llama, Qwen, and Nemotron are outside H3. |
| Dependencies | Added in the WP that imports them. M0 does not install pandas or matplotlib. |
| Secrets | `HF_TOKEN` comes from the environment. It is never written into a config or a doc. |

---

## 3. Starting registry

Ids and repo names below are the starting list, checked against Hugging Face
on 2026-12-14. SHAs are filled in WP0.1 from the commit that was actually
downloaded. `vocab_size` stays null until WP0.2.

| id | family | loader | source | pair_with | gated |
|---|---|---|---|---|---|
| `o200k_base` | openai | tiktoken | `o200k_base` | — | no |
| `cl100k_base` | openai | tiktoken | `cl100k_base` | — | no |
| `llama3_1_8b` | llama | hf | `meta-llama/Llama-3.1-8B` | — | yes, Meta approval |
| `qwen3_1_7b` | qwen | hf | `Qwen/Qwen3-1.7B` | — | no |
| `qwen2_5_1_5b` | qwen | hf | `Qwen/Qwen2.5-1.5B` | — | no, provisional |
| `gemma3_4b` | gemma | hf | `google/gemma-3-4b-pt` | — | yes, Google terms, immediate |
| `mistral_7b_v0_1` | mistral | hf | `mistralai/Mistral-7B-v0.1` | — | no |
| `mistral_small_3_1` | mistral | hf | `mistralai/Mistral-Small-3.1-24B-Base-2503` | — | no |
| `nemotron_nano_12b_v2` | nvidia | hf | `nvidia/NVIDIA-Nemotron-Nano-12B-v2-Base` | — | no |
| `dictalm_2_0` | dicta | hf | `dicta-il/dictalm2.0` | `mistral_7b_v0_1` | no |
| `dictalm_3_0_24b` | dicta | hf | `dicta-il/DictaLM-3.0-24B-Base` | `mistral_small_3_1` | no |
| `dictalm_3_0_12b` | dicta | hf | `dicta-il/DictaLM-3.0-Nemotron-12B-Base` | `nemotron_nano_12b_v2` | no |
| `dictalm_3_0_1_7b` | dicta | hf | `dicta-il/DictaLM-3.0-1.7B-Base` | `qwen3_1_7b` | no |

If the Mistral-Small base repo has no tokenizer files, pin
`mistralai/Mistral-Small-3.1-24B-Instruct-2503` instead and write that in
the row's `notes` and in the WP0.1 close log. Same rule for any other base
repo that ships weights without a tokenizer: use the sibling repo that has
the tokenizer files, and say which one.

### OpenAI encoding notes

Re-read `tiktoken/model.py` at pin time and paste the mapping into the row
notes. As retrieved 2026-12-14, that file maps:

- `o200k_base`: names starting with `gpt-5`, `gpt-4.5-`, `gpt-4.1-`,
  `gpt-4o-`, `chatgpt-4o-`, plus `o1`, `o3`, `o4-mini`.
- `cl100k_base`: `gpt-4` and `gpt-4-*` (including turbo), `gpt-3.5-turbo`,
  `text-embedding-3-small`, `text-embedding-3-large`, `text-embedding-ada-002`.

`gpt-oss-*` uses `o200k_harmony` and is not a row.

### YAML shape

```yaml
tokenizers:
  - id: o200k_base
    family: openai
    loader: tiktoken          # hf | tiktoken | api
    source: o200k_base
    revision: null            # 40-hex SHA, or null for tiktoken
    vocab_size: null          # positive int after WP0.2
    pair_with: null
    notes: ""
```

Required keys are exactly those eight. `family` is one of `openai`, `llama`,
`qwen`, `gemma`, `mistral`, `nvidia`, `dicta`.

---

## 4. Data manifest

### Parallel track (headline)

| Field | Value |
|---|---|
| Repo | `openlanguagedata/flores_plus` |
| Configs | `heb_Hebr`, `eng_Latn` |
| Text field | `text` |
| Join field | `id` |
| Claim split | `devtest` (1,012 sentences per language on the current card) |
| Dev split | `dev` (997). Development and smoke only. |
| License | CC BY-SA 4.0 |
| Gate | Accept the terms on the dataset page while logged in. |
| Pin | 40-hex commit of the repo. The card's "version 5.0" label is not the pin. |
| Not used | `facebook/flores` (the card points at FLORES+). |

The dataset card describes the English side as source text from Wikinews,
Wikijunior, and Wikivoyage, translated into the other languages. `DATA.md`
states that, so M1's write-up keeps the translationese limitation.

### Native track (secondary)

| Field | Value |
|---|---|
| Repo | `wikimedia/wikipedia` |
| Config | `20231101.he` |
| Split | `train` (333,874 articles on the card) |
| Fields | `id`, `url`, `title`, `text` |
| License to record | The HF card for this snapshot: CC BY-SA 3.0 and GFDL. Link the card and `https://dumps.wikimedia.org/legal.html`. |
| Seed | `0`. Reserved for M2. M0 does not draw a sample. |
| Unit | Article `id`, when M2 samples. |
| Use | Language-internal metrics only. No Hebrew/English ratio from this track. |

Article text stays out of git. M0 commits the pin, not a download.

### `configs/data.yaml` shape

```yaml
parallel:
  repo: openlanguagedata/flores_plus
  revision: "<40-hex>"
  license: CC-BY-SA-4.0
  gated: true
  hebrew_config: heb_Hebr
  english_config: eng_Latn
  text_field: text
  id_field: id
  claim_split: devtest
  dev_split: dev
native:
  repo: wikimedia/wikipedia
  config: 20231101.he
  revision: "<40-hex>"
  license: "CC BY-SA 3.0 and GFDL (HF card for 20231101.he)"
  split: train
  seed: 0
```

---

## 5. Measurement contract

`src/hebtax/protocol.py` is the code contract. `docs/PROTOCOL.md` states the
same rules in prose. M1 imports the functions below and does not reimplement
them.

### Encode

1. `normalize_sentence`: Unicode NFC, then `str.strip()`. Internal whitespace
   stays, including repeated spaces. Punctuation stays.
2. Encode that string alone. `add_special_tokens=False`. No chat template,
   no BOS, no EOS.
3. Round-trip passes when `normalize_sentence(decode(ids))` equals the
   normalized sentence. A leading space that `str.strip()` removes, which
   SentencePiece decodes often add, passes. A missing character or an
   inserted internal space fails.
4. Failures are counted per tokenizer. The sentence stays in the table.

`NORMALIZE_FORM = "NFC"`. NFD is an M1 ablation, not a second M0 mode.
`ADD_SPECIAL_TOKENS = False`. `CLAIM_SPLIT = "devtest"`. `DEV_SPLIT = "dev"`.

### Word (fertility only)

`split_words` on the normalized sentence: drop characters whose Unicode
category starts with `P`, then `str.split()` with no arguments, then drop
empty strings.

Consequences, written into `PROTOCOL.md` so they are not "fixed" later:
`don't` becomes one word `dont`, and `ג'ון` becomes `גון`. A prefixed Hebrew
token such as `והילד` is one word. Hebrew therefore has fewer whitespace
words than English for the same meaning. Fertility is language-internal.
The headline number is the parallel token ratio.

### Bytes

Hebrew letters are 2 bytes in UTF-8 and English letters are 1. Bytes per
token is for byte-fallback analysis in M1. It is not a cross-language score.

### What M0 encodes

```text
PROBE_HE = (
    "הילד הלך לבית הספר.",
    "והילדים כבר חזרו.",
    "ג'ון אמר \"שלום\".",
)
PROBE_EN = (
    "The child went to school.",
    "And the children already returned.",
    "John said \"hello\".",
)
```

These sentences were written for the pair check. They are not FLORES text.
WP0.2 may record whether the two sides of a pair encode them the same. It
does not record the token counts, and it does not turn them into a ratio.

### Sanity anchors (not results, not guesses)

Dicta's Hebrew corpus was about 204B tokens with the Mistral tokenizer,
about 196B with the GPT-4 tokenizer, and about 95B with DictaLM 2.0
(arXiv 2407.07080, §4). Their card also reports fertility of 5.78 tokens per
word falling to 2.76 after the extension. Both numbers are about their
corpus and their word definition. Neither number is a FLORES parallel ratio.
`PROTOCOL.md` says this in the hypotheses section so the anchors are not
divided into a fake R.

---

## 6. Pre-registered guesses

Written 2026-12-14, before any FLORES encode. Each value is a guessed
parallel ratio `R = tokens_he / tokens_en` on `devtest`. One decimal, round
on purpose. WP0.5 copies this table into `PROTOCOL.md`.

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

The hypotheses themselves are H1–H4 in `plan.md`, unchanged:

- **H1.** Every general-purpose tokenizer (rows with `pair_with: null`) has
  `R > 1`.
- **H2.** `dictalm_2_0` has a lower R than `mistral_7b_v0_1`.
- **H3.** Each of o200k, Gemma 3, and Tekken (`mistral_small_3_1`) has a
  lower R than each of cl100k and `mistral_7b_v0_1`.
- **H4.** Each DictaLM 3.0 row has a lower R than its base. When WP0.2 marks
  that pair regular-identical, the expected R is 1.0 and H4 is "not applicable"
  for that pair. Control strings do not decide this. All three DictaLM 3.0
  pairs are regular-identical, so H4 has no applicable row. The finding is
  that DictaLM 3.0 kept its base vocab.

---

## 7. Files M0 creates

```text
plan.md                                  # already present
docs/
  milestone_0_walkthrough.md             # this file
  PROTOCOL.md                            # WP0.4 contract, WP0.5 hypotheses
  DATA.md                                # WP0.3
configs/
  tokenizers.yaml                        # WP0.1, vocab sizes filled in WP0.2
  data.yaml                              # WP0.3
  pair_check.yaml                        # WP0.2 output, committed
src/hebtax/
  __init__.py                            # WP0.1, version 0.0.0
  pairs.py                               # WP0.2, vocab diff
  protocol.py                            # WP0.4, normalize / words / constants
scripts/
  check_pairs.py                         # WP0.2, network, not a unit test
  pin_data_revision.py                   # WP0.3, prints SHAs, downloads nothing
tests/
  test_tokenizer_registry.py             # WP0.1
  test_pairs.py                          # WP0.2
  test_data_manifest.py                  # WP0.3
  test_protocol.py                       # WP0.4
  test_hypotheses.py                     # WP0.5
pyproject.toml                           # WP0.1
.gitignore                               # WP0.1: artifacts/, data/, .venv/,
                                         #   __pycache__/, .pytest_cache/, .env
```

`pyproject.toml`: name `hebtax`, Python `>=3.10`, pytest `testpaths = ["tests"]`
and `pythonpath = ["src"]`. Runtime deps land with the WP that imports them:
PyYAML in WP0.1, `transformers` and `tiktoken` in WP0.2, `huggingface_hub` in WP0.3.
`datasets` arrives in M1, where rows are first loaded.

Unit tests do not use the network and do not need `HF_TOKEN`. The two scripts
are the online checks.

---

## 8. Work packages

Branch names: `m0/wp0.1-registry`, `m0/wp0.2-pairs`, `m0/wp0.3-data`,
`m0/wp0.4-protocol`, `m0/wp0.5-hypotheses`. This repo is not a git repository
yet. Before WP0.1, initialize git and commit `plan.md` and this walkthrough
on `main`, then cut the WP branch. Do that by hand; it is not part of a WP.

The loop for each WP is `plan.md` "Workflow": plan, review the plan, tests
first, implement, review the diff, close. Close entries go in §9.

### WP0.1 — Tokenizer registry

**Files.** NEW: `pyproject.toml`, `.gitignore`, `src/hebtax/__init__.py`,
`configs/tokenizers.yaml`, `tests/test_tokenizer_registry.py`.

**Tests** (offline, fail until the YAML matches):

| Test | Expect |
|---|---|
| `test_every_row_has_required_keys` | The eight keys in §3, on every row |
| `test_hf_revision_is_full_sha` | `loader: hf` rows match `^[0-9a-f]{40}$` |
| `test_tiktoken_has_encoding_and_null_revision` | `source` is `o200k_base` or `cl100k_base`, `revision` is null |
| `test_pair_with_targets_are_bases` | Each `pair_with` is an id whose own `pair_with` is null |
| `test_no_api_loader` | No row has `loader: api` |
| `test_ids_unique` | No duplicate `id` |
| `test_starting_ids_present` | The ids in §3 are present (`qwen2_5_1_5b` may be absent only after WP0.2 drops it; until then it is required) |

`vocab_size` may be null in this WP. The positive-int check arrives in WP0.2.

**Done when:** the YAML exists, revisions are pinned, both tiktoken encodings
and every HF tokenizer file load locally, and
`py -3 -m pytest -q tests/test_tokenizer_registry.py` is green.

**Command.** `py -3 -m pytest -q tests/test_tokenizer_registry.py`

Accept the Llama and Gemma gates, and the FLORES+ terms, during this WP so
WP0.3 is not blocked. FLORES text is still not downloaded here.

### WP0.2 — Pair check

**Files.** NEW: `src/hebtax/pairs.py`, `scripts/check_pairs.py`,
`tests/test_pairs.py`, `configs/pair_check.yaml`. EDIT: `configs/tokenizers.yaml`
(`vocab_size`, and deletion of `qwen2_5_1_5b` if the vocabs match), this
walkthrough's close log.

`pairs.py` exposes:

- `token_has_hebrew_letter(token: str) -> bool` — U+05D0–U+05EA
- `token_has_niqqud(token: str) -> bool` — U+0591–U+05C7
- `diff_vocab(base: set[str], adapted: set[str]) -> VocabDiff` — counts
  added, removed, added-with-Hebrew-letter, added-with-niqqud
- `vocabs_match(diff: VocabDiff, probe_encodes_equal: bool) -> bool` —
  true only when added and removed are 0 and the probes match

`VocabDiff` is a dataclass. Give it a second public method besides field
access, for example `is_string_set_equal()`, so the class is not a single
method. `scripts/check_pairs.py` loads tokenizers from the registry, runs
those functions, writes `configs/pair_check.yaml`, and prints a one-line
summary per pair. Probe encodes are compared and then discarded.

**Tests** use hand-built string sets, no tokenizers:

| Test | Fixture | Expect |
|---|---|---|
| `test_added_hebrew_letter_counted` | base `{a}`, adapted `{a, שלום}` | added 1, hebrew 1, niqqud 0 |
| `test_niqqud_is_not_a_hebrew_letter` | adapted token is U+05B7 only | hebrew 0, niqqud 1 |
| `test_removed_token_blocks_match` | base has an extra string, probes equal | `vocabs_match` is false |
| `test_same_strings_different_probes` | equal sets, `probe_encodes_equal=False` | `vocabs_match` is false |
| `test_identical` | equal sets, probes equal | `vocabs_match` is true |
| `test_registry_vocab_sizes_filled` | the real YAML | every `vocab_size` is a positive int |
| `test_pair_check_covers_registry` | YAML plus `pair_check.yaml` | one record per non-null `pair_with`, ids match |

**Done when:** `pair_check.yaml` is committed, vocab sizes are filled, the
Qwen2.5 keep-or-drop decision is in the close log, and the pytest command
below is green.

**Command.** `py -3 -m pytest -q tests/test_pairs.py tests/test_tokenizer_registry.py`

Then run `py -3 scripts/check_pairs.py` and paste the summary lines into §9.
Those lines are vocab facts (sizes, added tokens, identical or not). They
are not parallel ratios.

### WP0.3 — Data manifest

**Files.** NEW: `configs/data.yaml`, `docs/DATA.md`,
`scripts/pin_data_revision.py`, `tests/test_data_manifest.py`.

`pin_data_revision.py` calls the Hub for the commit SHA of
`openlanguagedata/flores_plus` and `wikimedia/wikipedia` and prints them.
It does not download configs or write text. The SHAs are copied into
`data.yaml` by hand after reading the printout.

`DATA.md` records, for each source: repo, revision, license, gate, the
fields in §4, the seed, and the rule that native text never produces a
Hebrew/English ratio. It states the translationese limitation in one
paragraph.

**Tests:**

| Test | Expect |
|---|---|
| `test_parallel_revision_pinned` | 40-hex SHA |
| `test_native_revision_pinned` | 40-hex SHA |
| `test_claim_and_dev_splits` | `devtest` and `dev` as in §4 |
| `test_native_seed_is_zero` | `seed == 0` |
| `test_configs_are_flores_plus` | repo and config names as in §4 |
| `test_data_md_names_sources` | `DATA.md` contains both repo ids and both licenses |

**Done when:** both files exist, SHAs are pinned, and
`py -3 -m pytest -q tests/test_data_manifest.py` is green.

### WP0.4 — Protocol

**Files.** NEW: `src/hebtax/protocol.py`, `docs/PROTOCOL.md` (contract
sections only; hypotheses are WP0.5), `tests/test_protocol.py`.

Constants: `NORMALIZE_FORM`, `ADD_SPECIAL_TOKENS`, `CLAIM_SPLIT`,
`DEV_SPLIT`. Functions: `normalize_sentence`, `split_words`,
`round_trip_matches(normalized: str, decoded: str) -> bool`.

`PROTOCOL.md` covers encode rules, the round-trip rule, the word definition
and its Hebrew-prefix consequence, the byte rule, the claim/dev split, and
the alignment rule (join on `id`, stop if either side is missing ids). It
does not contain ratios or guesses yet.

**Tests:**

| Test | Input | Expect |
|---|---|---|
| `test_nfc_composes` | `"e\u0301"` | `"\u00e9"` |
| `test_strip_edges_keep_internal` | `"  a  b  "` | `"a  b"` |
| `test_constants` | module attrs | NFC, `add_special_tokens` false, splits `devtest` / `dev` |
| `test_split_words_strips_punctuation` | `"hello, world!"` | `["hello", "world"]` |
| `test_hebrew_prefix_is_one_word` | `"והילד."` | `["והילד"]` |
| `test_round_trip_ignores_edge_space` | normalized `"x"`, decoded `" x "` | true |
| `test_round_trip_rejects_dropped_char` | normalized `"xy"`, decoded `"x"` | false |

**Done when:** `PROTOCOL.md` states the contract, the tests pass, and no
hypothesis heading is in the file yet.

**Command.** `py -3 -m pytest -q tests/test_protocol.py`

### WP0.5 — Hypotheses

**Files.** EDIT: `docs/PROTOCOL.md` (append H1–H4, the verdict rule from §2,
the sanity-anchor paragraph from §5, and the guess table from §6).
NEW: `tests/test_hypotheses.py`.

**Tests:**

| Test | Expect |
|---|---|
| `test_hypotheses_present` | `PROTOCOL.md` contains headings H1, H2, H3, H4 |
| `test_guess_table_covers_registry` | every `id` in `tokenizers.yaml` appears in the guesses section |
| `test_h4_not_applicable_clause` | the file states that an identical vocab makes H4 not applicable and the expected ratio 1.0 |
| `test_anchor_is_not_a_ratio` | the file states that the 204B / 196B / 95B figures are not a parallel ratio |

**Done when:** the tests pass, the guess numbers match §6, and
`py -3 -m pytest -q` is green for the whole suite.

**Command.** `py -3 -m pytest -q`

---

## 9. Close log

Filled by the WP-close step. One block per finished WP.

- **WP0.1 (done).** New files: `pyproject.toml`, `.gitignore`, `src/hebtax/__init__.py` at `0.0.0`, `configs/tokenizers.yaml` with 13 pinned rows, and `tests/test_tokenizer_registry.py`.
- **Decision.** Runtime dependency is PyYAML only. Mistral-Small stayed on the base repo because it already had tokenizer files. `vocab_size` stays null, and the seven named tests are the whole suite.
- **Command.** `py -3 -m pytest -q tests/test_tokenizer_registry.py` — `7 passed in 0.04s`.
- **Numbers.** None.
- **WP0.2 (done).** New files: `src/hebtax/pairs.py`, `scripts/check_pairs.py`, `configs/pair_check.yaml`, and `tests/test_pairs.py`. Edited `configs/tokenizers.yaml` (sizes filled, `qwen2_5_1_5b` dropped), `pyproject.toml`, `tests/test_tokenizer_registry.py`, and this walkthrough (§2, §6, H4).
- **Decision.** Control strings are every `added_tokens_decoder` entry, H4 uses `identical_regular`, Hebrew counts decode GPT-2 byte pieces, and presentation forms have no field, which departs from the §2 lock. `vocab_size` is the HF string-set length, while tiktoken uses `n_vocab` (cl100k 100277 vs 100261 strings, o200k 200019 vs 200000); libraries are `transformers` 4.57.6 and `tiktoken` 0.14.0.
- **Command.** `py -3 -m pytest -q tests/test_pairs.py tests/test_tokenizer_registry.py` — `17 passed in 0.06s`.
- **Numbers.** DictaLM 2.0 added 1152 (Hebrew 1088, probes differ); the 24B and 12B pairs are regular-identical with 8 and 18 control strings swapped, the 1.7B pair is strictly identical, and Qwen2.5 was dropped after 4 control strings, so H4 has no applicable row. Vocab sizes: o200k 200019, cl100k 100277, llama 128256, qwen3 151669, gemma 262145, mistral-7b 32000, mistral-small 131072, nemotron 131072, dictalm2 33152, dictalm3 131072, 131072, and 151669.
- **WP0.3 (done).** New files: `configs/data.yaml`, `docs/DATA.md`, `scripts/pin_data_revision.py`, and `tests/test_data_manifest.py`. Edited `pyproject.toml` and this walkthrough's §7.
- **Decision.** The pin is `dataset_info(repo).sha`, and it matched the `list_repo_commits` tip for both repos. FLORES+ is gated (`auto`); Hebrew Wikipedia is not. Direct dependency is `huggingface_hub` 0.36.2. `datasets` waits for M1.
- **Command.** `py -3 -m pytest -q tests/test_data_manifest.py` — `6 passed in 0.03s`.
- **Numbers.** None.
- **WP0.4 (done).** New files: `src/hebtax/protocol.py`, `docs/PROTOCOL.md` (contract only), and `tests/test_protocol.py`.
- **Decision.** `split_words` expects an already normalized sentence and `str.split()` drops empty pieces; tests also pin apostrophe, geresh, niqqud, the fi ligature, punctuation kept by normalize, an inserted internal space, and NFC on the decoded side. Format characters, maqaf, and the second `ADD_SPECIAL_TOKENS` in `scripts/check_pairs.py` wait.
- **Command.** `py -3 -m pytest -q tests/test_protocol.py` — `14 passed in 0.02s`.
- **Numbers.** None.
- **WP0.5 (done).** Edited `docs/PROTOCOL.md` with H1–H4, the verdict rule, the sanity anchors, and the §6 guess table. New file: `tests/test_hypotheses.py`.
- **Decision.** H1 and H3 population rules from §2 are in the doc. H4 says an identical regular vocab makes it not applicable at 1.0, and control strings do not decide that. The anchor ends "not divided into a fake R" instead of the walkthrough's note to itself. H2 and H4 have no stated difference sign. Extra sentences, and deleting the 2026-12-14 line, are not tested.
- **Command.** `py -3 -m pytest -q` — `41 passed in 0.13s`.
- **Numbers.** None.

<!--
- **WP0.x (done).** What changed, by file.
- **Decision.** Choices made where the spec was silent.
- **Command.** The pytest command and its summary line.
- **Numbers.** Vocab sizes and pair-check counts, or None.
-->

---

## 10. Before the first WP

1. Create a virtualenv with Python 3.10 or newer.
2. `git init`, commit `plan.md` and `docs/milestone_0_walkthrough.md` on
   `main`, then branch `m0/wp0.1-registry`.
3. Put `HF_TOKEN` in the environment. Accept terms for
   `meta-llama/Llama-3.1-8B`, `google/gemma-3-4b-pt`, and
   `openlanguagedata/flores_plus`.
4. Open the WP0.1 plan step. Implement only that WP's files.
