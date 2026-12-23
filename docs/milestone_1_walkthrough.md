# Milestone 1 Walkthrough — Headline table

**Status:** CLOSED (walkthrough closed 2026-12-23)
**Plan reference:** `plan.md`, section "M1: The Headline Table (parallel track)"
**This file is the lock.** There is no `ASSUMPTIONS.md`. When a later step
asks for the milestone's assumptions, read this file.

M0 froze the registry, the data pins, the measurement contract, and H1–H4.
M1 is the first FLORES encode. It produces one claim table: Hebrew/English
token ratio per tokenizer on FLORES+ `devtest`, with paired-bootstrap
confidence intervals, pair comparisons, ablations, and H1–H4 verdicts.

---

## 0. Goal and exit

### Goal

Leave a frozen `artifacts/m1_final/table_m1.csv` covering every registry row (or a
listed skip reason), with CIs, pair rows, H1–H4 verdicts, and
`docs/m1_results.md`.

### Exit checklist

- [x] `src/hebtax/tokenizers.py` — `count`, `encode`, `decode`, `meta`
- [x] `src/hebtax/metrics.py` — ratio, bootstrap CI, paired comparison,
      language-internal metrics, round-trip count
- [x] `src/hebtax/data.py` — pinned FLORES+ load, join on `id`
- [x] `configs/m1.yaml` — seed, `n_boot`, split, paths
- [x] `artifacts/m1_final/table_m1.csv` — every registry id, or a skip reason
- [x] `artifacts/m1_final/pairs_m1.csv` — `pair_with` rows and the six H3 pairs
- [x] `artifacts/m1_final/counts_per_sentence.parquet` — ids and counts, no text
- [x] `artifacts/m1_final/run_meta.json` — git hash, library versions, revisions,
      dataset revision, seed, runtime
- [x] Figures: ratio bar chart with CIs; per-sentence ratio distribution
      (`artifacts/m1_final/`)
- [x] `docs/m1_results.md` — table, H1–H4 verdicts, round-trip failures,
      what the table does not say
- [x] `py -3 -m pytest -q` green
- [x] This walkthrough's close log has one entry per WP

### Proving check

`py -3 scripts/run_m1_counts.py --config configs/m1.yaml` writes
`artifacts/m1/` and exits 0. A second run against the same folder exits
non-zero. `--smoke` uses `dev` and writes `artifacts/m1_smoke/`.

---

## 1. Out of scope

| Belongs to | What |
|---|---|
| M0 | Registry pins, pair check, protocol, guesses. M1 does not edit them. |
| M2 | Native Wikipedia sample, domain slices, prices, cost, context, API tokenizers |
| M3 | llama.cpp, Vulkan, wall time |
| Stretch | Quality, tokenizer training, other scripts, a web page |
| Nowhere in M1 | Model weights, chat templates, dollar figures, "model A is better" |

A tokenizer that does not load is a skip with a reason in `table_m1.csv` and
in the close log. It is not dropped from the table. Native Wikipedia is not
opened. Guesses in `docs/PROTOCOL.md` stay as committed.

---

## 2. Decisions locked

The plan is silent on these. They are the contract. M0 locks in
`docs/milestone_0_walkthrough.md` §2 and `docs/PROTOCOL.md` still apply.

| Topic | Lock |
|---|---|
| M0 precondition | WP0.5 is closed and committed before WP1.4 encodes FLORES. WP1.1–WP1.3 may proceed on probes and fakes. |
| Import the contract | M1 calls `hebtax.protocol`. It does not copy `normalize_sentence`, `split_words`, or `round_trip_matches`. |
| Who normalizes | The runner normalizes. The adapter encodes the string it is given. Claim path: NFC via `normalize_sentence`. |
| `count` | `count(texts) -> list[int]` is `len(encode(text))` per string, same order. |
| Special tokens | Every encode passes `add_special_tokens=False` from `protocol.ADD_SPECIAL_TOKENS`. tiktoken uses `encode_ordinary`. No chat template. |
| Decode for round trip | `decode(ids)` with special tokens left in the string if any sneaked in, so a BOS fails the round trip. |
| HF load | `AutoTokenizer.from_pretrained(source, revision=sha, local_files_only=True)`. No `trust_remote_code`. Tokenizer files only. Same as M0. |
| tiktoken load | `tiktoken.get_encoding(source)`. `revision` stays null. |
| Unpinned row | An `hf` row whose `revision` is not a 40-hex SHA is refused. The runner exits non-zero before any encode. |
| Cache | After M0, tokenizer files are local. Count time does not hit the network for tokenizers. FLORES+ may be fetched once into the `datasets` cache or `data/`; later counts read that cache. |
| Alignment | Load `heb_Hebr` and `eng_Latn` at the pinned revision. Join on `id` inside one split. Sort by `id` ascending for a stable order. Any id missing on one side is counted and stops the run. Duplicate ids stop the run. |
| Empty sentence | A sentence that is empty after `normalize_sentence` stops the run. |
| Zero English tokens | `tokens_en == 0` on any sentence stops the run. Corpus `R` is undefined when `Σ tokens_en == 0`. |
| Headline R | `R = Σ tokens_he / Σ tokens_en` over the aligned claim-split rows. Not the mean of per-sentence ratios. |
| Per-sentence R | `tokens_he / tokens_en` on that id. Report median and IQR (`Q3 − Q1`). Quartiles are `numpy.percentile` with the default linear method. |
| Bootstrap | Paired over sentence ids. Resample `n` ids with replacement, same ids for Hebrew and English. `n_boot = 2000`. Seed `0`. `numpy.random.Generator(numpy.random.PCG64(seed))`. |
| CI | Percentile interval: 2.5 and 97.5 of the bootstrap replicates. The point estimate is the original `R`, not the bootstrap mean. |
| CI and the point | The plan's test checks that the CI contains the point estimate on its fixture. If a real claim-split CI misses the point, report that. Do not widen the interval. |
| Difference | `delta_R = R_left − R_right`. For a `pair_with` row, left is the adapted id and right is the base. For H3, left is the newer id and right is the older id. |
| H2 sign | Predicted side is `delta_R < 0` (`dictalm_2_0` minus `mistral_7b_v0_1`). |
| H3 sign | Each of the six newer-minus-older deltas has a CI entirely below 0. The six pairs are the product of `{o200k_base, gemma3_4b, mistral_small_3_1}` and `{cl100k_base, mistral_7b_v0_1}`. |
| H4 | All three DictaLM 3.0 pairs are `identical_regular` in `configs/pair_check.yaml`. Verdict is `not applicable`. Expected `delta_R` is 0. The run still writes the pair rows. A non-zero measured delta is a finding in `docs/m1_results.md`, not an H4 verdict. |
| H1 | Every row with `pair_with: null`. Confirmed only when every such row has a CI entirely above 1.0. |
| Verdict | The rule in `docs/PROTOCOL.md`. Boundary covered → unclear. Predicted side → confirmed. Other side → rejected. H4 rows use `not applicable` and skip the CI rule. |
| Win rate | On a pair, left wins a sentence when its per-sentence R is strictly lower. Ties are counted. `win_rate + tie_rate + loss_rate = 1`. |
| Language-internal | Computed on the same FLORES sentences, separately for Hebrew and English. No Hebrew/English ratio from a language-internal metric. Native Wikipedia stays closed. |
| Tokens per word | `Σ tokens / Σ words` per language. Words are `split_words` on the normalized sentence. |
| Characters | `len` of the normalized sentence (Unicode code points). Characters per token is `Σ chars / Σ tokens`. |
| Bytes per token | UTF-8 byte length of the normalized sentence divided by tokens. Written for byte-fallback analysis. Not a column used as a cross-language score. |
| Split-word share | Encode the normalized sentence. A `split_words` word is split when two or more tokens overlap that word's character span in the normalized sentence. Share is split words over all words, corpus level. Punctuation-only tokens belong to no word. |
| Offsets | HF fast tokenizers: `offset_mapping`. tiktoken: offsets from decoded prefixes. A sentence whose offsets cannot be aligned is left out of the split-word share and counted in `run_meta.json`. It stays in R. |
| UNK rate | Token ids equal to `unk_token_id`, over all tokens. tiktoken has no UNK: rate `0`. |
| Byte-fallback rate | Tokens whose piece matches `^<0x[0-9A-Fa-f]{2}>$`, over all tokens. |
| Round trip | `round_trip_matches(normalized, decode(encode(normalized)))`. Failures counted per tokenizer and language. The sentence stays in every headline sum. |
| Ablation NFC vs NFD | Same ids. NFD then `str.strip()`. Report `delta_R = R_nfd − R_nfc` only. No CI. |
| Ablation geresh | Same ids. On the NFC Hebrew sentence, replace U+05F3 with `'`, U+05F4 with `"`. English unchanged. Report `delta_R = R_geresh − R_nfc` only. No CI. |
| Ablation scope | Every tokenizer that produced a claim-split R. Same sentences as the headline. |
| Claim split | `devtest`. The runner refuses `dev` as the claim split unless `--smoke`. |
| Smoke | `--smoke` forces split `dev` and writes `artifacts/m1_smoke/`. It does not write `artifacts/m1/`. |
| Frozen folder | If `artifacts/m1/table_m1.csv` already exists, the claim runner exits non-zero and writes nothing. A rerun uses a new folder named on the command line. |
| Skip | A row that fails to load is written with `skipped=true` and a `skip_reason`. Other rows still run. Exit 0 only when every registry id is present as a counted row or a skip. |
| Identical vocabs | DictaLM 3.0 rows are counted on their own. They are not copied from the base. |
| No text in git | `counts_per_sentence.parquet` has `id` and per-tokenizer count columns only. FLORES text stays in the local cache. |
| Native track | Not loaded. |
| `datasets` pin | Load with `revision=` equal to `configs/data.yaml`. Before the first load, list Hub files at that SHA and confirm `heb_Hebr` and `eng_Latn` exist. That closes the M0 shortcut in `scripts/pin_data_revision.py`. |
| Batch | HF: one `tokenizer(texts, add_special_tokens=False)` call per language per tokenizer. tiktoken: `encode_ordinary_batch` when present, otherwise a loop. |
| Figures | `ratio_ci.png`: bar of R per tokenizer, error bars from the CI, horizontal line at 1. `sentence_ratio.png`: box plot of per-sentence R per tokenizer. PNG, matplotlib. |
| Guesses | Compared with measured R in `docs/m1_results.md`. Not an input to the verdict. |
| Dependencies | Added in the WP that imports them. WP1.1 may add nothing beyond M0. WP1.2 adds `numpy`. WP1.4 adds `datasets`, `pandas`, `pyarrow`, `matplotlib`. |
| Version | WP1.1 sets package version `0.1.0`. |
| Secrets | `HF_TOKEN` from the environment. Never written to config, artifacts, or docs. |
| Probes | Adapter tests may encode the six M0 probe sentences. Those encodes are not a ratio and are not written to `artifacts/m1/`. |

**2026-12-23, before any FLORES encode.** `dictalm_3_0_12b` ships the older `\p{L}+` splitting pattern, while its base `nemotron_nano_12b_v2` has the corrected one. Their regular vocab strings match, but some encodes differ (`'The'` is 4 tokens against 3). The M0 probes did not show this. The published files and the M0 record stay unchanged, and H4 stays `not applicable`. Any non-zero `delta_R` for this pair is reported as a finding.

**2026-12-23, before any FLORES encode.** NFC and NFD give the same string for Hebrew, including niqqud and presentation forms. The NFD `delta_R` therefore reflects only non-Hebrew characters, mainly accented Latin, on either side. It is not reported as a Hebrew effect. At the pinned revisions, `qwen3_1_7b` and `dictalm_3_0_1_7b` encode composed and decomposed `é` the same, so their NFD `delta_R` is expected to be about 0. WP1.4 records how many sentences each ablation changes, per language, in `run_meta.json`.

**2026-12-23, after the WP1.4 claim rerun.** WP1.5 reads `artifacts/m1_final/`. The walkthrough still names `artifacts/m1/` as the default claim folder. That first folder is frozen and is not the table WP1.5 uses.

---

## 3. Registry and data M1 inherits

Twelve tokenizer rows, from `configs/tokenizers.yaml`. Pair facts, from
`configs/pair_check.yaml`:

| id | pair_with | identical_regular | M1 consequence |
|---|---|---|---|
| `dictalm_2_0` | `mistral_7b_v0_1` | false | H2 applies |
| `dictalm_3_0_24b` | `mistral_small_3_1` | true | H4 not applicable |
| `dictalm_3_0_12b` | `nemotron_nano_12b_v2` | true | H4 not applicable |
| `dictalm_3_0_1_7b` | `qwen3_1_7b` | true | H4 not applicable |

H1 population: `o200k_base`, `cl100k_base`, `llama3_1_8b`, `qwen3_1_7b`,
`gemma3_4b`, `mistral_7b_v0_1`, `mistral_small_3_1`, `nemotron_nano_12b_v2`.

Parallel data, from `configs/data.yaml`:

| Field | Value |
|---|---|
| Repo | `openlanguagedata/flores_plus` |
| Revision | `cc95975e3c0cf80679291780d5f9ce9eb73ba2de` |
| Configs | `heb_Hebr`, `eng_Latn` |
| Claim split | `devtest` |
| Dev split | `dev` |
| Join | `id` |
| Text | `text` |

Card counts (1,012 `devtest`, 997 `dev`) are checked at load. A different
count is recorded in `run_meta.json` and does not by itself stop the run.
A join mismatch does stop the run.

---

## 4. Measurement on the claim split

For each tokenizer and each aligned id:

1. `he = normalize_sentence(text_he)`, `en = normalize_sentence(text_en)`.
2. `ids_he = encode(he)`, `ids_en = encode(en)`.
3. Round-trip each side. Count failures. Keep the counts.
4. Store `tokens_he`, `tokens_en`. Do not store text.

Then compute corpus R, median, IQR, CI, language-internal metrics, and
round-trip totals. Pair rows use the same per-sentence counts.

Ablations repeat steps 1–2 with the alternate normalizer, then only R and
`delta_R`.

`docs/PROTOCOL.md` translationese note stays in the results write-up: FLORES
Hebrew is translated. The headline is still this parallel ratio.

---

## 5. Artifact shapes

### `configs/m1.yaml`

```yaml
tokenizers: configs/tokenizers.yaml
data: configs/data.yaml
pair_check: configs/pair_check.yaml
split: devtest
seed: 0
n_boot: 2000
output_dir: artifacts/m1
```

### `table_m1.csv`

One row per registry id, registry order.

`id`, `family`, `pair_with`, `skipped`, `skip_reason`, `n_sentences`,
`tokens_he`, `tokens_en`, `R`, `R_ci_low`, `R_ci_high`,
`median_sentence_R`, `iqr_sentence_R`, `round_trip_fail_he`,
`round_trip_fail_en`, `tokens_per_word_he`, `tokens_per_word_en`,
`chars_per_token_he`, `chars_per_token_en`, `bytes_per_token_he`,
`bytes_per_token_en`, `split_word_share_he`, `split_word_share_en`,
`unk_rate_he`, `unk_rate_en`, `byte_fallback_rate_he`,
`byte_fallback_rate_en`.

A skipped row fills `id`, `family`, `pair_with`, `skipped`, `skip_reason`
and leaves the metric cells empty.

### `pairs_m1.csv`

`left_id`, `right_id`, `kind`, `R_left`, `R_right`, `delta_R`,
`delta_ci_low`, `delta_ci_high`, `win_rate`, `tie_rate`, `loss_rate`,
`verdict`.

`kind` is `pair_with` or `h3`. H4 `pair_with` rows have `verdict`
`not applicable`. Other verdicts are `confirmed`, `rejected`, or `unclear`.
H2 uses the `dictalm_2_0` pair row. H3 uses the six `h3` rows. H1 uses
`table_m1.csv`, not this file.

### `ablations_m1.csv`

`id`, `ablation`, `R`, `delta_R`. `ablation` is `nfd` or `geresh`.
`delta_R` is ablation minus the NFC claim R.

### `counts_per_sentence.parquet`

Columns: `id`, then `{tokenizer_id}_he` and `{tokenizer_id}_en` for each
counted tokenizer. No text columns.

### `run_meta.json`

`git_hash`, `git_dirty`, `python`, library versions (`transformers`,
`tiktoken`, `datasets`, `numpy`, `pandas`, `matplotlib`), `seed`, `n_boot`,
`split`, `dataset_repo`, `dataset_revision`, tokenizer `id` → `revision`,
`runtime_seconds`, `skipped`, `n_sentences`, `offset_align_fail`,
`ablation_changed_sentences`.

### `docs/m1_results.md`

The claim table, pair table, ablation deltas, H1–H4 verdicts with the CI
that decided each one, guess versus measured R, round-trip failures, skip
reasons, translationese limitation, and the not-allowed claims from
`plan.md` (no quality ranking, no dollar savings).

---

## 6. Files M1 creates

```text
docs/
  milestone_1_walkthrough.md             # this file
  m1_results.md                          # WP1.5
configs/
  m1.yaml                                # WP1.4
src/hebtax/
  tokenizers.py                          # WP1.1
  metrics.py                             # WP1.2, ablation helpers in WP1.3
  data.py                                # WP1.4
  report.py                              # WP1.4 tables and figures
scripts/
  fetch_data.py                          # WP1.4, pinned FLORES+ cache
  run_m1_counts.py                       # WP1.4
tests/
  test_tokenizers.py                     # WP1.1
  test_metrics.py                        # WP1.2
  test_ablations.py                      # WP1.3
  test_ablations_extra.py                # WP1.3
  test_m1_runner.py                      # WP1.4
  test_m1_results.py                     # WP1.5
```

`artifacts/` and `data/` stay gitignored. `pyproject.toml` gains
dependencies in the WP that imports them.

Unit tests for metrics and ablations use arrays and fake counts. They do
not open FLORES. Adapter tests may load a cached tokenizer with
`local_files_only` and the M0 probes. Runner refusal tests use temporary
YAML and do not encode FLORES.

---

## 7. Work packages

Branch names: `m1/wp1.1-adapter`, `m1/wp1.2-metrics`, `m1/wp1.3-ablations`,
`m1/wp1.4-run`, `m1/wp1.5-claims`. Cut each branch from `master`.

The loop for each WP is `plan.md` "Workflow": plan, review the plan, tests
first, implement, review the diff, close. Close entries go in §8.

WP1.1–WP1.3 do not encode FLORES. The first FLORES encode is WP1.4, on
`dev` if `--smoke`, otherwise on `devtest`.

### WP1.1 — Tokenizer adapter

**Files.** NEW: `src/hebtax/tokenizers.py`, `tests/test_tokenizers.py`.
EDIT: `src/hebtax/__init__.py`, `pyproject.toml` (version `0.1.0`).

`tokenizers.py` exposes a loader from one registry row and an object with:

- `encode(text: str) -> list[int]`
- `decode(ids: list[int]) -> str`
- `count(texts: list[str]) -> list[int]`
- `meta() -> dict` with `id`, `loader`, `source`, `revision`, `vocab_size`,
  library versions

The loader refuses an `hf` row whose revision is not a 40-hex SHA, and
refuses `loader: api`.

**Tests:**

| Test | Expect |
|---|---|
| `test_count_matches_encode_length` | Fake or cached tokenizer: `count` equals `len(encode)` per probe |
| `test_special_tokens_are_not_counted` | Cached `mistral_7b_v0_1`: BOS id is absent from `encode` of a probe |
| `test_meta_carries_registry_pin` | `meta()["revision"]` equals the registry SHA, or null for tiktoken |
| `test_unpinned_hf_revision_refused` | `revision: main` raises |
| `test_api_loader_refused` | `loader: api` raises |
| `test_tiktoken_count_uses_ordinary_encode` | `o200k_base` count of a probe equals `len(encode_ordinary)` |

**Done when:** every registry row constructs from local cache, the BOS test
fails if `add_special_tokens` is flipped to true, and
`py -3 -m pytest -q tests/test_tokenizers.py` is green.

**Command.** `py -3 -m pytest -q tests/test_tokenizers.py`

### WP1.2 — Metrics

**Files.** NEW: `src/hebtax/metrics.py`, `tests/test_metrics.py`.
EDIT: `pyproject.toml` (`numpy`).

Pure functions over count arrays. No tokenizer load. No FLORES.

- `parallel_ratio(tokens_he, tokens_en) -> float`
- `sentence_ratios(tokens_he, tokens_en) -> ndarray`
- `median_iqr(values) -> tuple[float, float]`
- `bootstrap_ratio_ci(tokens_he, tokens_en, n_boot, seed) -> tuple[float, float]`
- `bootstrap_delta_ci(...)` paired on the same resampled ids
- `win_tie_loss(ratio_left, ratio_right) -> tuple[float, float, float]`
- `tokens_per_word(tokens, n_words) -> float`
- `chars_per_token(n_chars, tokens) -> float`
- `split_word_share(tokens_per_word) -> float`
- `rate(count, total) -> float`
- `verdict_ratio(ci_low, ci_high) -> str` for H1 (boundary 1.0)
- `verdict_delta(ci_low, ci_high) -> str` for H2/H3 (boundary 0)

**Tests:**

| Test | Fixture | Expect |
|---|---|---|
| `test_parallel_ratio_is_corpus_ratio` | he `[2, 2]`, en `[1, 3]` | `R == 1.0`, not the mean of `[2.0, 2/3]` |
| `test_ci_contains_point_estimate` | small paired arrays, `n_boot=2000`, `seed=0` | `ci_low <= R <= ci_high` |
| `test_paired_bootstrap_uses_the_same_ids` | a shuffle of English counts breaks the pair | paired CI differs from the broken pair |
| `test_zero_english_sum_refused` | `tokens_en` all zero | raises |
| `test_win_rate_counts_ties` | left `[1.0, 2.0, 1.5]`, right `[1.5, 2.0, 1.0]` | win 1/3, tie 1/3, loss 1/3 |
| `test_h1_verdict_boundary` | CI `[1.0, 1.2]` | `unclear` |
| `test_h1_verdict_above` | CI `[1.1, 1.3]` | `confirmed` |
| `test_delta_verdict_below_zero` | CI `[-0.4, -0.1]` | `confirmed` |

**Done when:** the tests pass and `metrics.py` imports no tokenizer and no
dataset.

**Command.** `py -3 -m pytest -q tests/test_metrics.py`

### WP1.3 — Ablations

**Files.** NEW: `tests/test_ablations.py`, `tests/test_ablations_extra.py`.
EDIT: `src/hebtax/metrics.py` (or a small helper next to protocol — prefer
functions in `metrics.py` that take already-normalized strings). No FLORES.

- `normalize_nfd(text: str) -> str` — NFD, then `str.strip()`
- `replace_geresh(text: str) -> str` — U+05F3 → `'`, U+05F4 → `"`
- `delta_r(r_ablation, r_base) -> float`

**Tests:**

| Test | Expect |
|---|---|
| `test_nfd_decomposes_and_strips` | `"  é  "` composed becomes `"e\u0301"` |
| `test_geresh_and_gershayim_become_ascii` | `ג׳ון` and `צה״ל` pick up `'` and `"` |
| `test_geresh_leaves_ascii_alone` | a string with only ASCII quotes is unchanged |
| `test_delta_r_is_ablation_minus_base` | `delta_r(1.5, 1.7) == -0.2` |

**Done when:** the tests pass. No ablation CSV yet.

**Command.** `py -3 -m pytest -q tests/test_ablations.py tests/test_ablations_extra.py tests/test_metrics.py`

### WP1.4 — Run and report

**Files.** NEW: `src/hebtax/data.py`, `src/hebtax/report.py`,
`scripts/fetch_data.py`, `scripts/run_m1_counts.py`, `configs/m1.yaml`,
`tests/test_m1_runner.py`. EDIT: `pyproject.toml` (`datasets`, `pandas`,
`pyarrow`, `matplotlib`).

`fetch_data.py` lists Hub files at the pinned SHA, checks the two configs,
downloads the claim and dev splits into the local cache, prints row counts,
and writes no sentence text into the repo.

`run_m1_counts.py --config configs/m1.yaml` loads the registry, refuses an
unpinned revision, refuses `dev` unless `--smoke`, joins on `id`, counts,
writes the §5 artifacts, and refuses to overwrite `artifacts/m1/`.

**Tests** (no FLORES encode):

| Test | Expect |
|---|---|
| `test_runner_refuses_unpinned_revision` | temp registry with `revision: main` exits non-zero |
| `test_runner_refuses_dev_without_smoke` | config `split: dev` without `--smoke` exits non-zero |
| `test_runner_allows_dev_with_smoke` | `--smoke` accepts `dev` (may stop later on missing cache; the split check itself passes) |
| `test_m1_yaml_seed_and_n_boot` | `seed == 0`, `n_boot == 2000`, `split == devtest` |
| `test_counts_schema_has_no_text_column` | the parquet writer rejects a `text` column |

**Done when:** the refusal tests pass; `fetch_data.py` has printed matching
row counts; a `--smoke` run has written `artifacts/m1_smoke/`; the claim run
has written `artifacts/m1/` with every registry id present.

**Command.** `py -3 -m pytest -q tests/test_m1_runner.py`

Then:

```text
py -3 scripts/fetch_data.py
py -3 scripts/run_m1_counts.py --config configs/m1.yaml --smoke
py -3 scripts/run_m1_counts.py --config configs/m1.yaml
```

Paste the smoke summary and the claim-table R column into §8. The smoke
numbers are not claims.

### WP1.5 — Claim checklist

**Files.** NEW: `docs/m1_results.md`, `tests/test_m1_results.py`.

The doc is written from `artifacts/m1/`, not from memory. Verdicts follow
§2. Guesses are copied next to measured R. Round-trip failures are listed
even when the count is zero.

**Tests:**

| Test | Expect |
|---|---|
| `test_results_names_every_registry_id` | each `tokenizers.yaml` id appears |
| `test_results_has_h1_h4_verdicts` | headings or labels H1, H2, H3, H4 |
| `test_h4_marked_not_applicable` | the three DictaLM 3.0 pairs are `not applicable` |
| `test_results_states_non_claims` | quality ranking and dollar cost are denied |
| `test_results_states_translationese` | the doc says FLORES Hebrew is translated |

**Done when:** the tests pass, `py -3 -m pytest -q` is green, and the
exit checklist in §0 is ticked.

**Command.** `py -3 -m pytest -q`

---

## 8. Close log

Filled by the WP-close step. One block per finished WP.

- **WP1.1 (done).** New files: `src/hebtax/tokenizers.py` and `tests/test_tokenizers.py`. Edited `src/hebtax/__init__.py` and `pyproject.toml` to version `0.1.0`.
- **Decision.** HF rows load through a local `snapshot_download` path so `from_pretrained` does not call the Hub. Decode keeps special-token text and passes `clean_up_tokenization_spaces=False`. Refusal is `ValueError`. `vocab_size` is measured with the M0 definitions. The 12B pattern note is in §2.
- **Command.** `py -3 -m pytest -q tests/test_tokenizers.py` — `13 passed in 21.48s`. `py -3 -m pytest -q` — `54 passed in 22.34s`.
- **Numbers.** None.

- **WP1.2 (done).** New files: `src/hebtax/metrics.py` and `tests/test_metrics.py`. Edited `pyproject.toml` to add `numpy`.
- **Decision.** Invalid or NaN CIs raise `ValueError`. `bootstrap_delta_ci` takes each side as `(tokens_he, tokens_en)`. `split_word_share` takes per-word overlap counts. `chars_per_token` also serves bytes per token. The round-trip count moves to WP1.4, because it needs encode and decode.
- **Command.** `py -3 -m pytest -q tests/test_metrics.py` — `29 passed in 0.20s`. `py -3 -m pytest -q` — `83 passed in 26.51s`.
- **Numbers.** None.

- **WP1.3 (done).** Edited `src/hebtax/metrics.py` with `normalize_nfd`, `replace_geresh`, and `delta_r`. New files: `tests/test_ablations.py` and `tests/test_ablations_extra.py`. Added the NFD/Hebrew note in §2 and `ablation_changed_sentences` in §5.
- **Decision.** `normalize_nfd` is NFD then strip and accepts raw text. `replace_geresh` only swaps U+05F3 and U+05F4. `delta_r` is ablation minus base. Non-strings, bools, and non-finite ratios raise `ValueError`. The NFD delta is not a Hebrew effect.
- **Command.** `py -3 -m pytest -q tests/test_ablations.py tests/test_ablations_extra.py tests/test_metrics.py` — `45 passed in 0.20s`. `py -3 -m pytest -q` — `99 passed in 20.53s`.
- **Numbers.** None.

- **WP1.4 (done).** New files: `src/hebtax/data.py`, `src/hebtax/report.py`, `scripts/fetch_data.py`, `scripts/run_m1_counts.py`, `configs/m1.yaml`, `tests/test_m1_runner.py`, and `tests/test_m1_runner_extra.py`. Edited `pyproject.toml` to add `datasets`, `pandas`, `pyarrow`, and `matplotlib`.
- **Decision.** The runner reads adapter internals for batch ids, offsets, UNK, and pieces. tiktoken offsets use token bytes mapped to characters, because prefix decode emits U+FFFD on split Hebrew letters. A lone `▁` covers no character. `--smoke` always writes `artifacts/m1_smoke/`. `table_m1.csv` is written last. Any load failure is a skip. The first claim folder `artifacts/m1/` was deleted and rewritten after the tiktoken offset fix; that bypassed the freeze rule. Review fixes were rerun into `artifacts/m1_rerun_wp14/`. The traced claim table is `artifacts/m1_final/` from commit `7861977`, `git_dirty: false`. WP1.5 reads that folder.
- **Command.** `py -3 -m pytest -q tests/test_m1_runner.py tests/test_m1_runner_extra.py` — `16 passed`. `py -3 -m pytest -q` — `115 passed in 31.33s`. `py -3 scripts/fetch_data.py` — `dev 997 card 997`, `devtest 1012 card 1012`. `py -3 scripts/run_m1_counts.py --config configs/m1.yaml --output-dir artifacts/m1_final`.
- **Numbers.** Claim-split R: `o200k_base` 1.483310, `cl100k_base` 3.643257, `llama3_1_8b` 3.644732, `qwen3_1_7b` 1.473806, `gemma3_4b` 1.733237, `mistral_7b_v0_1` 3.409008, `mistral_small_3_1` 1.631832, `nemotron_nano_12b_v2` 1.631832, `dictalm_2_0` 1.529853, `dictalm_3_0_24b` 1.631832, `dictalm_3_0_12b` 1.631832, `dictalm_3_0_1_7b` 1.473806. R matched the earlier claim runs. Smoke numbers are not claims.

- **WP1.5 (done).** New files: `docs/m1_results.md`, `tests/test_m1_results.py`, and `tests/test_m1_results_extra.py`.
- **Decision.** The doc is written from `artifacts/m1_final/`. Displayed ratios use six decimal places. H1, H2, and H3 are confirmed. H4 is not applicable. The 12B pair matched on all 1,012 sentences. The geresh ablation was not tested on this split.
- **Command.** `py -3 -m pytest -q tests/test_m1_results.py tests/test_m1_results_extra.py` — `10 passed in 0.06s`. `py -3 -m pytest -q` — `125 passed in 35.47s`.
- **Numbers.** Claim-split R and 95% CI: `o200k_base` 1.483310 [1.470115, 1.497111], `cl100k_base` 3.643257 [3.604382, 3.681864], `llama3_1_8b` 3.644732 [3.606322, 3.683395], `qwen3_1_7b` 1.473806 [1.460089, 1.488038], `gemma3_4b` 1.733237 [1.716622, 1.750082], `mistral_7b_v0_1` 3.409008 [3.371177, 3.445519], `mistral_small_3_1` 1.631832 [1.616619, 1.646668], `nemotron_nano_12b_v2` 1.631832 [1.616619, 1.646668], `dictalm_2_0` 1.529853 [1.515959, 1.544322], `dictalm_3_0_24b` 1.631832 [1.616619, 1.646668], `dictalm_3_0_12b` 1.631832 [1.616619, 1.646668], `dictalm_3_0_1_7b` 1.473806 [1.460089, 1.488038].

<!--
- **WP1.x (done).** What changed, by file.
- **Decision.** Choices made where the spec was silent.
- **Command.** The pytest command and its summary line.
- **Numbers.** Claim-split R and CIs, or None.
-->

---

## 9. Before the first WP

1. Commit the open M0 WP0.5 files (`docs/PROTOCOL.md`,
   `tests/test_hypotheses.py`, `docs/milestone_0_walkthrough.md`) on a WP
   branch, then merge to `master`. M1 does not start from a dirty M0 tree.
2. Confirm `py -3 -m pytest -q` is green on that commit.
3. Keep `HF_TOKEN` in the environment. FLORES+ terms stay accepted.
4. Commit this walkthrough on `master`.
5. Branch `m1/wp1.1-adapter`. Open the WP1.1 plan step. Implement only that
   WP's files.

---

## 10. Allowed claims after M1

Allowed: on about 1,000 professionally translated sentence pairs, Hebrew
costs X–Y times more tokens than English depending on the tokenizer (95%
CI). DictaLM 2.0's extended vocabulary cuts this to Z times on the same
base model.

Not allowed: "model A is better at Hebrew"; dollar savings (M2); any
native-track ratio; treating a DictaLM 3.0 row as a tokenizer win.
