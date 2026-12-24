# Milestone 2 Walkthrough — From tokens to consequences

**Status:** NOT STARTED (walkthrough written 2026-12-23)
**Plan reference:** `plan.md`, section "M2: From Tokens to Consequences"
**This file is the lock.** There is no `ASSUMPTIONS.md`. When a later step
asks for the milestone's assumptions, read this file.

M0 froze the registry, the data pins, the measurement contract, and H1–H4.
M1 froze the FLORES+ `devtest` headline table in `artifacts/m1_final/` and
`docs/m1_results.md`. M2 translates those ratios into domain variation,
API cost, usable context, and one worked scenario. Every assumption is
written next to the number it produces.

---

## 0. Goal and exit

### Goal

Leave `artifacts/m2/` with a domain table, a cost table, a context table,
and one scenario, plus `docs/m2_results.md`. Domain slices are native
Hebrew. A Hebrew/English ratio is computed only on a parallel set.

### Exit checklist

- [ ] `docs/DATA.md` and `configs/data.yaml` name every M2 source, license,
      revision or dump date, and sampling seed
- [ ] `configs/m2.yaml` — seed, passage bounds, paths, scenario inputs
- [ ] `configs/prices_YYYY-MM-DD.yaml` — input/output price per million
      tokens, source URL, and the date each price was read
- [ ] `src/hebtax/cost.py` — workload cost, usable context, scenario
- [ ] `artifacts/m2/domains_m2.csv` — language-internal metrics per domain
      and tokenizer
- [ ] `artifacts/m2/cost_m2.csv` — Hebrew vs English cost under the stated
      ratio assumption
- [ ] `artifacts/m2/context_m2.csv` — English-equivalent words that fit in
      a window of N tokens
- [ ] `artifacts/m2/scenario_m2.csv` — the worked scenario, formula, and
      inputs
- [ ] `artifacts/m2/counts_per_passage.parquet` — ids and counts, no text
- [ ] `artifacts/m2/run_meta.json` — git hash, library versions, revisions,
      seed, runtime
- [ ] `docs/m2_results.md` — claim checklist, assumptions, what the tables
      do not say
- [ ] `py -3 -m pytest -q` green
- [ ] This walkthrough's close log has one entry per WP

### Proving check

`py -3 scripts/run_m2_domains.py --config configs/m2.yaml` writes
`artifacts/m2/` and exits 0. A second run against the same folder exits
non-zero. `--smoke` writes `artifacts/m2_smoke/` from a handful of
passages and is not a claim.

WP2.4 is optional. M2 can close without it. If it runs, its rows stay in
`artifacts/m2/api_m2.csv`, separate from the open-tokenizer tables.

---

## 1. Out of scope

| Belongs to | What |
|---|---|
| M0 | Registry pins, pair check, protocol, guesses. M2 does not edit them. |
| M1 | Headline FLORES table, CIs, H1–H4, ablations. M2 reads `artifacts/m1_final/` and does not overwrite it. |
| M3 | llama.cpp, Vulkan, wall time |
| Stretch | Quality, tokenizer training, other scripts, a web page |
| Nowhere in M2 | Model weights, chat templates as a claim path, "model A is better at Hebrew" |

A domain source that cannot be loaded is a skip with a reason in the
domain table and in the close log. Native text never produces a
Hebrew/English ratio. Prices stay in the dated YAML. They are not
hard-coded in code or in `docs/m2_results.md`.

---

## 2. Decisions locked

The plan is silent on these. They are the contract. M0 locks in
`docs/milestone_0_walkthrough.md` §2, M1 locks in
`docs/milestone_1_walkthrough.md` §2, and `docs/PROTOCOL.md` still apply.

| Topic | Lock |
|---|---|
| M1 precondition | WP1.5 is closed and `artifacts/m1_final/` is the claim table before WP2.2 counts domains and before WP2.3 writes cost. WP2.1 may collect passages earlier. |
| Import the contract | M2 calls `hebtax.protocol` and `hebtax.tokenizers`. It does not copy `normalize_sentence`, `split_words`, or the adapter. |
| Who normalizes | The runner normalizes. The adapter encodes the string it is given. Claim path: NFC via `normalize_sentence`. |
| Passage | One contiguous excerpt, encoded as one string. `normalize_sentence` is applied to the whole excerpt. Internal whitespace and punctuation stay. |
| Passage length | After normalize: at least 200 Unicode characters, at most 800. A shorter document is skipped. A longer document keeps the prefix of 800 characters, cut on a whitespace boundary when one exists inside the last 40 characters. |
| One passage per document | Yes. The excerpt starts at the first non-empty character of the cleaned document body. |
| Sample size | 200 accepted passages per domain. If a source yields fewer after the length filter, keep every accepted passage and record the shortfall. Do not pad from another domain. |
| Seed | `0` for every domain. `numpy.random.Generator(numpy.random.PCG64(0))`. Candidate ids are sorted, then shuffled, then walked until 200 passages are accepted or the list ends. |
| Wikipedia pin | The M0 native pin stays: `wikimedia/wikipedia`, config `20231101.he`, revision `b04c8d1ceb2f5cd4588862100d08de323dccfbaa`, seed `0`. M2 is the milestone that draws the sample. |
| Encyclopedic | 200 passages from that Wikipedia snapshot. No category filter. |
| News | Hebrew Wikinews dump `hewikinews-20261201-pages-articles.xml.bz2` from `https://dumps.wikimedia.org/hewikinews/20261201/`. License: CC BY 4.0 for current Hebrew Wikinews text. Record the dump date, URL, and SHA-1 from the dump checksum file. Namespace 0, redirects skipped. Wikinews closed to new edits in 2026; the dump is still the source. |
| Legal | `gkour/israeli_law` at the Hub SHA read in WP2.1. Starting SHA on 2026-12-23: `5f3bc03e4382b3a31c61d6f55657e5e208c705c4`. License CC BY-SA 4.0. Fields: `title`, `pageid`, `revid`, `wikitext`. Drop portal titles that contain `ספר החוקים הפתוח` and have no statute body. Strip templates `{{...}}`, wikilinks to their display text, and HTML tags. Leftover markup is a limitation in `DATA.md`. |
| Medical | Hebrew Wikipedia articles in the pinned snapshot whose `id` is in a frozen list of category members of `קטגוריה:רפואה` and `קטגוריה:בריאות`. WP2.1 writes the id list to `configs/m2_medical_ids.txt` (ids only) and records the category-query date. An id absent from the 2023 snapshot is skipped. This slice is encyclopedic medical prose. |
| Conversational | Hebrew Wikipedia talk pages, namespace 1, from dump `hewiki-20261201-pages-meta-current.xml.bz2`. License CC BY-SA. Strip wiki markup, signatures, and timestamps. Keep the comment text. The pinned article snapshot has no talk pages, so this dump is a separate pin. |
| Code-mixed | Wikipedia passages from the same snapshot that contain at least one Hebrew letter (U+05D0–U+05EA) and at least one of: a Latin letter, an ASCII digit, or a URL (`http://`, `https://`, or `www.`). Sampled independently of the encyclopedic 200. Overlap of ids with the encyclopedic slice is allowed and recorded. |
| Niqqud | Controlled variant of the 200 encyclopedic passages. Vocalize with `dicta-il/dictabert-large-char-menaked`. Starting SHA on 2026-12-23: `4dfc20b94565d7868e1c8c00bf039d38c071a062`. License CC BY 4.0. The hosted Nakdan service is unused: Dicta's terms of service put service use under CC BY-NC-SA 4.0. |
| Vocalizer load | Pin the SHA. The model card requires `trust_remote_code=True`. That exception applies only to this vocalizer. Tokenizer loads stay `trust_remote_code` off, as in M0/M1. Review `BertForDiacritization.py` before the first vocalize. `predict` default drops matres lectionis; keep that default. |
| Niqqud metric | Per tokenizer, `N = Σ tokens_niqqud / Σ tokens_plain` on the same passage ids. This is not a Hebrew/English ratio. |
| Domain metrics | Language-internal only: `tokens_per_char = Σ tokens / Σ chars`, and split-word share. Also write tokens, chars, tokens per word, chars per token, and round-trip failures. Tokens per word stays language-internal. |
| Characters | `len` of the normalized passage. `tokens_per_char` is the reciprocal of M1 `chars_per_token`. |
| Split-word share | Same rule as M1: a `split_words` word is split when two or more tokens overlap its character span. Offset-align failures are counted and left out of the share. The passage stays in the token sums. |
| Parallel ratio | Domain slices never produce R. FLORES R is copied from `artifacts/m1_final/table_m1.csv`. No new parallel source is added in M2. |
| Refuse non-parallel R | `parallel_ratio` on two unrelated collections raises. A test covers that refusal. |
| Round trip | Same as M1. Failures counted per tokenizer and domain. The passage stays in every sum. |
| Tokenizers | Every M1 registry row. A load failure is a skip with a reason. DictaLM 3.0 rows are counted on their own. |
| Cost formula | `cost = input_tokens × input_price + output_tokens × output_price`. Prices are per million tokens. |
| Hebrew token estimate | Hebrew input tokens = English-equivalent input tokens × R. Hebrew output tokens use the same R. Every cost and scenario table labels that output assumption. |
| R source | Point estimate R from `artifacts/m1_final/table_m1.csv` for the tokenizer mapped to that API model. Cost tables do not invent a new CI. |
| Price file | `configs/prices_<YYYY-MM-DD>.yaml`. Required keys: `read_date`, `currency` (`USD`), `models` list. Each model row: `api_model`, `tokenizer_id`, `input_per_million`, `output_per_million`, `source_url`, `context_window`. Optional: `deprecated`, `notes`. |
| Which APIs to price | Models whose tokenizer is in the M1 registry and whose encoding is documented. OpenAI rows use the official pricing page. `gpt-4.1` and `gpt-4o` map to `o200k_base` when still listed. A still-listed `cl100k_base` model (`gpt-4`, `gpt-3.5-turbo`) is included when the official page still prices it. GPT-6 names are omitted unless WP2.3 records an official encoding map; an unofficial match to `o200k_base` is not a claim. |
| Anthropic and Google prices | Written into the price file only when WP2.4 has dated counts for that model. Without WP2.4 they stay out of the cost table. |
| FX | Shekel figures use the Bank of Israel USD representative rate on `read_date`. Record `usd_ils`, `fx_source_url`, and `fx_date`. USD remains the price-file currency. |
| Context headline | English-equivalent words that fit in N tokens. English: `N × Σ words_en / Σ tokens_en` on FLORES `devtest`. Hebrew: that English figure divided by R. Label the Hebrew figure English-equivalent. Do not headline Hebrew whitespace words against English whitespace words. |
| Context N | Each priced model's `context_window`, plus a shared comparison window `N = 8192`. |
| Scenario | 1,000,000 support chats per month. `L_in = 400` English-equivalent input tokens. `L_out = 200` English-equivalent output tokens. One worked model: the priced `o200k_base` API model with the lower input price among those still listed; if none remain, the close log names the substitute. Show the formula and the inputs next to the result. |
| Scenario models in the table | The worked model, plus one `cl100k_base` model when one is still priced, so the tokenizer tax is visible at two encodings. |
| Cached / batch / long-context rates | Unused. Standard short-context rates only. |
| Frozen folder | If `artifacts/m2/domains_m2.csv` already exists, the claim runner exits non-zero and writes nothing. A rerun uses a new folder named on the command line. |
| Smoke | `--smoke` writes `artifacts/m2_smoke/` from at most 8 passages per domain. It does not write `artifacts/m2/`. Smoke numbers are not claims. |
| No text in git | Passage text stays in `data/` or the local cache. Git gets ids, counts, licenses, and seeds. |
| `test_data_manifest.py` | WP2.1 updates the exact-key checks when `data.yaml` gains domain sources. The M0 parallel and native pins stay. |
| Secrets | `HF_TOKEN` and any WP2.4 API key come from the environment. Never written to config, artifacts, or docs. |
| WP2.4 count | Optional. One user message per FLORES `devtest` sentence, no system prompt, no tools. Count an empty user message once. If that empty count is > 0, subtract it and record the subtraction. Record model id, date, and that API tokenizers can change without notice. |
| Dependencies | Added in the WP that imports them. WP2.1 may add nothing beyond M1 unless a dump parser needs a library; prefer the standard library. WP2.3 adds no price SDK. |

**2026-12-23, walkthrough lock.** Hosted Dicta Nakdan is out because the
service terms are non-commercial. The local menaked model is the
controlled niqqud path.

**2026-12-23, walkthrough lock.** Hebrew Wikinews reports on the order of
10^3 content pages, and Wikimedia "good article" counts are lower. The
news slice may land under 200. That shortfall is a recorded result.

**2026-12-23, legal templates.** Law-reference templates keep their display
text; every other template is still stripped. Stripping them all left
sentences with missing references: 191 of the 200 legal passages started
with stray punctuation. Decided before any claim encode. The
publication-citation block (`ח:פתיח-התחלה` to `ח:סוגר`) is removed whole.

**2026-12-24, claim folder.** The M2 claim folder is `artifacts/m2_final/`.
Where this file says `artifacts/m2/` for a claim table, read
`artifacts/m2_final/`. WP2.3 adds its tables there without recounting the
domains.

---

## 3. What M2 inherits

Twelve tokenizer rows, from `configs/tokenizers.yaml`. M1 claim R, from
`artifacts/m1_final/table_m1.csv` (point estimates):

| id | R |
|---|---:|
| `o200k_base` | 1.483310 |
| `cl100k_base` | 3.643257 |
| `llama3_1_8b` | 3.644732 |
| `qwen3_1_7b` | 1.473806 |
| `gemma3_4b` | 1.733237 |
| `mistral_7b_v0_1` | 3.409008 |
| `mistral_small_3_1` | 1.631832 |
| `nemotron_nano_12b_v2` | 1.631832 |
| `dictalm_2_0` | 1.529853 |
| `dictalm_3_0_24b` | 1.631832 |
| `dictalm_3_0_12b` | 1.631832 |
| `dictalm_3_0_1_7b` | 1.473806 |

WP2.3 copies the full CSV values. The six-decimal figures above are the
M1 display rounding.

Parallel data stays the M0/M1 pin. Native Wikipedia stays the M0 pin.
M1 language-internal FLORES columns are not reused as domain metrics.

---

## 4. Measurement

### Domain passages

For each domain and each accepted passage:

1. Clean according to §2.
2. Cut to one excerpt under the length lock.
3. `text = normalize_sentence(excerpt)`. Empty after normalize stops that
   candidate; the sampler continues.
4. Store `domain`, `passage_id`, `source_id`. Do not store text in git.

Niqqud repeats steps 3–4 on the vocalized encyclopedic excerpts, with
ids `{passage_id}_niqqud`.

### Domain encode

For each tokenizer and each passage:

1. `ids = encode(text)`.
2. Round-trip. Count failures. Keep the counts.
3. Store token count, char count, word count, split-word overlaps.

Then compute tokens per char, split-word share, and the other
language-internal columns. No R.

### Cost and context

Read R from `artifacts/m1_final/`. Read prices from the dated YAML.
Compute English cost from the scenario or from a unit of 1 million
English-equivalent input tokens plus the matching output tokens. Compute
Hebrew cost with tokens scaled by R. Convert to ILS with the recorded
FX rate when a shekel figure is shown.

Context uses FLORES English words and tokens, N, and R. The formula and
the inputs sit next to the scenario result.

---

## 5. Artifact shapes

### `configs/m2.yaml`

```yaml
tokenizers: configs/tokenizers.yaml
data: configs/data.yaml
m1_table: artifacts/m1_final/table_m1.csv
prices: configs/prices_YYYY-MM-DD.yaml
seed: 0
n_passages: 200
min_chars: 200
max_chars: 800
context_n: 8192
scenario_chats: 1000000
scenario_l_in: 400
scenario_l_out: 200
output_dir: artifacts/m2
```

WP2.3 fills the real prices filename after the price-read date is known.

### `domains_m2.csv`

One row per domain and tokenizer.

`domain`, `id`, `family`, `pair_with`, `skipped`, `skip_reason`,
`n_passages`, `tokens`, `chars`, `words`, `tokens_per_char`,
`tokens_per_word`, `chars_per_token`, `split_word_share`,
`round_trip_fail`, `offset_align_fail`.

Domains: `encyclopedic`, `news`, `legal`, `medical`, `conversational`,
`code_mixed`, `niqqud`. The niqqud rows also carry `niqqud_multiplier`
(`Σ tokens_niqqud / Σ tokens_plain` on the paired encyclopedic ids).
Other domains leave that cell empty.

### `cost_m2.csv`

`api_model`, `tokenizer_id`, `R`, `input_per_million`,
`output_per_million`, `usd_ils`, `english_cost_usd`, `hebrew_cost_usd`,
`english_cost_ils`, `hebrew_cost_ils`, `hebrew_output_assumption`,
`price_read_date`, `source_url`.

`hebrew_output_assumption` is the constant label
`hebrew output tokens = english-equivalent output tokens × R`.

The default cost rows use the scenario token volumes, so the cost table
and the scenario agree.

### `context_m2.csv`

`api_model`, `tokenizer_id`, `R`, `n_tokens`, `english_words`,
`hebrew_english_equivalent_words`, `label`.

`label` is `english-equivalent words from parallel ratio`.

### `scenario_m2.csv`

`api_model`, `chats_per_month`, `l_in`, `l_out`, `R`,
`english_input_tokens`, `english_output_tokens`, `hebrew_input_tokens`,
`hebrew_output_tokens`, `english_cost_usd`, `hebrew_cost_usd`,
`english_cost_ils`, `hebrew_cost_ils`, `formula`, `price_read_date`.

`formula` is the cost formula as a string, with the Hebrew scaling
written out.

### `counts_per_passage.parquet`

Columns: `domain`, `passage_id`, then `{tokenizer_id}` for each counted
tokenizer. No text columns.

### `run_meta.json`

`git_hash`, `git_dirty`, `python`, library versions, `seed`,
`n_passages_target`, domain → accepted count and shortfall, source pins,
vocalizer revision, `m1_git_hash`, `price_file`, `runtime_seconds`,
`skipped`.

### `docs/m2_results.md`

Domain table, niqqud multipliers, cost table, context table, scenario
with formula and inputs, price date, FX date, shortfalls, skip reasons,
the Hebrew-output-ratio assumption, the translationese note for any
FLORES figure reused from M1, and the not-allowed claims from `plan.md`.

A post-M2 sentence such as "legal text is the most expensive domain" is
allowed only when `domains_m2.csv` supports it.

---

## 6. Files M2 creates

```text
docs/
  milestone_2_walkthrough.md             # this file
  DATA.md                                # WP2.1 extends
  m2_results.md                          # WP2.3
configs/
  data.yaml                              # WP2.1 extends
  m2.yaml                                # WP2.2
  m2_medical_ids.txt                     # WP2.1, ids only
  prices_YYYY-MM-DD.yaml                 # WP2.3
src/hebtax/
  data.py                                # WP2.1 native and domain loaders
  cost.py                                # WP2.3
  report.py                              # WP2.2 / WP2.3 writers
scripts/
  fetch_m2_data.py                       # WP2.1
  run_m2_domains.py                      # WP2.2, WP2.3 tables
tests/
  test_m2_data.py                        # WP2.1
  test_m2_domains.py                     # WP2.2
  test_cost.py                           # WP2.3
  test_m2_results.py                     # WP2.3
```

`artifacts/` and `data/` stay gitignored. Unit tests for cost use
hand-computed numbers. Domain unit tests use fake passages. They do not
download dumps. Runner refusal tests use temporary YAML.

WP2.4, if taken, adds `src/hebtax/tokenizers.py` API loaders only as far
as counting requires, `scripts/run_m2_api.py`, `artifacts/m2/api_m2.csv`,
and tests that keys are absent from the repo.

---

## 7. Work packages

Branch names: `m2/wp2.1-domains`, `m2/wp2.2-metrics`, `m2/wp2.3-cost`,
`m2/wp2.4-api`. Cut each branch from `master`. WP2.4 is optional and
comes last.

The loop for each WP is `plan.md` "Workflow": plan, review the plan, tests
first, implement, review the diff, close. Close entries go in §8.

WP2.1 does not encode domain text for a claim table. The first domain
encode is WP2.2.

### WP2.1 — Domain slices

**Files.** NEW: `scripts/fetch_m2_data.py`, `configs/m2_medical_ids.txt`,
`tests/test_m2_data.py`. EDIT: `src/hebtax/data.py`, `configs/data.yaml`,
`docs/DATA.md`, `tests/test_data_manifest.py`.

Collect or pin every §2 source. Write accepted passage ids under
`data/m2/` (gitignored) or an ids-only file that contains no text.
Extend `DATA.md` with source, license, revision or dump date, seed, and
the no-ratio rule.

**Tests:**

| Test | Expect |
|---|---|
| `test_passage_length_bounds` | a 199-character string is rejected; a 200-character string is kept |
| `test_sample_is_deterministic` | two draws with seed 0 return the same ids |
| `test_shortfall_is_not_padded` | a source with 3 eligible docs returns 3 ids |
| `test_code_mixed_requires_hebrew_and_latin_or_digit_or_url` | Hebrew-only text is rejected; Hebrew plus `API` is kept |
| `test_data_md_names_m2_sources` | Wikinews, israeli_law, menaked, talk dump, and the native Wikipedia pin appear |
| `test_medical_ids_file_has_no_text` | every non-empty line is an id |

**Done when:** every source is pinned or listed with a skip reason, ids
exist locally, `DATA.md` is updated, and
`py -3 -m pytest -q tests/test_m2_data.py tests/test_data_manifest.py`
is green.

**Command.** `py -3 -m pytest -q tests/test_m2_data.py tests/test_data_manifest.py`

Then `py -3 scripts/fetch_m2_data.py` and paste accepted counts per
domain into §8. Those counts are not token claims.

### WP2.2 — Domain metrics

**Files.** NEW: `configs/m2.yaml`, `scripts/run_m2_domains.py`,
`tests/test_m2_domains.py`. EDIT: `src/hebtax/report.py`,
`src/hebtax/metrics.py` only if a tokens-per-char helper is missing
(`chars_per_token` already exists; tokens per char may call it as
`1 / chars_per_token` or a thin wrapper).

Count every domain. Write `domains_m2.csv`,
`counts_per_passage.parquet`, and the domain half of `run_meta.json`.
Refuse a Hebrew/English ratio on a domain slice.

**Tests:**

| Test | Expect |
|---|---|
| `test_tokens_per_char_is_tokens_over_chars` | 10 tokens, 20 chars → 0.5 |
| `test_domain_ratio_refused` | asking for R on one Hebrew domain raises |
| `test_runner_refuses_unpinned_revision` | temp registry with `revision: main` exits non-zero |
| `test_counts_schema_has_no_text_column` | the parquet writer rejects a `text` column |
| `test_m2_yaml_seed_and_bounds` | `seed == 0`, `n_passages == 200`, `min_chars == 200`, `max_chars == 800` |

**Done when:** the tests pass, a `--smoke` run has written
`artifacts/m2_smoke/`, and the claim run has written domain rows for
every tokenizer that loaded.

**Command.** `py -3 -m pytest -q tests/test_m2_domains.py`

Then:

```text
py -3 scripts/run_m2_domains.py --config configs/m2.yaml --smoke
py -3 scripts/run_m2_domains.py --config configs/m2.yaml
```

If WP2.3 has not landed, the runner may write domain artifacts only.
Paste smoke counts into §8. Smoke numbers are not claims.

### WP2.3 — Cost, context, scenario, claims

**Files.** NEW: `src/hebtax/cost.py`, `configs/prices_YYYY-MM-DD.yaml`,
`docs/m2_results.md`, `tests/test_cost.py`, `tests/test_m2_results.py`.
EDIT: `scripts/run_m2_domains.py`, `configs/m2.yaml`, `src/hebtax/report.py`.

Read official price pages on the run date. Write the dated price file.
Compute cost, context, and the scenario. Write `docs/m2_results.md` from
`artifacts/m2/`.

`cost.py` exposes:

- `workload_cost(input_tokens, output_tokens, input_price, output_price) -> float`
- `hebrew_tokens(english_equivalent_tokens, ratio) -> float`
- `english_equivalent_words(n_tokens, words, tokens) -> float`
- `hebrew_english_equivalent_words(...)` — English-equivalent words divided by R
- `load_prices(path) -> dict` — refuses a file missing `read_date` or `source_url`

**Tests:**

| Test | Expect |
|---|---|
| `test_workload_cost_hand_case` | 1e6 input at $2/MTok plus 1e6 output at $8/MTok → $10 |
| `test_hebrew_tokens_scale_by_ratio` | 400 English-equivalent tokens, R=1.5 → 600 |
| `test_price_file_requires_date_and_source` | a YAML missing either field raises |
| `test_non_parallel_ratio_refused` | two unrelated count arrays raise |
| `test_results_states_output_assumption` | `docs/m2_results.md` labels the Hebrew output-ratio assumption |
| `test_results_states_price_date` | the price `read_date` appears in the results doc |

**Done when:** the tests pass, `artifacts/m2/` has the four claim tables,
`docs/m2_results.md` is written from those tables, and
`py -3 -m pytest -q` is green.

**Command.** `py -3 -m pytest -q`

### WP2.4 — API-only tokenizers (optional)

**Files.** NEW: `scripts/run_m2_api.py`, tests for key refusal and for
keeping API rows out of `domains_m2.csv`. EDIT: tokenizer loader only if
an `api` backend is added.

Check current Anthropic and Google token-counting docs for cost and
limits before the first call. Count FLORES `devtest` once. Record the
date. Keep rows in `api_m2.csv`. Never commit API keys.

**Done when:** either the close log says WP2.4 was skipped, or
`api_m2.csv` exists with the date and the model ids, and the open
tables are unchanged.

---

## 8. Close log

Filled by the WP-close step. One block per finished WP.

- **WP2.1 (done).** New files: `scripts/fetch_m2_data.py`, `configs/m2_medical_ids.txt`, and `tests/test_m2_data.py`. Edited `src/hebtax/data.py`, `configs/data.yaml`, `docs/DATA.md`, `tests/test_data_manifest.py`, and this walkthrough.
- **Decision.** Law-reference templates keep their display text, and the publication-citation block is dropped whole. Code-mixed is drawn from eligible passages only. Niqqud text is normalized and is not cut a second time. Direct namespace-0 medical category members were frozen on 2026-12-23. Talk-signature cleanup has not been tried on real pages.
- **Command.** `py -3 -m pytest -q tests/test_m2_data.py tests/test_data_manifest.py` — `18 passed in 0.20s`. `py -3 scripts/fetch_m2_data.py`.
- **Numbers.** Accepted passages: encyclopedic 200, news 200, legal 200, medical 138 (shortfall 62), code-mixed 200, niqqud 200. Conversational skipped: talk dump HTTP 404. These counts are not token claims.

- **WP2.2 (done).** New files: `configs/m2.yaml`, `scripts/run_m2_domains.py`, `tests/test_m2_domains.py`, and `tests/test_m2_domains_extra.py`. Edited `src/hebtax/metrics.py` and `src/hebtax/report.py`.
- **Decision.** The runner reads `data/m2/*.jsonl` and refuses a missing cache or a length that does not match `fetch_counts.json`. An unpaired niqqud id raises. Domain slices never produce R. `artifacts/m2/` came from uncommitted code on `m2/wp2.1-domains`. WP2.3 reads `artifacts/m2_final/` and writes its cost tables there.
- **Command.** `py -3 -m pytest -q tests/test_m2_domains.py tests/test_m2_domains_extra.py` — `17 passed`. `py -3 scripts/run_m2_domains.py --config configs/m2.yaml --smoke`. `py -3 scripts/run_m2_domains.py --config configs/m2.yaml --output-dir artifacts/m2_final`.
- **Numbers.** Claim passages: encyclopedic 200, news 200, legal 200, medical 138, conversational 0 (skip), code-mixed 200, niqqud 200. All 12 tokenizers loaded. Smoke used 8 passages per loaded domain. Smoke numbers are not claims.

- **WP2.3 (done).** New files: `src/hebtax/cost.py`, `configs/prices_2026-12-24.yaml`, `docs/m2_results.md`, `tests/test_cost.py`, `tests/test_m2_results.py`, and `tests/test_m2_cost_extra.py`. Edited `scripts/run_m2_domains.py`, `configs/m2.yaml`, `src/hebtax/report.py`, and this walkthrough.
- **Decision.** `--cost-only` writes cost tables into `artifacts/m2_final/` without recounting domains. Default domain runs stay as in WP2.2. Priced rows are still-listed Standard `o200k_base` models, including mini, nano, and pro. GPT-6, shut-down `cl100k_base` APIs, `gpt-5.3-codex`, and `gpt-5-search-api` stay out. The worked model is `gpt-4o-mini`. English word totals are recovered from `table_m1.csv`.
- **Command.** `py -3 -m pytest -q` — `173 passed in 44.35s`. `py -3 scripts/run_m2_domains.py --config configs/m2.yaml --cost-only`.
- **Numbers.** Price date `2026-12-24`, FX `3.309`. Worked scenario on `gpt-4o-mini`: English ₪595.62, Hebrew ₪883.49. No live `cl100k_base` API row.

- **WP2.4 (skipped).** Optional Anthropic and Google token counts were not run. No `api_m2.csv` was written. Open-tokenizer tables are unchanged.
- **Decision.** WP2.4 is skipped. Anthropic and Google stay out of the price file and the cost table.
- **Command.** None.
- **Numbers.** None.

<!--
- **WP2.x (done).** What changed, by file.
- **Decision.** Choices made where the spec was silent.
- **Command.** The pytest command and its summary line.
- **Numbers.** Domain counts, cost, context, scenario, or None.
-->

---

## 9. Before the first WP

1. Merge `m1/wp1.5-claims` to `master`. M1 is closed on that branch and
   is not yet on `master`.
2. Confirm `py -3 -m pytest -q` is green on that commit.
3. Keep `HF_TOKEN` in the environment. FLORES+ terms stay accepted.
4. Commit this walkthrough on `master`.
5. Branch `m2/wp2.1-domains`. Open the WP2.1 plan step. Implement only
   that WP's files.

---

## 10. Allowed claims after M2

Allowed: for a workload with these stated assumptions, Hebrew costs ₪A
per month vs ₪B in English on API X (prices as of DATE). A domain
comparison from `domains_m2.csv`, including a niqqud multiplier N, when
the table supports it.

Not allowed: "model A is better at Hebrew"; a Hebrew/English ratio from
Wikipedia, Wikinews, law, talk pages, or any other unpaired native
slice; treating a DictaLM 3.0 row as a tokenizer win; quoting a price
without its date.
