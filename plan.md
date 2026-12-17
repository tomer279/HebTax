# Project Plan: The Hebrew Token Tax

**Working name:** `hebtax` (rename freely).

## Objective
Measure how many extra tokens each LLM tokenizer spends on Hebrew compared
with English for the same content, and turn that into the numbers a team
pays for: API cost, usable context, and wall time on real hardware.

**Core question:** For the same meaning, how many more tokens does Hebrew
cost than English in each tokenizer? Where does that cost come from? Does a
Hebrew-adapted tokenizer (DictaLM) reduce it compared with its own base model?

**Tech stack:** Python 3.10+, `transformers` / `tokenizers`, `tiktoken`,
`datasets`, pandas, matplotlib, pytest. M3 adds llama.cpp (Vulkan backend)
on the local AMD Radeon 780M.

**Non-goals:** Model quality in Hebrew (fewer tokens ≠ better model), training
a new tokenizer, fine-tuning, and ranking models overall. Every result is
about tokenization efficiency and what that efficiency costs.

**Core claim discipline (same rules as TimeFill):**
- Every number in a README, post, or table traces to a CSV under
  `artifacts/` and to a commit hash.
- Losses, ties, and surprises are reported. A tokenizer that does well on
  Hebrew is not a better model.
- Protocol and hypotheses are frozen **before** the run (Phase 0 / M0).

---

## Problem Framing (Why this project)
- Most LLM pricing, latency, and context limits are counted in tokens.
- Tokenizers are trained mostly on English. Hebrew is morphologically rich
  (attached prefixes ו/ה/ב/כ/ל/מ/ש, suffix pronouns) and written in its own
  script, so it is often split into more pieces per unit of meaning.
- Dicta reports a concrete case: their Hebrew corpus was about 204B tokens
  with the Mistral tokenizer, about 196B with the GPT-4 tokenizer, and about
  95B with their extended DictaLM 2.0 tokenizer (arXiv 2407.07080, §4). That
  is a sanity anchor for this project, not a result of it.
- Dicta-LM 3.0 (arXiv 2602.02104) ships three sizes adapted from known base
  models (Mistral-Small-3.1-24B, NVIDIA Nemotron Nano V2 12B, Qwen3-1.7B).
  That gives natural **base vs Hebrew-adapted pairs**. Whether 3.0 changed
  the tokenizer is unknown until M0 checks it.

**Primary reader:** an Israeli engineer or product lead deciding which model
or API to use for Hebrew traffic, and how to budget it.

---

## Phase 0 / M0: Contract, Data, Hypotheses (no results yet)

- **Goal:** Lock what is measured, on what text, with which tokenizer
  versions, before any count is looked at.
- **Work packages:**
  - **WP0.1 Tokenizer registry.** `configs/tokenizers.yaml` lists every
    tokenizer with: `id`, `family`, `loader` (`hf` | `tiktoken` | `api`),
    `source` (HF repo or encoding name), pinned `revision` (HF commit SHA),
    `vocab_size`, `pair_with` (its base, for adapted models), and `notes`.
    Starting list (verify each repo ID and gating status from current
    sources before pinning):
    - OpenAI: `o200k_base`, `cl100k_base` (via `tiktoken`); record which
      current API models use each.
    - Meta Llama 3.x (gated); Qwen3 (and Qwen2.5 if its vocab differs);
      Google Gemma 3 (gated); Mistral-7B-v0.1 (old 32k SentencePiece);
      Mistral-Small-3.1 (newer Tekken vocab); NVIDIA Nemotron Nano V2.
    - Dicta: DictaLM 2.0 (paired with Mistral-7B-v0.1); DictaLM 3.0 24B,
      12B, 1.7B (paired with Mistral-Small-3.1, Nemotron Nano V2, Qwen3-1.7B).
    - Optional (WP2.4): API-only tokenizers via token-counting endpoints
      (Anthropic, Google). Not in M1.
  - **WP0.2 Pair check.** For each `pair_with`, record whether the adapted
    tokenizer's vocab differs from its base: vocab size, number of added
    tokens, how many added tokens contain Hebrew letters. Identical vocab
    is a finding too, and it goes in the walkthrough.
  - **WP0.3 Data manifest.** `configs/data.yaml` + `docs/DATA.md`:
    - **Parallel track (headline):** FLORES+ (`openlanguagedata/flores_plus`,
      gated: accept the terms on Hugging Face), configs `heb_Hebr` and
      `eng_Latn`, split `devtest` for the claim table and `dev` for
      development and debugging only. Pin the dataset revision.
    - **Native track (secondary):** text originally written in Hebrew (not
      translated), e.g. Hebrew Wikipedia. Used only for language-internal
      metrics (no Hebrew/English ratio). Record source, revision, license,
      and sampling seed.
    - Domain slices are defined in M2, not here.
  - **WP0.4 Measurement contract** (`docs/PROTOCOL.md`, the `EVAL.md` of this
    project):
    - Encode each sentence on its own, `add_special_tokens=False`, no chat
      template, no BOS/EOS.
    - Unicode NFC normalization before encoding (NFD is an ablation, WP1.3).
    - Strip leading/trailing whitespace; keep internal whitespace and
      punctuation as in the source.
    - A **round-trip check** `decode(encode(x)) == x` (after the same
      normalization) runs for every tokenizer and sentence. Failures are
      counted and reported. They are never dropped silently.
    - Define "word" for both languages: whitespace split after stripping
      punctuation. Note in the doc that Hebrew attaches prefixes, so Hebrew
      has fewer whitespace words for the same content. Per-word fertility is
      therefore **not** comparable across languages. The headline uses the
      parallel token ratio.
    - Bytes: Hebrew letters take 2 bytes in UTF-8, English letters 1.
      Bytes-per-token is reported only for byte-fallback analysis, never as a
      cross-language efficiency score.
  - **WP0.5 Pre-registered hypotheses** (written in `docs/PROTOCOL.md` before
    M1 runs; each one is later marked confirmed / rejected / unclear):
    - **H1:** Every general-purpose tokenizer has a parallel ratio > 1.
    - **H2:** DictaLM 2.0 has a lower ratio than Mistral-7B-v0.1.
    - **H3:** Newer, larger vocabularies (o200k, Gemma 3, Tekken) have lower
      ratios than older ones (cl100k, Mistral-7B-v0.1).
    - **H4:** Each DictaLM 3.0 model has a lower ratio than its base (unknown
      direction if WP0.2 shows identical vocab, in which case the expected
      ratio is exactly 1.0 and H4 is marked "not applicable").
    - Write down a guessed ratio for each tokenizer. Comparing guesses with
      results is useful material for a post.
- **Tests:** config schema test (every entry has a pinned revision or an
  encoding name; every `pair_with` exists); protocol constants test.
- **Exit criteria:** `configs/tokenizers.yaml`, `configs/data.yaml`,
  `docs/PROTOCOL.md`, `docs/DATA.md` committed; all tokenizers load locally;
  hypotheses written down; walkthrough `docs/milestone_0_walkthrough.md`.

---

## M1: The Headline Table (parallel track)

- **Goal:** One frozen table: Hebrew/English token ratio per tokenizer on
  FLORES+ `devtest`, with confidence intervals.
- **Work packages:**
  - **WP1.1 Tokenizer adapter.** `src/hebtax/tokenizers.py`: one interface
    `count(texts) -> list[int]`, `encode`, `decode`, and `meta()` (id,
    revision, vocab size, library versions). Backends: `hf`, `tiktoken`.
    Batched encoding, local cache, no network at count time once cached.
  - **WP1.2 Metrics.** `src/hebtax/metrics.py`, pure functions over count
    arrays (hermetically testable with a fake tokenizer):
    - **Parallel ratio** `R = Σ tokens_he / Σ tokens_en` (corpus level).
    - **Per-sentence ratio** distribution: median, IQR.
    - **95% CI for R:** paired bootstrap over sentence IDs (resample the same
      IDs for both languages), `n_boot = 2000`, fixed seed.
    - **Paired comparison** between two tokenizers (e.g. DictaLM 2.0 vs
      Mistral-7B-v0.1): bootstrap CI of the difference in R, and the win rate
      per sentence.
    - Language-internal: tokens per word, characters per token, share of
      words split into ≥ 2 tokens, byte-fallback / UNK rate.
    - Round-trip failure count.
  - **WP1.3 Ablations (cheap, same sentences):** NFC vs NFD; Hebrew
    geresh/gershayim (׳ ״) vs ASCII `'` `"`. Report only the change in R.
  - **WP1.4 Run + report.** `scripts/run_m1_counts.py --config
    configs/m1.yaml` writes under `artifacts/m1/`:
    `counts_per_sentence.parquet` (ids + counts only, no FLORES text),
    `table_m1.csv`, `pairs_m1.csv`, `run_meta.json` (git hash, library
    versions, revisions, dataset revision, seed, runtime), and figures
    (ratio bar chart with CIs; per-sentence ratio distribution).
  - **WP1.5 Claim checklist.** `docs/m1_results.md`: the table, H1–H4
    verdicts, round-trip failures, what the table does **not** say.
- **Tests:**
  - Metric functions on a fake tokenizer with known counts (ratio, CI that
    contains the point estimate, paired bootstrap uses the same IDs).
  - Special tokens are not counted (a test fails if BOS sneaks in).
  - The runner refuses a tokenizer without a pinned revision.
  - The runner refuses `dev` as the claim split unless `--smoke`.
- **Exit criteria:** `table_m1.csv` with every registered tokenizer (or a
  listed reason it was skipped), CIs, H1–H4 verdicts, `pytest` green, and
  `docs/milestone_1_walkthrough.md`.
- **Compute:** CPU only. Minutes.

**Post M1 (allowed claims):** "On ~1,000 professionally translated sentence
pairs, Hebrew costs X–Y× more tokens than English depending on the tokenizer
(95% CI). The DictaLM 2.0 extended vocabulary cuts this to Z× on the same base
model." **Not allowed:** "model A is better at Hebrew"; dollar savings (that
is M2).

---

## M2: From Tokens to Consequences

- **Goal:** Translate ratios into cost, context, and per-domain variation,
  with every assumption written down.
- **Work packages:**
  - **WP2.1 Domain slices (native Hebrew).** Collect about 200 passages per
    domain: encyclopedic, news, legal, medical/consumer health,
    conversational/chat, code-mixed (Hebrew with English terms, numbers,
    URLs), and a niqqud variant. For niqqud prefer a **controlled** variant
    (the same modern sentences with and without vocalization, e.g. via an
    automatic vocalizer such as Dicta's Nakdan, if its terms allow it) over
    a different vocalized corpus. Every source, license, and sampling seed
    goes in `docs/DATA.md`. Do not commit text you may not redistribute;
    commit counts and IDs.
  - **WP2.2 Domain metrics.** Language-internal metrics per domain and
    tokenizer (tokens/char, split-word share). Where a slice has English
    parallels (only FLORES and any parallel source you add), report the
    ratio too. Never compute a Hebrew/English ratio from unrelated texts.
  - **WP2.3 Cost and context model.** `src/hebtax/cost.py`:
    - `configs/prices_<YYYY-MM-DD>.yaml`: input/output price per million
      tokens per API model, with source URL and the date it was read. Prices
      are never hard-coded in code or docs.
    - Cost of a workload = input tokens × input price + output tokens ×
      output price. Hebrew output tokens are estimated with the same parallel
      ratio, and that assumption is labeled in every table.
    - Usable context: words of Hebrew vs English that fit in a window of N
      tokens (from the parallel ratio, not per-word fertility).
    - One worked scenario with explicit inputs (e.g. 1M support chats per
      month, average English-equivalent length L in and out). Show the
      formula and the inputs next to the result.
  - **WP2.4 (optional) API-only tokenizers.** Anthropic and Google expose
    token-counting endpoints. Check current docs for cost and limits first.
    Count FLORES `devtest` once, record the date (these tokenizers can change
    without notice), and keep these rows separate from the open-tokenizer
    table. Never commit API keys.
- **Tests:** cost function on hand-computed cases; price file schema (date and
  source required); refusing a ratio between non-parallel sets.
- **Exit criteria:** `artifacts/m2/` with domain table, cost table, context
  table, scenario; `docs/m2_results.md` claim checklist;
  `docs/milestone_2_walkthrough.md`.

**Post M2 (allowed claims):** "For a workload with these stated assumptions,
Hebrew costs ₪A per month vs ₪B in English on API X (prices as of DATE).
Legal text is the most expensive domain; niqqud multiplies tokens by N."

---

## M3: Wall Time on My Own Hardware (Radeon 780M)

- **Goal:** Show that the token tax is also a time tax, measured on a laptop
  iGPU, using a base vs Hebrew-adapted pair of the **same size**.
- **Setup:**
  - llama.cpp with the **Vulkan** backend on Windows (CPU backend as a
    fallback; if Vulkan fails, run on CPU and say so in every table).
  - Model pair: Qwen3-1.7B vs DictaLM-3.0-1.7B (same base, same size), only
    if WP0.2 shows their tokenizers differ. If they are identical, use
    Mistral-7B-v0.1 vs DictaLM 2.0 at a 4-bit quantization if it fits in
    memory, or report M3 as "no pair available" and measure tokens/s only.
  - GGUF: use official files if they exist; otherwise convert with
    llama.cpp's converter and record the commit. Same quantization for both
    models in a pair.
  - Record: CPU, RAM, memory assigned to the iGPU (UMA frame buffer), driver
    version, llama.cpp commit, backend, threads, quantization, power mode.
- **Work packages:**
  - **WP3.1 Throughput.** `llama-bench` prompt-processing and generation
    tokens/s for each model (≥ 5 repetitions, median and range).
  - **WP3.2 Time per content.** Prefill wall time for the same FLORES
    `devtest` content in Hebrew vs English, per model (via `llama-server`
    timings or the Python bindings). The headline unit is **seconds per 100
    sentences**, not per token.
  - **WP3.3 Generation estimate.** Time to generate a Hebrew answer of fixed
    English-equivalent length = (English length × parallel ratio) ÷
    generation tokens/s. Label it as an estimate.
- **Tests:** timing parser on saved fixture outputs; the runner refuses to mix
  quantizations within a pair.
- **Exit criteria:** `artifacts/m3/` with hardware manifest, throughput table,
  time-per-content table; `docs/m3_results.md`;
  `docs/milestone_3_walkthrough.md`.

**Post M3 (allowed claims):** "On a mini PC with a Radeon 780M, reading the
same 100 Hebrew sentences took X s with the base tokenizer and Y s with the
Hebrew-adapted one." **Not allowed:** "DictaLM is faster" in general, or any
quality claim.

---

## Stretch (unscheduled; promote before implementing)

- **S1 Compression quality per byte.** Bits-per-character (not perplexity,
  which is not comparable across tokenizers) of the 1.7B pair on Hebrew
  text, on the 780M. This is the first step towards a quality claim, and it
  needs its own protocol.
- **S2 Tokenizer extension experiment.** Add Hebrew tokens to a small base
  tokenizer and measure only the token-count change (no training).
- **S3 Arabic / other scripts** as a comparison row.
- **S4 Interactive page** with the tables, for sharing.

---

## Suggested Repository Layout
```text
plan.md
README.md
docs/
  PROTOCOL.md          # measurement contract + hypotheses (frozen in M0)
  DATA.md              # sources, revisions, licenses, seeds
  m1_results.md ...    # claim checklists
  milestone_N_walkthrough.md
configs/
  tokenizers.yaml
  data.yaml
  m1.yaml  m2.yaml  m3.yaml
  prices_YYYY-MM-DD.yaml
src/hebtax/
  tokenizers.py        # adapters (hf, tiktoken, api)
  data.py              # loaders, normalization, ids
  metrics.py           # ratios, bootstrap, paired comparison
  cost.py              # cost + context model
  report.py            # tables, figures
scripts/
  fetch_data.py
  check_pairs.py       # WP0.2
  run_m1_counts.py
  run_m2_domains.py
  run_m3_timing.py
tests/
artifacts/             # gitignored outputs
data/                  # gitignored raw text
```

---

## Ground Rules (read before every WP)

1. **Frozen claim artifacts.** Once a milestone's results doc is written,
   its `artifacts/mN/` folder is not overwritten. Reruns go to a new folder
   (e.g. `artifacts/m1_rerun_<date>/`) and are compared, not merged.
2. **Pinned everything.** Tokenizer revisions, dataset revision, library
   versions, and git hash go into every `run_meta.json`.
3. **No dataset text in git.** Commit sentence IDs and counts. FLORES+ is
   gated to protect it as an evaluation set; do not re-host it.
4. **Secrets.** `HF_TOKEN` and API keys come from the environment only.
5. **Claim split.** FLORES+ `devtest` is the claim split. `dev` is for
   development and smoke runs.
6. **One WP per branch/PR, tests first** (see Workflow).
7. **Scope.** No quality claims in M1–M3. If a result tempts one, write it in
   the walkthrough as a question for a later stretch milestone.

---

## Workflow (same loop as TimeFill `docs/workflow.md`)

1. Branch per WP (`m1/wp1.2-metrics`).
2. **Plan (Grok Build):** read the WP; propose file-by-file changes and tests;
   list where the spec is unclear. No edits.
3. **Review the plan (ponytail):** does it meet Done-when? Anything missing,
   risky, or touching files it shouldn't? The spec decides disputes; if the
   spec is silent, you decide and write it in the walkthrough.
4. **Tests first (Grok Build):** new tests fail on the current code.
5. **Implement (Grok Build):** make them pass without weakening them. You run
   `pytest -q` and the smoke run yourself.
6. **Review the diff (Claude):** send the WP name, `pytest` output, and the
   list of changed files.
7. **Results review (Claude):** for every run WP (WP1.4, WP2.3, WP3.x), review
   the tables, CIs, and claim checklist rather than the code. **Checking the
   measurement matters more than checking the code in this project.**
8. **Stop rule:** Done-when met, tests pass, last review found only nits. At
   most two review rounds.
9. **Close the WP:** three or four lines in the walkthrough: what changed,
   decisions, commands, numbers.

---

## Milestones and Definition of Done

1. **M0 — Contract:** registry, data manifest, protocol, hypotheses.
2. **M1 — Headline table:** parallel ratio per tokenizer with CIs; pair
   comparisons; H1–H4 verdicts. *First post.*
3. **M2 — Consequences:** domains, cost, context, one scenario. *Second post.*
4. **M3 — Hardware:** time per content on the 780M for one same-size pair.
   *Third post.*

**Definition of done (project):**
- Reproducible scripts from a clean clone (plus gated-dataset access).
- Every reported number traces to an artifact and a commit.
- Claim checklists with losses and non-claims written out.
- README with the question, method, headline table, limitations.

---

## Risks and Mitigations
| Risk | Mitigation |
|------|------------|
| Translationese: FLORES Hebrew is translated from English and may be shorter or longer than natural Hebrew | Native track (M0/M2) for language-internal metrics; state the limitation |
| Per-word fertility compared across languages (Hebrew prefixes merge words) | Headline is the parallel token ratio; fertility stays language-internal |
| Tokenizer silently changes upstream | Pinned revisions; `run_meta.json`; API tokenizers dated and kept separate |
| Special tokens or chat templates inflate counts | `add_special_tokens=False`, a test that fails on BOS; templates out of scope |
| Lossy tokenizers (normalization, UNK) make counts look better | Round-trip check on every sentence; failures reported |
| Small differences read as wins | Paired bootstrap CIs and per-sentence win rates |
| "Fewer tokens" read as "better model" | Non-goal stated; no quality claims before S1 |
| Prices go stale | Dated price files with source URLs; cost tables show the date |
| 780M / Vulkan setup fails | CPU fallback, labeled; M3 can ship with throughput only |
| Gated models/datasets block progress | Accept terms in M0; a skipped tokenizer is listed with the reason, not dropped |
| Overclaiming in posts | Each milestone lists allowed and not-allowed claims; claim checklist before posting |

---

## Key References
1. Shmidman et al., *Adapting LLMs to Hebrew: Unveiling DictaLM 2.0 with
   Enhanced Vocabulary and Instruction Capabilities*, arXiv 2407.07080 (2024).
2. Shmidman et al., *Dicta-LM 3.0: Advancing The Frontier of Hebrew Sovereign
   LLMs*, arXiv 2602.02104 (2026).
3. NLLB Team / Open Language Data Initiative, FLORES+ evaluation benchmark
   (`openlanguagedata/flores_plus`).
4. Petrov et al., *Language Model Tokenizers Introduce Unfairness Between
   Languages*, NeurIPS 2023 (prior art for cross-language token premiums;
   position this project as a Hebrew-focused, reproducible extension).
