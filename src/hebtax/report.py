"""M1 table, pair, ablation, parquet, metadata, figure, M2, and M3 writers.

Exports
-------
write_table
    Write ``table_m1.csv``.
write_pairs
    Write ``pairs_m1.csv``.
write_ablations
    Write ``ablations_m1.csv``.
write_domains
    Write ``domains_m2.csv``.
write_cost
    Write ``cost_m2.csv``.
write_context
    Write ``context_m2.csv``.
write_scenario
    Write ``scenario_m2.csv``.
write_throughput
    Write ``throughput_m3.csv``.
write_time_per_content
    Write ``time_per_content_m3.csv``.
write_generation
    Write ``generation_m3.csv``.
write_counts_parquet
    Write id and count columns. A ``text`` column is refused.
write_timings_parquet
    Write id and timing columns. A non-numeric column is refused.
write_run_meta
    Write ``run_meta.json`` or another JSON mapping.
write_figures
    Write the ratio bar chart and the per-sentence box plot.
TABLE_COLUMNS
    Claim-table column order.
PAIR_COLUMNS
    Pair-table column order.
ABLATION_COLUMNS
    Ablation-table column order.
DOMAIN_COLUMNS
    Domain-table column order.
DOMAIN_COUNT_COLUMNS
    Domain-table columns written as whole numbers.
COST_COLUMNS
    Cost-table column order.
CONTEXT_COLUMNS
    Context-table column order.
SCENARIO_COLUMNS
    Scenario-table column order.
THROUGHPUT_COLUMNS
    Throughput-table column order.
TIME_PER_CONTENT_COLUMNS
    Time-per-content table column order.
GENERATION_COLUMNS
    Generation-estimate table column order.
"""

import json

import pandas as pd

TEXT_COLUMN = "text"
ID_COLUMN = "id"
TABLE_COLUMNS = (
    "id",
    "family",
    "pair_with",
    "skipped",
    "skip_reason",
    "n_sentences",
    "tokens_he",
    "tokens_en",
    "R",
    "R_ci_low",
    "R_ci_high",
    "median_sentence_R",
    "iqr_sentence_R",
    "round_trip_fail_he",
    "round_trip_fail_en",
    "tokens_per_word_he",
    "tokens_per_word_en",
    "chars_per_token_he",
    "chars_per_token_en",
    "bytes_per_token_he",
    "bytes_per_token_en",
    "split_word_share_he",
    "split_word_share_en",
    "unk_rate_he",
    "unk_rate_en",
    "byte_fallback_rate_he",
    "byte_fallback_rate_en",
)
PAIR_COLUMNS = (
    "left_id",
    "right_id",
    "kind",
    "R_left",
    "R_right",
    "delta_R",
    "delta_ci_low",
    "delta_ci_high",
    "win_rate",
    "tie_rate",
    "loss_rate",
    "verdict",
)
ABLATION_COLUMNS = ("id", "ablation", "R", "delta_R")
DOMAIN_COLUMNS = (
    "domain",
    "id",
    "family",
    "pair_with",
    "skipped",
    "skip_reason",
    "n_passages",
    "tokens",
    "chars",
    "words",
    "tokens_per_char",
    "tokens_per_word",
    "chars_per_token",
    "split_word_share",
    "round_trip_fail",
    "offset_align_fail",
    "niqqud_multiplier",
)
DOMAIN_COUNT_COLUMNS = (
    "n_passages",
    "tokens",
    "chars",
    "words",
    "round_trip_fail",
    "offset_align_fail",
)
COST_COLUMNS = (
    "api_model",
    "tokenizer_id",
    "R",
    "input_per_million",
    "output_per_million",
    "usd_ils",
    "english_cost_usd",
    "hebrew_cost_usd",
    "english_cost_ils",
    "hebrew_cost_ils",
    "hebrew_output_assumption",
    "price_read_date",
    "source_url",
)
CONTEXT_COLUMNS = (
    "api_model",
    "tokenizer_id",
    "R",
    "n_tokens",
    "english_words",
    "hebrew_english_equivalent_words",
    "label",
)
SCENARIO_COLUMNS = (
    "api_model",
    "chats_per_month",
    "l_in",
    "l_out",
    "R",
    "english_input_tokens",
    "english_output_tokens",
    "hebrew_input_tokens",
    "hebrew_output_tokens",
    "english_cost_usd",
    "hebrew_cost_usd",
    "english_cost_ils",
    "hebrew_cost_ils",
    "formula",
    "price_read_date",
)
THROUGHPUT_COLUMNS = (
    "id",
    "pair_role",
    "quant",
    "backend",
    "device",
    "n_gpu_layers",
    "threads",
    "test",
    "n_prompt",
    "n_gen",
    "repetitions",
    "tps_median",
    "tps_min",
    "tps_max",
    "tps_mean",
    "tps_stddev",
    "skipped",
    "skip_reason",
)
TIME_PER_CONTENT_COLUMNS = (
    "id",
    "pair_role",
    "language",
    "n_sentences",
    "prompt_tokens",
    "prompt_ms_sum",
    "seconds_per_100",
    "time_ratio_he_en",
    "backend",
    "quant",
    "label",
)
GENERATION_COLUMNS = (
    "id",
    "pair_role",
    "R",
    "l_en",
    "hebrew_tokens",
    "tg_tps_median",
    "english_seconds",
    "hebrew_seconds",
    "label",
)
RATIO_LINE = 1.0
RATIO_FIGURE = "ratio_ci.png"
SENTENCE_FIGURE = "sentence_ratio.png"
FIGURE_DPI = 120


def _write_csv(path, rows, columns) -> None:
    """Write ``rows`` with a fixed column order.

    Parameters
    ----------
    path
        Destination CSV path.
    rows
        Sequence of mappings.
    columns
        Column names in order.
    """
    frame = pd.DataFrame(list(rows), columns=list(columns))
    frame.to_csv(path, index=False)


def write_table(path, rows) -> None:
    """Write the claim table.

    Parameters
    ----------
    path
        Destination path for ``table_m1.csv``.
    rows
        One mapping per registry id, registry order.
    """
    _write_csv(path, rows, TABLE_COLUMNS)


def write_pairs(path, rows) -> None:
    """Write the pair table.

    Parameters
    ----------
    path
        Destination path for ``pairs_m1.csv``.
    rows
        Pair mappings.
    """
    _write_csv(path, rows, PAIR_COLUMNS)


def write_ablations(path, rows) -> None:
    """Write the ablation table.

    Parameters
    ----------
    path
        Destination path for ``ablations_m1.csv``.
    rows
        Ablation mappings.
    """
    _write_csv(path, rows, ABLATION_COLUMNS)


def write_cost(path, rows) -> None:
    """Write the M2 cost table.

    Parameters
    ----------
    path
        Destination path for ``cost_m2.csv``.
    rows
        One mapping per priced API model.
    """
    _write_csv(path, rows, COST_COLUMNS)


def write_context(path, rows) -> None:
    """Write the M2 context table.

    Parameters
    ----------
    path
        Destination path for ``context_m2.csv``.
    rows
        One mapping per priced API model and window.
    """
    _write_csv(path, rows, CONTEXT_COLUMNS)


def write_scenario(path, rows) -> None:
    """Write the M2 scenario table.

    Parameters
    ----------
    path
        Destination path for ``scenario_m2.csv``.
    rows
        One mapping per scenario model.
    """
    _write_csv(path, rows, SCENARIO_COLUMNS)


def write_throughput(path, rows) -> None:
    """Write the M3 throughput table.

    Parameters
    ----------
    path
        Destination path for ``throughput_m3.csv``.
    rows
        One mapping per model and ``llama-bench`` test.
    """
    _write_csv(path, rows, THROUGHPUT_COLUMNS)


def write_time_per_content(path, rows) -> None:
    """Write the M3 time-per-content table.

    Parameters
    ----------
    path
        Destination path for ``time_per_content_m3.csv``.
    rows
        One mapping per model and language.
    """
    _write_csv(path, rows, TIME_PER_CONTENT_COLUMNS)


def write_generation(path, rows) -> None:
    """Write the M3 generation-estimate table.

    Parameters
    ----------
    path
        Destination path for ``generation_m3.csv``.
    rows
        One mapping per model.
    """
    _write_csv(path, rows, GENERATION_COLUMNS)


def write_domains(path, rows) -> None:
    """Write the M2 domain table.

    Parameters
    ----------
    path
        Destination path for ``domains_m2.csv``.
    rows
        One mapping per domain and tokenizer.
    """
    frame = pd.DataFrame(list(rows), columns=list(DOMAIN_COLUMNS))
    # A skipped row has empty counts; a nullable type keeps the rest whole.
    count_types = {name: "Int64" for name in DOMAIN_COUNT_COLUMNS}
    frame.astype(count_types).to_csv(path, index=False)


def write_counts_parquet(path, frame) -> None:
    """Write per-sentence counts. A ``text`` column is refused.

    Parameters
    ----------
    path
        Destination parquet path.
    frame
        Table with ``id`` and count columns.

    Raises
    ------
    ValueError
        ``frame`` has a ``text`` column.
    """
    if TEXT_COLUMN in frame.columns:
        raise ValueError("counts parquet must not contain a text column")
    frame.to_parquet(path, index=False)


def write_timings_parquet(path, frame) -> None:
    """Write per-sentence timings. A non-numeric column is refused.

    Parameters
    ----------
    path
        Destination parquet path.
    frame
        Table with ``id`` and numeric timing columns.

    Raises
    ------
    ValueError
        ``frame`` has a ``text`` column or any other non-numeric column.
    """
    extra = list(frame.select_dtypes(exclude="number").columns)
    if TEXT_COLUMN in frame.columns or extra:
        raise ValueError(f"timings parquet must be numeric, found {extra}")
    frame.to_parquet(path, index=False)


def write_run_meta(path, meta: dict) -> None:
    """Write run metadata as JSON.

    Parameters
    ----------
    path
        Destination path for ``run_meta.json``.
    meta : dict
        Metadata mapping. Secrets are not written.
    """
    path.write_text(
        json.dumps(meta, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def write_figures(output_dir, table_rows, sentence_ratio_map) -> None:
    """Write the ratio bar chart and the per-sentence box plot.

    Parameters
    ----------
    output_dir
        Directory that receives the PNG files.
    table_rows
        Claim-table rows. Skipped rows are omitted.
    sentence_ratio_map
        Tokenizer id to per-sentence ratio sequence.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    counted = [row for row in table_rows if not row["skipped"]]
    labels = [row["id"] for row in counted]
    ratios = [row["R"] for row in counted]
    lows = [row["R"] - row["R_ci_low"] for row in counted]
    highs = [row["R_ci_high"] - row["R"] for row in counted]
    figure, axis = plt.subplots()
    axis.bar(labels, ratios, yerr=[lows, highs], capsize=3)
    axis.axhline(RATIO_LINE)
    axis.set_ylabel("R")
    axis.tick_params(axis="x", labelrotation=90)
    figure.tight_layout()
    figure.savefig(output_dir.joinpath(RATIO_FIGURE), dpi=FIGURE_DPI)
    plt.close(figure)

    figure, axis = plt.subplots()
    series = [sentence_ratio_map[label] for label in labels]
    axis.boxplot(series, tick_labels=labels)
    axis.set_ylabel("sentence R")
    axis.tick_params(axis="x", labelrotation=90)
    figure.tight_layout()
    figure.savefig(output_dir.joinpath(SENTENCE_FIGURE), dpi=FIGURE_DPI)
    plt.close(figure)
