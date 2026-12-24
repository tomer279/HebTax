"""Workload cost, Hebrew token scaling, usable context, and price files.

Pure functions over token counts, ratios, and a dated price YAML. Callers
pass already-counted values. Prices stay in the YAML; this module does
not hard-code them.

Exports
-------
workload_cost
    Input and output tokens times the matching per-million prices.
hebrew_tokens
    English-equivalent tokens times the parallel ratio R.
english_equivalent_words
    English words that fit in N tokens on a parallel corpus.
hebrew_english_equivalent_words
    That English figure divided by R.
load_prices
    Read a dated price file. Missing ``read_date`` or ``source_url``
    raises.
parallel_ratio_paired
    Corpus R after refusing unpaired id lists.
HEBREW_OUTPUT_ASSUMPTION
    Label written on every cost and scenario row.
CONTEXT_LABEL
    Label written on every context row.
TOKENS_PER_MILLION
    Price-file unit. Prices are USD per million tokens.
"""

from pathlib import Path

import numpy as np
import yaml

from hebtax.metrics import parallel_ratio

TOKENS_PER_MILLION = 1_000_000
CURRENCY_USD = "USD"
HEBREW_OUTPUT_ASSUMPTION = (
    "hebrew output tokens = english-equivalent output tokens × R"
)
CONTEXT_LABEL = "english-equivalent words from parallel ratio"
REQUIRED_FILE_KEYS = (
    "read_date",
    "currency",
    "models",
)
REQUIRED_MODEL_KEYS = (
    "api_model",
    "tokenizer_id",
    "input_per_million",
    "output_per_million",
    "source_url",
    "context_window",
)


def _as_number(value, label: str) -> float:
    """Return ``value`` as a finite float.

    Parameters
    ----------
    value
        Candidate number. Booleans are refused.
    label : str
        Name used in the error message.

    Returns
    -------
    float
        The value as a Python float.

    Raises
    ------
    ValueError
        ``value`` is a bool, not a real number, or not finite.
    """
    if isinstance(value, bool) or not isinstance(
        value,
        (int, float, np.integer, np.floating),
    ):
        raise ValueError(f"{label} must be a real number")
    number = float(value)
    if not np.isfinite(number):
        raise ValueError(f"{label} must be finite")
    return number


def _as_non_negative(value, label: str) -> float:
    """Return ``value`` as a finite non-negative float.

    Parameters
    ----------
    value
        Candidate count or price.
    label : str
        Name used in the error message.

    Returns
    -------
    float
        The value as a Python float.

    Raises
    ------
    ValueError
        ``value`` is negative, a bool, or not a finite real number.
    """
    number = _as_number(value, label)
    if number < 0:
        raise ValueError(f"{label} must be non-negative")
    return number


def _as_positive(value, label: str) -> float:
    """Return ``value`` as a finite positive float.

    Parameters
    ----------
    value
        Candidate ratio or denominator.
    label : str
        Name used in the error message.

    Returns
    -------
    float
        The value as a Python float.

    Raises
    ------
    ValueError
        ``value`` is not positive.
    """
    number = _as_number(value, label)
    if number <= 0:
        raise ValueError(f"{label} must be positive")
    return number


def _as_id_list(values, label: str) -> tuple:
    """Return ``values`` as a tuple of ids.

    Parameters
    ----------
    values
        Sequence of sentence or passage ids.
    label : str
        Name used in the error message.

    Returns
    -------
    tuple
        The ids in order.

    Raises
    ------
    ValueError
        ``values`` is not a non-string sequence.
    """
    if isinstance(values, (str, bytes)) or not hasattr(values, "__iter__"):
        raise ValueError(f"{label} must be a sequence of ids")
    return tuple(values)


def workload_cost(
    input_tokens,
    output_tokens,
    input_price,
    output_price,
) -> float:
    """Return workload cost in the price-file currency.

    ``cost = input_tokens × input_price + output_tokens × output_price``.
    Prices are per million tokens.

    Parameters
    ----------
    input_tokens
        Input token count.
    output_tokens
        Output token count.
    input_price
        Input price per million tokens.
    output_price
        Output price per million tokens.

    Returns
    -------
    float
        Workload cost.
    """
    n_in = _as_non_negative(input_tokens, "input_tokens")
    n_out = _as_non_negative(output_tokens, "output_tokens")
    price_in = _as_non_negative(input_price, "input_price")
    price_out = _as_non_negative(output_price, "output_price")
    return (
        n_in * price_in / TOKENS_PER_MILLION
        + n_out * price_out / TOKENS_PER_MILLION
    )


def hebrew_tokens(english_equivalent_tokens, ratio) -> float:
    """Return English-equivalent tokens scaled by ``ratio``.

    Parameters
    ----------
    english_equivalent_tokens
        Token count measured as if the text were English.
    ratio
        Parallel Hebrew/English token ratio R.

    Returns
    -------
    float
        Estimated Hebrew tokens.
    """
    tokens = _as_non_negative(
        english_equivalent_tokens,
        "english_equivalent_tokens",
    )
    scale = _as_positive(ratio, "ratio")
    return tokens * scale


def english_equivalent_words(n_tokens, words, tokens) -> float:
    """Return English words that fit in ``n_tokens``.

    The corpus rate is ``Σ words / Σ tokens`` on the parallel English
    side. The result is ``n_tokens`` times that rate.

    Parameters
    ----------
    n_tokens
        Window size in tokens.
    words
        English word count, or counts to sum.
    tokens
        English token count, or counts to sum.

    Returns
    -------
    float
        English-equivalent words.
    """
    window = _as_non_negative(n_tokens, "n_tokens")
    word_total = float(np.sum(np.asarray(words, dtype=float)))
    token_sum = float(np.sum(np.asarray(tokens, dtype=float)))
    token_total = _as_positive(token_sum, "tokens")
    if word_total < 0:
        raise ValueError("words must be non-negative")
    return window * word_total / token_total


def hebrew_english_equivalent_words(n_tokens, words, tokens, ratio) -> float:
    """Return Hebrew English-equivalent words that fit in ``n_tokens``.

    Parameters
    ----------
    n_tokens
        Window size in tokens.
    words
        English word count, or counts to sum.
    tokens
        English token count, or counts to sum.
    ratio
        Parallel Hebrew/English token ratio R.

    Returns
    -------
    float
        English-equivalent words divided by R.
    """
    english_words = english_equivalent_words(n_tokens, words, tokens)
    scale = _as_positive(ratio, "ratio")
    return english_words / scale


def _require_mapping(document, label: str) -> dict:
    """Return ``document`` after checking that it is a mapping.

    Parameters
    ----------
    document
        Parsed YAML value.
    label : str
        Name used in the error message.

    Returns
    -------
    dict
        The mapping.

    Raises
    ------
    ValueError
        ``document`` is not a mapping.
    """
    if not isinstance(document, dict):
        raise ValueError(f"{label} must be a mapping")
    return document


def _require_keys(document: dict, keys, label: str) -> None:
    """Raise when ``document`` is missing one of ``keys``.

    Parameters
    ----------
    document : dict
        Mapping to check.
    keys
        Required key names.
    label : str
        Name used in the error message.

    Raises
    ------
    ValueError
        A required key is missing or empty.
    """
    for key in keys:
        if key not in document or document[key] in (None, ""):
            raise ValueError(f"{label} missing {key}")


def load_prices(path) -> dict:
    """Return a validated price-file mapping.

    Parameters
    ----------
    path
        Path to ``configs/prices_YYYY-MM-DD.yaml``.

    Returns
    -------
    dict
        Price file with ``read_date`` as an ISO date string.

    Raises
    ------
    ValueError
        The file is missing ``read_date`` or a model ``source_url``, or
        another required key is absent.
    """
    price_path = Path(path)
    document = _require_mapping(
        yaml.safe_load(price_path.read_text(encoding="utf-8")),
        str(price_path),
    )
    _require_keys(document, REQUIRED_FILE_KEYS, str(price_path))
    if document["currency"] != CURRENCY_USD:
        raise ValueError("currency must be USD")
    models = document["models"]
    if not isinstance(models, list) or not models:
        raise ValueError("models must be a non-empty list")
    for index, row in enumerate(models):
        model = _require_mapping(row, f"models[{index}]")
        _require_keys(model, REQUIRED_MODEL_KEYS, f"models[{index}]")
        _as_non_negative(model["input_per_million"], "input_per_million")
        _as_non_negative(model["output_per_million"], "output_per_million")
        _as_positive(model["context_window"], "context_window")
    document["read_date"] = str(document["read_date"])
    if "fx_date" in document and document["fx_date"] not in (None, ""):
        document["fx_date"] = str(document["fx_date"])
    if "usd_ils" in document and document["usd_ils"] not in (None, ""):
        document["usd_ils"] = _as_positive(document["usd_ils"], "usd_ils")
    return document


def parallel_ratio_paired(ids_he, tokens_he, ids_en, tokens_en) -> float:
    """Return corpus R after refusing unpaired collections.

    Parameters
    ----------
    ids_he
        Hebrew ids, one per count.
    tokens_he
        Hebrew token counts.
    ids_en
        English ids, one per count.
    tokens_en
        English token counts.

    Returns
    -------
    float
        ``Σ tokens_he / Σ tokens_en``.

    Raises
    ------
    ValueError
        The id lists differ, or the counts are not a parallel pair.
    """
    hebrew_ids = _as_id_list(ids_he, "ids_he")
    english_ids = _as_id_list(ids_en, "ids_en")
    if hebrew_ids != english_ids:
        raise ValueError("unrelated collections are not parallel")
    return parallel_ratio(tokens_he, tokens_en)
