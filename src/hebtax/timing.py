"""llama-bench parsing, completion timings, quant checks, and estimates.

Pure functions over saved bench JSON, ``/completion`` bodies, and
hand-computed numbers. Callers pass already-captured text or sample
lists. This module does not start llama.cpp.

Exports
-------
parse_llama_bench_json
    Parse ``llama-bench -o json`` stdout into rows tagged ``pp512`` or
    ``tg128``.
parse_completion_timings
    Read ``prompt_ms`` and the prompt token count from one
    ``/completion`` body.
median_range
    Median, min, and max of throughput samples.
refuse_mixed_quant
    Raise when a pair's GGUF quant strings differ.
generation_seconds
    Token count divided by generation tokens per second.
generation_estimate
    Hebrew tokens and generation seconds from ``L_en``, R, and tg median.
LABEL_ESTIMATE
    Generation-table label. Every estimate row uses this string.
seconds_per_100
    Prefill seconds per 100 sentences from a millisecond sum.
time_ratio
    Hebrew millisecond sum divided by the English sum.
TEST_PP512
    Prompt-processing test name.
TEST_TG128
    Generation test name.
N_PROMPT_PP512
    Default ``llama-bench`` prompt length.
N_GEN_TG128
    Default ``llama-bench`` generation length.
"""

import json

import numpy as np

TEST_PP512 = "pp512"
TEST_TG128 = "tg128"
N_PROMPT_PP512 = 512
N_GEN_TG128 = 128
N_GEN_NONE = 0
N_PROMPT_NONE = 0
TEST_KEY = "test"
N_PROMPT_KEY = "n_prompt"
N_GEN_KEY = "n_gen"
TIMINGS_KEY = "timings"
PROMPT_MS_KEY = "prompt_ms"
PROMPT_N_KEY = "prompt_n"
TOKENS_EVALUATED_KEY = "tokens_evaluated"
MS_PER_SECOND = 1000.0
SENTENCES_PER_HEADLINE = 100
LABEL_ESTIMATE = "estimate"


def parse_llama_bench_json(text: str) -> list[dict]:
    """Return ``llama-bench`` JSON rows tagged with the test name.

    Parameters
    ----------
    text : str
        JSON stdout from ``llama-bench -o json``.

    Returns
    -------
    list[dict]
        One mapping per bench object. ``pp512`` and ``tg128`` rows gain
        a ``test`` field.

    Raises
    ------
    ValueError
        ``text`` is not a JSON array of objects.
    """
    document = json.loads(text)
    if not isinstance(document, list):
        raise ValueError("llama-bench JSON must be an array")
    rows = []
    for item in document:
        if not isinstance(item, dict):
            raise ValueError("llama-bench JSON rows must be objects")
        row = dict(item)
        n_prompt = int(row.get(N_PROMPT_KEY, N_PROMPT_NONE))
        n_gen = int(row.get(N_GEN_KEY, N_GEN_NONE))
        if n_prompt == N_PROMPT_PP512 and n_gen == N_GEN_NONE:
            row[TEST_KEY] = TEST_PP512
        elif n_prompt == N_PROMPT_NONE and n_gen == N_GEN_TG128:
            row[TEST_KEY] = TEST_TG128
        rows.append(row)
    return rows


def median_range(samples) -> tuple[float, float, float]:
    """Return the median, min, and max of ``samples``.

    Parameters
    ----------
    samples
        Throughput samples, typically ``samples_ts``.

    Returns
    -------
    tuple[float, float, float]
        Median, minimum, and maximum.

    Raises
    ------
    ValueError
        ``samples`` is empty.
    """
    values = [float(sample) for sample in samples]
    if not values:
        raise ValueError("samples must not be empty")
    array = np.asarray(values, dtype=float)
    return float(np.median(array)), float(np.min(array)), float(np.max(array))


def refuse_mixed_quant(quants: list[str]) -> None:
    """Raise when the pair does not share one quant string.

    Parameters
    ----------
    quants : list[str]
        GGUF quant strings, one per model.

    Raises
    ------
    ValueError
        The list is empty or the strings are not all equal.
    """
    unique = set(quants)
    if len(unique) != 1:
        raise ValueError("pair GGUF quant strings differ")


def generation_seconds(n_tokens, tokens_per_second) -> float:
    """Return generation time for ``n_tokens`` at ``tokens_per_second``.

    Parameters
    ----------
    n_tokens
        Token count.
    tokens_per_second
        Generation throughput.

    Returns
    -------
    float
        Seconds.

    Raises
    ------
    ValueError
        ``tokens_per_second`` is not positive.
    """
    rate = float(tokens_per_second)
    if rate <= 0:
        raise ValueError("tokens_per_second must be positive")
    return float(n_tokens) / rate


def _require_count(value, name: str) -> int:
    """Return ``value`` when it is a positive integer.

    Parameters
    ----------
    value
        Candidate count.
    name : str
        Field name used in the error.

    Returns
    -------
    int
        The integer value.

    Raises
    ------
    ValueError
        ``value`` is a bool, a non-integer, or not positive.
    """
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer")
    count = int(value)
    if count < 1:
        raise ValueError(f"{name} must be positive")
    return count


def generation_estimate(l_en, ratio, tg_tps_median) -> tuple[float, float, float]:
    """Return Hebrew tokens and generation-time estimates.

    Parameters
    ----------
    l_en
        English-equivalent output length.
    ratio
        M1 parallel ratio R.
    tg_tps_median
        ``tg128`` median tokens per second.

    Returns
    -------
    tuple[float, float, float]
        ``hebrew_tokens``, ``english_seconds``, ``hebrew_seconds``.

    Raises
    ------
    ValueError
        A value is a bool, ``l_en`` is not a positive integer, or a
        rate or ratio is not a positive finite number.
    """
    if isinstance(ratio, bool) or isinstance(tg_tps_median, bool):
        raise ValueError("ratio and tg_tps_median must be numbers")
    count = _require_count(l_en, "l_en")
    scale = float(ratio)
    # NaN is not <= 0, so a sign check alone would let it through.
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("ratio must be a positive finite number")
    if not np.isfinite(float(tg_tps_median)):
        raise ValueError("tg_tps_median must be a finite number")
    hebrew_tokens = float(count) * scale
    english_seconds = generation_seconds(count, tg_tps_median)
    hebrew_seconds = generation_seconds(hebrew_tokens, tg_tps_median)
    return hebrew_tokens, english_seconds, hebrew_seconds


def parse_completion_timings(payload: dict) -> tuple[float, int]:
    """Return ``prompt_ms`` and the prompt token count.

    Parameters
    ----------
    payload : dict
        One ``/completion`` response body.

    Returns
    -------
    tuple[float, int]
        Engine prompt milliseconds and prompt token count.

    Raises
    ------
    ValueError
        ``payload`` is not a mapping, or the timing fields are missing.
    """
    if not isinstance(payload, dict):
        raise ValueError("completion payload must be a mapping")
    timings = payload.get(TIMINGS_KEY)
    if not isinstance(timings, dict) or PROMPT_MS_KEY not in timings:
        raise ValueError("completion timings.prompt_ms is missing")
    if PROMPT_N_KEY in timings:
        prompt_tokens = int(timings[PROMPT_N_KEY])
    elif TOKENS_EVALUATED_KEY in payload:
        prompt_tokens = int(payload[TOKENS_EVALUATED_KEY])
    else:
        raise ValueError("completion prompt token count is missing")
    return float(timings[PROMPT_MS_KEY]), prompt_tokens


def seconds_per_100(prompt_ms_sum, n_sentences) -> float:
    """Return prefill seconds per 100 sentences.

    Parameters
    ----------
    prompt_ms_sum
        Sum of ``timings.prompt_ms`` over the timed sentences.
    n_sentences
        Sentence count.

    Returns
    -------
    float
        ``(Σ prompt_ms / 1000) × 100 / n_sentences``.

    Raises
    ------
    ValueError
        ``n_sentences`` is not a positive integer.
    """
    count = _require_count(n_sentences, "n_sentences")
    return (float(prompt_ms_sum) * SENTENCES_PER_HEADLINE) / (
        MS_PER_SECOND * count
    )


def time_ratio(hebrew_ms_sum, english_ms_sum) -> float:
    """Return the Hebrew/English ratio of two millisecond sums.

    Parameters
    ----------
    hebrew_ms_sum
        Hebrew ``prompt_ms`` sum.
    english_ms_sum
        English ``prompt_ms`` sum.

    Returns
    -------
    float
        ``hebrew_ms_sum / english_ms_sum``.

    Raises
    ------
    ValueError
        ``english_ms_sum`` is zero.
    """
    english = float(english_ms_sum)
    if english == 0:
        raise ValueError("english_ms_sum must be non-zero")
    return float(hebrew_ms_sum) / english
