"""llama-bench parsing, throughput summaries, quant checks, and estimates.

Pure functions over saved bench JSON and hand-computed numbers. Callers
pass already-captured text or sample lists. This module does not start
llama.cpp.

Exports
-------
parse_llama_bench_json
    Parse ``llama-bench -o json`` stdout into rows tagged ``pp512`` or
    ``tg128``.
median_range
    Median, min, and max of throughput samples.
refuse_mixed_quant
    Raise when a pair's GGUF quant strings differ.
generation_seconds
    Token count divided by generation tokens per second.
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
