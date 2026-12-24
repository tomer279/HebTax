"""Parallel ratios, bootstrap intervals, language-internal rates, verdicts,
and ablation helpers.

Pure functions over count arrays, ratios, and sentence strings. Callers
pass already-counted values. `normalize_nfd` also accepts raw text.

Exports
-------
parallel_ratio
    Corpus Hebrew/English token ratio ``Σ he / Σ en``.
sentence_ratios
    Per-sentence Hebrew/English token ratios.
median_iqr
    Median and IQR of a value array.
bootstrap_ratio_ci
    Paired percentile interval for the corpus ratio.
bootstrap_delta_ci
    Paired percentile interval for ``R_left − R_right``.
win_tie_loss
    Per-sentence win, tie, and loss rates for a pair of ratio arrays.
tokens_per_word
    ``Σ tokens / Σ words``.
chars_per_token
    ``Σ chars / Σ tokens``. Also used for bytes per token.
tokens_per_char
    ``Σ tokens / Σ chars``. Reciprocal of ``chars_per_token``.
domain_ratio
    Refuse a Hebrew/English ratio on one native domain.
niqqud_multiplier
    ``Σ tokens_niqqud / Σ tokens_plain`` on paired passages.
split_word_share
    Share of words whose overlap count is at least 2.
rate
    ``count / total``.
verdict_ratio
    H1 verdict against boundary 1.0.
verdict_delta
    H2/H3 verdict against boundary 0.
normalize_nfd
    NFD, then ``str.strip``.
replace_geresh
    Hebrew geresh and gershayim to ASCII quotes.
delta_r
    Ablation ``R`` minus the NFC claim ``R``.
"""

import unicodedata

import numpy as np

PERCENTILE_LOW = 2.5
PERCENTILE_HIGH = 97.5
QUARTILE_LOW = 25.0
QUARTILE_HIGH = 75.0
RATIO_BOUNDARY = 1.0
DELTA_BOUNDARY = 0.0
SPLIT_WORD_MIN_TOKENS = 2
PAIR_HE_INDEX = 0
PAIR_EN_INDEX = 1
VERDICT_CONFIRMED = "confirmed"
VERDICT_UNCLEAR = "unclear"
VERDICT_REJECTED = "rejected"
NFD_FORM = "NFD"
GERESH = "\u05f3"
GERSHAYIM = "\u05f4"
ASCII_APOSTROPHE = "'"
ASCII_QUOTE = '"'


def _as_1d(values, label: str) -> np.ndarray:
    """Return ``values`` as a non-empty 1-d array.

    Parameters
    ----------
    values
        Candidate array or sequence.
    label : str
        Name used in the error message.

    Returns
    -------
    numpy.ndarray
        A 1-d array with at least one entry.

    Raises
    ------
    ValueError
        ``values`` is not 1-d or is empty.
    """
    array = np.asarray(values)
    if array.ndim != 1 or array.size == 0:
        raise ValueError(f"{label} must be a non-empty 1-d array")
    return array


def _as_counts(values, label: str) -> np.ndarray:
    """Return non-negative integer counts.

    Parameters
    ----------
    values
        Candidate count array or sequence.
    label : str
        Name used in the error message.

    Returns
    -------
    numpy.ndarray
        Integer counts.

    Raises
    ------
    ValueError
        ``values`` is not a 1-d integer array, is empty, or has a
        negative entry.
    """
    array = _as_1d(values, label)
    if array.dtype == object or not np.issubdtype(array.dtype, np.integer):
        raise ValueError(f"{label} must contain integers")
    if np.any(array < 0):
        raise ValueError(f"{label} must be non-negative")
    return array


def _paired_counts(tokens_he, tokens_en) -> tuple[np.ndarray, np.ndarray]:
    """Return aligned Hebrew and English count arrays.

    Parameters
    ----------
    tokens_he
        Hebrew token counts, one per sentence.
    tokens_en
        English token counts, one per sentence.

    Returns
    -------
    tuple[numpy.ndarray, numpy.ndarray]
        The two count arrays.

    Raises
    ------
    ValueError
        The arrays differ in length, or any English count is 0.
    """
    he = _as_counts(tokens_he, "tokens_he")
    en = _as_counts(tokens_en, "tokens_en")
    if he.size != en.size:
        raise ValueError("tokens_he and tokens_en must have the same length")
    if np.any(en == 0):
        raise ValueError("tokens_en must be positive")
    return he, en


def _require_boot(n_boot, seed) -> tuple[int, int]:
    """Return validated bootstrap length and seed.

    Parameters
    ----------
    n_boot
        Number of bootstrap replicates.
    seed
        Seed for ``PCG64``.

    Returns
    -------
    tuple[int, int]
        ``n_boot`` and ``seed``.

    Raises
    ------
    ValueError
        ``n_boot`` is not a positive integer, or ``seed`` is not an
        integer.
    """
    if isinstance(n_boot, bool) or not isinstance(n_boot, int) or n_boot < 1:
        raise ValueError("n_boot must be a positive integer")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")
    return n_boot, seed


def _percentile_ci(replicates: np.ndarray) -> tuple[float, float]:
    """Return the 2.5 and 97.5 percentiles of bootstrap replicates.

    Parameters
    ----------
    replicates : numpy.ndarray
        Bootstrap replicate values.

    Returns
    -------
    tuple[float, float]
        Percentile interval with the default linear method.
    """
    bounds = np.percentile(
        replicates,
        [PERCENTILE_LOW, PERCENTILE_HIGH],
    )
    low_index = 0
    high_index = 1
    return float(bounds[low_index]), float(bounds[high_index])


def _side_counts(tokens_side) -> tuple[np.ndarray, np.ndarray]:
    """Return one paired-comparison side as Hebrew and English counts.

    Parameters
    ----------
    tokens_side
        ``(tokens_he, tokens_en)`` for one side of the comparison.

    Returns
    -------
    tuple[numpy.ndarray, numpy.ndarray]
        Hebrew and English counts.

    Raises
    ------
    ValueError
        ``tokens_side`` is not a pair of count arrays.
    """
    try:
        tokens_he = tokens_side[PAIR_HE_INDEX]
        tokens_en = tokens_side[PAIR_EN_INDEX]
    except (TypeError, IndexError, KeyError) as exc:
        raise ValueError(
            "each comparison side must be (tokens_he, tokens_en)"
        ) from exc
    return _paired_counts(tokens_he, tokens_en)


def _sum_positive(values, label: str) -> float:
    """Return the sum of a scalar or 1-d array, refusing a zero total.

    Parameters
    ----------
    values
        Scalar or array of non-negative numbers.
    label : str
        Name used in the error message.

    Returns
    -------
    float
        The sum.

    Raises
    ------
    ValueError
        The sum is 0, an array entry is negative, or the value is not
        1-d.
    """
    array = np.asarray(values, dtype=float)
    if array.ndim > 1:
        raise ValueError(f"{label} must be a scalar or a 1-d array")
    if array.size == 0 or np.any(array < 0):
        raise ValueError(f"{label} must be non-negative")
    total = float(np.sum(array))
    if total == 0:
        raise ValueError(f"{label} sum must be positive")
    return total


def _ratio_of_totals(
    numerator,
    denominator,
    numerator_label: str,
    denominator_label: str,
) -> float:
    """Return ``Σ numerator / Σ denominator`` after a length check.

    Parameters
    ----------
    numerator
        Scalar or 1-d values to sum.
    denominator
        Scalar or 1-d values to sum.
    numerator_label : str
        Name used in the error message.
    denominator_label : str
        Name used in the error message.

    Returns
    -------
    float
        The ratio of the two totals.

    Raises
    ------
    ValueError
        Both sides are arrays of different lengths.
    """
    numerator_array = np.asarray(numerator)
    denominator_array = np.asarray(denominator)
    if (
        numerator_array.ndim > 0
        and denominator_array.ndim > 0
        and numerator_array.size != denominator_array.size
    ):
        raise ValueError(
            f"{numerator_label} and {denominator_label} must have the same length"
        )
    return (
        _sum_positive(numerator, numerator_label)
        / _sum_positive(denominator, denominator_label)
    )


def _verdict(ci_low, ci_high, boundary: float, confirmed_below: bool) -> str:
    """Return confirmed, unclear, or rejected for one confidence interval.

    Parameters
    ----------
    ci_low
        Lower end of the interval.
    ci_high
        Upper end of the interval.
    boundary : float
        Value the interval is judged against.
    confirmed_below : bool
        True when the predicted side is entirely below ``boundary``.

    Returns
    -------
    str
        ``unclear`` when the interval covers ``boundary``, otherwise
        ``confirmed`` or ``rejected``.

    Raises
    ------
    ValueError
        ``ci_low`` is greater than ``ci_high``, or either end is NaN.
    """
    low = float(ci_low)
    high = float(ci_high)
    if not low <= high:
        raise ValueError("ci_low must be <= ci_high, and neither may be NaN")
    if low <= boundary <= high:
        return VERDICT_UNCLEAR
    if confirmed_below:
        if high < boundary:
            return VERDICT_CONFIRMED
        return VERDICT_REJECTED
    if low > boundary:
        return VERDICT_CONFIRMED
    return VERDICT_REJECTED


def parallel_ratio(tokens_he, tokens_en) -> float:
    """Return the corpus ratio ``Σ tokens_he / Σ tokens_en``.

    Parameters
    ----------
    tokens_he
        Hebrew token counts, one per sentence.
    tokens_en
        English token counts, one per sentence.

    Returns
    -------
    float
        Corpus ratio. This is not the mean of per-sentence ratios.
    """
    he, en = _paired_counts(tokens_he, tokens_en)
    return float(he.sum() / en.sum())


def sentence_ratios(tokens_he, tokens_en) -> np.ndarray:
    """Return per-sentence ratios ``tokens_he / tokens_en``.

    Parameters
    ----------
    tokens_he
        Hebrew token counts, one per sentence.
    tokens_en
        English token counts, one per sentence.

    Returns
    -------
    numpy.ndarray
        One ratio per sentence, same order.
    """
    he, en = _paired_counts(tokens_he, tokens_en)
    return he / en


def median_iqr(values) -> tuple[float, float]:
    """Return the median and IQR of ``values``.

    Quartiles use ``numpy.percentile`` with the default linear method.
    IQR is ``Q3 − Q1``.

    Parameters
    ----------
    values
        One-dimensional numeric array, typically per-sentence ratios.

    Returns
    -------
    tuple[float, float]
        Median and IQR.
    """
    array = _as_1d(values, "values").astype(float)
    quartile_pair = np.percentile(
        array,
        [QUARTILE_LOW, QUARTILE_HIGH],
    )
    q1_index = 0
    q3_index = 1
    iqr = float(quartile_pair[q3_index] - quartile_pair[q1_index])
    return float(np.median(array)), iqr


def bootstrap_ratio_ci(
    tokens_he,
    tokens_en,
    n_boot,
    seed,
) -> tuple[float, float]:
    """Return the paired percentile interval for the corpus ratio.

    Sentence ids are resampled with replacement. The same ids are used
    for Hebrew and English.

    Parameters
    ----------
    tokens_he
        Hebrew token counts, one per sentence.
    tokens_en
        English token counts, one per sentence.
    n_boot
        Number of bootstrap replicates.
    seed
        Seed for ``numpy.random.PCG64``.

    Returns
    -------
    tuple[float, float]
        2.5 and 97.5 percentiles of the bootstrap ratios.
    """
    he, en = _paired_counts(tokens_he, tokens_en)
    n_boot, seed = _require_boot(n_boot, seed)
    n_sentences = he.size
    rng = np.random.Generator(np.random.PCG64(seed))
    replicates = np.empty(n_boot, dtype=float)
    for boot_index in range(n_boot):
        sample = rng.integers(0, n_sentences, size=n_sentences)
        replicates[boot_index] = he[sample].sum() / en[sample].sum()
    return _percentile_ci(replicates)


def bootstrap_delta_ci(
    tokens_left,
    tokens_right,
    n_boot,
    seed,
) -> tuple[float, float]:
    """Return the paired percentile interval for ``R_left − R_right``.

    Each side is ``(tokens_he, tokens_en)``. One resampled id list is
    used for all four arrays.

    Parameters
    ----------
    tokens_left
        Left-hand ``(tokens_he, tokens_en)``.
    tokens_right
        Right-hand ``(tokens_he, tokens_en)``.
    n_boot
        Number of bootstrap replicates.
    seed
        Seed for ``numpy.random.PCG64``.

    Returns
    -------
    tuple[float, float]
        2.5 and 97.5 percentiles of the bootstrap deltas.

    Raises
    ------
    ValueError
        The two sides have different sentence counts.
    """
    left_he, left_en = _side_counts(tokens_left)
    right_he, right_en = _side_counts(tokens_right)
    if left_he.size != right_he.size:
        raise ValueError("left and right must have the same length")
    n_boot, seed = _require_boot(n_boot, seed)
    n_sentences = left_he.size
    rng = np.random.Generator(np.random.PCG64(seed))
    replicates = np.empty(n_boot, dtype=float)
    for boot_index in range(n_boot):
        sample = rng.integers(0, n_sentences, size=n_sentences)
        ratio_left = left_he[sample].sum() / left_en[sample].sum()
        ratio_right = right_he[sample].sum() / right_en[sample].sum()
        replicates[boot_index] = ratio_left - ratio_right
    return _percentile_ci(replicates)


def win_tie_loss(ratio_left, ratio_right) -> tuple[float, float, float]:
    """Return per-sentence win, tie, and loss rates.

    Left wins a sentence when its ratio is strictly lower.

    Parameters
    ----------
    ratio_left
        Left-hand per-sentence ratios.
    ratio_right
        Right-hand per-sentence ratios.

    Returns
    -------
    tuple[float, float, float]
        Win rate, tie rate, and loss rate. The three rates sum to 1.

    Raises
    ------
    ValueError
        The arrays differ in length, or a ratio is not finite.
    """
    left = _as_1d(ratio_left, "ratio_left").astype(float)
    right = _as_1d(ratio_right, "ratio_right").astype(float)
    if left.size != right.size:
        raise ValueError("ratio_left and ratio_right must have the same length")
    if not np.all(np.isfinite(left)) or not np.all(np.isfinite(right)):
        raise ValueError("ratio_left and ratio_right must be finite")
    n_sentences = float(left.size)
    win_rate = float(np.count_nonzero(left < right) / n_sentences)
    tie_rate = float(np.count_nonzero(left == right) / n_sentences)
    loss_rate = float(np.count_nonzero(left > right) / n_sentences)
    return win_rate, tie_rate, loss_rate


def tokens_per_word(tokens, n_words) -> float:
    """Return ``Σ tokens / Σ words``.

    Parameters
    ----------
    tokens
        Token count, or counts to sum.
    n_words
        Word count, or counts to sum.

    Returns
    -------
    float
        Tokens per word.
    """
    return _ratio_of_totals(tokens, n_words, "tokens", "n_words")


def chars_per_token(n_chars, tokens) -> float:
    """Return ``Σ chars / Σ tokens``.

    The same formula is characters per token or bytes per token,
    depending on whether ``n_chars`` is a character count or a UTF-8
    byte count.

    Parameters
    ----------
    n_chars
        Character or byte count, or counts to sum.
    tokens
        Token count, or counts to sum.

    Returns
    -------
    float
        Characters or bytes per token.
    """
    return _ratio_of_totals(n_chars, tokens, "n_chars", "tokens")


def tokens_per_char(tokens, n_chars) -> float:
    """Return ``Σ tokens / Σ chars``.

    Parameters
    ----------
    tokens
        Token count, or counts to sum.
    n_chars
        Character count, or counts to sum.

    Returns
    -------
    float
        Tokens per character.
    """
    return _ratio_of_totals(tokens, n_chars, "tokens", "n_chars")


def domain_ratio(tokens) -> float:
    """Refuse a Hebrew/English ratio on one native domain slice.

    Parameters
    ----------
    tokens
        Token counts for one Hebrew domain. Unused except as the
        refused input.

    Returns
    -------
    float
        Never returns.

    Raises
    ------
    ValueError
        Always. Domain slices are not parallel.
    """
    raise ValueError("domain slice is not parallel")


def niqqud_multiplier(tokens_niqqud, tokens_plain) -> float:
    """Return ``Σ tokens_niqqud / Σ tokens_plain``.

    Parameters
    ----------
    tokens_niqqud
        Niqqud token counts, one per paired passage.
    tokens_plain
        Plain encyclopedic token counts, same order.

    Returns
    -------
    float
        Corpus niqqud multiplier. This is not a Hebrew/English ratio.
    """
    return _ratio_of_totals(
        tokens_niqqud,
        tokens_plain,
        "tokens_niqqud",
        "tokens_plain",
    )


def split_word_share(tokens_per_word) -> float:
    """Return the share of words overlapped by two or more tokens.

    Parameters
    ----------
    tokens_per_word
        Overlap count for each word.

    Returns
    -------
    float
        Split words divided by all words.
    """
    counts = _as_counts(tokens_per_word, "tokens_per_word")
    n_split = np.count_nonzero(counts >= SPLIT_WORD_MIN_TOKENS)
    return float(n_split / counts.size)


def rate(count, total) -> float:
    """Return ``count / total``.

    Parameters
    ----------
    count
        Numerator, such as UNK tokens or byte-fallback tokens.
    total
        Denominator. Must be positive.

    Returns
    -------
    float
        The rate.

    Raises
    ------
    ValueError
        ``total`` is not positive, or ``count`` is negative.
    """
    numerator = float(count)
    denominator = float(total)
    if numerator < 0 or denominator <= 0:
        raise ValueError("rate needs a non-negative count and a positive total")
    return numerator / denominator


def verdict_ratio(ci_low, ci_high) -> str:
    """Return the H1 verdict for a ratio interval.

    The boundary is 1.0. The predicted side is entirely above 1.0.

    Parameters
    ----------
    ci_low
        Lower end of the interval.
    ci_high
        Upper end of the interval.

    Returns
    -------
    str
        ``confirmed``, ``unclear``, or ``rejected``.
    """
    confirmed_below = False
    return _verdict(ci_low, ci_high, RATIO_BOUNDARY, confirmed_below)


def verdict_delta(ci_low, ci_high) -> str:
    """Return the H2/H3 verdict for a difference interval.

    The boundary is 0. The predicted side is entirely below 0.

    Parameters
    ----------
    ci_low
        Lower end of the interval.
    ci_high
        Upper end of the interval.

    Returns
    -------
    str
        ``confirmed``, ``unclear``, or ``rejected``.
    """
    confirmed_below = True
    return _verdict(ci_low, ci_high, DELTA_BOUNDARY, confirmed_below)


def _require_text(text, label: str) -> str:
    """Return ``text`` after checking that it is a string.

    Parameters
    ----------
    text
        Candidate sentence.
    label : str
        Name used in the error message.

    Returns
    -------
    str
        The same string.

    Raises
    ------
    ValueError
        ``text`` is not a ``str``.
    """
    if not isinstance(text, str):
        raise ValueError(f"{label} must be a string")
    return text


def _require_ratio_value(value, label: str) -> float:
    """Return ``value`` as a finite float.

    Parameters
    ----------
    value
        Candidate ratio.
    label : str
        Name used in the error message.

    Returns
    -------
    float
        The ratio as a Python float.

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


def normalize_nfd(text: str) -> str:
    """Return the sentence in NFD with edge whitespace removed.

    Internal whitespace stays. The caller may pass raw text or a sentence
    already passed through ``normalize_sentence``.

    Parameters
    ----------
    text : str
        One sentence for the NFD ablation.

    Returns
    -------
    str
        The NFD sentence with edge whitespace stripped.
    """
    sentence = _require_text(text, "text")
    return unicodedata.normalize(NFD_FORM, sentence).strip()


def replace_geresh(text: str) -> str:
    """Return ``text`` with Hebrew geresh and gershayim as ASCII quotes.

    U+05F3 becomes ``'``. U+05F4 becomes ``"``. Other characters stay.
    The caller passes the NFC Hebrew sentence.

    Parameters
    ----------
    text : str
        One already-normalized sentence.

    Returns
    -------
    str
        The sentence with those two characters replaced.
    """
    sentence = _require_text(text, "text")
    return sentence.replace(GERESH, ASCII_APOSTROPHE).replace(
        GERSHAYIM,
        ASCII_QUOTE,
    )


def delta_r(r_ablation, r_base) -> float:
    """Return ablation ``R`` minus the NFC claim ``R``.

    Parameters
    ----------
    r_ablation
        Corpus ratio under the ablation normalizer.
    r_base
        Corpus ratio under the NFC claim path.

    Returns
    -------
    float
        ``r_ablation − r_base``.
    """
    ablation = _require_ratio_value(r_ablation, "r_ablation")
    base = _require_ratio_value(r_base, "r_base")
    return ablation - base
