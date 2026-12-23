"""Metric tests for M1 parallel ratios, bootstrap CIs, and verdicts.

The tests call ``hebtax.metrics`` on in-memory count arrays. They do not
load tokenizers, open FLORES, or use the network.

Tests
-----
test_parallel_ratio_is_corpus_ratio
    he ``[2, 2]``, en ``[1, 3]``: ``R == 1.0``, not the mean of
    ``[2.0, 2/3]``.
test_ci_contains_point_estimate
    The same arrays, ``n_boot=2000``, ``seed=0``: the CI contains ``R``.
test_paired_bootstrap_uses_the_same_ids
    A re-pairing of English counts changes the CI. The broken pair, where
    every sentence has ``R == 1``, collapses to ``(1.0, 1.0)``.
test_zero_english_sum_refused
    ``tokens_en`` all zero raises.
test_win_rate_counts_ties
    left ``[1.0, 2.0, 1.5]``, right ``[1.5, 2.0, 1.0]``: win, tie, and
    loss are each ``1/3``.
test_h1_verdict_boundary
    CI ``[1.0, 1.2]`` is ``unclear``.
test_h1_verdict_above
    CI ``[1.1, 1.3]`` is ``confirmed``.
test_delta_verdict_below_zero
    CI ``[-0.4, -0.1]`` is ``confirmed``.
test_metrics_module_has_no_tokenizer_or_dataset_import
    ``metrics.py`` does not import a tokenizer or a dataset library.
test_delta_ci_is_zero_when_counts_match
    Identical left and right counts, ``n_boot=2000``, ``seed=0``: the
    delta CI is ``(0.0, 0.0)``.
test_invalid_ci_refused
    A NaN end or a reversed interval raises for both verdict functions.
test_win_loss_are_not_swapped
    Left strictly lower on every sentence: win ``1``, tie ``0``, loss
    ``0``.
test_delta_ci_is_left_minus_right
    Left ``R == 1`` and right ``R == 2``: the delta CI is ``(-1, -1)``.
test_bootstrap_ci_matches_locked_percentiles
    Eight paired counts, ``n_boot=2000``, ``seed=0``: the CI equals the
    locked 2.5/97.5 corpus interval.
test_bootstrap_ci_changes_with_seed
    The same eight counts with ``seed=1`` give a different CI.
test_h1_verdict_below
    CI ``[0.5, 0.8]`` is ``rejected``.
test_delta_verdict_covers_zero
    CI ``[-0.1, 0.1]`` is ``unclear``.
test_delta_verdict_above_zero
    CI ``[0.1, 0.4]`` is ``rejected``.
test_sentence_ratios_are_he_over_en
    he ``[2, 2]``, en ``[1, 3]``: ratios ``[2.0, 2/3]``.
test_tokens_per_word_is_tokens_over_words
    ``6`` tokens and ``3`` words: ``2.0``.
test_chars_per_token_is_chars_over_tokens
    ``8`` chars and ``4`` tokens: ``2.0``.
test_rate_is_count_over_total
    ``1`` over ``4``: ``0.25``.
test_language_internal_refuses_length_mismatch
    Token and word arrays of different lengths raise.
test_win_tie_loss_refuses_nan
    A NaN ratio raises.
test_median_iqr_uses_linear_quartiles
    ``[1.0, 2.0, 3.0, 4.0]``: median ``2.5``, IQR ``1.5``.
test_split_word_share_counts_two_or_more
    Overlap counts ``[1, 2, 3, 1]``: share ``0.5``.
test_single_zero_english_count_refused
    One ``tokens_en == 0`` raises.
test_count_length_mismatch_refused
    Hebrew and English count arrays of different lengths raise.
test_delta_ci_uses_corpus_ratios
    Five paired sentences, ``n_boot=2000``, ``seed=0``: the delta CI
    matches the corpus-ratio interval, not a mean of sentence ratios.
"""

CORPUS_TOKENS_HE = [2, 2]
CORPUS_TOKENS_EN = [1, 3]
CORPUS_RATIO = 1.0
SENTENCE_RATIO_FIRST = 2.0
SENTENCE_RATIO_SECOND = 2.0 / 3.0
MEAN_OF_SENTENCE_RATIOS = (
    SENTENCE_RATIO_FIRST + SENTENCE_RATIO_SECOND
) / 2.0
N_BOOT = 2000
SEED = 0
PAIRED_TOKENS_HE = [10, 1, 10, 1]
PAIRED_TOKENS_EN = [1, 10, 1, 10]
BROKEN_TOKENS_EN = [10, 1, 10, 1]
COLLAPSED_CI = (1.0, 1.0)
ZERO_TOKENS_EN = [0, 0]
WIN_TIE_LOSS_LEFT = [1.0, 2.0, 1.5]
WIN_TIE_LOSS_RIGHT = [1.5, 2.0, 1.0]
ONE_THIRD = 1.0 / 3.0
H1_BOUNDARY_CI = (1.0, 1.2)
H1_ABOVE_CI = (1.1, 1.3)
DELTA_BELOW_ZERO_CI = (-0.4, -0.1)
VERDICT_UNCLEAR = "unclear"
VERDICT_CONFIRMED = "confirmed"
DELTA_CI_ZERO = (0.0, 0.0)
METRICS_MODULE_PARTS = ("src", "hebtax", "metrics.py")
FORBIDDEN_IMPORT_MARKERS = (
    "tokenizers",
    "transformers",
    "tiktoken",
    "datasets",
)
CI_LOW_INDEX = 0
CI_HIGH_INDEX = 1
NAN_CI_HIGH = 1.2
REVERSED_CI = (1.2, 0.8)
ALL_WIN_LEFT = [1.0, 1.0]
ALL_WIN_RIGHT = [2.0, 2.0]
ALL_WIN_RATE = 1.0
ZERO_RATE = 0.0
DELTA_LEFT = ([1, 1], [1, 1])
DELTA_RIGHT = ([2, 2], [1, 1])
DELTA_CI_LEFT_MINUS_RIGHT = (-1.0, -1.0)
BOOT_TOKENS_HE = [4, 5, 6, 7, 8, 9, 3, 5]
BOOT_TOKENS_EN = [2, 2, 3, 3, 4, 4, 2, 3]
BOOT_CI_SEED_0 = (1.8421052631578947, 2.2175120772946855)
SEED_OTHER = 1
H1_BELOW_CI = (0.5, 0.8)
DELTA_COVERS_ZERO_CI = (-0.1, 0.1)
DELTA_ABOVE_ZERO_CI = (0.1, 0.4)
VERDICT_REJECTED = "rejected"
SENTENCE_RATIOS_EXPECTED = [2.0, 2.0 / 3.0]
TOKENS_TOTAL = 6
WORDS_TOTAL = 3
TOKENS_PER_WORD_EXPECTED = 2.0
CHARS_TOTAL = 8
TOKENS_FOR_CHARS = 4
CHARS_PER_TOKEN_EXPECTED = 2.0
RATE_COUNT = 1
RATE_TOTAL = 4
RATE_EXPECTED = 0.25
MISMATCH_TOKENS = [1, 2, 3]
MISMATCH_WORDS = [1, 2]
NAN_RATIO = float("nan")
FINITE_RATIO = 1.0
MEDIAN_IQR_VALUES = [1.0, 2.0, 3.0, 4.0]
MEDIAN_IQR_EXPECTED = (2.5, 1.5)
SPLIT_WORD_COUNTS = [1, 2, 3, 1]
SPLIT_WORD_SHARE_EXPECTED = 0.5
SINGLE_ZERO_TOKENS_HE = [1, 2]
SINGLE_ZERO_TOKENS_EN = [0, 3]
LENGTH_MISMATCH_HE = [1, 2, 3]
LENGTH_MISMATCH_EN = [3]
DELTA_CORPUS_LEFT = ([9, 4, 14, 6, 21], [3, 4, 5, 2, 8])
DELTA_CORPUS_RIGHT = ([12, 5, 13, 9, 30], [4, 4, 6, 2, 9])
DELTA_CORPUS_CI = (-0.7862039170506911, 0.3114035087719298)


def test_parallel_ratio_is_corpus_ratio() -> None:
    from hebtax.metrics import parallel_ratio

    ratio = parallel_ratio(CORPUS_TOKENS_HE, CORPUS_TOKENS_EN)
    assert ratio == CORPUS_RATIO
    assert ratio != MEAN_OF_SENTENCE_RATIOS


def test_ci_contains_point_estimate() -> None:
    from hebtax.metrics import bootstrap_ratio_ci
    from hebtax.metrics import parallel_ratio

    ratio = parallel_ratio(CORPUS_TOKENS_HE, CORPUS_TOKENS_EN)
    ci_low, ci_high = bootstrap_ratio_ci(
        CORPUS_TOKENS_HE,
        CORPUS_TOKENS_EN,
        N_BOOT,
        SEED,
    )
    assert ci_low <= ratio <= ci_high


def test_paired_bootstrap_uses_the_same_ids() -> None:
    from hebtax.metrics import bootstrap_ratio_ci

    paired_ci = bootstrap_ratio_ci(
        PAIRED_TOKENS_HE,
        PAIRED_TOKENS_EN,
        N_BOOT,
        SEED,
    )
    broken_ci = bootstrap_ratio_ci(
        PAIRED_TOKENS_HE,
        BROKEN_TOKENS_EN,
        N_BOOT,
        SEED,
    )
    assert paired_ci != broken_ci
    assert broken_ci[CI_LOW_INDEX] == COLLAPSED_CI[CI_LOW_INDEX]
    assert broken_ci[CI_HIGH_INDEX] == COLLAPSED_CI[CI_HIGH_INDEX]


def test_zero_english_sum_refused() -> None:
    import pytest

    from hebtax.metrics import parallel_ratio

    with pytest.raises(ValueError):
        parallel_ratio(CORPUS_TOKENS_HE, ZERO_TOKENS_EN)


def test_win_rate_counts_ties() -> None:
    from hebtax.metrics import win_tie_loss

    win_rate, tie_rate, loss_rate = win_tie_loss(
        WIN_TIE_LOSS_LEFT,
        WIN_TIE_LOSS_RIGHT,
    )
    assert win_rate == ONE_THIRD
    assert tie_rate == ONE_THIRD
    assert loss_rate == ONE_THIRD


def test_h1_verdict_boundary() -> None:
    from hebtax.metrics import verdict_ratio

    verdict = verdict_ratio(
        H1_BOUNDARY_CI[CI_LOW_INDEX],
        H1_BOUNDARY_CI[CI_HIGH_INDEX],
    )
    assert verdict == VERDICT_UNCLEAR


def test_h1_verdict_above() -> None:
    from hebtax.metrics import verdict_ratio

    verdict = verdict_ratio(
        H1_ABOVE_CI[CI_LOW_INDEX],
        H1_ABOVE_CI[CI_HIGH_INDEX],
    )
    assert verdict == VERDICT_CONFIRMED


def test_delta_verdict_below_zero() -> None:
    from hebtax.metrics import verdict_delta

    verdict = verdict_delta(
        DELTA_BELOW_ZERO_CI[CI_LOW_INDEX],
        DELTA_BELOW_ZERO_CI[CI_HIGH_INDEX],
    )
    assert verdict == VERDICT_CONFIRMED


def test_metrics_module_has_no_tokenizer_or_dataset_import() -> None:
    from pathlib import Path

    metrics_path = Path(__file__).resolve().parent.parent.joinpath(
        *METRICS_MODULE_PARTS
    )
    assert metrics_path.is_file()
    source = metrics_path.read_text(encoding="utf-8")
    import_lines = []
    for line in source.splitlines():
        stripped = line.strip()
        if stripped.startswith("import ") or stripped.startswith("from "):
            import_lines.append(stripped)
    import_text = "\n".join(import_lines)
    for marker in FORBIDDEN_IMPORT_MARKERS:
        assert marker not in import_text


def test_delta_ci_is_zero_when_counts_match() -> None:
    from hebtax.metrics import bootstrap_delta_ci

    left = (PAIRED_TOKENS_HE, PAIRED_TOKENS_EN)
    right = (PAIRED_TOKENS_HE, PAIRED_TOKENS_EN)
    delta_ci = bootstrap_delta_ci(left, right, N_BOOT, SEED)
    assert delta_ci[CI_LOW_INDEX] == DELTA_CI_ZERO[CI_LOW_INDEX]
    assert delta_ci[CI_HIGH_INDEX] == DELTA_CI_ZERO[CI_HIGH_INDEX]


def test_invalid_ci_refused() -> None:
    import pytest

    from hebtax.metrics import verdict_delta
    from hebtax.metrics import verdict_ratio

    nan_low = float("nan")
    with pytest.raises(ValueError):
        verdict_ratio(nan_low, NAN_CI_HIGH)
    with pytest.raises(ValueError):
        verdict_delta(nan_low, DELTA_BELOW_ZERO_CI[CI_HIGH_INDEX])
    with pytest.raises(ValueError):
        verdict_ratio(
            REVERSED_CI[CI_LOW_INDEX],
            REVERSED_CI[CI_HIGH_INDEX],
        )
    with pytest.raises(ValueError):
        verdict_delta(
            REVERSED_CI[CI_LOW_INDEX],
            REVERSED_CI[CI_HIGH_INDEX],
        )


def test_win_loss_are_not_swapped() -> None:
    from hebtax.metrics import win_tie_loss

    win_rate, tie_rate, loss_rate = win_tie_loss(
        ALL_WIN_LEFT,
        ALL_WIN_RIGHT,
    )
    assert win_rate == ALL_WIN_RATE
    assert tie_rate == ZERO_RATE
    assert loss_rate == ZERO_RATE


def test_delta_ci_is_left_minus_right() -> None:
    from hebtax.metrics import bootstrap_delta_ci

    delta_ci = bootstrap_delta_ci(DELTA_LEFT, DELTA_RIGHT, N_BOOT, SEED)
    assert delta_ci[CI_LOW_INDEX] == DELTA_CI_LEFT_MINUS_RIGHT[CI_LOW_INDEX]
    assert delta_ci[CI_HIGH_INDEX] == DELTA_CI_LEFT_MINUS_RIGHT[CI_HIGH_INDEX]


def test_bootstrap_ci_matches_locked_percentiles() -> None:
    import pytest

    from hebtax.metrics import bootstrap_ratio_ci

    ci_low, ci_high = bootstrap_ratio_ci(
        BOOT_TOKENS_HE,
        BOOT_TOKENS_EN,
        N_BOOT,
        SEED,
    )
    assert ci_low == pytest.approx(BOOT_CI_SEED_0[CI_LOW_INDEX])
    assert ci_high == pytest.approx(BOOT_CI_SEED_0[CI_HIGH_INDEX])


def test_bootstrap_ci_changes_with_seed() -> None:
    from hebtax.metrics import bootstrap_ratio_ci

    ci_seed_0 = bootstrap_ratio_ci(
        BOOT_TOKENS_HE,
        BOOT_TOKENS_EN,
        N_BOOT,
        SEED,
    )
    ci_seed_1 = bootstrap_ratio_ci(
        BOOT_TOKENS_HE,
        BOOT_TOKENS_EN,
        N_BOOT,
        SEED_OTHER,
    )
    assert ci_seed_0 != ci_seed_1


def test_h1_verdict_below() -> None:
    from hebtax.metrics import verdict_ratio

    verdict = verdict_ratio(
        H1_BELOW_CI[CI_LOW_INDEX],
        H1_BELOW_CI[CI_HIGH_INDEX],
    )
    assert verdict == VERDICT_REJECTED


def test_delta_verdict_covers_zero() -> None:
    from hebtax.metrics import verdict_delta

    verdict = verdict_delta(
        DELTA_COVERS_ZERO_CI[CI_LOW_INDEX],
        DELTA_COVERS_ZERO_CI[CI_HIGH_INDEX],
    )
    assert verdict == VERDICT_UNCLEAR


def test_delta_verdict_above_zero() -> None:
    from hebtax.metrics import verdict_delta

    verdict = verdict_delta(
        DELTA_ABOVE_ZERO_CI[CI_LOW_INDEX],
        DELTA_ABOVE_ZERO_CI[CI_HIGH_INDEX],
    )
    assert verdict == VERDICT_REJECTED


def test_sentence_ratios_are_he_over_en() -> None:
    from hebtax.metrics import sentence_ratios

    ratios = sentence_ratios(CORPUS_TOKENS_HE, CORPUS_TOKENS_EN)
    ratio_index_0 = 0
    ratio_index_1 = 1
    assert ratios[ratio_index_0] == SENTENCE_RATIOS_EXPECTED[ratio_index_0]
    assert ratios[ratio_index_1] == SENTENCE_RATIOS_EXPECTED[ratio_index_1]


def test_tokens_per_word_is_tokens_over_words() -> None:
    from hebtax.metrics import tokens_per_word

    assert tokens_per_word(TOKENS_TOTAL, WORDS_TOTAL) == TOKENS_PER_WORD_EXPECTED


def test_chars_per_token_is_chars_over_tokens() -> None:
    from hebtax.metrics import chars_per_token

    actual = chars_per_token(CHARS_TOTAL, TOKENS_FOR_CHARS)
    assert actual == CHARS_PER_TOKEN_EXPECTED


def test_rate_is_count_over_total() -> None:
    from hebtax.metrics import rate

    assert rate(RATE_COUNT, RATE_TOTAL) == RATE_EXPECTED


def test_language_internal_refuses_length_mismatch() -> None:
    import pytest

    from hebtax.metrics import chars_per_token
    from hebtax.metrics import tokens_per_word

    with pytest.raises(ValueError):
        tokens_per_word(MISMATCH_TOKENS, MISMATCH_WORDS)
    with pytest.raises(ValueError):
        chars_per_token(MISMATCH_TOKENS, MISMATCH_WORDS)


def test_win_tie_loss_refuses_nan() -> None:
    import pytest

    from hebtax.metrics import win_tie_loss

    with pytest.raises(ValueError):
        win_tie_loss(
            [FINITE_RATIO, NAN_RATIO],
            [FINITE_RATIO, FINITE_RATIO],
        )


def test_median_iqr_uses_linear_quartiles() -> None:
    from hebtax.metrics import median_iqr

    median, iqr = median_iqr(MEDIAN_IQR_VALUES)
    assert median == MEDIAN_IQR_EXPECTED[CI_LOW_INDEX]
    assert iqr == MEDIAN_IQR_EXPECTED[CI_HIGH_INDEX]


def test_split_word_share_counts_two_or_more() -> None:
    from hebtax.metrics import split_word_share

    assert split_word_share(SPLIT_WORD_COUNTS) == SPLIT_WORD_SHARE_EXPECTED


def test_single_zero_english_count_refused() -> None:
    import pytest

    from hebtax.metrics import parallel_ratio

    with pytest.raises(ValueError):
        parallel_ratio(SINGLE_ZERO_TOKENS_HE, SINGLE_ZERO_TOKENS_EN)


def test_count_length_mismatch_refused() -> None:
    import pytest

    from hebtax.metrics import parallel_ratio

    with pytest.raises(ValueError):
        parallel_ratio(LENGTH_MISMATCH_HE, LENGTH_MISMATCH_EN)


def test_delta_ci_uses_corpus_ratios() -> None:
    import pytest

    from hebtax.metrics import bootstrap_delta_ci

    delta_ci = bootstrap_delta_ci(
        DELTA_CORPUS_LEFT,
        DELTA_CORPUS_RIGHT,
        N_BOOT,
        SEED,
    )
    assert delta_ci == pytest.approx(DELTA_CORPUS_CI)
