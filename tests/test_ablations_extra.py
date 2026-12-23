"""Extra WP1.3 tests for behavior that test_ablations.py leaves open.

Tests
-----
test_nfd_is_canonical_and_keeps_inner_space
    NFD, not NFKD. Repeated internal spaces stay.
test_nfd_equals_nfc_for_hebrew
    Pointed and presentation-form Hebrew has the same NFC and NFD string.
test_geresh_replaces_every_mark_and_nothing_else
    Every geresh and gershayim changes. Other characters and edges stay.
test_delta_r_keeps_small_differences
    A change in the fourth decimal is not rounded away.
test_delta_r_refuses_bad_ratio
    NaN, infinity, bools, strings, and None raise.
test_text_helpers_refuse_non_strings
    None, bytes, and numbers raise.
"""

import pytest

LIGATURE_AND_SPACES = "\ufb01  \u00e9"
LIGATURE_AND_SPACES_NFD = "\ufb01  e\u0301"
POINTED_HEBREW = "\u05e9\u05b8\u05c1\u05dc\u05d5\u05b9\u05dd \ufb2a"
MIXED_MARKS = " \u05d2\u05f3\u05f3\u05be\u05f4\u05d0\u05f4 \u2019\u201d \ufb01 "
MIXED_MARKS_ASCII = " \u05d2''\u05be\"\u05d0\" \u2019\u201d \ufb01 "


def test_nfd_is_canonical_and_keeps_inner_space() -> None:
    from hebtax.metrics import normalize_nfd

    assert normalize_nfd(LIGATURE_AND_SPACES) == LIGATURE_AND_SPACES_NFD


def test_nfd_equals_nfc_for_hebrew() -> None:
    from hebtax.metrics import normalize_nfd
    from hebtax.protocol import normalize_sentence

    assert normalize_nfd(POINTED_HEBREW) == normalize_sentence(POINTED_HEBREW)


def test_geresh_replaces_every_mark_and_nothing_else() -> None:
    from hebtax.metrics import replace_geresh

    assert replace_geresh(MIXED_MARKS) == MIXED_MARKS_ASCII


def test_delta_r_keeps_small_differences() -> None:
    from hebtax.metrics import delta_r

    assert delta_r(1.50012, 1.5) == pytest.approx(0.00012)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), True, "1.5", None])
def test_delta_r_refuses_bad_ratio(bad) -> None:
    from hebtax.metrics import delta_r

    with pytest.raises(ValueError):
        delta_r(bad, 1.0)
    with pytest.raises(ValueError):
        delta_r(1.0, bad)


@pytest.mark.parametrize("bad", [None, b"x", 1])
def test_text_helpers_refuse_non_strings(bad) -> None:
    from hebtax.metrics import normalize_nfd, replace_geresh

    with pytest.raises(ValueError):
        normalize_nfd(bad)
    with pytest.raises(ValueError):
        replace_geresh(bad)
