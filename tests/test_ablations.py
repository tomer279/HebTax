"""Ablation tests for NFD normalization, geresh replacement, and delta R.

The tests call ``hebtax.metrics`` on in-memory strings and floats. They do
not load tokenizers, open FLORES, or use the network.

Tests
-----
test_nfd_decomposes_and_strips
    ``"  é  "`` with composed ``é`` becomes ``"e\\u0301"``.
test_geresh_and_gershayim_become_ascii
    ``ג׳ון`` and ``צה״ל`` become ``ג'ון`` and ``צה"ל``.
test_geresh_leaves_ascii_alone
    A string with only ASCII quotes is unchanged.
test_delta_r_is_ablation_minus_base
    ``delta_r(1.5, 1.7)`` is ``-0.2``.
"""

NFD_PADDED_COMPOSED = "  \u00e9  "
NFD_STRIPPED_DECOMPOSED = "e\u0301"
GERESH_WORD = "\u05d2\u05f3\u05d5\u05df"
GERESH_WORD_ASCII = "\u05d2'\u05d5\u05df"
GERSHAYIM_WORD = "\u05e6\u05d4\u05f4\u05dc"
GERSHAYIM_WORD_ASCII = '\u05e6\u05d4"\u05dc'
ASCII_QUOTES = 'don\'t "quote"'
DELTA_R_ABLATION = 1.5
DELTA_R_BASE = 1.7
DELTA_R_EXPECTED = -0.2


def test_nfd_decomposes_and_strips() -> None:
    from hebtax.metrics import normalize_nfd

    assert normalize_nfd(NFD_PADDED_COMPOSED) == NFD_STRIPPED_DECOMPOSED


def test_geresh_and_gershayim_become_ascii() -> None:
    from hebtax.metrics import replace_geresh

    assert replace_geresh(GERESH_WORD) == GERESH_WORD_ASCII
    assert replace_geresh(GERSHAYIM_WORD) == GERSHAYIM_WORD_ASCII


def test_geresh_leaves_ascii_alone() -> None:
    from hebtax.metrics import replace_geresh

    assert replace_geresh(ASCII_QUOTES) == ASCII_QUOTES


def test_delta_r_is_ablation_minus_base() -> None:
    import pytest

    from hebtax.metrics import delta_r

    delta = delta_r(DELTA_R_ABLATION, DELTA_R_BASE)
    assert delta == pytest.approx(DELTA_R_EXPECTED)
