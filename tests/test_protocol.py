"""Protocol tests for the M0 measurement contract.

The tests call ``hebtax.protocol`` in memory. They do not read configs,
load tokenizers, or use the network. ``test_protocol_md_states_contract``
reads ``docs/PROTOCOL.md``.

Tests
-----
test_nfc_composes
    A decomposed Latin letter plus acute becomes the composed character.
test_nfc_keeps_compatibility_ligature
    The fi ligature stays one character. NFKC would split it.
test_strip_edges_keep_internal
    Edge whitespace is removed and repeated internal spaces stay.
test_normalize_keeps_punctuation
    Commas and exclamation marks stay in the normalized sentence.
test_constants
    The form is NFC, special tokens are off, and the splits are
    ``devtest`` and ``dev``.
test_split_words_strips_punctuation
    Commas and exclamation marks are removed before the whitespace split.
test_split_words_deletes_apostrophe_and_geresh
    An ASCII apostrophe and Hebrew geresh are deleted, so the letters stay
    one word.
test_split_words_keeps_niqqud
    Niqqud stays inside the word.
test_hebrew_prefix_is_one_word
    A prefixed Hebrew token with a trailing period is one word.
test_round_trip_ignores_edge_space
    Edge space on the decoded string still matches the normalized sentence.
test_round_trip_rejects_dropped_char
    A decoded string that dropped a character does not match.
test_round_trip_rejects_internal_space
    An inserted internal space does not match.
test_round_trip_composes_decoded
    A decomposed decode matches the composed normalized sentence.
test_protocol_md_states_contract
    ``PROTOCOL.md`` has the six contract headings and the ``dont`` / ``גון``
    examples.
"""

NFC_DECOMPOSED = "e\u0301"
NFC_COMPOSED = "\u00e9"
EDGE_SPACED = "  a  b  "
EDGE_STRIPPED = "a  b"
PUNCTUATED_SENTENCE = "hello, world!"
PUNCTUATED_WORDS = ["hello", "world"]
HEBREW_PREFIX_SENTENCE = "והילד."
HEBREW_PREFIX_WORDS = ["והילד"]
ROUND_TRIP_NORMALIZED = "x"
ROUND_TRIP_EDGE_DECODED = " x "
ROUND_TRIP_DROPPED_NORMALIZED = "xy"
ROUND_TRIP_DROPPED_DECODED = "x"
NORMALIZE_FORM = "NFC"
CLAIM_SPLIT = "devtest"
DEV_SPLIT = "dev"
ADD_SPECIAL_TOKENS = False
LIGATURE_FI = "\ufb01"
PUNCTUATION_KEPT = "a, b!"
GLUED_HEBREW = "\u05d2\u05d5\u05df"
APOSTROPHE_SENTENCE = "don't \u05d2'\u05d5\u05df \u05d2\u05f3\u05d5\u05df"
APOSTROPHE_WORDS = ["dont", GLUED_HEBREW, GLUED_HEBREW]
NIQQUD_WORD = "\u05e9\u05b8\u05c1\u05dc\u05d5\u05b9\u05dd"
INTERNAL_SPACE_NORMALIZED = "ab"
INTERNAL_SPACE_DECODED = "a b"
PROTOCOL_DOC_PARTS = ("docs", "PROTOCOL.md")
PROTOCOL_HEADINGS = (
    "## Encode",
    "## Round trip",
    "## Word",
    "## Bytes",
    "## Splits",
    "## Alignment",
)
CONTRACT_EXAMPLE_DONT = "dont"


def test_nfc_composes() -> None:
    from hebtax.protocol import normalize_sentence

    assert normalize_sentence(NFC_DECOMPOSED) == NFC_COMPOSED


def test_nfc_keeps_compatibility_ligature() -> None:
    from hebtax.protocol import normalize_sentence

    assert normalize_sentence(LIGATURE_FI) == LIGATURE_FI


def test_strip_edges_keep_internal() -> None:
    from hebtax.protocol import normalize_sentence

    assert normalize_sentence(EDGE_SPACED) == EDGE_STRIPPED


def test_normalize_keeps_punctuation() -> None:
    from hebtax.protocol import normalize_sentence

    assert normalize_sentence(PUNCTUATION_KEPT) == PUNCTUATION_KEPT


def test_constants() -> None:
    from hebtax import protocol

    assert protocol.NORMALIZE_FORM == NORMALIZE_FORM
    assert protocol.ADD_SPECIAL_TOKENS is ADD_SPECIAL_TOKENS
    assert protocol.CLAIM_SPLIT == CLAIM_SPLIT
    assert protocol.DEV_SPLIT == DEV_SPLIT


def test_split_words_strips_punctuation() -> None:
    from hebtax.protocol import split_words

    assert split_words(PUNCTUATED_SENTENCE) == PUNCTUATED_WORDS


def test_split_words_deletes_apostrophe_and_geresh() -> None:
    from hebtax.protocol import split_words

    assert split_words(APOSTROPHE_SENTENCE) == APOSTROPHE_WORDS


def test_split_words_keeps_niqqud() -> None:
    from hebtax.protocol import split_words

    assert split_words(NIQQUD_WORD) == [NIQQUD_WORD]


def test_hebrew_prefix_is_one_word() -> None:
    from hebtax.protocol import split_words

    assert split_words(HEBREW_PREFIX_SENTENCE) == HEBREW_PREFIX_WORDS


def test_round_trip_ignores_edge_space() -> None:
    from hebtax.protocol import round_trip_matches

    assert round_trip_matches(ROUND_TRIP_NORMALIZED, ROUND_TRIP_EDGE_DECODED)


def test_round_trip_rejects_dropped_char() -> None:
    from hebtax.protocol import round_trip_matches

    assert not round_trip_matches(
        ROUND_TRIP_DROPPED_NORMALIZED,
        ROUND_TRIP_DROPPED_DECODED,
    )


def test_round_trip_rejects_internal_space() -> None:
    from hebtax.protocol import round_trip_matches

    assert not round_trip_matches(
        INTERNAL_SPACE_NORMALIZED,
        INTERNAL_SPACE_DECODED,
    )


def test_round_trip_composes_decoded() -> None:
    from hebtax.protocol import round_trip_matches

    assert round_trip_matches(NFC_COMPOSED, NFC_DECOMPOSED)


def test_protocol_md_states_contract() -> None:
    from pathlib import Path

    path = Path(__file__).resolve().parent.parent.joinpath(*PROTOCOL_DOC_PARTS)
    text = path.read_text(encoding="utf-8")
    for heading in PROTOCOL_HEADINGS:
        assert heading in text
    assert CONTRACT_EXAMPLE_DONT in text
    assert GLUED_HEBREW in text
