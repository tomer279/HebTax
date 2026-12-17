"""Pair-check tests for M0.

Logic tests build string sets in memory. They do not load tokenizers and
they do not use the network. Registry tests read the committed YAML only.

Tests
-----
test_added_hebrew_letter_counted
    One added Hebrew word counts as added, as a Hebrew letter, and not as
    niqqud.
test_niqqud_is_not_a_hebrew_letter
    A token that is only U+05B7 counts as niqqud and not as a Hebrew letter.
test_removed_token_blocks_match
    A string present only on the base side makes ``vocabs_match`` false when
    the probe encodes are equal.
test_same_strings_different_probes
    Equal string sets with unequal probe encodes make ``vocabs_match`` false.
test_identical
    Equal string sets and equal probe encodes make ``vocabs_match`` true.
test_byte_level_hebrew_is_counted
    A GPT-2 byte-level piece for shin counts as a Hebrew letter.
test_special_only_difference_matches_regular
    A special-only addition makes the regular match true and the strict
    match false.
test_regular_addition_blocks_both_matches
    A non-special addition makes both matches false.
test_registry_vocab_sizes_filled
    Every registry ``vocab_size`` is a positive int.
test_pair_check_covers_registry
    ``pair_check.yaml`` has one record per non-null ``pair_with``, and the
    ids match the registry.
"""

SHARED_TOKEN = "a"
BASE_ONLY_TOKEN = "b"
HEBREW_WORD = "שלום"
HEBREW_SHIN = "ש"
SPECIAL_TOKEN = "<think>"
HEBREW_POINT_PATAH = "\u05b7"
ONE_TOKEN = 1
NO_TOKENS = 0
MIN_VOCAB_SIZE = 1
PROBES_EQUAL = True
PROBES_DIFFER = False
PAIRS_KEY = "pairs"
PAIR_ID_KEY = "id"
PAIR_WITH_KEY = "pair_with"
VOCAB_SIZE_KEY = "vocab_size"


def test_added_hebrew_letter_counted() -> None:
    from hebtax.pairs import diff_vocab

    diff = diff_vocab(
        {SHARED_TOKEN},
        {SHARED_TOKEN, HEBREW_WORD},
    )
    assert diff.added == ONE_TOKEN
    assert diff.added_hebrew_letter == ONE_TOKEN
    assert diff.added_niqqud == NO_TOKENS


def test_niqqud_is_not_a_hebrew_letter() -> None:
    from hebtax.pairs import diff_vocab

    diff = diff_vocab(
        {SHARED_TOKEN},
        {SHARED_TOKEN, HEBREW_POINT_PATAH},
    )
    assert diff.added == ONE_TOKEN
    assert diff.added_hebrew_letter == NO_TOKENS
    assert diff.added_niqqud == ONE_TOKEN


def test_removed_token_blocks_match() -> None:
    from hebtax.pairs import diff_vocab, vocabs_match

    diff = diff_vocab(
        {SHARED_TOKEN, BASE_ONLY_TOKEN},
        {SHARED_TOKEN},
    )
    assert vocabs_match(diff, PROBES_EQUAL) is False


def test_same_strings_different_probes() -> None:
    from hebtax.pairs import diff_vocab, vocabs_match

    diff = diff_vocab({SHARED_TOKEN}, {SHARED_TOKEN})
    assert vocabs_match(diff, PROBES_DIFFER) is False


def test_identical() -> None:
    from hebtax.pairs import diff_vocab, vocabs_match

    diff = diff_vocab({SHARED_TOKEN}, {SHARED_TOKEN})
    assert vocabs_match(diff, PROBES_EQUAL) is True


def test_byte_level_hebrew_is_counted() -> None:
    from hebtax.pairs import _BYTE_ENCODER, diff_vocab, token_has_hebrew_letter

    piece = "".join(
        _BYTE_ENCODER[byte] for byte in HEBREW_SHIN.encode("utf-8")
    )
    assert piece != HEBREW_SHIN
    assert token_has_hebrew_letter(piece) is False
    diff = diff_vocab(set(), {piece})
    assert diff.added == ONE_TOKEN
    assert diff.added_hebrew_letter == ONE_TOKEN
    assert diff.added_niqqud == NO_TOKENS


def test_special_only_difference_matches_regular() -> None:
    from hebtax.pairs import diff_vocab, regular_vocab_match, vocabs_match

    diff = diff_vocab(
        {SHARED_TOKEN},
        {SHARED_TOKEN, SPECIAL_TOKEN},
        {SPECIAL_TOKEN},
    )
    assert diff.added == NO_TOKENS
    assert diff.added_control == ONE_TOKEN
    assert regular_vocab_match(diff, PROBES_EQUAL) is True
    assert vocabs_match(diff, PROBES_EQUAL) is False


def test_regular_addition_blocks_both_matches() -> None:
    from hebtax.pairs import diff_vocab, regular_vocab_match, vocabs_match

    diff = diff_vocab(
        {SHARED_TOKEN},
        {SHARED_TOKEN, HEBREW_WORD},
        {SPECIAL_TOKEN},
    )
    assert regular_vocab_match(diff, PROBES_EQUAL) is False
    assert vocabs_match(diff, PROBES_EQUAL) is False


def test_registry_vocab_sizes_filled() -> None:
    from test_tokenizer_registry import load_registry

    rows = load_registry()
    for row in rows:
        size = row[VOCAB_SIZE_KEY]
        assert isinstance(size, int) and not isinstance(size, bool), row["id"]
        assert size >= MIN_VOCAB_SIZE, row["id"]


def test_pair_check_covers_registry() -> None:
    import yaml
    from pathlib import Path

    from test_tokenizer_registry import load_registry

    rows = load_registry()
    expected = {
        row[PAIR_ID_KEY]: row[PAIR_WITH_KEY]
        for row in rows
        if row[PAIR_WITH_KEY] is not None
    }
    tests_dir = Path(__file__).resolve().parent
    path = tests_dir.parent / "configs" / "pair_check.yaml"
    if not path.is_file():
        raise AssertionError(f"missing pair check: {path}")
    document = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(document, dict):
        raise AssertionError("pair check document must be a mapping")
    records = document.get(PAIRS_KEY)
    if not isinstance(records, list):
        raise AssertionError("pairs must be a list")
    found = {}
    for record in records:
        if not isinstance(record, dict):
            raise AssertionError("pair record must be a mapping")
        if PAIR_ID_KEY not in record or PAIR_WITH_KEY not in record:
            raise AssertionError("pair record must include id and pair_with")
        pair_id = record[PAIR_ID_KEY]
        if pair_id in found:
            raise AssertionError(f"duplicate pair id: {pair_id}")
        found[pair_id] = record[PAIR_WITH_KEY]
    assert found == expected
