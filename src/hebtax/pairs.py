"""Vocab-string diff for a base tokenizer and its adapted pair.

Exports
-------
token_has_hebrew_letter
    Whether a vocab string contains a Hebrew letter.
token_has_niqqud
    Whether a vocab string contains niqqud or a character in that range.
token_surface
    Text a vocab string stands for, after GPT-2 byte-level decoding.
VocabDiff
    Counts of added and removed strings.
diff_vocab
    Build a ``VocabDiff`` from two string sets.
vocabs_match
    Whether two vocabs are identical, special tokens included.
regular_vocab_match
    Whether the non-special strings match and the probes match.
"""

from dataclasses import dataclass

HEBREW_LETTER_START = 0x05D0
HEBREW_LETTER_END = 0x05EA
NIQQUD_START = 0x0591
NIQQUD_END = 0x05C7
BYTE_COUNT = 256
FIRST_EXTRA_CODE = 256


def _byte_decoder() -> dict[int, int]:
    """Return the GPT-2 map from a vocab character to the byte it stands for.

    Returns
    -------
    dict[int, int]
        Unicode code point to byte value. Printable bytes map to themselves.
    """
    printable = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    seen = set(printable)
    codes = list(printable)
    byte_values = list(printable)
    next_code = FIRST_EXTRA_CODE
    for byte in range(BYTE_COUNT):
        if byte in seen:
            continue
        byte_values.append(byte)
        codes.append(next_code)
        next_code += 1
    return dict(zip(codes, byte_values))


_BYTE_DECODER = _byte_decoder()
_BYTE_ENCODER = {byte: chr(code) for code, byte in _BYTE_DECODER.items()}


def token_surface(token: str) -> str:
    """Return the text a vocab string stands for.

    A piece whose every character is in the GPT-2 byte map is decoded as
    UTF-8. SentencePiece pieces and special tokens contain other characters
    and are returned unchanged. An incomplete UTF-8 sequence becomes the
    Unicode replacement character.

    Parameters
    ----------
    token : str
        One vocab string, raw from ``get_vocab``.

    Returns
    -------
    str
        The decoded piece, or ``token`` when it is not byte-level.
    """
    try:
        raw = bytes(_BYTE_DECODER[ord(char)] for char in token)
    except KeyError:
        return token
    return raw.decode("utf-8", errors="replace")


def _has_codepoint(token: str, start: int, end: int) -> bool:
    """Return whether any character of ``token`` is inside an inclusive range.

    Parameters
    ----------
    token : str
        Vocab string to scan.
    start : int
        First code point in the range.
    end : int
        Last code point in the range.

    Returns
    -------
    bool
        True when at least one character is inside the range.
    """
    return any(start <= ord(char) <= end for char in token)


def token_has_hebrew_letter(token: str) -> bool:
    """Return whether ``token`` contains a Hebrew letter.

    Hebrew letters are the inclusive range U+05D0–U+05EA. Niqqud and
    presentation forms are outside that range.

    Parameters
    ----------
    token : str
        One vocab string.

    Returns
    -------
    bool
        True when any character is a Hebrew letter.
    """
    return _has_codepoint(token, HEBREW_LETTER_START, HEBREW_LETTER_END)


def token_has_niqqud(token: str) -> bool:
    """Return whether ``token`` contains a character in U+0591–U+05C7.

    That range is the spec's niqqud field. It also includes maqaf, paseq,
    and sof pasuq. Geresh (U+05F3) and gershayim (U+05F4) are outside it.

    Parameters
    ----------
    token : str
        One vocab string.

    Returns
    -------
    bool
        True when any character is in that range.
    """
    return _has_codepoint(token, NIQQUD_START, NIQQUD_END)


@dataclass(frozen=True)
class VocabDiff:
    """Counts of vocab strings that differ between a base and an adapted set.

    A string with both a Hebrew letter and niqqud increments both added
    counts. Control strings are counted on their own and are not scanned.
    Removed strings are counted and not scanned.

    Attributes
    ----------
    added : int
        Non-control strings present in the adapted set and absent from the base.
    removed : int
        Non-control strings present in the base set and absent from the adapted set.
    added_hebrew_letter : int
        Added non-control strings that contain a Hebrew letter.
    added_niqqud : int
        Added non-control strings that contain a character in the niqqud range.
    added_control : int
        Control strings present in the adapted set and absent from the base.
    removed_control : int
        Control strings present in the base set and absent from the adapted set.

    Methods
    -------
    is_string_set_equal()
        True when no regular or control string was added or removed.
    """

    added: int
    removed: int
    added_hebrew_letter: int
    added_niqqud: int
    added_control: int
    removed_control: int

    def is_string_set_equal(self) -> bool:
        """Return whether the two string sets are the same.

        Control strings count. A control-only difference is not equal.

        Returns
        -------
        bool
            True when the regular and control counts are all zero.
        """
        return (
            self.added == 0
            and self.removed == 0
            and self.added_control == 0
            and self.removed_control == 0
        )


def diff_vocab(
    base: set[str],
    adapted: set[str],
    control: set[str] | None = None,
) -> VocabDiff:
    """Count strings added to or removed from a base vocabulary.

    Parameters
    ----------
    base : set[str]
        Vocab strings of the base tokenizer.
    adapted : set[str]
        Vocab strings of the adapted tokenizer.
    control : set[str] or None
        Strings registered as added tokens. They are left out of ``added``,
        ``removed``, and the letter counts. None means no control strings.

    Returns
    -------
    VocabDiff
        Regular counts, control counts, and letter counts on the regular
        added strings. Letter counts use ``token_surface``.
    """
    control_tokens = control if control is not None else set()
    added_all = adapted - base
    removed_all = base - adapted
    added_control_tokens = added_all & control_tokens
    removed_control_tokens = removed_all & control_tokens
    added = added_all - control_tokens
    removed = removed_all - control_tokens
    hebrew = 0
    niqqud = 0
    for token in added:
        surface = token_surface(token)
        hebrew += token_has_hebrew_letter(surface)
        niqqud += token_has_niqqud(surface)
    return VocabDiff(
        added=len(added),
        removed=len(removed),
        added_hebrew_letter=hebrew,
        added_niqqud=niqqud,
        added_control=len(added_control_tokens),
        removed_control=len(removed_control_tokens),
    )


def regular_vocab_match(diff: VocabDiff, probe_encodes_equal: bool) -> bool:
    """Return whether the non-control vocab strings match.

    Parameters
    ----------
    diff : VocabDiff
        Result of ``diff_vocab``.
    probe_encodes_equal : bool
        True when the two tokenizers encode every probe the same way.

    Returns
    -------
    bool
        True when no regular string was added or removed and the probes match.
    """
    return diff.added == 0 and diff.removed == 0 and probe_encodes_equal


def vocabs_match(diff: VocabDiff, probe_encodes_equal: bool) -> bool:
    """Return whether two vocabs are strictly identical.

    Strict identical counts control strings. Same strings with different
    encodes are not identical.

    Parameters
    ----------
    diff : VocabDiff
        Result of ``diff_vocab``.
    probe_encodes_equal : bool
        True when the two tokenizers encode every probe the same way.

    Returns
    -------
    bool
        True only when nothing was added or removed and the probes match.
    """
    return diff.is_string_set_equal() and probe_encodes_equal
