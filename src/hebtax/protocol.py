"""Measurement contract for sentence normalization and word splits.

Exports
-------
NORMALIZE_FORM
    Unicode form applied before encoding. ``NFC``.
ADD_SPECIAL_TOKENS
    Encode flag. ``False`` keeps BOS and EOS out of the count.
CLAIM_SPLIT
    Split used for the claim table. ``devtest``.
DEV_SPLIT
    Split used for development and smoke runs. ``dev``.
normalize_sentence
    NFC, then strip edge whitespace.
split_words
    Drop punctuation, then split on whitespace.
round_trip_matches
    Whether a decode matches the normalized sentence.
"""

import unicodedata

NORMALIZE_FORM = "NFC"
ADD_SPECIAL_TOKENS = False
CLAIM_SPLIT = "devtest"
DEV_SPLIT = "dev"


def normalize_sentence(text: str) -> str:
    """Return the sentence in NFC with edge whitespace removed.

    Internal whitespace stays, including repeated spaces. Punctuation stays.

    Parameters
    ----------
    text : str
        One sentence, before encoding.

    Returns
    -------
    str
        The normalized sentence.
    """
    return unicodedata.normalize(NORMALIZE_FORM, text).strip()


def split_words(sentence: str) -> list[str]:
    """Split a normalized sentence into words.

    Characters whose Unicode category starts with ``P`` are deleted, then
    the remainder is split on whitespace. ``str.split`` drops empty pieces.
    The caller passes the output of ``normalize_sentence``.

    Parameters
    ----------
    sentence : str
        A sentence already passed through ``normalize_sentence``.

    Returns
    -------
    list[str]
        Words in order. ``don't`` is one word, ``dont``.
    """
    kept = "".join(
        char
        for char in sentence
        if not unicodedata.category(char).startswith("P")
    )
    return kept.split()


def round_trip_matches(normalized: str, decoded: str) -> bool:
    """Return whether a decode matches the normalized sentence.

    Only ``decoded`` is normalized. Edge space passes. A missing character
    or an inserted internal space fails.

    Parameters
    ----------
    normalized : str
        The sentence already passed through ``normalize_sentence``.
    decoded : str
        The string returned by ``decode``.

    Returns
    -------
    bool
        True when normalizing ``decoded`` equals ``normalized``.
    """
    return normalize_sentence(decoded) == normalized
