"""Domain-slice tests for M2 WP2.1.

The tests call passage helpers on in-memory strings and fake documents.
They read ``docs/DATA.md`` and ``configs/m2_medical_ids.txt``. They do not
download dumps, load the vocalizer, or use the network.

Tests
-----
test_passage_length_bounds
    A 199-character string is rejected; a 200-character string is kept.
test_sample_is_deterministic
    Two draws with seed 0 return the same ids.
test_shortfall_is_not_padded
    A source with 3 eligible docs returns 3 ids.
test_code_mixed_requires_hebrew_and_latin_or_digit_or_url
    Hebrew-only text is rejected; Hebrew plus ``API`` is kept.
test_data_md_names_m2_sources
    Wikinews, israeli_law, menaked, talk dump, and the native Wikipedia
    pin appear.
test_medical_ids_file_has_no_text
    Every non-empty line is an id.
test_niqqud_passage_is_not_recut
    A vocalized string longer than 800 characters is kept.
test_code_mixed_shuffles_eligible_ids
    Code-mixed ids follow a shuffle of the eligible pool, not the full
    encyclopedic walk.
test_talk_signature_is_removed
    A saved user-talk signature is stripped from comment text.
test_legal_reference_keeps_display_text
    ``ח:חיצוני`` keeps its display text; ``ח:כותרת`` is still removed.
test_legal_citation_block_is_removed
    The publication-citation header is dropped, including the commas
    between ``ח:תיבה`` boxes.
"""

SHORT_PASSAGE_CHARS = 199
MIN_PASSAGE_CHARS = 200
MAX_PASSAGE_CHARS = 800
N_PASSAGES = 200
SHORTFALL_DOCS = 3
SAMPLE_DRAW = 5
CANDIDATE_COUNT = 12
SAMPLE_SEED = 0
PASSAGE_FILL = "א"
HEBREW_ONLY = "שלוםעולם"
CODE_MIXED_LATIN = "API"
WIKINEWS_DUMP = "hewikinews-20261201-pages-articles.xml.bz2"
LEGAL_REPO = "gkour/israeli_law"
MENAKED_MARK = "menaked"
TALK_DUMP = "hewiki-20261201-pages-meta-current.xml.bz2"
NATIVE_REVISION = "b04c8d1ceb2f5cd4588862100d08de323dccfbaa"
DATA_DOC_PARTS = ("docs", "DATA.md")
MEDICAL_IDS_PARTS = ("configs", "m2_medical_ids.txt")
MEDICAL_ID_PATTERN = r"^[0-9]+$"
ENCYCLOPEDIC_DOMAIN = "encyclopedic"
ID_KEY = "id"
TEXT_KEY = "text"
SHORTFALL_IDS = ("1", "2", "3")
LONG_NIQQUD_CHARS = 900
CODE_MIXED_DOMAIN = "code_mixed"
HEBREW_ONLY_COUNT = 8
MIXED_COUNT = 8
TALK_SIGNATURE = (
    "שלום עולם [[משתמש:דני|דני]] 12:34, 1 בינואר 2020 (IST)"
)
TALK_MENTION = "שלום [[משתמש:דני|דני]] על השיחה"
LEGAL_REFERENCE = "לפי {{ח:חיצוני|חוק החוזים#סעיף 5|סעיף 5 לחוק}}, אני"
LEGAL_REFERENCE_CLEAN = "לפי סעיף 5 לחוק, אני"
LEGAL_TITLE_TEMPLATE = "{{ח:כותרת|א}} גוף החוק"
LEGAL_CITATION_BLOCK = (
    "{{ח:פתיח-התחלה}}\n"
    "{{ח:תיבה|ק״ת 1|צו|u}}, {{ח:תיבה|2|תיקון|u}}.\n"
    "{{ח:סוגר}}\n"
    "גוף החוק"
)


def _repo_path(path_cls, parts):
    """Return a repo file path.

    Parameters
    ----------
    path_cls : type
        ``pathlib.Path``.
    parts : tuple[str, ...]
        Path parts relative to the repository root.

    Returns
    -------
    Path
        Absolute path to the file.
    """
    return path_cls(__file__).resolve().parent.parent.joinpath(*parts)


def _eligible_document(source_id: str) -> dict:
    """Return one fake document that meets the length lock.

    Parameters
    ----------
    source_id : str
        Document id.

    Returns
    -------
    dict
        Mapping with ``id`` and ``text``.
    """
    return {
        ID_KEY: source_id,
        TEXT_KEY: PASSAGE_FILL * MIN_PASSAGE_CHARS,
    }


def _passage_ids(rows) -> list:
    """Return passage ids from collected rows.

    Parameters
    ----------
    rows
        Collected passage mappings, or bare ids.

    Returns
    -------
    list
        Ids in collected order.
    """
    ids = []
    for row in rows:
        if isinstance(row, dict):
            ids.append(row[ID_KEY])
        else:
            ids.append(row)
    return ids


def test_passage_length_bounds() -> None:
    from hebtax.data import accept_passage

    short = PASSAGE_FILL * SHORT_PASSAGE_CHARS
    kept = PASSAGE_FILL * MIN_PASSAGE_CHARS
    assert accept_passage(short) is None
    accepted = accept_passage(kept)
    assert accepted is not None
    assert len(accepted) == MIN_PASSAGE_CHARS


def test_sample_is_deterministic() -> None:
    from hebtax.data import sample_candidate_ids

    candidate_ids = [str(index) for index in range(CANDIDATE_COUNT)]
    first = sample_candidate_ids(candidate_ids, SAMPLE_DRAW)
    second = sample_candidate_ids(candidate_ids, SAMPLE_DRAW)
    assert first == second
    assert len(first) == SAMPLE_DRAW
    assert SAMPLE_SEED == 0


def test_shortfall_is_not_padded() -> None:
    from hebtax.data import collect_domain_passages

    documents = [
        _eligible_document(source_id) for source_id in SHORTFALL_IDS
    ]
    rows = collect_domain_passages(
        ENCYCLOPEDIC_DOMAIN,
        documents,
        N_PASSAGES,
    )
    ids = _passage_ids(rows)
    assert len(ids) == SHORTFALL_DOCS
    assert set(ids) == set(SHORTFALL_IDS)


def test_code_mixed_requires_hebrew_and_latin_or_digit_or_url() -> None:
    from hebtax.data import is_code_mixed

    mixed = HEBREW_ONLY + " " + CODE_MIXED_LATIN
    assert is_code_mixed(HEBREW_ONLY) is False
    assert is_code_mixed(mixed) is True


def test_data_md_names_m2_sources() -> None:
    from pathlib import Path

    text = _repo_path(Path, DATA_DOC_PARTS).read_text(encoding="utf-8")
    assert WIKINEWS_DUMP in text
    assert LEGAL_REPO in text
    assert MENAKED_MARK in text
    assert TALK_DUMP in text
    assert NATIVE_REVISION in text


def test_medical_ids_file_has_no_text() -> None:
    import re
    from pathlib import Path

    path = _repo_path(Path, MEDICAL_IDS_PARTS)
    assert path.is_file()
    lines = path.read_text(encoding="utf-8").splitlines()
    for line in lines:
        if line == "":
            continue
        assert re.fullmatch(MEDICAL_ID_PATTERN, line)


def test_niqqud_passage_is_not_recut() -> None:
    from hebtax.data import accept_passage, normalize_niqqud_passage

    vocalized = PASSAGE_FILL * LONG_NIQQUD_CHARS
    cut = accept_passage(vocalized)
    kept = normalize_niqqud_passage(vocalized)
    assert cut is not None
    assert len(cut) <= MAX_PASSAGE_CHARS
    assert kept is not None
    assert len(kept) == LONG_NIQQUD_CHARS


def test_code_mixed_shuffles_eligible_ids() -> None:
    from hebtax.data import collect_domain_passages, sample_candidate_ids

    documents = []
    mixed_ids = []
    for index in range(HEBREW_ONLY_COUNT):
        documents.append(_eligible_document(f"h{index}"))
    for index in range(MIXED_COUNT):
        source_id = f"m{index}"
        mixed_ids.append(source_id)
        documents.append({
            ID_KEY: source_id,
            TEXT_KEY: (PASSAGE_FILL * MIN_PASSAGE_CHARS) + " API",
        })
    rows = collect_domain_passages(
        CODE_MIXED_DOMAIN,
        documents,
        MIXED_COUNT,
    )
    expected = sample_candidate_ids(mixed_ids, MIXED_COUNT)
    assert _passage_ids(rows) == expected


def test_talk_signature_is_removed() -> None:
    from hebtax.data import strip_talk_text

    cleaned = strip_talk_text(TALK_SIGNATURE)
    mention = strip_talk_text(TALK_MENTION)
    assert "דני" not in cleaned
    assert "שלום עולם" in cleaned
    assert "דני" in mention
    assert "שיחה" in mention


def test_legal_reference_keeps_display_text() -> None:
    from hebtax.data import strip_legal_markup

    assert strip_legal_markup(LEGAL_REFERENCE) == LEGAL_REFERENCE_CLEAN
    titled = strip_legal_markup(LEGAL_TITLE_TEMPLATE)
    assert "ח:כותרת" not in titled
    assert "א" not in titled
    assert "גוף החוק" in titled


def test_legal_citation_block_is_removed() -> None:
    from hebtax.data import strip_legal_markup

    cleaned = strip_legal_markup(LEGAL_CITATION_BLOCK).strip()
    assert cleaned == "גוף החוק"
