"""Pinned FLORES+ load, native Wikipedia load, and M2 domain passages.

Sentence text stays in the caller. Domain helpers clean, cut, and sample
passages. They do not encode text.

Exports
-------
load_data_config
    Read ``configs/data.yaml``.
confirm_parallel_configs
    List Hub files at the pinned SHA and require both language configs.
join_parallel
    Join Hebrew and English rows on ``id`` and sort ascending.
load_parallel_split
    Load one split at the pinned revision and return the joined rows.
card_count
    Dataset-card sentence count for ``dev`` or ``devtest``.
accept_passage
    Normalize one excerpt and apply the 200-800 character lock.
normalize_niqqud_passage
    Normalize a vocalized excerpt without cutting it back to 800.
is_code_mixed
    True when a passage has Hebrew and Latin, a digit, or a URL.
sample_candidate_ids
    Sort ids, shuffle with PCG64 seed 0, and keep at most ``n_passages``.
collect_domain_passages
    Walk shuffled documents and keep accepted passages.
strip_wiki_markup
    Drop templates, keep wikilink display text, and drop HTML tags.
strip_legal_markup
    Keep law-reference display text, then apply ``strip_wiki_markup``.
strip_talk_text
    Drop talk signatures and timestamps, then apply ``strip_wiki_markup``.
load_native_wikipedia
    Load the pinned Hebrew Wikipedia snapshot as id/text rows.
load_legal_rows
    Load the pinned israeli_law snapshot.
load_medical_ids
    Read the frozen medical id list.
iter_dump_pages
    Stream namespace pages from a Wikimedia XML dump.
"""

import bz2
import re
import unicodedata
import xml.etree.ElementTree as ElementTree

import numpy
import yaml
from huggingface_hub import HfApi

from hebtax.protocol import normalize_sentence

CARD_COUNTS = {
    "devtest": 1012,
    "dev": 997,
}
ID_KEY = "id"
TEXT_KEY = "text"
TEXT_HE_KEY = "text_he"
TEXT_EN_KEY = "text_en"
PARALLEL_KEY = "parallel"
NATIVE_KEY = "native"
DOMAINS_KEY = "domains"
REPO_TYPE_DATASET = "dataset"
MIN_PASSAGE_CHARS = 200
MAX_PASSAGE_CHARS = 800
CUT_WINDOW_CHARS = 40
SAMPLE_SEED = 0
HEBREW_LETTER_FIRST = "\u05d0"
HEBREW_LETTER_LAST = "\u05ea"
CODE_MIXED_DOMAIN = "code_mixed"
URL_MARKS = ("http://", "https://", "www.")
TEMPLATE_PATTERN = re.compile(r"\{\{[^{}]*\}\}")
WIKILINK_PATTERN = re.compile(r"\[\[([^\[\]]+)\]\]")
HTML_TAG_PATTERN = re.compile(r"<[^>]+>")
TITLE_KEY = "title"
PAGEID_KEY = "pageid"
WIKITEXT_KEY = "wikitext"


def load_data_config(path) -> dict:
    """Return the data manifest mapping.

    Parameters
    ----------
    path
        Path to ``configs/data.yaml``.

    Returns
    -------
    dict
        Manifest with a ``parallel`` section.

    Raises
    ------
    ValueError
        The document is not a mapping or ``parallel`` is missing.
    """
    document = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(document, dict) or PARALLEL_KEY not in document:
        raise ValueError("data manifest must contain parallel")
    return document


def confirm_parallel_configs(repo: str, revision: str, configs) -> None:
    """Require both FLORES+ configs in the Hub file list at ``revision``.

    Parameters
    ----------
    repo : str
        Dataset repository id.
    revision : str
        40-hex dataset commit.
    configs
        Config names, typically ``heb_Hebr`` and ``eng_Latn``.

    Raises
    ------
    ValueError
        A config name is absent from the file list.
    """
    files = HfApi().list_repo_files(
        repo,
        repo_type=REPO_TYPE_DATASET,
        revision=revision,
    )
    joined = "\n".join(files)
    for config in configs:
        if config not in joined:
            raise ValueError(f"missing config {config} at {revision}")


def _index_rows(rows, side: str) -> dict:
    """Return rows keyed by id.

    Parameters
    ----------
    rows
        Iterable of mappings with ``id``.
    side : str
        Language label used in the error message.

    Returns
    -------
    dict
        Id to row.

    Raises
    ------
    ValueError
        A row is not a mapping, ``id`` is missing, or an id is duplicated.
    """
    indexed = {}
    for row in rows:
        if not isinstance(row, dict) or ID_KEY not in row:
            raise ValueError(f"{side} row must contain id")
        sentence_id = row[ID_KEY]
        if sentence_id in indexed:
            raise ValueError(f"duplicate {side} id {sentence_id}")
        indexed[sentence_id] = row
    return indexed


def join_parallel(hebrew, english) -> list[dict]:
    """Join Hebrew and English rows on ``id`` and sort by id ascending.

    Parameters
    ----------
    hebrew
        Hebrew rows with ``id`` and ``text``.
    english
        English rows with ``id`` and ``text``.

    Returns
    -------
    list[dict]
        Rows with ``id``, ``text_he``, and ``text_en``.

    Raises
    ------
    ValueError
        Duplicate ids, or an id missing on one side.
    """
    he_index = _index_rows(hebrew, "hebrew")
    en_index = _index_rows(english, "english")
    missing_en = sorted(set(he_index) - set(en_index))
    missing_he = sorted(set(en_index) - set(he_index))
    if missing_en or missing_he:
        raise ValueError(
            "join mismatch: "
            f"{len(missing_en)} missing english, "
            f"{len(missing_he)} missing hebrew"
        )
    joined = []
    for sentence_id in sorted(he_index):
        joined.append({
            ID_KEY: sentence_id,
            TEXT_HE_KEY: he_index[sentence_id][TEXT_KEY],
            TEXT_EN_KEY: en_index[sentence_id][TEXT_KEY],
        })
    return joined


def _dataset_rows(dataset, id_field: str, text_field: str) -> list[dict]:
    """Return ``id`` and ``text`` rows from a loaded split.

    Parameters
    ----------
    dataset
        Hugging Face dataset split.
    id_field : str
        Id column name.
    text_field : str
        Text column name.

    Returns
    -------
    list[dict]
        One mapping per sentence.
    """
    rows = []
    for row in dataset:
        rows.append({
            ID_KEY: row[id_field],
            TEXT_KEY: row[text_field],
        })
    return rows


def card_count(split: str) -> int:
    """Return the dataset-card sentence count for ``split``.

    Parameters
    ----------
    split : str
        ``dev`` or ``devtest``.

    Returns
    -------
    int
        Card count.

    Raises
    ------
    ValueError
        ``split`` is not a known FLORES+ split.
    """
    if split not in CARD_COUNTS:
        raise ValueError(f"unknown split {split}")
    return CARD_COUNTS[split]


def load_parallel_split(manifest: dict, split: str) -> list[dict]:
    """Load one pinned FLORES+ split and join on ``id``.

    Parameters
    ----------
    manifest : dict
        Data manifest from ``load_data_config``.
    split : str
        ``dev`` or ``devtest``.

    Returns
    -------
    list[dict]
        Joined rows sorted by id.
    """
    from datasets import load_dataset

    parallel = manifest[PARALLEL_KEY]
    repo = parallel["repo"]
    revision = parallel["revision"]
    hebrew_config = parallel["hebrew_config"]
    english_config = parallel["english_config"]
    confirm_parallel_configs(
        repo,
        revision,
        (hebrew_config, english_config),
    )
    hebrew = load_dataset(
        repo,
        hebrew_config,
        split=split,
        revision=revision,
    )
    english = load_dataset(
        repo,
        english_config,
        split=split,
        revision=revision,
    )
    id_field = parallel["id_field"]
    text_field = parallel["text_field"]
    return join_parallel(
        _dataset_rows(hebrew, id_field, text_field),
        _dataset_rows(english, id_field, text_field),
    )


def _require_int(value, name: str) -> int:
    """Return ``value`` when it is a plain integer.

    Parameters
    ----------
    value
        Candidate integer.
    name : str
        Field name used in the error.

    Returns
    -------
    int
        The integer value.

    Raises
    ------
    ValueError
        ``value`` is a bool, a non-integer, or a non-integral number.
    """
    if isinstance(value, bool) or not isinstance(value, (int, numpy.integer)):
        raise ValueError(f"{name} must be an integer")
    return int(value)


def _id_text(value) -> str:
    """Return a candidate id as text.

    Parameters
    ----------
    value
        Source id.

    Returns
    -------
    str
        String form of the id.

    Raises
    ------
    ValueError
        ``value`` is missing or a bool.
    """
    if value is None or isinstance(value, bool):
        raise ValueError("id must be a string or integer")
    if isinstance(value, (int, numpy.integer)):
        return str(int(value))
    if isinstance(value, str) and value != "":
        return value
    raise ValueError("id must be a string or integer")


def _cut_long_passage(text: str) -> str:
    """Return the 800-character prefix, cut on whitespace when possible.

    Parameters
    ----------
    text : str
        Normalized passage longer than ``MAX_PASSAGE_CHARS``.

    Returns
    -------
    str
        Prefix of at most 800 characters.
    """
    prefix = text[:MAX_PASSAGE_CHARS]
    window_start = MAX_PASSAGE_CHARS - CUT_WINDOW_CHARS
    window = prefix[window_start:]
    cut_at = None
    for offset, char in enumerate(window):
        if char.isspace():
            cut_at = window_start + offset
    if cut_at is None:
        return prefix
    return prefix[:cut_at]


def accept_passage(text: str) -> str | None:
    """Return one normalized passage, or ``None`` when it is rejected.

    Parameters
    ----------
    text : str
        Cleaned document body or excerpt.

    Returns
    -------
    str or None
        Normalized passage of 200 to 800 characters, or ``None``.

    Raises
    ------
    ValueError
        ``text`` is not a string.
    """
    if not isinstance(text, str):
        raise ValueError("passage text must be a string")
    normalized = normalize_sentence(text)
    if normalized == "":
        return None
    if len(normalized) < MIN_PASSAGE_CHARS:
        return None
    if len(normalized) > MAX_PASSAGE_CHARS:
        normalized = normalize_sentence(_cut_long_passage(normalized))
        if len(normalized) < MIN_PASSAGE_CHARS:
            return None
        if len(normalized) > MAX_PASSAGE_CHARS:
            normalized = normalized[:MAX_PASSAGE_CHARS]
    return normalized


def normalize_niqqud_passage(text: str) -> str | None:
    """Return a vocalized passage after NFC and strip, with no second cut.

    The plain excerpt was already cut to the length lock. Vocalization adds
    marks, so the niqqud string may exceed 800 characters.

    Parameters
    ----------
    text : str
        Vocalized excerpt.

    Returns
    -------
    str or None
        Normalized text, or ``None`` when empty or shorter than 200.

    Raises
    ------
    ValueError
        ``text`` is not a string.
    """
    if not isinstance(text, str):
        raise ValueError("passage text must be a string")
    normalized = normalize_sentence(text)
    if normalized == "" or len(normalized) < MIN_PASSAGE_CHARS:
        return None
    return normalized


def _is_latin_letter(char: str) -> bool:
    """Return whether ``char`` is a Latin letter.

    Parameters
    ----------
    char : str
        One character.

    Returns
    -------
    bool
        True for a Latin letter.
    """
    if not unicodedata.category(char).startswith("L"):
        return False
    return "LATIN" in unicodedata.name(char, "")


def is_code_mixed(text: str) -> bool:
    """Return whether ``text`` is Hebrew mixed with Latin, a digit, or a URL.

    Parameters
    ----------
    text : str
        Passage text.

    Returns
    -------
    bool
        True when the code-mixed rule matches.

    Raises
    ------
    ValueError
        ``text`` is not a string.
    """
    if not isinstance(text, str):
        raise ValueError("passage text must be a string")
    has_hebrew = False
    has_latin = False
    has_digit = False
    for char in text:
        if HEBREW_LETTER_FIRST <= char <= HEBREW_LETTER_LAST:
            has_hebrew = True
        elif _is_latin_letter(char):
            has_latin = True
        elif char.isascii() and char.isdigit():
            has_digit = True
    has_url = False
    for mark in URL_MARKS:
        if mark in text:
            has_url = True
    return has_hebrew and (has_latin or has_digit or has_url)


def sample_candidate_ids(candidate_ids, n_passages: int) -> list[str]:
    """Return a seed-0 shuffle of sorted candidate ids.

    Parameters
    ----------
    candidate_ids
        Source ids.
    n_passages : int
        Maximum number of ids to return.

    Returns
    -------
    list[str]
        Shuffled ids, truncated to ``n_passages``.

    Raises
    ------
    ValueError
        ``n_passages`` is not a positive integer, or an id is invalid.
    """
    limit = _require_int(n_passages, "n_passages")
    if limit < 1:
        raise ValueError("n_passages must be positive")
    ids = sorted(_id_text(value) for value in candidate_ids)
    generator = numpy.random.Generator(numpy.random.PCG64(SAMPLE_SEED))
    generator.shuffle(ids)
    return ids[:limit]


def _index_documents(documents) -> dict:
    """Return documents keyed by string id.

    Parameters
    ----------
    documents
        Iterable of mappings with ``id`` and ``text``.

    Returns
    -------
    dict
        Id to document.

    Raises
    ------
    ValueError
        A document is missing ``id`` or ``text``, or an id is duplicated.
    """
    indexed = {}
    for row in documents:
        if not isinstance(row, dict) or ID_KEY not in row or TEXT_KEY not in row:
            raise ValueError("document must contain id and text")
        source_id = _id_text(row[ID_KEY])
        if source_id in indexed:
            raise ValueError(f"duplicate id {source_id}")
        indexed[source_id] = row
    return indexed


def collect_domain_passages(domain: str, documents, n_passages: int) -> list[dict]:
    """Return accepted passages for one domain.

    Candidate ids are sorted, shuffled with seed 0, then walked until
    ``n_passages`` accepts or the list ends. A short source is not padded.

    Parameters
    ----------
    domain : str
        Domain name.
    documents
        Cleaned documents with ``id`` and ``text``.
    n_passages : int
        Target accepted count.

    Returns
    -------
    list[dict]
        Rows with ``id``, ``source_id``, ``domain``, and ``text``.

    Raises
    ------
    ValueError
        ``domain`` is empty, or a document is invalid.
    """
    if not isinstance(domain, str) or domain == "":
        raise ValueError("domain must be a non-empty string")
    indexed = _index_documents(documents)
    if domain == CODE_MIXED_DOMAIN:
        eligible = {}
        for source_id, row in indexed.items():
            passage = accept_passage(row[TEXT_KEY])
            if passage is not None and is_code_mixed(passage):
                eligible[source_id] = row
        indexed = eligible
    # Walk the full shuffled list; sample_candidate_ids would stop at n ids
    # before the length filter.
    ordered = sample_candidate_ids(indexed, max(len(indexed), 1))
    if len(indexed) == 0:
        return []
    accepted = []
    limit = _require_int(n_passages, "n_passages")
    for source_id in ordered:
        passage = accept_passage(indexed[source_id][TEXT_KEY])
        if passage is None:
            continue
        accepted.append({
            ID_KEY: source_id,
            "source_id": source_id,
            "domain": domain,
            TEXT_KEY: passage,
        })
        if len(accepted) == limit:
            break
    return accepted


def _wikilink_text(match) -> str:
    """Return the display text of one wikilink.

    Parameters
    ----------
    match
        Regex match for ``[[...]]``.

    Returns
    -------
    str
        Display text, or the target when no pipe is present.
    """
    inner = match.group(1)
    if "|" in inner:
        return inner.split("|")[-1]
    return inner.split("#")[0]


def strip_wiki_markup(wikitext: str) -> str:
    """Return wiki text with templates, links, and HTML tags removed.

    Parameters
    ----------
    wikitext : str
        MediaWiki source.

    Returns
    -------
    str
        Cleaned text. Leftover markup is possible.

    Raises
    ------
    ValueError
        ``wikitext`` is not a string.
    """
    if not isinstance(wikitext, str):
        raise ValueError("wikitext must be a string")
    # shortcut: nested templates are stripped innermost-first; upgrade if a
    # remaining legal template still carries inline statute text.
    cleaned = wikitext
    previous = None
    while previous != cleaned:
        previous = cleaned
        cleaned = TEMPLATE_PATTERN.sub("", cleaned)
    cleaned = WIKILINK_PATTERN.sub(_wikilink_text, cleaned)
    cleaned = HTML_TAG_PATTERN.sub("", cleaned)
    return cleaned


# File check 2026-12-23: ח:חיצוני and ח:פנימי exist. Display text is usually
# the second argument; five ח:חיצוני rows use target||display.
LEGAL_REFERENCE_PATTERN = re.compile(
    r"\{\{\s*ח:(?:חיצוני|פנימי)\s*\|([^{}]*)\}\}"
)
LEGAL_CITATION_BLOCK = re.compile(
    r"\{\{\s*ח:פתיח-התחלה\s*\}\}.*?"
    r"\{\{\s*ח:(?:סוגר|מפריד|מבוא|סעיף)\b[^{}]*\}\}",
    re.DOTALL,
)
TALK_TIMESTAMP_PATTERN = re.compile(
    r"\d{1,2}:\d{2},\s+\d{1,2}\s+\S+\s+\d{4}\s+\([^)]+\)"
)
SIGNATURE_PATTERN = re.compile(r"~{3,5}")
SIGNATURE_LINK = (
    r"\[\[(?:משתמשת?|שיחת משתמשת?|user|user talk|מיוחד:תרומות)[:/][^\[\]]*\]\]"
)
SIGNED_PATTERN = re.compile(
    r"[ \t]*(?:--|[-–—])?[ \t]*(?:" + SIGNATURE_LINK + r"[^\[\]\n]{0,10})+"
    + TALK_TIMESTAMP_PATTERN.pattern,
    re.IGNORECASE,
)
LEGAL_PORTAL_MARK = "ספר החוקים הפתוח"


def _legal_reference_text(match) -> str:
    """Return the display argument of one law-reference template.

    Parameters
    ----------
    match
        Regex match for ``{{ח:חיצוני|...}}`` or ``{{ח:פנימי|...}}``.

    Returns
    -------
    str
        Last template argument, stripped.
    """
    parts = match.group(1).split("|")
    return parts[-1].strip()


def strip_legal_markup(wikitext: str) -> str:
    """Return legal wikitext with reference display text kept.

    Parameters
    ----------
    wikitext : str
        Legal MediaWiki source.

    Returns
    -------
    str
        Cleaned statute text.

    Raises
    ------
    ValueError
        ``wikitext`` is not a string.
    """
    if not isinstance(wikitext, str):
        raise ValueError("wikitext must be a string")
    wikitext = LEGAL_CITATION_BLOCK.sub("", wikitext)
    kept = LEGAL_REFERENCE_PATTERN.sub(_legal_reference_text, wikitext)
    return strip_wiki_markup(kept)


def strip_talk_text(wikitext: str) -> str:
    """Return talk-page comment text with markup, signatures, and times gone.

    A signature is one or more user links followed by a timestamp on one
    line. User mentions inside a comment stay.

    Parameters
    ----------
    wikitext : str
        Talk-page source.

    Returns
    -------
    str
        Comment text.

    Raises
    ------
    ValueError
        ``wikitext`` is not a string.
    """
    if not isinstance(wikitext, str):
        raise ValueError("wikitext must be a string")
    # shortcut: timestamp match is the common Hebrew wiki form; upgrade if
    # leftover signatures dominate the conversational slice.
    cleaned = HTML_TAG_PATTERN.sub("", wikitext)
    cleaned = SIGNED_PATTERN.sub("", cleaned)
    cleaned = strip_wiki_markup(cleaned)
    cleaned = SIGNATURE_PATTERN.sub("", cleaned)
    return TALK_TIMESTAMP_PATTERN.sub("", cleaned)


def is_legal_portal(title: str, cleaned: str) -> bool:
    """Return whether a legal row is a portal with no statute body.

    Parameters
    ----------
    title : str
        Page title.
    cleaned : str
        Text after markup strip.

    Returns
    -------
    bool
        True when the portal title is present and no passage remains.
    """
    if LEGAL_PORTAL_MARK not in title:
        return False
    return accept_passage(cleaned) is None


def load_native_wikipedia(manifest: dict) -> list[dict]:
    """Load the pinned Hebrew Wikipedia snapshot.

    Parameters
    ----------
    manifest : dict
        Data manifest from ``load_data_config``.

    Returns
    -------
    list[dict]
        Rows with ``id`` and ``text``.
    """
    from datasets import load_dataset

    native = manifest[NATIVE_KEY]
    dataset = load_dataset(
        native["repo"],
        native["config"],
        split=native["split"],
        revision=native["revision"],
    )
    rows = []
    for row in dataset:
        rows.append({
            ID_KEY: _id_text(row[ID_KEY]),
            TEXT_KEY: row[TEXT_KEY],
        })
    return rows


def load_legal_rows(manifest: dict) -> list[dict]:
    """Load the pinned israeli_law snapshot.

    Parameters
    ----------
    manifest : dict
        Data manifest with a ``domains.legal`` mapping.

    Returns
    -------
    list[dict]
        Rows with ``id``, ``title``, and ``text``.
    """
    import json

    from huggingface_hub import hf_hub_download

    legal = manifest[DOMAINS_KEY]["legal"]
    # shortcut: datasets/pyarrow cannot parse the largest israeli_law jsonl
    # rows; upgrade if a later datasets release loads that file.
    path = hf_hub_download(
        legal["repo"],
        legal["file"],
        repo_type=REPO_TYPE_DATASET,
        revision=legal["revision"],
    )
    rows = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if line.strip() == "":
                continue
            row = json.loads(line)
            rows.append({
                ID_KEY: _id_text(row[PAGEID_KEY]),
                TITLE_KEY: row[TITLE_KEY],
                TEXT_KEY: row[WIKITEXT_KEY],
            })
    return rows


def load_medical_ids(path) -> list[str]:
    """Return medical article ids from the frozen list.

    Parameters
    ----------
    path
        Path to ``configs/m2_medical_ids.txt``.

    Returns
    -------
    list[str]
        Ids in file order.

    Raises
    ------
    ValueError
        A non-empty line is not a decimal id.
    """
    ids = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line == "":
            continue
        if not line.isdigit():
            raise ValueError(f"medical id is not decimal: {line}")
        ids.append(line)
    return ids


def _local_tag(tag: str) -> str:
    """Return an XML tag without its namespace.

    Parameters
    ----------
    tag : str
        Element tag.

    Returns
    -------
    str
        Local name.
    """
    if "}" in tag:
        return tag.rsplit("}", 1)[-1]
    return tag


def _child_text(page, name: str) -> str | None:
    """Return the text of the first child with local name ``name``.

    Parameters
    ----------
    page
        Page element.
    name : str
        Local tag name.

    Returns
    -------
    str or None
        Child text, or ``None``.
    """
    for child in page:
        if _local_tag(child.tag) == name:
            if child.text is None:
                return ""
            return child.text
    return None


def _page_wikitext(page) -> str:
    """Return the current revision wikitext of one dump page.

    Parameters
    ----------
    page
        Page element.

    Returns
    -------
    str
        Revision text, or empty.
    """
    for child in page:
        if _local_tag(child.tag) != "revision":
            continue
        for field in child:
            if _local_tag(field.tag) == "text":
                if field.text is None:
                    return ""
                return field.text
    return ""


def _page_is_redirect(page) -> bool:
    """Return whether the dump page is a redirect.

    Parameters
    ----------
    page
        Page element.

    Returns
    -------
    bool
        True when a redirect element is present.
    """
    for child in page:
        if _local_tag(child.tag) == "redirect":
            return True
    return False


def iter_dump_pages(path, namespace: int):
    """Yield namespace pages from a Wikimedia XML dump.

    Redirects are skipped. Each row has ``id``, ``title``, and ``text``.

    Parameters
    ----------
    path
        Path to a ``.xml`` or ``.xml.bz2`` dump.
    namespace : int
        MediaWiki namespace number.

    Yields
    ------
    dict
        One page mapping.
    """
    wanted = _require_int(namespace, "namespace")
    opener = bz2.open if str(path).endswith(".bz2") else open
    with opener(path, "rb") as handle:
        for _event, elem in ElementTree.iterparse(handle, events=("end",)):
            if _local_tag(elem.tag) != "page":
                continue
            namespace_text = _child_text(elem, "ns")
            page_id = _child_text(elem, "id")
            title = _child_text(elem, "title")
            if (
                namespace_text is not None
                and int(namespace_text) == wanted
                and page_id is not None
                and not _page_is_redirect(elem)
            ):
                yield {
                    ID_KEY: page_id,
                    TITLE_KEY: title if title is not None else "",
                    TEXT_KEY: _page_wikitext(elem),
                }
            elem.clear()
