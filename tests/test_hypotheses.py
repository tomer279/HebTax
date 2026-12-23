"""Hypothesis tests for the M0 protocol document.

The tests read ``docs/PROTOCOL.md`` and ``configs/tokenizers.yaml``.
They stay offline and do not load tokenizers.

Tests
-----
test_hypotheses_present
    H1–H4 and the verdict are level-2 sections with their locked sentences.
test_guess_table_covers_registry
    Each registry id has one guess cell, equal to the walkthrough cell.
test_h4_not_applicable_clause
    The H4 section says an identical regular vocab is not applicable at 1.0.
test_anchor_is_not_a_ratio
    The sanity section keeps the corpus counts, fertility, and the fake-R ban.
"""

PROTOCOL_DOC_PARTS = ("docs", "PROTOCOL.md")
REGISTRY_PARTS = ("configs", "tokenizers.yaml")
GUESSES_HEADING = "## Guesses"
VERDICT_HEADING = "## Verdict"
SANITY_HEADING = "## Sanity anchors"
TOKENIZERS_KEY = "tokenizers"
ID_KEY = "id"
TABLE_ID_HEADER = "id"
IDENTICAL_GUESS = "1.0 (regular-identical; H4 not applicable)"
H1_MARKS = (
    "Every general-purpose tokenizer (rows with `pair_with: null`) has R > 1.",
    "H1 is confirmed only when every such row is confirmed.",
)
H2_MARKS = (
    "`dictalm_2_0` has a lower R than `mistral_7b_v0_1`.",
)
H3_MARKS = (
    "Each of `o200k_base`, `gemma3_4b`, and Tekken (`mistral_small_3_1`) has a lower R than each of `cl100k_base` and `mistral_7b_v0_1`.",
    "Llama, Qwen, and Nemotron are outside H3.",
    "Confirmed only when each newer minus each older has a CI entirely below 0.",
)
H4_MARKS = (
    "Each DictaLM 3.0 row has a lower R than its base.",
    "An identical vocab (regular-identical) makes H4 not applicable and the expected ratio 1.0.",
    "Control strings do not decide this.",
    "All three DictaLM 3.0 pairs are regular-identical, so H4 has no applicable row.",
    "The finding is that DictaLM 3.0 kept its base vocab.",
)
VERDICT_MARKS = (
    "Confirmed when the 95% paired-bootstrap CI lies entirely on the predicted side.",
    "Unclear when the CI covers the boundary (1.0 for a ratio, 0 for a difference).",
    "Rejected when the CI lies entirely on the other side.",
)
ANCHOR_MARKS = (
    "204B",
    "196B",
    "95B",
    "5.78",
    "2.76",
    "Neither number is a FLORES parallel ratio",
    "not divided into a fake R",
)
SECTION_MARKS = (
    ("## H1", H1_MARKS),
    ("## H2", H2_MARKS),
    ("## H3", H3_MARKS),
    ("## H4", H4_MARKS),
)
GUESSED_R = {
    "cl100k_base": "2.4",
    "o200k_base": "1.7",
    "llama3_1_8b": "2.0",
    "qwen3_1_7b": "1.8",
    "gemma3_4b": "1.6",
    "mistral_7b_v0_1": "3.0",
    "mistral_small_3_1": "1.8",
    "nemotron_nano_12b_v2": "1.9",
    "dictalm_2_0": "1.6",
    "dictalm_3_0_24b": IDENTICAL_GUESS,
    "dictalm_3_0_12b": IDENTICAL_GUESS,
    "dictalm_3_0_1_7b": IDENTICAL_GUESS,
}


def _repo_path(path_cls, parts):
    """Return a repo file that must already exist.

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

    Raises
    ------
    AssertionError
        The file is missing.
    """
    path = path_cls(__file__).resolve().parent.parent.joinpath(*parts)
    if not path.is_file():
        raise AssertionError(f"missing {path}")
    return path


def _is_level2_heading(line):
    """Return whether a line is a level-2 markdown heading.

    Parameters
    ----------
    line : str
        One document line.

    Returns
    -------
    bool
        True when the line starts with ``##`` and not ``###``.
    """
    return line.startswith("## ") and not line.startswith("###")


def _section_body(text, heading):
    """Return the body under one level-2 heading.

    Parameters
    ----------
    text : str
        Full document.
    heading : str
        Heading line, matched exactly.

    Returns
    -------
    str
        Lines after ``heading`` and before the next level-2 heading.

    Raises
    ------
    AssertionError
        No line equals ``heading``.
    """
    lines = text.splitlines()
    start = None
    for index, line in enumerate(lines):
        if line.strip() == heading:
            start = index + 1
            break
    if start is None:
        raise AssertionError(f"missing {heading}")
    body_lines = []
    for line in lines[start:]:
        if _is_level2_heading(line):
            break
        body_lines.append(line)
    return "\n".join(body_lines)


def _assert_marks(body, marks):
    """Assert each mark appears in a section body.

    Parameters
    ----------
    body : str
        Section body.
    marks : tuple[str, ...]
        Substrings that must appear.
    """
    for mark in marks:
        assert mark in body


def _load_tokenizer_ids(yaml_module, path):
    """Load tokenizer ids from the registry.

    Parameters
    ----------
    yaml_module : module
        The ``yaml`` module.
    path : Path
        Path to ``configs/tokenizers.yaml``.

    Returns
    -------
    list[str]
        Registry ids, in file order.

    Raises
    ------
    AssertionError
        The document is not a mapping, or ``tokenizers`` is not a list.
    """
    document = yaml_module.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(document, dict):
        raise AssertionError("registry document must be a mapping")
    rows = document.get(TOKENIZERS_KEY)
    if not isinstance(rows, list):
        raise AssertionError("tokenizers must be a list")
    return [row[ID_KEY] for row in rows]


def _guess_cells(section):
    """Parse the guesses table into one cell per id.

    Parameters
    ----------
    section : str
        Body of the guesses section.

    Returns
    -------
    dict[str, str]
        Registry id to the raw guess cell.

    Raises
    ------
    AssertionError
        A row does not have two cells, or an id is repeated.
    """
    cells = {}
    for line in section.splitlines():
        stripped = line.strip()
        if not stripped.startswith("|"):
            continue
        parts = [part.strip() for part in stripped.strip("|").split("|")]
        if len(parts) != 2:
            raise AssertionError(f"guess row must have two cells: {stripped}")
        tokenizer_id = parts[0].strip("`").strip()
        if tokenizer_id == TABLE_ID_HEADER:
            continue
        if tokenizer_id and set(tokenizer_id) <= {"-", ":"}:
            continue
        if tokenizer_id in cells:
            raise AssertionError(f"duplicate guess row {tokenizer_id}")
        cells[tokenizer_id] = parts[1]
    return cells


def test_hypotheses_present() -> None:
    from pathlib import Path

    path = _repo_path(Path, PROTOCOL_DOC_PARTS)
    text = path.read_text(encoding="utf-8")
    for heading, marks in SECTION_MARKS:
        _assert_marks(_section_body(text, heading), marks)
    _assert_marks(_section_body(text, VERDICT_HEADING), VERDICT_MARKS)


def test_guess_table_covers_registry() -> None:
    import yaml
    from pathlib import Path

    registry_path = _repo_path(Path, REGISTRY_PARTS)
    protocol_path = _repo_path(Path, PROTOCOL_DOC_PARTS)
    tokenizer_ids = _load_tokenizer_ids(yaml, registry_path)
    text = protocol_path.read_text(encoding="utf-8")
    cells = _guess_cells(_section_body(text, GUESSES_HEADING))
    assert set(cells) == set(tokenizer_ids)
    for tokenizer_id in tokenizer_ids:
        assert cells[tokenizer_id] == GUESSED_R[tokenizer_id]


def test_h4_not_applicable_clause() -> None:
    from pathlib import Path

    path = _repo_path(Path, PROTOCOL_DOC_PARTS)
    text = path.read_text(encoding="utf-8")
    _assert_marks(_section_body(text, "## H4"), H4_MARKS)


def test_anchor_is_not_a_ratio() -> None:
    from pathlib import Path

    path = _repo_path(Path, PROTOCOL_DOC_PARTS)
    text = path.read_text(encoding="utf-8")
    _assert_marks(_section_body(text, SANITY_HEADING), ANCHOR_MARKS)
