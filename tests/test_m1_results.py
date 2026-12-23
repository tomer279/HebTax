"""Claim-checklist tests for the M1 results document.

The tests read ``docs/m1_results.md`` and ``configs/tokenizers.yaml``.
They stay offline and do not open FLORES, load a checkpoint, or use
the network.

Tests
-----
test_results_names_every_registry_id
    Each ``tokenizers.yaml`` id appears in the results doc.
test_results_has_h1_h4_verdicts
    The doc has headings or labels H1, H2, H3, and H4.
test_h4_marked_not_applicable
    Each DictaLM 3.0 pair id shares a line with ``not applicable``.
test_results_states_non_claims
    Quality ranking and dollar cost are denied.
test_results_states_translationese
    The doc says FLORES Hebrew is translated.
"""

RESULTS_DOC_PARTS = ("docs", "m1_results.md")
REGISTRY_PARTS = ("configs", "tokenizers.yaml")
TOKENIZERS_KEY = "tokenizers"
ID_KEY = "id"
HYPOTHESIS_LABELS = ("H1", "H2", "H3", "H4")
H4_PAIR_IDS = (
    "dictalm_3_0_24b",
    "dictalm_3_0_12b",
    "dictalm_3_0_1_7b",
)
NOT_APPLICABLE = "not applicable"
QUALITY_RANKING_DENIAL = "no quality ranking"
DOLLAR_DENIAL = "no dollar savings"
TRANSLATIONESE_MARK = "FLORES Hebrew is translated"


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


def _results_text(path_cls):
    """Return the results document text.

    Parameters
    ----------
    path_cls : type
        ``pathlib.Path``.

    Returns
    -------
    str
        Full ``docs/m1_results.md`` contents.
    """
    path = _repo_path(path_cls, RESULTS_DOC_PARTS)
    return path.read_text(encoding="utf-8")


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


def _line_ties_id_to_mark(text, tokenizer_id, mark):
    """Return whether one line contains both the id and the mark.

    Parameters
    ----------
    text : str
        Full document.
    tokenizer_id : str
        Registry id.
    mark : str
        Verdict text that must share a line with ``tokenizer_id``.

    Returns
    -------
    bool
        True when at least one line contains both strings.
    """
    for line in text.splitlines():
        if tokenizer_id in line and mark in line:
            return True
    return False


def test_results_names_every_registry_id() -> None:
    import yaml
    from pathlib import Path

    registry_path = _repo_path(Path, REGISTRY_PARTS)
    tokenizer_ids = _load_tokenizer_ids(yaml, registry_path)
    text = _results_text(Path)
    for tokenizer_id in tokenizer_ids:
        assert tokenizer_id in text


def test_results_has_h1_h4_verdicts() -> None:
    from pathlib import Path

    text = _results_text(Path)
    for label in HYPOTHESIS_LABELS:
        assert label in text


def test_h4_marked_not_applicable() -> None:
    from pathlib import Path

    text = _results_text(Path)
    for tokenizer_id in H4_PAIR_IDS:
        assert _line_ties_id_to_mark(text, tokenizer_id, NOT_APPLICABLE)


def test_results_states_non_claims() -> None:
    from pathlib import Path

    text = _results_text(Path)
    lowered = text.lower()
    assert QUALITY_RANKING_DENIAL in lowered
    assert DOLLAR_DENIAL in lowered


def test_results_states_translationese() -> None:
    from pathlib import Path

    text = _results_text(Path)
    assert TRANSLATIONESE_MARK in text
