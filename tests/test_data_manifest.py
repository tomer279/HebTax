"""Schema tests for the M0 data manifest.

The tests read ``configs/data.yaml`` and ``docs/DATA.md``. They stay offline
and do not call the Hub.

Tests
-----
test_parallel_revision_pinned
    The parallel revision is a lowercase 40-hex commit SHA.
test_native_revision_pinned
    The native revision is a lowercase 40-hex commit SHA.
test_claim_and_dev_splits
    The claim split is ``devtest`` and the dev split is ``dev``.
test_native_seed_is_zero
    The native seed is the integer ``0``.
test_configs_are_flores_plus
    Repo and config names, track keys, and the fields M1 reads match
    the walkthrough.
test_data_md_names_sources
    ``DATA.md`` names both repos, both licenses, both revisions, the
    translationese source, and the native-ratio rule.
"""

SHA_PATTERN = r"^[0-9a-f]{40}$"
FLORES_REPO = "openlanguagedata/flores_plus"
HEBREW_CONFIG = "heb_Hebr"
ENGLISH_CONFIG = "eng_Latn"
WIKIPEDIA_REPO = "wikimedia/wikipedia"
WIKIPEDIA_CONFIG = "20231101.he"
CLAIM_SPLIT = "devtest"
DEV_SPLIT = "dev"
NATIVE_SEED = 0
PARALLEL_LICENSE = "CC-BY-SA-4.0"
NATIVE_LICENSE_CC = "CC BY-SA 3.0"
NATIVE_LICENSE_GFDL = "GFDL"
TEXT_FIELD = "text"
ID_FIELD = "id"
NATIVE_SPLIT = "train"
WIKINEWS_MARK = "Wikinews"
RATIO_MARK = "Hebrew/English"
VERSION_MARK = "version 5.0"
PARALLEL_KEYS = frozenset({
    "repo",
    "revision",
    "license",
    "gated",
    "hebrew_config",
    "english_config",
    "text_field",
    "id_field",
    "claim_split",
    "dev_split",
})
NATIVE_KEYS = frozenset({
    "repo",
    "config",
    "revision",
    "license",
    "split",
    "seed",
})
MANIFEST_PARTS = ("configs", "data.yaml")
DATA_DOC_PARTS = ("docs", "DATA.md")
PARALLEL_KEY = "parallel"
NATIVE_KEY = "native"
REVISION_KEY = "revision"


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


def _load_manifest(yaml_module, path):
    """Load the data manifest.

    Parameters
    ----------
    yaml_module : module
        The ``yaml`` module.
    path : Path
        Path to ``configs/data.yaml``.

    Returns
    -------
    dict
        Top-level manifest mapping.

    Raises
    ------
    AssertionError
        The document is not a mapping.
    """
    document = yaml_module.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(document, dict):
        raise AssertionError("data manifest must be a mapping")
    return document


def _section(document, key):
    """Return one track mapping.

    Parameters
    ----------
    document : dict
        Top-level manifest.
    key : str
        ``parallel`` or ``native``.

    Returns
    -------
    dict
        The track mapping.

    Raises
    ------
    AssertionError
        The key is missing or the value is not a mapping.
    """
    if key not in document:
        raise AssertionError(f"missing {key}")
    section = document[key]
    if not isinstance(section, dict):
        raise AssertionError(f"{key} must be a mapping")
    return section


def test_parallel_revision_pinned() -> None:
    import re
    import yaml
    from pathlib import Path

    document = _load_manifest(yaml, _repo_path(Path, MANIFEST_PARTS))
    section = _section(document, PARALLEL_KEY)
    assert REVISION_KEY in section
    revision = section[REVISION_KEY]
    assert isinstance(revision, str)
    assert re.fullmatch(SHA_PATTERN, revision)


def test_native_revision_pinned() -> None:
    import re
    import yaml
    from pathlib import Path

    document = _load_manifest(yaml, _repo_path(Path, MANIFEST_PARTS))
    section = _section(document, NATIVE_KEY)
    assert REVISION_KEY in section
    revision = section[REVISION_KEY]
    assert isinstance(revision, str)
    assert re.fullmatch(SHA_PATTERN, revision)


def test_claim_and_dev_splits() -> None:
    import yaml
    from pathlib import Path

    document = _load_manifest(yaml, _repo_path(Path, MANIFEST_PARTS))
    section = _section(document, PARALLEL_KEY)
    assert section["claim_split"] == CLAIM_SPLIT
    assert section["dev_split"] == DEV_SPLIT


def test_native_seed_is_zero() -> None:
    import yaml
    from pathlib import Path

    document = _load_manifest(yaml, _repo_path(Path, MANIFEST_PARTS))
    section = _section(document, NATIVE_KEY)
    seed = section["seed"]
    # bool subclasses int, so isinstance(False, int) would pass.
    assert type(seed) is int
    assert seed == NATIVE_SEED


def test_configs_are_flores_plus() -> None:
    import yaml
    from pathlib import Path

    document = _load_manifest(yaml, _repo_path(Path, MANIFEST_PARTS))
    parallel = _section(document, PARALLEL_KEY)
    native = _section(document, NATIVE_KEY)
    assert set(parallel) == PARALLEL_KEYS
    assert set(native) == NATIVE_KEYS
    assert parallel["repo"] == FLORES_REPO
    assert parallel["hebrew_config"] == HEBREW_CONFIG
    assert parallel["english_config"] == ENGLISH_CONFIG
    assert parallel["text_field"] == TEXT_FIELD
    assert parallel["id_field"] == ID_FIELD
    assert parallel["gated"] is True
    assert parallel[REVISION_KEY] != native[REVISION_KEY]
    assert native["repo"] == WIKIPEDIA_REPO
    assert native["config"] == WIKIPEDIA_CONFIG
    assert native["split"] == NATIVE_SPLIT


def test_data_md_names_sources() -> None:
    import yaml
    from pathlib import Path

    document = _load_manifest(yaml, _repo_path(Path, MANIFEST_PARTS))
    text = _repo_path(Path, DATA_DOC_PARTS).read_text(encoding="utf-8")
    assert document[PARALLEL_KEY][REVISION_KEY] in text
    assert document[NATIVE_KEY][REVISION_KEY] in text
    assert FLORES_REPO in text
    assert WIKIPEDIA_REPO in text
    assert PARALLEL_LICENSE in text
    assert NATIVE_LICENSE_CC in text
    assert NATIVE_LICENSE_GFDL in text
    assert WIKINEWS_MARK in text
    assert RATIO_MARK in text
    assert VERSION_MARK in text
