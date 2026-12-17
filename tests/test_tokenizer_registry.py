"""Schema tests for the M0 tokenizer registry.

The tests read ``configs/tokenizers.yaml`` and stay offline. They do not
load tokenizer files.

Tests
-----
test_every_row_has_required_keys
    Each row has exactly the eight required keys, a legal family and loader,
    and notes stored as a string.
test_hf_revision_is_full_sha
    Each Hugging Face row pins a full lowercase commit SHA.
test_tiktoken_has_encoding_and_null_revision
    The tiktoken rows are ``cl100k_base`` and ``o200k_base``, each with a
    null revision.
test_pair_with_targets_are_bases
    Each ``pair_with`` is null, or the id of a row whose own ``pair_with``
    is null.
test_no_api_loader
    No row uses the ``api`` loader.
test_ids_unique
    Registry ids are unique.
test_starting_ids_present
    The starting ids from the M0 walkthrough are present.
"""

REQUIRED_KEYS = (
    "id",
    "family",
    "loader",
    "source",
    "revision",
    "vocab_size",
    "pair_with",
    "notes",
)
FAMILIES = frozenset({
    "openai",
    "llama",
    "qwen",
    "gemma",
    "mistral",
    "nvidia",
    "dicta",
})
LOADER_HF = "hf"
LOADER_TIKTOKEN = "tiktoken"
LOADER_API = "api"
LOADERS = frozenset({LOADER_HF, LOADER_TIKTOKEN, LOADER_API})
HF_REVISION_PATTERN = r"^[0-9a-f]{40}$"
TIKTOKEN_SOURCES_SORTED = ("cl100k_base", "o200k_base")
STARTING_IDS = (
    "o200k_base",
    "cl100k_base",
    "llama3_1_8b",
    "qwen3_1_7b",
    "gemma3_4b",
    "mistral_7b_v0_1",
    "mistral_small_3_1",
    "nemotron_nano_12b_v2",
    "dictalm_2_0",
    "dictalm_3_0_24b",
    "dictalm_3_0_12b",
    "dictalm_3_0_1_7b",
)


def load_registry() -> list[dict]:
    """Load the tokenizer registry.

    Returns
    -------
    list[dict]
        Rows under the ``tokenizers`` key.

    Raises
    ------
    AssertionError
        The registry file is missing, or ``tokenizers`` is not a list.
    """
    import yaml
    from pathlib import Path

    tests_dir = Path(__file__).resolve().parent
    repo_root = tests_dir.parent
    path = repo_root / "configs" / "tokenizers.yaml"
    if not path.is_file():
        raise AssertionError(f"missing registry: {path}")
    document = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(document, dict):
        raise AssertionError("registry document must be a mapping")
    rows = document.get("tokenizers")
    if not isinstance(rows, list):
        raise AssertionError("tokenizers must be a list")
    return rows


def test_every_row_has_required_keys() -> None:
    rows = load_registry()
    required = set(REQUIRED_KEYS)
    for row in rows:
        assert isinstance(row, dict)
        assert set(row) == required
        assert row["family"] in FAMILIES
        assert row["loader"] in LOADERS
        assert isinstance(row["notes"], str)


def test_hf_revision_is_full_sha() -> None:
    import re

    rows = load_registry()
    pattern = re.compile(HF_REVISION_PATTERN)
    for row in rows:
        if row["loader"] != LOADER_HF:
            continue
        revision = row["revision"]
        assert isinstance(revision, str)
        assert pattern.fullmatch(revision)


def test_tiktoken_has_encoding_and_null_revision() -> None:
    rows = load_registry()
    sources = sorted(
        row["source"]
        for row in rows
        if row["loader"] == LOADER_TIKTOKEN
    )
    assert tuple(sources) == TIKTOKEN_SOURCES_SORTED
    for row in rows:
        if row["loader"] != LOADER_TIKTOKEN:
            continue
        assert row["revision"] is None


def test_pair_with_targets_are_bases() -> None:
    rows = load_registry()
    rows_by_id = {row["id"]: row for row in rows}
    for row in rows:
        target_id = row["pair_with"]
        if target_id is None:
            continue
        assert target_id in rows_by_id
        assert rows_by_id[target_id]["pair_with"] is None


def test_no_api_loader() -> None:
    rows = load_registry()
    assert all(row["loader"] != LOADER_API for row in rows)


def test_ids_unique() -> None:
    rows = load_registry()
    ids = [row["id"] for row in rows]
    assert len(ids) == len(set(ids))


def test_starting_ids_present() -> None:
    rows = load_registry()
    present = {row["id"] for row in rows}
    missing = [
        tokenizer_id
        for tokenizer_id in STARTING_IDS
        if tokenizer_id not in present
    ]
    assert missing == []
