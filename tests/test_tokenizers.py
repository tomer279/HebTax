"""Adapter tests for the M1 tokenizer interface.

The tests load registry rows and, where a tokenizer is required, the local
cache with no network. They encode the M0 probe sentences only. They do
not open FLORES and they do not write artifacts.

Tests
-----
test_count_matches_encode_length
    Cached ``mistral_7b_v0_1``: ``count`` equals ``len(encode)`` per probe.
test_special_tokens_are_not_counted
    Cached ``mistral_7b_v0_1``: BOS id is absent from ``encode`` of a probe.
test_meta_carries_registry_pin
    ``meta()["revision"]`` equals the registry SHA, or null for tiktoken.
test_unpinned_hf_revision_refused
    ``revision: main`` raises.
test_api_loader_refused
    ``loader: api`` raises.
test_tiktoken_count_uses_ordinary_encode
    ``o200k_base`` count equals ``len(encode_ordinary)``, including a
    special-token spelling that ``encode`` refuses.
test_every_registry_row_constructs
    Every registry row builds from the local cache.
test_hf_load_does_not_call_model_info
    Loading every HF row leaves ``huggingface_hub.model_info`` unused.
test_llama_decode_keeps_spaces_before_punctuation
    Llama decode of ``שלום , עולם .`` keeps the spaces.
test_tiktoken_encode_equals_ordinary
    ``o200k_base`` ``encode`` equals ``encode_ordinary`` on a special-token
    spelling.
test_decode_keeps_bos_text
    Mistral ``decode`` of the BOS id keeps ``<s>``.
test_meta_vocab_size_and_library_versions
    ``meta()["vocab_size"]`` equals the registry value, and both library
    versions are present.
test_short_hf_revision_refused
    A shortened SHA raises.
"""

REGISTRY_PARTS = ("configs", "tokenizers.yaml")
TOKENIZERS_KEY = "tokenizers"
ID_KEY = "id"
LOADER_KEY = "loader"
SOURCE_KEY = "source"
REVISION_KEY = "revision"
FAMILY_KEY = "family"
PAIR_WITH_KEY = "pair_with"
VOCAB_SIZE_KEY = "vocab_size"
NOTES_KEY = "notes"
MISTRAL_ID = "mistral_7b_v0_1"
O200K_ID = "o200k_base"
LLAMA_ID = "llama3_1_8b"
LOADER_HF = "hf"
LOADER_API = "api"
UNPINNED_REVISION = "main"
SHORT_REVISION_LEN = 12
MISTRAL_BOS_ID = 1
MISTRAL_BOS_TEXT = "<s>"
LIBRARY_VERSIONS_KEY = "library_versions"
LIBRARY_TRANSFORMERS = "transformers"
LIBRARY_TIKTOKEN = "tiktoken"
PROBE_EN = "The child went to school."
HEBREW_SPACED = "שלום , עולם ."
PROBE_SENTENCES = (
    "הילד הלך לבית הספר.",
    "והילדים כבר חזרו.",
    "ג'ון אמר \"שלום\".",
    PROBE_EN,
    "And the children already returned.",
    "John said \"hello\".",
)
SPECIAL_SPELLING = "hello <|endoftext|> world"
API_SOURCE = "unused"
API_FAMILY = "openai"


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


def _load_rows():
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

    path = _repo_path(Path, REGISTRY_PARTS)
    document = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(document, dict):
        raise AssertionError("registry document must be a mapping")
    rows = document.get(TOKENIZERS_KEY)
    if not isinstance(rows, list):
        raise AssertionError("tokenizers must be a list")
    return rows


def _row_by_id(tokenizer_id):
    """Return one registry row.

    Parameters
    ----------
    tokenizer_id : str
        Registry ``id``.

    Returns
    -------
    dict
        The matching row.

    Raises
    ------
    AssertionError
        No row has that id.
    """
    for row in _load_rows():
        if row[ID_KEY] == tokenizer_id:
            return row
    raise AssertionError(f"missing registry id: {tokenizer_id}")


def test_count_matches_encode_length() -> None:
    from hebtax.tokenizers import load_tokenizer

    adapter = load_tokenizer(_row_by_id(MISTRAL_ID))
    counts = adapter.count(list(PROBE_SENTENCES))
    assert len(counts) == len(PROBE_SENTENCES)
    for index, sentence in enumerate(PROBE_SENTENCES):
        encoded = adapter.encode(sentence)
        assert counts[index] == len(encoded)


def test_special_tokens_are_not_counted() -> None:
    from hebtax.tokenizers import load_tokenizer

    adapter = load_tokenizer(_row_by_id(MISTRAL_ID))
    ids = adapter.encode(PROBE_EN)
    assert MISTRAL_BOS_ID not in ids


def test_meta_carries_registry_pin() -> None:
    from hebtax.tokenizers import load_tokenizer

    for tokenizer_id in (MISTRAL_ID, O200K_ID):
        row = _row_by_id(tokenizer_id)
        meta = load_tokenizer(row).meta()
        assert meta[ID_KEY] == row[ID_KEY]
        assert meta[LOADER_KEY] == row[LOADER_KEY]
        assert meta[SOURCE_KEY] == row[SOURCE_KEY]
        assert meta[REVISION_KEY] == row[REVISION_KEY]


def test_unpinned_hf_revision_refused() -> None:
    import pytest

    from hebtax.tokenizers import load_tokenizer

    row = dict(_row_by_id(MISTRAL_ID))
    row[REVISION_KEY] = UNPINNED_REVISION
    with pytest.raises(ValueError, match="40-hex SHA"):
        load_tokenizer(row)


def test_api_loader_refused() -> None:
    import pytest

    from hebtax.tokenizers import load_tokenizer

    row = {
        ID_KEY: LOADER_API,
        FAMILY_KEY: API_FAMILY,
        LOADER_KEY: LOADER_API,
        SOURCE_KEY: API_SOURCE,
        REVISION_KEY: None,
        VOCAB_SIZE_KEY: None,
        PAIR_WITH_KEY: None,
        NOTES_KEY: "",
    }
    with pytest.raises(ValueError):
        load_tokenizer(row)


def test_tiktoken_count_uses_ordinary_encode() -> None:
    import tiktoken

    from hebtax.tokenizers import load_tokenizer

    row = _row_by_id(O200K_ID)
    adapter = load_tokenizer(row)
    encoding = tiktoken.get_encoding(row[SOURCE_KEY])
    texts = (PROBE_EN, SPECIAL_SPELLING)
    counts = adapter.count(list(texts))
    for index, text in enumerate(texts):
        ordinary = encoding.encode_ordinary(text)
        assert counts[index] == len(ordinary)


def test_every_registry_row_constructs() -> None:
    from hebtax.tokenizers import load_tokenizer

    rows = _load_rows()
    assert rows
    for row in rows:
        adapter = load_tokenizer(row)
        assert adapter.meta()[ID_KEY] == row[ID_KEY]


def test_hf_load_does_not_call_model_info() -> None:
    import huggingface_hub

    from hebtax.tokenizers import load_tokenizer

    def boom(repo_id, *args, **kwargs):
        raise AssertionError(f"model_info called for {repo_id}")

    original = huggingface_hub.model_info
    huggingface_hub.model_info = boom
    try:
        for row in _load_rows():
            if row[LOADER_KEY] != LOADER_HF:
                continue
            load_tokenizer(row)
    finally:
        huggingface_hub.model_info = original


def test_llama_decode_keeps_spaces_before_punctuation() -> None:
    from hebtax.protocol import normalize_sentence, round_trip_matches
    from hebtax.tokenizers import load_tokenizer

    adapter = load_tokenizer(_row_by_id(LLAMA_ID))
    normalized = normalize_sentence(HEBREW_SPACED)
    decoded = adapter.decode(adapter.encode(normalized))
    assert round_trip_matches(normalized, decoded)
    assert decoded == HEBREW_SPACED or normalize_sentence(decoded) == HEBREW_SPACED


def test_tiktoken_encode_equals_ordinary() -> None:
    import tiktoken

    from hebtax.tokenizers import load_tokenizer

    row = _row_by_id(O200K_ID)
    adapter = load_tokenizer(row)
    encoding = tiktoken.get_encoding(row[SOURCE_KEY])
    assert adapter.encode(SPECIAL_SPELLING) == encoding.encode_ordinary(
        SPECIAL_SPELLING
    )


def test_decode_keeps_bos_text() -> None:
    from hebtax.tokenizers import load_tokenizer

    adapter = load_tokenizer(_row_by_id(MISTRAL_ID))
    decoded = adapter.decode([MISTRAL_BOS_ID])
    assert MISTRAL_BOS_TEXT in decoded


def test_meta_vocab_size_and_library_versions() -> None:
    from hebtax.tokenizers import load_tokenizer

    for row in _load_rows():
        meta = load_tokenizer(row).meta()
        assert meta[VOCAB_SIZE_KEY] == row[VOCAB_SIZE_KEY]
        versions = meta[LIBRARY_VERSIONS_KEY]
        assert versions[LIBRARY_TRANSFORMERS]
        assert versions[LIBRARY_TIKTOKEN]


def test_short_hf_revision_refused() -> None:
    import pytest

    from hebtax.tokenizers import load_tokenizer

    row = dict(_row_by_id(MISTRAL_ID))
    row[REVISION_KEY] = row[REVISION_KEY][:SHORT_REVISION_LEN]
    with pytest.raises(ValueError, match="40-hex SHA"):
        load_tokenizer(row)
