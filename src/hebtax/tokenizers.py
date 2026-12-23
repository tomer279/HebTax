"""Tokenizer adapters for Hugging Face and tiktoken registry rows.

The adapter encodes the string it is given. It does not normalize.

Exports
-------
load_tokenizer
    Build one adapter from a registry row.
TokenizerAdapter
    Encode, decode, count, and report pins for one loaded tokenizer.
"""

import re
from importlib.metadata import version

from hebtax.protocol import ADD_SPECIAL_TOKENS

LOADER_HF = "hf"
LOADER_TIKTOKEN = "tiktoken"
LOADER_API = "api"
HF_REVISION_PATTERN = re.compile(r"^[0-9a-f]{40}$")
LIBRARY_TRANSFORMERS = "transformers"
LIBRARY_TIKTOKEN = "tiktoken"
SKIP_SPECIAL_TOKENS = False
CLEAN_UP_TOKENIZATION_SPACES = False
PADDING = False


def _library_versions() -> dict[str, str]:
    """Return installed versions of the tokenizer libraries.

    Returns
    -------
    dict[str, str]
        ``transformers`` and ``tiktoken`` version strings.
    """
    return {
        LIBRARY_TRANSFORMERS: version(LIBRARY_TRANSFORMERS),
        LIBRARY_TIKTOKEN: version(LIBRARY_TIKTOKEN),
    }


def _require_text(text: object) -> str:
    """Return ``text`` when it is a string.

    Parameters
    ----------
    text : object
        Candidate sentence.

    Returns
    -------
    str
        The same string.

    Raises
    ------
    ValueError
        ``text`` is not a ``str``.
    """
    if not isinstance(text, str):
        raise ValueError("text must be a string")
    return text


def _require_texts(texts: object) -> list[str]:
    """Return ``texts`` when it is a list of strings.

    Parameters
    ----------
    texts : object
        Candidate batch.

    Returns
    -------
    list[str]
        The same list.

    Raises
    ------
    ValueError
        ``texts`` is not a list of strings.
    """
    if not isinstance(texts, list):
        raise ValueError("texts must be a list of strings")
    for text in texts:
        _require_text(text)
    return texts


def _token_id(value: object) -> int:
    """Return one token id as a Python ``int``.

    Parameters
    ----------
    value : object
        Candidate id. Booleans are rejected.

    Returns
    -------
    int
        The token id.

    Raises
    ------
    ValueError
        ``value`` is a bool or is not an integer.
    """
    if isinstance(value, bool):
        raise ValueError("token id must be an integer")
    if isinstance(value, int):
        return value
    try:
        converted = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("token id must be an integer") from exc
    if converted != value:
        raise ValueError("token id must be an integer")
    return converted


def _require_ids(ids: object) -> list[int]:
    """Return token ids as a list of Python ints.

    Parameters
    ----------
    ids : object
        Candidate id sequence.

    Returns
    -------
    list[int]
        Token ids in order.

    Raises
    ------
    ValueError
        ``ids`` is not a sequence of integers.
    """
    if isinstance(ids, (str, bytes)) or not hasattr(ids, "__iter__"):
        raise ValueError("ids must be a sequence of integers")
    return [_token_id(value) for value in ids]


def _int_ids(ids) -> list[int]:
    """Convert a backend id sequence to Python ints.

    Parameters
    ----------
    ids
        Ids returned by a tokenizer backend.

    Returns
    -------
    list[int]
        Token ids in order.
    """
    return [int(token_id) for token_id in ids]


def _hf_vocab_size(tokenizer) -> int:
    """Return the M0 Hugging Face vocab size.

    Parameters
    ----------
    tokenizer
        A loaded Hugging Face tokenizer.

    Returns
    -------
    int
        Length of ``get_vocab`` plus added-token strings.
    """
    strings = set(tokenizer.get_vocab())
    extra = getattr(tokenizer, "added_tokens_encoder", None) or {}
    strings.update(extra)
    return len(strings)


def _refuse_row(row: dict) -> None:
    """Refuse a registry row the adapter cannot load.

    Parameters
    ----------
    row : dict
        One tokenizer registry row.

    Raises
    ------
    ValueError
        The loader is ``api`` or unknown, or an ``hf`` revision is not a
        40-hex SHA.
    """
    loader = row.get("loader")
    tokenizer_id = row.get("id")
    if loader == LOADER_API:
        raise ValueError(f"{tokenizer_id}: loader api is refused")
    if loader not in (LOADER_HF, LOADER_TIKTOKEN):
        raise ValueError(f"{tokenizer_id}: unsupported loader: {loader}")
    if loader != LOADER_HF:
        return
    revision = row.get("revision")
    if not isinstance(revision, str) or HF_REVISION_PATTERN.fullmatch(revision) is None:
        raise ValueError(f"{tokenizer_id}: hf revision is not a 40-hex SHA")


def _load_backend(row: dict):
    """Load the backend named by a validated registry row.

    Parameters
    ----------
    row : dict
        One tokenizer registry row.

    Returns
    -------
    object
        A Hugging Face tokenizer or a tiktoken encoding.
    """
    if row["loader"] == LOADER_TIKTOKEN:
        import tiktoken

        return tiktoken.get_encoding(row["source"])
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer

    path = snapshot_download(
        row["source"],
        revision=row["revision"],
        local_files_only=True,
    )
    return AutoTokenizer.from_pretrained(path, local_files_only=True)


class TokenizerAdapter:
    """One loaded tokenizer with the M1 encode contract.

    The adapter encodes the string it is given. Special tokens stay out of
    ``encode`` and ``count``. ``decode`` leaves special-token text in the
    string.

    Parameters
    ----------
    row : dict
        Registry row used to load this tokenizer.
    backend : object
        Hugging Face tokenizer or tiktoken encoding.

    Attributes
    ----------
    encode, decode, count, meta
        Public methods listed below.
    """

    def __init__(self, row: dict, backend) -> None:
        """Store the registry row and the loaded backend.

        Parameters
        ----------
        row : dict
            Registry row used to load this tokenizer.
        backend : object
            Hugging Face tokenizer or tiktoken encoding.
        """
        self._row = row
        self._backend = backend

    def encode(self, text: str) -> list[int]:
        """Encode one string without special tokens.

        Parameters
        ----------
        text : str
            Sentence to encode. The caller normalizes.

        Returns
        -------
        list[int]
            Token ids in order.
        """
        sentence = _require_text(text)
        if self._row["loader"] == LOADER_TIKTOKEN:
            return _int_ids(self._backend.encode_ordinary(sentence))
        ids = self._backend.encode(
            sentence,
            add_special_tokens=ADD_SPECIAL_TOKENS,
        )
        return _int_ids(ids)

    def decode(self, ids: list[int]) -> str:
        """Decode token ids and keep special-token text.

        Parameters
        ----------
        ids : list[int]
            Token ids from ``encode``.

        Returns
        -------
        str
            Decoded text.
        """
        token_ids = _require_ids(ids)
        if self._row["loader"] == LOADER_TIKTOKEN:
            return self._backend.decode(token_ids)
        return self._backend.decode(
            token_ids,
            skip_special_tokens=SKIP_SPECIAL_TOKENS,
            clean_up_tokenization_spaces=CLEAN_UP_TOKENIZATION_SPACES,
        )

    def count(self, texts: list[str]) -> list[int]:
        """Return ``len(encode(text))`` for each string, same order.

        Parameters
        ----------
        texts : list[str]
            Sentences to encode.

        Returns
        -------
        list[int]
            Token counts in the same order as ``texts``.
        """
        batch = _require_texts(texts)
        if not batch:
            return []
        if self._row["loader"] == LOADER_TIKTOKEN:
            encode_batch = getattr(
                self._backend,
                "encode_ordinary_batch",
                None,
            )
            if encode_batch is None:
                return [len(self.encode(text)) for text in batch]
            return [len(ids) for ids in encode_batch(batch)]
        encoded = self._backend(
            batch,
            add_special_tokens=ADD_SPECIAL_TOKENS,
            padding=PADDING,
        )
        return [len(ids) for ids in encoded["input_ids"]]

    def meta(self) -> dict:
        """Return registry pins, vocab size, and library versions.

        Returns
        -------
        dict
            ``id``, ``loader``, ``source``, ``revision``, ``vocab_size``,
            and ``library_versions``.
        """
        loader = self._row["loader"]
        if loader == LOADER_TIKTOKEN:
            vocab_size = int(self._backend.n_vocab)
            revision = None
        else:
            vocab_size = _hf_vocab_size(self._backend)
            revision = self._row["revision"]
        return {
            "id": self._row["id"],
            "loader": loader,
            "source": self._row["source"],
            "revision": revision,
            "vocab_size": vocab_size,
            "library_versions": _library_versions(),
        }


def load_tokenizer(row: dict) -> TokenizerAdapter:
    """Build one adapter from a registry row.

    Parameters
    ----------
    row : dict
        One tokenizer registry row.

    Returns
    -------
    TokenizerAdapter
        Loaded adapter.

    Raises
    ------
    ValueError
        ``row`` is not a mapping, the loader is refused, or an ``hf``
        revision is not a 40-hex SHA.
    """
    if not isinstance(row, dict):
        raise ValueError("registry row must be a mapping")
    _refuse_row(row)
    return TokenizerAdapter(row, _load_backend(row))
