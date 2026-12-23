"""Pinned FLORES+ load, Hub config check, and parallel join on ``id``.

Native Wikipedia is not loaded. Sentence text stays in the caller.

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
"""

import yaml
from huggingface_hub import HfApi

CARD_COUNTS = {
    "devtest": 1012,
    "dev": 997,
}
ID_KEY = "id"
TEXT_KEY = "text"
TEXT_HE_KEY = "text_he"
TEXT_EN_KEY = "text_en"
PARALLEL_KEY = "parallel"
REPO_TYPE_DATASET = "dataset"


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
