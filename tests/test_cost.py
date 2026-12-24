"""Cost-model tests for M2 WP2.3.

The tests call ``hebtax.cost`` on hand-computed numbers and on temporary
price YAML. They do not load a checkpoint, open FLORES, or use the
network.

Tests
-----
test_workload_cost_hand_case
    1e6 input tokens at $2/MTok plus 1e6 output tokens at $8/MTok: ``$10``.
test_hebrew_tokens_scale_by_ratio
    400 English-equivalent tokens and ``R = 1.5``: ``600``.
test_price_file_requires_date_and_source
    A YAML missing ``read_date``, then a YAML missing ``source_url``,
    raises.
test_non_parallel_ratio_refused
    Two same-length count arrays with different ids raise.
"""

HAND_INPUT_TOKENS = 1_000_000
HAND_OUTPUT_TOKENS = 1_000_000
HAND_INPUT_PRICE = 2.0
HAND_OUTPUT_PRICE = 8.0
HAND_COST_USD = 10.0
ENGLISH_EQUIVALENT_TOKENS = 400
RATIO = 1.5
HEBREW_TOKENS = 600
READ_DATE = "2026-12-24"
CURRENCY_USD = "USD"
API_MODEL = "gpt-4.1"
TOKENIZER_ID = "o200k_base"
INPUT_PER_MILLION = 2.0
OUTPUT_PER_MILLION = 8.0
SOURCE_URL = "https://developers.openai.com/api/docs/pricing"
CONTEXT_WINDOW = 1047576
IDS_LEFT = ("s1", "s2")
IDS_RIGHT = ("t1", "t2")
TOKENS_LEFT = (2, 2)
TOKENS_RIGHT = (1, 3)
MISSING_DATE_MARK = "read_date"
MISSING_SOURCE_MARK = "source_url"


def _model_row(include_source: bool) -> dict:
    """Return one price-file model row.

    Parameters
    ----------
    include_source : bool
        False omits ``source_url``.

    Returns
    -------
    dict
        Model mapping.
    """
    row = {
        "api_model": API_MODEL,
        "tokenizer_id": TOKENIZER_ID,
        "input_per_million": INPUT_PER_MILLION,
        "output_per_million": OUTPUT_PER_MILLION,
        "context_window": CONTEXT_WINDOW,
    }
    if include_source:
        row["source_url"] = SOURCE_URL
    return row


def _price_document(include_date: bool, include_source: bool) -> dict:
    """Return a price-file mapping with optional required fields.

    Parameters
    ----------
    include_date : bool
        False omits ``read_date``.
    include_source : bool
        False omits ``source_url`` on the model row.

    Returns
    -------
    dict
        Price-file mapping.
    """
    document = {
        "currency": CURRENCY_USD,
        "models": [_model_row(include_source)],
    }
    if include_date:
        document["read_date"] = READ_DATE
    return document


def _write_yaml(yaml_module, path, document) -> None:
    """Write one YAML document.

    Parameters
    ----------
    yaml_module : module
        The ``yaml`` module.
    path : Path
        Destination file.
    document : dict
        Mapping to dump.
    """
    path.write_text(
        yaml_module.safe_dump(document, sort_keys=False),
        encoding="utf-8",
    )


def test_workload_cost_hand_case() -> None:
    from hebtax.cost import workload_cost

    cost = workload_cost(
        HAND_INPUT_TOKENS,
        HAND_OUTPUT_TOKENS,
        HAND_INPUT_PRICE,
        HAND_OUTPUT_PRICE,
    )
    assert cost == HAND_COST_USD


def test_hebrew_tokens_scale_by_ratio() -> None:
    from hebtax.cost import hebrew_tokens

    tokens = hebrew_tokens(ENGLISH_EQUIVALENT_TOKENS, RATIO)
    assert tokens == HEBREW_TOKENS


def test_price_file_requires_date_and_source() -> None:
    from pathlib import Path
    from tempfile import TemporaryDirectory

    import pytest
    import yaml

    from hebtax.cost import load_prices

    with TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        missing_date = tmp_path.joinpath("missing_date.yaml")
        missing_source = tmp_path.joinpath("missing_source.yaml")
        _write_yaml(
            yaml,
            missing_date,
            _price_document(False, True),
        )
        _write_yaml(
            yaml,
            missing_source,
            _price_document(True, False),
        )
        with pytest.raises(ValueError, match=MISSING_DATE_MARK):
            load_prices(missing_date)
        with pytest.raises(ValueError, match=MISSING_SOURCE_MARK):
            load_prices(missing_source)


def test_non_parallel_ratio_refused() -> None:
    import pytest

    from hebtax.cost import parallel_ratio_paired

    with pytest.raises(ValueError):
        parallel_ratio_paired(
            IDS_LEFT,
            TOKENS_LEFT,
            IDS_RIGHT,
            TOKENS_RIGHT,
        )
