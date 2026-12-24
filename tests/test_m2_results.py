"""Claim-checklist tests for the M2 results document.

The tests read ``docs/m2_results.md`` and the price file named in
``configs/m2.yaml``. They stay offline and do not open FLORES, load a
checkpoint, or use the network.

Tests
-----
test_results_states_output_assumption
    The doc labels the Hebrew output-ratio assumption.
test_results_states_price_date
    The price file ``read_date`` appears in the results doc.
"""

RESULTS_DOC_PARTS = ("docs", "m2_results.md")
M2_YAML_PARTS = ("configs", "m2.yaml")
PRICES_KEY = "prices"
READ_DATE_KEY = "read_date"
OUTPUT_ASSUMPTION = (
    "hebrew output tokens = english-equivalent output tokens × R"
)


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
        Full ``docs/m2_results.md`` contents.
    """
    path = _repo_path(path_cls, RESULTS_DOC_PARTS)
    return path.read_text(encoding="utf-8")


def _price_read_date(path_cls, yaml_module):
    """Return ``read_date`` from the price file named in ``m2.yaml``.

    Parameters
    ----------
    path_cls : type
        ``pathlib.Path``.
    yaml_module : module
        The ``yaml`` module.

    Returns
    -------
    str
        ISO date string.

    Raises
    ------
    AssertionError
        ``m2.yaml``, the price file, or ``read_date`` is missing.
    """
    config_path = _repo_path(path_cls, M2_YAML_PARTS)
    config = yaml_module.safe_load(config_path.read_text(encoding="utf-8"))
    prices_text = config.get(PRICES_KEY)
    if not isinstance(prices_text, str) or not prices_text:
        raise AssertionError("m2.yaml is missing prices")
    prices_path = path_cls(__file__).resolve().parent.parent.joinpath(
        prices_text,
    )
    if not prices_path.is_file():
        raise AssertionError(f"missing {prices_path}")
    document = yaml_module.safe_load(prices_path.read_text(encoding="utf-8"))
    if not isinstance(document, dict):
        raise AssertionError("price file must be a mapping")
    read_date = document.get(READ_DATE_KEY)
    if read_date is None:
        raise AssertionError("price file is missing read_date")
    return str(read_date)


def test_results_states_output_assumption() -> None:
    from pathlib import Path

    text = _results_text(Path)
    assert OUTPUT_ASSUMPTION in text


def test_results_states_price_date() -> None:
    from pathlib import Path

    import yaml

    text = _results_text(Path)
    read_date = _price_read_date(Path, yaml)
    assert read_date in text
