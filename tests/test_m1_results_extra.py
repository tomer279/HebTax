"""Number checks for the M1 results document.

The first four tests need only committed files. The last one compares
every table cell with ``artifacts/m1_final/`` and is skipped on a clone
that does not have that gitignored folder.

Tests
-----
test_ratio_matches_token_columns
    Claim-table R equals tokens_he / tokens_en, inside its CI.
test_verdicts_follow_the_intervals
    H1, H3, and pair verdicts follow the CI printed beside them.
test_section_verdict_lines
    H1-H3 are stated as confirmed and H4 as not applicable.
test_guesses_match_protocol
    The guess column equals ``docs/PROTOCOL.md``.
test_tables_match_claim_folder
    Each displayed cell equals the CSV value at the displayed precision.
"""

RESULTS_DOC_PARTS = ("docs", "m1_results.md")
PROTOCOL_DOC_PARTS = ("docs", "PROTOCOL.md")
CLAIM_DIR_PARTS = ("artifacts", "m1_final")
TABLE_NAME = "table_m1.csv"
PAIRS_NAME = "pairs_m1.csv"
ABLATIONS_NAME = "ablations_m1.csv"
CLAIM_HEADING = "Claim table"
INTERNAL_HEADING = "Language-internal metrics"
PAIRS_HEADING = "Pair table"
GUESSES_HEADING = "Guesses versus measured R"
PROTOCOL_GUESSES_HEADING = "Guesses"
ROUND_TRIP_HEADING = "Round-trip failures"
ABLATIONS_HEADING = "Ablations"
H1_HEADING = "H1"
H2_HEADING = "H2"
H3_HEADING = "H3"
H4_HEADING = "H4"
NOT_APPLICABLE = "not applicable"
CONFIRMED = "confirmed"
H4_ID_PREFIX = "dictalm_3_0"
N_REGISTRY = 12
N_H1 = 8
N_H3 = 6
N_PAIRS = 10
RATIO_ABS = 1e-6
DELTA_ABS = 2e-6
DISPLAY_ABS = 5.1e-7
ID_COLUMN = 0
RIGHT_ID_COLUMN = 1
TOKENS_HE_COLUMN = 1
TOKENS_EN_COLUMN = 2
RATIO_COLUMN = 3
RATIO_CI_LOW_COLUMN = 4
RATIO_CI_HIGH_COLUMN = 5
H1_CI_LOW_COLUMN = 1
H1_CI_HIGH_COLUMN = 2
H1_VERDICT_COLUMN = 3
H3_CI_LOW_COLUMN = 2
H3_CI_HIGH_COLUMN = 3
H3_VERDICT_COLUMN = 4
PAIR_KIND_COLUMN = 2
PAIR_R_LEFT_COLUMN = 3
PAIR_R_RIGHT_COLUMN = 4
PAIR_DELTA_COLUMN = 5
PAIR_CI_LOW_COLUMN = 6
PAIR_CI_HIGH_COLUMN = 7
PAIR_VALUE_START = 3
PAIR_VALUE_END = 11
GUESS_COLUMN = 1
MEASURED_COLUMN = 2
NFD_START = 1
NFD_END = 3
GERESH_START = 3
GERESH_END = 5
CLAIM_COLUMNS = (
    "tokens_he",
    "tokens_en",
    "R",
    "R_ci_low",
    "R_ci_high",
    "median_sentence_R",
    "iqr_sentence_R",
)
INTERNAL_COLUMNS = (
    "tokens_per_word_he",
    "tokens_per_word_en",
    "chars_per_token_he",
    "chars_per_token_en",
    "bytes_per_token_he",
    "bytes_per_token_en",
    "split_word_share_he",
    "split_word_share_en",
    "unk_rate_he",
    "unk_rate_en",
    "byte_fallback_rate_he",
    "byte_fallback_rate_en",
)
ROUND_TRIP_COLUMNS = ("round_trip_fail_he", "round_trip_fail_en")
PAIR_COLUMNS = (
    "R_left",
    "R_right",
    "delta_R",
    "delta_ci_low",
    "delta_ci_high",
    "win_rate",
    "tie_rate",
    "loss_rate",
)
H1_CSV_COLUMNS = ("R_ci_low", "R_ci_high")
H3_CSV_COLUMNS = ("delta_ci_low", "delta_ci_high")
ABLATION_CSV_COLUMNS = ("R", "delta_R")
CLAIM_TABLE_CHECKS = (
    (CLAIM_HEADING, CLAIM_COLUMNS),
    (INTERNAL_HEADING, INTERNAL_COLUMNS),
    (ROUND_TRIP_HEADING, ROUND_TRIP_COLUMNS),
    (H1_HEADING, H1_CSV_COLUMNS),
)


def _repo_path(path_cls, parts):
    """Return a repo path. The path may be absent on a clean clone.

    Parameters
    ----------
    path_cls : type
        ``pathlib.Path``.
    parts : tuple[str, ...]
        Path parts relative to the repository root.

    Returns
    -------
    Path
        Absolute path.
    """
    return path_cls(__file__).resolve().parent.parent.joinpath(*parts)


def _require_file(path):
    """Return ``path`` after checking that the file exists.

    Parameters
    ----------
    path : Path
        File that the test must read.

    Returns
    -------
    Path
        The same path.

    Raises
    ------
    AssertionError
        The file is missing.
    """
    if not path.is_file():
        raise AssertionError(f"missing {path}")
    return path


def _sections(path):
    """Return the text of each ``##`` section, keyed by heading.

    Parameters
    ----------
    path : Path
        Markdown file.

    Returns
    -------
    dict[str, str]
        Heading to section body.
    """
    text = path.read_text(encoding="utf-8")
    parts = text.split("\n## ")
    sections = {}
    for part in parts[1:]:
        heading, body = part.split("\n", 1)
        sections[heading] = body
    return sections


def _rows(section):
    """Return table body rows as lists of cells without backticks.

    Parameters
    ----------
    section : str
        One markdown section.

    Returns
    -------
    list[list[str]]
        Body rows, skipping the header and the separator.
    """
    lines = [line for line in section.splitlines() if line.startswith("|")]
    header_rows = 2
    return [
        [cell.strip().strip("`") for cell in line.strip("|").split("|")]
        for line in lines[header_rows:]
    ]


def _csv_rows(csv_module, path):
    """Return CSV rows from one claim-folder file.

    Parameters
    ----------
    csv_module : module
        The ``csv`` module.
    path : Path
        CSV path.

    Returns
    -------
    list[dict[str, str]]
        Rows keyed by column name.
    """
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv_module.DictReader(handle))


def _assert_cells(cells, columns, source):
    """Assert displayed cells equal CSV values at displayed precision.

    Parameters
    ----------
    cells : list[str]
        Displayed numeric cells.
    columns : tuple[str, ...]
        CSV column names, same order as ``cells``.
    source : dict[str, str]
        One CSV row.
    """
    assert len(cells) == len(columns)
    for cell, column in zip(cells, columns):
        tolerance = DISPLAY_ABS if "." in cell else 0
        assert abs(float(cell) - float(source[column])) <= tolerance, column


def test_ratio_matches_token_columns() -> None:
    import pytest
    from pathlib import Path

    path = _require_file(_repo_path(Path, RESULTS_DOC_PARTS))
    rows = _rows(_sections(path)[CLAIM_HEADING])
    assert len(rows) == N_REGISTRY
    for row in rows:
        tokens_he = int(row[TOKENS_HE_COLUMN])
        tokens_en = int(row[TOKENS_EN_COLUMN])
        ratio = float(row[RATIO_COLUMN])
        low = float(row[RATIO_CI_LOW_COLUMN])
        high = float(row[RATIO_CI_HIGH_COLUMN])
        assert ratio == pytest.approx(tokens_he / tokens_en, abs=RATIO_ABS)
        assert low <= ratio <= high


def test_verdicts_follow_the_intervals() -> None:
    import pytest
    from pathlib import Path

    from hebtax.metrics import verdict_delta, verdict_ratio

    path = _require_file(_repo_path(Path, RESULTS_DOC_PARTS))
    sections = _sections(path)
    h1_rows = _rows(sections[H1_HEADING])
    h3_rows = _rows(sections[H3_HEADING])
    pair_rows = _rows(sections[PAIRS_HEADING])
    assert (len(h1_rows), len(h3_rows), len(pair_rows)) == (
        N_H1,
        N_H3,
        N_PAIRS,
    )
    for row in h1_rows:
        expected = verdict_ratio(
            float(row[H1_CI_LOW_COLUMN]),
            float(row[H1_CI_HIGH_COLUMN]),
        )
        assert row[H1_VERDICT_COLUMN] == expected
    for row in h3_rows:
        expected = verdict_delta(
            float(row[H3_CI_LOW_COLUMN]),
            float(row[H3_CI_HIGH_COLUMN]),
        )
        assert row[H3_VERDICT_COLUMN] == expected
    for row in pair_rows:
        left = float(row[PAIR_R_LEFT_COLUMN])
        right = float(row[PAIR_R_RIGHT_COLUMN])
        delta = float(row[PAIR_DELTA_COLUMN])
        assert delta == pytest.approx(left - right, abs=DELTA_ABS)
        if row[ID_COLUMN].startswith(H4_ID_PREFIX):
            assert row[-1] == NOT_APPLICABLE
        else:
            expected = verdict_delta(
                float(row[PAIR_CI_LOW_COLUMN]),
                float(row[PAIR_CI_HIGH_COLUMN]),
            )
            assert row[-1] == expected


def test_section_verdict_lines() -> None:
    from pathlib import Path

    path = _require_file(_repo_path(Path, RESULTS_DOC_PARTS))
    sections = _sections(path)
    for label in (H1_HEADING, H2_HEADING, H3_HEADING):
        assert f"{label} verdict: {CONFIRMED}" in sections[label]
    assert f"{H4_HEADING} verdict: {NOT_APPLICABLE}" in sections[H4_HEADING]


def test_guesses_match_protocol() -> None:
    from pathlib import Path

    results_path = _require_file(_repo_path(Path, RESULTS_DOC_PARTS))
    protocol_path = _require_file(_repo_path(Path, PROTOCOL_DOC_PARTS))
    protocol_rows = _rows(_sections(protocol_path)[PROTOCOL_GUESSES_HEADING])
    guesses = {row[ID_COLUMN]: row[GUESS_COLUMN] for row in protocol_rows}
    sections = _sections(results_path)
    measured = {
        row[ID_COLUMN]: row[RATIO_COLUMN]
        for row in _rows(sections[CLAIM_HEADING])
    }
    rows = _rows(sections[GUESSES_HEADING])
    assert {row[ID_COLUMN]: row[GUESS_COLUMN] for row in rows} == guesses
    assert {row[ID_COLUMN]: row[MEASURED_COLUMN] for row in rows} == measured


def test_tables_match_claim_folder() -> None:
    import csv
    from pathlib import Path

    import pytest

    claim_dir = _repo_path(Path, CLAIM_DIR_PARTS)
    if not claim_dir.is_dir():
        pytest.skip("claim folder is local only")
    results_path = _require_file(_repo_path(Path, RESULTS_DOC_PARTS))
    sections = _sections(results_path)
    table = {
        row["id"]: row
        for row in _csv_rows(csv, claim_dir.joinpath(TABLE_NAME))
    }
    for name, columns in CLAIM_TABLE_CHECKS:
        rows = _rows(sections[name])
        expected = [
            key
            for key, row in table.items()
            if name != H1_HEADING or not row["pair_with"]
        ]
        assert [row[ID_COLUMN] for row in rows] == expected
        value_end = len(columns) + 1
        for row in rows:
            cells = row[TOKENS_HE_COLUMN:value_end]
            _assert_cells(cells, columns, table[row[ID_COLUMN]])
    pairs = {
        (row["left_id"], row["right_id"]): row
        for row in _csv_rows(csv, claim_dir.joinpath(PAIRS_NAME))
    }
    pair_rows = _rows(sections[PAIRS_HEADING])
    pair_keys = {
        (row[ID_COLUMN], row[RIGHT_ID_COLUMN])
        for row in pair_rows
    }
    assert pair_keys == set(pairs)
    for row in pair_rows:
        source = pairs[(row[ID_COLUMN], row[RIGHT_ID_COLUMN])]
        assert (row[PAIR_KIND_COLUMN], row[-1]) == (
            source["kind"],
            source["verdict"],
        )
        _assert_cells(
            row[PAIR_VALUE_START:PAIR_VALUE_END],
            PAIR_COLUMNS,
            source,
        )
    for row in _rows(sections[H3_HEADING]):
        source = pairs[(row[ID_COLUMN], row[RIGHT_ID_COLUMN])]
        _assert_cells(
            row[H3_CI_LOW_COLUMN:H3_VERDICT_COLUMN],
            H3_CSV_COLUMNS,
            source,
        )
    ablations = {
        (row["id"], row["ablation"]): row
        for row in _csv_rows(csv, claim_dir.joinpath(ABLATIONS_NAME))
    }
    ablation_rows = _rows(sections[ABLATIONS_HEADING])
    assert [row[ID_COLUMN] for row in ablation_rows] == list(table)
    for row in ablation_rows:
        tokenizer_id = row[ID_COLUMN]
        _assert_cells(
            row[NFD_START:NFD_END],
            ABLATION_CSV_COLUMNS,
            ablations[tokenizer_id, "nfd"],
        )
        _assert_cells(
            row[GERESH_START:GERESH_END],
            ABLATION_CSV_COLUMNS,
            ablations[tokenizer_id, "geresh"],
        )
