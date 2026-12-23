"""End-to-end M1 runner tests on a fake tokenizer.

The fake maps one character to one token, so the expected numbers are
countable by hand. The tests do not open FLORES, load a checkpoint, or
use the network.

Tests
-----
test_full_run_numbers
    A two-sentence fake run writes the claim R, pair deltas, H3 set,
    H4 verdicts, NFD ablation, and ablation-change counts.
test_smoke_forces_dev_and_the_smoke_folder
    ``--smoke`` loads ``dev`` and writes the smoke folder.
test_smoke_never_touches_a_frozen_claim_folder
    ``--smoke --output-dir`` aimed at a claim folder leaves that folder
    unchanged.
test_failed_write_does_not_freeze_the_folder
    A figure write failure leaves no ``table_m1.csv``.
test_load_failure_is_a_skip_row
    ``OSError``, ``ValueError``, and ``Exception`` become skip rows.
test_overlap_counts_partial_tokens
    A token that covers two words increments both overlap counts.
test_join_sorts_keeps_sides_and_refuses_duplicates
    Join sorts by id, keeps both texts, and refuses duplicate ids.
test_load_uses_the_pin_and_requires_both_configs
    Load passes the pinned revision and refuses a missing config.
"""

H3_NEWER = ("o200k_base", "gemma3_4b", "mistral_small_3_1")
H3_OLDER = ("cl100k_base", "mistral_7b_v0_1")
O200K_ID = "o200k_base"
GEMMA_ID = "gemma3_4b"
CL100K_ID = "cl100k_base"
DICTALM_2_ID = "dictalm_2_0"
DICTALM_3_MARK = "dictalm_3_0"
CLAIM_DIR_NAME = "claim"
SMOKE_DIR_NAME = "smoke"
TABLE_NAME = "table_m1.csv"
PAIRS_NAME = "pairs_m1.csv"
ABLATIONS_NAME = "ablations_m1.csv"
META_NAME = "run_meta.json"
N_REGISTRY_ROWS = 12
CL100K_TOKENS_HE = 14
CL100K_TOKENS_EN = 22
CL100K_R = CL100K_TOKENS_HE / CL100K_TOKENS_EN
NFD_TOKENS_EN = 23
NFD_R = CL100K_TOKENS_HE / NFD_TOKENS_EN
SPLIT_SHARE_ALL = 1.0
ROUND_TRIP_OK = 0
GEMMA_ROUND_TRIP_FAIL_HE = 2
O200K_DELTA_R = CL100K_R
WIN_RATE_NONE = 0
LOSS_RATE_ALL = 1
VERDICT_REJECTED = "rejected"
VERDICT_H4 = "not applicable"
ABLATION_NFD = "nfd"
HEBREW_REPEAT = 2
LATIN_REPEAT = 1
ROW_ID_FIRST = 1
ROW_ID_SECOND = 2
TEXT_HE_FIRST = " שלום רב "
TEXT_EN_FIRST = "hi you all"
TEXT_HE_SECOND = "ג׳ון בא"
TEXT_EN_SECOND = "John is caf\u00e9"
JOIN_ID_LOW = 1
JOIN_ID_HIGH = 2
CONFIG_FLAG = "--config"
SMOKE_FLAG = "--smoke"
OUTPUT_FLAG = "--output-dir"
LOAD_ERRORS = ("OSError", "ValueError", "Exception")
DISK_FULL = "disk full"
BROKEN_FILE = "broken file"
MISSING_CONFIG = "eng_Latn"
PIN_CALLS = 3
PARTIAL_SENTENCE = "ab cd"
PARTIAL_OFFSETS = ((0, 1), (1, 4), (4, 5))
PARTIAL_OVERLAP = [2, 2]


def _root(path_cls):
    """Return the repository root.

    Parameters
    ----------
    path_cls : type
        ``pathlib.Path``.

    Returns
    -------
    Path
        Absolute repository root.
    """
    return path_cls(__file__).resolve().parent.parent


def _rows():
    """Return the two fake parallel sentences.

    Returns
    -------
    list[dict]
        Joined rows with ``id``, ``text_he``, and ``text_en``.
    """
    return [
        {
            "id": ROW_ID_FIRST,
            "text_he": TEXT_HE_FIRST,
            "text_en": TEXT_EN_FIRST,
        },
        {
            "id": ROW_ID_SECOND,
            "text_he": TEXT_HE_SECOND,
            "text_en": TEXT_EN_SECOND,
        },
    ]


class _FakeBackend:
    """One token per character, repeated on Hebrew text.

    Parameters
    ----------
    repeat : int
        Copies of each character when the text contains a Hebrew letter.
    lossy : bool
        When true, decode appends ``x`` so the round trip fails.

    Methods
    -------
    convert_ids_to_tokens
        Map ids back to characters.
    """

    unk_token_id = None

    def __init__(self, repeat: int, lossy: bool) -> None:
        """Store the repeat count and the lossy flag.

        Parameters
        ----------
        repeat : int
            Hebrew character repeat.
        lossy : bool
            Whether decode is lossy.
        """
        self.repeat = repeat
        self.lossy = lossy

    def _times(self, text):
        """Return the per-character repeat for ``text``.

        Parameters
        ----------
        text : str
            Sentence or decoded string.

        Returns
        -------
        int
            ``repeat`` for Hebrew text, otherwise 1.
        """
        if any("א" <= char <= "ת" for char in text):
            return self.repeat
        return LATIN_REPEAT

    def _ids(self, text):
        """Return one id per character, repeated on Hebrew text.

        Parameters
        ----------
        text : str
            Sentence to encode.

        Returns
        -------
        list[int]
            Token ids.
        """
        times = self._times(text)
        ids = []
        for char in text:
            ids.extend([ord(char)] * times)
        return ids

    def __call__(self, texts, **_kwargs):
        """Return ids and one-character offsets for a batch.

        Parameters
        ----------
        texts : list[str]
            Sentences to encode.

        Returns
        -------
        dict
            ``input_ids`` and ``offset_mapping``.
        """
        offsets = []
        input_ids = []
        for text in texts:
            times = self._times(text)
            input_ids.append(self._ids(text))
            offsets.append([
                (index, index + 1)
                for index in range(len(text))
                for _ in range(times)
            ])
        return {"input_ids": input_ids, "offset_mapping": offsets}

    def convert_ids_to_tokens(self, ids):
        """Return one character piece per id.

        Parameters
        ----------
        ids
            Token ids.

        Returns
        -------
        list[str]
            Character pieces.
        """
        return [chr(token_id) for token_id in ids]


class _FakeAdapter:
    """Adapter surface used by the runner.

    Parameters
    ----------
    repeat : int
        Hebrew character repeat.
    lossy : bool
        Whether decode is lossy.

    Methods
    -------
    count
        Token counts for a batch.
    decode
        Decode ids back to text.
    """

    def __init__(self, repeat=LATIN_REPEAT, lossy=False) -> None:
        """Store a fake HF backend.

        Parameters
        ----------
        repeat : int
            Hebrew character repeat.
        lossy : bool
            Whether decode is lossy.
        """
        self._row = {"loader": "hf"}
        self._backend = _FakeBackend(repeat, lossy)

    def count(self, texts):
        """Return token counts for ``texts``.

        Parameters
        ----------
        texts : list[str]
            Sentences to encode.

        Returns
        -------
        list[int]
            Counts in the same order.
        """
        return [len(self._backend._ids(text)) for text in texts]

    def decode(self, ids):
        """Decode ids, optionally appending a mismatch character.

        Parameters
        ----------
        ids
            Token ids.

        Returns
        -------
        str
            Decoded text.
        """
        text = "".join(chr(token_id) for token_id in ids)
        text = text[:: self._backend._times(text)]
        if self._backend.lossy:
            return text + "x"
        return text


def _load_runner(importlib_util, path_cls):
    """Load ``scripts/run_m1_counts.py`` as a module.

    Parameters
    ----------
    importlib_util : module
        ``importlib.util``.
    path_cls : type
        ``pathlib.Path``.

    Returns
    -------
    module
        Runner module.
    """
    path = _root(path_cls).joinpath("scripts", "run_m1_counts.py")
    spec = importlib_util.spec_from_file_location("m1_runner", path)
    module = importlib_util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _patch_runner(runner, monkeypatch, tmp_path, path_cls):
    """Point the runner at fake data and fake tokenizers.

    Parameters
    ----------
    runner : module
        Loaded runner module.
    monkeypatch
        Pytest monkeypatch fixture.
    tmp_path : Path
        Temporary directory.
    path_cls : type
        ``pathlib.Path``.
    """
    runner.splits = []

    def load_split(_manifest, split):
        runner.splits.append(split)
        return _rows()

    def load_fake(row):
        repeat = HEBREW_REPEAT if row["id"] == O200K_ID else LATIN_REPEAT
        lossy = row["id"] == GEMMA_ID
        return _FakeAdapter(repeat=repeat, lossy=lossy)

    monkeypatch.setattr(runner, "load_parallel_split", load_split)
    monkeypatch.setattr(
        runner,
        "SMOKE_DIR",
        tmp_path.joinpath(SMOKE_DIR_NAME),
    )
    monkeypatch.setattr(runner, "load_tokenizer", load_fake)


def _run(runner, monkeypatch, sys_module, path_cls, args):
    """Call ``runner.main`` with ``configs/m1.yaml`` and extra args.

    Parameters
    ----------
    runner : module
        Loaded runner module.
    monkeypatch
        Pytest monkeypatch fixture.
    sys_module : module
        The ``sys`` module.
    path_cls : type
        ``pathlib.Path``.
    args : tuple
        Extra CLI arguments.
    """
    config = _root(path_cls).joinpath("configs", "m1.yaml")
    argv = ["run", CONFIG_FLAG, str(config), *args]
    monkeypatch.setattr(sys_module, "argv", argv)
    runner.main()


def _prepared_runner(monkeypatch, tmp_path):
    """Return a runner module patched for a fake end-to-end run.

    Parameters
    ----------
    monkeypatch
        Pytest monkeypatch fixture.
    tmp_path : Path
        Temporary directory.

    Returns
    -------
    module
        Patched runner module.
    """
    import importlib.util
    from pathlib import Path

    runner = _load_runner(importlib.util, Path)
    _patch_runner(runner, monkeypatch, tmp_path, Path)
    return runner


def test_full_run_numbers(monkeypatch, tmp_path) -> None:
    import json
    import sys
    from pathlib import Path

    import pandas as pd
    import pytest

    runner = _prepared_runner(monkeypatch, tmp_path)
    out = tmp_path.joinpath(CLAIM_DIR_NAME)
    _run(runner, monkeypatch, sys, Path, (OUTPUT_FLAG, str(out)))
    table = pd.read_csv(out.joinpath(TABLE_NAME)).set_index("id")
    assert len(table) == N_REGISTRY_ROWS
    row = table.loc[CL100K_ID]
    assert (row.tokens_he, row.tokens_en) == (
        CL100K_TOKENS_HE,
        CL100K_TOKENS_EN,
    )
    assert row.R == pytest.approx(CL100K_R)
    assert row.split_word_share_he == SPLIT_SHARE_ALL
    assert (row.round_trip_fail_he, row.round_trip_fail_en) == (
        ROUND_TRIP_OK,
        ROUND_TRIP_OK,
    )
    assert table.loc[GEMMA_ID].round_trip_fail_he == GEMMA_ROUND_TRIP_FAIL_HE
    pairs = pd.read_csv(out.joinpath(PAIRS_NAME))
    h3 = pairs[pairs.kind == "h3"]
    expected_h3 = {
        (newer, older) for newer in H3_NEWER for older in H3_OLDER
    }
    assert set(zip(h3.left_id, h3.right_id)) == expected_h3
    assert (pairs.delta_R == pairs.R_left - pairs.R_right).all()
    first = h3[h3.left_id == O200K_ID].iloc[0]
    assert first.delta_R == pytest.approx(O200K_DELTA_R)
    assert (first.win_rate, first.loss_rate, first.verdict) == (
        WIN_RATE_NONE,
        LOSS_RATE_ALL,
        VERDICT_REJECTED,
    )
    verdicts = pairs[pairs.kind == "pair_with"].set_index("left_id").verdict
    assert (verdicts.filter(like=DICTALM_3_MARK) == VERDICT_H4).all()
    assert verdicts[DICTALM_2_ID] != VERDICT_H4
    nfd = pd.read_csv(out.joinpath(ABLATIONS_NAME)).query(
        "ablation == 'nfd'"
    )
    assert nfd.set_index("id").R[CL100K_ID] == pytest.approx(NFD_R)
    meta = json.loads(out.joinpath(META_NAME).read_text(encoding="utf-8"))
    assert meta["ablation_changed_sentences"] == {
        "nfd": {"he": 0, "en": 1},
        "geresh": {"he": 1, "en": 0},
    }


def test_smoke_forces_dev_and_the_smoke_folder(monkeypatch, tmp_path) -> None:
    import sys
    from pathlib import Path

    runner = _prepared_runner(monkeypatch, tmp_path)
    _run(runner, monkeypatch, sys, Path, (SMOKE_FLAG,))
    assert runner.splits == ["dev"]
    smoke_table = tmp_path.joinpath(SMOKE_DIR_NAME, TABLE_NAME)
    assert smoke_table.is_file()


def test_smoke_never_touches_a_frozen_claim_folder(
    monkeypatch,
    tmp_path,
) -> None:
    import sys
    from pathlib import Path

    runner = _prepared_runner(monkeypatch, tmp_path)
    out = tmp_path.joinpath(CLAIM_DIR_NAME)
    _run(runner, monkeypatch, sys, Path, (OUTPUT_FLAG, str(out)))
    before = out.joinpath(META_NAME).read_bytes()
    try:
        _run(
            runner,
            monkeypatch,
            sys,
            Path,
            (SMOKE_FLAG, OUTPUT_FLAG, str(out)),
        )
    except SystemExit:
        pass
    assert out.joinpath(META_NAME).read_bytes() == before


def test_failed_write_does_not_freeze_the_folder(
    monkeypatch,
    tmp_path,
) -> None:
    import sys
    from pathlib import Path

    import pytest

    runner = _prepared_runner(monkeypatch, tmp_path)

    def fail(*_args):
        raise OSError(DISK_FULL)

    monkeypatch.setattr(runner, "write_figures", fail)
    with pytest.raises(OSError):
        _run(
            runner,
            monkeypatch,
            sys,
            Path,
            (OUTPUT_FLAG, str(tmp_path.joinpath(CLAIM_DIR_NAME))),
        )
    table_path = tmp_path.joinpath(CLAIM_DIR_NAME, TABLE_NAME)
    assert not table_path.exists()


def _raise_load(error, row):
    """Raise ``error`` for Gemma and return a fake adapter otherwise.

    Parameters
    ----------
    error : type
        Exception type to raise.
    row : dict
        Registry row.

    Returns
    -------
    _FakeAdapter
        Fake adapter for every id except Gemma.
    """
    if row["id"] == GEMMA_ID:
        raise error(BROKEN_FILE)
    return _FakeAdapter()


def test_load_failure_is_a_skip_row(monkeypatch, tmp_path) -> None:
    import sys
    from pathlib import Path

    import pandas as pd

    errors = {
        "OSError": OSError,
        "ValueError": ValueError,
        "Exception": Exception,
    }
    for name in LOAD_ERRORS:
        runner = _prepared_runner(monkeypatch, tmp_path)
        error = errors[name]

        def load(row, chosen=error):
            return _raise_load(chosen, row)

        monkeypatch.setattr(runner, "load_tokenizer", load)
        out = tmp_path.joinpath(CLAIM_DIR_NAME + name)
        _run(runner, monkeypatch, sys, Path, (OUTPUT_FLAG, str(out)))
        table = pd.read_csv(out.joinpath(TABLE_NAME)).set_index("id")
        assert len(table) == N_REGISTRY_ROWS
        assert bool(table.skipped[GEMMA_ID])
        assert pd.isna(table.R[GEMMA_ID])
        pairs = pd.read_csv(out.joinpath(PAIRS_NAME))
        assert GEMMA_ID not in set(pairs.left_id)


def test_overlap_counts_partial_tokens(monkeypatch, tmp_path) -> None:
    runner = _prepared_runner(monkeypatch, tmp_path)
    assert runner._overlap_counts(
        PARTIAL_SENTENCE,
        PARTIAL_OFFSETS,
    ) == PARTIAL_OVERLAP


def test_join_sorts_keeps_sides_and_refuses_duplicates() -> None:
    import pytest

    from hebtax.data import join_parallel

    hebrew = [
        {"id": JOIN_ID_HIGH, "text": "ב"},
        {"id": JOIN_ID_LOW, "text": "א"},
    ]
    english = [
        {"id": JOIN_ID_LOW, "text": "a"},
        {"id": JOIN_ID_HIGH, "text": "b"},
    ]
    assert join_parallel(hebrew, english) == [
        {"id": JOIN_ID_LOW, "text_he": "א", "text_en": "a"},
        {"id": JOIN_ID_HIGH, "text_he": "ב", "text_en": "b"},
    ]
    with pytest.raises(ValueError, match="duplicate"):
        join_parallel(hebrew + hebrew[:1], english)


def test_load_uses_the_pin_and_requires_both_configs(monkeypatch) -> None:
    import datasets
    from pathlib import Path

    import pytest

    from hebtax import data

    calls = []
    files = ["devtest/heb_Hebr.parquet", "devtest/eng_Latn.parquet"]

    class _Api:
        """Hub client that records the revision and returns ``files``."""

        def list_repo_files(self, _repo, repo_type, revision):
            """Return the current fake file list.

            Parameters
            ----------
            repo_type
                Unused dataset repo type.
            revision
                Requested dataset revision.

            Returns
            -------
            list[str]
                Fake Hub paths.
            """
            calls.append(revision)
            return files

    def load_dataset(_repo, config, split, revision=None):
        calls.append(revision)
        return [{"id": JOIN_ID_LOW, "text": config}]

    monkeypatch.setattr(data, "HfApi", _Api)
    monkeypatch.setattr(datasets, "load_dataset", load_dataset)
    manifest = data.load_data_config(
        Path(__file__).resolve().parent.parent.joinpath(
            "configs",
            "data.yaml",
        )
    )
    revision = manifest["parallel"]["revision"]
    assert data.load_parallel_split(manifest, "devtest") == [
        {"id": JOIN_ID_LOW, "text_he": "heb_Hebr", "text_en": "eng_Latn"},
    ]
    assert calls == [revision] * PIN_CALLS
    files.pop()
    with pytest.raises(ValueError, match=MISSING_CONFIG):
        data.load_parallel_split(manifest, "devtest")
