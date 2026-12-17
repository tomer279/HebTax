"""Load every registry tokenizer and write the pair-check record.

The script is the online check. It encodes the six probe sentences and
discards the token ids after comparing them. It does not open FLORES and
it does not rewrite ``configs/tokenizers.yaml``.

Functions
---------
load_rows
    Read the tokenizer registry.
open_tokenizer
    Load one Hugging Face or tiktoken tokenizer.
vocab_size_of
    String-set length for Hugging Face, ``n_vocab`` for tiktoken.
string_set
    Vocab strings for a Hugging Face tokenizer.
compare_ids
    Diff one adapted tokenizer against one base.
format_pair
    One summary line for a pair.
pair_records
    Records for every non-null ``pair_with``.
report_qwen
    Compare the provisional Qwen2.5 row with Qwen3, when the row exists.
main
    Load, print, and write ``configs/pair_check.yaml``.
"""

import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
# shortcut: src is inserted because this file is run directly; remove once the package install is the run path.
sys.path.insert(0, str(ROOT / "src"))

LOADER_HF = "hf"
LOADER_TIKTOKEN = "tiktoken"
ADD_SPECIAL_TOKENS = False
PAIRS_KEY = "pairs"
QWEN_PROVISIONAL_ID = "qwen2_5_1_5b"
QWEN_REFERENCE_ID = "qwen3_1_7b"
PROBE_HE = (
    "הילד הלך לבית הספר.",
    "והילדים כבר חזרו.",
    "ג'ון אמר \"שלום\".",
)
PROBE_EN = (
    "The child went to school.",
    "And the children already returned.",
    "John said \"hello\".",
)
PROBE_SENTENCES = PROBE_HE + PROBE_EN


def load_rows(path: Path) -> list[dict]:
    """Load the ``tokenizers`` list from the registry.

    Parameters
    ----------
    path : Path
        Path to ``configs/tokenizers.yaml``.

    Returns
    -------
    list[dict]
        Registry rows.

    Raises
    ------
    SystemExit
        The document is not a mapping or ``tokenizers`` is not a list.
    """
    document = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(document, dict):
        raise SystemExit("registry document must be a mapping")
    rows = document.get("tokenizers")
    if not isinstance(rows, list):
        raise SystemExit("tokenizers must be a list")
    return rows


def open_tokenizer(row: dict):
    """Load the tokenizer named by one registry row.

    Parameters
    ----------
    row : dict
        A registry row with ``loader`` and ``source``.

    Returns
    -------
    object
        A Hugging Face tokenizer or a tiktoken encoding.

    Raises
    ------
    SystemExit
        ``loader`` is neither ``hf`` nor ``tiktoken``.
    """
    loader = row["loader"]
    if loader == LOADER_TIKTOKEN:
        import tiktoken

        return tiktoken.get_encoding(row["source"])
    if loader == LOADER_HF:
        from transformers import AutoTokenizer

        return AutoTokenizer.from_pretrained(
            row["source"],
            revision=row["revision"],
            local_files_only=True,
        )
    raise SystemExit(f"unsupported loader: {loader}")


def control_strings(tokenizer) -> set[str]:
    """Return every added-token string on a Hugging Face tokenizer.

    Parameters
    ----------
    tokenizer
        A loaded Hugging Face tokenizer.

    Returns
    -------
    set[str]
        ``content`` of every ``added_tokens_decoder`` entry. The ``special``
        flag is ignored.
    """
    decoder = getattr(tokenizer, "added_tokens_decoder", None) or {}
    return {token.content for token in decoder.values()}


def string_set(tokenizer) -> set[str]:
    """Return the vocab strings of a Hugging Face tokenizer.

    Parameters
    ----------
    tokenizer
        A loaded Hugging Face tokenizer.

    Returns
    -------
    set[str]
        Keys of ``get_vocab`` plus any added-token strings.
    """
    strings = set(tokenizer.get_vocab())
    extra = getattr(tokenizer, "added_tokens_encoder", None) or {}
    strings.update(extra)
    return strings


def vocab_size_of(row: dict, tokenizer) -> int:
    """Return the registry vocab size for a loaded tokenizer.

    Parameters
    ----------
    row : dict
        Registry row. The ``loader`` selects the size definition.
    tokenizer
        Value returned by ``open_tokenizer`` for that row.

    Returns
    -------
    int
        ``n_vocab`` for tiktoken, otherwise the string-set length.
    """
    if row["loader"] == LOADER_TIKTOKEN:
        return tokenizer.n_vocab
    return len(string_set(tokenizer))


def _encode_probes(tokenizer) -> list[list[int]]:
    """Encode the six probe sentences and return the id lists.

    Parameters
    ----------
    tokenizer
        A Hugging Face tokenizer.

    Returns
    -------
    list[list[int]]
        One id list per probe, in probe order.
    """
    return [
        tokenizer.encode(sentence, add_special_tokens=ADD_SPECIAL_TOKENS)
        for sentence in PROBE_SENTENCES
    ]


def compare_ids(adapted_id: str, base_id: str, loaded: dict) -> dict:
    """Diff one adapted tokenizer against one base tokenizer.

    Parameters
    ----------
    adapted_id : str
        Registry id of the adapted row.
    base_id : str
        Registry id of the base row.
    loaded : dict
        Tokenizers keyed by registry id.

    Returns
    -------
    dict
        One pair-check record. Probe token ids are not stored.
    """
    from hebtax.pairs import diff_vocab, regular_vocab_match, vocabs_match

    adapted = loaded[adapted_id]
    base = loaded[base_id]
    adapted_strings = string_set(adapted)
    base_strings = string_set(base)
    control = control_strings(adapted) | control_strings(base)
    diff = diff_vocab(base_strings, adapted_strings, control)
    probes_equal = _encode_probes(loaded[base_id]) == _encode_probes(
        loaded[adapted_id]
    )
    record = {
        "id": adapted_id,
        "pair_with": base_id,
        "base_vocab_size": len(base_strings),
        "adapted_vocab_size": len(adapted_strings),
        "added": diff.added,
        "removed": diff.removed,
        "added_hebrew_letter": diff.added_hebrew_letter,
        "added_niqqud": diff.added_niqqud,
        "added_control": diff.added_control,
        "removed_control": diff.removed_control,
        "probe_encodes_equal": probes_equal,
        "identical": vocabs_match(diff, probes_equal),
        "identical_regular": regular_vocab_match(diff, probes_equal),
    }
    return record


def format_pair(record: dict) -> str:
    """Format one pair record as a single summary line.

    Parameters
    ----------
    record : dict
        A record returned by ``compare_ids``.

    Returns
    -------
    str
        Sizes, counts, and whether the pair is identical.
    """
    probes = "probes equal" if record["probe_encodes_equal"] else "probes differ"
    verdict = "identical" if record["identical"] else "differ"
    regular = (
        "regular identical"
        if record["identical_regular"]
        else "regular differ"
    )
    return (
        f"{record['id']} vs {record['pair_with']}: "
        f"base_vocab_size {record['base_vocab_size']}, "
        f"adapted_vocab_size {record['adapted_vocab_size']}, "
        f"added {record['added']}, removed {record['removed']}, "
        f"added_control {record['added_control']}, "
        f"removed_control {record['removed_control']}, "
        f"hebrew {record['added_hebrew_letter']}, "
        f"niqqud {record['added_niqqud']}, "
        f"{probes}, {verdict}, {regular}"
    )


def pair_records(rows: list[dict], loaded: dict) -> list[dict]:
    """Build a record for every row whose ``pair_with`` is set.

    Parameters
    ----------
    rows : list[dict]
        Registry rows, in registry order.
    loaded : dict
        Tokenizers keyed by registry id.

    Returns
    -------
    list[dict]
        Pair-check records.

    Raises
    ------
    SystemExit
        A paired row is not a Hugging Face tokenizer.
    """
    rows_by_id = {row["id"]: row for row in rows}
    records = []
    for row in rows:
        base_id = row["pair_with"]
        if base_id is None:
            continue
        base_row = rows_by_id[base_id]
        if row["loader"] != LOADER_HF or base_row["loader"] != LOADER_HF:
            raise SystemExit(f"{row['id']} pair check expects loader hf")
        record = compare_ids(row["id"], base_id, loaded)
        print(format_pair(record), flush=True)
        records.append(record)
    return records


def report_qwen(rows: list[dict], loaded: dict) -> None:
    """Print the Qwen2.5 versus Qwen3 line when the provisional row exists.

    Parameters
    ----------
    rows : list[dict]
        Registry rows.
    loaded : dict
        Tokenizers keyed by registry id.
    """
    ids = {row["id"] for row in rows}
    if QWEN_PROVISIONAL_ID not in ids or QWEN_REFERENCE_ID not in ids:
        return
    record = compare_ids(QWEN_PROVISIONAL_ID, QWEN_REFERENCE_ID, loaded)
    decision = "drop" if record["identical_regular"] else "keep"
    print(f"{format_pair(record)}, decision {decision}", flush=True)


def load_all(rows: list[dict]) -> dict:
    """Load every registry row and print its vocab size.

    Parameters
    ----------
    rows : list[dict]
        Registry rows.

    Returns
    -------
    dict
        Tokenizers keyed by registry id.
    """
    loaded = {}
    for row in rows:
        tokenizer = open_tokenizer(row)
        loaded[row["id"]] = tokenizer
        size = vocab_size_of(row, tokenizer)
        print(f"{row['id']}: vocab_size {size}", flush=True)
    return loaded


def main() -> None:
    """Load the registry, print the summary lines, and write the pair check."""
    rows = load_rows(ROOT / "configs" / "tokenizers.yaml")
    loaded = load_all(rows)
    records = pair_records(rows, loaded)
    report_qwen(rows, loaded)
    out = ROOT / "configs" / "pair_check.yaml"
    text = yaml.safe_dump(
        {PAIRS_KEY: records},
        sort_keys=False,
        allow_unicode=True,
    )
    out.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
