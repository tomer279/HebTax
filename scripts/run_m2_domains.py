"""Count M2 domain passages and write language-internal artifacts.

The runner reads accepted passages from ``data/m2/``, normalizes, encodes,
and writes domain tables. It does not compute a Hebrew/English ratio.
``--smoke`` writes ``artifacts/m2_smoke/`` from at most 8 passages per
domain. WP2.3 adds cost tables; this WP writes domain artifacts only.

Functions
---------
main
    Parse arguments, refuse illegal runs, count, and write artifacts.
"""

import argparse
import json
import re
import subprocess
import sys
import time
import unicodedata
from importlib.metadata import version
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
# shortcut: src is inserted because this file is run directly; remove once the package install is the run path.
sys.path.insert(0, str(ROOT / "src"))

from hebtax.metrics import (  # noqa: E402
    chars_per_token,
    niqqud_multiplier,
    split_word_share,
    tokens_per_char,
    tokens_per_word,
)
from hebtax.protocol import (  # noqa: E402
    ADD_SPECIAL_TOKENS,
    normalize_sentence,
    round_trip_matches,
    split_words,
)
from hebtax.report import (  # noqa: E402
    write_counts_parquet,
    write_domains,
    write_run_meta,
)
from hebtax.tokenizers import load_tokenizer  # noqa: E402

HF_REVISION_PATTERN = re.compile(r"^[0-9a-f]{40}$")
LOADER_HF = "hf"
LOADER_TIKTOKEN = "tiktoken"
TABLE_NAME = "domains_m2.csv"
COUNTS_NAME = "counts_per_passage.parquet"
META_NAME = "run_meta.json"
SMOKE_DIR = ROOT.joinpath("artifacts", "m2_smoke")
PASSAGE_DIR = ROOT.joinpath("data", "m2")
FETCH_COUNTS_NAME = "fetch_counts.json"
SMOKE_PASSAGES = 8
NIQQUD_DOMAIN = "niqqud"
ENCYCLOPEDIC_DOMAIN = "encyclopedic"
NIQQUD_SUFFIX = "_niqqud"
PUNCT_CATEGORY_PREFIX = "P"
DOMAINS = (
    "encyclopedic",
    "news",
    "legal",
    "medical",
    "conversational",
    "code_mixed",
    "niqqud",
)
LIBRARY_NAMES = (
    "transformers",
    "tiktoken",
    "datasets",
    "numpy",
    "pandas",
    "matplotlib",
)
METRIC_KEYS = (
    "n_passages",
    "tokens",
    "chars",
    "words",
    "tokens_per_char",
    "tokens_per_word",
    "chars_per_token",
    "split_word_share",
    "round_trip_fail",
    "offset_align_fail",
    "niqqud_multiplier",
)


def _load_yaml(path: Path) -> dict:
    """Return a YAML mapping.

    Parameters
    ----------
    path : Path
        YAML file.

    Returns
    -------
    dict
        Parsed document.

    Raises
    ------
    SystemExit
        The document is not a mapping.
    """
    document = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(document, dict):
        raise SystemExit(f"{path} must be a mapping")
    return document


def _resolve(path_text: str) -> Path:
    """Return an absolute path, relative to the repo root when needed.

    Parameters
    ----------
    path_text : str
        Config path.

    Returns
    -------
    Path
        Absolute path.
    """
    path = Path(path_text)
    if path.is_absolute():
        return path
    return ROOT.joinpath(path)


def _refuse_unpinned(rows) -> None:
    """Exit when an HF revision is not a 40-hex SHA.

    Parameters
    ----------
    rows
        Registry rows.

    Raises
    ------
    SystemExit
        An ``hf`` revision is unpinned.
    """
    for row in rows:
        if row.get("loader") != LOADER_HF:
            continue
        revision = row.get("revision")
        if not isinstance(revision, str) or HF_REVISION_PATTERN.fullmatch(
            revision
        ) is None:
            raise SystemExit(
                f"{row.get('id')}: hf revision is not a 40-hex SHA"
            )


def _parse_args():
    """Return parsed command-line arguments.

    Returns
    -------
    argparse.Namespace
        ``config``, ``smoke``, and ``output_dir``.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--output-dir")
    return parser.parse_args()


def _output_dir(args, config: dict) -> Path:
    """Return the artifact directory for this run.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed flags.
    config : dict
        ``m2.yaml`` mapping.

    Returns
    -------
    Path
        Output directory.
    """
    if args.smoke:
        return SMOKE_DIR
    if args.output_dir:
        return Path(args.output_dir)
    return _resolve(config["output_dir"])


def _is_punct(char: str) -> bool:
    """Return whether ``char`` is Unicode punctuation.

    Parameters
    ----------
    char : str
        One character.

    Returns
    -------
    bool
        True when the category starts with ``P``.
    """
    return unicodedata.category(char).startswith(PUNCT_CATEGORY_PREFIX)


def word_spans(sentence: str) -> list[tuple[int, int]]:
    """Return character spans of ``split_words`` words.

    Parameters
    ----------
    sentence : str
        Normalized sentence.

    Returns
    -------
    list[tuple[int, int]]
        Half-open spans, one per word.
    """
    spans = []
    index = 0
    length = len(sentence)
    while index < length:
        if sentence[index].isspace() or _is_punct(sentence[index]):
            index += 1
            continue
        start = index
        last = index
        index += 1
        while index < length and not sentence[index].isspace():
            if not _is_punct(sentence[index]):
                last = index
            index += 1
        spans.append((start, last + 1))
    return spans


def _offsets_align(sentence: str, offsets, n_ids: int) -> bool:
    """Return whether offsets can be used for split-word share.

    Parameters
    ----------
    sentence : str
        Normalized sentence.
    offsets
        Sequence of ``(start, end)`` pairs, or ``None``.
    n_ids : int
        Token count.

    Returns
    -------
    bool
        True when offsets are in range and aligned to the ids.
    """
    if offsets is None or len(offsets) != n_ids:
        return False
    previous = 0
    for start, end in offsets:
        if start < 0 or end < start or end > len(sentence):
            return False
        if start < previous:
            return False
        previous = start
    return True


def _char_span_for_bytes(sentence: str, start_b: int, end_b: int):
    """Return the character span covering a UTF-8 byte range.

    Parameters
    ----------
    sentence : str
        Normalized sentence.
    start_b : int
        Inclusive byte start.
    end_b : int
        Exclusive byte end.

    Returns
    -------
    tuple[int, int]
        Half-open character span.
    """
    if start_b == end_b:
        char_index = 0
        pos = 0
        for char in sentence:
            if pos >= start_b:
                break
            pos += len(char.encode("utf-8"))
            char_index += 1
        return char_index, char_index
    start_c = None
    end_c = 0
    pos = 0
    for index, char in enumerate(sentence):
        width = len(char.encode("utf-8"))
        char_start = pos
        char_end = pos + width
        if char_end > start_b and char_start < end_b:
            if start_c is None:
                start_c = index
            end_c = index + 1
        pos = char_end
    if start_c is None:
        return 0, 0
    return start_c, end_c


def _tiktoken_offsets(adapter, ids, sentence: str):
    """Return tiktoken offsets from token bytes, or ``None``.

    Parameters
    ----------
    adapter
        Loaded tokenizer adapter.
    ids : list[int]
        Token ids.
    sentence : str
        Normalized sentence.

    Returns
    -------
    list[tuple[int, int]] or None
        Character offsets, or ``None`` when the bytes do not rebuild
        the sentence.
    """
    pieces = [
        adapter._backend.decode_single_token_bytes(token_id)
        for token_id in ids
    ]
    if b"".join(pieces) != sentence.encode("utf-8"):
        return None
    offsets = []
    byte_pos = 0
    for piece in pieces:
        start_b = byte_pos
        byte_pos += len(piece)
        offsets.append(_char_span_for_bytes(sentence, start_b, byte_pos))
    return offsets


def _hf_batch(adapter, texts):
    """Return HF ids and offset maps for one batch.

    Parameters
    ----------
    adapter
        Loaded tokenizer adapter.
    texts : list[str]
        Normalized sentences.

    Returns
    -------
    tuple[list[list[int]], list]
        Ids and offset maps.
    """
    # shortcut: adapter has no public batch-id or offset API, WP1.4 leaves
    # tokenizers.py unchanged; upgrade if those methods are added.
    encoded = adapter._backend(
        texts,
        add_special_tokens=ADD_SPECIAL_TOKENS,
        padding=False,
        return_offsets_mapping=True,
    )
    ids = [[int(token_id) for token_id in row] for row in encoded["input_ids"]]
    raw_offsets = encoded.get("offset_mapping")
    offsets = []
    if raw_offsets is None:
        return ids, [None] * len(texts)
    for row in raw_offsets:
        offsets.append([(int(start), int(end)) for start, end in row])
    for row_ids, row in zip(ids, offsets):
        pieces = adapter._backend.convert_ids_to_tokens(row_ids)
        for index, piece in enumerate(pieces):
            if piece == "\u2581":
                start, _end = row[index]
                row[index] = (start, start)
    return ids, offsets


def _tiktoken_batch(adapter, texts):
    """Return tiktoken ids and byte offsets for one batch.

    Parameters
    ----------
    adapter
        Loaded tokenizer adapter.
    texts : list[str]
        Normalized sentences.

    Returns
    -------
    tuple[list[list[int]], list]
        Ids and offset maps.
    """
    encode_batch = getattr(adapter._backend, "encode_ordinary_batch", None)
    if encode_batch is None:
        ids = [adapter.encode(text) for text in texts]
    else:
        ids = [[int(token_id) for token_id in row] for row in encode_batch(texts)]
    offsets = [
        _tiktoken_offsets(adapter, row, text)
        for row, text in zip(ids, texts)
    ]
    return ids, offsets


def encode_passages(adapter, texts):
    """Encode passages and return ids plus offsets.

    Parameters
    ----------
    adapter
        Loaded tokenizer adapter.
    texts : list[str]
        Normalized passages.

    Returns
    -------
    tuple[list[list[int]], list]
        Ids and offset maps.
    """
    if not texts:
        return [], []
    if adapter._row["loader"] == LOADER_TIKTOKEN:
        return _tiktoken_batch(adapter, texts)
    return _hf_batch(adapter, texts)


def _overlap_counts(sentence: str, offsets) -> list[int]:
    """Return per-word token overlap counts.

    Parameters
    ----------
    sentence : str
        Normalized sentence.
    offsets
        Token offsets.

    Returns
    -------
    list[int]
        Overlap count for each word.
    """
    spans = word_spans(sentence)
    counts = []
    for word_start, word_end in spans:
        overlap = 0
        for start, end in offsets:
            if start == end:
                continue
            piece = sentence[start:end]
            if piece and all(_is_punct(char) or char.isspace() for char in piece):
                continue
            if start < word_end and end > word_start:
                overlap += 1
        counts.append(overlap)
    if len(counts) != len(split_words(sentence)):
        return []
    return counts


def _empty_metrics() -> dict:
    """Return empty metric cells for a skipped row.

    Returns
    -------
    dict
        Metric keys mapped to ``None``.
    """
    return {key: None for key in METRIC_KEYS}


def _git_meta() -> tuple[str, bool]:
    """Return git hash and dirty flag.

    Returns
    -------
    tuple[str, bool]
        ``HEAD`` hash and whether the tree is dirty.
    """
    hash_run = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    dirty_run = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    return hash_run.stdout.strip(), bool(dirty_run.stdout.strip())


def _read_jsonl(path: Path) -> list[dict]:
    """Return JSON objects from a local jsonl file.

    Parameters
    ----------
    path : Path
        Passage file written by WP2.1.

    Returns
    -------
    list[dict]
        Passage rows.
    """
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line:
            rows.append(json.loads(line))
    return rows


def _fetch_counts() -> dict:
    """Return WP2.1 accepted counts and skip reasons.

    Returns
    -------
    dict
        Domain mapping, or empty when the file is absent.
    """
    path = PASSAGE_DIR.joinpath(FETCH_COUNTS_NAME)
    if not path.is_file():
        return {}
    document = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(document, dict):
        return {}
    return document


def _normalize_passages(rows, smoke: bool) -> list[dict]:
    """Return normalized passages, optionally truncated for smoke.

    Parameters
    ----------
    rows : list[dict]
        Cached passage rows.
    smoke : bool
        True to keep at most ``SMOKE_PASSAGES`` rows.

    Returns
    -------
    list[dict]
        Rows with normalized ``text``.
    """
    chosen = rows[:SMOKE_PASSAGES] if smoke else rows
    accepted = []
    for row in chosen:
        text = normalize_sentence(row["text"])
        if not text:
            continue
        item = dict(row)
        item["text"] = text
        accepted.append(item)
    return accepted


def _load_domains(smoke: bool) -> tuple[dict, dict]:
    """Return passages and skip reasons for every domain.

    Parameters
    ----------
    smoke : bool
        True to keep at most 8 passages per domain.

    Returns
    -------
    tuple[dict, dict]
        Domain to passages, and domain to skip reason.

    Raises
    ------
    SystemExit
        A passage file is missing without a WP2.1 skip reason, or its
        length differs from the WP2.1 accepted count.
    """
    fetch = _fetch_counts()
    passages = {}
    skipped = {}
    for domain in DOMAINS:
        path = PASSAGE_DIR.joinpath(domain + ".jsonl")
        if not path.is_file():
            reason = fetch.get(domain, {}).get("skipped")
            if not reason:
                raise SystemExit(
                    f"missing {path}, and WP2.1 recorded no skip reason"
                )
            skipped[domain] = reason
            passages[domain] = []
            continue
        cached = _read_jsonl(path)
        expected = fetch.get(domain, {}).get("accepted")
        if len(cached) != expected:
            raise SystemExit(
                f"{path.name} has {len(cached)} passages, "
                f"{FETCH_COUNTS_NAME} says {expected}"
            )
        passages[domain] = _normalize_passages(cached, smoke)
        if not passages[domain]:
            skipped[domain] = "no accepted passages"
    return passages, skipped


def _count_passages(adapter, passages) -> dict:
    """Return language-internal totals for one tokenizer and domain.

    Parameters
    ----------
    adapter
        Loaded tokenizer adapter.
    passages : list[dict]
        Normalized passages.

    Returns
    -------
    dict
        Counts, rates, and per-passage token counts.
    """
    ids_list, offsets_list = encode_passages(
        adapter,
        [row["text"] for row in passages],
    )
    totals = {
        "tokens": 0,
        "words": 0,
        "chars": 0,
        "round_trip_fail": 0,
        "align_fail": 0,
    }
    overlap_counts = []
    by_id = {}
    for row, ids, offsets in zip(passages, ids_list, offsets_list):
        by_id[row["id"]] = len(ids)
        totals["tokens"] += len(ids)
        totals["words"] += len(split_words(row["text"]))
        totals["chars"] += len(row["text"])
        if not round_trip_matches(row["text"], adapter.decode(ids)):
            totals["round_trip_fail"] += 1
        overlaps = []
        if _offsets_align(row["text"], offsets, len(ids)):
            overlaps = _overlap_counts(row["text"], offsets)
        if overlaps:
            overlap_counts.extend(overlaps)
        else:
            totals["align_fail"] += 1
    share = split_word_share(overlap_counts) if overlap_counts else None
    return {
        "by_id": by_id,
        "n_passages": len(passages),
        "tokens": totals["tokens"],
        "chars": totals["chars"],
        "words": totals["words"],
        "tokens_per_char": tokens_per_char(totals["tokens"], totals["chars"]),
        "tokens_per_word": tokens_per_word(totals["tokens"], totals["words"]),
        "chars_per_token": chars_per_token(totals["chars"], totals["tokens"]),
        "split_word_share": share,
        "round_trip_fail": totals["round_trip_fail"],
        "offset_align_fail": totals["align_fail"],
        "niqqud_multiplier": None,
    }


def _plain_id(passage_id: str) -> str:
    """Return the encyclopedic id paired with a niqqud id.

    Parameters
    ----------
    passage_id : str
        Niqqud passage id.

    Returns
    -------
    str
        Id without the ``_niqqud`` suffix when present.
    """
    if passage_id.endswith(NIQQUD_SUFFIX):
        return passage_id[: -len(NIQQUD_SUFFIX)]
    return passage_id


def _apply_niqqud_multiplier(payload: dict, plain_by_id: dict) -> None:
    """Set ``niqqud_multiplier`` from paired token sums.

    Parameters
    ----------
    payload : dict
        Niqqud count payload with ``by_id``.
    plain_by_id : dict
        Encyclopedic passage id to token count.

    Raises
    ------
    ValueError
        A niqqud passage has no plain partner.
    """
    niq_counts = []
    plain_counts = []
    for passage_id, token_count in payload["by_id"].items():
        plain_id = _plain_id(passage_id)
        if plain_id not in plain_by_id:
            raise ValueError(f"{passage_id} has no encyclopedic partner")
        niq_counts.append(token_count)
        plain_counts.append(plain_by_id[plain_id])
    if niq_counts:
        payload["niqqud_multiplier"] = niqqud_multiplier(
            niq_counts,
            plain_counts,
        )


def _skip_row(domain, row, reason: str) -> dict:
    """Return one skipped domain-table row.

    Parameters
    ----------
    domain : str
        Domain name.
    row : dict
        Registry row.
    reason : str
        Skip reason.

    Returns
    -------
    dict
        Domain-table mapping.
    """
    table_row = {
        "domain": domain,
        "id": row["id"],
        "family": row.get("family"),
        "pair_with": row.get("pair_with"),
        "skipped": True,
        "skip_reason": reason,
    }
    table_row.update(_empty_metrics())
    return table_row


def _metric_row(domain, row, payload: dict) -> dict:
    """Return one counted domain-table row.

    Parameters
    ----------
    domain : str
        Domain name.
    row : dict
        Registry row.
    payload : dict
        Count payload.

    Returns
    -------
    dict
        Domain-table mapping.
    """
    table_row = {
        "domain": domain,
        "id": row["id"],
        "family": row.get("family"),
        "pair_with": row.get("pair_with"),
        "skipped": False,
        "skip_reason": "",
    }
    for key in METRIC_KEYS:
        table_row[key] = payload[key]
    if domain != NIQQUD_DOMAIN:
        table_row["niqqud_multiplier"] = None
    return table_row


def _m1_git_hash(m1_table: Path) -> str | None:
    """Return the M1 claim git hash when ``run_meta.json`` is present.

    Parameters
    ----------
    m1_table : Path
        Path to ``table_m1.csv``.

    Returns
    -------
    str or None
        Git hash from the sibling metadata file.
    """
    meta_path = m1_table.parent.joinpath(META_NAME)
    if not meta_path.is_file():
        return None
    document = json.loads(meta_path.read_text(encoding="utf-8"))
    git_hash = document.get("git_hash")
    if isinstance(git_hash, str):
        return git_hash
    return None


def _domain_meta(passages, skipped, n_target: int) -> dict:
    """Return accepted count and shortfall per domain.

    Parameters
    ----------
    passages : dict
        Domain to passage rows.
    skipped : dict
        Domain to skip reason.
    n_target : int
        Target accepted count.

    Returns
    -------
    dict
        Domain metadata.
    """
    meta = {}
    for domain in DOMAINS:
        accepted = len(passages.get(domain, []))
        meta[domain] = {
            "accepted": accepted,
            "shortfall": n_target - accepted,
            "skipped": skipped.get(domain),
        }
    return meta


def _count_registry(rows, passages, domain_skips):
    """Count every loaded tokenizer on every domain.

    Parameters
    ----------
    rows
        Registry rows.
    passages : dict
        Domain to passage rows.
    domain_skips : dict
        Domain to skip reason.

    Returns
    -------
    tuple[list[dict], dict, list, dict]
        Table rows, parquet columns, tokenizer skips, revisions.
    """
    table_rows = []
    skipped = []
    revisions = {}
    count_columns = {"domain": [], "passage_id": []}
    passage_index = []
    for domain in DOMAINS:
        for passage in passages[domain]:
            passage_index.append((domain, passage["id"]))
            count_columns["domain"].append(domain)
            count_columns["passage_id"].append(passage["id"])
    for row in rows:
        tokenizer_id = row["id"]
        revisions[tokenizer_id] = row.get("revision")
        try:
            adapter = load_tokenizer(row)
        except Exception as exc:
            # Load boundary: a corrupt tokenizer file may raise a plain Exception.
            skipped.append({"id": tokenizer_id, "reason": str(exc)})
            for domain in DOMAINS:
                table_rows.append(_skip_row(domain, row, str(exc)))
            continue
        counted = {}
        for domain in DOMAINS:
            if domain in domain_skips:
                continue
            payload = _count_passages(adapter, passages[domain])
            counted[domain] = payload
        if NIQQUD_DOMAIN in counted and ENCYCLOPEDIC_DOMAIN in counted:
            _apply_niqqud_multiplier(
                counted[NIQQUD_DOMAIN],
                counted[ENCYCLOPEDIC_DOMAIN]["by_id"],
            )
        for domain in DOMAINS:
            if domain in counted:
                table_rows.append(_metric_row(domain, row, counted[domain]))
            else:
                table_rows.append(_skip_row(domain, row, domain_skips[domain]))
        token_counts = []
        for domain, passage_id in passage_index:
            token_counts.append(counted[domain]["by_id"][passage_id])
        count_columns[tokenizer_id] = token_counts
    return table_rows, count_columns, skipped, revisions


def main() -> None:
    """Run the M2 domain count and write the artifact folder."""
    started = time.perf_counter()
    args = _parse_args()
    config = _load_yaml(_resolve(args.config))
    registry = _load_yaml(_resolve(config["tokenizers"]))
    rows = registry.get("tokenizers")
    if not isinstance(rows, list):
        raise SystemExit("tokenizers must be a list")
    _refuse_unpinned(rows)
    output_dir = _output_dir(args, config)
    table_path = output_dir.joinpath(TABLE_NAME)
    if not args.smoke and table_path.is_file():
        raise SystemExit(f"{table_path} already exists")
    m1_table = _resolve(config["m1_table"])
    if not m1_table.is_file():
        raise SystemExit(f"missing M1 claim table {m1_table}")
    passages, domain_skips = _load_domains(args.smoke)
    table_rows, count_columns, skipped, revisions = _count_registry(
        rows,
        passages,
        domain_skips,
    )
    _write_artifacts(
        output_dir,
        table_path,
        table_rows,
        count_columns,
        {
            "config": config,
            "m1_table": m1_table,
            "passages": passages,
            "domain_skips": domain_skips,
            "skipped": skipped,
            "revisions": revisions,
            "started": started,
            "smoke": args.smoke,
        },
    )


def _write_artifacts(output_dir, table_path, table_rows, count_columns, run):
    """Write domain CSV, parquet, and metadata.

    Parameters
    ----------
    output_dir : Path
        Artifact directory.
    table_path : Path
        Destination for ``domains_m2.csv``.
    table_rows : list[dict]
        Domain-table rows.
    count_columns : dict
        Parquet columns.
    run : dict
        Config, passages, skips, revisions, and timing.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    write_counts_parquet(
        output_dir.joinpath(COUNTS_NAME),
        pd.DataFrame(count_columns),
    )
    git_hash, git_dirty = _git_meta()
    config = run["config"]
    data_manifest = _load_yaml(_resolve(config["data"]))
    n_target = SMOKE_PASSAGES if run["smoke"] else config["n_passages"]
    meta = {
        "git_hash": git_hash,
        "git_dirty": git_dirty,
        "python": sys.version,
        "library_versions": {name: version(name) for name in LIBRARY_NAMES},
        "seed": config["seed"],
        "n_passages_target": n_target,
        "domains": _domain_meta(
            run["passages"],
            run["domain_skips"],
            n_target,
        ),
        "source_pins": data_manifest.get("domains"),
        "native_pin": data_manifest.get("native"),
        "vocalizer_revision": data_manifest.get("domains", {}).get(
            "niqqud",
            {},
        ).get("revision"),
        "m1_git_hash": _m1_git_hash(run["m1_table"]),
        "price_file": config.get("prices"),
        "revisions": run["revisions"],
        "runtime_seconds": time.perf_counter() - run["started"],
        "skipped": run["skipped"],
        "domain_skips": run["domain_skips"],
    }
    write_run_meta(output_dir.joinpath(META_NAME), meta)
    write_domains(table_path, table_rows)
    print(f"wrote {output_dir} skipped={len(run['skipped'])}")
    for domain in DOMAINS:
        print(f"{domain} {len(run['passages'][domain])}")


if __name__ == "__main__":
    main()
