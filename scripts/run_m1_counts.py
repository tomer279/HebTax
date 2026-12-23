"""Count FLORES+ tokens and write the M1 claim artifacts.

The runner normalizes, the adapter encodes, and the claim folder is
frozen once ``table_m1.csv`` exists. ``--smoke`` uses ``dev`` and does
not write ``artifacts/m1/``.

Functions
---------
main
    Parse arguments, refuse illegal runs, count, and write artifacts.
"""

import argparse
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

from hebtax.data import card_count, load_data_config, load_parallel_split  # noqa: E402
from hebtax.metrics import (  # noqa: E402
    bootstrap_delta_ci,
    bootstrap_ratio_ci,
    chars_per_token,
    delta_r,
    median_iqr,
    normalize_nfd,
    parallel_ratio,
    rate,
    replace_geresh,
    sentence_ratios,
    split_word_share,
    tokens_per_word,
    verdict_delta,
    win_tie_loss,
)
from hebtax.protocol import (  # noqa: E402
    ADD_SPECIAL_TOKENS,
    CLAIM_SPLIT,
    DEV_SPLIT,
    normalize_sentence,
    round_trip_matches,
    split_words,
)
from hebtax.report import (  # noqa: E402
    write_ablations,
    write_counts_parquet,
    write_figures,
    write_pairs,
    write_run_meta,
    write_table,
)
from hebtax.tokenizers import load_tokenizer  # noqa: E402

HF_REVISION_PATTERN = re.compile(r"^[0-9a-f]{40}$")
BYTE_FALLBACK_PATTERN = re.compile(r"^<0x[0-9A-Fa-f]{2}>$")
LOADER_HF = "hf"
LOADER_TIKTOKEN = "tiktoken"
TABLE_NAME = "table_m1.csv"
PAIRS_NAME = "pairs_m1.csv"
ABLATIONS_NAME = "ablations_m1.csv"
COUNTS_NAME = "counts_per_sentence.parquet"
META_NAME = "run_meta.json"
SMOKE_DIR = ROOT.joinpath("artifacts", "m1_smoke")
KIND_PAIR = "pair_with"
KIND_H3 = "h3"
VERDICT_H4 = "not applicable"
ABLATION_NFD = "nfd"
ABLATION_GERESH = "geresh"
H3_NEWER = ("o200k_base", "gemma3_4b", "mistral_small_3_1")
H3_OLDER = ("cl100k_base", "mistral_7b_v0_1")
LIBRARY_NAMES = (
    "transformers",
    "tiktoken",
    "datasets",
    "numpy",
    "pandas",
    "matplotlib",
)
PUNCT_CATEGORY_PREFIX = "P"
COUNT_SUFFIX_HE = "_he"
COUNT_SUFFIX_EN = "_en"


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
        ``m1.yaml`` mapping.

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

    The span runs from the first kept character through the last kept
    character, including internal punctuation that ``split_words`` drops.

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
    """Return tiktoken offsets from token-byte prefixes, or ``None``.

    A token that splits a UTF-8 character covers that whole character.
    Prefix decode is not used: a partial character becomes U+FFFD and
    would drop every Hebrew sentence.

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
    """Return tiktoken ids and prefix offsets for one batch.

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


def encode_language(adapter, texts):
    """Encode one language batch and return ids plus offsets.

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
    if not texts:
        return [], []
    if adapter._row["loader"] == LOADER_TIKTOKEN:
        return _tiktoken_batch(adapter, texts)
    return _hf_batch(adapter, texts)


def _pieces(adapter, ids) -> list[str]:
    """Return vocab pieces for ``ids``.

    Parameters
    ----------
    adapter
        Loaded tokenizer adapter.
    ids : list[int]
        Token ids.

    Returns
    -------
    list[str]
        Piece strings.
    """
    if adapter._row["loader"] == LOADER_TIKTOKEN:
        return [adapter.decode([token_id]) for token_id in ids]
    return list(adapter._backend.convert_ids_to_tokens(ids))


def _unk_id(adapter):
    """Return the UNK id, or ``None`` when the tokenizer has none.

    Parameters
    ----------
    adapter
        Loaded tokenizer adapter.

    Returns
    -------
    int or None
        UNK id.
    """
    if adapter._row["loader"] == LOADER_TIKTOKEN:
        return None
    unk = getattr(adapter._backend, "unk_token_id", None)
    if unk is None:
        return None
    return int(unk)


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
    keys = (
        "n_sentences",
        "tokens_he",
        "tokens_en",
        "R",
        "R_ci_low",
        "R_ci_high",
        "median_sentence_R",
        "iqr_sentence_R",
        "round_trip_fail_he",
        "round_trip_fail_en",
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
    return {key: None for key in keys}


def _normalize_claim(rows):
    """Return NFC sentences and stop on an empty normalized sentence.

    Parameters
    ----------
    rows
        Joined FLORES rows.

    Returns
    -------
    tuple[list[str], list[str]]
        Hebrew and English normalized sentences.

    Raises
    ------
    SystemExit
        A sentence is empty after normalization.
    """
    hebrew = []
    english = []
    for row in rows:
        he = normalize_sentence(row["text_he"])
        en = normalize_sentence(row["text_en"])
        if not he or not en:
            raise SystemExit(f"empty sentence after normalize: {row['id']}")
        hebrew.append(he)
        english.append(en)
    return hebrew, english


def _language_stats(adapter, sentences, ids_list, offsets_list) -> dict:
    """Return language-internal totals for one tokenizer and language.

    Parameters
    ----------
    adapter
        Loaded tokenizer adapter.
    sentences : list[str]
        Normalized sentences.
    ids_list
        Token ids per sentence.
    offsets_list
        Offsets per sentence.

    Returns
    -------
    dict
        Counts used for the claim table.
    """
    token_total = 0
    word_total = 0
    char_total = 0
    byte_total = 0
    unk_total = 0
    fallback_total = 0
    round_trip_fail = 0
    overlap_counts = []
    align_fail = 0
    unk_id = _unk_id(adapter)
    counts = []
    for sentence, ids, offsets in zip(sentences, ids_list, offsets_list):
        counts.append(len(ids))
        token_total += len(ids)
        words = split_words(sentence)
        word_total += len(words)
        char_total += len(sentence)
        byte_total += len(sentence.encode("utf-8"))
        decoded = adapter.decode(ids)
        if not round_trip_matches(sentence, decoded):
            round_trip_fail += 1
        if unk_id is not None:
            unk_total += sum(1 for token_id in ids if token_id == unk_id)
        pieces = _pieces(adapter, ids)
        fallback_total += sum(
            1 for piece in pieces if BYTE_FALLBACK_PATTERN.fullmatch(piece)
        )
        overlaps = []
        if _offsets_align(sentence, offsets, len(ids)):
            overlaps = _overlap_counts(sentence, offsets)
        if overlaps:
            overlap_counts.extend(overlaps)
        else:
            align_fail += 1
    share = None
    if overlap_counts:
        share = split_word_share(overlap_counts)
    return {
        "counts": counts,
        "tokens": token_total,
        "words": word_total,
        "chars": char_total,
        "bytes": byte_total,
        "unk": unk_total,
        "fallback": fallback_total,
        "round_trip_fail": round_trip_fail,
        "split_word_share": share,
        "align_fail": align_fail,
    }


def _count_pair_side(adapter, hebrew, english, seed, n_boot) -> dict:
    """Encode both languages and compute headline metrics.

    Parameters
    ----------
    adapter
        Loaded tokenizer adapter.
    hebrew : list[str]
        Normalized Hebrew sentences.
    english : list[str]
        Normalized English sentences.
    seed
        Bootstrap seed.
    n_boot
        Bootstrap replicates.

    Returns
    -------
    dict
        Counts, ratios, and table metrics.
    """
    he_ids, he_offsets = encode_language(adapter, hebrew)
    en_ids, en_offsets = encode_language(adapter, english)
    he_stats = _language_stats(adapter, hebrew, he_ids, he_offsets)
    en_stats = _language_stats(adapter, english, en_ids, en_offsets)
    tokens_he = he_stats["counts"]
    tokens_en = en_stats["counts"]
    if any(count == 0 for count in tokens_en):
        raise SystemExit("tokens_en == 0")
    ratio = parallel_ratio(tokens_he, tokens_en)
    ci_low, ci_high = bootstrap_ratio_ci(tokens_he, tokens_en, n_boot, seed)
    sentence = sentence_ratios(tokens_he, tokens_en)
    median, iqr = median_iqr(sentence)
    return {
        "tokens_he_list": tokens_he,
        "tokens_en_list": tokens_en,
        "sentence_ratios": sentence,
        "R": ratio,
        "R_ci_low": ci_low,
        "R_ci_high": ci_high,
        "median_sentence_R": median,
        "iqr_sentence_R": iqr,
        "n_sentences": len(tokens_he),
        "tokens_he": he_stats["tokens"],
        "tokens_en": en_stats["tokens"],
        "round_trip_fail_he": he_stats["round_trip_fail"],
        "round_trip_fail_en": en_stats["round_trip_fail"],
        "tokens_per_word_he": tokens_per_word(
            he_stats["tokens"],
            he_stats["words"],
        ),
        "tokens_per_word_en": tokens_per_word(
            en_stats["tokens"],
            en_stats["words"],
        ),
        "chars_per_token_he": chars_per_token(
            he_stats["chars"],
            he_stats["tokens"],
        ),
        "chars_per_token_en": chars_per_token(
            en_stats["chars"],
            en_stats["tokens"],
        ),
        "bytes_per_token_he": chars_per_token(
            he_stats["bytes"],
            he_stats["tokens"],
        ),
        "bytes_per_token_en": chars_per_token(
            en_stats["bytes"],
            en_stats["tokens"],
        ),
        "split_word_share_he": he_stats["split_word_share"],
        "split_word_share_en": en_stats["split_word_share"],
        "unk_rate_he": rate(he_stats["unk"], he_stats["tokens"]),
        "unk_rate_en": rate(en_stats["unk"], en_stats["tokens"]),
        "byte_fallback_rate_he": rate(
            he_stats["fallback"],
            he_stats["tokens"],
        ),
        "byte_fallback_rate_en": rate(
            en_stats["fallback"],
            en_stats["tokens"],
        ),
        "align_fail_he": he_stats["align_fail"],
        "align_fail_en": en_stats["align_fail"],
    }


def _ablation_ratio(adapter, hebrew, english) -> float:
    """Return corpus R for already-normalized ablation sentences.

    Parameters
    ----------
    adapter
        Loaded tokenizer adapter.
    hebrew : list[str]
        Hebrew sentences.
    english : list[str]
        English sentences.

    Returns
    -------
    float
        Corpus ratio.
    """
    tokens_he = adapter.count(hebrew)
    tokens_en = adapter.count(english)
    if any(count == 0 for count in tokens_en):
        raise SystemExit("tokens_en == 0")
    return parallel_ratio(tokens_he, tokens_en)


def _pair_row(kind, left_id, right_id, left, right, seed, n_boot, verdict):
    """Return one pairs-table row.

    Parameters
    ----------
    kind : str
        ``pair_with`` or ``h3``.
    left_id : str
        Left tokenizer id.
    right_id : str
        Right tokenizer id.
    left : dict
        Left count payload.
    right : dict
        Right count payload.
    seed
        Bootstrap seed.
    n_boot
        Bootstrap replicates.
    verdict : str
        Verdict string.

    Returns
    -------
    dict
        Pair row.
    """
    delta_low, delta_high = bootstrap_delta_ci(
        (left["tokens_he_list"], left["tokens_en_list"]),
        (right["tokens_he_list"], right["tokens_en_list"]),
        n_boot,
        seed,
    )
    win_rate, tie_rate, loss_rate = win_tie_loss(
        left["sentence_ratios"],
        right["sentence_ratios"],
    )
    return {
        "left_id": left_id,
        "right_id": right_id,
        "kind": kind,
        "R_left": left["R"],
        "R_right": right["R"],
        "delta_R": left["R"] - right["R"],
        "delta_ci_low": delta_low,
        "delta_ci_high": delta_high,
        "win_rate": win_rate,
        "tie_rate": tie_rate,
        "loss_rate": loss_rate,
        "verdict": verdict,
    }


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
    git_hash = hash_run.stdout.strip()
    git_dirty = bool(dirty_run.stdout.strip())
    return git_hash, git_dirty


def _identical_regular(pair_doc: dict) -> dict:
    """Return ``identical_regular`` keyed by adapted id.

    Parameters
    ----------
    pair_doc : dict
        ``pair_check.yaml`` mapping.

    Returns
    -------
    dict
        Adapted id to bool.
    """
    flags = {}
    for row in pair_doc.get("pairs", []):
        flags[row["id"]] = bool(row.get("identical_regular"))
    return flags


def main() -> None:
    """Run the M1 count and write the artifact folder."""
    started = time.perf_counter()
    args = _parse_args()
    config = _load_yaml(_resolve(args.config))
    registry = _load_yaml(_resolve(config["tokenizers"]))
    rows = registry.get("tokenizers")
    if not isinstance(rows, list):
        raise SystemExit("tokenizers must be a list")
    _refuse_unpinned(rows)
    split = DEV_SPLIT if args.smoke else config["split"]
    if split == DEV_SPLIT and not args.smoke:
        raise SystemExit("refuses dev as the claim split unless --smoke")
    if split not in (CLAIM_SPLIT, DEV_SPLIT):
        raise SystemExit(f"unsupported split {split}")
    output_dir = _output_dir(args, config)
    table_path = output_dir.joinpath(TABLE_NAME)
    if not args.smoke and table_path.is_file():
        raise SystemExit(f"{table_path} already exists")
    data_manifest = load_data_config(_resolve(config["data"]))
    pair_doc = _load_yaml(_resolve(config["pair_check"]))
    try:
        joined = load_parallel_split(data_manifest, split)
    except (ValueError, OSError) as exc:
        raise SystemExit(str(exc)) from exc
    hebrew, english = _normalize_claim(joined)
    raw_he = [row["text_he"] for row in joined]
    raw_en = [row["text_en"] for row in joined]
    seed = config["seed"]
    n_boot = config["n_boot"]
    table_rows = []
    counted = {}
    skipped = []
    offset_align_fail = {}
    sentence_ratio_map = {}
    count_columns = {"id": [row["id"] for row in joined]}
    revisions = {}
    for row in rows:
        tokenizer_id = row["id"]
        revisions[tokenizer_id] = row.get("revision")
        try:
            adapter = load_tokenizer(row)
        except Exception as exc:
            # Load boundary: a corrupt tokenizer file may raise a plain Exception.
            skipped.append({"id": tokenizer_id, "reason": str(exc)})
            table_row = {
                "id": tokenizer_id,
                "family": row.get("family"),
                "pair_with": row.get("pair_with"),
                "skipped": True,
                "skip_reason": str(exc),
            }
            table_row.update(_empty_metrics())
            table_rows.append(table_row)
            continue
        payload = _count_pair_side(adapter, hebrew, english, seed, n_boot)
        counted[tokenizer_id] = payload
        counted[tokenizer_id]["adapter"] = adapter
        sentence_ratio_map[tokenizer_id] = payload["sentence_ratios"]
        count_columns[tokenizer_id + COUNT_SUFFIX_HE] = payload["tokens_he_list"]
        count_columns[tokenizer_id + COUNT_SUFFIX_EN] = payload["tokens_en_list"]
        offset_align_fail[tokenizer_id] = {
            "he": payload["align_fail_he"],
            "en": payload["align_fail_en"],
        }
        table_row = {
            "id": tokenizer_id,
            "family": row.get("family"),
            "pair_with": row.get("pair_with"),
            "skipped": False,
            "skip_reason": "",
        }
        for key in _empty_metrics():
            table_row[key] = payload[key]
        table_rows.append(table_row)
    identical = _identical_regular(pair_doc)
    pair_rows = []
    omitted_pairs = []
    for row in rows:
        base_id = row.get("pair_with")
        if not base_id:
            continue
        left_id = row["id"]
        if left_id not in counted or base_id not in counted:
            omitted_pairs.append({"left_id": left_id, "right_id": base_id})
            continue
        if identical.get(left_id):
            verdict = VERDICT_H4
        else:
            left = counted[left_id]
            right = counted[base_id]
            delta_low, delta_high = bootstrap_delta_ci(
                (left["tokens_he_list"], left["tokens_en_list"]),
                (right["tokens_he_list"], right["tokens_en_list"]),
                n_boot,
                seed,
            )
            verdict = verdict_delta(delta_low, delta_high)
        pair_rows.append(
            _pair_row(
                KIND_PAIR,
                left_id,
                base_id,
                counted[left_id],
                counted[base_id],
                seed,
                n_boot,
                verdict,
            )
        )
    for newer in H3_NEWER:
        for older in H3_OLDER:
            if newer not in counted or older not in counted:
                omitted_pairs.append({"left_id": newer, "right_id": older})
                continue
            left = counted[newer]
            right = counted[older]
            delta_low, delta_high = bootstrap_delta_ci(
                (left["tokens_he_list"], left["tokens_en_list"]),
                (right["tokens_he_list"], right["tokens_en_list"]),
                n_boot,
                seed,
            )
            pair_rows.append(
                _pair_row(
                    KIND_H3,
                    newer,
                    older,
                    left,
                    right,
                    seed,
                    n_boot,
                    verdict_delta(delta_low, delta_high),
                )
            )
    nfd_he = [normalize_nfd(text) for text in raw_he]
    nfd_en = [normalize_nfd(text) for text in raw_en]
    geresh_he = [replace_geresh(text) for text in hebrew]
    ablation_rows = []
    ablation_changed = {
        ABLATION_NFD: {
            "he": sum(
                1
                for raw, nfc in zip(raw_he, hebrew)
                if normalize_nfd(raw) != nfc
            ),
            "en": sum(
                1
                for raw, nfc in zip(raw_en, english)
                if normalize_nfd(raw) != nfc
            ),
        },
        ABLATION_GERESH: {
            "he": sum(
                1
                for nfc, changed in zip(hebrew, geresh_he)
                if nfc != changed
            ),
            "en": 0,
        },
    }
    for tokenizer_id, payload in counted.items():
        adapter = payload["adapter"]
        nfd_ratio = _ablation_ratio(adapter, nfd_he, nfd_en)
        geresh_ratio = _ablation_ratio(adapter, geresh_he, english)
        ablation_rows.append({
            "id": tokenizer_id,
            "ablation": ABLATION_NFD,
            "R": nfd_ratio,
            "delta_R": delta_r(nfd_ratio, payload["R"]),
        })
        ablation_rows.append({
            "id": tokenizer_id,
            "ablation": ABLATION_GERESH,
            "R": geresh_ratio,
            "delta_R": delta_r(geresh_ratio, payload["R"]),
        })
    output_dir.mkdir(parents=True, exist_ok=True)
    write_pairs(output_dir.joinpath(PAIRS_NAME), pair_rows)
    write_ablations(output_dir.joinpath(ABLATIONS_NAME), ablation_rows)
    write_counts_parquet(
        output_dir.joinpath(COUNTS_NAME),
        pd.DataFrame(count_columns),
    )
    write_figures(output_dir, table_rows, sentence_ratio_map)
    git_hash, git_dirty = _git_meta()
    expected = card_count(split)
    parallel = data_manifest["parallel"]
    meta = {
        "git_hash": git_hash,
        "git_dirty": git_dirty,
        "python": sys.version,
        "library_versions": {name: version(name) for name in LIBRARY_NAMES},
        "seed": seed,
        "n_boot": n_boot,
        "split": split,
        "dataset_repo": parallel["repo"],
        "dataset_revision": parallel["revision"],
        "revisions": revisions,
        "runtime_seconds": time.perf_counter() - started,
        "skipped": skipped,
        "omitted_pairs": omitted_pairs,
        "n_sentences": len(joined),
        "n_he": len(joined),
        "n_en": len(joined),
        "card_count": expected,
        "card_count_mismatch": len(joined) != expected,
        "offset_align_fail": offset_align_fail,
        "ablation_changed_sentences": ablation_changed,
    }
    write_run_meta(output_dir.joinpath(META_NAME), meta)
    write_table(table_path, table_rows)
    print(f"wrote {output_dir} n={len(joined)} skipped={len(skipped)}")
    for table_row in table_rows:
        print(f"{table_row['id']} R={table_row['R']}")


if __name__ == "__main__":
    main()
