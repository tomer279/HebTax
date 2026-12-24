"""Collect M2 domain passage ids into the local cache.

The script pins or loads every M2 source, writes accepted ids and passage
text under ``data/m2/``, and prints accepted counts. It does not encode
text and it writes nothing under ``artifacts/``.

Functions
---------
main
    Collect every domain, or record a skip reason, and print counts.
"""

import hashlib
import json
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# shortcut: src is inserted because this file is run directly; remove once the package install is the run path.
sys.path.insert(0, str(ROOT / "src"))

from hebtax.data import (  # noqa: E402
    DOMAINS_KEY,
    ID_KEY,
    TEXT_KEY,
    TITLE_KEY,
    collect_domain_passages,
    normalize_niqqud_passage,
    is_legal_portal,
    iter_dump_pages,
    load_data_config,
    load_legal_rows,
    load_medical_ids,
    load_native_wikipedia,
    strip_legal_markup,
    strip_talk_text,
    strip_wiki_markup,
)

DATA_PATH = ROOT.joinpath("configs", "data.yaml")
MEDICAL_IDS_PATH = ROOT.joinpath("configs", "m2_medical_ids.txt")
OUTPUT_DIR = ROOT.joinpath("data", "m2")
DUMP_DIR = OUTPUT_DIR.joinpath("dumps")
USER_AGENT = "hebtax-m2/0.1 (domain slice; research)"
N_PASSAGES = 200
CHUNK_MARGIN = 2
NIQQUD_SUFFIX = "_niqqud"
DOWNLOAD_TIMEOUT = 600
HASH_CHUNK = 1024 * 1024


def _download(url: str, dest: Path) -> None:
    """Download ``url`` to ``dest`` when the file is absent.

    Parameters
    ----------
    url : str
        Source URL.
    dest : Path
        Local path.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    partial = dest.with_name(dest.name + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=DOWNLOAD_TIMEOUT) as response:
        with partial.open("wb") as handle:
            while True:
                chunk = response.read(HASH_CHUNK)
                if chunk == b"":
                    break
                handle.write(chunk)
    partial.replace(dest)


def _sha1_file(path: Path) -> str:
    """Return the SHA-1 hex digest of ``path``.

    Parameters
    ----------
    path : Path
        File to hash.

    Returns
    -------
    str
        Lowercase hex digest.
    """
    digest = hashlib.sha1()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(HASH_CHUNK)
            if chunk == b"":
                break
            digest.update(chunk)
    return digest.hexdigest()


def _ensure_dump(section: dict) -> Path:
    """Download one dump and require the pinned SHA-1.

    Parameters
    ----------
    section : dict
        Domain mapping with ``url``, ``dump``, and ``sha1``.

    Returns
    -------
    Path
        Local dump path.

    Raises
    ------
    ValueError
        The file hash does not match the pin.
    """
    dest = DUMP_DIR.joinpath(section["dump"])
    if dest.is_file() and _sha1_file(dest) == section["sha1"]:
        return dest
    if dest.is_file():
        dest.unlink()
    _download(section["url"], dest)
    digest = _sha1_file(dest)
    if digest != section["sha1"]:
        dest.unlink()
        raise ValueError(f"sha1 mismatch for {section['dump']}")
    return dest


def _write_domain(domain: str, rows: list[dict]) -> None:
    """Write ids and local passage rows for one domain.

    Parameters
    ----------
    domain : str
        Domain name.
    rows : list[dict]
        Accepted passages.
    """
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    id_path = OUTPUT_DIR.joinpath(f"{domain}_ids.txt")
    row_path = OUTPUT_DIR.joinpath(f"{domain}.jsonl")
    id_lines = [row[ID_KEY] for row in rows]
    id_path.write_text("\n".join(id_lines) + ("\n" if id_lines else ""), encoding="utf-8")
    with row_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _clean_wiki_rows(rows: list[dict]) -> list[dict]:
    """Strip wiki markup from dump or legal rows.

    Parameters
    ----------
    rows : list[dict]
        Rows with ``text``.

    Returns
    -------
    list[dict]
        Rows with cleaned ``text``.
    """
    cleaned = []
    for row in rows:
        item = dict(row)
        item[TEXT_KEY] = strip_wiki_markup(row[TEXT_KEY])
        cleaned.append(item)
    return cleaned


def _legal_documents(rows: list[dict]) -> list[dict]:
    """Drop portal pages and strip legal wikitext.

    Parameters
    ----------
    rows : list[dict]
        Legal rows with ``title`` and ``text``.

    Returns
    -------
    list[dict]
        Statute documents.
    """
    documents = []
    for row in rows:
        cleaned = strip_legal_markup(row[TEXT_KEY])
        if is_legal_portal(row[TITLE_KEY], cleaned):
            continue
        documents.append({
            ID_KEY: row[ID_KEY],
            TEXT_KEY: cleaned,
        })
    return documents


def _talk_documents(path: Path) -> list[dict]:
    """Return cleaned namespace-1 talk pages.

    Parameters
    ----------
    path : Path
        Local dump path.

    Returns
    -------
    list[dict]
        Talk documents.
    """
    documents = []
    for row in iter_dump_pages(path, 1):
        documents.append({
            ID_KEY: row[ID_KEY],
            TEXT_KEY: strip_talk_text(row[TEXT_KEY]),
        })
    return documents


def _news_documents(path: Path) -> list[dict]:
    """Return cleaned namespace-0 Wikinews pages.

    Parameters
    ----------
    path : Path
        Local dump path.

    Returns
    -------
    list[dict]
        News documents.
    """
    rows = list(iter_dump_pages(path, 0))
    return _clean_wiki_rows(rows)


def _chunk_for_vocalizer(text: str, max_chars: int) -> list[str]:
    """Split ``text`` into vocalizer-sized chunks on whitespace.

    Parameters
    ----------
    text : str
        Plain encyclopedic excerpt.
    max_chars : int
        Maximum characters per chunk.

    Returns
    -------
    list[str]
        Chunks in order.
    """
    if len(text) <= max_chars:
        return [text]
    chunks = []
    rest = text
    while rest:
        if len(rest) <= max_chars:
            chunks.append(rest)
            break
        window = rest[:max_chars]
        cut = window.rfind(" ")
        if cut < 1:
            cut = max_chars
        chunks.append(rest[:cut])
        rest = rest[cut:].lstrip()
    return chunks


def _vocalize_rows(rows: list[dict], section: dict) -> list[dict]:
    """Return niqqud rows for accepted encyclopedic passages.

    Parameters
    ----------
    rows : list[dict]
        Encyclopedic passages.
    section : dict
        Niqqud pin with ``repo`` and ``revision``.

    Returns
    -------
    list[dict]
        Vocalized passages with ``_niqqud`` ids.
    """
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        section["repo"],
        revision=section["revision"],
    )
    model = AutoModel.from_pretrained(
        section["repo"],
        revision=section["revision"],
        trust_remote_code=True,
    )
    model.eval()
    max_chars = tokenizer.model_max_length - CHUNK_MARGIN
    vocalized = []
    for row in rows:
        pieces = []
        for chunk in _chunk_for_vocalizer(row[TEXT_KEY], max_chars):
            pieces.append(model.predict([chunk], tokenizer)[0])
        text = normalize_niqqud_passage(" ".join(pieces))
        if text is None:
            continue
        vocalized.append({
            ID_KEY: row[ID_KEY] + NIQQUD_SUFFIX,
            "source_id": row[ID_KEY],
            "domain": "niqqud",
            TEXT_KEY: text,
        })
    return vocalized


def _record(domain: str, rows: list[dict], skipped: dict) -> None:
    """Write one domain and print its accepted count.

    Parameters
    ----------
    domain : str
        Domain name.
    rows : list[dict]
        Accepted passages.
    skipped : dict
        Domain to skip reason.
    """
    if domain in skipped:
        for suffix in ("_ids.txt", ".jsonl"):
            stale = OUTPUT_DIR.joinpath(domain + suffix)
            if stale.is_file():
                stale.unlink()
        print(f"{domain} skip {skipped[domain]}")
        return
    _write_domain(domain, rows)
    shortfall = N_PASSAGES - len(rows)
    print(f"{domain} {len(rows)} shortfall {shortfall}")


def main() -> None:
    """Collect every domain slice and print accepted counts."""
    manifest = load_data_config(DATA_PATH)
    domains = manifest[DOMAINS_KEY]
    skipped = {}
    wiki_rows = []
    try:
        wiki_rows = load_native_wikipedia(manifest)
    except (OSError, ValueError, RuntimeError, ImportError) as error:
        reason = str(error)
        skipped["encyclopedic"] = reason
        skipped["medical"] = reason
        skipped["code_mixed"] = reason
        skipped["niqqud"] = reason

    encyclopedic = []
    if "encyclopedic" not in skipped:
        encyclopedic = collect_domain_passages(
            "encyclopedic",
            wiki_rows,
            N_PASSAGES,
        )
    _record("encyclopedic", encyclopedic, skipped)

    news = []
    try:
        news_path = _ensure_dump(domains["news"])
        news = collect_domain_passages(
            "news",
            _news_documents(news_path),
            N_PASSAGES,
        )
    except (OSError, ValueError, RuntimeError, ImportError) as error:
        skipped["news"] = str(error)
    _record("news", news, skipped)

    legal = []
    try:
        legal = collect_domain_passages(
            "legal",
            _legal_documents(load_legal_rows(manifest)),
            N_PASSAGES,
        )
    except (OSError, ValueError, RuntimeError, ImportError) as error:
        skipped["legal"] = str(error)
    _record("legal", legal, skipped)

    medical = []
    if "medical" not in skipped:
        try:
            wanted = set(load_medical_ids(MEDICAL_IDS_PATH))
            medical_docs = [row for row in wiki_rows if row[ID_KEY] in wanted]
            medical = collect_domain_passages(
                "medical",
                medical_docs,
                N_PASSAGES,
            )
        except (OSError, ValueError, RuntimeError, ImportError) as error:
            skipped["medical"] = str(error)
    _record("medical", medical, skipped)

    conversational = []
    try:
        talk_path = _ensure_dump(domains["conversational"])
        conversational = collect_domain_passages(
            "conversational",
            _talk_documents(talk_path),
            N_PASSAGES,
        )
    except (OSError, ValueError, RuntimeError, ImportError) as error:
        skipped["conversational"] = str(error)
    _record("conversational", conversational, skipped)

    code_mixed = []
    if "code_mixed" not in skipped:
        code_mixed = collect_domain_passages(
            "code_mixed",
            wiki_rows,
            N_PASSAGES,
        )
        encyclopedic_ids = {row[ID_KEY] for row in encyclopedic}
        overlap = [
            row[ID_KEY] for row in code_mixed if row[ID_KEY] in encyclopedic_ids
        ]
        overlap_path = OUTPUT_DIR.joinpath("code_mixed_overlap_ids.txt")
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        overlap_path.write_text(
            "\n".join(overlap) + ("\n" if overlap else ""),
            encoding="utf-8",
        )
    _record("code_mixed", code_mixed, skipped)

    niqqud = []
    if "niqqud" not in skipped:
        try:
            niqqud = _vocalize_rows(encyclopedic, domains["niqqud"])
        except (OSError, ValueError, RuntimeError, ImportError) as error:
            skipped["niqqud"] = str(error)
    _record("niqqud", niqqud, skipped)

    counts = {}
    for domain in (
        "encyclopedic",
        "news",
        "legal",
        "medical",
        "conversational",
        "code_mixed",
        "niqqud",
    ):
        id_path = OUTPUT_DIR.joinpath(domain + "_ids.txt")
        accepted = 0
        if id_path.is_file():
            accepted = sum(
                1
                for line in id_path.read_text(encoding="utf-8").splitlines()
                if line
            )
        counts[domain] = {
            "accepted": accepted,
            "shortfall": N_PASSAGES - accepted,
            "skipped": skipped.get(domain),
        }
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.joinpath("fetch_counts.json").write_text(
        json.dumps(counts, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
