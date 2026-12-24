"""Install llama.cpp, download M3 weights, and write Q4_K_M GGUF files.

The Windows Vulkan zip supplies ``llama-quantize``. The converter script
comes from the matching llama.cpp source zip. Weights and GGUF files stay
under ``data/m3/``.

Functions
---------
main
    Download, convert, quantize, and record GGUF SHA-256 values.
"""

import argparse
import hashlib
import os
import subprocess
import sys
import zipfile
from pathlib import Path
from urllib.request import urlretrieve

import yaml
from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parent.parent
# shortcut: src is inserted because this file is run directly; remove once the package install is the run path.
sys.path.insert(0, str(ROOT / "src"))

DATA_DIR = ROOT.joinpath("data", "m3")
WEIGHTS_DIR = DATA_DIR.joinpath("weights")
SRC_DIR = DATA_DIR.joinpath("llama-src")
ZIP_NAME = "llama-b13368-bin-win-vulkan-x64.zip"
ZIP_URL = (
    "https://github.com/ggml-org/llama.cpp/releases/download/b13368/"
    + ZIP_NAME
)
ZIP_SHA256 = "77549767d85ad0fa04d8c5823394baad7b24ee032e2f444b065c65d51e125a07"
SRC_URL = (
    "https://github.com/ggml-org/llama.cpp/archive/"
    "7b923e60af99239b876f33c192b736623ab573cf.zip"
)
SRC_ZIP_NAME = "llama-src.zip"
CONVERT_NAME = "convert_hf_to_gguf.py"
QUANTIZE_NAME = "llama-quantize.exe"
F16_TYPE = "f16"
HASH_CHUNK = 1024 * 1024
SHA256_KEY = "gguf_sha256"
ALLOW_PATTERNS = (
    "*.safetensors",
    "*.json",
    "tokenizer.model",
    "tokenizer.json",
)
CONVERTER_PACKAGES = (
    "sentencepiece",
    "gguf",
    "protobuf>=4.21.0,<5.0.0",
)
CONVERTER_MODULES = ("sentencepiece", "gguf", "google.protobuf")
PAIR_ROLES = ("base_id", "adapted_id")
SRC_KEEP_NAMES = ("convert_hf_to_gguf.py",)
SRC_KEEP_PREFIXES = ("conversion/", "gguf-py/")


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


def _sha256(path: Path) -> str:
    """Return the SHA-256 hex digest of ``path``.

    Parameters
    ----------
    path : Path
        File to hash.

    Returns
    -------
    str
        Lowercase hex digest.
    """
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(HASH_CHUNK)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _download(url: str, dest: Path) -> None:
    """Download ``url`` to ``dest`` when the file is absent.

    Parameters
    ----------
    url : str
        Source URL.
    dest : Path
        Destination file.
    """
    if dest.is_file():
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(f"part-{dest.name}")
    urlretrieve(url, part)
    os.replace(part, dest)


def _keep_converter_member(name: str) -> bool:
    """Return whether a source-zip member is needed for conversion.

    Parameters
    ----------
    name : str
        Archive member path.

    Returns
    -------
    bool
        True for the converter script, ``conversion/``, and ``gguf-py/``.
    """
    relative = name.split("/", 1)[-1]
    if relative in SRC_KEEP_NAMES:
        return True
    return relative.startswith(SRC_KEEP_PREFIXES)


def _extract_zip(zip_path: Path, dest: Path, keep=None) -> None:
    """Extract ``zip_path`` into ``dest``.

    Parameters
    ----------
    zip_path : Path
        Zip archive.
    dest : Path
        Destination directory.
    keep
        Optional predicate on member names. ``None`` extracts every
        member.
    """
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as archive:
        for info in archive.infolist():
            if keep is not None and not keep(info.filename):
                continue
            archive.extract(info, dest)


def _find_file(root: Path, name: str) -> Path:
    """Return the first file named ``name`` under ``root``.

    Parameters
    ----------
    root : Path
        Search root.
    name : str
        File name.

    Returns
    -------
    Path
        Matching path.

    Raises
    ------
    SystemExit
        The file is absent.
    """
    matches = list(root.rglob(name))
    if not matches:
        raise SystemExit(f"missing {name} under {root}")
    return matches[0]


def _ensure_converter_deps() -> None:
    """Install converter packages that are not importable."""
    missing = []
    for module_name, package in zip(CONVERTER_MODULES, CONVERTER_PACKAGES):
        try:
            __import__(module_name)
        except ImportError:
            missing.append(package)
    if not missing:
        return
    command = [sys.executable, "-m", "pip", "install", *missing]
    subprocess.run(command, check=True)


def _registry_row(registry: dict, model_id: str) -> dict:
    """Return the tokenizer registry row for ``model_id``.

    Parameters
    ----------
    registry : dict
        ``tokenizers.yaml`` mapping.
    model_id : str
        Registry id.

    Returns
    -------
    dict
        Registry row.

    Raises
    ------
    SystemExit
        The id is absent.
    """
    for row in registry.get("tokenizers", []):
        if row.get("id") == model_id:
            return row
    raise SystemExit(f"unknown tokenizer id {model_id}")


def _download_weights(row: dict, dest: Path) -> None:
    """Download one pinned checkpoint into ``dest``.

    Parameters
    ----------
    row : dict
        Registry row with ``source`` and ``revision``.
    dest : Path
        Local directory.
    """
    dest.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=row["source"],
        revision=row["revision"],
        local_dir=str(dest),
        allow_patterns=list(ALLOW_PATTERNS),
        token=os.environ.get("HF_TOKEN"),
    )


def _run(command: list[str]) -> None:
    """Run ``command`` and stop on a non-zero exit.

    Parameters
    ----------
    command : list[str]
        Argument vector.

    Raises
    ------
    SystemExit
        The process exits non-zero.
    """
    print(" ".join(command))
    completed = subprocess.run(command, check=False)
    if completed.returncode != 0:
        raise SystemExit(f"command failed: {command[0]}")


def _convert_and_quantize(paths: dict, quant: str) -> None:
    """Write F16 then quantized GGUF files for one checkpoint.

    Parameters
    ----------
    paths : dict
        ``convert``, ``quantize``, ``weights``, ``f16``, and ``q4`` paths.
    quant : str
        Quant name, ``Q4_K_M``.
    """
    f16_path = paths["f16"]
    q4_path = paths["q4"]
    f16_path.parent.mkdir(parents=True, exist_ok=True)
    # An interrupted run must not leave a cut file under the final name.
    f16_part = f16_path.with_name(f"part-{f16_path.name}")
    q4_part = q4_path.with_name(f"part-{q4_path.name}")
    if not f16_path.is_file():
        _run([
            sys.executable,
            str(paths["convert"]),
            str(paths["weights"]),
            "--outfile",
            str(f16_part),
            "--outtype",
            F16_TYPE,
        ])
        os.replace(f16_part, f16_path)
    if not q4_path.is_file():
        _run([
            str(paths["quantize"]),
            str(f16_path),
            str(q4_part),
            quant,
        ])
        os.replace(q4_part, q4_path)


def _write_hashes(config_path: Path, config: dict, hashes: dict) -> None:
    """Write GGUF SHA-256 values back into ``configs/m3.yaml``.

    Parameters
    ----------
    config_path : Path
        Config file.
    config : dict
        Current mapping.
    hashes : dict
        Model id to hex digest.
    """
    config[SHA256_KEY] = hashes
    config_path.write_text(
        yaml.safe_dump(config, sort_keys=False),
        encoding="utf-8",
    )


def _install_llama(config: dict) -> tuple[Path, Path]:
    """Download and extract the Vulkan zip and the converter source.

    Parameters
    ----------
    config : dict
        ``m3.yaml`` mapping.

    Returns
    -------
    tuple[Path, Path]
        Converter script and ``llama-quantize`` executable.
    """
    llama_dir = _resolve(config["llama_dir"])
    zip_path = DATA_DIR.joinpath(ZIP_NAME)
    _download(ZIP_URL, zip_path)
    if _sha256(zip_path) != ZIP_SHA256:
        raise SystemExit(f"{ZIP_NAME} SHA-256 mismatch")
    _extract_zip(zip_path, llama_dir)
    src_zip = DATA_DIR.joinpath(SRC_ZIP_NAME)
    _download(SRC_URL, src_zip)
    _extract_zip(src_zip, SRC_DIR, _keep_converter_member)
    _ensure_converter_deps()
    return (
        _find_file(SRC_DIR, CONVERT_NAME),
        _find_file(llama_dir, QUANTIZE_NAME),
    )


def _build_pair_gguf(config: dict, tools: tuple[Path, Path]) -> dict:
    """Download, convert, and hash both pair checkpoints.

    Parameters
    ----------
    config : dict
        ``m3.yaml`` mapping.
    tools : tuple[Path, Path]
        Converter script and quantize executable.

    Returns
    -------
    dict
        Model id to Q4 GGUF SHA-256.
    """
    registry = _load_yaml(_resolve(config["tokenizers"]))
    gguf_dir = _resolve(config["gguf_dir"])
    hashes = {}
    quant = config["quant"]
    convert_py, quantize = tools
    for role_key in PAIR_ROLES:
        model_id = config["pair"][role_key]
        weights = WEIGHTS_DIR.joinpath(model_id)
        _download_weights(_registry_row(registry, model_id), weights)
        q4_path = gguf_dir.joinpath(f"{model_id}-{quant}.gguf")
        _convert_and_quantize(
            {
                "convert": convert_py,
                "quantize": quantize,
                "weights": weights,
                "f16": gguf_dir.joinpath(f"{model_id}-{F16_TYPE}.gguf"),
                "q4": q4_path,
            },
            quant,
        )
        hashes[model_id] = _sha256(q4_path)
        print(f"{model_id} {q4_path.name} {hashes[model_id]}")
    return hashes


def main() -> None:
    """Install llama.cpp, convert both pair checkpoints, and hash GGUF files."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    config_path = _resolve(args.config)
    config = _load_yaml(config_path)
    tools = _install_llama(config)
    hashes = _build_pair_gguf(config, tools)
    _write_hashes(config_path, config, hashes)


if __name__ == "__main__":
    main()
