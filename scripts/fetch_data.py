"""Download pinned FLORES+ splits into the local cache.

The script lists Hub files at the pinned SHA, checks ``heb_Hebr`` and
``eng_Latn``, loads ``dev`` and ``devtest``, and prints row counts. It
writes no sentence text into the repo.

Functions
---------
main
    Confirm configs, load both splits, and print counts.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# shortcut: src is inserted because this file is run directly; remove once the package install is the run path.
sys.path.insert(0, str(ROOT / "src"))

from hebtax.data import (  # noqa: E402
    card_count,
    load_data_config,
    load_parallel_split,
)

DATA_PATH = ROOT.joinpath("configs", "data.yaml")
SPLITS = ("dev", "devtest")


def main() -> None:
    """Confirm the pinned configs, cache both splits, and print counts."""
    manifest = load_data_config(DATA_PATH)
    for split in SPLITS:
        rows = load_parallel_split(manifest, split)
        expected = card_count(split)
        print(f"{split} {len(rows)} card {expected}")


if __name__ == "__main__":
    main()
