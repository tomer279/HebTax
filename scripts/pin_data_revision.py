"""Print the current Hub commit SHA for the two M0 datasets.

The script reads Hub metadata only. It does not download dataset files
and it does not write ``configs/data.yaml``.

Functions
---------
revision_of
    Commit SHA for one dataset repo.
main
    Print both SHAs.
"""

import re

from huggingface_hub import HfApi

FLORES_REPO = "openlanguagedata/flores_plus"
WIKIPEDIA_REPO = "wikimedia/wikipedia"
REPOS = (FLORES_REPO, WIKIPEDIA_REPO)
FULL_SHA = re.compile(r"^[0-9a-f]{40}$")


def revision_of(api: HfApi, repo: str) -> str:
    """Return the current commit SHA for one dataset repo.

    Parameters
    ----------
    api : HfApi
        Hub client. The token comes from the environment.
    repo : str
        Dataset repository id.

    Returns
    -------
    str
        Lowercase 40-hex commit SHA.

    Raises
    ------
    SystemExit
        The Hub revision is missing or is not a 40-hex SHA.
    """
    sha = api.dataset_info(repo).sha
    if not isinstance(sha, str) or FULL_SHA.fullmatch(sha) is None:
        raise SystemExit(f"bad revision for {repo}")
    return sha


def main() -> None:
    """Print the current SHA for FLORES+ and Hebrew Wikipedia."""
    # shortcut: config names are not checked against the repo file list,
    # list files at the pinned SHA before M1 loads rows.
    api = HfApi()
    for repo in REPOS:
        print(f"{repo} {revision_of(api, repo)}")


if __name__ == "__main__":
    main()
