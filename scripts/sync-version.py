#!/usr/bin/env python3
"""Write a semantic-release-resolved version into pyproject.toml.

Called by @semantic-release/exec (prepareCmd) with the next version as $1.
Keeps the package version in lockstep with the git tag; @semantic-release/git
commits the updated pyproject.toml as part of the release.
"""

import re
import sys
from pathlib import Path


def main() -> int:
    if len(sys.argv) != 2 or not re.fullmatch(r"\d+\.\d+\.\d+", sys.argv[1]):
        print(f"sync-version: expected one X.Y.Z argument, got {sys.argv[1:]!r}", file=sys.stderr)
        return 2
    version = sys.argv[1]
    root = Path(__file__).resolve().parent.parent

    pyproject = root / "pyproject.toml"
    text = pyproject.read_text(encoding="utf-8")
    text, n = re.subn(r'(?m)^version = ".*"$', f'version = "{version}"', text, count=1)
    if n != 1:
        print("sync-version: version line not found in pyproject.toml", file=sys.stderr)
        return 3
    pyproject.write_text(text, encoding="utf-8")

    print(f"sync-version: {version} written to pyproject.toml")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
