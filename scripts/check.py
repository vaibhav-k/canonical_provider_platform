"""
Run every quality gate, in the order that fails fastest.

This is the one command to run before a commit and the one the CI runs, so the two
cannot drift apart::

    python scripts/check.py            # all gates
    python scripts/check.py --fast     # skip the slower type checkers and coverage

Each gate prints its own output; the script stops at the first failure and exits with
that gate's status.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys

# (name, command, slow). A slow gate is skipped by ``--fast``.
GATES: list[tuple[str, list[str], bool]] = [
    ("lint", ["ruff", "check", "."], False),
    ("format", ["ruff", "format", "--check", "."], False),
    ("tests", [sys.executable, "-m", "pytest", "-q"], False),
    ("mypy", ["mypy", "src", "tests"], True),
    ("pyright", ["pyright"], True),
    # Statement and branch coverage; the floor is ``fail_under`` in pyproject.toml.
    ("coverage", [sys.executable, "-m", "pytest", "-q", "--cov"], True),
]


def main() -> int:
    """Run the gates; return the exit status of the first one that fails, else 0."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fast", action="store_true", help="skip the slow gates")
    args = parser.parse_args()
    for name, command, slow in GATES:
        if slow and args.fast:
            continue
        if shutil.which(command[0]) is None and command[0] != sys.executable:
            print(f"-- {name}: {command[0]} is not installed (pip install -e '.[dev]')")
            return 1
        print(f"-- {name}: {' '.join(command)}", flush=True)
        status = subprocess.run(command, check=False).returncode  # noqa: S603
        if status:
            print(f"-- {name} FAILED (exit {status})")
            return status
    print("-- all gates passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
