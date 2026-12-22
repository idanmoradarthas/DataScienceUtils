"""Determine which CI jobs a change needs, from the files it touches.

The Build and Tier 1 workflows run this first and gate their heavy jobs on the
outputs, so a docs-only change does not run the full test matrix and a skills
change does not run twelve pytest cells. The default is always "run": an
unknown or empty diff, an unresolvable base, or any classification error runs
everything, and skipping is the proven exception.

Outputs (JSON on stdout, and key=value lines with --github-output):
- test_mode: "full" (12-cell matrix), "single" (one ubuntu/Python 3.13 cell,
  no coverage, no image comparison), or "skip"
- test_matrix: JSON include list for the test job matrix
- run_skills_scripts / run_installer_windows / run_tier1 / run_docs: booleans
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess

_OPERATING_SYSTEMS = ("ubuntu-latest", "windows-latest", "macos-latest")
_PYTHON_VERSIONS = ("3.11", "3.12", "3.13", "3.14")

_MODE_RANK = {"skip": 0, "single": 1, "full": 2}

_SKILLS_EXACT = {
    "eval-skills.sh",
    "eval-skills.bat",
    "eval-skills-tier2.sh",
    "requirements-skills.txt",
}
_INSTALLER_EXACT = {"install.sh", "install.ps1"}
_INSTALLER_TESTS = {"tests/test_installer.sh", "tests/test_evaluator.sh"}
_DOCS_EXACT = {".readthedocs.yaml", "requirements-docs.txt"}
_PACKAGING_EXACT = {"README.md", "LICENSE", "MANIFEST.in"}


def _matrix(test_mode: str) -> list[dict]:
    """Return the matrix include list for a test mode."""
    if test_mode == "full":
        return [
            {"os": os_name, "python-version": version, "coverage": True, "mpl": True}
            for os_name in _OPERATING_SYSTEMS
            for version in _PYTHON_VERSIONS
        ]
    if test_mode == "single":
        return [{"os": "ubuntu-latest", "python-version": "3.13", "coverage": False, "mpl": False}]
    return []


def _scope(test_mode: str, *, skills: bool, installer: bool, tier1: bool, docs: bool, reason: str) -> dict:
    return {
        "test_mode": test_mode,
        "test_matrix": _matrix(test_mode),
        "run_skills_scripts": skills,
        "run_installer_windows": installer,
        "run_tier1": tier1,
        "run_docs": docs,
        "reason": reason,
    }


def everything(reason: str) -> dict:
    """Return the fail-safe scope: every job runs."""
    return _scope("full", skills=True, installer=True, tier1=True, docs=True, reason=reason)


def classify(changed_files: list[str]) -> dict:
    """Classify changed POSIX paths into a CI scope. An empty list runs everything."""
    if not changed_files:
        return everything("empty diff")

    test_mode = "skip"
    skills = installer = tier1 = docs = False

    def raise_mode(mode: str) -> None:
        nonlocal test_mode
        if _MODE_RANK[mode] > _MODE_RANK[test_mode]:
            test_mode = mode

    for path in changed_files:
        if path.startswith(".github/") or path == "pyproject.toml":
            return everything(f"shared infrastructure changed: {path}")
        if path.startswith("ds_utils/"):
            raise_mode("full")
            docs = True
        elif path.startswith("tests/"):
            raise_mode("full")
            if path in _INSTALLER_TESTS:
                skills = installer = True
        elif path == ".coveragerc":
            raise_mode("full")
        elif path.startswith("skills/") or path in _SKILLS_EXACT:
            raise_mode("single")
            skills = installer = tier1 = True
        elif path in _INSTALLER_EXACT:
            raise_mode("single")
            skills = installer = True
        elif path.startswith("docs/") or path in _DOCS_EXACT:
            docs = True
        elif path.startswith("data-science-utils/") or path in _PACKAGING_EXACT:
            raise_mode("full")
            docs = True
        elif "/" not in path:
            # CHANGELOG and other root files need no job beyond the always-on lint.
            continue
        else:
            return everything(f"unrecognized path: {path}")

    return _scope(
        test_mode,
        skills=skills,
        installer=installer,
        tier1=tier1,
        docs=docs,
        reason=f"{len(changed_files)} changed file(s)",
    )


def changed_files(base: str, head: str, repo_root: Path | None = None) -> list[str]:
    """Return paths changed between base and head, including deletions and both sides of renames."""
    root = repo_root or Path.cwd()
    for revision in (base, head):
        if not revision or set(revision) == {"0"}:
            raise ValueError(f"unknown revision: {revision!r}")
        subprocess.run(
            ["git", "rev-parse", "--verify", "--quiet", f"{revision}^{{commit}}"],
            cwd=root,
            capture_output=True,
            check=True,
        )
    result = subprocess.run(
        ["git", "diff", "--name-status", "-z", "--find-renames", base, head, "--"],
        cwd=root,
        capture_output=True,
        check=True,
    )
    tokens = result.stdout.decode("utf-8", errors="surrogateescape").split("\0")
    paths: list[str] = []
    index = 0
    while index < len(tokens):
        status = tokens[index]
        index += 1
        if not status:
            continue
        # Rename/copy entries carry two paths; every other status carries one.
        count = 2 if status[0] in "RC" else 1
        paths.extend(tokens[index : index + count])
        index += count
    return [path for path in paths if path]


def compute_scope(base: str, head: str = "HEAD", repo_root: Path | None = None) -> dict:
    """Compute the CI scope for base..head, failing safe to everything."""
    try:
        files = changed_files(base, head, repo_root=repo_root)
        scope = classify(files)
    except Exception as error:  # noqa: BLE001 - any failure must run everything, never skip
        scope = everything(f"classification failed: {error}")
        files = []
    scope["changed_files"] = sorted(set(files))
    return scope


def main() -> None:
    """Entry point for the ci_scope CLI."""
    parser = argparse.ArgumentParser(description="Compute CI job scope from changed files.")
    parser.add_argument("--base", required=True, help="Base commit SHA")
    parser.add_argument("--head", default="HEAD", help="Head commit or revision (default: HEAD)")
    parser.add_argument("--github-output", help="Path to append GitHub Action outputs")
    args = parser.parse_args()

    scope = compute_scope(base=args.base, head=args.head)
    print(json.dumps(scope, indent=2))

    if args.github_output:
        lines = [
            f"test_mode={scope['test_mode']}\n",
            f"test_matrix={json.dumps(scope['test_matrix'])}\n",
            f"run_skills_scripts={'true' if scope['run_skills_scripts'] else 'false'}\n",
            f"run_installer_windows={'true' if scope['run_installer_windows'] else 'false'}\n",
            f"run_tier1={'true' if scope['run_tier1'] else 'false'}\n",
            f"run_docs={'true' if scope['run_docs'] else 'false'}\n",
        ]
        with Path(args.github_output).open("a", encoding="utf-8") as handle:
            handle.writelines(lines)


if __name__ == "__main__":
    main()
