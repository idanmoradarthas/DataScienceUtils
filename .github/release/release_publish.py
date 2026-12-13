"""Checks for the second release workflow: what it is about to publish, and the files it publishes.

The workflow publishes the package to PyPI and creates the release page. Neither can be taken back easily (a file that
PyPI has accepted can never be uploaded again under the same name), so everything is checked before the first upload,
from files only. Nothing here calls a model, the network or a package index.

``plan`` reads the release from the repository: the version in ``pyproject.toml`` must be a final one (``X.Y.Z``) and
the merged changelog pull request must have left its two files for exactly that version: the section of
``CHANGELOG.md`` (the text of the release page) and the record ``.github/release/notes/<version>.json`` (the tag and the
release title). ``check-dist`` looks at the folder that ``uv build`` filled and accepts exactly one source archive and
one wheel of that version. ``check-uploaded`` compares those files with the files that PyPI already holds for the
version (its JSON page, saved to a file by the workflow): PyPI never replaces a file, so a run that is repeated after
an upload must have built the same bytes.

    python .github/release/release_publish.py plan --body-file release-body.md --github-output "$GITHUB_OUTPUT"
    python .github/release/release_publish.py check-dist --version 1.10.0 --dist-dir dist
    python .github/release/release_publish.py check-uploaded --dist-dir dist --pypi-json pypi-release.json
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
import sys
import tomllib

from release_files import (
    DEFAULT_CHANGELOG,
    DEFAULT_RECORDS,
    HEADING,
    RELEASE_VERSION,
    ReleaseFilesError,
    clean_title,
    extract_section,
    read_record,
    release_body,
    title_problem,
    write_outputs,
)

DEFAULT_PYPROJECT = Path("pyproject.toml")


@dataclass(frozen=True)
class Plan:
    """What the workflow publishes: the version, the tag, the release title, the date and the text of the page."""

    version: str
    tag: str
    title: str
    date: str
    body: str
    name: str


def read_project(pyproject: Path) -> tuple[str, str]:
    """Return the name and the version of the project from ``pyproject.toml``."""
    try:
        project = tomllib.loads(pyproject.read_text(encoding="utf-8"))["project"]
        return str(project["name"]), str(project["version"])
    except (KeyError, tomllib.TOMLDecodeError) as error:
        raise ReleaseFilesError(f"{pyproject} has no [project] name and version ({error})") from error


def file_stem(name: str) -> str:
    """Return the project name as it is written in file names: lower case, one underscore for any run of ``-_.``."""
    return re.sub(r"[-_.]+", "_", name).lower()


def body_problem(body: str, version: str) -> str:
    """Return what is wrong with the text of the release page, or '': every ``###`` subsection needs an entry."""
    headings: list[str] = []
    entries: list[int] = []
    for line in body.splitlines():
        if line.startswith("### "):
            headings.append(line.strip())
            entries.append(0)
        elif entries and line.strip() and not line.startswith("#"):
            entries[-1] += 1
    if not headings:
        return f"the section of {version} in CHANGELOG.md has no entries"
    empty = [heading for heading, count in zip(headings, entries, strict=True) if count == 0]
    if empty:
        return f"the section of {version} in CHANGELOG.md has no entry under {', '.join(map(repr, empty))}"
    return ""


def make_plan(pyproject: Path, changelog_path: Path, records_dir: Path) -> Plan:
    """Return the plan, or raise ``ReleaseFilesError`` with the first thing that is wrong (one line, for the log)."""
    name, version = read_project(pyproject)
    if not RELEASE_VERSION.match(version):
        raise ReleaseFilesError(
            f"pyproject.toml has the version {version!r}: a release is made from a final version like 1.10.0"
        )
    record = read_record(
        records_dir, version
    )  # says "there is no record" when the changelog pull request is not merged
    if record.get("version") != version or record.get("tag") != f"v{version}":
        raise ReleaseFilesError(f"the record of {version} does not hold the version {version} and the tag v{version}")
    title = clean_title(record.get("title", ""))
    if problem := title_problem(title):
        raise ReleaseFilesError(problem)
    section = extract_section(changelog_path.read_text(encoding="utf-8"), version)
    date = HEADING.match(section).group("date")  # the section starts with its heading: extract_section found it there
    if date != record.get("date"):
        raise ReleaseFilesError(
            f"the heading of the section says {date} and the record says {record.get('date')}: make them the same"
        )
    body = release_body(section)
    if problem := body_problem(body, version):
        raise ReleaseFilesError(problem)
    return Plan(version=version, tag=record["tag"], title=title, date=date, body=body, name=name)


def dist_problems(dist_dir: Path, name: str, version: str) -> list[str]:
    """Return what is wrong with the folder of the built files: it must hold one sdist and one wheel of ``version``."""
    if not dist_dir.is_dir():
        return [f"{dist_dir} is not a folder: nothing was built"]
    stem = re.escape(f"{file_stem(name)}-{version}")
    sdist, wheel = re.compile(rf"^{stem}\.tar\.gz$"), re.compile(rf"^{stem}-[^-]+-[^-]+-[^-]+\.whl$")
    files = sorted(path.name for path in dist_dir.iterdir() if path.is_file() and not path.name.startswith("."))
    problems = []
    if sum(bool(sdist.match(file)) for file in files) != 1:
        problems.append(f"expected one source archive {file_stem(name)}-{version}.tar.gz, found: {files}")
    if sum(bool(wheel.match(file)) for file in files) != 1:
        problems.append(f"expected one wheel {file_stem(name)}-{version}-*.whl, found: {files}")
    problems += [f"unexpected file {file}" for file in files if not (sdist.match(file) or wheel.match(file))]
    return problems


def pypi_files(release_json: str) -> dict[str, str]:
    """Return ``{file name: sha256}`` of the files on PyPI for a release (its page ``/pypi/<name>/<version>/json``)."""
    try:
        return {
            str(item["filename"]): str(item["digests"]["sha256"]).lower() for item in json.loads(release_json)["urls"]
        }
    except (KeyError, TypeError, ValueError) as error:
        raise ReleaseFilesError(f"the answer of PyPI is not the page of a release ({error!r})") from error


def sha256_of(path: Path) -> str:
    """Return the SHA-256 of a file as lower case hex."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def built_files(dist_dir: Path) -> dict[str, str]:
    """Return ``{file name: sha256}`` of the files in the folder of the built files (hidden files are ignored)."""
    return {
        path.name: sha256_of(path)
        for path in sorted(dist_dir.iterdir())
        if path.is_file() and not path.name.startswith(".")
    }


def uploaded_problems(built: dict[str, str], on_pypi: dict[str, str]) -> list[str]:
    """Return what is wrong when PyPI already holds files of this version.

    PyPI never replaces a file, so every file that it holds must be the same bytes as the file built now, and it
    must not hold a file that this build does not make.
    """
    problems = []
    for name, digest in sorted(on_pypi.items()):
        if name not in built:
            problems.append(f"PyPI holds {name}, which this build does not make")
        elif built[name] != digest:
            problems.append(
                f"PyPI holds another {name} (sha256 {digest[:12]}) than the one built now (sha256 {built[name][:12]})"
            )
    return problems


def _plan(args: argparse.Namespace) -> int:
    plan = make_plan(args.pyproject, args.changelog, args.records_dir)
    if args.body_file:
        args.body_file.write_text(plan.body, encoding="utf-8")
    write_outputs(
        args.github_output,
        {"version": plan.version, "tag": plan.tag, "title": plan.title, "date": plan.date, "name": plan.name},
    )
    return 0


def _check_dist(args: argparse.Namespace) -> int:
    if not RELEASE_VERSION.match(args.version):
        raise ReleaseFilesError(f"{args.version!r} is not a release version like 1.10.0")
    name, version = read_project(args.pyproject)
    if version != args.version:
        raise ReleaseFilesError(f"pyproject.toml has the version {version}, not {args.version}")
    if problems := dist_problems(args.dist_dir, name, version):
        raise ReleaseFilesError("the built files are not right: " + "; ".join(problems))
    for path in sorted(args.dist_dir.iterdir()):
        if path.is_file() and not path.name.startswith("."):
            sys.stdout.write(f"{path.name}\n")
    return 0


def _check_uploaded(args: argparse.Namespace) -> int:
    built = built_files(args.dist_dir)
    on_pypi = pypi_files(args.pypi_json.read_text(encoding="utf-8"))
    if problems := uploaded_problems(built, on_pypi):
        raise ReleaseFilesError(
            "PyPI already holds files of this version that are not the files built now: "
            + "; ".join(problems)
            + ". A file on PyPI cannot be replaced: run again the failed jobs of the run that uploaded them, "
            "or release a new version."
        )
    for name in built:
        sys.stdout.write(f"{name}: " + ("the same file is on PyPI" if name in on_pypi else "not on PyPI yet") + "\n")
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Return the command line parser."""
    parser = argparse.ArgumentParser(description="Check what the release workflow is about to publish.")
    commands = parser.add_subparsers(dest="command", required=True)
    plan = commands.add_parser("plan", help="read the release from the repository files and check it")
    plan.add_argument("--pyproject", type=Path, default=DEFAULT_PYPROJECT)
    plan.add_argument("--changelog", type=Path, default=DEFAULT_CHANGELOG)
    plan.add_argument("--records-dir", type=Path, default=DEFAULT_RECORDS)
    plan.add_argument("--body-file", type=Path, help="write the text of the release page here")
    plan.add_argument("--github-output", type=Path, help="file of step outputs (GITHUB_OUTPUT)")
    plan.set_defaults(handler=_plan)
    check = commands.add_parser("check-dist", help="check the folder of the built files")
    check.add_argument("--version", required=True, help="release version, for example 1.10.0")
    check.add_argument("--dist-dir", type=Path, default=Path("dist"))
    check.add_argument("--pyproject", type=Path, default=DEFAULT_PYPROJECT)
    check.set_defaults(handler=_check_dist)
    uploaded = commands.add_parser("check-uploaded", help="compare the built files with the files PyPI already holds")
    uploaded.add_argument("--dist-dir", type=Path, default=Path("dist"))
    uploaded.add_argument("--pypi-json", type=Path, required=True, help="JSON page of the release on PyPI")
    uploaded.set_defaults(handler=_check_uploaded)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run a command and return the exit code (0 ok, 2 something is wrong: the message says what)."""
    args = build_parser().parse_args(argv)
    try:
        return args.handler(args)
    except (ReleaseFilesError, OSError, ValueError, KeyError) as error:
        sys.stderr.write(f"error: {error}\n")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
