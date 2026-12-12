"""Checks for the second release workflow: what it is about to publish, and the files it publishes.

The workflow publishes the package to PyPI and creates the release page. Neither can be taken back easily (a file that
PyPI has accepted can never be uploaded again under the same name), so everything is checked before the first upload,
from files only. Nothing here calls a model, the network or a package index.

``plan`` reads the release from the repository: the version in ``pyproject.toml`` must be a final one (``X.Y.Z``) and
the merged changelog pull request must have left its two files for exactly that version: the section of
``CHANGELOG.md`` (the text of the release page) and the record ``.github/release/notes/<version>.json`` (the tag and the
release title). ``check-dist`` looks at the folder that ``uv build`` filled and accepts exactly one source archive and
one wheel of that version.

    python .github/release/release_publish.py plan --body-file release-body.md --github-output "$GITHUB_OUTPUT"
    python .github/release/release_publish.py check-dist --version 1.10.0 --dist-dir dist
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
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
    if "### " not in body:
        raise ReleaseFilesError(f"the section of {version} in CHANGELOG.md has no entries")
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
