"""Put the drafted release notes where the next release workflows read them, and read them back.

``apply`` is the write step of the first release workflow. It takes the files the draft step produced
(``changelog.md``, ``run_report.json``), checks them before it writes anything, adds the new section to the top of
``CHANGELOG.md``, writes a small record with the tag, the date and the release title to
``.github/release/notes/<version>.json`` and writes the text of the pull request. It never calls a model and never
runs anything the model wrote: the files are read as text and JSON only.

``show`` is for the later workflows (the release page and the posts): after the pull request is merged, the section of
``CHANGELOG.md`` is the body of the release and the record holds its title and tag, so every later step reads the same
words.

    python .github/release/release_files.py apply --notes-dir release-notes-out --github-output "$GITHUB_OUTPUT"
    python .github/release/release_files.py show 1.10.0 --field title
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys
from typing import Any

# A heading of the changelog: "## [1.10.0] - 2026-12-05" (the date is optional so that old files still parse).
HEADING = re.compile(r"^## \[(?P<version>[^\]\s]+)\](?: - (?P<date>\d{4}-\d{2}-\d{2}))?[ \t]*$", re.MULTILINE)
RELEASE_VERSION = re.compile(r"^\d+\.\d+\.\d+$")
DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
MAX_TITLE = 110
FIELDS = ("title", "tag", "date", "body", "section", "json")
DEFAULT_CHANGELOG = Path("CHANGELOG.md")
DEFAULT_RECORDS = Path(".github/release/notes")


class ReleaseFilesError(Exception):
    """Something is wrong with the files: the message says what, for the person who reads the workflow log."""


def _versions(changelog: str) -> list[str]:
    return [match.group("version") for match in HEADING.finditer(changelog)]


def insert_section(changelog: str, section: str, version: str) -> str:
    """Return ``changelog`` with ``section`` above the newest entry; refuse a version that is already in it."""
    if version in _versions(changelog):
        raise ReleaseFilesError(f"CHANGELOG.md already has a section for {version}")
    heading = HEADING.match(section)
    if not heading or heading.group("version") != version:
        raise ReleaseFilesError(f"the section does not start with the heading of {version}")
    if len(_versions(section)) != 1:
        raise ReleaseFilesError("the section must have exactly one version heading")
    block = section.strip("\n") + "\n"
    first = HEADING.search(changelog)
    if first is None:
        return changelog.rstrip("\n") + "\n\n" + block if changelog.strip() else block
    return changelog[: first.start()] + block + "\n" + changelog[first.start() :]


def extract_section(changelog: str, version: str) -> str:
    """Return the section of ``version`` with its heading line (up to the next version heading)."""
    matches = list(HEADING.finditer(changelog))
    for index, match in enumerate(matches):
        if match.group("version") == version:
            end = matches[index + 1].start() if index + 1 < len(matches) else len(changelog)
            return changelog[match.start() : end].rstrip("\n") + "\n"
    raise ReleaseFilesError(f"CHANGELOG.md has no section for {version}")


def release_body(section: str) -> str:
    """Return the section without its heading line: the text of the release page."""
    lines = section.strip("\n").splitlines()
    return "\n".join(lines[1:]).strip("\n") + "\n" if lines else ""


def record_path(directory: Path, version: str) -> Path:
    """Return the path of the record of ``version`` (the version is checked, so it cannot leave the directory)."""
    if not RELEASE_VERSION.match(version):
        raise ReleaseFilesError(f"{version!r} is not a release version like 1.10.0")
    return directory / f"{version}.json"


def clean_title(title: str) -> str:
    """Return the release title on one line (an empty string when there is nothing left of it)."""
    return " ".join(str(title).split())


def title_problem(title: str) -> str:
    """Return what is wrong with an empty or long release title (the pull request is opened as a draft), or ''."""
    if not title:
        return "the release title is empty: write one in the JSON file of the release before the next workflow reads it"
    if len(title) <= MAX_TITLE:
        return ""
    return (
        f"the release title is {len(title)} characters long and the limit is {MAX_TITLE}: shorten it in the JSON file "
        "of the release before the next workflow reads it"
    )


def write_record(directory: Path, record: dict[str, Any]) -> Path:
    """Write the record of a release (``version``, ``tag``, ``date``, ``title``, ...) and return its path."""
    path = record_path(directory, record["version"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def read_record(directory: Path, version: str) -> dict[str, Any]:
    """Read the record of ``version``."""
    path = record_path(directory, version)
    if not path.is_file():
        raise ReleaseFilesError(f"there is no record of the release {version} ({path.as_posix()})")
    return json.loads(path.read_text(encoding="utf-8"))


def pull_request_body(record: dict[str, Any], failed_checks: list[str], model: str) -> str:
    """Return the description of the changelog pull request."""
    if failed_checks:
        verdict = (
            f"**{len(failed_checks)} check(s) of the draft failed.** The pull request is a draft; fix these in the "
            "text of the pull request before it is merged:\n\n" + "\n".join(f"- {text}" for text in failed_checks)
        )
    else:
        verdict = "All the checks of the draft passed."
    version = record["version"]
    return "\n".join(
        [
            f"Release notes of **{version}** (tag `{record['tag']}`, {record['date']}), drafted by `{model}` in the "
            "workflow run that opened this pull request.",
            "",
            f"**Release title:** {record['title']}",
            "",
            verdict,
            "",
            "### What changes",
            "",
            f"- `CHANGELOG.md`: the new section `## [{version}] - {record['date']}`. The release page and the posts "
            "use this text word for word.",
            f"- `.github/release/notes/{version}.json`: the tag, the date and the release title. The next release "
            "workflows read the title from here.",
            "",
            "### Before you merge",
            "",
            "- Read the notes. To change a word, edit this pull request; to change the release title, edit it in "
            "the JSON file.",
            "- GitHub does not start the checks of a pull request that a workflow opened. Close this pull request "
            "and reopen it once to start them.",
            "- After the merge, run the next release workflow.",
            "",
        ]
    )


def apply_notes(notes_dir: Path, changelog_path: Path, records_dir: Path) -> tuple[dict[str, Any], str, list[str]]:
    """Add the drafted section to ``changelog_path`` and write the record; return it, the model and failed checks."""
    for name in ("changelog.md", "run_report.json"):
        if not (notes_dir / name).is_file():
            raise ReleaseFilesError(f"{notes_dir / name} is missing: the draft step did not finish")
    section = (notes_dir / "changelog.md").read_text(encoding="utf-8")
    report = json.loads((notes_dir / "run_report.json").read_text(encoding="utf-8"))
    heading = HEADING.match(section)
    if not heading or not heading.group("date"):
        raise ReleaseFilesError("changelog.md does not start with a heading like '## [1.10.0] - 2026-12-05'")
    version, date = heading.group("version"), heading.group("date")
    if not RELEASE_VERSION.match(version):
        raise ReleaseFilesError(f"{version!r} is not a release version like 1.10.0 (is pyproject.toml still an rc?)")
    if report.get("version") != version or not DATE.match(date):
        raise ReleaseFilesError("changelog.md and run_report.json do not agree on the version")
    title = clean_title(report.get("release_title", ""))
    checks = report.get("checks")
    if not isinstance(checks, list) or not all(isinstance(check, dict) and "text" in check for check in checks):
        raise ReleaseFilesError("run_report.json has no list of checks: the draft step did not finish")
    failed = [check["text"] for check in checks if not check.get("ok")]
    if problem := title_problem(title):
        failed.append(problem)
        title = (
            title or f"Release {version}"
        )  # a placeholder that the maintainer replaces; the pull request stays a draft
    changelog = changelog_path.read_text(encoding="utf-8") if changelog_path.is_file() else ""
    changelog_path.write_text(insert_section(changelog, section, version), encoding="utf-8")
    record = {
        "version": version,
        "tag": f"v{version}",
        "date": date,
        "title": title,
        "previous_tag": (report.get("range") or {}).get("base"),
        "model": report.get("model"),
    }
    write_record(records_dir, record)
    return record, str(report.get("model", "an Ollama model")), failed


def _write_outputs(path: Path | None, values: dict[str, str]) -> None:
    """Print ``name=value`` lines and append them to the GitHub Actions output file; every value is one line."""
    lines = [f"{name}={' '.join(value.split())}" for name, value in values.items()]
    sys.stdout.write("\n".join(lines) + "\n")
    if path:
        with path.open("a", encoding="utf-8") as handle:
            handle.write("\n".join(lines) + "\n")


def _apply(args: argparse.Namespace) -> int:
    record, model, failed = apply_notes(args.notes_dir, args.changelog, args.records_dir)
    if args.pr_body_file:
        args.pr_body_file.write_text(pull_request_body(record, failed, model), encoding="utf-8")
    _write_outputs(
        args.github_output,
        {
            "version": record["version"],
            "tag": record["tag"],
            "title": record["title"],
            "branch": f"release-notes/{record['tag']}",
            "problems": str(len(failed)),
        },
    )
    return 0


def _show(args: argparse.Namespace) -> int:
    changelog = args.changelog.read_text(encoding="utf-8")
    record = read_record(args.records_dir, args.version)
    section = extract_section(changelog, args.version)
    if args.field == "json":
        record = {**record, "body": release_body(section)}
        sys.stdout.write(json.dumps(record, indent=2, ensure_ascii=False) + "\n")
    elif args.field == "body":
        sys.stdout.write(release_body(section))
    elif args.field == "section":
        sys.stdout.write(section)
    else:
        sys.stdout.write(f"{record[args.field]}\n")
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Return the command line parser."""
    parser = argparse.ArgumentParser(description="Write the drafted release notes into the repository, or read them.")
    commands = parser.add_subparsers(dest="command", required=True)
    apply = commands.add_parser("apply", help="add the drafted section and the record to the repository files")
    apply.add_argument("--notes-dir", type=Path, default=Path("release-notes-out"), help="files of the draft step")
    apply.add_argument("--changelog", type=Path, default=DEFAULT_CHANGELOG)
    apply.add_argument("--records-dir", type=Path, default=DEFAULT_RECORDS)
    apply.add_argument("--pr-body-file", type=Path, help="write the description of the pull request here")
    apply.add_argument("--github-output", type=Path, help="file of step outputs (GITHUB_OUTPUT)")
    apply.set_defaults(handler=_apply)
    show = commands.add_parser("show", help="print one field of a release from the files in the repository")
    show.add_argument("version", help="release version, for example 1.10.0")
    show.add_argument("--field", choices=FIELDS, default="json")
    show.add_argument("--changelog", type=Path, default=DEFAULT_CHANGELOG)
    show.add_argument("--records-dir", type=Path, default=DEFAULT_RECORDS)
    show.set_defaults(handler=_show)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run a command and return the exit code (0 ok, 2 something is wrong with the files)."""
    args = build_parser().parse_args(argv)
    try:
        return args.handler(args)
    except (ReleaseFilesError, OSError, ValueError, KeyError) as error:
        sys.stderr.write(f"error: {error}\n")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
