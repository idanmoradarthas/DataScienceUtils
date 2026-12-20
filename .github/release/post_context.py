"""Build the context pack that the post models write from.

The pack has the same parts for every release:

* ``<release>``: the title and the body of the GitHub release page, read with ``gh release view`` (not from files of
  the repository, so the posts say what the release page says);
* ``<about_the_package>``: the overview of ``docs/source/index.rst``;
* ``<how_to_install>``: the introduction and the routes of ``docs/source/installation.rst`` that a reader can run: the
  preferred installer scripts (they install the AI coding skills too), PyPI and Anaconda;
* ``<maintainer_note>``: what the maintainer wants this release to be remembered for. It is an input of the workflow,
  never part of the code, because every release has another focus. It is left out when there is none;
* ``<links_to_use>``: the only links the posts may carry.

    python .github/release/post_context.py --root . --repo owner/name --tag v1.10.0 --note-file note.txt --out-dir out

Only this script talks to GitHub (and only to read the release page); the script that runs the model does not.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from dataclasses import dataclass
import json
from pathlib import Path
import re
import subprocess
import sys
from typing import Any

DEFAULT_REPO_URL = "https://github.com/idanmoradarthas/DataScienceUtils"
DEFAULT_INSTALL_URL = "https://datascienceutils.readthedocs.io/en/stable/installation.html"
INDEX_FILE = Path("docs/source/index.rst")
INSTALL_FILE = Path("docs/source/installation.rst")
INDEX_TITLE = "##################\nData Science Utils\n##################"
INSTALL_INTRO_HEADING = "Installation Guide"
INSTALL_ROUTES = (
    "0. Preferred: Install using the skills installer script",
    "1. Install from PyPI",
    "3. Install using Anaconda",
)
TAG = re.compile(r"^v?\d+\.\d+\.\d+$")
REPO_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9._-]+$")
MAX_NOTE_CHARS = 2000
# The tags that give the pack its structure. The checks read the pack by these tags (the first one wins), so no text
# that goes into the pack may contain one: the notes of a release or the maintainer's note could otherwise stand in for
# the install commands or the links that the checks approve. The name must be followed by a space, ``/``, ``>`` or the
# end of the text: that is the rule of ``post_checks.section``, which reads a longer name (``<links_to_use_extra>``) as
# another tag, so the text that holds one is harmless and is not refused.
PACK_TAG = re.compile(
    r"</?(?:release|about_the_package|how_to_install|maintainer_note|links_to_use|task)(?=[\s/>]|$)", re.IGNORECASE
)
GH_FIELDS = "name,tagName,body,url,isDraft,isPrerelease"
GH_TIMEOUT_SECONDS = 120


class PostContextError(Exception):
    """Something the pack needs is missing or wrong: the message says what, for the person who reads the log."""


@dataclass(frozen=True)
class Release:
    """The parts of a GitHub release page that the posts use."""

    tag: str
    title: str
    body: str
    url: str
    prerelease: bool = False

    @property
    def version(self) -> str:
        """Return the version without the leading ``v`` of the tag."""
        return self.tag.removeprefix("v")


Runner = Callable[[list[str]], "subprocess.CompletedProcess[str]"]


def _run_gh(command: list[str]) -> subprocess.CompletedProcess[str]:
    """Run one ``gh`` command without a shell and with a time limit."""
    return subprocess.run(  # noqa: S603 - a list of arguments, no shell
        command, capture_output=True, text=True, check=False, timeout=GH_TIMEOUT_SECONDS, encoding="utf-8"
    )


def _text(value: Any) -> str:
    """Return ``value`` as text with Unix line endings and no space around it (``None`` becomes an empty text)."""
    return str(value or "").replace("\r\n", "\n").replace("\r", "\n").strip()


def fetch_release(tag: str | None, repo: str | None = None, *, runner: Runner = _run_gh) -> Release:
    """Read the release page of ``tag`` (empty: the latest release) with ``gh release view``.

    The tag is checked before it reaches the command line, so it can never be taken for an option. A draft release is
    refused: it is not public yet. A pre-release is returned with ``prerelease`` set and the caller decides.
    """
    tag = (tag or "").strip()
    if tag and not TAG.match(tag):
        raise PostContextError(f"the tag {tag!r} does not look like v1.10.0 (or 1.10.0)")
    if repo and not REPO_NAME.match(repo):
        raise PostContextError(f"the repository {repo!r} does not look like owner/name")
    command = ["gh", "release", "view"]
    if tag:
        command.append(tag)
    command += ["--json", GH_FIELDS]
    if repo:
        command += ["--repo", repo]
    try:
        completed = runner(command)
    except (OSError, subprocess.TimeoutExpired) as error:
        raise PostContextError(f"cannot run gh to read the release page: {error}") from error
    what = f"the release {tag}" if tag else "the latest release"
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout or "no message").strip()[:400]
        raise PostContextError(
            f"gh could not read {what} ({detail}). The posts are written from the release page: run the release "
            "workflow that creates it first."
        )
    try:
        data = json.loads(completed.stdout)
    except json.JSONDecodeError as error:
        raise PostContextError(f"gh answered with text that is not JSON for {what}: {error.msg}") from error
    if not isinstance(data, dict):
        raise PostContextError(f"gh answered with {type(data).__name__}, expected an object, for {what}")
    if data.get("isDraft"):
        raise PostContextError(f"{what} is a draft: publish it first, the posts are written from the public page")
    found_tag, title, body = _text(data.get("tagName")), _text(data.get("name")), _text(data.get("body"))
    if not TAG.match(found_tag):
        raise PostContextError(f"the tag of {what} is {found_tag!r}, expected something like v1.10.0")
    if tag and found_tag.removeprefix("v") != tag.removeprefix("v"):
        raise PostContextError(f"asked for {tag} and GitHub answered with {found_tag}")
    if not title or "\n" in title:
        raise PostContextError(f"{what} has no title (or one with several lines)")
    if not body:
        raise PostContextError(f"{what} has an empty body: the posts need the notes of the release page")
    return Release(
        tag=found_tag, title=title, body=body, url=_text(data.get("url")), prerelease=bool(data.get("isPrerelease"))
    )


def rst_sections(text: str) -> dict[str, str]:
    """Split a reStructuredText file into ``{heading: text}`` (a heading is a line over a line of punctuation)."""
    lines = text.splitlines()
    sections: dict[str, list[str]] = {}
    current: str | None = None
    index = 0
    while index < len(lines) - 1:
        underline = lines[index + 1].strip()
        title = lines[index].strip()
        if title and re.fullmatch(r"([=#*\-~^])\1{2,}", underline) and len(underline) >= len(title):
            current = title
            sections[current] = []
            index += 2
            continue
        if current:
            sections[current].append(lines[index])
        index += 1
    if current and lines:
        sections[current].append(lines[-1])
    return {heading: "\n".join(body) for heading, body in sections.items()}


def plain(rst: str) -> str:
    """Return reStructuredText as the plain text a reader (or a model) can follow, with the commands unchanged."""
    rst = re.sub(r"\|[a-z_]+\|", "", rst)  # badge and version substitutions
    rst = re.sub(r"^\.\. .*$", "", rst, flags=re.MULTILINE)  # directives and substitution definitions
    rst = re.sub(r"[ \t]*::[ \t]*$", ":", rst, flags=re.MULTILINE)  # the marker of a literal block
    rst = re.sub(r"``([^`]+)``", r"`\1`", rst)
    rst = re.sub(r":[a-z]+:`([^`<]*?)(?:\s*<[^>]*>)?`", lambda match: match.group(1).strip(), rst)  # :doc:`Text <x>`
    rst = re.sub(r"^ {4}", "", rst, flags=re.MULTILINE)  # the indent of a literal block
    return re.sub(r"\n{3,}", "\n\n", rst).strip()


def about_text(root: Path) -> str:
    """Return the overview of the package: the text of the index page between its title and its table of contents."""
    path = root / INDEX_FILE
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as error:
        raise PostContextError(f"cannot read {INDEX_FILE.as_posix()}: {error}") from error
    if INDEX_TITLE not in text or ".. toctree::" not in text.split(INDEX_TITLE, 1)[1]:
        raise PostContextError(f"{INDEX_FILE.as_posix()} no longer has its title block followed by a toctree")
    overview = plain(text.split(INDEX_TITLE, 1)[1].split(".. toctree::", 1)[0])
    if not overview:
        raise PostContextError(f"{INDEX_FILE.as_posix()} has no overview text under its title")
    return overview


def install_text(root: Path) -> str:
    """Return the introduction and the install routes of the installation page that a reader can run."""
    path = root / INSTALL_FILE
    try:
        sections = rst_sections(path.read_text(encoding="utf-8"))
    except OSError as error:
        raise PostContextError(f"cannot read {INSTALL_FILE.as_posix()}: {error}") from error
    missing = [heading for heading in (INSTALL_INTRO_HEADING, *INSTALL_ROUTES) if heading not in sections]
    if missing:
        raise PostContextError(f"{INSTALL_FILE.as_posix()} has no section named {', '.join(map(repr, missing))}")
    intro = sections[INSTALL_INTRO_HEADING].split("Here are several ways", 1)[0].strip()
    intro = re.sub(r"Data Science Utils is compatible with \|py_version\|\.\s*", "", intro)  # the release has versions
    intro = re.sub(r"\s*See\s+:doc:`[^`]*`\.", "", intro)  # a pointer to a page that is not in the pack
    routes = []
    for heading in INSTALL_ROUTES:
        body = re.sub(r"For full details.*?>`\.", "", sections[heading], flags=re.DOTALL)
        routes.append(f"{heading.split('. ', 1)[-1]}\n{plain(body)}")
    return "\n\n".join([plain(intro), *routes])


def _reject_pack_tags(text: str, what: str) -> None:
    """Raise when ``text`` has a tag that the pack uses for its own structure."""
    found = PACK_TAG.search(text)
    if found:
        raise PostContextError(f"{what} must not contain the tag {found.group(0)}> (the context pack uses it)")


def clean_note(note: str | None) -> str:
    """Return the maintainer's note ready for the pack (empty when there is none); refuse one that cannot be used."""
    text = _text(note)
    if len(text) > MAX_NOTE_CHARS:
        raise PostContextError(f"the maintainer note has {len(text)} characters; the limit is {MAX_NOTE_CHARS}")
    _reject_pack_tags(text, "the maintainer note")
    return text


def build_pack(
    release: Release,
    root: Path,
    *,
    note: str | None = None,
    repo_url: str = DEFAULT_REPO_URL,
    install_url: str = DEFAULT_INSTALL_URL,
) -> str:
    """Return the context pack of ``release``; the files of the documentation are read from ``root``."""
    note_text = clean_note(note)
    _reject_pack_tags(release.title, "the release title")
    _reject_pack_tags(release.body, "the release notes")
    note_block = f"\n<maintainer_note>\n{note_text}\n</maintainer_note>\n" if note_text else ""
    release_url = release.url or f"{repo_url}/releases/tag/{release.tag}"
    about, install = about_text(root), install_text(root)
    _reject_pack_tags(about, f"{INDEX_FILE.as_posix()}")
    _reject_pack_tags(install, f"{INSTALL_FILE.as_posix()}")
    return f"""<release version="{release.version}">
Title: {release.title}
Tag: {release.tag}

{release.body}
</release>

<about_the_package>
{about}
</about_the_package>

<how_to_install>
{install}
</how_to_install>
{note_block}
<links_to_use>
Release page: {release_url}
Installation guide (the package and the AI skills installer): {install_url}
Git repository: {repo_url}
</links_to_use>
"""


def build_parser() -> argparse.ArgumentParser:
    """Create the command line parser."""
    parser = argparse.ArgumentParser(description="Build the context pack for the release posts.")
    parser.add_argument("--root", type=Path, default=Path("."), help="checkout with the files of docs/source")
    parser.add_argument("--repo", help="GitHub repository owner/name (default: the one of the current checkout)")
    parser.add_argument("--tag", default="", help="release tag such as v1.10.0 (default: the latest release)")
    parser.add_argument("--note-file", type=Path, help="file with the maintainer's note (optional; empty = none)")
    parser.add_argument("--repo-url", help=f"link to the repository (default: from --repo, else {DEFAULT_REPO_URL})")
    parser.add_argument("--install-url", default=DEFAULT_INSTALL_URL, help="link to the installation guide")
    parser.add_argument("--out-dir", type=Path, default=Path("post-out"))
    return parser


def main(argv: list[str] | None = None, *, runner: Runner = _run_gh) -> int:
    """Write ``context_pack.md`` and ``release.json`` to ``--out-dir``; return 0, or 2 when the pack cannot be built."""
    args = build_parser().parse_args(argv)
    try:
        note = args.note_file.read_text(encoding="utf-8") if args.note_file else ""
        release = fetch_release(args.tag, args.repo, runner=runner)
        repo_url = args.repo_url or (f"https://github.com/{args.repo}" if args.repo else DEFAULT_REPO_URL)
        pack = build_pack(release, args.root, note=note, repo_url=repo_url, install_url=args.install_url)
    except (PostContextError, OSError, UnicodeDecodeError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "context_pack.md").write_text(pack, encoding="utf-8")
    record = {
        "tag": release.tag,
        "title": release.title,
        "url": release.url,
        "prerelease": release.prerelease,
        "body_characters": len(release.body),
        "maintainer_note": bool(clean_note(note)),
    }
    (args.out_dir / "release.json").write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
    if release.prerelease:
        print(f"warning: {release.tag} is marked as a pre-release on GitHub", file=sys.stderr)
    print(
        f"[context] {release.tag} \u201c{release.title}\u201d: pack of {len(pack)} characters, "
        f"maintainer note {'given' if record['maintainer_note'] else 'not given'}",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
