"""Advisory check whether the skills tool pins are the latest on PyPI.

Reads every ``name[extras]==version`` line in ``requirements-skills.txt``,
compares it with PyPI, and reports. Never fails: a stale pin or a network
error is a warning, not a gate. Writes ``stale`` and ``comment`` outputs for
the workflow when run in GitHub Actions.
"""

from __future__ import annotations

import json
import os
import re
import sys
import urllib.request
from pathlib import Path

PIN = re.compile(r"^([A-Za-z0-9_.-]+)(?:\[[^\]]*\])?==([^\s;]+)\s*$")
MARKER = "<!-- skills-pin-freshness -->"


def parse_pins(text: str) -> list[tuple[str, str]]:
    """Return (name, pinned version) for every pin line in the text."""
    pins = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        match = PIN.match(line)
        if match:
            pins.append((match.group(1), match.group(2)))
    return pins


def _normalized(version: str) -> tuple:
    """Return a PEP 440-normalized key; 1.5 and 1.5.0 compare equal."""
    text = version.strip().lower().lstrip("v")
    epoch, _, rest = text.rpartition("!")
    if not rest:
        epoch, rest = "0", text
    rest, _, local = rest.partition("+")
    match = re.match(r"^(\d+(?:\.\d+)*)(.*)$", rest)
    if not match:
        return (int(epoch or 0), (), rest, local)
    release = tuple(int(part) for part in match.group(1).split("."))
    while release and release[-1] == 0:
        release = release[:-1]
    # Pre/post/dev segments in PEP 440 order; a missing number means 0,
    # so 1.0rc.post1 == 1.0rc0.post1, and aliases (c, alpha, rev, ...)
    # normalize to a/b/rc/post. A bare -N suffix is an implicit post.
    suffix = re.fullmatch(
        r"(?:[-_.]?(alpha|beta|preview|pre|rc|a|b|c)[-_.]?(\d*))?"
        r"(?:-(\d+)|[-_.]?(post|rev|r)[-_.]?(\d*))?"
        r"(?:[-_.]?dev[-_.]?(\d*))?",
        match.group(2),
    )
    if suffix is None:
        return (int(epoch or 0), release, match.group(2), local)
    pre_label, pre_num, implicit_post, post_label, post_num, dev_num = suffix.groups()
    pre = None
    if pre_label:
        canonical = {"alpha": "a", "beta": "b", "c": "rc", "pre": "rc", "preview": "rc"}
        pre = (canonical.get(pre_label, pre_label), int(pre_num or 0))
    post = None
    if implicit_post is not None:
        post = int(implicit_post)
    elif post_label:
        post = int(post_num or 0)
    dev = int(dev_num or 0) if dev_num is not None else None
    local_key = tuple(int(part) if part.isdigit() else part for part in re.split(r"[-_.]", local) if part)
    return (int(epoch or 0), release, pre, post, dev, local_key)


def latest_version(name: str) -> str:
    """Return the latest version of a package on PyPI."""
    with urllib.request.urlopen(f"https://pypi.org/pypi/{name}/json", timeout=30) as response:
        return json.load(response)["info"]["version"]


def check(pins: list[tuple[str, str]], fetch=latest_version) -> list[str]:
    """Return one line per pin; stale pins are marked, errors are notes."""
    lines = []
    for name, pinned in pins:
        try:
            latest = fetch(name)
            is_latest = _normalized(latest) == _normalized(pinned)
        except Exception as error:  # advisory only: never fail the run
            lines.append(f"- `{name}` pinned at {pinned}: could not check ({error})")
            continue
        if is_latest:
            lines.append(f"- `{name}` {pinned} is the latest on PyPI")
        else:
            lines.append(f"- `{name}` pinned at {pinned}, but {latest} is available on PyPI")
    return lines


def main() -> int:
    """Check the pins, report, and always succeed."""
    pins = parse_pins(Path("requirements-skills.txt").read_text(encoding="utf-8"))
    lines = check(pins)
    stale = any("is available on PyPI" in line for line in lines)
    body = "\n".join(
        [
            MARKER,
            "### Skills tool pins",
            "",
            *lines,
            "",
            "Advisory only: this does not block merging. Bump the pin in `requirements-skills.txt` when convenient.",
        ]
    )
    print(body)
    if stale:
        print("::warning::A skills tool pin is not the latest on PyPI")
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as handle:
            handle.write(body + "\n")
    output = os.environ.get("GITHUB_OUTPUT")
    if output:
        with open(output, "a", encoding="utf-8") as handle:
            handle.write(f"stale={'true' if stale else 'false'}\n")
            handle.write("comment<<PIN_EOF\n" + body + "\nPIN_EOF\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
