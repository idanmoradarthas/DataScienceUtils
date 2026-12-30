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
    rest = rest.split("+", 1)[0]
    match = re.match(r"^(\d+(?:\.\d+)*)(.*)$", rest)
    if not match:
        return (int(epoch or 0), (), rest)
    release = tuple(int(part) for part in match.group(1).split("."))
    while release and release[-1] == 0:
        release = release[:-1]
    suffix = match.group(2)
    if re.fullmatch(r"-\d+", suffix):  # implicit post release, e.g. 1.0-1
        suffix = "post" + suffix[1:]
    suffix = re.sub(r"[-_.]", "", suffix)
    # PEP 440 aliases: alpha/beta/preview/pre/c and rev/r mean a/b/rc/post.
    for alias, canonical in (
        ("alpha", "a"),
        ("beta", "b"),
        ("preview", "rc"),
        ("pre", "rc"),
        ("rev", "post"),
    ):
        suffix = re.sub(rf"(?<![a-z]){alias}(?=\d|$)", canonical, suffix)
    suffix = re.sub(r"(?<![a-z])c(?=\d|$)", "rc", suffix)
    suffix = re.sub(r"(?<![a-z])r(?=\d|$)", "post", suffix)
    suffix = re.sub(r"(a|b|rc|post|dev)$", r"\g<1>0", suffix)
    # PEP 440 numeric components ignore leading zeros, e.g. rc01 == rc1.
    suffix = re.sub(r"\d+", lambda match: str(int(match.group())), suffix)
    return (int(epoch or 0), release, suffix)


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
        except Exception as error:  # advisory only: never fail the run
            lines.append(f"- `{name}` pinned at {pinned}: could not check ({error})")
            continue
        if _normalized(latest) == _normalized(pinned):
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
