"""Render the model's notes as Markdown, clean them deterministically and check them against the facts of the code.

Rendering is deterministic: the model never writes headings, dates or bullet markup. ``postprocess`` removes what code
can remove without a model (pull request numbers, bullets of left-out kinds, repeated items). The checks return text
lines (``OK`` or ``WARN``) for the log and, for every problem, the line to tell the model and the part of the notes
that has to be rewritten: the generator uses them for one repair request, and the caller decides whether a warning
fails a run.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any

from prompts import (
    ITEM_TEXT_MAX_CHARS,
    ITEM_TEXT_MIN_CHARS,
    ITEM_TITLE_MAX_CHARS,
    ITEM_TITLE_MIN_CHARS,
    NOTE_KEYS,
    RELEASE_TITLE_MAX_CHARS,
    RELEASE_TITLE_MIN_CHARS,
    SECTIONS,
    SKIPPED_BULLET_TITLES,
)

BACKTICKED = re.compile(r"`([^`\n]+)`")
IDENTIFIER = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*(?:\(\))?$")
WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
LONG_WORD = re.compile(r"[a-z_][a-z0-9_]{3,}")
PR_REFERENCE = re.compile(r"(?<!\w)#\d{1,6}\b")
PR_IN_PARENTHESES = re.compile(r"\s*\((?:(?:PR|pull request)s? )?#\d{1,6}(?:\s*,\s*#\d{1,6})*\)", re.IGNORECASE)
SMALL_WORD = re.compile(r"^(?P<word>[A-Za-z]+)(?P<tail>[,.;:]*)$")
SMALL_WORDS = frozenset(
    {"a", "an", "and", "as", "at", "but", "by", "for", "in", "of", "on", "or", "the", "to", "via", "vs", "with"}
)
PR_WITH_WORD = re.compile(r"\s*(?:PR|pull request) #\d{1,6}\b", re.IGNORECASE)
LINK = re.compile(r"https?://|\]\(")
MAINTAINER_TOOLS = re.compile(r"\b(?:tox|hatch|hatchling|uvx?|uv_build|coveralls|codecov)\b", re.IGNORECASE)
SAME_CHANGE_OVERLAP = 0.25  # share of the long words two items have in common when they describe the same change
TITLE_WORDS = (4, 12)
SECTION_KEYS = tuple(key for key, _ in SECTIONS)
LABELS = dict(SECTIONS)


def one_line(text: str) -> str:
    """Return ``text`` on one line: a line break written by the model must not start a heading or a bullet."""
    return " ".join(text.split())


def render_changelog(notes: dict[str, Any], version: str, date: str) -> str:
    """Return the CHANGELOG section for ``version``; empty sections are left out."""
    lines = [f"## [{version}] - {date}"]
    for key, heading in SECTIONS:
        items = notes.get(key) or []
        if not items:
            continue
        lines += ["", f"### {heading}", ""]
        lines += [f"- **{one_line(item['title'])}**: {one_line(item['text'])}" for item in items]
    return "\n".join(lines) + "\n"


def _items(notes: dict[str, Any]) -> list[tuple[str, dict[str, str]]]:
    """Return ``(section key, item)`` for every item of the notes."""
    return [(key, item) for key, _ in SECTIONS for item in notes.get(key) or []]


def _item_text(item: dict[str, str]) -> str:
    return f"{item['title']}\n{item['text']}"


def _section_text(notes: dict[str, Any], key: str) -> str:
    return "\n".join(_item_text(item) for item in notes.get(key) or [])


def notes_text(notes: dict[str, Any]) -> str:
    """Return all the words the model wrote, for searching."""
    return "\n".join([notes.get("release_title", ""), *(_item_text(item) for _, item in _items(notes))])


def _sections_with(notes: dict[str, Any], found: Any) -> list[str]:
    """Return the keys of the sections that have an item for which ``found(text)`` is true (the title counts too)."""
    keys = [key for key in SECTION_KEYS if any(found(_item_text(item)) for item in notes.get(key) or [])]
    return keys + (["release_title"] if found(notes.get("release_title", "")) else [])


def lower_small_words(title: str) -> tuple[str, int]:
    """Write the small words of a Title Case title in lower case ("Error Analysis And Skills" -> "... and ...").

    The first word keeps its capital; so does every word that is not exactly one of the small words.
    """
    words = title.split(" ")
    changed = 0
    for index in range(1, len(words)):
        match = SMALL_WORD.match(words[index])
        if match and match["word"] != match["word"].lower() and match["word"].lower() in SMALL_WORDS:
            words[index] = match["word"].lower() + match["tail"]
            changed += 1
    return " ".join(words), changed


def _long_words(text: str) -> set[str]:
    """Return the long words of a text, in lower case."""
    return set(LONG_WORD.findall(text.lower()))


def _similar(first: set[str], second: set[str]) -> bool:
    """Return True when two sets of long words share enough to describe one change."""
    return len(first & second) / max(len(first | second), 1) >= SAME_CHANGE_OVERLAP


def _same_change(item: dict[str, str], other: dict[str, str]) -> bool:
    """Return True when two items with one title are the same change.

    They are when the text is the same, or when they name the same thing and have enough long words in common (the
    share that the check of repeated changes uses). Two items with a title such as "Empty Input" about different
    functions, or two that name one function but say different things about it, are different changes and both stay
    for the reader to judge.
    """
    if " ".join(item["text"].lower().split()) == " ".join(other["text"].lower().split()):
        return True
    if not set(BACKTICKED.findall(item["text"])) & set(BACKTICKED.findall(other["text"])):
        return False
    return _similar(_long_words(item["text"]), _long_words(other["text"]))


def postprocess(notes: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """Remove what code can remove without a model; return the cleaned notes and a line for each kind of change.

    Pull request numbers are cut out of every text, bullets whose title is a left-out kind ("Documentation") are
    dropped, an item that repeats an earlier one (the same title and the same change, see ``_same_change``) is
    dropped, and the small words of a title ("And", "Of") are
    written in lower case. Nothing else is touched.
    """
    cleaned = dict(notes)
    removed_numbers = dropped_kinds = dropped_repeats = lowered = 0

    def strip_numbers(text: str) -> str:
        nonlocal removed_numbers
        for pattern in (PR_IN_PARENTHESES, PR_WITH_WORD, PR_REFERENCE):
            text, count = pattern.subn("", text)
            removed_numbers += count
        return text.strip()

    def tidy(title: str) -> str:
        nonlocal lowered
        title, count = lower_small_words(strip_numbers(title))
        lowered += count
        return title

    cleaned["release_title"] = tidy(notes.get("release_title", ""))
    seen: dict[str, list[dict[str, str]]] = {}  # the kept items by title
    for key in SECTION_KEYS:
        kept = []
        for item in notes.get(key) or []:
            title = one_line(item["title"]).lower()
            if title in SKIPPED_BULLET_TITLES:
                dropped_kinds += 1
            elif any(_same_change(item, earlier) for earlier in seen.get(title, [])):
                dropped_repeats += 1
            else:
                seen.setdefault(title, []).append(item)
                kept.append({"title": tidy(item["title"]), "text": strip_numbers(item["text"])})
        cleaned[key] = kept
    actions = [
        f"removed {removed_numbers} pull request reference(s)" if removed_numbers else "",
        f"dropped {dropped_kinds} bullet(s) of a left-out kind" if dropped_kinds else "",
        f"dropped {dropped_repeats} item(s) that repeat an earlier item" if dropped_repeats else "",
        f"wrote {lowered} small word(s) of the titles in lower case" if lowered else "",
    ]
    return cleaned, [line for line in actions if line]


def merge_repair(notes: dict[str, Any], answer: dict[str, Any], targets: list[str]) -> tuple[dict[str, Any], list[str]]:
    """Put the rewritten parts ``targets`` of a repair ``answer`` into ``notes`` and clean only those parts.

    The other parts stay as they are: they were cleaned and checked before. An item of a rewritten part that repeats
    an untouched item (the same title and the same change) is dropped and the untouched one stays; the titles dropped
    for that reason are returned so that the caller can report them.
    """
    cleaned, _ = postprocess({**notes, **{key: answer[key] for key in targets}})
    merged = {**notes, **{key: cleaned[key] for key in targets}}
    untouched = [item for key in SECTION_KEYS if key not in targets for item in notes.get(key) or []]

    def repeats(item: dict[str, str]) -> bool:
        title = one_line(item["title"]).lower()
        return any(one_line(other["title"]).lower() == title and _same_change(item, other) for other in untouched)

    dropped: list[str] = []
    for key in targets:
        if key not in SECTION_KEYS:
            continue
        dropped += [item["title"] for item in merged[key] if repeats(item)]
        merged[key] = [item for item in merged[key] if not repeats(item)]
    return merged, dropped


def known_words(pack_text: str, facts: dict[str, Any]) -> set[str]:
    """Return every identifier-like word that appears in the context or the facts."""
    words = set(WORD.findall(pack_text))
    for qualname, symbol in facts.get("public_symbols", {}).items():
        words.update(qualname.split("."))
        words.update(symbol.get("params", []))
    return words


@dataclass
class Check:
    """One check result for the log.

    ``problems`` has one line per thing to repair (the text the model is told, empty when the check passed) and
    ``sections`` the keys of the notes (``release_title``, ``breaking_changes``, ...) that have to be rewritten.
    """

    ok: bool
    text: str
    problems: list[str] = field(default_factory=list)
    sections: list[str] = field(default_factory=list)

    def __str__(self) -> str:
        """Format as ``OK`` or ``WARN`` followed by the message."""
        return f"{'OK  ' if self.ok else 'WARN'} {self.text}"


def problem_count(checks: list[Check]) -> int:
    """Return how many things are wrong in all: the number to compare a repaired draft with the first one."""
    return sum(len(check.problems) or (0 if check.ok else 1) for check in checks)


def repair_targets(checks: list[Check]) -> list[str]:
    """Return the keys of the notes that have to be rewritten to fix the failed checks, in the order of the notes."""
    wanted = {key for check in checks if not check.ok for key in check.sections}
    return [key for key in NOTE_KEYS if key in wanted]


def _passed_or(problems: list[str], sections: list[str], ok_text: str, text: str) -> Check:
    """Return a passed check, or a failed one that carries its problems and the sections to rewrite."""
    return Check(not problems, text if problems else ok_text, problems, sections if problems else [])


def _requirement_met(notes: dict[str, Any], requirement: dict[str, Any]) -> bool:
    """Return True when the notes state a must-mention fact: every term is in the section (or in one item).

    A requirement without a section may be met in any section of the notes.
    """
    terms = [term.lower() for term in requirement.get("terms") or []]
    if not terms:
        return True
    keys = [requirement["section"]] if requirement.get("section") else list(SECTION_KEYS)
    if requirement.get("same_item"):
        return any(
            all(term in _item_text(item).lower() for term in terms) for key in keys for item in notes.get(key) or []
        )
    text = "\n".join(_section_text(notes, key) for key in keys).lower()
    return all(term in text for term in terms)


def _requirement_sections(requirement: dict[str, Any]) -> list[str]:
    """Return the keys of the notes that a repair of this requirement rewrites."""
    return [requirement["section"]] if requirement.get("section") else ["changed", "fixed"]


def verify_notes(notes: dict[str, Any], facts: dict[str, Any], pack_text: str) -> list[Check]:
    """Check names, coverage, breaking changes and style rules of the notes; never raises."""
    text = notes_text(notes)
    words = known_words(pack_text, facts)
    checks: list[Check] = []

    unknown = []
    for token in dict.fromkeys(BACKTICKED.findall(text)):
        name = token.removesuffix("()")
        if IDENTIFIER.match(token):
            found = all(part in words for part in name.split("."))
        else:
            found = token in pack_text
        if not found:
            unknown.append(token)
    where = [key for key in NOTE_KEYS if any(f"`{token}`" in _where(notes, key) for token in unknown)]
    checks.append(
        _passed_or(
            [
                f"`{token}` is not in the context: use an exact name from the context or leave it out"
                for token in unknown
            ],
            where,
            "every name in backticks exists in the context",
            f"names not found in the context: {', '.join(unknown)}",
        )
    )

    added = [qualname.rsplit(".", 1)[-1] for qualname in facts.get("added", [])]
    missing = [name for name in added if not re.search(rf"(?<!\w){re.escape(name)}(?!\w)", text)]
    checks.append(
        _passed_or(
            [f"new public symbol `{name}` is not mentioned: name it in added" for name in missing],
            ["added"],
            f"all {len(added)} new public symbols are mentioned",
            f"new public symbols not mentioned: {', '.join(missing)}",
        )
    )

    broken = [
        item
        for item in facts.get("legacy_imports", [])
        if item.get("outcome") in {"ImportError", "ModuleNotFoundError"}
    ]
    has_breaking = bool(notes.get("breaking_changes"))
    checks.append(
        _passed_or(
            [] if has_breaking or not broken else ["old import paths fail at head: report them in breaking_changes"],
            ["breaking_changes"],
            "breaking changes are reported",
            f"{len(broken)} old import paths fail at head but breaking_changes is empty",
        )
    )

    python_changed = any(line.startswith("requires-python") for line in facts.get("packaging", []))
    breaking_text = " ".join(item["text"] for item in notes.get("breaking_changes") or [])
    python_reported = not python_changed or "python" in breaking_text.lower()
    checks.append(
        _passed_or(
            [] if python_reported else ["the Python support change is missing from breaking_changes"],
            ["breaking_changes"],
            "Python support change is reported under breaking changes"
            if python_changed
            else "no Python support change in the range",
            "Python support change is not reported under breaking changes",
        )
    )

    required = [item for item in facts.get("must_mention", []) if item.get("terms")]
    unmet = [item for item in required if not _requirement_met(notes, item)]
    checks.append(
        _passed_or(
            [f"missing from {LABELS.get(item['section'], 'the notes')}: {item['text']}" for item in unmet],
            [key for item in unmet for key in _requirement_sections(item)],
            f"all {len(required)} must-mention facts are in the notes",
            f"must-mention facts missing: {len(unmet)} of {len(required)} ("
            + "; ".join(item["text"].split(":")[0] for item in unmet)
            + ")",
        )
    )

    skipped = [item["title"] for _, item in _items(notes) if item["title"].strip().lower() in SKIPPED_BULLET_TITLES]
    checks.append(
        _passed_or(
            [f"remove the bullet '{title}': the project leaves out that kind" for title in skipped],
            _sections_with(notes, lambda value: any(title in value for title in skipped)),
            "no bullets of left-out kinds",
            f"bullets the project leaves out: {', '.join(skipped)}",
        )
    )

    tooling = [(key, item["title"]) for key, item in _items(notes) if MAINTAINER_TOOLS.search(_item_text(item))]
    checks.append(
        _passed_or(
            [
                f"the item '{title}' is about maintainer tooling (build, package manager, test runner): leave it out"
                for _, title in tooling
            ],
            list(dict.fromkeys(key for key, _ in tooling)),
            "no maintainer tooling in the notes",
            f"{len(tooling)} item(s) describe maintainer tooling: {', '.join(title for _, title in tooling)}",
        )
    )

    repeated = _repeated_changes(notes)
    checks.append(
        _passed_or(
            [
                f"`{name}` is described in changed and again in fixed: if both items describe the same change, keep it "
                "once, in the section the rules give it (fixed, or changed for a new check that raises an error); if "
                "they are different changes, keep both and make each text say what it is about"
                for name in repeated
            ],
            ["changed", "fixed"],
            "no change is described twice",
            f"changed and fixed describe the same change of: {', '.join(repeated)}",
        )
    )

    noise = [
        name for name, pattern in (("pull request numbers", PR_REFERENCE), ("links", LINK)) if pattern.search(text)
    ]
    checks.append(
        _passed_or(
            [f"remove the {' and '.join(noise)}"],
            _sections_with(notes, lambda value: bool(PR_REFERENCE.search(value) or LINK.search(value))),
            "no pull request numbers or links",
            f"found {' and '.join(noise)} in the text",
        )
        if noise
        else Check(True, "no pull request numbers or links")
    )

    words_in_title = len(notes.get("release_title", "").split())
    low, high = TITLE_WORDS
    wrong_length = not low <= words_in_title <= high
    checks.append(
        _passed_or(
            [f"the release title has {words_in_title} words: write four to nine words"] if wrong_length else [],
            ["release_title"],
            f"release title has {words_in_title} words",
            f"release title has {words_in_title} words",
        )
    )

    too_long = _too_long(notes)
    checks.append(
        _passed_or(
            [f"too long: {line}" for line in too_long],
            _long_sections(notes),
            "the title and every item are within their length limits",
            f"too long: {'; '.join(too_long[:4])}" + (f"; and {len(too_long) - 4} more" if len(too_long) > 4 else ""),
        )
    )

    too_short, short_keys = _too_short(notes)
    checks.append(
        _passed_or(
            [f"too short: {line}" for line in too_short],
            short_keys,
            "the title and every item have enough text",
            f"too short: {'; '.join(too_short[:4])}"
            + (f"; and {len(too_short) - 4} more" if len(too_short) > 4 else ""),
        )
    )
    return checks


def _where(notes: dict[str, Any], key: str) -> str:
    """Return the text of one key of the notes (the release title or a section)."""
    return notes.get("release_title", "") if key == "release_title" else _section_text(notes, key)


def _repeated_changes(notes: dict[str, Any]) -> list[str]:
    """Return the functions that an item of ``changed`` and an item of ``fixed`` both describe in similar words."""

    def names(item: dict[str, str]) -> set[str]:
        return {
            token.removesuffix("()")
            for token in BACKTICKED.findall(_item_text(item))
            if IDENTIFIER.match(token) and ("_" in token or token.endswith("()"))
        }

    found: list[str] = []
    for changed in notes.get("changed") or []:
        for fixed in notes.get("fixed") or []:
            shared = names(changed) & names(fixed)
            if shared and _similar(_long_words(_item_text(changed)), _long_words(_item_text(fixed))):
                found += sorted(shared)
    return list(dict.fromkeys(found))


def _too_long(notes: dict[str, Any]) -> list[str]:
    """Return a description of every string that is longer than its limit (the limits are not in the schema)."""
    found = []
    title = notes.get("release_title", "")
    if len(title) > RELEASE_TITLE_MAX_CHARS:
        found.append(f"release title ({len(title)} characters, at most {RELEASE_TITLE_MAX_CHARS})")
    for _, item in _items(notes):
        if len(item["title"]) > ITEM_TITLE_MAX_CHARS:
            found.append(
                f"title of '{item['title'][:30]}...' ({len(item['title'])} characters, at most {ITEM_TITLE_MAX_CHARS})"
            )
        if len(item["text"]) > ITEM_TEXT_MAX_CHARS:
            found.append(f"text of '{item['title']}' ({len(item['text'])} characters, at most {ITEM_TEXT_MAX_CHARS})")
    return found


def _too_short(notes: dict[str, Any]) -> tuple[list[str], list[str]]:
    """Return a description of every string below its minimum (the code may have cut text away) and their keys."""
    found: list[str] = []
    keys: list[str] = []
    title = notes.get("release_title", "")
    if len(title) < RELEASE_TITLE_MIN_CHARS:
        found.append(f"release title ({len(title)} characters, at least {RELEASE_TITLE_MIN_CHARS})")
        keys.append("release_title")
    for key in SECTION_KEYS:
        for item in notes.get(key) or []:
            if len(item["title"]) < ITEM_TITLE_MIN_CHARS:
                found.append(
                    f"title of '{item['text'][:30]}...' ({len(item['title'])} characters, "
                    f"at least {ITEM_TITLE_MIN_CHARS})"
                )
            elif len(item["text"]) < ITEM_TEXT_MIN_CHARS:
                found.append(
                    f"text of '{item['title']}' ({len(item['text'])} characters, at least {ITEM_TEXT_MIN_CHARS})"
                )
            else:
                continue
            if key not in keys:
                keys.append(key)
    return found, keys


def _long_sections(notes: dict[str, Any]) -> list[str]:
    """Return the keys of the notes that hold a string over its limit."""
    keys = ["release_title"] if len(notes.get("release_title", "")) > RELEASE_TITLE_MAX_CHARS else []
    for key in SECTION_KEYS:
        if any(
            len(item["title"]) > ITEM_TITLE_MAX_CHARS or len(item["text"]) > ITEM_TEXT_MAX_CHARS
            for item in notes.get(key) or []
        ):
            keys.append(key)
    return keys
