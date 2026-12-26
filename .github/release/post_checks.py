"""Deterministic checks of a drafted post against the message it was written from.

The checks read only the post and the prompt (the context pack and the task block), so they run without a model and
give the same answer every time. They find what a reader of the log would otherwise have to look for by eye: a link or
an install command that is not in the context, a number or a function name the model made up, a post that is too
long, one that opens with the package name, one that hides a breaking change behind the install instructions, one that
ends with something other than one question, one with Markdown that the platform shows as typed, or one that sounds like
generated text.

The task block asks for each command on its own line, so a line with a command has to be exactly a documented one, a
list marker and code marks aside. A command after a label or inside a sentence is therefore reported, whether or not it
was changed: a reader who copies that line gets more than the command. The documented commands are still found wherever
they stand, for the checks of the install routes, the length and the highlights.

A failed check is a warning for the person who reads the log, never an automatic rewrite: whether a post is good is a
matter for the maintainer (and, in the experiment with the models, for the judges), these checks only keep the facts
and the rules of the task block honest.
"""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass
import re
import string

from post_prompts import (
    FACEBOOK_MAX_WORDS,
    FACEBOOK_MIN_WORDS,
    LINKEDIN_MAX_CHARS,
    LINKEDIN_MIN_CHARS,
    MAX_HIGHLIGHTS,
)

# The first word of a line that is a command to type, in the documentation and in a post.
COMMAND = re.compile(r"^\s*(?:pip3?|uv|conda|mamba|bash|irm)\s")
# The start of a command that installs or changes a package, anywhere in a line. It needs an argument: "pip install or
# conda" and "just pip install it" are ways of speaking, not commands.
SUBCOMMAND = r"(?:install|add|uninstall|remove|create|update|upgrade)"
# An option of the installer before what it is told to do, with its value if it has one: "pip --isolated install".
OPTION = rf"(?:\s+-[\w-]+(?:=\S+|\s+(?!{SUBCOMMAND}\b)[^-\s]\S*)?)"
PACKAGE_COMMAND = re.compile(
    rf"(?<![\w-])(?:(?:pip3?|conda|mamba|uv\s+pip|uv){OPTION}*\s+{SUBCOMMAND}"
    r"(?=\s+(?!(?:it|this|that|the|them|or|and)\b)[\w\"'\-])"
    r"|bash\s+<\(|irm\s+https?:)"
)
# What may stand before a command on its own line.
LIST_MARKER = re.compile(r"^\s*(?:(?:[-*\u2022]|\d{1,2}[.)])\s+)?")
ROUTE_OF = {
    "bash": "installer",
    "irm": "installer",
    "pip": "pip",
    "pip3": "pip",
    "uv": "pip",
    "conda": "conda",
    "mamba": "conda",
}
URL = re.compile(r"https?://[^\s)>\]]+")
HASHTAG = re.compile(r"(?<!\w)#[A-Za-z]")
LIST_ITEM = re.compile(r"\s*(?:[-*\u2022]|\d{1,2}[.)])\s")
LIST_NUMBER = re.compile(r"^\s*\d{1,2}[.)](?=\s)", re.MULTILINE)
# A list under such a line is the list of what breaks, not the highlights of the release. "no longer" counts only with
# a word such as "supported": "You no longer need to:" opens a list of benefits.
BREAKING_HEADING = re.compile(
    r"\b(?:break|breaks|breaking)\b|no longer (?:supported|available|accepted|included|maintained|works?|exists?)\b"
    r"|before you upgrade|heads[- ]up",
    re.IGNORECASE,
)
# "break" in these uses announces nothing: "Break down large datasets", "take a break", "record-breaking".
ORDINARY_BREAK = re.compile(
    r"\b(?:take|takes|taking|give|gives|giving)(?:\s+\w+)?\s+a\s+break\b|\brecord-breaking\b"
    r"|\bbreak(?:s|ing)?(?:[^\S\n]+|-)(?:down|free|out|through|into|even|records?)\b",
    re.IGNORECASE,
)
# A list item that says itself that it is a breaking change, with a label ("Breaking: ...", "Breaking changes - ...") or
# a note ("... (breaking)"). The words in the middle of a feature or a fix are not such a label.
BREAKING_ITEM = re.compile(
    r"^(?:\s*\d{1,2}[.)])?\W*breaking(?:[\s_-]+changes?)?[\s*_]*(?::|[\u2013\u2014]|-(?=\s))"
    r"|\(breaking(?:[\s_-]+changes?)?\)",
    re.IGNORECASE,
)
# "No breaking changes" and "nothing breaks" announce no such list.
NOTHING_BREAKS = re.compile(
    r"\b(?:no|zero|without(?: any)?)\s+(?:\w+\s+)?break(?:s|ing)\b|\bnothing\b[^.:]{0,30}\bbreak(?:s|ing)?\b"
    r"|(?:\bnot|n['\u2019]t)\s+break\b|\bbreaking changes:\s*none\b",
    re.IGNORECASE,
)
# Marks that LinkedIn and Facebook show as typed: bold, italics, code, links written as [text](url), headings and
# "*" bullets. Emphasis needs both marks, outside a word: ds_utils, mean_abs and __init__ are names, not emphasis.
MARKDOWN = re.compile(
    r"`|\]\(https?:|^\s*#{1,6}\s|^\s*\*\s"
    r"|(?<![\w*])\*{2,3}[^\s*](?:[^\n]*?[^\s*])?\*{2,3}(?![\w*])"
    r"|(?<![\w*])\*[^\s*](?:[^*\n]*[^\s*])?\*(?![\w*])"
    r"|(?<![\w/])__(?![a-z0-9_]+__(?!\w))[^\s_](?:[^\n]*?[^\s_])?__(?![\w/])"
    r"|(?<![\w/])_[^\s_](?:[^_\n]*[^\s_])?_(?![\w/])",
    re.MULTILINE,
)
ASK = re.compile(
    r"(please|kindly)?\s*(like|star|share|follow)\b[^.\n]{0,25}\b(this|post|repo|us|project)\b", re.IGNORECASE
)
PACKAGE_WORDS = ("Data Science Utils", "data-science-utils", "ds_utils")
# The name of the package on PyPI and Anaconda: a command that does not carry it installs something else (a dependency).
PACKAGE_DISTRIBUTION = "data-science-utils"
CODE_NAME = re.compile(r"\b(?:ds_utils(?:\.\w+)*|[a-z]+_[a-z_]+)\b")
# Words that tell a reader that something breaks or must be done differently; one of them (as a whole word) has to come
# before the install instructions when the release page lists breaking changes. A word such as "requires" is left out:
# a highlight like "requires Python 3.11" says nothing about a break.
BREAKING_WORDS = (
    "breaking",
    "break",
    "breaks",
    "broken",
    "no longer",
    "drops",
    "dropped",
    "removed",
    "removes",
    "moved",
    "renamed",
    "importerror",
)
# Phrases that readers recognize as generated text (posts with them get fewer reactions).
STOCK_PATTERNS = (
    r"here'?s why",
    r"it'?s not [^.\n]{1,40}, it'?s",
    "\u2192",
    r"game[- ]chang",
    r"\bdelve",
    r"\bunlock",
    r"(excited|thrilled|proud) to (announce|share)",
    r"ever-evolving",
    r"\bleverag",
    r"\bseamless",
)


@dataclass(frozen=True)
class PostCheck:
    """The result of one check, for the log: it passed or it is a warning, and what was found."""

    ok: bool
    text: str
    detail: str = ""

    def __str__(self) -> str:
        """Format as ``OK`` or ``WARN``, the check and what was found."""
        return f"{'OK  ' if self.ok else 'WARN'} {self.text}" + (f" ({self.detail})" if self.detail else "")


def section(prompt: str, tag: str) -> str:
    """Return the text between ``<tag ...>`` and ``</tag>`` of the prompt (empty when there is none).

    The tag name must match exactly: ``<links_to_use_extra>`` is not ``<links_to_use>``. Attributes are allowed on the
    opening tag (``<release version="1.1.0">``). The context builder refuses the same tags in the text it takes in.
    """
    found = re.search(rf"<{tag}(?:\s[^>]*)?>(.*?)</{tag}\s*>", prompt, re.DOTALL)
    return found.group(1) if found else ""


def _unfenced(line: str) -> str:
    """Return a line without the space and the backticks around it (a command may be written as inline code)."""
    return line.strip().strip("`").strip()


def _commands(text: str) -> list[str]:
    """Return the install commands among the lines of ``text``, in order and without the code marks around them."""
    return [_unfenced(line) for line in text.splitlines() if COMMAND.match(_unfenced(line))]


def install_commands(prompt: str) -> list[str]:
    """Return the install commands of the ``<how_to_install>`` part of the prompt, in the order of the documentation."""
    return _commands(section(prompt, "how_to_install"))


def _route(command: str) -> str:
    """Return the route of an install command: ``installer`` (the scripts), ``pip`` or ``conda``."""
    return ROUTE_OF[command.split()[0]]


def _installs_package(command: str) -> bool:
    """Return whether ``command`` installs the package itself: an installer script, or a command that names it.

    The installation page also has commands for an optional dependency (``conda install conda-forge::...``): such a
    command is a valid line of the context, but it does not make the route of the package shown.
    """
    return _route(command) == "installer" or PACKAGE_DISTRIBUTION in command


def _spaced(command: str) -> str:
    """Return the pattern of ``command``: its words, with any space between them."""
    return r"\s+".join(re.escape(word) for word in command.split())


def _known_commands(line: str, commands: Collection[str]) -> list[tuple[int, int, str]]:
    """Return where the ``commands`` of the context stand in ``line``: (start, end, command), in order.

    The words are the same, whatever space stands between them (the check of the whole line compares the space too). A
    command with something added to it (a flag, an extra, a longer name) is not the command of the context.
    """
    found: list[tuple[int, int, str]] = []
    for command in sorted(commands, key=len, reverse=True):
        for match in re.finditer(rf"(?<![\w-]){_spaced(command)}(?![\w\[\-=/]|\.\w|\s+-+\w)", line):
            if all(match.end() <= start or match.start() >= end for start, end, _ in found):
                found.append((match.start(), match.end(), command))
    return sorted(found)


def _without_commands(line: str, found: list[tuple[int, int, str]]) -> str:
    """Return ``line`` without the commands found in it and without the code marks that are then empty."""
    for start, end, _ in reversed(found):
        line = line[:start] + line[end:]
    return re.sub(r"`\s*`", "", line) if found else line


def _own_line(line: str) -> str:
    """Return what ``line`` holds apart from a list marker and the code marks around it."""
    return _unfenced(LIST_MARKER.sub("", line, count=1))


def _post_commands(post: str, context_commands: Collection[str]) -> list[str]:
    """Return the install commands of ``post`` in order, changed or not, wherever they stand."""
    commands: list[str] = []
    for line in post.splitlines():
        found = _known_commands(line, context_commands)
        masked = line
        for start, end, _ in found:  # filler of the same length: the positions stay those of the line
            masked = masked[:start] + "`" * (end - start) + masked[end:]
        starts = [match.start() for match in PACKAGE_COMMAND.finditer(masked)]
        other = [  # each one ends where the next one, or a documented one, starts
            (start, masked[start:end].split("`")[0].rstrip(" .,;:"))
            for start, end in zip(starts, [*starts[1:], len(masked)])
        ]
        if not found and not other and COMMAND.match(_own_line(line)):
            other = [(0, _own_line(line))]  # a command that installs nothing
        commands += [command for _, command in sorted([(start, command) for start, _, command in found] + other)]
    return commands


def _not_documented(lines: list[str], context_commands: Collection[str]) -> list[str]:
    """Return the lines that hold a command and are not exactly one command of the context."""
    return [
        line.strip()
        for line in lines
        if _own_line(line) not in context_commands and _post_commands(line, context_commands)
    ]


def _is_highlight(item: str, heading: str, context_commands: Collection[str]) -> bool:
    """Return whether a list item tells what the release brings: it is no link, no command and no breaking change."""
    if URL.search(item) or PACKAGE_COMMAND.search(item) or _known_commands(item, context_commands):
        return False
    if BREAKING_ITEM.search(item) and not NOTHING_BREAKS.search(item):
        return False
    heading = ORDINARY_BREAK.sub("", heading)
    return not BREAKING_HEADING.search(heading) or bool(NOTHING_BREAKS.search(heading))


def _highlights(lines: list[str], context_commands: Collection[str]) -> int:
    """Count the list items that are highlights (see ``_is_highlight``), each under the line that heads its list."""
    count, heading, in_item = 0, "", False
    for line in lines:
        if LIST_ITEM.match(line):
            in_item = True
            count += _is_highlight(line, heading, context_commands)
        elif not line.strip():
            in_item = False
        # An indented line right under an item is the rest of that item, unless it ends like a heading.
        elif not (in_item and line[0].isspace() and not line.rstrip(" \t*_").endswith(":")):
            heading, in_item = line, False
    return count


def _urls(text: str) -> set[str]:
    """Return the links of ``text`` without the punctuation that ends a sentence."""
    return {url.rstrip(".,;:!?") for url in URL.findall(text)}


def _post_links(lines: list[str], context_commands: Collection[str]) -> set[str]:
    """Return the links of a post as they are written, those of a line that is a command of the context aside."""
    return _urls("\n".join(line for line in lines if _own_line(line) not in context_commands))


def counted_length(post: str, install_lines: Collection[str]) -> tuple[int, int]:
    """Return the characters and the words that count against the length: not the install commands, not the links."""
    kept = []
    for line in post.strip().splitlines():
        found = _known_commands(line, install_lines)
        left = _without_commands(line, found)
        # What is left of a command line may be only its list marker and punctuation: that is not text of the post.
        bare = found and not LIST_MARKER.sub("", left, count=1).strip(string.punctuation + " \t")
        if "http" not in line and left.strip() and not bare:
            kept.append(left)
    counted = "\n".join(kept)
    return len(counted), len(counted.split())


def check_post(post: str, platform: str, prompt: str) -> list[PostCheck]:
    """Check ``post`` (written for ``platform``) against ``prompt``, the message the model got; return every result."""
    post = post.strip()
    lines = [line for line in post.splitlines() if line.strip()]
    if not lines:
        return [PostCheck(False, "the post has text", "the answer is empty")]
    context_commands = install_commands(prompt)
    install_lines = set(context_commands)
    allowed_urls = _urls(section(prompt, "links_to_use"))
    post_commands = _post_commands(post, install_lines)
    results: list[PostCheck] = []

    def check(text: str, ok: bool, detail: str = "") -> None:
        results.append(PostCheck(bool(ok), text, detail))

    # Links: only the ones given, all of them, none in the first two lines (where the reader decides to read on).
    urls = _post_links(lines, install_lines)
    check("links: only the given URLs", urls <= allowed_urls, f"found {sorted(urls)}")
    check("links: all given URLs present", allowed_urls <= urls, f"missing {sorted(allowed_urls - urls)}")
    check("links: none in the first two lines", not URL.search(" ".join(lines[:2])))

    # Install routes: commands copied exactly, every route of the context shown, in the order of the context.
    changed = _not_documented(lines, install_lines)
    check(
        "install commands copied exactly from the context, each on its own line",
        bool(post_commands) and not changed,
        f"{len(post_commands)} commands" + (f", lines to look at: {changed}" if changed else ""),
    )
    package_commands = [command for command in context_commands if _installs_package(command)]
    shown_commands = [command for command in post_commands if _installs_package(command)]
    wanted = {command.split()[0] for command in package_commands}
    shown = {command.split()[0] for command in shown_commands}
    check(
        "every install route of the context is shown (with a command that installs the package)",
        wanted <= shown,
        f"missing {sorted(wanted - shown)}",
    )
    context_routes, post_routes = _routes_in_order(package_commands), _routes_in_order(shown_commands)
    check(
        "install routes in the order of the context (the preferred route first)",
        post_routes == [route for route in context_routes if route in post_routes]
        and set(context_routes) <= set(post_routes),
        f"context {context_routes}, post {post_routes}",
    )

    # Length, without the install commands and the lines with links (the task block says so).
    characters, words = counted_length(post, install_lines)
    if platform == "linkedin":
        check(
            f"length {LINKEDIN_MIN_CHARS}-{LINKEDIN_MAX_CHARS} characters (without install commands and links)",
            LINKEDIN_MIN_CHARS <= characters <= LINKEDIN_MAX_CHARS,
            f"{characters} counted, {len(post)} in total",
        )
    else:
        check(
            f"length {FACEBOOK_MIN_WORDS}-{FACEBOOK_MAX_WORDS} words (without install commands and links)",
            FACEBOOK_MIN_WORDS <= words <= FACEBOOK_MAX_WORDS,
            f"{words} counted, {len(post.split())} in total",
        )

    check("no hashtags", not HASHTAG.search(post))

    # Facts: a number or a name that is not in the prompt was made up, or derived (a sum, say): look at it.
    prompt_numbers = set(re.findall(r"\d+(?:\.\d+)*", prompt))
    post_numbers = set(re.findall(r"(?<![\w.])\d+(?:\.\d+)*(?![\w])", LIST_NUMBER.sub("", post)))
    unknown_numbers = sorted(number for number in post_numbers if number not in prompt_numbers)
    check(
        "numbers all appear in the prompt (a derived one needs a manual look)",
        not unknown_numbers,
        f"not in prompt: {unknown_numbers}",
    )
    unknown_names = sorted(name for name in set(CODE_NAME.findall(post)) if name not in prompt)
    check("code names all appear in the prompt", not unknown_names, f"missing {unknown_names}")

    # Shape: the opening (LinkedIn), the closing question, breaking changes before the install instructions, the
    # highlights (LinkedIn). The opening and the number of highlights are rules of the LinkedIn task block only.
    if platform == "linkedin":
        opening = lines[0]
        version = re.search(r'<release version="([^"]+)"', prompt)
        leading = [*PACKAGE_WORDS, *([version.group(1)] if version else [])]
        check(
            "hook: the opening line does not carry the package name or version",
            not any(word.lower() in opening.lower() for word in leading),
            opening[:120],
        )
    check(
        "closing line is exactly one question",
        lines[-1].rstrip().endswith("?") and lines[-1].count("?") == 1,
        f"{post.count('?')} question marks in the whole post",
    )
    release_page = section(prompt, "release")
    if re.search(r"^(?:#{1,4}\s*|\*\*\s*)Breaking Changes\b", release_page, re.IGNORECASE | re.MULTILINE):
        places = [re.search(_spaced(command), post) for command in post_commands]
        first_command = min((place.start() for place in places if place), default=len(post))
        before = ORDINARY_BREAK.sub("", post[:first_command]).lower()
        check(
            "breaking changes are said before the install instructions",
            bool(post_commands) and any(re.search(rf"\b{re.escape(word)}\b", before) for word in BREAKING_WORDS),
            "the release page lists breaking changes",
        )
    else:
        check("breaking changes are said before the install instructions", True, "the release page lists none")
    if platform == "linkedin":
        highlights = _highlights(post.splitlines(), install_lines)  # with the blank lines: they end an item
        check(f"at most {MAX_HIGHLIGHTS} highlights", highlights <= MAX_HIGHLIGHTS, f"{highlights} highlights")

    marks = sorted({mark.strip() for mark in MARKDOWN.findall(post)})
    check("plain text: no Markdown (the platform shows it as typed)", not marks, f"found {marks}" if marks else "")

    # Tone: no asks for likes and stars, none of the phrases of generated text.
    ask = ASK.search(post)
    check("no ask for likes, stars or shares", not ask, ask.group(0).strip() if ask else "")
    stock = [pattern for pattern in STOCK_PATTERNS if re.search(pattern, post, re.IGNORECASE)]
    check("stock phrases of generated text: none found", not stock, f"found {stock}" if stock else "")
    return results


def _routes_in_order(commands: list[str]) -> list[str]:
    """Return the routes of ``commands`` in the order of their first appearance, each once."""
    seen: list[str] = []
    for command in commands:
        route = _route(command)
        if route not in seen:
            seen.append(route)
    return seen
