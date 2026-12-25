"""Deterministic checks of a drafted post against the message it was written from.

The checks read only the post and the prompt (the context pack and the task block), so they run without a model and
give the same answer every time. They find what a reader of the log would otherwise have to look for by eye: a link or
an install command that is not in the context, a number or a function name the model made up, a post that is too
long, one that opens with the package name, one that hides a breaking change behind the install instructions, one that
ends with something other than one question, one with Markdown that the platform shows as typed, or one that sounds like
generated text.

A post writes a command in many ways: on its own line, as inline code, after a label or inside a sentence. The commands
of the context are found wherever they stand, and anything else that reads as an install command is reported.

A failed check is a warning for the person who reads the log, never an automatic rewrite: whether a post is good is a
matter for the maintainer (and, in the experiment with the models, for the judges), these checks only keep the facts
and the rules of the task block honest.
"""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass
import re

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
PACKAGE_COMMAND = re.compile(
    r"(?<![\w-])(?:(?:pip3?|conda|mamba|uv pip|uv) (?:install|add|uninstall|remove|create|update|upgrade)"
    r"(?=\s+(?!(?:it|this|that|the|them|or|and)\b)[\w\"'\-])"
    r"|bash <\(|irm https?:)"
)
# What a line may have before its command: a list marker and a short label ("- **PyPI:** `").
LEAD = re.compile(r"^\s*(?:(?:[-*\u2022]|\d{1,2}[.)])\s+)?(?:\*\*)?(?:[^:`]{0,40}:(?:\*\*)?(?=\s))?[\s`]*")
# What may follow a command of the context: punctuation, a closing mark, a remark, or "or"/"and" before another one.
AFTER_COMMAND = re.compile(r"\s*(?:$|[.,:!?)\]/(#`\"'\u2019\u201d\u2013\u2014\u2192]|-\s|(?:or|and)\b)")
# A command inside a sentence may also be followed by the rest of the sentence: "run pip install x to get started".
SENTENCE_GOES_ON = re.compile(
    r"\s+(?:after|also|alone|as|before|first|for|from|if|in|instead|is|now|on|so|then|to|today|too|when|which|will"
    r"|with)\b"
)
# A shell operator after a command: what follows it is run as well.
SHELL_CHAIN = re.compile(r"[\s\"']*(?:&&|\|\||[;|&>])[\s`\"']*")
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
# A list under such a line is the list of what breaks, not the highlights of the release.
BREAKING_HEADING = re.compile(r"\b(?:break|breaks|breaking)\b|no longer|before you upgrade|heads[- ]up", re.IGNORECASE)
# "No breaking changes" and "nothing breaks" announce no such list.
NOTHING_BREAKS = re.compile(
    r"\b(?:no|zero|without(?: any)?)\s+(?:\w+\s+)?break(?:s|ing)\b|\bnothing\b[^.:]{0,30}\bbreak(?:s|ing)?\b"
    r"|(?:\bnot|n['\u2019]t)\s+break\b|\bbreaking changes:\s*none\b",
    re.IGNORECASE,
)
# Marks that LinkedIn and Facebook show as typed: bold, code, links written as [text](url), headings, "*" bullets.
MARKDOWN = re.compile(r"\*\*|`|\]\(https?:|^\s*#{1,6}\s|^\s*\*\s", re.MULTILINE)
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


def _known_commands(line: str, commands: Collection[str]) -> list[tuple[int, int, str]]:
    """Return where the ``commands`` of the context stand in ``line``, unchanged: (start, end, command), in order.

    A command with something added to it (a flag, an extra, a longer name) is not the command of the context.
    """
    found: list[tuple[int, int, str]] = []
    for command in sorted(commands, key=len, reverse=True):
        for match in re.finditer(rf"(?<![\w-]){re.escape(command)}(?![\w\[\-=/]|\.\w|\s+-+\w)", line):
            if all(match.end() <= start or match.start() >= end for start, end, _ in found):
                found.append((match.start(), match.end(), command))
    return sorted(found)


def _without_commands(line: str, found: list[tuple[int, int, str]]) -> str:
    """Return ``line`` without the commands found in it and without the code marks that are then empty."""
    for start, end, _ in reversed(found):
        line = line[:start] + line[end:]
    return re.sub(r"`\s*`", "", line)


def _goes_on(line: str, end: int, command_starts: set[int], in_sentence: bool) -> bool:
    """Return whether what follows the command that ends at ``end`` makes it another command than the documented one.

    ``x pandas`` installs one more package and ``x; pip uninstall y`` runs one more command. A second command of the
    context after ``;`` or ``&&`` is fine, and inside a sentence the sentence may go on.
    """
    rest = line[end:]
    chain = SHELL_CHAIN.match(rest)
    if chain:
        following = end + chain.end()
        return following < len(line) and following not in command_starts
    if AFTER_COMMAND.match(rest):
        return False
    return not (in_sentence and SENTENCE_GOES_ON.match(rest))


def _post_commands(post: str, context_commands: Collection[str]) -> list[tuple[str, bool]]:
    """Return the install commands of ``post`` in order, each with whether it is one of the context, unchanged."""
    commands: list[tuple[str, bool]] = []
    for line in post.splitlines():
        found = _known_commands(line, context_commands)
        left = _without_commands(line, found)
        commands += [(command, True) for _, _, command in found]
        other = [left[match.start() :].split("`")[0].rstrip(" .,;:") for match in PACKAGE_COMMAND.finditer(left)]
        offset = len(line) - len(LEAD.sub("", line, count=1))  # where a command that starts the line would be
        starts = {start for start, _, _ in found}
        other += [
            line[start:].rstrip("` .,;:")
            for start, end, _ in found
            if _goes_on(line, end, starts, in_sentence=start != offset)
        ]
        if not other and offset not in starts and COMMAND.match(line[offset:]):
            other.append(line[offset:].rstrip("` .,;:"))  # a command that installs nothing from the context
        commands += [(command, False) for command in dict.fromkeys(other)]
    return commands


def _highlights(lines: list[str], context_commands: Collection[str]) -> int:
    """Count the list items that are highlights: no link, no command, and not under a line that announces a break."""
    count, heading = 0, ""
    for line in lines:
        if not LIST_ITEM.match(line):
            heading = line
        elif not (
            URL.search(line)
            or PACKAGE_COMMAND.search(line)
            or _known_commands(line, context_commands)
            or (BREAKING_HEADING.search(heading) and not NOTHING_BREAKS.search(heading))
        ):
            count += 1
    return count


def _urls(text: str) -> set[str]:
    """Return the links of ``text`` without the punctuation that ends a sentence."""
    return {url.rstrip(".,;:!?") for url in URL.findall(text)}


def counted_length(post: str, install_lines: Collection[str]) -> tuple[int, int]:
    """Return the characters and the words that count against the length: not the install commands, not the links."""
    kept = []
    for line in post.strip().splitlines():
        left = _without_commands(line, _known_commands(line, install_lines))
        if "http" not in line and re.search(r"\w", left):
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
    written = _post_commands(post, install_lines)
    post_commands = [command for command, _ in written]
    # A command of the context may have a link in it: that link is part of the command, not a link of the post.
    text_lines = [_without_commands(line, _known_commands(line, install_lines)) for line in lines]
    results: list[PostCheck] = []

    def check(text: str, ok: bool, detail: str = "") -> None:
        results.append(PostCheck(bool(ok), text, detail))

    # Links: only the ones given, all of them, none in the first two lines (where the reader decides to read on).
    urls = _urls("\n".join(text_lines))
    check("links: only the given URLs", urls <= allowed_urls, f"found {sorted(urls)}")
    check("links: all given URLs present", allowed_urls <= urls, f"missing {sorted(allowed_urls - urls)}")
    check("links: none in the first two lines", not URL.search(" ".join(lines[:2])))

    # Install routes: commands copied exactly, every route of the context shown, in the order of the context.
    changed = [command for command, exact in written if not exact]
    check(
        "install commands copied exactly from the context",
        bool(written) and not changed,
        f"{len(written)} commands" + (f", not from the context: {changed}" if changed else ""),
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
        first_command = min((post.find(command) for command in post_commands if command in post), default=len(post))
        before = post[:first_command].lower()
        check(
            "breaking changes are said before the install instructions",
            bool(post_commands) and any(re.search(rf"\b{re.escape(word)}\b", before) for word in BREAKING_WORDS),
            "the release page lists breaking changes",
        )
    else:
        check("breaking changes are said before the install instructions", True, "the release page lists none")
    if platform == "linkedin":
        highlights = _highlights(lines, install_lines)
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
