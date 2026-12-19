"""Deterministic checks of a drafted post against the message it was written from.

The checks read only the post and the prompt (the context pack and the task block), so they run without a model and
give the same answer every time. They find what a reader of the log would otherwise have to look for by eye: a link or
an install command that is not in the context, a number or a function name the model made up, a post that is too
long, one that opens with the package name, one that hides a breaking change behind the install instructions, one that
ends with something other than one question, or one that sounds like generated text.

A failed check is a warning for the person who reads the log, never an automatic rewrite: whether a post is good is a
matter for the maintainer (and, in the experiment with the models, for the judges), these checks only keep the facts
and the rules of the task block honest.
"""

from __future__ import annotations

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
BULLET = re.compile(r"\s*([-*\u2022])\s")
ASK = re.compile(
    r"(please|kindly)?\s*(like|star|share|follow)\b[^.\n]{0,25}\b(this|post|repo|us|project)\b", re.IGNORECASE
)
PACKAGE_WORDS = ("Data Science Utils", "data-science-utils", "ds_utils")
CODE_NAME = re.compile(r"\b(?:ds_utils(?:\.\w+)*|[a-z]+_[a-z_]+)\b")
# Words that tell a reader that something breaks or must be done differently; one of them has to come before the
# install instructions when the release page lists breaking changes.
BREAKING_WORDS = (
    "breaking",
    "breaks",
    "no longer",
    "drops",
    "dropped",
    "removed",
    "removes",
    "moved",
    "renamed",
    "requires",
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
    """Return the text between ``<tag ...>`` and ``</tag>`` of the prompt (empty when there is none)."""
    found = re.search(rf"<{tag}[^>]*>(.*?)</{tag}>", prompt, re.DOTALL)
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


def _urls(text: str) -> set[str]:
    """Return the links of ``text`` without the punctuation that ends a sentence."""
    return {url.rstrip(".,;:!?") for url in URL.findall(text)}


def counted_length(post: str, install_lines: set[str]) -> tuple[int, int]:
    """Return the characters and the words that count against the length: not the install commands, not the links."""
    lines = [line for line in post.strip().splitlines() if line.strip()]
    counted = "\n".join(line for line in lines if _unfenced(line) not in install_lines and "http" not in line)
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
    post_commands = _commands(post)
    text_lines = [line for line in lines if _unfenced(line) not in install_lines]  # a command is not a link
    results: list[PostCheck] = []

    def check(text: str, ok: bool, detail: str = "") -> None:
        results.append(PostCheck(bool(ok), text, detail))

    # Links: only the ones given, all of them, none in the first two lines (where the reader decides to read on).
    urls = _urls("\n".join(text_lines))
    check("links: only the given URLs", urls <= allowed_urls, f"found {sorted(urls)}")
    check("links: all given URLs present", allowed_urls <= urls, f"missing {sorted(allowed_urls - urls)}")
    check("links: none in the first two lines", not URL.search(" ".join(lines[:2])))

    # Install routes: commands copied exactly, every route of the context shown, in the order of the context.
    check(
        "install commands copied exactly from the context",
        bool(post_commands) and all(command in install_lines for command in post_commands),
        f"{len(post_commands)} command lines",
    )
    wanted = {command.split()[0] for command in install_lines}
    shown = {command.split()[0] for command in post_commands}
    check("every install route of the context is shown", wanted <= shown, f"missing {sorted(wanted - shown)}")
    context_routes, post_routes = _routes_in_order(context_commands), _routes_in_order(post_commands)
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
    post_numbers = set(re.findall(r"(?<![\w.])\d+(?:\.\d+)*(?![\w])", post))
    unknown_numbers = sorted(number for number in post_numbers if number not in prompt_numbers)
    check(
        "numbers all appear in the prompt (a derived one needs a manual look)",
        not unknown_numbers,
        f"not in prompt: {unknown_numbers}",
    )
    unknown_names = sorted(name for name in set(CODE_NAME.findall(post)) if name not in prompt)
    check("code names all appear in the prompt", not unknown_names, f"missing {unknown_names}")

    # Shape: the opening, the closing question, breaking changes before the install instructions, the highlights.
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
    if re.search(r"^#{2,4}\s*Breaking Changes\b", release_page, re.IGNORECASE | re.MULTILINE):
        first_command = min((post.find(command) for command in post_commands if command in post), default=len(post))
        before = post[:first_command].lower()
        check(
            "breaking changes are said before the install instructions",
            any(word in before for word in BREAKING_WORDS),
            "the release page lists breaking changes",
        )
    else:
        check("breaking changes are said before the install instructions", True, "the release page lists none")
    bullets = [line for line in lines if BULLET.match(line)]
    check(f"at most {MAX_HIGHLIGHTS} highlights", len(bullets) <= MAX_HIGHLIGHTS, f"{len(bullets)} bullet lines")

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
