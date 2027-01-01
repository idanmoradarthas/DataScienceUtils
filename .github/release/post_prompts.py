"""The instructions the post models get, and the limits the post checks hold them to.

The posts are written from one context pack (``post_context.py``) and one task block per platform, sent as a single
user message: the models are small, so the block is short, states each rule once and has no references and no
examples (an example is copied, and a long list of rules crowds out what the model knows about writing). The facts of a
release never come from this text, only from the pack.

The pi arm (``pi_posts.py``) sends the same guidelines to an agent that has no pack: ``agent_message`` tells it where
the context is, by the title of each page section and never by a line number.

The rules come from the research on posts about package releases: a real problem or result in the first two lines, one
idea, first person, the value before the install instructions, one concrete question at the end, and none of the stock
phrases that readers recognize as generated text; hashtags and long posts make no measurable difference, so the posts
have no hashtags and stay short.
"""

from __future__ import annotations

from post_context import INDEX_FILE, INDEX_TITLE, INSTALL_FILE, INSTALL_INTRO_HEADING, INSTALL_ROUTES

PLATFORMS = ("linkedin", "facebook")
PLATFORM_NAMES = {"linkedin": "LinkedIn", "facebook": "Facebook"}

# The limits are counted without the install commands and the lines with links (the prompt says so, and so do the
# checks), because three links and the install commands alone are about 500 characters.
LINKEDIN_MIN_CHARS = 800
LINKEDIN_MAX_CHARS = 1500
FACEBOOK_MIN_WORDS = 150
FACEBOOK_MAX_WORDS = 250
MAX_HIGHLIGHTS = 5

LINKEDIN_GUIDELINES = (
    "You maintain an open-source Python library and write a LinkedIn post to fellow data scientists about its new "
    "release. Open with a problem, result or surprise that the context states, in the first two lines, not the package "
    "name or version. One idea, plain first-person voice. If a maintainer's note is given, build the post around it. "
    "Use only facts from the context and make up nothing that happened to you. If the release breaks anything, name "
    "every break, raised minimum versions included, before the install instructions. At most five highlights, each as "
    "what the reader can now do. Value first, then install (the preferred route first, then the others) and the links. "
    "End with one concrete question. Plain text, no Markdown, each command on its own line. No hashtags, no asking for "
    "likes, stars or shares, no marketing language. About 800\u20131,500 characters, not counting install commands and "
    "links."
)

FACEBOOK_GUIDELINES = (
    "You are a member of a data science community group sharing a release of your own open-source library. Write like "
    "a peer, not an advertisement: what changed, why it matters, what the reader can do now. If a maintainer's note is "
    "given, build the post around it. First person, short paragraphs. Use only facts from the context and make up "
    "nothing that happened to you. If the release breaks anything, name every break, raised minimum versions "
    "included, before the install instructions. Give the value first, then how to install (the preferred route first, "
    "then the other routes in the context) and the links. End with one specific question. Plain text, no Markdown (no "
    "bold, backticks or link syntax), each install command on its own line. No hashtags, no asking for likes or "
    "stars. About 150\u2013250 words, not counting install commands and links."
)

GUIDELINES = {"linkedin": LINKEDIN_GUIDELINES, "facebook": FACEBOOK_GUIDELINES}
CLOSING = "Write the post now. Output only the text of the post, ready to paste."


def task_block(platform: str) -> str:
    """Return the ``<task>`` block of ``platform``: its guidelines and the closing instruction."""
    if platform not in GUIDELINES:
        raise ValueError(f"unknown platform {platform!r}; expected one of {', '.join(PLATFORMS)}")
    return f"<task>\n{GUIDELINES[platform]}\n\n{CLOSING}\n</task>\n"


def user_message(pack_text: str, platform: str) -> str:
    """Return the one message the model gets: the context pack, a blank line and the task block."""
    return f"{pack_text.rstrip()}\n\n{task_block(platform)}"


def agent_message(platform: str, *, tag: str, links: str, note: str) -> str:
    """Return the message of the pi arm: the note, the links, and the task block with where to read the context.

    The note and the links are the ones of the context pack. Everything else the agent reads itself.
    """
    routes = ", ".join(f'"{heading}"' for heading in INSTALL_ROUTES)
    title = INDEX_TITLE.split("\n")[1]
    pointers = (
        "The context is not attached. Before you write, read it with your tools:\n"
        f"1. The release: run `gh release view {tag} --json name,tagName,body`.\n"
        f'2. About the package: the text under the title "{title}" in {INDEX_FILE.as_posix()}.\n'
        f'3. How to install: {INSTALL_FILE.as_posix()}, the introduction under "{INSTALL_INTRO_HEADING}" and the '
        f"sections {routes}."
    )
    note_block = f"<maintainer_note>\n{note.strip()}\n</maintainer_note>\n\n" if note.strip() else ""
    task = task_block(platform).replace(f"\n\n{CLOSING}", f"\n\n{pointers}\n\n{CLOSING}")
    return f"{note_block}<links_to_use>\n{links.strip()}\n</links_to_use>\n\n{task}"
