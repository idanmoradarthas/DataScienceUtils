"""The instructions the post models get, and the limits the post checks hold them to.

The posts are written from one context pack (``post_context.py``) and one task block per platform, sent as a single
user message: the models are small, so the block is short, states each rule once and has no references and no
examples (an example is copied, and a long list of rules crowds out what the model knows about writing). The facts of a
release never come from this text, only from the pack.

The rules come from the research on posts about package releases: a real problem or result in the first two lines, one
idea, first person, the value before the install instructions, one concrete question at the end, and none of the stock
phrases that readers recognize as generated text; hashtags and long posts make no measurable difference, so the posts
have no hashtags and stay short.
"""

from __future__ import annotations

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
    "You are the maintainer of an open-source Python library writing a LinkedIn post to fellow data scientists about a "
    "new release. Open with a real problem, result or surprise in the first two lines, not the package name or "
    "version. One idea, plain first-person voice. If a maintainer's note is given, build the post around it. Use only "
    "facts from the context and invent no experiences. If the release breaks anything, say so plainly before the "
    "install instructions. At most five highlights, each as what the reader can now do. Give the value first, then "
    "how to install (the preferred route first, then the other routes in the context) and the links. End with one "
    "concrete question. No hashtags, no asking for likes, stars or shares, no marketing language. About 800\u20131,500 "
    "characters, not counting install commands and links."
)

FACEBOOK_GUIDELINES = (
    "You are a member of a data science community group sharing a release of your own open-source library. Write like "
    "a peer, not an advertisement: what changed, why it matters, what the reader can do now. If a maintainer's note is "
    "given, build the post around it. First person, short paragraphs. Use only facts from the context and invent no "
    "experiences. If the release breaks anything, say so plainly before the install instructions. Give the value "
    "first, then how to install (the preferred route first, then the other routes in the context) and the links. End "
    "with one specific question. No hashtags, no asking for likes or stars. About 150\u2013250 words, not counting "
    "install commands and links."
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
