"""Write the LinkedIn and Facebook posts of a release with a model served by Ollama.

The context pack (built by ``post_context.py``) and the task block of the platform (``post_prompts.py``) are one user
message; the model answers with the text of the post, nothing else. Each post is checked by code (``post_checks.py``)
against the message it was written from. A failed check is a warning in the log, never a rewrite, and the model gets no
second try at writing: what it wrote first is what the maintainer and, in the comparison of the models, the judges see.
(The shared client repeats a request only when the server rejects the thinking flag, before anything is written.)

The posts are printed to the log between marker lines, together with the checks and the numbers of the run (tokens,
speeds, context window). Files are written to ``--out-dir`` (the exact message of each platform, the post, the run
report) and, on GitHub Actions, the same text is appended to the job summary. Nothing is posted, committed or
published, and this script reads no token and no secret: the maintainer copies the posts by hand.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import re
from secrets import token_hex
import sys
import time
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from llm_client import LLMError, OllamaClient, estimate_tokens  # noqa: E402
from post_checks import PostCheck, check_post, counted_length, install_commands, section  # noqa: E402
from post_prompts import PLATFORM_NAMES, PLATFORMS, user_message  # noqa: E402

DEFAULT_MODEL = "hf.co/unsloth/Qwen3.8-27B-GGUF:UD-Q2_K_XL"
DEFAULT_NUM_CTX = 16384
DEFAULT_NUM_PREDICT = 1500
FULL_WINDOW = 0.98
# A model downloaded from Hugging Face is rendered with the chat template in its file, and Ollama can only tell such a
# template to think or not. The template of Muse Glimmer 1.5 takes a thinking strength instead, so "off" does not reach
# it and it thinks at its highest strength. Ollama's own renderer for the model passes the strength (the lowest for
# "off").
# Inkling 2 Mini answered with no text. Its download also brings stop strings, which are reported to be the markers of
# its own message format, so that the first one the model writes ends the answer. Ollama's renderer and parser read
# these markers themselves, and the empty list replaces the strings of the download.
OLLAMA_RENDERERS = {"muse-glimmer-1.5": ("glimmer-1.5", "glimmer"), "inkling-2-mini": ("inkling2", "inkling2")}
RENDERER_PARAMETERS: dict[str, dict] = {"inkling2": {"stop": []}}
DERIVED_MODEL = "release-posts-model"
# Server settings worth recording in the run report. Only these names are read, nothing else of the environment.
OLLAMA_SERVER_SETTINGS = (
    "OLLAMA_NUM_PARALLEL",
    "OLLAMA_MAX_LOADED_MODELS",
    "OLLAMA_KEEP_ALIVE",
    "OLLAMA_CONTEXT_LENGTH",
    "OLLAMA_FLASH_ATTENTION",
    "OLLAMA_KV_CACHE_TYPE",
)


def defang(text: str) -> str:
    """Return ``text`` with nothing in it that the log of a job would take as a command.

    That is a line that starts with ``::`` (a workflow command) and, to be safe, the older ``##[`` marker that the log
    viewer reads anywhere in a line. The runner also ends a line at a bare carriage return, so ``::`` after one counts
    as the start of a line too.
    """
    return re.sub(r"(?m)(^|\r)(\s*)::", r"\1\2: :", text.replace("##[", "# #["))


def log(message: str) -> None:
    """Write a progress line to standard error (standard output carries the result).

    A message can hold text of the server (an error that the shared client passes on), so a line that starts with
    ``::`` is changed to ``: :`` and cannot act as a workflow command in the log of the job.
    """
    print(defang(message), file=sys.stderr, flush=True)


def clean_post(text: str) -> str:
    """Return the post: without a thinking block, without a code fence around the whole answer, without blank ends."""
    text = re.sub(r"^\s*<think>.*?</think>\s*", "", text, flags=re.DOTALL).strip()
    fenced = re.fullmatch(r"```[A-Za-z]*\n(.*?)\n```", text, re.DOTALL)
    return fenced.group(1).strip() if fenced else text


def emit(text: str) -> None:
    """Print ``text`` to standard output; on GitHub Actions, workflow commands inside it are switched off.

    The text holds what the model wrote. A line of it that starts with ``::`` (``::error::``, ``::add-mask::``) would
    be run by the runner as a workflow command, so the whole block is printed between ``stop-commands`` lines with a
    random token that the model cannot know. Elsewhere (a local run) the text is printed as it is.
    """
    if os.environ.get("GITHUB_ACTIONS") != "true":
        print(text)
        return
    stop = token_hex(16)
    print(f"::stop-commands::{stop}")
    print(text)
    print(f"::{stop}::", flush=True)


def _code_span(text: str) -> str:
    """Return ``text`` on one line as a Markdown code span, so that the job summary shows it and never renders it."""
    flat = " ".join(text.split())
    ticks = "`" * (max((len(run) for run in re.findall(r"`+", flat)), default=0) + 1)
    return f"{ticks} {flat} {ticks}"


def _summary_check(check: PostCheck) -> str:
    """Return one line of the job summary for ``check``: its own text, and what was found (text of the post) as code."""
    return f"- {'OK' if check.ok else 'WARN'} {check.text}" + (f": {_code_span(check.detail)}" if check.detail else "")


def _fence_for(text: str) -> str:
    """Return a Markdown code fence that no run of backticks in ``text`` can close."""
    longest = max((len(run) for run in re.findall(r"`+", text)), default=0)
    return "`" * max(4, longest + 1)


def builtin_renderer(model: str) -> tuple[str, str]:
    """Return the Ollama renderer and parser that ``model`` needs in place of its own template, or two empty strings."""
    lowered = model.lower()
    return next((pair for family, pair in OLLAMA_RENDERERS.items() if family in lowered), ("", ""))


def release_header(pack_text: str) -> tuple[str, str]:
    """Return the tag and the title written at the top of the context pack (``?`` for a part that is not there)."""
    release = section(pack_text, "release")
    title = re.search(r"^Title: (.+)$", release, re.MULTILINE)
    tag = re.search(r"^Tag: (.+)$", release, re.MULTILINE)
    return (tag.group(1).strip() if tag else "?", title.group(1).strip() if title else "?")


def build_parser() -> argparse.ArgumentParser:
    """Create the command line parser."""
    parser = argparse.ArgumentParser(description="Write the release posts with an Ollama model and print them.")
    parser.add_argument("--pack-file", type=Path, required=True, help="context pack written by post_context.py")
    parser.add_argument(
        "--platform", choices=("both", *PLATFORMS), default="both", help="which post to write (default: both)"
    )
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Ollama model name (default: %(default)s)")
    parser.add_argument("--host", help="Ollama host (default: OLLAMA_HOST or 127.0.0.1:11434)")
    parser.add_argument("--num-ctx", type=int, default=DEFAULT_NUM_CTX, help="context window requested from Ollama")
    parser.add_argument("--num-predict", type=int, default=DEFAULT_NUM_PREDICT, help="maximum answer tokens")
    parser.add_argument("--num-thread", type=int, default=0, help="CPU threads for the model (0 = Ollama decides)")
    parser.add_argument(
        "--think",
        choices=("auto", "on", "off"),
        default="off",
        help="thinking flag for the model (auto = not sent; a model without thinking support ignores off)",
    )
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument(
        "--timeout",
        type=float,
        default=7200.0,
        help="time budget of the run in seconds: no request starts after it, and a request gets what is left as its "
        "socket timeout, which limits each wait for the server and not the whole request",
    )
    parser.add_argument("--out-dir", type=Path, default=Path("post-out"))
    parser.add_argument("--dry-run", action="store_true", help="build and size the messages, do not call a model")
    parser.add_argument("--strict", action="store_true", help="exit with code 3 when a check warns")
    return parser


def _server_facts(client: OllamaClient) -> dict[str, Any]:
    """Ask the server what it can tell about the model before the first request; failures become a note."""
    facts: dict[str, Any] = {}
    for key, getter in (
        ("server_version", client.version),
        ("capabilities", client.capabilities),
        ("trained_context", client.trained_context_length),
    ):
        try:
            facts[key] = getter()
        except LLMError as error:
            facts[key] = f"unavailable ({str(error)[:80]})"
    return facts


def _write_summary(text: str) -> None:
    """Append ``text`` to the GitHub Actions job summary when running there."""
    path = os.environ.get("GITHUB_STEP_SUMMARY")
    if path:
        with open(path, "a", encoding="utf-8") as handle:
            handle.write(text + "\n")


def write_post(
    client: OllamaClient, message: str, platform: str, *, num_ctx: int, num_predict: int, deadline: float
) -> tuple[str, dict[str, Any], list[PostCheck]]:
    """Ask the model for the post of ``platform``; return the post, the numbers of the request and the check results.

    A request that fails (the server, the time limit) or an answer without any text gives an empty post and an
    ``error`` in the report; the checks then hold the one result that says so, because there is nothing else to check.
    """
    name = PLATFORM_NAMES[platform]
    report: dict[str, Any] = {"platform": platform, "prompt_estimate_tokens": estimate_tokens(message)}
    left = deadline - time.monotonic()
    if left <= 0:
        report["error"] = "the time limit was reached before the request"
        return "", report, [PostCheck(False, f"the {name} post was written", str(report["error"]))]
    log(f"[posts] writing the {name} post")
    try:
        result = client.chat([{"role": "user", "content": message}], timeout=left, deadline=deadline)
    except LLMError as error:
        report["error"] = str(error)[:300]
        log(f"error: {error}")
        return "", report, [PostCheck(False, f"the {name} post was written", str(report["error"]))]
    post = clean_post(result.content)
    report.update(
        done_reason=result.done_reason,
        prompt_tokens=result.prompt_tokens,
        output_tokens=result.output_tokens,
        seconds=round(result.seconds, 1),
        load_seconds=round(result.load_seconds, 1),
        prompt_tokens_per_second=round(result.prompt_tokens_per_second, 1),
        output_tokens_per_second=round(result.output_tokens_per_second, 1),
        thinking_characters=len(result.thinking),
    )
    if not post:
        cut = (
            f" (cut off at the limit of {num_predict} tokens: thinking may have used them)"
            if result.done_reason == "length"
            else ""
        )
        report["error"] = f"the model answered with no text{cut}"
        log(f"error: {report['error']}")
        return "", report, [PostCheck(False, f"the {name} post was written", str(report["error"]))]
    checks = check_post(post, platform, message)
    characters, words = counted_length(post, set(install_commands(message)))
    report.update(characters=len(post), words=len(post.split()), counted_characters=characters, counted_words=words)
    if result.done_reason == "length":
        checks.append(PostCheck(False, "the answer ended by itself", f"cut off at the limit of {num_predict} tokens"))
    if result.prompt_tokens >= FULL_WINDOW * num_ctx:
        checks.append(
            PostCheck(
                False,
                "the message fits the context window",
                f"{result.prompt_tokens} of {num_ctx} tokens: Ollama may have dropped the start of the prompt",
            )
        )
    report["window_full"] = result.prompt_tokens >= FULL_WINDOW * num_ctx
    return post, report, checks


def main(argv: list[str] | None = None) -> int:
    """Run the generator and return a process exit code (0 ok, 1 model failure, 2 setup error, 3 strict warnings)."""
    args = build_parser().parse_args(argv)
    platforms = PLATFORMS if args.platform == "both" else (args.platform,)
    if not args.dry_run:
        # A run starts clean. Whatever happens next (a pack that cannot be read, a message that does not fit, a server
        # that is not ready, a failed request), the folder must not hold the results of an earlier run for the
        # platforms of this one. The context pack, the release data and the messages are not results. A dry run
        # writes no result, so it removes none.
        for platform in platforms:
            (args.out_dir / f"{platform}.md").unlink(missing_ok=True)
        (args.out_dir / "run_report.json").unlink(missing_ok=True)
    try:
        pack_text = args.pack_file.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as error:
        log(f"error: cannot read the context pack: {error}")
        return 2
    if "<release " not in pack_text or "<links_to_use>" not in pack_text:
        log("error: the file is not a context pack (no <release> and <links_to_use>); build it with post_context.py")
        return 2
    messages = {platform: user_message(pack_text, platform) for platform in platforms}
    sizes = {platform: estimate_tokens(message) for platform, message in messages.items()}
    largest = max(sizes.values())
    if largest + args.num_predict > args.num_ctx:
        log(
            f"error: the message (~{largest} tokens) and the answer limit ({args.num_predict}) do not fit in the "
            f"context window of {args.num_ctx} tokens; Ollama would cut the start of the prompt. Use a larger window."
        )
        return 2
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for platform, message in messages.items():
        (args.out_dir / f"prompt_{platform}.md").write_text(message, encoding="utf-8")
    tag, title = release_header(pack_text)
    log(f"[posts] {tag}: {', '.join(f'{p} ~{n} tokens' for p, n in sizes.items())} of {args.num_ctx}")
    if args.dry_run:
        print(
            f"dry run: messages of ~{largest} tokens at most (context window {args.num_ctx}); files in {args.out_dir}"
        )
        return 0

    client = OllamaClient(
        args.model,
        host=args.host,
        temperature=args.temperature,
        seed=args.seed,
        num_ctx=args.num_ctx,
        num_predict=args.num_predict,
        num_thread=args.num_thread,
        think={"auto": None, "on": True, "off": False}[args.think],
        timeout=args.timeout,
    )
    started = time.monotonic()
    renderer, renderer_parser = builtin_renderer(args.model)
    try:
        client.ensure_ready()
        if renderer:
            client.create(
                DERIVED_MODEL,
                parameters=RENDERER_PARAMETERS.get(renderer),
                renderer=renderer,
                parser=renderer_parser,
            )
            client.model = DERIVED_MODEL
    except LLMError as error:
        log(f"error: {error}")
        return 2
    server = _server_facts(client)
    deadline = time.monotonic() + args.timeout  # one limit for both requests together
    posts: dict[str, str] = {}
    reports: dict[str, dict[str, Any]] = {}
    checks: dict[str, list[PostCheck]] = {}
    for platform, message in messages.items():
        posts[platform], reports[platform], checks[platform] = write_post(
            client, message, platform, num_ctx=args.num_ctx, num_predict=args.num_predict, deadline=deadline
        )
        if posts[platform]:
            (args.out_dir / f"{platform}.md").write_text(posts[platform] + "\n", encoding="utf-8")
    try:
        server["loaded_context"] = client.loaded_context_length()  # only known once the model is loaded
    except LLMError as error:
        server["loaded_context"] = f"unavailable ({str(error)[:80]})"
    for platform in platforms:
        reports[platform]["checks"] = [
            {"ok": check.ok, "text": check.text, "detail": check.detail} for check in checks[platform]
        ]
    failed = [platform for platform in platforms if "error" in reports[platform]]
    run_report = {
        "model": args.model,
        "release": {"tag": tag, "title": title},
        "options": client.options,
        "think": args.think,
        "renderer": renderer or None,
        "server": server,
        "server_settings": {name: os.environ[name] for name in OLLAMA_SERVER_SETTINGS if name in os.environ},
        "cpu_count": os.cpu_count(),
        "usage": asdict(client.usage),
        "seconds": round(time.monotonic() - started, 1),
        "posts": reports,
    }
    (args.out_dir / "run_report.json").write_text(
        json.dumps(run_report, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    usage = client.usage
    speed = (
        f"read {usage.prompt_tokens} tokens at {usage.prompt_tokens / usage.prompt_seconds:.1f}/s, "
        f"wrote {usage.output_tokens} tokens at {usage.output_tokens / usage.eval_seconds:.1f}/s"
        if usage.prompt_seconds and usage.eval_seconds
        else f"read {usage.prompt_tokens} tokens, wrote {usage.output_tokens} tokens"
    )
    peak = max((report.get("prompt_tokens", 0) for report in reports.values()), default=0)
    run_lines = [
        f"model {args.model}, {usage.calls} model call(s), thinking {args.think}"
        + (f", rendered by Ollama's {renderer} renderer" if renderer else ""),
        f"context window {args.num_ctx} requested, loaded {server.get('loaded_context')}, trained "
        f"{server.get('trained_context')}; largest prompt {peak} tokens",
        f"{speed}; total {run_report['seconds']} s",
        f"threads {args.num_thread or 'left to Ollama'} ({run_report['cpu_count']} vCPUs here); server settings "
        f"{run_report['server_settings'] or 'not set in this environment'}",
    ]
    out: list[str] = [f"Release: {tag} {title}", ""]
    for platform in platforms:
        label = PLATFORM_NAMES[platform].upper()
        out += [
            f"===== {label} POST (copy from here) =====",
            posts[platform] or "(no post)",
            f"===== END {label} POST =====",
        ]
    out.append("===== CHECKS =====")
    for platform in platforms:
        out += [f"{PLATFORM_NAMES[platform]}:", *(f"  {check}" for check in checks[platform])]
    out += ["===== RUN =====", *run_lines, "===== END ====="]
    emit("\n".join(out))
    summary = [f"### Release posts for {tag} ({args.model})", f"**Release title:** {title}", ""]
    for platform in platforms:
        fence = _fence_for(posts[platform])
        summary += [f"#### {PLATFORM_NAMES[platform]}", f"{fence}text", posts[platform] or "(no post)", fence, ""]
        summary += [_summary_check(check) for check in checks[platform]] + [""]
    summary += [f"- {line}" for line in run_lines]
    _write_summary("\n".join(summary))
    if failed:
        return 1
    return 3 if args.strict and any(not check.ok for found in checks.values() for check in found) else 0


if __name__ == "__main__":
    raise SystemExit(main())
