"""Write the release posts with the pi coding agent and a model served by Ollama: the ``pi`` arm of the post workflow.

The plain arm (``generate_posts.py``) gives the model the context pack. Here the model gets the same task block and the
same maintainer's note but no context: it runs as the pi agent with the tools read, bash, grep, find and ls, reads the
release page with ``gh release view`` and the files of ``docs/source`` itself, and its last answer is the post. Each
platform is one new session.

pi talks to Ollama through the OpenAI-compatible endpoint, which takes neither a context window nor a thread count, so
the run first creates a copy of the model that carries them (no weights are copied). The sampling is the one of the
plain arm: temperature 0 and seed 7.

The checks are the ones of the plain arm, against the same context pack, plus two that say whether the agent read what
it wrote about. The pack is read and deleted before the agent starts, and written to ``--out-dir`` after it has ended.

The agent runs commands that the model chooses, so it gets a small environment (the path, an empty home and the token of
the run), and the workflow gives the job a token that can only read. A session has a temporary folder that is removed
when it ends, and nothing it started keeps running. The token is removed from every file and line this script writes,
and ``--out-dir``, which must be new or empty, is written again after the sessions with those files only. SIGINT and
SIGTERM, which a cancelled run sends, end the script the same way. A process that is killed outright cleans up nothing:
``--rebuilt-file`` is created only once ``--out-dir`` has been written again, so without it the workflow discards the
folder, and it checks what is left before it uploads it. Nothing is posted, committed or published.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
import contextlib
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from typing import Any
import uuid

sys.path.insert(0, str(Path(__file__).resolve().parent))
import generate_posts as gp  # noqa: E402
from llm_client import LLMError, OllamaClient  # noqa: E402
from post_checks import PostCheck, check_post, counted_length, install_commands, section  # noqa: E402
from post_prompts import PLATFORM_NAMES, PLATFORMS, agent_message, user_message  # noqa: E402

AGENT_MODEL = "release-posts-pi"
PI_PROVIDER = "ollama"
PI_TOOLS = "read,bash,grep,find,ls"
# Set in the environment of one session: every process that it starts inherits it, so they can all be found.
SESSION_VARIABLE = "RELEASE_POSTS_SESSION"
# Nothing of the checkout or of a home folder configures the agent: it gets its task, its tools and its own defaults.
PI_ISOLATION = (
    "--offline",
    "--no-session",
    "--no-approve",
    "--no-context-files",
    "--no-skills",
    "--no-extensions",
    "--no-prompt-templates",
    "--no-themes",
    "--no-mcp",
)
# A model on a CPU can read a prompt for many minutes before its first token, so pi's 5-minute idle limit is off. Its
# compaction would ask the model for a summary as soon as a small window fills, and a retry would pay for a request
# twice: both are off, and a full window shows in the checks instead.
PI_SETTINGS = {"httpIdleTimeoutMs": 0, "compaction": {"enabled": False}, "retry": {"enabled": False}}
REASONING_EFFORT = {"off": "none", "on": "medium", "auto": None}


@dataclass
class Session:
    """What one run of the agent did, read from its event stream."""

    post: str = ""
    done_reason: str = ""
    error: str = ""
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    tool_errors: int = 0
    tool_output: str = ""
    model_calls: int = 0
    prompt_tokens: list[int] = field(default_factory=list)
    output_tokens: int = 0

    @property
    def dropped_messages(self) -> bool:
        """Return whether a later request was smaller than an earlier one: in one session the context only grows."""
        sent = [tokens for tokens in self.prompt_tokens if tokens]
        return any(later < earlier for earlier, later in zip(sent, sent[1:]))


AgentRunner = Callable[[list[str], dict[str, str], Path, float, Path, Path], "int | None"]


def _end_session(process: subprocess.Popen, marker: bytes) -> None:
    """End the agent and every process it started.

    pi starts each shell command in a process group of its own, so ending the group of pi does not end them. They all
    carry ``marker`` in their environment, which Linux, where the workflow runs, shows in ``/proc``.
    """
    if hasattr(os, "killpg"):
        with contextlib.suppress(OSError):  # nothing of the group is left
            os.killpg(process.pid, signal.SIGKILL)
    else:  # Windows has no process groups of this kind
        process.kill()
    process.wait()
    for _ in range(3):  # a process can start another one while the list is read
        found = False
        for environ in Path("/proc").glob("[0-9]*/environ"):
            with contextlib.suppress(OSError):  # gone meanwhile, or not ours to read
                if marker in environ.read_bytes().split(b"\0"):
                    os.kill(int(environ.parent.name), signal.SIGKILL)
                    found = True
        if not found:
            break


def run_agent(
    command: list[str], env: dict[str, str], cwd: Path, timeout: float, stdout_path: Path, stderr_path: Path
) -> int | None:
    """Run the agent with its output in two files; return its exit code, or ``None`` when the time limit ended it.

    The input is closed (pi reads a piped input before it starts and would wait for its end). However the session ends,
    by itself, at the time limit or because this run is interrupted, nothing that it started keeps running.
    """
    session = uuid.uuid4().hex
    with stdout_path.open("wb") as stdout, stderr_path.open("wb") as stderr:
        process = subprocess.Popen(  # noqa: S603 - a list of arguments, no shell
            command,
            env={**env, SESSION_VARIABLE: session},
            cwd=cwd,
            stdin=subprocess.DEVNULL,
            stdout=stdout,
            stderr=stderr,
            start_new_session=True,
        )
        try:
            return process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            return None
        finally:
            _end_session(process, f"{SESSION_VARIABLE}={session}".encode())


def _message_text(message: dict[str, Any]) -> str:
    """Return the text parts of one message of the event stream."""
    content = message.get("content")
    if isinstance(content, str):
        return content
    return "".join(str(part.get("text") or "") for part in content or [] if part.get("type") == "text")


def read_events(text: str) -> Session:
    """Read the JSON lines that ``pi --mode json`` writes; a line that is not a JSON object is passed over."""
    session = Session()
    outputs: list[str] = []
    for line in text.split("\n"):
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(event, dict) or event.get("type") != "message_end":
            continue
        message = event.get("message") or {}
        role = message.get("role")
        if role == "toolResult":
            outputs.append(_message_text(message))
            session.tool_errors += bool(message.get("isError"))
        if role != "assistant":
            continue
        usage = message.get("usage") or {}
        session.model_calls += 1
        session.prompt_tokens.append(sum(int(usage.get(key) or 0) for key in ("input", "cacheRead", "cacheWrite")))
        session.output_tokens += int(usage.get("output") or 0)
        session.done_reason = str(message.get("stopReason") or "")
        session.error = str(message.get("errorMessage") or "")[:300]
        calls = [part for part in message.get("content") or [] if part.get("type") == "toolCall"]
        session.tool_calls += [{"name": call.get("name"), "arguments": call.get("arguments")} for call in calls]
        # The post is the last answer that asks for no tool; an earlier "let me read the file" is not it.
        session.post = "" if calls or session.done_reason not in ("stop", "length") else _message_text(message)
    session.tool_output = "\n".join(outputs)
    return session


def agent_checks(session: Session, pack_text: str, num_ctx: int) -> list[PostCheck]:
    """Return the checks of the agent's own run: did it read the release page and the install routes, and keep them."""
    title = gp.release_header(pack_text)[1]
    # gh prints JSON, where a quote and the characters &, < and > of a title are escaped.
    shown = session.tool_output
    for escaped, character in (('\\"', '"'), ("\\u0026", "&"), ("\\u003c", "<"), ("\\u003e", ">")):
        shown = shown.replace(escaped, character)
    unread = [command for command in install_commands(pack_text) if command not in session.tool_output]
    peak = max(session.prompt_tokens, default=0)
    full = peak >= gp.FULL_WINDOW * num_ctx
    return [
        PostCheck(title in shown, "the agent read the release page (its title is in a tool output)"),
        PostCheck(
            not unread,
            "the agent saw every install command of the installation page",
            f"not seen: {unread}" if unread else "",
        ),
        PostCheck(
            not session.dropped_messages and not full,
            "the session fits the context window",
            f"request sizes {session.prompt_tokens} of {num_ctx} tokens" if session.dropped_messages or full else "",
        ),
    ]


def pi_config(model: str, host: str, *, num_ctx: int, num_predict: int, think: str) -> dict[str, Any]:
    """Return the ``models.json`` of pi: one Ollama model, with the sampling and thinking flag of the plain arm."""
    sampling: dict[str, Any] = {"temperature": 0.0, "seed": 7}
    if REASONING_EFFORT[think]:
        sampling["reasoning_effort"] = REASONING_EFFORT[think]
    entry = {
        "id": model,
        "contextWindow": num_ctx,
        "maxTokens": num_predict,
        "compat": {"supportsDeveloperRole": False, "maxTokensField": "max_tokens"},
        "samplingParams": sampling,
    }
    provider = {"baseUrl": f"{host}/v1", "api": "openai-completions", "apiKey": "ollama", "models": [entry]}
    return {"providers": {PI_PROVIDER: provider}}


def agent_environment(home: Path, config: Path, repo: str) -> dict[str, str]:
    """Return the whole environment of the agent: nothing else of the job reaches the commands that the model runs."""
    env = {
        "PATH": os.environ.get("PATH", ""),
        "HOME": str(home),
        "PI_CODING_AGENT_DIR": str(config),
        "PI_OFFLINE": "1",
        "GH_REPO": repo,
        "GH_PROMPT_DISABLED": "1",
        "GH_NO_UPDATE_NOTIFIER": "1",
        "PAGER": "cat",
        "GH_PAGER": "cat",
    }
    for name in ("GH_TOKEN", "SYSTEMROOT"):  # Windows needs SYSTEMROOT to start a process at all
        if os.environ.get(name):
            env[name] = os.environ[name]
    return env


def redact(text: str) -> str:
    """Return ``text`` with the token of the run replaced (a model can print its environment)."""
    token = os.environ.get("GH_TOKEN", "")
    return text.replace(token, "***") if token else text


def _events_without_deltas(text: str) -> str:
    """Return the event stream without the streaming deltas: every message is in it whole, at its end."""
    return "\n".join(line for line in text.split("\n") if not line.startswith('{"type":"message_update"'))


def _read_redacted(path: Path) -> str:
    """Return the text of an output file of the agent without the token, or an empty string when there is none.

    Only a regular file is read: the agent can put a named pipe in its place, which would never be read to its end.
    """
    if path.is_symlink() or not path.is_file():
        return ""
    return redact(path.read_text(encoding="utf-8", errors="replace"))


def _redact_escaped(events: str) -> str:
    """Return the event stream with the token also removed where a JSON line writes its characters as escapes."""
    lines = events.split("\n")
    for index, line in enumerate(lines):
        with contextlib.suppress(json.JSONDecodeError):
            decoded = json.dumps(json.loads(line))
            if redact(decoded) != decoded:
                lines[index] = redact(decoded)
    return "\n".join(lines)


def write_post(
    args: argparse.Namespace,
    message: str,
    platform: str,
    *,
    models: dict[str, Any],
    pi: str,
    timeout: float,
    runner: AgentRunner,
    kept: dict[str, str],
) -> tuple[Session, dict[str, Any]]:
    """Run one session of the agent for ``platform`` and return what it did with its numbers.

    The session has a temporary folder of its own (home, configuration and output) that is removed when it ends, so the
    next one finds nothing of it. Its prompt, events and errors are put in ``kept`` (file name to text) without the
    token, also when the run is interrupted.
    """
    name = PLATFORM_NAMES[platform]
    report: dict[str, Any] = {"platform": platform}
    kept[f"prompt_{platform}.md"] = message
    if timeout <= 0:
        report["error"] = "the time limit was reached before the session"
        return Session(), report
    command = [pi, "-p", "--mode", "json", *PI_ISOLATION, "--thinking", "off", "--tools", PI_TOOLS]
    command += ["--provider", PI_PROVIDER, "--model", AGENT_MODEL, "--", message]
    gp.log(f"[pi] writing the {name} post (at most {timeout / 60:.0f} minutes)")
    started = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="pi-agent-") as temporary:
        home, config = Path(temporary) / "home", Path(temporary) / "config"
        home.mkdir()
        config.mkdir()
        (config / "settings.json").write_text(json.dumps(PI_SETTINGS), encoding="utf-8")
        (config / "models.json").write_text(json.dumps(models), encoding="utf-8")
        env = agent_environment(home, config, args.repo)
        events_path, errors_path = Path(temporary) / "events.jsonl", Path(temporary) / "errors.log"
        try:
            code = runner(command, env, args.root, timeout, events_path, errors_path)
        except OSError as error:
            report["error"] = f"pi could not be started: {error}"
            return Session(), report
        finally:
            events = _redact_escaped(_events_without_deltas(_read_redacted(events_path)))
            errors = _read_redacted(errors_path)
            kept[f"pi_{platform}.jsonl"] = events
            kept[f"pi_{platform}.log"] = errors
    session = read_events(events)
    session.post = redact(gp.clean_post(session.post))  # the text parts of one answer are joined only here
    if code is None:
        report["error"] = f"the session did not end within {timeout / 60:.0f} minutes"
    elif code != 0:
        report["error"] = f"pi ended with exit code {code}: {(session.error or errors.strip())[-300:]}"
    elif not session.post:
        report["error"] = session.error or f"the agent ended without a post (stop reason {session.done_reason!r})"
    report.update(
        done_reason=session.done_reason,
        model_calls=session.model_calls,
        tool_calls=session.tool_calls,
        tool_errors=session.tool_errors,
        prompt_tokens=sum(session.prompt_tokens),
        peak_prompt_tokens=max(session.prompt_tokens, default=0),
        output_tokens=session.output_tokens,
        seconds=round(time.monotonic() - started, 1),
    )
    return session, report


def _write_files(folder: Path, files: dict[str, str]) -> None:
    """Remove ``folder`` and write it again with these files only.

    The workflow uploads all of it, and it is inside the checkout, where the agent can write with ``bash``. It was empty
    before the sessions, so whatever is in it now came from them.
    """
    if folder.is_symlink() or folder.is_file():
        folder.unlink()
    elif folder.is_dir():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    for name, content in files.items():
        (folder / name).write_text(content, encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    """Create the command line parser."""
    parser = argparse.ArgumentParser(description="Write the release posts with the pi agent and an Ollama model.")
    parser.add_argument(
        "--pack-file",
        type=Path,
        required=True,
        help="context pack written by post_context.py; it is deleted before the agent starts",
    )
    parser.add_argument("--root", type=Path, default=Path("."), help="checkout the agent works in")
    parser.add_argument("--repo", required=True, help="GitHub repository owner/name")
    parser.add_argument(
        "--platform", choices=("both", *PLATFORMS), default="both", help="which post to write (default: both)"
    )
    parser.add_argument("--model", default=gp.DEFAULT_MODEL, help="Ollama model name (default: %(default)s)")
    parser.add_argument("--host", help="Ollama host (default: OLLAMA_HOST or 127.0.0.1:11434)")
    parser.add_argument("--num-ctx", type=int, default=32768, help="context window of the agent's model")
    parser.add_argument("--num-predict", type=int, default=gp.DEFAULT_NUM_PREDICT, help="maximum tokens of one answer")
    parser.add_argument("--num-thread", type=int, default=0, help="CPU threads for the model (0 = Ollama decides)")
    parser.add_argument("--think", choices=tuple(REASONING_EFFORT), default="off", help="thinking flag of the model")
    parser.add_argument("--timeout", type=float, default=12600.0, help="time budget of the run in seconds")
    parser.add_argument("--out-dir", type=Path, default=Path("post-out"))
    parser.add_argument("--rebuilt-file", type=Path, help="file to create once --out-dir holds the script's files only")
    parser.add_argument("--pi", default="pi", help="the pi command (default: %(default)s)")
    return parser


def main(argv: list[str] | None = None, *, runner: AgentRunner = run_agent) -> int:
    """Run the agent for each platform and return a process exit code (0 ok, 1 a post failed, 2 setup error)."""
    args = build_parser().parse_args(argv)
    platforms = PLATFORMS if args.platform == "both" else (args.platform,)
    try:
        pack_text = args.pack_file.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as error:
        gp.log(f"error: cannot read the context pack: {error}")
        return 2
    if "<release " not in pack_text or "<links_to_use>" not in pack_text:
        gp.log("error: the file is not a context pack (no <release> and <links_to_use>); build it with post_context.py")
        return 2
    if args.out_dir.is_file() or (args.out_dir.is_dir() and any(args.out_dir.iterdir())):
        gp.log(f"error: --out-dir {args.out_dir} must be new or empty")
        return 2
    args.out_dir.mkdir(parents=True, exist_ok=True)
    pi = shutil.which(args.pi)
    if not pi:
        gp.log(f"error: {args.pi!r} is not installed")
        return 2

    client = OllamaClient(args.model, host=args.host, num_ctx=args.num_ctx, num_predict=args.num_predict)
    renderer, renderer_parser = gp.builtin_renderer(args.model)
    parameters = {"num_ctx": args.num_ctx, **gp.RENDERER_PARAMETERS.get(renderer, {})}
    if args.num_thread:
        parameters["num_thread"] = args.num_thread
    try:
        client.ensure_ready()
        client.create(AGENT_MODEL, parameters=parameters, renderer=renderer, parser=renderer_parser)
        client.model = AGENT_MODEL
        server = gp._server_facts(client)
        capabilities = server.get("capabilities")
        if isinstance(capabilities, list) and "tools" not in capabilities:
            raise LLMError(f"Ollama finds no tool support in {args.model} ({capabilities}): pi needs it")
    except LLMError as error:
        gp.log(f"error: {error}")
        return 2

    tag, title = gp.release_header(pack_text)
    links = section(pack_text, "links_to_use")
    note = section(pack_text, "maintainer_note").strip()
    messages = {platform: agent_message(platform, tag=tag, links=links, note=note) for platform in platforms}
    sessions: dict[str, Session] = {}
    reports: dict[str, dict[str, Any]] = {}
    checks: dict[str, list[PostCheck]] = {}
    models = pi_config(
        AGENT_MODEL, client.base_url, num_ctx=args.num_ctx, num_predict=args.num_predict, think=args.think
    )
    started = time.monotonic()
    deadline = started + args.timeout
    args.pack_file.unlink()  # the agent must not find it; --out-dir gets a copy after the sessions
    kept = {"context_pack.md": pack_text}
    try:
        for index, platform in enumerate(platforms):
            # Each session gets an equal share of the time that is left, so the first cannot use up the second's.
            share = (deadline - time.monotonic()) / (len(platforms) - index)
            sessions[platform], reports[platform] = write_post(
                args, messages[platform], platform, models=models, pi=pi, timeout=share, runner=runner, kept=kept
            )
    finally:  # also when the run is interrupted
        _write_files(args.out_dir, kept)
        if args.rebuilt_file:
            args.rebuilt_file.unlink(missing_ok=True)  # writing into a named pipe the agent left would not end
            args.rebuilt_file.write_text("", encoding="utf-8")  # only now is nothing in the folder the agent's

    for platform in platforms:
        session, report = sessions[platform], reports[platform]
        name = PLATFORM_NAMES[platform]
        if "error" in report:
            report["error"] = redact(str(report["error"]))
            gp.log(f"error: {report['error']}")
        if session.post:
            (args.out_dir / f"{platform}.md").write_text(session.post + "\n", encoding="utf-8")
            # What the agent read is part of what it wrote from: a number or a name of a file it opened is not made up.
            reference = f"{user_message(pack_text, platform)}\n{session.tool_output}"
            found = check_post(session.post, platform, reference)
            characters, words = counted_length(session.post, set(install_commands(pack_text)))
            report.update(
                characters=len(session.post),
                words=len(session.post.split()),
                counted_characters=characters,
                counted_words=words,
            )
            if session.done_reason == "length":
                found.append(PostCheck(False, "the answer ended by itself", f"cut off at {args.num_predict} tokens"))
        else:
            found = [PostCheck(False, f"the {name} post was written", str(report.get("error", "")))]
        checks[platform] = found + (agent_checks(session, pack_text, args.num_ctx) if session.model_calls else [])
        report["checks"] = [{"ok": c.ok, "text": c.text, "detail": c.detail} for c in checks[platform]]

    try:
        server["loaded_context"] = client.loaded_context_length()  # only known once the model is loaded
    except LLMError as error:
        server["loaded_context"] = f"unavailable ({str(error)[:80]})"
    total = round(time.monotonic() - started, 1)
    run_report = {
        "arm": "pi",
        "model": args.model,
        "release": {"tag": tag, "title": title},
        "options": {
            "temperature": 0.0,
            "seed": 7,
            "num_ctx": args.num_ctx,
            "num_predict": args.num_predict,
            "num_thread": args.num_thread,
        },
        "think": args.think,
        "renderer": renderer or None,
        "server": server,
        "server_settings": {name: os.environ[name] for name in gp.OLLAMA_SERVER_SETTINGS if name in os.environ},
        "cpu_count": os.cpu_count(),
        "seconds": total,
        "posts": reports,
    }
    (args.out_dir / "run_report.json").write_text(
        redact(json.dumps(run_report, indent=2, ensure_ascii=False)), encoding="utf-8"
    )
    run_lines = [
        f"model {args.model} with the pi agent, thinking {args.think}"
        + (f", rendered by Ollama's {renderer} renderer" if renderer else "")
    ]
    for platform in platforms:
        report = reports[platform]
        names = [str(call["name"]) for call in report.get("tool_calls", [])]
        run_lines.append(
            f"{PLATFORM_NAMES[platform]}: {report.get('model_calls', 0)} model call(s), tools "
            f"{', '.join(names) or 'none'}; read {report.get('prompt_tokens', 0)} tokens (largest request "
            f"{report.get('peak_prompt_tokens', 0)}), wrote {report.get('output_tokens', 0)}; "
            f"{report.get('seconds', 0)} s"
        )
    run_lines += [
        f"context window {args.num_ctx} requested, loaded {server.get('loaded_context')}, trained "
        f"{server.get('trained_context')}; total {total} s",
        f"threads {args.num_thread or 'left to Ollama'} ({run_report['cpu_count']} vCPUs here); server settings "
        f"{run_report['server_settings'] or 'not set in this environment'}",
    ]
    posts = {platform: redact(sessions[platform].post) for platform in platforms}
    out: list[str] = [f"Release: {tag} {title}", ""]
    for platform in platforms:
        label = PLATFORM_NAMES[platform].upper()
        post = posts[platform] or "(no post)"
        out += [f"===== {label} POST (copy from here) =====", post, f"===== END {label} POST ====="]
    out.append("===== CHECKS =====")
    for platform in platforms:
        out += [f"{PLATFORM_NAMES[platform]}:", *(f"  {check}" for check in checks[platform])]
    out += ["===== RUN =====", *run_lines, "===== END ====="]
    gp.emit(redact("\n".join(out)))
    summary = [f"### Release posts for {tag} ({args.model} with pi)", f"**Release title:** {title}", ""]
    for platform in platforms:
        fence = gp._fence_for(posts[platform])
        summary += [f"#### {PLATFORM_NAMES[platform]}", f"{fence}text", posts[platform] or "(no post)", fence, ""]
        summary += [gp._summary_check(check) for check in checks[platform]] + [""]
    summary += [f"- {line}" for line in run_lines]
    gp._write_summary(redact("\n".join(summary)))
    return 1 if any("error" in report for report in reports.values()) else 0


def _exit_on_signal(signum: int, _frame: object) -> None:
    """Leave by the normal path, so that every ``finally`` runs, and let no later signal cut that short."""
    for number in (signal.SIGINT, signal.SIGTERM):
        signal.signal(number, signal.SIG_IGN)
    raise SystemExit(128 + signum)


if __name__ == "__main__":
    for number in (signal.SIGINT, signal.SIGTERM):
        signal.signal(number, _exit_on_signal)
    raise SystemExit(main())
