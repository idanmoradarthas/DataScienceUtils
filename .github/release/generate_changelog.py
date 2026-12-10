"""Draft the CHANGELOG section and the release title of a release with a model served by Ollama.

The context pack (``context_pack.py``) is attached to one request and the model answers with JSON under a schema. The
draft is cleaned by code (pull request numbers and bullets of left-out kinds are removed) and checked against the facts
computed from the code (``notes_checks.py``). When the checks find problems, ONE repair request follows: the model
gets its own draft and the list of problems and rewrites only the parts that failed. The repaired parts are used only
when the checks then find fewer problems, so a repair can improve the draft but never make it worse; it is skipped
when there is nothing to repair or not enough of the time limit left.

The result is printed to the log between marker lines, together with the checks and the numbers of the run (tokens,
speeds, context window). Files are written to ``--out-dir`` (the draft is saved before the repair starts) and, on
GitHub Actions, the same text is appended to the job summary. Nothing is committed, tagged or published, and no secret
is read or printed.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import sys
import time
import tomllib
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import context_pack as cp  # noqa: E402
from llm_client import LLMError, OllamaClient, estimate_message_tokens, estimate_tokens, validate_schema  # noqa: E402
from notes_checks import (  # noqa: E402
    Check,
    merge_repair,
    one_line,
    postprocess,
    problem_count,
    render_changelog,
    repair_targets,
    verify_notes,
)
from prompts import NOTES_SCHEMA, NOTES_SYSTEM, repair_message, repair_schema, user_message  # noqa: E402

# The defaults are the settings of the run that won the blind comparison of the models (1.10.0 notes, 4 vCPU runner
# without a GPU): this model and quantization, a 32768-token window, thinking off, greedy decoding with a fixed seed.
DEFAULT_MODEL = "hf.co/unsloth/Qwen3.8-27B-GGUF:UD-Q2_K_XL"
DEFAULT_NUM_CTX = 32768
DEFAULT_NUM_PREDICT = 4096
FULL_WINDOW = 0.98
# Server settings worth recording in the run report. Only these names are read: the environment may hold secrets.
OLLAMA_SERVER_SETTINGS = (
    "OLLAMA_NUM_PARALLEL",
    "OLLAMA_MAX_LOADED_MODELS",
    "OLLAMA_KEEP_ALIVE",
    "OLLAMA_CONTEXT_LENGTH",
    "OLLAMA_FLASH_ATTENTION",
    "OLLAMA_KV_CACHE_TYPE",
)


def log(message: str) -> None:
    """Write a progress line to standard error (standard output carries the result)."""
    print(message, file=sys.stderr, flush=True)


def default_version(repo: Path, head: str, package: str) -> str | None:
    """Return the release version from ``pyproject.toml`` at ``head`` (or ``__version__``), without rc suffixes."""
    text = cp.git_show(repo, head, "pyproject.toml")
    if text:
        try:
            version = tomllib.loads(text).get("project", {}).get("version")
        except tomllib.TOMLDecodeError:
            version = None
        if version:
            return _release_part(str(version))
    init = cp.git_show(repo, head, f"{package}/__init__.py") or ""
    match = re.search(r"__version__\s*=\s*[\"']([^\"']+)[\"']", init)
    return _release_part(match.group(1)) if match else None


def _release_part(version: str) -> str | None:
    """Return ``X.Y.Z`` from a version such as ``1.10.0rc3``."""
    match = re.match(r"^v?(\d+\.\d+\.\d+)", version)
    return match.group(1) if match else None


def pack_budget(num_ctx: int, num_predict: int, system: str, target: int | None = None) -> int:
    """Return the token budget of the context pack: what fits the window after the answer and the instructions.

    ``target`` replaces the default size (``cp.DEFAULT_BUDGET_TOKENS``); the window still limits it, so a large target
    never pushes the answer out of the window.
    """
    free = int((num_ctx - num_predict - estimate_tokens(system) - 400) * 0.9)
    return max(1000, min(target or cp.DEFAULT_BUDGET_TOKENS, free))


def build_parser() -> argparse.ArgumentParser:
    """Create the command line parser."""
    parser = argparse.ArgumentParser(description="Draft release notes with an Ollama model and print them to the log.")
    parser.add_argument("--repo", type=Path, default=Path("."), help="repository root (full history and tags needed)")
    parser.add_argument("--base", help="previous release ref (default: newest X.Y.Z tag)")
    parser.add_argument("--head", default="HEAD", help="ref of the release")
    parser.add_argument("--package", default="ds_utils")
    parser.add_argument("--version", help="release version (default: version in pyproject.toml at --head)")
    parser.add_argument("--date", help="release date YYYY-MM-DD (default: today, UTC)")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Ollama model name (default: %(default)s)")
    parser.add_argument("--host", help="Ollama host (default: OLLAMA_HOST or 127.0.0.1:11434)")
    parser.add_argument("--num-ctx", type=int, default=DEFAULT_NUM_CTX, help="context window requested from Ollama")
    parser.add_argument("--num-predict", type=int, default=DEFAULT_NUM_PREDICT, help="maximum answer tokens")
    parser.add_argument(
        "--pack-tokens",
        type=int,
        default=0,
        help=f"size the context pack may have, in tokens (0 = {cp.DEFAULT_BUDGET_TOKENS}); the window still limits it",
    )
    parser.add_argument("--num-thread", type=int, default=0, help="CPU threads for the model (0 = Ollama decides)")
    parser.add_argument(
        "--think",
        choices=("auto", "on", "off"),
        default="off",
        help="thinking flag for the model (auto = not sent; a model without thinking support ignores off)",
    )
    parser.add_argument(
        "--repair",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="ask the model once to rewrite the parts of its notes that failed a check",
    )
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument(
        "--timeout", type=float, default=7200.0, help="seconds all the model requests of the run may take together"
    )
    parser.add_argument("--out-dir", type=Path, default=Path("release-notes-out"))
    parser.add_argument("--dry-run", action="store_true", help="build and size the prompt, do not call a model")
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


def repair_notes(
    client: OllamaClient,
    system: str,
    user: str,
    notes: dict[str, Any],
    checks: list[Check],
    facts: dict[str, Any],
    pack_text: str,
    *,
    draft_prompt_tokens: int,
    deadline: float,
    log: Any = log,
) -> tuple[dict[str, Any], list[Check], dict[str, Any]]:
    """Ask the model once to rewrite the parts of ``notes`` that failed a check; return notes, checks and a report.

    The request is the draft request, the draft as the model's own answer and the list of problems, so the start of
    the prompt is the same as before (a server that keeps its prompt cache reads only the new part). The rewritten
    parts replace the draft only when the notes are still valid, no check that passed before fails now, and the
    checks find fewer problems than before; any other outcome (an invalid answer, a server error, no time, no room in
    the window) keeps the draft.
    """
    targets = repair_targets(checks)
    before = problem_count(checks)
    report: dict[str, Any] = {"attempted": False, "accepted": False, "parts": targets, "problems_before": before}

    def skip(reason: str) -> tuple[dict[str, Any], list[Check], dict[str, Any]]:
        log(f"[repair] not done: {reason}")
        return notes, checks, {**report, "reason": reason}

    if not targets:
        return skip("there is nothing to repair" if not before else "no part of the notes can be rewritten for them")
    needed = client.usage.seconds  # a repair reads the prompt again at worst and writes less than the draft did
    seconds_left = deadline - time.monotonic()
    if seconds_left < needed:
        return skip(f"{seconds_left:.0f} s are left of the time limit and the draft took {needed:.0f} s")
    follow_up = repair_message([problem for check in checks for problem in check.problems], targets)
    draft = json.dumps(notes, ensure_ascii=False)
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
        {"role": "assistant", "content": draft},
        {"role": "user", "content": follow_up},
    ]
    used = draft_prompt_tokens + estimate_message_tokens(messages[2]) + estimate_message_tokens(messages[3])
    if used + client.options["num_predict"] > client.num_ctx:
        return skip(f"the prompt (~{used} tokens) and the answer limit do not fit in the context window")
    log(f"[repair] rewriting {', '.join(targets)} to fix {before} problem(s)")
    report["attempted"] = True
    try:
        answer, result = client.chat_json_messages(messages, repair_schema(targets), attempts=1, deadline=deadline)
    except LLMError as error:
        return skip(f"the model gave no valid answer ({str(error)[:120]})")
    report.update(
        prompt_tokens=result.prompt_tokens, output_tokens=result.output_tokens, seconds=round(result.seconds, 1)
    )
    merged, dropped = merge_repair(notes, answer, targets)
    if dropped:  # an item of a rewritten part repeated the title of an untouched one: say so instead of hiding it
        report["dropped_repeats"] = dropped
        log(f"[repair] dropped {len(dropped)} rewritten item(s) whose title an untouched item already has: {dropped}")
    if validate_schema(NOTES_SCHEMA, merged):
        return skip("the rewritten notes do not satisfy the schema")
    repaired = verify_notes(merged, facts, pack_text)
    after = problem_count(repaired)
    report["problems_after"] = after
    if len(repaired) == len(checks):  # the same checks in the same order: none that passed may fail now
        broken = [new.text for old, new in zip(checks, repaired, strict=True) if old.ok and not new.ok]
        if broken:
            return skip(f"the rewrite breaks a check that passed in the draft ({broken[0][:100]}); the draft is kept")
    if after >= before:
        return skip(f"the checks find {after} problem(s) after the rewrite, {before} before; the draft is kept")
    report.update(accepted=True, reason=f"problems {before} -> {after}")
    log(f"[repair] accepted: problems {before} -> {after}")
    return merged, repaired, report


def main(argv: list[str] | None = None) -> int:
    """Run the generator and return a process exit code (0 ok, 1 model failure, 2 setup error, 3 strict warnings)."""
    args = build_parser().parse_args(argv)
    repo = args.repo.resolve()
    try:
        base = args.base or cp.latest_release_tag(repo)
    except RuntimeError as error:  # git failed, for example because --repo is not a repository
        log(f"error: {error}")
        return 2
    if not base:
        log("error: no release tag found, pass --base")
        return 2
    version = args.version or default_version(repo, args.head, args.package)
    if not version:
        log("error: cannot read the version from pyproject.toml, pass --version")
        return 2
    date = args.date or datetime.now(timezone.utc).date().isoformat()
    started = time.monotonic()
    try:
        analysis = cp.analyze(repo, base, args.head, args.package)
    except RuntimeError as error:
        log(f"error: {error}")
        return 2
    facts = cp.facts_for_verification(analysis)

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
    server: dict[str, Any] = {}
    if not args.dry_run:
        try:
            client.ensure_ready()
        except LLMError as error:
            log(f"error: {error}")
            return 2
        server = _server_facts(client)

    system = NOTES_SYSTEM
    pack_text, pack_info = cp.build_pack(
        analysis, pack_budget(args.num_ctx, args.num_predict, system, args.pack_tokens or None)
    )
    user = user_message(pack_text, version)
    prompt_tokens = estimate_tokens(system) + estimate_tokens(user)
    log(
        f"[generate] {base}..{args.head} -> {version}; prompt ~{prompt_tokens} tokens of {args.num_ctx} "
        f"(pack ~{pack_info['tokens']}, budget {pack_info['budget']}, fits={pack_info['fits']})"
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "context_pack.md").write_text(pack_text, encoding="utf-8")
    (args.out_dir / "facts.json").write_text(json.dumps(facts, indent=2), encoding="utf-8")
    if args.dry_run:
        print(f"dry run: prompt ~{prompt_tokens} tokens (context window {args.num_ctx}); files in {args.out_dir}")
        return 0

    model_started = time.monotonic()
    deadline = model_started + args.timeout  # one limit for the draft attempts and the repair together
    try:
        notes, draft = client.chat_json_messages(
            [{"role": "system", "content": system}, {"role": "user", "content": user}],
            NOTES_SCHEMA,
            deadline=deadline,
        )
    except LLMError as error:
        log(f"error: {error}")
        return 1
    (args.out_dir / "notes_as_written.json").write_text(
        json.dumps(notes, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    notes, cleaned = postprocess(notes)
    checks = verify_notes(notes, facts, pack_text)
    repair: dict[str, Any] = {"attempted": False, "accepted": False, "reason": "switched off"}
    peak = draft.prompt_tokens

    def save(stage: str) -> dict[str, Any]:
        """Write the result files of this stage and return the run report (the draft is saved before the repair)."""
        try:
            server["loaded_context"] = client.loaded_context_length()  # only known once the model is loaded
        except LLMError as error:
            server["loaded_context"] = f"unavailable ({str(error)[:80]})"
        title = one_line(notes["release_title"])
        report = {
            "stage": stage,
            "model": args.model,
            "version": version,
            "date": date,
            "range": {"base": base, "head": args.head, "base_sha": analysis.base_sha, "head_sha": analysis.head_sha},
            "options": client.options,
            "server": server,
            "server_settings": {name: os.environ[name] for name in OLLAMA_SERVER_SETTINGS if name in os.environ},
            "cpu_count": os.cpu_count(),
            "pack": {key: value for key, value in pack_info.items() if key != "pack_text"},
            "usage": asdict(client.usage),
            "peak_prompt_tokens": peak,
            "context_window_full": peak >= FULL_WINDOW * args.num_ctx,
            "cleaned_by_code": cleaned,
            "repair": repair,
            "checks": [{"ok": check.ok, "text": check.text} for check in checks],
            "seconds": round(time.monotonic() - started, 1),
            "release_title": title,
        }
        (args.out_dir / "changelog.md").write_text(render_changelog(notes, version, date), encoding="utf-8")
        (args.out_dir / "notes.json").write_text(json.dumps(notes, indent=2, ensure_ascii=False), encoding="utf-8")
        (args.out_dir / "run_report.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        return report

    save("draft")
    log(f"[generate] draft written: {problem_count(checks)} problem(s) found by the checks")
    if args.repair:
        notes, checks, repair = repair_notes(
            client,
            system,
            user,
            notes,
            checks,
            facts,
            pack_text,
            draft_prompt_tokens=draft.prompt_tokens or prompt_tokens,
            deadline=deadline,
        )
        peak = max(peak, repair.get("prompt_tokens", 0))
    report = save("final")
    changelog = render_changelog(notes, version, date)
    release_title = report["release_title"]
    usage = client.usage

    check_lines = [str(check) for check in checks]
    speed = (
        f"read {usage.prompt_tokens} tokens at {usage.prompt_tokens / usage.prompt_seconds:.1f}/s, "
        f"wrote {usage.output_tokens} tokens at {usage.output_tokens / usage.eval_seconds:.1f}/s"
        if usage.prompt_seconds and usage.eval_seconds
        else f"read {usage.prompt_tokens} tokens, wrote {usage.output_tokens} tokens"
    )
    repair_line = f"repair: {'accepted' if repair['accepted'] else 'not used'} ({repair['reason']})"
    run_lines = [
        f"model {args.model}, {usage.calls} model call(s); {repair_line}",
        f"cleaned by code: {', '.join(cleaned) if cleaned else 'nothing to clean'}",
        f"context window {args.num_ctx} requested, loaded {server.get('loaded_context')}, trained "
        f"{server.get('trained_context')}; largest prompt {peak} tokens"
        + (" (WINDOW FULL: Ollama may have dropped the start of the prompt)" if report["context_window_full"] else ""),
        f"{speed}; total {report['seconds']} s",
        f"threads {args.num_thread or 'left to Ollama'} ({report['cpu_count']} vCPUs here); server settings "
        f"{report['server_settings'] or 'not set in this environment'}",
    ]
    out = [
        "===== RELEASE (copy from here) =====",
        f"Tag: v{version}",
        f"Release title: {release_title}",
        "",
        changelog.rstrip(),
        "===== CHECKS =====",
        *check_lines,
        "===== RUN =====",
        *run_lines,
        "===== END =====",
    ]
    print("\n".join(out))
    _write_summary(
        "\n".join(
            [
                f"### Release notes draft for v{version} ({args.model})",
                f"**Release title:** {release_title}",
                "",
                "```markdown",
                changelog.rstrip(),
                "```",
                "",
                *(f"- {line}" for line in check_lines),
                "",
                *(f"- {line}" for line in run_lines),
            ]
        )
    )
    return 3 if args.strict and any(not check.ok for check in checks) else 0


if __name__ == "__main__":
    raise SystemExit(main())
