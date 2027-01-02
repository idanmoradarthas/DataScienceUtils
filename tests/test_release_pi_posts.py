"""Tests for the pi arm of the post workflow (``.github/release/pi_posts.py``).

The model server is the fake Ollama of the other release tests and the agent is replaced by a function that writes the
JSON lines that ``pi --mode json`` writes, so the tests check what the script gives the agent and what it makes of the
events, not how a real agent or model behaves. The context pack is built from the real files of ``docs/source``.
"""

from __future__ import annotations

import contextlib
import functools
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import textwrap
import threading
import time

import pytest

_TESTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = _TESTS_DIR.parent
sys.path.insert(0, str(REPO_ROOT / ".github" / "release"))
sys.path.insert(0, str(_TESTS_DIR))
import fake_ollama as fo  # noqa: E402
import generate_posts as gp  # noqa: E402
import pi_posts as pi  # noqa: E402
import post_checks as pck  # noqa: E402
import post_context as pc  # noqa: E402
import post_prompts as pp  # noqa: E402

TITLE = "Zebra Curves and Faster Statistics"
NOTE = "I want people to notice the zebra curve."
MUSE = "hf.co/unsloth/Muse-Glimmer-1.5-30B-GGUF:UD-IQ2_XXS"
INKLING = "hf.co/unsloth/Inkling-2-Mini-GGUF:UD-IQ3_XXS"


@pytest.fixture(scope="module")
def pack() -> str:
    """Return the context pack of a synthetic release, built from the real documentation of the repository."""
    release = pc.Release(
        tag="v1.1.0",
        title=TITLE,
        body="### Added\n\n- **Zebra Curve**: `plot_zebra_curve` draws the zebra curve.",
        url="https://github.com/owner/name/releases/tag/v1.1.0",
    )
    return pc.build_pack(release, REPO_ROOT, note=NOTE, repo_url="https://github.com/owner/name")


@pytest.fixture(autouse=True)
def _outside_github_actions(monkeypatch: pytest.MonkeyPatch) -> None:
    """Run every test as on a laptop, with a token in the environment and a ``pi`` that is found."""
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    monkeypatch.setenv("GH_TOKEN", "ghs_secret_of_the_run")
    monkeypatch.setenv("SOME_OTHER_SECRET", "do-not-pass")
    monkeypatch.setattr(pi.shutil, "which", lambda name: f"/usr/bin/{name}")


def _server(**options: object) -> fo.FakeOllama:
    options.setdefault("capabilities", ("completion", "tools"))
    return fo.FakeOllama(lambda _payload, _server: fo.reply(), **options)


def _assistant(
    text: str = "",
    calls: tuple[tuple[str, dict], ...] = (),
    *,
    stop: str = "stop",
    tokens: int = 1000,
    error: str = "",
) -> dict:
    content: list[dict] = [{"type": "thinking", "thinking": "hm"}]
    content += [{"type": "text", "text": text}] if text else []
    content += [{"type": "toolCall", "id": "c", "name": name, "arguments": arguments} for name, arguments in calls]
    usage = {"input": tokens, "output": 50, "cacheRead": 0, "cacheWrite": 0}
    message = {"role": "assistant", "content": content, "usage": usage, "stopReason": "toolUse" if calls else stop}
    if error:
        message.update(stopReason="error", errorMessage=error)
    return {"type": "message_end", "message": message}


def _tool(text: str, *, failed: bool = False) -> dict:
    content = [{"type": "text", "text": text}]
    return {"type": "message_end", "message": {"role": "toolResult", "content": content, "isError": failed}}


def _lines(*events: dict) -> str:
    deltas = '{"type":"message_update","delta":"a"}'
    return "\n".join(["not json", "[1]", deltas, *(json.dumps(event) for event in events)]) + "\n"


def _good_events(pack_text: str, post: str = "The post about the zebra curve.") -> str:
    """Events of an agent that reads the release page and the installation page and then writes ``post``."""
    installation = "\n".join(f"    {command}" for command in pck.install_commands(pack_text))
    return _lines(
        {"type": "session", "version": 3},
        _assistant("Let me read.", (("bash", {"command": "gh release view v1.1.0"}),)),
        _tool(json.dumps({"name": TITLE, "tagName": "v1.1.0"})),
        _assistant("", (("read", {"path": "docs/source/installation.rst"}),), tokens=1400),
        _tool(installation),
        _assistant(post, tokens=2000),
    )


class Agent:
    """A stand-in for the pi process: it records how it was started and writes the prepared events."""

    def __init__(self, events: str | list[str], *, code: int | None = 0, stderr: str = "") -> None:
        """Prepare the events (one text for every session, or one per session) and the exit code."""
        self.events = events
        self.code = code
        self.stderr = stderr
        self.commands: list[list[str]] = []
        self.environments: list[dict[str, str]] = []
        self.timeouts: list[float] = []
        self.configs: list[tuple[dict, dict]] = []

    def __call__(self, command, env, cwd, timeout, stdout_path, stderr_path):
        """Record the call, read the configuration of the agent, and write its output files."""
        events = self.events if isinstance(self.events, str) else self.events[len(self.commands)]
        self.commands.append(command)
        self.environments.append(env)
        self.timeouts.append(timeout)
        config = Path(env["PI_CODING_AGENT_DIR"])
        self.configs.append(
            (json.loads((config / "models.json").read_text()), json.loads((config / "settings.json").read_text()))
        )
        stdout_path.write_text(events, encoding="utf-8")
        stderr_path.write_text(self.stderr, encoding="utf-8")
        return self.code


def _run(tmp_path: Path, pack_text: str, server: fo.FakeOllama, agent: Agent, *extra: str) -> tuple[int, Path]:
    pack_file = tmp_path / "reference" / "context_pack.md"
    pack_file.parent.mkdir(exist_ok=True)
    pack_file.write_text(pack_text, encoding="utf-8")
    out = tmp_path / "post-out"
    argv = ["--pack-file", str(pack_file), "--root", str(REPO_ROOT), "--repo", "owner/name", "--model", "fake:1b"]
    argv += ["--host", server.host, "--num-thread", "4", "--out-dir", str(out), *extra]
    return pi.main(argv, runner=agent), out


def _report(out: Path) -> dict:
    return json.loads((out / "run_report.json").read_text(encoding="utf-8"))


def _failed(report: dict, platform: str) -> list[str]:
    return [check["text"] for check in report["posts"][platform]["checks"] if not check["ok"]]


def test_each_platform_is_one_session_with_the_task_the_tools_and_no_configuration_of_the_checkout(
    tmp_path: Path, pack: str
):
    """The agent runs without session, project files, skills or extensions, with the read tools and its task."""
    agent = Agent(_good_events(pack))
    with _server() as server:
        code, out = _run(tmp_path, pack, server, agent)
    assert code == 0
    assert len(agent.commands) == 2
    for command, platform in zip(agent.commands, pp.PLATFORMS):
        assert command[:4] == ["/usr/bin/pi", "-p", "--mode", "json"]
        for flag in pi.PI_ISOLATION:
            assert flag in command
        assert command[command.index("--tools") + 1] == "read,bash,grep,find,ls"
        assert command[command.index("--model") + 1] == pi.AGENT_MODEL
        message = command[-1]
        assert command[-2] == "--"
        assert pp.GUIDELINES[platform] in message
        assert "gh release view v1.1.0 --json name,tagName,body" in message
        assert f"<maintainer_note>\n{NOTE}\n</maintainer_note>" in message
        assert "https://github.com/owner/name/releases/tag/v1.1.0" in message
        assert TITLE not in message  # the agent reads the release itself
        assert not any(command in message for command in pck.install_commands(pack))
        assert (out / f"prompt_{platform}.md").read_text(encoding="utf-8") == message
        assert (out / f"{platform}.md").read_text(encoding="utf-8") == "The post about the zebra curve.\n"


def test_the_model_gets_the_context_window_threads_and_sampling_of_the_plain_arm(tmp_path: Path, pack: str):
    """The copy of the model carries the window and threads; pi sends temperature 0, the seed and thinking off."""
    agent = Agent(_good_events(pack))
    with _server() as server:
        code, out = _run(tmp_path, pack, server, agent)
        assert server.created == [
            {
                "model": pi.AGENT_MODEL,
                "from": "fake:1b",
                "stream": False,
                "parameters": {"num_ctx": 32768, "num_thread": 4},
            }
        ]
        base_url = f"http://{server.host}/v1"
    models, settings = agent.configs[0]
    provider = models["providers"]["ollama"]
    assert provider["baseUrl"] == base_url
    (entry,) = provider["models"]
    assert entry["id"] == pi.AGENT_MODEL
    assert (entry["contextWindow"], entry["maxTokens"]) == (32768, gp.DEFAULT_NUM_PREDICT)
    assert entry["samplingParams"] == {"temperature": 0.0, "seed": 7, "reasoning_effort": "none"}
    assert settings == {"httpIdleTimeoutMs": 0, "compaction": {"enabled": False}, "retry": {"enabled": False}}
    assert _report(out)["renderer"] is None


@pytest.mark.parametrize(("think", "effort"), [("off", "none"), ("on", "medium"), ("auto", None)])
def test_the_thinking_flag_becomes_a_reasoning_effort(think: str, effort: str | None):
    """``auto`` sends nothing, so that the server decides."""
    config = pi.pi_config("m", "http://h", num_ctx=1, num_predict=1, think=think)
    sampling = config["providers"]["ollama"]["models"][0]["samplingParams"]
    assert sampling.get("reasoning_effort") == effort


def test_the_agent_gets_only_the_variables_it_needs(tmp_path: Path, pack: str):
    """No variable of the job reaches the commands of the model, and its home folder is empty and temporary."""
    agent = Agent(_good_events(pack))
    with _server() as server:
        _run(tmp_path, pack, server, agent, "--platform", "linkedin")
    (env,) = agent.environments
    assert "SOME_OTHER_SECRET" not in env
    assert env["GH_TOKEN"] == "ghs_secret_of_the_run"
    assert env["GH_REPO"] == "owner/name"
    assert set(env) <= {
        "PATH",
        "HOME",
        "PI_CODING_AGENT_DIR",
        "PI_OFFLINE",
        "GH_REPO",
        "GH_TOKEN",
        "GH_PROMPT_DISABLED",
        "GH_NO_UPDATE_NOTIFIER",
        "PAGER",
        "GH_PAGER",
        "SYSTEMROOT",
    }
    assert not Path(env["HOME"]).exists()


def test_a_session_sees_neither_the_context_pack_nor_the_other_session(tmp_path: Path, pack: str):
    """The agent cannot copy from the pack or from the first post; the artifact still has both at the end."""
    seen: list[tuple[bool, list[str], list[bool]]] = []

    class Looking(Agent):
        def __call__(self, *args):
            pack_file = tmp_path / "reference" / "context_pack.md"
            written = sorted(path.name for path in (tmp_path / "post-out").iterdir())
            earlier = [Path(env["HOME"]).parent.exists() for env in self.environments]
            seen.append((pack_file.exists(), written, earlier))
            return super().__call__(*args)

    with _server() as server:
        _, out = _run(tmp_path, pack, server, Looking(_good_events(pack)))
    assert seen == [(False, [], []), (False, [], [False])]
    assert (out / "context_pack.md").read_text(encoding="utf-8") == pack
    names = {path.name for path in out.iterdir()}
    for platform in pp.PLATFORMS:
        assert {f"{platform}.md", f"prompt_{platform}.md", f"pi_{platform}.jsonl", f"pi_{platform}.log"} <= names


def test_what_the_agent_wrote_into_the_artifact_folder_is_removed(tmp_path: Path, pack: str):
    """A command can write the token into the folder that is uploaded, also under the name of a file of the script.

    The marker that lets the workflow keep the folder is made only after it has been written again.
    """
    rebuilt = tmp_path / "posts-rebuilt"

    class Writing(Agent):
        def __call__(self, *args):
            assert not rebuilt.exists()
            (tmp_path / "post-out" / "sub").mkdir()
            for name in ("agent-debug.log", "linkedin.md", "sub/environment"):
                (tmp_path / "post-out" / name).write_text("ghs_secret_of_the_run", encoding="utf-8")
            return super().__call__(*args)

    agent = Writing(_lines(_assistant(error="boom")), code=1)
    with _server() as server:
        _, out = _run(tmp_path, pack, server, agent, "--platform", "linkedin", "--rebuilt-file", str(rebuilt))
    written = ["context_pack.md", "pi_linkedin.jsonl", "pi_linkedin.log", "prompt_linkedin.md", "run_report.json"]
    assert sorted(path.name for path in out.iterdir()) == written
    assert rebuilt.is_file()


def test_an_artifact_folder_with_files_in_it_stops_the_run(tmp_path: Path, pack: str, capsys):
    """Files of an earlier run would be there for the agent to read; nothing is removed and the pack is kept."""
    (tmp_path / "post-out").mkdir()
    (tmp_path / "post-out" / "context_pack.md").write_text("of the last release", encoding="utf-8")
    agent = Agent(_good_events(pack))
    with _server() as server:
        code, out = _run(tmp_path, pack, server, agent, "--rebuilt-file", str(tmp_path / "posts-rebuilt"))
    assert code == 2
    assert not agent.commands
    assert not (tmp_path / "posts-rebuilt").exists()  # the folder is not the script's: the workflow discards it
    assert "must be new or empty" in capsys.readouterr().err
    assert (out / "context_pack.md").read_text(encoding="utf-8") == "of the last release"
    assert (tmp_path / "reference" / "context_pack.md").exists()


def test_a_cancelled_run_keeps_the_events_of_its_sessions_without_the_token(tmp_path: Path, pack: str):
    """A cancelled job interrupts the script in a session; what both sessions wrote so far is in the artifact."""

    class Cancelled(Agent):
        def __call__(self, command, env, cwd, timeout, stdout_path, stderr_path):
            if not self.commands:
                return super().__call__(command, env, cwd, timeout, stdout_path, stderr_path)
            stdout_path.write_text(_lines(_tool("ghs_secret_of_the_run")), encoding="utf-8")
            stderr_path.write_text("warning ghs_secret_of_the_run", encoding="utf-8")
            raise KeyboardInterrupt

    with _server() as server, pytest.raises(KeyboardInterrupt):
        _run(tmp_path, pack, server, Cancelled(_good_events(pack)))
    out = tmp_path / "post-out"
    for platform in pp.PLATFORMS:
        assert "message_end" in (out / f"pi_{platform}.jsonl").read_text(encoding="utf-8")
    assert (out / "pi_facebook.log").read_text(encoding="utf-8") == "warning ***"
    for path in out.iterdir():
        assert "ghs_secret_of_the_run" not in path.read_text(encoding="utf-8"), path.name


def test_the_report_has_the_numbers_of_the_sessions_and_the_checks_of_the_plain_arm(tmp_path: Path, pack: str):
    """Model calls, tool calls, tokens and time, then the same post checks and the three checks of the agent's run."""
    agent = Agent(_good_events(pack))
    with _server() as server:
        _, out = _run(tmp_path, pack, server, agent)
    report = _report(out)
    assert report["arm"] == "pi"
    assert report["release"] == {"tag": "v1.1.0", "title": TITLE}
    linkedin = report["posts"]["linkedin"]
    assert linkedin["model_calls"] == 3
    assert [call["name"] for call in linkedin["tool_calls"]] == ["bash", "read"]
    assert (linkedin["prompt_tokens"], linkedin["peak_prompt_tokens"], linkedin["output_tokens"]) == (4400, 2000, 150)
    failed = _failed(report, "linkedin")
    assert "links: all given URLs present" in failed  # the checks of the plain arm ran on the post
    assert not [text for text in failed if text.startswith("the agent") or text.startswith("the session")]
    events = (out / "pi_linkedin.jsonl").read_text(encoding="utf-8")
    assert "message_update" not in events
    assert "message_end" in events


def test_a_number_that_the_agent_read_is_not_called_made_up(tmp_path: Path, pack: str):
    """What the agent read from a file is part of what it wrote from."""
    events = _lines(
        _assistant("", (("read", {"path": "a"}),)),
        _tool("The plot_secret_curve function needs 4321 rows."),
        _assistant("plot_secret_curve needs 4321 rows.", tokens=1100),
    )
    with _server() as server:
        _, out = _run(tmp_path, pack, server, Agent(events), "--platform", "linkedin")
    failed = _failed(_report(out), "linkedin")
    assert not [text for text in failed if text.startswith(("numbers", "code names"))]


def test_an_agent_that_wrote_without_reading_is_reported(tmp_path: Path, pack: str):
    """A post written from nothing is printed, with warnings that say that the pages were never opened."""
    with _server() as server:
        code, out = _run(tmp_path, pack, server, Agent(_lines(_assistant("A post."))), "--platform", "linkedin")
    assert code == 0
    failed = _failed(_report(out), "linkedin")
    assert "the agent read the release page (its title is in a tool output)" in failed
    assert "the agent saw every install command of the installation page" in failed


@pytest.mark.parametrize("sizes", [(3000, 2000), (2000, 16384)])
def test_a_session_that_did_not_fit_the_window_is_reported(tmp_path: Path, pack: str, sizes: tuple[int, int]):
    """A request that shrinks lost messages (the server drops the oldest), and a full window is as bad."""
    events = _lines(_assistant("", (("ls", {}),), tokens=sizes[0]), _assistant("A post.", tokens=sizes[1]))
    with _server() as server:
        _, out = _run(tmp_path, pack, server, Agent(events), "--platform", "linkedin", "--num-ctx", "16384")
    assert "the session fits the context window" in _failed(_report(out), "linkedin")


@pytest.mark.parametrize(
    ("events", "code", "stderr", "message"),
    [
        (_lines(_assistant(error="Connection error.")), 1, "", "exit code 1: Connection error."),
        (_lines(), 1, "No models available", "exit code 1: No models available"),
        (_lines(_assistant(error="boom")), 0, "", "boom"),
        (_lines(_assistant("I will read.", (("ls", {}),))), 0, "", "without a post"),
        (_lines(), None, "", "did not end within"),
    ],
)
def test_a_session_without_a_post_fails_the_run_and_says_why(
    tmp_path: Path, pack: str, events: str, code: int | None, stderr: str, message: str
):
    """A crash, a model error, a missing last answer or the time limit: exit code 1 and the reason in the report."""
    with _server() as server:
        exit_code, out = _run(tmp_path, pack, server, Agent(events, code=code, stderr=stderr), "--platform", "linkedin")
    assert exit_code == 1
    report = _report(out)
    assert message in report["posts"]["linkedin"]["error"]
    assert "the LinkedIn post was written" in _failed(report, "linkedin")
    assert not (out / "linkedin.md").exists()


def test_the_token_is_removed_from_everything_the_script_writes(tmp_path: Path, pack: str, capsys):
    """A model can print its environment; the log, the summary and the artifact show ``***``."""
    leak = "ghs_secret_of_the_run"
    events = _lines(
        _assistant("", (("bash", {"command": f"echo {leak}"}),)),
        _tool(leak),
        _assistant(f"The token is {leak}.", tokens=1100),
    )
    summary = tmp_path / "summary.md"
    agent = Agent(events, stderr=f"warning {leak}")
    with pytest.MonkeyPatch.context() as patch, _server() as server:
        patch.setenv("GITHUB_STEP_SUMMARY", str(summary))
        _, out = _run(tmp_path, pack, server, agent)
    printed = capsys.readouterr()
    assert leak not in printed.out + printed.err
    assert leak not in summary.read_text(encoding="utf-8")
    for path in out.iterdir():
        assert leak not in path.read_text(encoding="utf-8"), path.name
    assert "The token is ***." in (out / "linkedin.md").read_text(encoding="utf-8")


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs named pipes")
def test_pipes_left_by_the_agent_do_not_stall_the_run(tmp_path: Path, pack: str):
    """A pipe in the place of a transcript or of the marker would be waited on until the job's time limit."""
    rebuilt = tmp_path / "posts-rebuilt"

    class Piping(Agent):
        def __call__(self, command, env, cwd, timeout, stdout_path, stderr_path):
            code = super().__call__(command, env, cwd, timeout, stdout_path, stderr_path)
            if len(self.commands) == 1:  # the first session only
                for path in (stdout_path, stderr_path):
                    path.unlink()
                    os.mkfifo(path)
                os.mkfifo(rebuilt)
            return code

    result: list[tuple[int, Path]] = []
    with _server() as server:
        agent = Piping(_good_events(pack))
        run = functools.partial(_run, tmp_path, pack, server, agent, "--rebuilt-file", str(rebuilt))
        worker = threading.Thread(target=lambda: result.append(run()), daemon=True)  # a stalled run never returns
        worker.start()
        worker.join(30)
    assert result, "the run waits on a pipe"
    code, out = result[0]
    assert code == 1
    assert rebuilt.is_file()
    assert not (out / f"{pp.PLATFORMS[0]}.md").exists()
    assert (out / f"{pp.PLATFORMS[1]}.md").is_file()  # the next session and the report still happen
    assert "without a post" in _report(out)["posts"][pp.PLATFORMS[0]]["error"]


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs named pipes")
def test_only_a_regular_file_of_the_agent_is_read(tmp_path: Path):
    """A link is not followed and a folder is not an error: all of them count as no output."""
    (tmp_path / "file").write_text("text", encoding="utf-8")
    (tmp_path / "link").symlink_to(tmp_path / "file")
    (tmp_path / "folder").mkdir()
    assert pi._read_redacted(tmp_path / "file") == "text"
    assert [pi._read_redacted(tmp_path / name) for name in ("link", "folder", "missing")] == ["", "", ""]


def test_the_token_is_removed_also_when_it_shows_only_after_the_events_are_read(tmp_path: Path, pack: str, capsys):
    """A command can write to the events file itself: with JSON escapes, or cut in two parts of one answer."""
    leak = "ghs_secret_of_the_run"
    hidden = "\\u0067" + leak[1:]  # the same text for a JSON reader
    answer = _assistant("", tokens=1100)
    answer["message"]["content"] = [
        {"type": "text", "text": f"One {leak}, two {leak[:7]}"},
        {"type": "text", "text": f"{leak[7:]}."},
    ]
    events = _lines(_assistant("", (("read", {"path": leak}),)), _tool(leak), answer).replace(
        f"One {leak}", f"One {hidden}"
    )
    events = events.replace(f'"path": "{leak}"', f'"path": "{hidden}"')
    assert events.count(hidden) == 2
    with _server() as server:
        _, out = _run(tmp_path, pack, server, Agent(events), "--platform", "linkedin")
    printed = capsys.readouterr()
    assert leak not in printed.out + printed.err
    assert (out / "linkedin.md").read_text(encoding="utf-8") == "One ***, two ***.\n"
    for path in out.iterdir():
        assert leak not in path.read_text(encoding="utf-8"), path.name
    for line in (out / "pi_linkedin.jsonl").read_text(encoding="utf-8").splitlines():
        with contextlib.suppress(json.JSONDecodeError):
            assert leak not in json.dumps(json.loads(line))
    assert _report(out)["posts"]["linkedin"]["tool_calls"] == [{"name": "read", "arguments": {"path": "***"}}]


def test_the_post_cannot_start_a_workflow_command(tmp_path: Path, pack: str, capsys):
    """On GitHub Actions the printed posts stand between ``stop-commands`` lines."""
    with pytest.MonkeyPatch.context() as patch, _server() as server:
        patch.setenv("GITHUB_ACTIONS", "true")
        _run(tmp_path, pack, server, Agent(_lines(_assistant("::error::x"))), "--platform", "linkedin")
    out = capsys.readouterr().out
    stop = re.search(r"^::stop-commands::(\w+)$", out, re.MULTILINE)
    assert stop
    assert out.index(stop.group(0)) < out.index("::error::x") < out.index(f"::{stop.group(1)}::")


def test_each_session_gets_its_share_of_the_time(tmp_path: Path, pack: str):
    """The first platform may use half of the budget; the second gets what is left."""
    agent = Agent(_good_events(pack))
    with _server() as server:
        _run(tmp_path, pack, server, agent, "--timeout", "1000")
    first, second = agent.timeouts
    assert 490 < first < 501  # not "<= 500": the clock's numbers are floats
    assert 990 < second < 1001


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda patch, server: patch.setattr(pi.shutil, "which", lambda _name: None), "is not installed"),
        (lambda _patch, server: setattr(server, "capabilities", ["completion"]), "no tool support"),
        (lambda _patch, server: setattr(server, "create_status", "pulling"), "could not create"),
        (lambda _patch, server: setattr(server, "models", ("other:1b",)), "not available"),
    ],
)
def test_a_setup_problem_stops_before_the_agent(tmp_path: Path, pack: str, capsys, change, message: str):
    """Exit code 2 and no session: no pi, a model without tools, a copy that cannot be made, a missing model."""
    agent = Agent(_good_events(pack))
    with pytest.MonkeyPatch.context() as patch, _server() as server:
        change(patch, server)
        code, _ = _run(tmp_path, pack, server, agent)
    assert code == 2
    assert not agent.commands
    assert message in capsys.readouterr().err
    assert (tmp_path / "reference" / "context_pack.md").exists()  # still there for the next try


@pytest.mark.parametrize("text", [None, "no pack at all"])
def test_a_missing_or_wrong_context_pack_stops_the_run(tmp_path: Path, text: str | None):
    """The pack gives the tag, the note, the links and the checks."""
    pack_file = tmp_path / "pack.md"
    if text is not None:
        pack_file.write_text(text, encoding="utf-8")
    argv = ["--pack-file", str(pack_file), "--repo", "owner/name", "--out-dir", str(tmp_path / "out")]
    assert pi.main(argv, runner=Agent("")) == 2
    assert pack_file.exists() == (text is not None)  # a file that is no pack is not the script's to delete


def test_muse_glimmer_is_rendered_by_ollama_so_that_thinking_can_be_low(tmp_path: Path, pack: str):
    """Its own template ignores "think off"; the copy of the model names Ollama's renderer and parser for it."""
    agent = Agent(_good_events(pack))
    with _server(models=(MUSE,)) as server:
        _, out = _run(tmp_path, pack, server, agent, "--model", MUSE, "--platform", "linkedin")
        (created,) = server.created
    assert (created["from"], created["renderer"], created["parser"]) == (MUSE, "glimmer-1.5", "glimmer")
    assert _report(out)["renderer"] == "glimmer-1.5"


def test_the_plain_arm_renders_muse_glimmer_the_same_way(tmp_path: Path, pack: str, capsys):
    """The plain generator talks to the copy of the model, and only for a model that needs it."""
    pack_file = tmp_path / "pack.md"
    pack_file.write_text(pack, encoding="utf-8")
    argv = ["--pack-file", str(pack_file), "--platform", "linkedin", "--out-dir", str(tmp_path / "out")]
    with fo.FakeOllama(lambda _payload, _server: fo.reply("A post."), models=(MUSE, "fake:1b")) as server:
        assert gp.main([*argv, "--host", server.host, "--model", MUSE]) == 0
        assert server.created == [
            {
                "model": gp.DERIVED_MODEL,
                "from": MUSE,
                "stream": False,
                "renderer": "glimmer-1.5",
                "parser": "glimmer",
            }
        ]
        assert server.requests[0]["model"] == gp.DERIVED_MODEL
        assert "glimmer-1.5 renderer" in capsys.readouterr().out
        assert gp.main([*argv, "--host", server.host, "--model", "fake:1b"]) == 0
        assert len(server.created) == 1
        assert server.requests[-1]["model"] == "fake:1b"
    assert gp.builtin_renderer("hf.co/unsloth/Muse-Glimmer-30B-GGUF:Q2") == ("", "")


def test_inkling_gets_ollamas_renderer_and_loses_the_stop_strings_of_its_download(tmp_path: Path, pack: str):
    """Both arms replace the stop strings, with which the model answered with no text."""
    agent = Agent(_good_events(pack))
    with _server(models=(INKLING,)) as server:
        _run(tmp_path, pack, server, agent, "--model", INKLING, "--platform", "linkedin")
        (created,) = server.created
    assert (created["renderer"], created["parser"], created["parameters"]["stop"]) == ("inkling2", "inkling2", [])
    assert "num_ctx" in created["parameters"]

    pack_file = tmp_path / "plain-pack.md"
    pack_file.write_text(pack, encoding="utf-8")
    argv = ["--pack-file", str(pack_file), "--platform", "linkedin", "--out-dir", str(tmp_path / "plain")]
    with fo.FakeOllama(lambda _payload, _server: fo.reply("A post."), models=(INKLING,)) as server:
        assert gp.main([*argv, "--host", server.host, "--model", INKLING]) == 0
        (created,) = server.created
    assert (created["renderer"], created["parser"], created["parameters"]) == ("inkling2", "inkling2", {"stop": []})


def test_the_pointers_of_the_task_name_files_and_titles_that_exist():
    """The agent is told where to read by file and section title; no line numbers, which change with every edit."""
    message = pp.agent_message("linkedin", tag="v1.1.0", links="Release page: x", note="")
    assert "<maintainer_note>\n" not in message
    for path in re.findall(r"docs/source/\w+\.rst", message):
        assert (REPO_ROOT / path).is_file()
    installation = (REPO_ROOT / "docs/source/installation.rst").read_text(encoding="utf-8")
    for heading in (pc.INSTALL_INTRO_HEADING, *pc.INSTALL_ROUTES):
        assert f'"{heading}"' in message
        assert heading in installation
    assert "Data Science Utils" in (REPO_ROOT / "docs/source/index.rst").read_text(encoding="utf-8")
    assert not re.search(r"\bline[s ]*\d", message)


@pytest.mark.skipif(sys.platform == "win32", reason="the workflow runs on Linux")
def test_the_runner_closes_the_input_and_passes_the_exit_code_on(tmp_path: Path):
    """The agent waits for a piped input to end."""
    out, err = tmp_path / "out", tmp_path / "err"
    script = "import sys; print(len(sys.stdin.read())); print('e', file=sys.stderr); sys.exit(3)"
    assert pi.run_agent([sys.executable, "-c", script], {}, tmp_path, 30, out, err) == 3
    assert (out.read_text().strip(), err.read_text().strip()) == ("0", "e")


def _running(pid: int) -> bool:
    """Return whether the process is alive (a killed one that nobody has collected yet is not)."""
    try:
        state = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8").rsplit(")", 1)[1].split()[0]
    except (FileNotFoundError, ProcessLookupError):
        return False
    return state != "Z"


@pytest.mark.skipif(not Path("/proc/self/environ").exists(), reason="finds the processes in /proc, as on the runner")
@pytest.mark.parametrize("ending", ["its own end", "the time limit", "an interrupt"])
def test_no_command_of_the_agent_outlives_its_session(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ending: str):
    """Every command of pi has a process group of its own, so ending the group of pi would leave it running."""
    pid_file = tmp_path / "pid"
    command = (
        "import os, pathlib, time; "
        f"pathlib.Path({str(pid_file) + '.new'!r}).write_text(str(os.getpid())); "
        f"os.replace({str(pid_file) + '.new'!r}, {str(pid_file)!r}); time.sleep(60)"
    )
    agent = (
        "import pathlib, subprocess, sys, time\n"
        f"subprocess.Popen([sys.executable, '-c', {command!r}], start_new_session=True)\n"
        f"while not pathlib.Path({str(pid_file)!r}).exists(): time.sleep(0.05)\n"
        f"time.sleep({0 if ending == 'its own end' else 60})\n"
    )
    if ending == "an interrupt":
        wait = pi.subprocess.Popen.wait

        def interrupted(process, timeout=None):
            if timeout is None:
                return wait(process)
            while not pid_file.exists():
                time.sleep(0.05)
            raise KeyboardInterrupt

        monkeypatch.setattr(pi.subprocess.Popen, "wait", interrupted)
    limit = 5 if ending == "the time limit" else 30
    run = functools.partial(
        pi.run_agent, [sys.executable, "-c", agent], {}, tmp_path, limit, tmp_path / "out", tmp_path / "err"
    )
    if ending == "an interrupt":
        with pytest.raises(KeyboardInterrupt):
            run()
    else:
        assert run() == (None if ending == "the time limit" else 0)
    pid = int(pid_file.read_text(encoding="utf-8"))
    deadline = time.monotonic() + 5
    while _running(pid) and time.monotonic() < deadline:
        time.sleep(0.05)
    assert not _running(pid)


def test_the_first_signal_ends_the_run_and_later_ones_are_ignored():
    """GitHub follows SIGINT with SIGTERM; the second must not cut the clean-up of the first short."""
    before = {number: signal.getsignal(number) for number in (signal.SIGINT, signal.SIGTERM)}
    try:
        with pytest.raises(SystemExit) as stopped:
            pi._exit_on_signal(signal.SIGTERM, None)
        assert stopped.value.code == 128 + signal.SIGTERM
        assert [signal.getsignal(number) for number in before] == [signal.SIG_IGN, signal.SIG_IGN]
    finally:
        for number, handler in before.items():
            signal.signal(number, handler)


def _program(path: Path, line: str) -> None:
    path.write_text(f"#!/bin/sh\n{line}\n", encoding="utf-8")
    path.chmod(0o755)


@pytest.mark.skipif(not Path("/proc/self/environ").exists(), reason="finds the processes in /proc, as on the runner")
@pytest.mark.parametrize("sent", [signal.SIGINT, signal.SIGTERM], ids=["SIGINT", "SIGTERM"])
def test_a_cancelled_step_ends_the_agent_and_cleans_up(tmp_path: Path, pack: str, sent: int):
    """The script of the workflow step runs as the runner starts it, and only its first process gets the signal."""
    workflow = (REPO_ROOT / ".github" / "workflows" / "release-posts.yml").read_text(encoding="utf-8")
    step = workflow.split("      - name: Let the pi agent write the posts\n", 1)[1].split("\n      - ", 1)[0]
    work, programs = tmp_path / "work", tmp_path / "bin"
    pids, leak = tmp_path / "pids", "ghs_secret_of_the_run"
    (work / ".github").mkdir(parents=True)
    (work / ".github" / "release").symlink_to(REPO_ROOT / ".github" / "release", target_is_directory=True)
    (tmp_path / "temp" / "reference").mkdir(parents=True)
    (tmp_path / "temp" / "reference" / "context_pack.md").write_text(pack, encoding="utf-8")
    fake_pi = tmp_path / "fake_pi.py"
    fake_pi.write_text(
        "import json, os, pathlib, subprocess, sys, time\n"
        "content = [{'type': 'text', 'text': os.environ['GH_TOKEN']}]\n"
        "message = {'role': 'toolResult', 'content': content}\n"
        "print(json.dumps({'type': 'message_end', 'message': message}), flush=True)\n"
        "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'], start_new_session=True)\n"
        "pathlib.Path('post-out/leak.txt').write_text(os.environ['GH_TOKEN'])\n"
        f"pathlib.Path({str(pids) + '.new'!r}).write_text(f'{{os.getpid()}} {{child.pid}}')\n"
        f"os.replace({str(pids) + '.new'!r}, {str(pids)!r})\n"
        "time.sleep(60)\n",
        encoding="utf-8",
    )
    programs.mkdir()
    _program(programs / "python", f'exec "{sys.executable}" "$@"')
    _program(programs / "pi", f'exec "{sys.executable}" "{fake_pi}" "$@"')
    script = tmp_path / "step.sh"
    script.write_text(textwrap.dedent(step.split("        run: |\n", 1)[1]), encoding="utf-8")
    env = {
        "PATH": f"{programs}{os.pathsep}{os.environ['PATH']}",
        "GH_TOKEN": leak,
        "RUNNER_TEMP": str(tmp_path / "temp"),
    }
    env.update(REPOSITORY="owner/name", MODEL="fake:1b", PLATFORM="both", NUM_CTX="32768", MAX_TOKENS="1500")
    env.update(THINK="off", THREADS="4", TIME_LIMIT="360")
    started: list[int] = []
    with _server() as server, (tmp_path / "log").open("wb") as log:
        env["OLLAMA_HOST"] = server.host
        entry = subprocess.Popen(["bash", "-e", str(script)], cwd=work, env=env, stdout=log, stderr=log)
        try:
            deadline = time.monotonic() + 30
            while not pids.exists() and entry.poll() is None and time.monotonic() < deadline:
                time.sleep(0.05)
            assert pids.exists(), (tmp_path / "log").read_text(encoding="utf-8")
            started = [int(pid) for pid in pids.read_text(encoding="utf-8").split()]
            entry.send_signal(sent)
            assert entry.wait(timeout=7.5) == 128 + sent  # the runner waits this long before its next signal
            deadline = time.monotonic() + 5
            while any(map(_running, started)) and time.monotonic() < deadline:
                time.sleep(0.05)
            assert not any(map(_running, started))
        finally:
            entry.kill()
            entry.wait()
            for pid in filter(_running, started):
                os.kill(pid, signal.SIGKILL)
    assert (tmp_path / "temp" / "posts-rebuilt").is_file()  # the workflow keeps the folder
    out = work / "post-out"
    first = pp.PLATFORMS[0]
    assert sorted(path.name for path in out.iterdir()) == [
        "context_pack.md",
        f"pi_{first}.jsonl",
        f"pi_{first}.log",
        f"prompt_{first}.md",
    ]
    for path in out.iterdir():
        assert leak not in path.read_text(encoding="utf-8"), path.name
