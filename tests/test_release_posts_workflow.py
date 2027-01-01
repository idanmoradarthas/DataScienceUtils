"""Guards for ``.github/workflows/release-posts.yml``: the fourth workflow of the release chain.

The workflow cannot run in the tests (it needs a runner and a model), so these tests read its text. They protect what
matters most: it is listed after the other release workflows, it can only be started by hand, it can only read, the
token of the run reaches the step that reads the release page and never the step that runs the model in the plain arm
(the agent of the pi arm gets it, to run ``gh release view``), user input never reaches a shell script as text, and
every file and option it uses exists.
"""

from __future__ import annotations

import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import textwrap
import uuid

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
WORKFLOWS = REPO_ROOT / ".github" / "workflows"
WORKFLOW = WORKFLOWS / "release-posts.yml"
sys.path.insert(0, str(REPO_ROOT / ".github" / "release"))
import generate_posts as gp  # noqa: E402
import pi_posts as pi  # noqa: E402
import post_context as pc  # noqa: E402
import post_prompts as pp  # noqa: E402

TEXT = WORKFLOW.read_text(encoding="utf-8")


def _steps() -> dict[str, str]:
    """Return the steps of the job as ``{name or action: text}``, in order (a step starts with ``      - ``)."""
    body = TEXT.split("    steps:\n", 1)[1]
    steps: dict[str, str] = {}
    for chunk in re.split(r"^      - ", body, flags=re.MULTILINE)[1:]:
        label = re.match(r"(?:name: (.+)|uses: (\S+))", chunk)
        assert label, chunk[:60]
        steps[(label.group(1) or label.group(2)).strip()] = chunk
    return steps


def _step(prefix: str) -> str:
    """Return the text of the one step whose name starts with ``prefix``."""
    found = [text for name, text in _steps().items() if name.startswith(prefix)]
    assert len(found) == 1, (prefix, list(_steps()))
    return found[0]


def _input(name: str) -> str:
    """Return the text of one input of ``workflow_dispatch``."""
    found = re.search(rf"^      {name}:\n((?:        .*\n)+)", TEXT, re.MULTILINE)
    assert found, name
    return found.group(1)


def _options(name: str) -> list[str]:
    """Return the options of a ``choice`` input, in the order of the workflow."""
    return re.findall(r'^          - "?([^"\n]+)"?$', _input(name), re.MULTILINE)


def _default(name: str) -> str:
    """Return the default of an input."""
    found = re.search(r'^        default: "?([^"\n]*)"?$', _input(name), re.MULTILINE)
    assert found, name
    return found.group(1)


def _run_blocks() -> list[str]:
    """Return the text of every ``run:`` step (single line or block scalar)."""
    blocks: list[str] = []
    lines = TEXT.splitlines()
    for index, line in enumerate(lines):
        match = re.match(r"^(\s*)(?:- )?run:\s*(.*)$", line)
        if not match:
            continue
        indent, rest = len(match.group(1)), match.group(2)
        if rest and rest not in {"|", "|-", ">"}:
            blocks.append(rest)
            continue
        body = []
        for follower in lines[index + 1 :]:
            if follower.strip() and len(follower) - len(follower.lstrip()) <= indent:
                break
            body.append(follower)
        blocks.append("\n".join(body))
    return blocks


def _name(path: Path) -> str:
    found = re.search(r'^name:\s*"?(.+?)"?\s*$', path.read_text(encoding="utf-8"), re.MULTILINE)
    assert found, path
    return found.group(1)


def test_the_name_lists_it_after_the_other_release_workflows():
    """The Actions sidebar lists workflows by name: ``1.`` to ``3.`` are the other release steps."""
    names = [_name(WORKFLOWS / file) for file in ("release-notes.yml", "release.yml", "release-conda.yml")]
    assert [name[:2] for name in names] == ["1.", "2.", "3."]
    name = _name(WORKFLOW)
    assert name.startswith("4. Release")
    assert "LinkedIn" in name
    assert "Facebook" in name
    assert sorted([*names, name])[-1] == name


def test_the_other_release_workflows_name_this_one_in_the_list_of_the_chain():
    """The comment at the top of each release workflow lists the four steps; the fourth is this workflow."""
    for file in ("release-notes.yml", "release.yml", "release-conda.yml", "release-posts.yml"):
        text = (WORKFLOWS / file).read_text(encoding="utf-8")
        assert "4. Release - Draft the LinkedIn and Facebook posts" in text, file
        if file != WORKFLOW.name:
            assert "release-posts.yml" in text, file
        assert "later: the posts" not in text, file


def test_it_starts_only_by_hand_and_can_only_read():
    """No push, pull request or schedule trigger; ``contents: read`` and no job asks for more; one job."""
    triggers = re.search(r"^on:\n((?:[ \t]+.*\n|\n)+)", TEXT, re.MULTILINE)
    assert triggers
    assert re.findall(r"^  ([a-z_]+):", triggers.group(1), re.MULTILINE) == ["workflow_dispatch"]
    permissions = re.search(r"^permissions:\n((?:  .*\n)+)", TEXT, re.MULTILINE)
    assert permissions
    assert permissions.group(1).strip() == "contents: read"
    assert re.findall(r"^  ([\w-]+):\n", TEXT[TEXT.index("\njobs:") :], re.MULTILINE) == ["posts"]
    assert not re.search(r"^    permissions:", TEXT, re.MULTILINE)
    for word in (
        "contents: write",
        "pull-requests",
        "git push",
        "git commit",
        "gh pr",
        "gh release create",
        "gh release edit",
    ):
        assert word not in TEXT.replace("# ", ""), word
    assert "secrets." not in TEXT
    assert re.search(r"^concurrency:\n  group: release-posts\n  cancel-in-progress: false$", TEXT, re.MULTILINE)


def test_the_token_reaches_only_the_steps_that_read_the_release_page():
    """``GH_TOKEN`` is in the environment of the context step and of the pi agent, and of the check of its folder."""
    assert TEXT.count("github.token") == 3
    assert len(re.findall(r"^\s+GH_TOKEN:", TEXT, re.MULTILINE)) == 3
    context = _step("Build the context pack")
    agent = _step("Let the pi agent write the posts")
    check = _step("Check what the pi arm")
    assert "GH_TOKEN: ${{ github.token }}" in check
    assert "python" not in check.split("run: |", 1)[1]  # the agent can write to the checkout: no script of it is run
    assert "GH_TOKEN: ${{ github.token }}" in agent
    assert "if: inputs.arm == 'pi'" in agent
    assert "GH_TOKEN: ${{ github.token }}" in context
    assert "post_context.py" in context
    for word in ("ollama", "generate_posts", "pull_llm", "install_ollama"):
        assert word not in context.lower(), word
    for name, text in _steps().items():
        if text not in (context, agent, check):
            assert "GH_TOKEN" not in text, name
    assert "GH_TOKEN" not in TEXT.split("    steps:\n", 1)[0]  # not in the environment of the job either
    checkout = _step("actions/checkout")
    assert "persist-credentials: false" in checkout


def test_the_steps_run_in_the_order_that_fails_early_and_keeps_the_model_last():
    """Validate, check out, read the release page (before the model is downloaded), then Ollama, then the model."""
    names = list(_steps())
    order = [
        "Validate the inputs",
        "actions/checkout@v7",
        "actions/setup-python@v7",
        "Build the context pack from the release page",
        "Describe the runner",
        "actions/setup-node@v7",
        "Install the pi agent (pinned in .github/tier2/pins.env)",
        "Install Ollama (pinned in .github/tier2/pins.env) and start the server",
        "Pull the model",
        "Write the posts",
        "Let the pi agent write the posts",
        "Stop the agent and discard an unfinished folder",
        "Show what the Ollama server reported",
        "Check what the pi arm is about to upload",
        "Upload the posts and the run files",
    ]
    assert names == order


def test_the_inputs_reach_the_shell_only_through_environment_variables():
    """No ``${{ ... }}`` inside a script: a value with a quote or a ``$(`` in it cannot become a command."""
    for block in _run_blocks():
        assert "${{" not in block, block
    for variable in ("TAG", "NOTE", "MODEL", "THREADS", "MAX_TOKENS"):
        assert re.search(rf"^\s+{variable}: \${{{{ inputs\.\w+ }}}}$", _step("Validate the inputs"), re.MULTILINE), (
            variable
        )
    note = _step("Build the context pack")
    assert 'printf \'%s\' "$NOTE" > "$RUNNER_TEMP/maintainer_note.txt"' in note
    assert '--note-file "$RUNNER_TEMP/maintainer_note.txt"' in note


def test_the_inputs_are_validated_with_the_same_limits_as_the_scripts():
    """The workflow refuses what the scripts would refuse, before the runner has installed anything."""
    validate = _step("Validate the inputs")
    assert str(pc.MAX_NOTE_CHARS) in validate
    assert "${#NOTE}" in validate
    assert r"^v?[0-9]+\.[0-9]+\.[0-9]+$" in validate
    for good in ("v1.10.0", "1.10.0"):
        assert pc.TAG.match(good)
    assert pc.TAG.pattern == r"^v?\d+\.\d+\.\d+$"
    assert "set -" not in validate or "exit 1" in validate
    assert 'fail "' in validate


def _flags_of(script: str) -> set[str]:
    """Return the options that the workflow passes to ``script`` (the ``--word`` tokens of its command)."""
    flags: set[str] = set()
    for block in _run_blocks():
        for command in re.findall(rf"python \.github/release/{script}(?:\\\n|[^\n])*(?:\n(?:[ \t]+--[^\n]*))*", block):
            flags |= set(re.findall(r"(?<![\w-])(--[a-z][a-z-]*)", command))
    return flags


def test_every_option_the_workflow_passes_exists_in_the_scripts():
    """A renamed option fails here and not after the model has been downloaded."""
    context = _flags_of("post_context.py")
    posts = _flags_of("generate_posts.py")
    assert context >= {"--root", "--repo", "--tag", "--note-file", "--out-dir"}
    assert posts >= {"--pack-file", "--platform", "--model", "--num-ctx", "--num-predict", "--timeout", "--out-dir"}
    assert context <= set(pc.build_parser()._option_string_actions)  # noqa: SLF001
    assert posts <= set(gp.build_parser()._option_string_actions)  # noqa: SLF001
    agent = _flags_of("pi_posts.py")
    assert agent >= posts | {"--root", "--repo"}
    assert agent <= set(pi.build_parser()._option_string_actions)  # noqa: SLF001


def test_the_files_the_workflow_runs_exist_and_ollama_comes_from_the_pinned_installer():
    """Every path in a ``run:`` step is a file of the repository; Ollama is installed by the shared script only."""
    paths = {
        path for block in _run_blocks() for path in re.findall(r"(?<![\w/.-])(\.github/[\w./-]+\.(?:py|sh))", block)
    }
    assert paths >= {
        ".github/release/post_context.py",
        ".github/release/generate_posts.py",
        ".github/release/pi_posts.py",
        ".github/tier2/install_ollama.sh",
        ".github/tier2/pull_llm.sh",
    }
    for path in paths:
        assert (REPO_ROOT / path).is_file(), path
    for word in ("curl", "wget", "ollama serve", "ollama pull", "OLLAMA_VERSION"):
        assert word not in TEXT.replace("# ", "").replace("Ollama server settings", ""), word
    assert 'OLLAMA_LOG="$RUNNER_TEMP/ollama-server.log" bash .github/tier2/install_ollama.sh' in TEXT


def test_the_defaults_of_the_inputs_are_the_defaults_of_the_generator():
    """What the workflow starts with is what ``generate_posts.py`` would use, and the choices fit the generator."""
    assert _default("model") == gp.DEFAULT_MODEL
    assert int(_default("num_ctx")) == gp.DEFAULT_NUM_CTX
    assert int(_default("max_answer_tokens")) == gp.DEFAULT_NUM_PREDICT
    assert _options("platform") == ["both", *pp.PLATFORMS]
    assert _default("platform") == "both"
    assert set(_options("think")) <= {"off", "auto", "on"}
    assert _default("think") == "off"
    assert _default("tag") == ""
    assert _default("maintainer_note") == ""
    assert _default("num_ctx") == _options("num_ctx")[0]
    assert _options("kv_cache")[0] == "f16"
    assert re.search(r"^        required: false$", _input("maintainer_note"), re.MULTILINE)
    assert re.search(r"^        type: string$", _input("maintainer_note"), re.MULTILINE)
    assert re.search(r"^        required: false$", _input("tag"), re.MULTILINE)


def test_the_time_limit_leaves_the_model_requests_less_than_the_job_may_take():
    """The job limit is an input; the requests get all but 30 minutes of it, which the setup and the upload need."""
    options = [int(option) for option in _options("time_limit_minutes")]
    assert _default("time_limit_minutes") == str(options[0])
    assert min(options) > 30
    assert "timeout-minutes: ${{ fromJSON(inputs.time_limit_minutes) }}" in TEXT
    assert '--timeout "$(( (TIME_LIMIT - 30) * 60 ))"' in _step("Write the posts")


def test_the_model_step_has_the_settings_of_the_ollama_server_and_no_credentials():
    """The server settings are in the environment of the job; the step that writes the posts adds only its options."""
    job_env = TEXT.split("    env:\n", 1)[1].split("    steps:\n", 1)[0]
    for setting in (
        'OLLAMA_NUM_PARALLEL: "1"',
        'OLLAMA_MAX_LOADED_MODELS: "1"',
        'OLLAMA_FLASH_ATTENTION: "1"',
        "OLLAMA_KV_CACHE_TYPE: ${{ inputs.kv_cache }}",
        "OLLAMA_CONTEXT_LENGTH: ${{ inputs.num_ctx }}",
    ):
        assert setting in job_env, setting
    step = _step("Write the posts")
    for word in ("GH_TOKEN", "GITHUB_TOKEN", "github.token"):
        assert word not in step, word
    assert "secrets" not in step
    assert "python .github/release/generate_posts.py \\\n            --pack-file post-out/context_pack.md" in step


def test_the_posts_and_the_run_files_are_uploaded_even_when_a_check_or_the_model_fails():
    """The artifact is the way to read the posts after the run; it is uploaded with ``always()``.

    In the pi arm the upload also needs both steps that clean the folder to have succeeded.
    """
    upload = _step("Upload the posts")
    condition = "(steps.cleared.outcome == 'success' && steps.checked.outcome == 'success')"
    assert f"if: always() && (inputs.arm != 'pi' || {condition})\n" in upload
    for name, step_id in (("Stop the agent", "cleared"), ("Check what the pi arm", "checked")):
        assert f"id: {step_id}\n" in _step(name)
        assert "if: always() && inputs.arm == 'pi'" in _step(name)
    assert '--rebuilt-file "$RUNNER_TEMP/posts-rebuilt"' in _step("Let the pi agent write the posts")
    assert "path: post-out/" in upload
    assert "name: release-posts-${{ inputs.arm }}-${{ github.run_id }}-${{ github.run_attempt }}" in upload
    assert "retention-days: 30" in upload


def _script(step: str) -> str:
    """Return the script of the ``run: |`` block of a step."""
    return textwrap.dedent(_step(step).split("run: |\n", 1)[1])


def _run_step(step: str, work: Path, *, marker: str = "", **env: str) -> subprocess.CompletedProcess:
    """Run the script of a step in ``work``, the way the runner runs a ``run:`` step.

    The variable that marks the processes of an agent is renamed to ``marker``, so that no step can stop the agent of
    a test that runs at the same time.
    """
    script = _script(step).replace(f"^{pi.SESSION_VARIABLE}=", f"^{marker or f'CHECK_{uuid.uuid4().hex}'}=")
    env = {"PATH": os.environ["PATH"], "RUNNER_TEMP": str(work / "temp"), **env}
    process = subprocess.Popen(
        ["bash", "-e", "-c", script],
        cwd=work,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        out, err = process.communicate(timeout=30)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)  # a copy blocked on a named pipe would outlive the shell
        process.communicate()
        raise
    return subprocess.CompletedProcess(process.args, process.returncode, out, err)


def _finished(work: Path) -> None:
    """Leave the marker the script writes once the folder holds its own files only."""
    (work / "temp").mkdir(exist_ok=True)
    (work / "temp" / "posts-rebuilt").touch()


@pytest.mark.skipif(sys.platform != "linux", reason="the step runs on Linux only")
@pytest.mark.parametrize("finished", [True, False], ids=["finished", "unfinished"])
def test_what_an_agent_left_running_is_stopped_and_only_a_finished_folder_is_kept(tmp_path: Path, finished: bool):
    """Without the marker of the script, nothing in the folder is known to be its own."""
    assert f"^{pi.SESSION_VARIABLE}=" in _script("Stop the agent")
    marker = f"CHECK_{uuid.uuid4().hex}"
    folder = tmp_path / "post-out"
    folder.mkdir()
    (folder / "linkedin.md").write_text("Who wrote this?\n", encoding="utf-8")
    if finished:
        _finished(tmp_path)
    left = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], env={marker: "1"})
    try:
        done = _run_step("Stop the agent", tmp_path, marker=marker)
        assert done.returncode == 0, done.stderr
        assert left.wait(timeout=10) == -signal.SIGKILL
    finally:
        left.kill()
        left.wait()
    assert folder.exists() is finished
    assert (folder / "linkedin.md").exists() is finished


@pytest.mark.skipif(sys.platform != "linux", reason="the step runs on Linux only")
def test_after_a_forced_kill_only_the_server_logs_are_uploaded(tmp_path: Path):
    """The steps run in the order of the workflow on what a killed script leaves: no marker, the agent's files.

    A named pipe where the server log is copied to would hang the copy, and the job, if it were still there.
    """
    (tmp_path / "temp").mkdir()
    for name in ("ollama-server.log", "pull.log"):
        (tmp_path / "temp" / name).write_text("runner started\n", encoding="utf-8")
    folder = tmp_path / "post-out"
    folder.mkdir()
    os.mkfifo(folder / "ollama-server.log")
    (folder / "agent-notes.txt").write_text("anything\n", encoding="utf-8")
    assert _run_step("Stop the agent", tmp_path).returncode == 0
    assert _run_step("Show what the Ollama server", tmp_path).returncode == 0
    assert _run_step("Check what the pi arm", tmp_path, GH_TOKEN="t0ken").returncode == 0
    assert sorted(path.name for path in folder.iterdir()) == ["ollama-server.log", "pull.log"]


@pytest.mark.skipif(sys.platform != "linux", reason="the step runs on Linux only")
def test_a_forged_marker_with_pipes_and_links_does_not_stall_or_misdirect_the_log_step(tmp_path: Path):
    """The agent can create the marker too: the copy of the logs must still not wait on a pipe or follow a link."""
    (tmp_path / "temp").mkdir()
    (tmp_path / "temp" / "ollama-server.log").write_text("runner started\n", encoding="utf-8")
    (tmp_path / "temp" / "pull.log").write_text("pulled\n", encoding="utf-8")
    (tmp_path / "outside.txt").write_text("untouched\n", encoding="utf-8")
    folder = tmp_path / "post-out"
    folder.mkdir()
    (folder / "linkedin.md").write_text("The post.\n", encoding="utf-8")
    os.mkfifo(folder / "ollama-server.log")
    (folder / "pull.log").symlink_to(tmp_path / "outside.txt")
    _finished(tmp_path)
    assert _run_step("Stop the agent", tmp_path).returncode == 0
    assert _run_step("Show what the Ollama server", tmp_path).returncode == 0
    assert _run_step("Check what the pi arm", tmp_path, GH_TOKEN="t0ken").returncode == 0
    assert sorted(path.name for path in folder.iterdir()) == ["linkedin.md", "ollama-server.log", "pull.log"]
    assert (folder / "pull.log").read_text(encoding="utf-8") == "pulled\n"
    assert (tmp_path / "outside.txt").read_text(encoding="utf-8") == "untouched\n"
    (tmp_path / "temp" / "ollama-server.log").unlink()
    os.mkfifo(tmp_path / "temp" / "ollama-server.log")  # the source of the copy can be replaced as well
    assert _run_step("Show what the Ollama server", tmp_path).returncode == 0


@pytest.mark.skipif(sys.platform != "linux", reason="the step runs on Linux only")
def test_a_link_in_the_place_of_the_folder_is_removed_and_never_followed(tmp_path: Path):
    """``post-out`` itself can be made a link, and an upload would follow it."""
    assert _run_step("Stop the agent", tmp_path).returncode == 0  # nothing was written yet
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "keep.txt").write_text("t0ken", encoding="utf-8")
    for finished in (False, True):
        (tmp_path / "post-out").symlink_to(outside, target_is_directory=True)
        if finished:
            _finished(tmp_path)
            assert _run_step("Check what the pi arm", tmp_path, GH_TOKEN="t0ken").returncode == 0
        else:
            assert _run_step("Stop the agent", tmp_path).returncode == 0
        assert not (tmp_path / "post-out").is_symlink()
        assert (outside / "keep.txt").read_text(encoding="utf-8") == "t0ken"


@pytest.mark.skipif(sys.platform != "linux", reason="the step runs on Linux only")
def test_the_check_before_the_upload_removes_the_token_and_the_links(tmp_path: Path):
    """It does not depend on the script, and fails without a token to look for, so that nothing is uploaded."""
    token = "ghs_secret_of_the_run"
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "keep.txt").write_text(token, encoding="utf-8")
    folder = tmp_path / "post-out"
    (folder / "deep" / token).mkdir(parents=True)
    (folder / "deep" / token / "inside").write_text("x", encoding="utf-8")
    (folder / f"name-{token}").write_text("x", encoding="utf-8")
    (folder / "deep" / "leak.txt").write_text(f"a {token} b", encoding="utf-8")
    (folder / "-rf leak").write_bytes(b"\0\xff" + token.encode())
    (folder / ".hidden").write_text(token, encoding="utf-8")
    (folder / "linkedin.md").write_text("The post.\n", encoding="utf-8")
    (folder / "file-link").symlink_to(outside / "keep.txt")
    (folder / "folder-link").symlink_to(outside, target_is_directory=True)
    os.mkfifo(folder / "pipe")
    done = _run_step("Check what the pi arm", tmp_path, GH_TOKEN=token)
    assert done.returncode == 0, done.stderr
    assert sorted(str(path.relative_to(folder)) for path in folder.rglob("*")) == ["deep", "linkedin.md"]
    assert (outside / "keep.txt").read_text(encoding="utf-8") == token  # a link is removed, never followed
    assert _run_step("Check what the pi arm", tmp_path, GH_TOKEN="").returncode != 0


def test_the_actions_are_the_versions_of_the_other_release_workflows():
    """One version of each action across the release chain, so one update (Dependabot) moves all of them."""
    used = set(re.findall(r"uses: (\S+@\S+)", TEXT))
    assert used == {
        "actions/checkout@v7",
        "actions/setup-node@v7",  # only the pi arm installs an npm package
        "actions/setup-python@v7",
        "actions/upload-artifact@v7",
    }
    used.discard("actions/setup-node@v7")
    notes = (WORKFLOWS / "release-notes.yml").read_text(encoding="utf-8")
    assert used <= set(re.findall(r"uses: (\S+@\S+)", notes))


def test_the_lines_of_the_server_log_cannot_start_a_workflow_command():
    """The step that replays the server log shows ``::`` at a line start as ``: :``, and ``##[`` as ``# #[``."""
    step = _step("Show what the Ollama server reported")
    command = re.search(r"\| sed -E '([^']+)'", step)
    assert command, step
    assert command.group(1) == "s/^[[:space:]]*::/: :/; s/##\\[/# #[/g"
    # The filter comes after the lines are picked and cut, so no later command can bring a raw line back. A bare CR
    # ends a line for the runner, so it becomes a newline before the filter looks at the line starts.
    assert "| tail -n 60 | tr '\\r' '\\n' | sed -E " in step
    sed, tr = shutil.which("sed"), shutil.which("tr")
    if sed and tr and sys.platform != "win32":  # the step runs on Linux only
        raw = b"::error::x\n  ::add-mask::y\nlayers :: ok\nprogress\r::group::g\n##[error]z and ##[group]w\n"
        split = subprocess.run([tr, "\\r", "\\n"], input=raw, capture_output=True, check=True).stdout
        shown = subprocess.run([sed, "-E", command.group(1)], input=split, capture_output=True, check=True).stdout
        assert (
            shown == b": :error::x\n: :add-mask::y\nlayers :: ok\nprogress\n: :group::g\n# #[error]z and # #[group]w\n"
        )


def test_the_arm_is_plain_unless_the_pi_agent_is_asked_for():
    """The default run is the one of before the pi arm; every step of one arm only runs for that arm."""
    assert _options("arm") == ["plain", "pi"]
    assert _default("arm") == "plain"
    assert "if: inputs.arm == 'plain'" in _step("Write the posts")
    for name in ("actions/setup-node", "Install the pi agent", "Let the pi agent write the posts"):
        assert "if: inputs.arm == 'pi'" in _step(name), name
    validate = _step("Validate the inputs")
    assert '[[ "$ARM" != "pi" || "$NUM_CTX" -ge 16384 ]] || fail' in validate


def test_the_pi_agent_is_installed_from_the_pinned_version_without_install_scripts():
    """The version is set in ``pins.env`` only, and the package cannot run code while it is installed."""
    pins = (REPO_ROOT / ".github" / "tier2" / "pins.env").read_text(encoding="utf-8")
    assert re.search(r'^PI_VERSION="\d+\.\d+\.\d+"$', pins, re.MULTILINE)
    install = _step("Install the pi agent")
    assert "source .github/tier2/pins.env" in install
    assert '--ignore-scripts --no-audit --no-fund "@earendil-works/pi-coding-agent@$PI_VERSION"' in install


def test_the_context_pack_of_the_pi_arm_is_written_outside_the_checkout():
    """The agent must find the context itself; the pack is for the checks and is read from where it was written."""
    context = _step("Build the context pack")
    assert 'if [[ "$ARM" == "pi" ]]; then pack_dir="$RUNNER_TEMP/reference"; fi' in context
    assert '--out-dir "$pack_dir"' in context
    assert '--pack-file "$RUNNER_TEMP/reference/context_pack.md"' in _step("Let the pi agent write the posts")
