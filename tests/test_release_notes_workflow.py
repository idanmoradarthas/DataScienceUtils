"""Guards for ``.github/workflows/release-notes.yml``: the first workflow of the release chain.

The workflow cannot run in the tests (it needs a runner and a model), so these tests read its text. They protect what
matters most: it is listed first, it can only be started by hand, the job that runs the model has no write access and
no secret, the only job that writes (it opens the changelog pull request) runs no model, user input never reaches a
shell script as text, and every file and option it uses exists.
"""

from __future__ import annotations

from pathlib import Path
import re
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
WORKFLOW = REPO_ROOT / ".github" / "workflows" / "release-notes.yml"
sys.path.insert(0, str(REPO_ROOT / ".github" / "release"))
import generate_changelog as gc  # noqa: E402
import release_files as rf  # noqa: E402

TEXT = WORKFLOW.read_text(encoding="utf-8")


def _job(name: str) -> str:
    """Return the text of one job of the workflow (from its ``  name:`` line to the next job or the end)."""
    found = re.search(rf"^  {re.escape(name)}:\n(.*?)(?=^  [\w-]+:\n|\Z)", TEXT, re.DOTALL | re.MULTILINE)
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


def test_the_name_puts_it_first_in_the_actions_list_and_says_to_run_it_first():
    """The Actions sidebar lists workflows by name, so a leading ``1.`` puts it before the later release steps."""
    name = re.search(r'^name:\s*"?(.+?)"?\s*$', TEXT, re.MULTILINE)
    assert name
    assert name.group(1).startswith("1. Release")
    assert "run first" in name.group(1).lower()
    assert "changelog" in name.group(1).lower()


def test_it_starts_only_by_hand_and_only_the_pull_request_job_can_write():
    """No push, pull request or schedule trigger; ``contents: read`` for the workflow; one job asks for more."""
    triggers = re.search(r"^on:\n((?:[ \t]+.*\n|\n)+)", TEXT, re.MULTILINE)
    assert triggers
    assert re.findall(r"^  ([a-z_]+):", triggers.group(1), re.MULTILINE) == ["workflow_dispatch"]
    permissions = re.search(r"^permissions:\n((?:  .*\n)+)", TEXT, re.MULTILINE)
    assert permissions
    assert permissions.group(1).strip() == "contents: read"
    assert re.findall(r"^  ([\w-]+):\n", TEXT[TEXT.index("\njobs:") :], re.MULTILINE) == ["draft", "changelog-pr"]
    assert "permissions:" not in _job("draft")
    write = re.search(r"^    permissions:\n((?:      .*\n)+)", _job("changelog-pr"), re.MULTILINE)
    assert write
    assert write.group(1).split() == ["contents:", "write", "pull-requests:", "write"]


def test_the_job_that_runs_the_model_has_no_token_and_no_secret():
    """The draft job installs Ollama and runs the model; it gets neither a secret nor the token of the run."""
    draft = _job("draft")
    assert "secrets." not in TEXT
    for word in ("GH_TOKEN", "github.token", "GITHUB_TOKEN", "gh pr", "git push", "git commit"):
        assert word not in draft, word


def test_the_pull_request_job_runs_no_model_and_nothing_the_model_wrote():
    """It starts only after the draft job, only on the default branch, and only calls ``release_files.py`` and git."""
    job = _job("changelog-pr")
    assert "needs: draft" in job
    assert (
        "inputs.open_pull_request && github.ref_type == 'branch' "
        "&& github.ref_name == github.event.repository.default_branch"
    ) in job
    # An expression compares text without regard to case, so the whole ref is compared again, in the shell, first.
    first_step = job.split("steps:\n", 1)[1].split("- uses:")[0]
    assert 'if [ "$GITHUB_REF" != "refs/heads/$DEFAULT_BRANCH" ]; then' in first_step
    assert "exit 1" in first_step
    assert "github.ref_name" not in first_step
    for word in ("ollama", "generate_changelog", "pull_llm", "install_ollama", "setup-python", "pip install"):
        assert word not in job.lower(), word
    assert re.findall(r"python3? (\S+)", job) == [".github/release/release_files.py"]
    assert "GH_TOKEN: ${{ github.token }}" in job
    # No forced push: the only allowed option is the lease that expects the branch to be absent (nothing to overwrite).
    assert "--force" not in job.replace('--force-with-lease="refs/heads/$BRANCH:"', "")
    assert not re.search(r"git push\b.*(?: -f\b|\+)", job)
    assert 'git push --force-with-lease="refs/heads/$BRANCH:" origin "$BRANCH"' in job
    assert "ref: ${{ github.sha }}" in job  # the commit that was drafted, not the tip of the branch


def test_the_pull_request_job_takes_the_files_of_the_draft_job_and_commits_what_the_script_wrote():
    """The artifact name is the one the draft job published as its output, so a re-run of failed jobs finds it."""
    draft, job = _job("draft"), _job("changelog-pr")
    # The draft job names the artifact once (run and attempt of the draft job) and hands the name over as an output.
    assert "artifact: ${{ steps.artifact.outputs.name }}" in draft
    naming = re.search(r"- name: Name the artifact\n(.*?)(?=\n      - )", draft, re.DOTALL)
    assert naming
    assert 'echo "name=release-notes-${GITHUB_RUN_ID}-${GITHUB_RUN_ATTEMPT}" >> "$GITHUB_OUTPUT"' in naming.group(1)
    assert "name: ${{ steps.artifact.outputs.name }}" in draft  # the upload
    assert "name: ${{ needs.draft.outputs.artifact }}" in job  # the download: not built from this job's attempt
    assert "github.run_attempt" not in job
    assert 'git add CHANGELOG.md ".github/release/notes/${VERSION}.json"' in job
    assert rf.DEFAULT_CHANGELOG.as_posix() == "CHANGELOG.md"
    assert rf.DEFAULT_RECORDS.as_posix() == ".github/release/notes"
    assert "--draft" in job  # a draft whose checks found problems is opened as a draft pull request


def test_the_options_and_outputs_the_pull_request_job_uses_exist_in_the_script():
    """``release_files.py apply`` accepts every option the workflow passes and prints every output it reads."""
    job = _job("changelog-pr")
    used = set(re.findall(r"(?<![\w-])(--[a-z][a-z-]*)", job.split("release_files.py apply")[1].split("- name:")[0]))
    apply = rf.build_parser()._subparsers._group_actions[0].choices["apply"]  # noqa: SLF001
    accepted = {option for action in apply._actions for option in action.option_strings}  # noqa: SLF001
    assert {"--notes-dir", "--pr-body-file", "--github-output"} <= used
    assert used <= accepted, used - accepted
    read = set(re.findall(r"steps\.notes\.outputs\.(\w+)", job))
    assert read == {"version", "branch", "problems"}
    assert read <= {"version", "tag", "title", "branch", "problems"}


def test_inputs_reach_the_shell_only_through_environment_variables():
    """No ``${{ ... }}`` expression is written inside a ``run:`` script, so an input cannot inject a command."""
    blocks = _run_blocks()
    assert len(blocks) >= 6
    for block in blocks:
        assert "${{" not in block, f"an expression is interpolated into a script:\n{block}"
    for name in (
        "model",
        "base",
        "threads",
        "max_answer_tokens",
        "pack_tokens",
        "time_limit_minutes",
        "repair",
        "open_pull_request",
    ):
        assert re.search(rf"^\s+\w+: \$\{{\{{ inputs\.{name} \}}\}}$", TEXT, re.MULTILINE), name


def test_the_model_name_is_validated_before_anything_runs():
    """The first step rejects model names that are not ``name:tag`` shaped, before checkout and before any install."""
    steps = re.findall(r"^      - (?:name: (.+)|uses: (.+))$", TEXT, re.MULTILINE)
    assert steps[0][0] == "Validate the inputs"
    assert "[A-Za-z0-9][A-Za-z0-9._:/@-]" in TEXT


def test_every_action_is_pinned_to_a_version_tag():
    """``uses:`` entries carry a version tag, in line with the other workflows."""
    uses = re.findall(r"^\s+(?:- )?uses: (\S+)$", TEXT, re.MULTILINE)
    assert {"actions/checkout", "actions/setup-python", "actions/upload-artifact", "actions/download-artifact"} <= {
        u.split("@")[0] for u in uses
    }
    for action in uses:
        assert re.fullmatch(r"[\w./-]+@v\d+(\.\d+)*", action), action


def test_it_uses_the_shared_ollama_installer_and_the_documented_server_settings():
    """The server comes from the pinned installer, one request at a time, one model, flash attention on."""
    assert "bash .github/tier2/install_ollama.sh" in TEXT
    assert "bash .github/tier2/pull_llm.sh" in TEXT
    for setting in (
        'OLLAMA_NUM_PARALLEL: "1"',
        'OLLAMA_MAX_LOADED_MODELS: "1"',
        'OLLAMA_FLASH_ATTENTION: "1"',
        "OLLAMA_KV_CACHE_TYPE: ${{ inputs.kv_cache }}",
        "OLLAMA_CONTEXT_LENGTH: ${{ inputs.num_ctx }}",
    ):
        assert setting in TEXT, setting


def test_every_file_it_calls_exists():
    """Scripts named in the workflow are in the repository."""
    paths = set(re.findall(r"\.github/[\w./-]+\.(?:sh|py)", TEXT))
    assert paths >= {
        ".github/release/generate_changelog.py",
        ".github/release/release_files.py",
        ".github/tier2/install_ollama.sh",
    }
    for path in paths:
        assert (REPO_ROOT / path).is_file(), path


def test_every_generator_option_it_passes_is_accepted_by_the_generator():
    """Renaming an option of ``generate_changelog.py`` must not silently break the workflow."""
    step = re.search(r"- name: Draft the release notes\n(.*?)(?=\n      - name:)", TEXT, re.DOTALL)
    assert step
    used = set(re.findall(r"(?<![\w-])(--[a-z][a-z-]*)", step.group(1)))
    accepted = {option for action in gc.build_parser()._actions for option in action.option_strings}
    assert {"--model", "--num-ctx", "--num-predict", "--num-thread", "--think", "--base", "--no-repair"} <= used
    assert used <= accepted, used - accepted


def _input_block(name: str) -> str:
    """Return the text of one ``workflow_dispatch`` input."""
    block = re.search(rf"^      {name}:\n(.*?)(?=^      \w+:\n|^permissions:)", TEXT, re.DOTALL | re.MULTILINE)
    assert block, name
    return block.group(1)


def test_the_inputs_offered_for_choices_are_accepted_by_the_generator():
    """The ``think`` choices are values the generator understands."""
    actions = {action.dest: action for action in gc.build_parser()._actions}
    options = re.findall(r'^          - "?([\w]+)"?$', _input_block("think"), re.MULTILINE)
    assert options
    assert set(options) <= set(actions["think"].choices)


def test_the_defaults_are_the_settings_of_the_winning_run_and_agree_with_the_generator():
    """Qwen3.8-27B with thinking off, a 32768-token window and a 4096-token answer; the generator has the same."""

    def default(name: str) -> str:
        found = re.search(r'^        default: "?([^"\n]+)"?$', _input_block(name), re.MULTILINE)
        assert found, name
        return found.group(1)

    assert default("model") == gc.DEFAULT_MODEL == "hf.co/unsloth/Qwen3.8-27B-GGUF:UD-Q2_K_XL"
    assert int(default("num_ctx")) == gc.DEFAULT_NUM_CTX == 32768
    assert int(default("max_answer_tokens")) == gc.DEFAULT_NUM_PREDICT == 4096
    assert (default("think"), default("kv_cache"), default("repair")) == ("off", "f16", "true")
    assert default("time_limit_minutes") == "240"
    parser = gc.build_parser()
    assert parser.parse_args([]).model == gc.DEFAULT_MODEL
    assert parser.parse_args([]).think == "off"
    assert parser.parse_args([]).repair is True
    assert parser.parse_args(["--no-repair"]).repair is False


def test_the_repair_switch_reaches_the_generator_only_as_an_option_set_by_the_script():
    """``repair`` arrives as an environment variable; the script adds ``--no-repair`` unless it is exactly ``true``."""
    assert 'if [ "$REPAIR" != "true" ]; then args+=(--no-repair); fi' in TEXT


def test_the_old_exploration_modes_are_gone():
    """The model gets the context pack in one request; there is no ``mode`` input and no tool-using agent."""
    assert not re.search(r"^      mode:$", TEXT, re.MULTILINE)
    assert not re.search(r"--mode(?![a-z])", TEXT)
    assert not (REPO_ROOT / ".github" / "release" / "agent.py").exists()
    assert not (REPO_ROOT / ".github" / "release" / "repo_tools.py").exists()


def test_the_job_time_limit_is_a_choice_and_the_model_request_gets_all_but_thirty_minutes_of_it():
    """GitHub stops a job after 360 minutes; the request timeout follows the chosen limit instead of a fixed 3000 s."""
    block = re.search(
        r"^      time_limit_minutes:\n(.*?)(?=^      \w+:\n|^permissions:)", TEXT, re.DOTALL | re.MULTILINE
    )
    assert block
    options = [int(value) for value in re.findall(r'^          - "(\d+)"$', block.group(1), re.MULTILINE)]
    assert options
    assert max(options) <= 360
    assert min(options) > 30
    assert re.search(r'default: "(\d+)"', block.group(1)).group(1) == "240"
    assert "timeout-minutes: ${{ fromJSON(inputs.time_limit_minutes) }}" in TEXT
    assert '--timeout "$(( (TIME_LIMIT - 30) * 60 ))"' in TEXT
    assert "--timeout 3000" not in TEXT


def test_the_size_of_the_attached_changes_is_validated_and_only_passed_when_given():
    """``pack_tokens`` is empty or four to six digits, and ``--pack-tokens`` is added only when it is set."""
    assert '[[ -z "$PACK_TOKENS" || "$PACK_TOKENS" =~ ^[0-9]{4,6}$ ]]' in TEXT
    assert 'if [ -n "$PACK_TOKENS" ]; then args+=(--pack-tokens "$PACK_TOKENS"); fi' in TEXT


def test_a_large_model_gets_time_to_load():
    """The model file is read from the disk before the first token, so the server's load timeout is raised."""
    assert 'OLLAMA_LOAD_TIMEOUT: "30m"' in TEXT
