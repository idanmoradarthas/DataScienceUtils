"""Guards for ``.github/workflows/release.yml``: the second workflow of the release chain.

The workflow cannot run in the tests (it needs a runner, PyPI and GitHub), so these tests read its text. They protect
what matters most when a package is published: it is listed second, it starts only by hand and only from the default
branch, the plan is checked before anything is built, no token or password exists anywhere in it (PyPI trusted
publishing), only the PyPI job can ask for an identity token and only the last job can write to the repository, the
files that are published are the files that were built and tested, user input never reaches a shell as text, and every
option it passes exists in the scripts.
"""

from __future__ import annotations

import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import textwrap

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
WORKFLOW = REPO_ROOT / ".github" / "workflows" / "release.yml"
sys.path.insert(0, str(REPO_ROOT / ".github" / "release"))
import release_files as rf  # noqa: E402
import release_publish as rp  # noqa: E402

TEXT = WORKFLOW.read_text(encoding="utf-8")
# The same text without the comment lines: what the runner executes, which the guards below look at.
CODE = "\n".join(line for line in TEXT.splitlines() if not line.lstrip().startswith("#"))
BASH = shutil.which("bash")
# The step scripts are run with bash on Linux and macOS; on Windows the runner has no stable bash on the path.
needs_bash = pytest.mark.skipif(sys.platform == "win32" or BASH is None, reason="runs the step scripts with bash")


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


def _declared_outputs(job: str) -> set[str]:
    """Return the names under the ``outputs:`` of a job."""
    found = re.search(r"^    outputs:\n((?:      .*\n)+)", job, re.MULTILINE)
    return set(re.findall(r"^      (\w+):", found.group(1), re.MULTILINE)) if found else set()


def _step_script(job_name: str, step_name: str) -> str:
    """Return the shell script of one step of a job, without the indentation of the block."""
    found = re.search(
        rf"- name: {re.escape(step_name)}\n(?:        .*\n)*?        run: \|\n((?:          .*\n|\n)+)", _job(job_name)
    )
    assert found, step_name
    return textwrap.dedent(found.group(1))


def _run_script(script: str, stubs: str, env: dict[str, str]) -> tuple[int, str]:
    """Run a step script with bash like the runner does (``-e -o pipefail``); ``stubs`` are shell functions."""
    result = subprocess.run(  # noqa: S603
        [BASH, "-e", "-o", "pipefail", "-c", f"{stubs}\n{script}"],
        capture_output=True,
        text=True,
        env={**os.environ, **env},
        check=False,
        timeout=60,
    )
    return result.returncode, result.stdout


def _permissions(job: str) -> list[str]:
    """Return the words of the ``permissions:`` block of a job (empty when it has none)."""
    found = re.search(r"^    permissions:\n((?:      .*\n)+)", job, re.MULTILINE)
    return found.group(1).split() if found else []


def test_the_name_lists_it_second_and_says_what_it_does_and_when_to_run_it():
    """The Actions sidebar lists workflows by name, so a leading ``2.`` puts it after the changelog workflow."""
    name = re.search(r'^name:\s*"?(.+?)"?\s*$', TEXT, re.MULTILINE)
    assert name
    assert name.group(1).startswith("2. Release")
    assert "pypi" in name.group(1).lower()
    assert "release page" in name.group(1).lower()
    assert "changelog pull request is merged" in name.group(1).lower()


def test_the_file_name_and_the_environment_are_the_ones_registered_as_the_trusted_publisher_on_pypi():
    """PyPI accepts an upload only from this file name and this environment name; change both sides together."""
    assert WORKFLOW.name == "release.yml"
    assert re.search(r"^    environment:\n      name: pypi$", _job("pypi"), re.MULTILINE)


def test_it_starts_only_by_hand_and_has_the_four_jobs_in_order():
    """No push, pull request or schedule trigger; ``contents: read`` for the workflow; one input, the dry run."""
    triggers = re.search(r"^on:\n((?:[ \t]+.*\n|\n)+)", TEXT, re.MULTILINE)
    assert triggers
    assert re.findall(r"^  ([a-z_]+):", triggers.group(1), re.MULTILINE) == ["workflow_dispatch"]
    assert re.findall(r"^      ([a-z_]+):\n", triggers.group(1), re.MULTILINE) == ["dry_run"]
    assert "default: false" in triggers.group(1)  # the default is a real release
    permissions = re.search(r"^permissions:\n((?:  .*\n)+)", TEXT, re.MULTILINE)
    assert permissions
    assert permissions.group(1).strip() == "contents: read"
    jobs = re.findall(r"^  ([\w-]+):\n", TEXT[TEXT.index("\njobs:") :], re.MULTILINE)
    assert jobs == ["plan", "build", "pypi", "github-release"]
    assert "cancel-in-progress: false" in TEXT  # a release that has started is never cancelled by another run


def test_it_runs_only_on_the_default_branch_and_every_job_uses_the_commit_that_started_the_run():
    """The first step of the first job compares the whole ref in the shell; every checkout is of ``github.sha``."""
    first_step = _job("plan").split("steps:\n", 1)[1].split("- uses:")[0]
    assert 'if [ "$GITHUB_REF" != "refs/heads/$DEFAULT_BRANCH" ]; then' in first_step
    assert "exit 1" in first_step
    for name in ("plan", "build", "github-release"):
        assert "ref: ${{ github.sha }}" in _job(name), name
    assert TEXT.count("actions/checkout@") == 3
    assert TEXT.count("ref: ${{ github.sha }}") == 3


def test_no_checkout_keeps_the_token_of_the_run_and_the_old_token_note_is_gone():
    """The release job uses ``GH_TOKEN``, so no checkout stores the token; the old PyPI token is not mentioned."""
    steps = [step for step in re.split(r"(?m)^      - ", CODE) if step.startswith("uses: actions/checkout@")]
    assert len(steps) == TEXT.count("actions/checkout@") == 3
    for step in steps:  # each checkout drops it itself, so a line that is commented out in one of them is found
        assert re.search(r"^ {10}persist-credentials: false$", step, re.MULTILINE), step
    assert "UV_PUBLISH_TOKEN" not in TEXT
    assert "Still to do after the first successful publish" not in TEXT


def test_no_token_password_or_secret_is_used_and_nothing_runs_a_model():
    """Trusted publishing needs none, so an old token cannot be used by this workflow, even by mistake."""
    lowered = CODE.lower()
    assert "secrets." not in CODE
    for word in ("uv_publish_token", "pypi_token", "twine upload", "password", ".pypirc", "api-token", "ollama"):
        assert word not in lowered, word
    assert "uv publish" not in lowered
    assert "token" not in lowered.replace("gh_token", "").replace("github.token", "").replace("id-token", "")


def test_only_the_pypi_job_has_an_identity_token_and_only_the_last_job_can_write():
    """``id-token: write`` is what trusted publishing needs; ``contents: write`` is what the tag and page need."""
    assert _permissions(_job("plan")) == []
    assert _permissions(_job("build")) == []
    assert _permissions(_job("pypi")) == ["contents:", "read", "id-token:", "write"]
    assert _permissions(_job("github-release")) == ["contents:", "write"]
    assert CODE.count("id-token: write") == 1
    assert CODE.count("contents: write") == 1


def test_the_pypi_job_waits_for_the_build_uses_the_environment_and_the_action_of_pypi():
    """The environment is the one that the one-time setup names on PyPI, and a dry run never reaches it."""
    job = _job("pypi")
    assert "needs: [plan, build]" in job
    assert "if: ${{ !inputs.dry_run }}" in job
    assert re.search(r"environment:\n      name: pypi\n", job)
    assert "Environment name: pypi" in TEXT
    assert "Workflow name: release.yml      Environment name: pypi" in TEXT
    assert "uses: pypa/gh-action-pypi-publish@release/v1" in job
    assert "packages-dir: dist/" in job
    assert "name: dist-${{ needs.plan.outputs.version }}" in job  # the files that were built, not a new build
    assert "uv build" not in job
    assert "actions/checkout" not in job  # nothing from the repository is needed (or run) in the job with the token


def test_the_release_page_is_made_after_pypi_from_the_files_with_the_checked_commit_as_the_target():
    """A release page is never made for a package that PyPI did not accept, and an existing one is never overwritten."""
    job = _job("github-release")
    assert "needs: [plan, build, pypi]" in job
    assert "if: ${{ !inputs.dry_run }}" in job
    assert "GH_TOKEN: ${{ github.token }}" in job
    assert 'gh release view "$TAG"' in job
    assert 'gh release create "$TAG" dist/* --target "$GITHUB_SHA"' in job
    assert "--notes-file" in job
    assert "--title" in job
    assert "name: dist-${{ needs.plan.outputs.version }}" in job
    assert "--clobber" not in TEXT
    assert "gh release edit" not in TEXT
    assert "git push" not in TEXT


def test_the_build_job_checks_the_files_and_smoke_tests_the_wheel_away_from_the_checkout():
    """One sdist and one wheel of the version, ``twine check``, and an import from a clean environment."""
    job = _job("build")
    assert 'release_publish.py check-dist --version "$VERSION" --dist-dir dist' in job
    assert "uvx twine check --strict dist/*" in job
    assert 'cd "$RUNNER_TEMP"' in job  # not the checkout, where ds_utils would be imported from the source tree
    assert "uv run --no-project --isolated" in job
    assert "'site-packages' in ds_utils.__file__" in job
    assert "if-no-files-found: error" in job
    assert job.index("check-dist") < job.index("twine check") < job.index("Smoke test") < job.index("upload-artifact")


def test_the_tag_and_the_plan_are_checked_before_anything_is_built():
    """The plan job stops a repeated release (the tag exists) and a release that is not ready, then prints the plan."""
    plan = _job("plan")
    assert "release_publish.py plan" in plan
    assert 'git ls-remote --exit-code --tags "https://github.com/$GITHUB_REPOSITORY.git" "refs/tags/$TAG"' in plan
    assert plan.index("release_publish.py plan") < plan.index("ls-remote") < plan.index("Print the plan")
    assert "needs: plan" in _job("build")
    assert "GITHUB_STEP_SUMMARY" in plan


def test_inputs_and_outputs_reach_the_shell_only_through_environment_variables():
    """No ``${{ ... }}`` expression is written inside a ``run:`` script, so a title cannot inject a command."""
    blocks = _run_blocks()
    assert len(blocks) >= 8
    for block in blocks:
        assert "${{" not in block, block


def test_the_options_the_workflow_passes_exist_in_the_scripts_and_the_outputs_it_reads_are_written():
    """Every option of ``release_publish.py`` and ``release_files.py`` that the workflow uses is accepted."""
    parser = rp.build_parser()._subparsers._group_actions[0].choices  # noqa: SLF001
    for command in ("plan", "check-dist", "check-uploaded"):
        line = re.search(rf"release_publish\.py {command}((?:[^\n]*\\\n)*[^\n]*)", CODE)  # with its continuation lines
        assert line
        text = line.group(1)
        used = set(re.findall(r"(?<![\w-])(--[a-z][a-z-]*)", text))
        accepted = {option for action in parser[command]._actions for option in action.option_strings}  # noqa: SLF001
        assert used
        assert used <= accepted, (command, used - accepted)
    show = rf.build_parser()._subparsers._group_actions[0].choices["show"]  # noqa: SLF001
    fields = [action for action in show._actions if action.dest == "field"][0].choices  # noqa: SLF001
    for field in re.findall(r"release_files\.py show \"\$VERSION\" --field (\w+)", CODE):
        assert field in fields
    assert set(re.findall(r"steps\.plan\.outputs\.(\w+)", CODE)) == {"version", "tag", "name", "title"}
    written = {"version", "tag", "title", "date", "name"}  # what ``release_publish.py plan`` prints
    assert set(re.findall(r"steps\.plan\.outputs\.(\w+)", CODE)) <= written


def test_the_dry_run_stops_after_the_build_and_the_pypi_url_uses_the_name_and_version_of_the_plan():
    """A dry run is the first two jobs only; the environment URL points at the version page of the project."""
    assert "inputs.dry_run" in TEXT
    assert TEXT.count("if: ${{ !inputs.dry_run }}") == 2
    assert "url: https://pypi.org/project/${{ needs.plan.outputs.name }}/${{ needs.plan.outputs.version }}/" in TEXT


def test_the_release_page_gets_the_title_that_the_plan_showed_and_every_output_that_is_read_is_declared():
    """A title with a line break cannot reach ``gh release create``: the job takes the one-line title of the plan."""
    job = _job("github-release")
    assert "TITLE: ${{ needs.plan.outputs.title }}" in job
    assert '--title "$TITLE"' in job
    assert "--field title" not in CODE
    declared = _declared_outputs(_job("plan"))
    assert declared == {"version", "tag", "title", "name"}
    assert set(re.findall(r"needs\.plan\.outputs\.(\w+)", CODE)) <= declared


@needs_bash
@pytest.mark.parametrize(
    ("git_status", "exit_code", "text"),
    [(0, 1, "The tag exists"), (2, 0, "is free"), (128, 1, "could not be checked"), (1, 1, "could not be checked")],
)
def test_the_tag_check_goes_on_only_when_git_says_that_there_is_no_such_tag(git_status: int, exit_code: int, text: str):
    """``git ls-remote --exit-code`` ends with 2 for a missing tag and with 128 when GitHub cannot be asked."""
    script = _step_script("plan", "Check that the tag and the release do not exist yet")
    env = {"GIT_STATUS": str(git_status), "TAG": "v1.10.0", "GITHUB_REPOSITORY": "owner/repo"}
    code, out = _run_script(script, 'git() { return "$GIT_STATUS"; }', env)
    assert code == exit_code, out
    assert text in out


def test_the_build_job_compares_with_pypi_after_the_smoke_test_and_before_the_files_are_uploaded():
    """A run that is repeated may only skip files that PyPI holds with the same bytes; ``skip-existing`` stays."""
    job = _job("build")
    assert 'release_publish.py check-uploaded --dist-dir dist --pypi-json "$RUNNER_TEMP/pypi-release.json"' in job
    assert '"https://pypi.org/pypi/$NAME/$VERSION/json"' in job
    assert "NAME: ${{ needs.plan.outputs.name }}" in job
    assert job.index("Smoke test") < job.index("Compare with the files that PyPI") < job.index("upload-artifact")
    assert "skip-existing: true" in _job("pypi")


@needs_bash
@pytest.mark.parametrize(
    ("http", "check", "exit_code", "text"),
    [
        ("404", 0, 0, "PyPI holds no file of data-science-utils 1.10.0 yet"),
        ("200", 0, 0, ""),
        ("200", 2, 2, ""),
        ("500", 0, 1, "PyPI did not answer"),
        ("000", 0, 1, "PyPI did not answer"),
    ],
)
def test_the_comparison_goes_on_for_404_asks_the_script_for_200_and_stops_for_any_other_answer(
    tmp_path: Path, http: str, check: int, exit_code: int, text: str
):
    """The HTTP status of PyPI decides: 404 no file yet, 200 the script compares the digests, anything else stops."""
    script = _step_script("build", "Compare with the files that PyPI may already hold")
    stubs = 'curl() { printf "%s" "$HTTP"; }\npython3() { return "$CHECK"; }'
    env = {
        "HTTP": http,
        "CHECK": str(check),
        "NAME": "data-science-utils",
        "VERSION": "1.10.0",
        "RUNNER_TEMP": str(tmp_path),
    }
    code, out = _run_script(script, stubs, env)
    assert code == exit_code, out
    assert text in out
