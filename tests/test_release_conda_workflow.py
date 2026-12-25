"""Guards for ``.github/workflows/release-conda.yml``: the third workflow of the release chain.

The workflow cannot run in the tests (it needs a runner, conda and Anaconda.org), so these tests read its text and run
the shell scripts of its steps with stubs. They protect what matters most when packages are uploaded to a channel: it is
listed third, it starts only by hand and only from the default branch, the packages are built from the release tag with
the scripts of the default branch, the Anaconda token exists in one step of the one job that uploads (and is never
printed, never passed on a command line and never seen by a build), the files that are uploaded are the files that were
built and checked, user input never reaches a shell as text, every option it passes exists in the script, and the manual
deploy scripts that it replaces are gone.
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
WORKFLOW = REPO_ROOT / ".github" / "workflows" / "release-conda.yml"
sys.path.insert(0, str(REPO_ROOT / ".github" / "release"))
import conda_publish as cp  # noqa: E402

TEXT = WORKFLOW.read_text(encoding="utf-8")
# The same text without the comment lines: what the runner executes, which the guards below look at.
CODE = "\n".join(line for line in TEXT.splitlines() if not line.lstrip().startswith("#"))
BASH = shutil.which("bash")
# The step scripts are run with bash on Linux and macOS; on Windows the runner has no stable bash on the path.
needs_bash = pytest.mark.skipif(sys.platform == "win32" or BASH is None, reason="runs the step scripts with bash")
OLD_FILES = (
    "deploy-conda.sh",
    "deploy-conda.bat",
    "deploy-docker.sh",
    "deploy-docker.bat",
    "Dockerfile",
    ".dockerignore",
    "requirements-conda.txt",
    "data-science-utils/bld.bat",
)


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


def _step(job_name: str, step_name: str) -> str:
    """Return the text of one step of a job (from its ``- name:`` line to the next step)."""
    found = re.search(
        rf"^      - name: {re.escape(step_name)}\n(.*?)(?=^      - |\Z)", _job(job_name), re.DOTALL | re.MULTILINE
    )
    assert found, step_name
    return found.group(1)


def _step_script(job_name: str, step_name: str) -> str:
    """Return the shell script of one step of a job, without the indentation of the block."""
    found = re.search(r"        run: \|\n((?:          .*\n|\n)+)", _step(job_name, step_name))
    assert found, step_name
    return textwrap.dedent(found.group(1))


# The bash of macOS is 3.2 and has no ``mapfile`` or ``readarray``. Switching them off makes every bash behave like
# it for these two, so a step script that needs them fails here on Linux too and not only on the macOS runner.
BASH_3_2 = "enable -n mapfile readarray 2>/dev/null || true"


def _run_script(script: str, stubs: str, env: dict[str, str], cwd: Path) -> tuple[int, str]:
    """Run a step script with bash like the runner does (``-e -o pipefail``); ``stubs`` are shell functions."""
    result = subprocess.run(  # noqa: S603
        [BASH, "-e", "-o", "pipefail", "-c", f"{BASH_3_2}\n{stubs}\n{script}"],
        capture_output=True,
        text=True,
        env={**os.environ, **env},
        cwd=cwd,
        check=False,
        timeout=60,
    )
    return result.returncode, result.stdout + result.stderr


def _checkout_steps(code: str) -> list[str]:
    """Return the text of every ``actions/checkout`` step of the code (comment lines are not in it)."""
    return [step for step in re.split(r"(?m)^      - ", code) if step.startswith("uses: actions/checkout@")]


def _permissions(job: str) -> list[str]:
    """Return the words of the ``permissions:`` block of a job (empty when it has none)."""
    found = re.search(r"^    permissions:\n((?:      .*\n)+)", job, re.MULTILINE)
    return found.group(1).split() if found else []


def test_the_name_lists_it_third_and_says_what_it_does_and_when_to_run_it():
    """The Actions sidebar lists workflows by name, so a leading ``3.`` puts it after the PyPI workflow."""
    name = re.search(r'^name:\s*"?(.+?)"?\s*$', TEXT, re.MULTILINE)
    assert name
    assert name.group(1).startswith("3. Release")
    assert "conda" in name.group(1).lower()
    assert name.group(1) == (
        "3. Release - Publish the conda packages to Anaconda.org (run after the release page is created)"
    )
    assert "release page is created" in name.group(1).lower()
    assert WORKFLOW.name == "release-conda.yml"


def test_the_other_release_workflows_list_it_in_their_headers():
    """The headers of the first two workflows show the whole chain, with this one as the third and the posts fourth."""
    for name in ("release-notes.yml", "release.yml"):
        header = (REPO_ROOT / ".github" / "workflows" / name).read_text(encoding="utf-8").split("\nname:", 1)[0]
        assert "3. Release - Publish the conda packages to Anaconda.org" in header, name
        assert "release-conda.yml" in header, name
        assert "4. Release - Draft the LinkedIn and Facebook posts" in header, name
        assert "release-posts.yml" in header, name
        assert "later: the posts" not in header, name
        assert "(later: the conda packages" not in header, name


def test_it_starts_only_by_hand_and_has_the_four_jobs_in_order():
    """No push, pull request or schedule trigger; ``contents: read`` for the workflow; one input, the dry run."""
    triggers = re.search(r"^on:\n((?:[ \t]+.*\n|\n)+)", TEXT, re.MULTILINE)
    assert triggers
    assert re.findall(r"^  ([a-z_]+):", triggers.group(1), re.MULTILINE) == ["workflow_dispatch"]
    assert re.findall(r"^      ([a-z_]+):\n", triggers.group(1), re.MULTILINE) == ["dry_run"]
    assert "default: false" in triggers.group(1)  # the default is a real upload
    permissions = re.search(r"^permissions:\n((?:  .*\n)+)", TEXT, re.MULTILINE)
    assert permissions
    assert permissions.group(1).strip() == "contents: read"
    jobs = re.findall(r"^  ([\w-]+):\n", TEXT[TEXT.index("\njobs:") :], re.MULTILINE)
    assert jobs == ["plan", "build", "upload", "verify"]
    assert "group: release-conda" in TEXT
    assert "cancel-in-progress: false" in TEXT  # an upload that has started is never cancelled by another run


def test_it_runs_only_on_the_default_branch_and_the_scripts_are_the_ones_of_the_commit_that_started_the_run():
    """The first step of the first job compares the whole ref in the shell; the scripts are of ``github.sha``."""
    first_step = _job("plan").split("steps:\n", 1)[1].split("- uses:")[0]
    assert 'if [ "$GITHUB_REF" != "refs/heads/$DEFAULT_BRANCH" ]; then' in first_step
    assert "exit 1" in first_step
    for name in ("plan", "build", "verify"):
        assert "ref: ${{ github.sha }}" in _job(name), name
    assert TEXT.count("actions/checkout@") == 5
    assert TEXT.count("ref: ${{ github.sha }}") == 3


def test_the_packages_are_built_from_the_release_tag_and_the_build_uses_the_commit_that_the_plan_resolved():
    """The tag decides the source, so a default branch that moved on is not packaged under the version of the tag."""
    plan, build = _job("plan"), _job("build")
    assert "ref: refs/tags/${{ steps.version.outputs.tag }}" in plan
    assert "ref: ${{ needs.plan.outputs.commit }}" in build
    assert plan.count("path: release-source") == 1
    assert build.count("path: release-source") == 1
    assert "git -C release-source rev-parse HEAD" in plan
    assert "release-source/data-science-utils" in build
    assert "ref: refs/tags" not in build  # a tag that was moved after the plan is not followed


def test_no_checkout_keeps_the_token_of_the_run():
    """Every checkout step drops the credentials itself: a line that is commented out in one of them is found."""
    steps = _checkout_steps(CODE)
    assert len(steps) == TEXT.count("actions/checkout@") == 5
    for step in steps:
        assert re.search(r"^ {10}persist-credentials: false$", step, re.MULTILINE), step
        assert re.search(r"^ {10}fetch-depth: 1$", step, re.MULTILINE), step


def test_the_tag_is_checked_before_anything_is_built():
    """The plan job stops when the release was not made (workflow 2 creates the tag), then reads its source."""
    plan = _job("plan")
    assert 'git ls-remote --exit-code --tags "https://github.com/$GITHUB_REPOSITORY.git" "refs/tags/$TAG"' in plan
    assert plan.index("conda_publish.py version") < plan.index("ls-remote") < plan.index("refs/tags/${{")
    assert plan.index("ls-remote") < plan.index("gh release view") < plan.index("refs/tags/${{")
    assert plan.index("refs/tags/${{") < plan.index("conda_publish.py plan") < plan.index("Print the plan")
    assert "needs: plan" in _job("build")
    assert "GITHUB_STEP_SUMMARY" in plan


def test_the_anaconda_token_is_in_one_step_of_one_job_and_the_environment_is_the_one_that_holds_it():
    """``ANACONDA_API_TOKEN`` is read from the secret of the environment ``anaconda`` and nowhere else."""
    assert CODE.count("secrets.") == 1
    assert CODE.count("ANACONDA_API_TOKEN") == 2  # the name of the variable and the name of the secret
    step = _step("upload", "Upload the packages")
    assert "ANACONDA_API_TOKEN: ${{ secrets.ANACONDA_API_TOKEN }}" in step
    assert "ANACONDA_API_TOKEN" not in CODE[: CODE.index("\njobs:")]  # not in the environment of the workflow
    assert "ANACONDA_API_TOKEN" not in _job("upload").replace(step, "")  # not in the environment of the job either
    for job in ("plan", "build", "verify"):
        assert "secrets." not in _job(job), job
        assert not re.search(r"^    environment:", _job(job), re.MULTILINE), job
    assert re.search(r"environment:\n      name: anaconda\n", _job("upload"))
    assert CODE.count("environment:\n      name:") == 1


def test_the_build_job_does_not_use_a_shared_cache():
    """The build runs the checked-out release source, so it must not restore or save a shared cache.

    The workflow as a whole may not read or write the Actions cache either (``cache-mode: none``), and no
    job overrides that, so nothing that runs here can leave files in the cache of the default branch.
    """
    build = _job("build")
    assert "cache-environment: false" in build
    assert "cache-downloads: false" in build
    assert re.search(r"^cache-mode: none$", TEXT, re.MULTILINE)
    assert TEXT.count("cache-mode:") == 1


def test_the_token_is_never_printed_never_traced_and_never_on_a_command_line():
    """It reaches the Anaconda client only as the environment variable that the client reads."""
    lowered = CODE.lower()
    assert "set -x" not in CODE
    assert "set -o xtrace" not in lowered
    assert "bash -x" not in lowered
    assert re.search(r"echo[^\n]*ANACONDA_API_TOKEN", CODE) is None
    assert re.search(r"\$\{?ANACONDA_API_TOKEN", CODE) is None  # never expanded by the shell
    for word in (
        "--token",
        "anaconda login",
        "anaconda auth",
        "anaconda config",
        "password",
        "--verbose",
        " -v ",
        "-vv",
    ):
        assert word not in lowered.replace("--output-folder", ""), word.strip()
    assert "conda_publish.py" not in _job("upload")  # no script of the repository runs next to the token


def test_only_the_upload_job_has_the_environment_and_no_job_can_write_or_ask_for_an_identity_token():
    """Reading the repository is all that any job is allowed; the secret is the only power of the upload job."""
    assert _permissions(_job("plan")) == []
    assert _permissions(_job("build")) == []
    assert _permissions(_job("upload")) == ["contents:", "read"]
    assert _permissions(_job("verify")) == []
    assert "id-token" not in CODE
    assert "contents: write" not in CODE
    assert "pull-requests" not in CODE


def test_the_upload_job_waits_for_every_build_has_no_checkout_and_no_third_party_action():
    """The job with the token downloads the built files and installs one pinned package: no repository code runs."""
    job = _job("upload")
    assert "needs: [plan, build]" in job
    assert "if: ${{ !inputs.dry_run }}" in job
    assert "actions/checkout" not in job
    assert re.findall(r"uses: ([^@\s]+)@", job) == ["actions/download-artifact"]
    assert "pattern: conda-python-*" in job
    assert "merge-multiple: true" in job
    assert "anaconda-client==$ANACONDA_CLIENT_VERSION" in job
    assert "conda build" not in job
    assert "url: https://anaconda.org/${{ env.ANACONDA_USER }}/${{ needs.plan.outputs.package }}" in job


def test_the_upload_skips_what_the_channel_holds_and_goes_to_the_account_of_the_channel():
    """``--skip-existing`` makes a repeated run safe; ``--user`` makes a token of another account fail."""
    script = _step_script("upload", "Upload the packages")
    assert (
        '"$RUNNER_TEMP/anaconda-client/bin/anaconda" upload --user "$ANACONDA_USER" '
        '--skip-existing --no-progress "${files[@]}"' in script
    )
    assert "--force" not in CODE
    assert "anaconda remove" not in CODE
    assert re.search(r"^  ANACONDA_USER: [a-z0-9_-]+$", TEXT, re.MULTILINE)


def test_the_build_job_has_no_secret_uses_the_pinned_tools_and_converts_what_it_built():
    """conda-build and micromamba are pinned; the build is for one Python version and the conda-forge channel."""
    job = _job("build")
    assert (
        "strategy:\n      fail-fast: false\n      matrix:\n"
        "        python: ${{ fromJSON(needs.plan.outputs.python_versions) }}" in job
    )
    assert "needs: plan" in job
    assert "uses: mamba-org/setup-micromamba@v3" in job
    assert "micromamba-version: ${{ env.MICROMAMBA_VERSION }}" in job
    assert "create-args: conda-build==${{ env.CONDA_BUILD_VERSION }}" in job
    assert "- conda-forge" in job
    build = _step_script("build", "Build the package")
    assert 'conda build --python "$PYTHON" release-source/data-science-utils' in build
    assert "-c conda-forge --override-channels" in build
    assert "--package-format 1" in build  # the .tar.bz2 packages that the channel holds
    assert "--numpy" not in CODE  # the old scripts passed it; the recipe does not pin numpy to the build one
    convert = _step_script("build", "Convert the package to all platforms")
    assert 'conda convert -f --platform all "${built[0]}" -o outputdir/' in convert
    assert "$PACKAGE-$VERSION-py${PYTHON/./}_" in convert
    assert job.count("shell: bash -el {0}") == 2  # the two steps that need the activated environment
    assert (
        job.index("- name: Install conda-build")
        < job.index("- name: Build the package")
        < job.index("- name: Convert the package")
        < job.index("- name: Check the packages")
        < job.index("uses: actions/upload-artifact")
    )


def test_the_tools_are_pinned_to_exact_versions_in_one_place():
    """A tool that changes between two releases is a change that nobody reviewed."""
    pins = dict(re.findall(r'^  ([A-Z_]+_VERSION): "([^"]+)"$', TEXT, re.MULTILINE))
    assert set(pins) == {"CONDA_BUILD_VERSION", "MICROMAMBA_VERSION", "ANACONDA_CLIENT_VERSION"}
    assert re.fullmatch(r"\d+\.\d+\.\d+", pins["CONDA_BUILD_VERSION"])
    assert re.fullmatch(r"\d+\.\d+\.\d+", pins["ANACONDA_CLIENT_VERSION"])
    assert re.fullmatch(r"\d+\.\d+\.\d+-\d+", pins["MICROMAMBA_VERSION"])
    assert not re.search(r"(?<!ubuntu-)\blatest\b", CODE.lower())  # no floating version of a tool


def test_the_third_party_action_runs_only_in_the_build_job_that_has_no_secret():
    """The action that installs micromamba is the only action outside ``actions/``; it never sees the token."""
    assert re.findall(r"uses: ([^@\s]+)@", CODE).count("mamba-org/setup-micromamba") == 1
    others = {name for name in re.findall(r"uses: ([^@\s]+)@", CODE) if not name.startswith("actions/")}
    assert others == {"mamba-org/setup-micromamba"}
    assert "setup-micromamba" in _job("build")


def test_the_artifacts_keep_the_folder_of_each_platform_and_the_later_jobs_download_all_of_them():
    """The platform is the name of the folder, which is what the channel check and the listing read."""
    build = _job("build")
    assert "name: conda-python-${{ matrix.python }}" in build
    assert "path: outputdir/*/*.tar.bz2" in build
    assert "if-no-files-found: error" in build
    for job in ("upload", "verify"):
        assert "pattern: conda-python-*" in _job(job)
        assert "path: packages" in _job(job)


def test_the_build_checks_the_packages_with_the_script_before_the_artifact_is_made():
    """The script reads the packages, so the summary lists what the approval of the upload is given on."""
    job = _job("build")
    script = _step_script("build", "Check the packages")
    assert "conda_publish.py check-packages" in script
    assert '--packages-dir outputdir --package "$PACKAGE" --version "$VERSION" --python "$PYTHON"' in " ".join(
        script.replace("\\\n", " ").split()
    )
    assert "GITHUB_STEP_SUMMARY" in script
    assert job.index("Check the packages") < job.index("upload-artifact")


def test_a_dry_run_stops_after_the_build_and_the_channel_check_waits_for_the_upload():
    """A dry run is the first two jobs only; the last two are skipped by their ``if``."""
    assert "inputs.dry_run" in TEXT
    assert TEXT.count("if: ${{ !inputs.dry_run }}") == 2
    assert "if:" not in _job("plan").replace("- name: ", "")
    assert "if: ${{ !inputs.dry_run }}" in _job("verify")
    assert "needs: [plan, build, upload]" in _job("verify")


def test_the_channel_check_uses_the_public_repodata_and_no_token():
    """It asks ``conda.anaconda.org`` for the repodata of each platform folder that was uploaded."""
    job = _job("verify")
    assert '"https://conda.anaconda.org/$ANACONDA_USER/$platform/repodata.json"' in job
    assert "conda_publish.py check-channel" in job
    assert "--packages-dir packages" in job
    assert '--repodata-dir "$repodata"' in job
    assert '--python-versions "$PYTHON_VERSIONS"' in job
    assert "PYTHON_VERSIONS: ${{ needs.plan.outputs.python_versions }}" in job
    assert "ANACONDA_API_TOKEN" not in job
    assert "for attempt in 1 2 3 4 5 6 7 8 9 10; do" in job


def test_no_step_script_needs_a_newer_bash_than_the_one_of_macos():
    """The scripts run on Ubuntu, but the tests run them on the machine of the developer and on the macOS runner."""
    for block in _run_blocks():
        code = "\n".join(line for line in block.splitlines() if not line.lstrip().startswith("#"))
        assert not re.search(r"\b(mapfile|readarray|coproc)\b", code), block
        assert not re.search(r"declare\s+-[a-zA-Z]*A|\$\{[A-Za-z_]+(\^\^|,,)|&>>|\|&", code), block


def test_inputs_and_outputs_reach_the_shell_only_through_environment_variables():
    """No ``${{ ... }}`` expression is written inside a ``run:`` script, so a value cannot inject a command."""
    blocks = _run_blocks()
    assert len(blocks) >= 9
    for block in blocks:
        assert "${{" not in block, block


def test_the_options_the_workflow_passes_exist_in_the_script_and_the_outputs_it_reads_are_written():
    """Every option of ``conda_publish.py`` that the workflow uses is accepted, and every output that is read is set."""
    parser = cp.build_parser()._subparsers._group_actions[0].choices  # noqa: SLF001
    for command in ("version", "plan", "check-packages", "check-channel"):
        line = re.search(rf"conda_publish\.py {command}((?:[^\n]*\\\n)*[^\n]*)", CODE)  # with its continuation lines
        assert line, command
        used = set(re.findall(r"(?<![\w-])(--[a-z][a-z-]*)", line.group(1)))
        accepted = {option for action in parser[command]._actions for option in action.option_strings}  # noqa: SLF001
        assert used, command
        assert used <= accepted, (command, used - accepted)
    assert set(re.findall(r"steps\.version\.outputs\.(\w+)", CODE)) <= {"version", "tag"}
    assert set(re.findall(r"steps\.plan\.outputs\.(\w+)", CODE)) <= {"package", "python_versions"}
    assert set(re.findall(r"steps\.commit\.outputs\.(\w+)", CODE)) == {"commit"}
    declared = _declared_outputs(_job("plan"))
    assert declared == {"version", "tag", "commit", "package", "python_versions"}
    assert set(re.findall(r"needs\.plan\.outputs\.(\w+)", CODE)) <= declared


def test_the_manual_deploy_files_that_this_workflow_replaces_are_gone_and_pypirc_stays_ignored():
    """The conda deploy scripts, their container, the pins that only they read and the unused ``bld.bat``."""
    for name in OLD_FILES:
        assert not (REPO_ROOT / name).exists(), name
    assert ".pypirc" in (REPO_ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()


@needs_bash
@pytest.mark.parametrize(
    ("git_status", "exit_code", "text"),
    [
        (0, 0, "exists"),
        (2, 1, "The release was not made"),
        (128, 1, "could not be checked"),
        (1, 1, "could not be checked"),
    ],
)
def test_the_tag_check_goes_on_only_when_git_says_that_the_tag_is_there(
    tmp_path: Path, git_status: int, exit_code: int, text: str
):
    """``git ls-remote --exit-code`` ends with 2 for a missing tag and with 128 when GitHub cannot be asked."""
    script = _step_script("plan", "Check that the release was made")
    env = {"GIT_STATUS": str(git_status), "TAG": "v1.10.0", "GITHUB_REPOSITORY": "owner/repo"}
    code, out = _run_script(script, 'git() { return "$GIT_STATUS"; }', env, tmp_path)
    assert code == exit_code, out
    assert text in out


@needs_bash
@pytest.mark.parametrize(
    ("gh_status", "draft", "exit_code", "text"),
    [
        (0, "false", 0, "is published"),
        (0, "true", 1, "is a draft"),
        (0, "", 1, "is a draft"),
        (1, "", 1, "could not be read"),
        (4, "", 1, "could not be read"),
    ],
)
def test_the_release_page_must_be_published_and_a_tag_alone_is_not_enough(
    tmp_path: Path, gh_status: int, draft: str, exit_code: int, text: str
):
    """``gh release view`` fails for a tag without a page; a draft, or an answer that is not ``false``, is refused."""
    script = _step_script("plan", "Check that the release page is published")
    stubs = (
        'gh() { echo "gh $*" >> "$LOG"; if [ "$GH_STATUS" -ne 0 ]; then return "$GH_STATUS"; fi; echo "$GH_DRAFT"; }'
    )
    env = {
        "GH_STATUS": str(gh_status),
        "GH_DRAFT": draft,
        "TAG": "v1.10.0",
        "GITHUB_REPOSITORY": "owner/repo",
        "LOG": str(tmp_path / "log.txt"),
    }
    code, out = _run_script(script, stubs, env, tmp_path)
    assert code == exit_code, out
    assert text in out
    assert (tmp_path / "log.txt").read_text(encoding="utf-8").strip() == (
        "gh release view v1.10.0 --repo owner/repo --json isDraft --jq .isDraft"
    )


def test_the_release_page_check_has_the_token_of_the_run_and_nothing_more():
    """The read-only token of the workflow is enough to read a published release; no other secret is involved."""
    step = _step("plan", "Check that the release page is published")
    assert "GH_TOKEN: ${{ github.token }}" in step
    assert "secrets." not in step
    assert _permissions(_job("plan")) == []


@needs_bash
@pytest.mark.parametrize(
    ("git_status", "printed", "exit_code"),
    [
        (0, "31fb807b5496addd9d979d74711de2e679e06892", 0),
        (128, "", 128),
        (0, "", 1),
        (0, "fatal: not a git repository", 1),
        (0, "HEAD", 1),
    ],
)
def test_the_commit_of_the_tag_is_written_only_when_git_resolved_it(
    tmp_path: Path, git_status: int, printed: str, exit_code: int
):
    """A failed ``git rev-parse`` must stop the step: a ``commit=`` with nothing makes the build use another commit."""
    output = tmp_path / "github_output.txt"
    stubs = 'git() { echo "git $*" >> "$LOG"; [ -n "$GIT_OUT" ] && echo "$GIT_OUT"; return "$GIT_STATUS"; }'
    env = {
        "GIT_STATUS": str(git_status),
        "GIT_OUT": printed,
        "GITHUB_OUTPUT": str(output),
        "LOG": str(tmp_path / "log.txt"),
    }
    code, out = _run_script(_step_script("plan", "Resolve the commit of the tag"), stubs, env, tmp_path)
    assert (code == 0) == (exit_code == 0), out
    written = output.read_text(encoding="utf-8") if output.exists() else ""
    if exit_code == 0:
        assert written == f"commit={printed}\n"
    else:
        assert "commit=" not in written
        if git_status == 0:  # git answered, but not with a commit: the step says so
            assert "The commit of the tag is not known" in out
    assert (tmp_path / "log.txt").read_text(encoding="utf-8").strip() == "git -C release-source rev-parse HEAD"


@needs_bash
def test_the_convert_step_converts_the_one_package_that_was_built(tmp_path: Path):
    """``conda convert`` gets the linux-64 package of the version and the Python version."""
    folder = tmp_path / "outputdir" / "linux-64"
    folder.mkdir(parents=True)
    (folder / "data-science-utils-1.10.0-py314_0.tar.bz2").write_bytes(b"x")
    (folder / "data-science-utils-1.10.0-py313_0.tar.bz2").write_bytes(b"x")
    script = _step_script("build", "Convert the package to all platforms")
    env = {"PACKAGE": "data-science-utils", "VERSION": "1.10.0", "PYTHON": "3.14"}
    code, out = _run_script(script, 'conda() { echo "conda $*"; }', env, tmp_path)
    assert code == 0, out
    assert (
        out.strip()
        == "conda convert -f --platform all outputdir/linux-64/data-science-utils-1.10.0-py314_0.tar.bz2 -o outputdir/"
    )


@needs_bash
@pytest.mark.parametrize(
    "files", [[], ["data-science-utils-1.10.0-py314_0.tar.bz2", "data-science-utils-1.10.0-py314_1.tar.bz2"]]
)
def test_the_convert_step_stops_when_there_is_not_exactly_one_package_to_convert(tmp_path: Path, files: list[str]):
    """No package means the build did not run; two means that the build folder is not clean."""
    folder = tmp_path / "outputdir" / "linux-64"
    folder.mkdir(parents=True)
    for name in files:
        (folder / name).write_bytes(b"x")
    script = _step_script("build", "Convert the package to all platforms")
    env = {"PACKAGE": "data-science-utils", "VERSION": "1.10.0", "PYTHON": "3.14"}
    code, out = _run_script(script, 'conda() { echo "conda $*"; }', env, tmp_path)
    assert code == 1, out
    assert "The package was not built" in out
    assert "conda convert" not in out


def _fake_anaconda(tmp_path: Path) -> dict[str, str]:
    """Put a fake ``anaconda`` client where the step expects it; it records its arguments and the token."""
    binary = tmp_path / "runner" / "anaconda-client" / "bin"
    binary.mkdir(parents=True)
    client = binary / "anaconda"
    client.write_text(
        '#!/bin/bash\nprintf "%s\\n" "$@" > "$RECORD"\n[ -n "$ANACONDA_API_TOKEN" ] && echo "token-set" >> "$RECORD"\n',
        encoding="utf-8",
    )
    client.chmod(0o755)
    return {
        "RUNNER_TEMP": str(tmp_path / "runner"),
        "ANACONDA_USER": "idanmorad",
        "ANACONDA_API_TOKEN": "a-token-that-must-not-be-printed",
        "RECORD": str(tmp_path / "record.txt"),
    }


@needs_bash
def test_the_upload_step_passes_every_package_in_order_with_the_user_and_the_token_only_in_the_environment(
    tmp_path: Path,
):
    """One call with all the files, sorted; the token is in the environment of the client and in no output."""
    for platform in ("win-64", "linux-64"):
        (tmp_path / "packages" / platform).mkdir(parents=True)
        (tmp_path / "packages" / platform / "data-science-utils-1.10.0-py314_0.tar.bz2").write_bytes(b"x")
    env = _fake_anaconda(tmp_path)
    code, out = _run_script(_step_script("upload", "Upload the packages"), "", env, tmp_path)
    assert code == 0, out
    assert (tmp_path / "record.txt").read_text(encoding="utf-8").splitlines() == [
        "upload",
        "--user",
        "idanmorad",
        "--skip-existing",
        "--no-progress",
        "packages/linux-64/data-science-utils-1.10.0-py314_0.tar.bz2",
        "packages/win-64/data-science-utils-1.10.0-py314_0.tar.bz2",
        "token-set",
    ]
    assert "Uploading 2 packages to https://anaconda.org/idanmorad" in out
    assert "a-token-that-must-not-be-printed" not in out


@needs_bash
def test_the_upload_step_stops_when_the_artifacts_hold_no_package(tmp_path: Path):
    """An artifact that was not downloaded must not pass as an upload of nothing, and the client is not started."""
    (tmp_path / "packages").mkdir()
    env = _fake_anaconda(tmp_path)
    code, out = _run_script(_step_script("upload", "Upload the packages"), "", env, tmp_path)
    assert code == 1, out
    assert "Nothing to upload" in out
    assert not (tmp_path / "record.txt").exists()
    assert "a-token-that-must-not-be-printed" not in out


PLANNED_ENV = {
    "PACKAGE": "data-science-utils",
    "VERSION": "1.10.0",
    "PYTHON_VERSIONS": '["3.13","3.14"]',
}


def _write_builds(tmp_path: Path, pythons: tuple[str, ...]) -> None:
    for python in pythons:
        for platform in ("linux-64", "win-64"):
            folder = tmp_path / "packages" / platform
            folder.mkdir(parents=True, exist_ok=True)
            (folder / f"data-science-utils-1.10.0-py{python.replace('.', '')}_0.tar.bz2").write_bytes(b"x")


@needs_bash
def test_the_upload_job_checks_that_every_planned_build_was_downloaded(tmp_path: Path):
    """Every Python version of the plan has a package for the version, so a full download goes on."""
    _write_builds(tmp_path, ("3.13", "3.14"))
    code, out = _run_script(
        _step_script("upload", "Check that every planned build was downloaded"), "", PLANNED_ENV, tmp_path
    )
    assert code == 0, out
    assert "Every planned build is here: 3.13 3.14" in out


@needs_bash
@pytest.mark.parametrize("missing", ["3.13", "3.14"])
def test_the_upload_job_stops_when_the_artifact_of_a_planned_build_is_gone(tmp_path: Path, missing: str):
    """The pattern of the download does not need any artifact, so the files that are left must not decide."""
    _write_builds(tmp_path, tuple({"3.13", "3.14"} - {missing}))
    code, out = _run_script(
        _step_script("upload", "Check that every planned build was downloaded"), "", PLANNED_ENV, tmp_path
    )
    assert code == 1, out
    assert f"for Python {missing} was downloaded" in out
    assert "Every planned build is here" not in out


@needs_bash
@pytest.mark.parametrize("versions", ["", "[]", "[ ]"])
def test_the_upload_job_stops_when_the_plan_names_no_python_version(tmp_path: Path, versions: str):
    """An empty plan must not pass as a plan that is complete."""
    _write_builds(tmp_path, ("3.14",))
    env = {**PLANNED_ENV, "PYTHON_VERSIONS": versions}
    code, out = _run_script(_step_script("upload", "Check that every planned build was downloaded"), "", env, tmp_path)
    assert code == 1, out
    assert "The plan names no Python version" in out


def test_the_check_of_the_planned_builds_runs_before_the_client_is_installed_and_without_the_token():
    """It is a step of its own, in front of the step that holds the token, and it runs no script of the repository."""
    job = _job("upload")
    step = _step("upload", "Check that every planned build was downloaded")
    assert "ANACONDA_API_TOKEN" not in step
    assert "conda_publish.py" not in step
    assert job.index("uses: actions/download-artifact") < job.index("Check that every planned build was downloaded")
    assert job.index("Check that every planned build was downloaded") < job.index("- name: Install the Anaconda client")
    assert "PYTHON_VERSIONS: ${{ needs.plan.outputs.python_versions }}" in step


@needs_bash
def test_the_upload_step_stops_when_listing_the_packages_fails_after_it_printed_some(tmp_path: Path):
    """A ``find`` that dies half way leaves a partial list, which must not be uploaded."""
    _write_builds(tmp_path, ("3.14",))
    env = _fake_anaconda(tmp_path)
    stubs = "find() { echo packages/linux-64/data-science-utils-1.10.0-py314_0.tar.bz2; return 1; }"
    code, out = _run_script(_step_script("upload", "Upload the packages"), stubs, env, tmp_path)
    assert code != 0, out
    assert not (tmp_path / "record.txt").exists()
    assert "Uploading" not in out


# The stubs advance the clock of the shell (SECONDS) like the real commands do: a pause by its length and a download by
# CURL_COST seconds, and they note the time at which each of them starts (TIME_LOG), so that the tests can see how long
# a check that is slow takes without waiting for it.
VERIFY_STUBS = """\
sleep() { echo "sleep $1" >> "$LOG"; echo "sleep $SECONDS" >> "${TIME_LOG:-/dev/null}"; SECONDS=$((SECONDS + $1)); }
curl() {
  local out=""
  echo "curl $*" >> "$CURL_LOG"
  echo "curl $SECONDS" >> "${TIME_LOG:-/dev/null}"
  SECONDS=$((SECONDS + ${CURL_COST:-0}))
  while [ $# -gt 0 ]; do
    if [ "$1" = "--output" ]; then out="$2"; fi
    shift
  done
  if [ "$CURL_FAILS" = 1 ]; then return 22; fi
  echo '{}' > "$out"
}
python3() {
  echo "python3 $*" >> "$PY_LOG"
  local n; n="$(cat "$COUNT" 2>/dev/null || echo 0)"; n=$((n + 1)); echo "$n" > "$COUNT"
  [ "$n" -ge "$SUCCEEDS_AT" ]
}
"""


def _verify_env(tmp_path: Path, platforms: tuple[str, ...] = ("linux-64", "win-64"), **values: str) -> dict[str, str]:
    for platform in platforms:
        (tmp_path / "packages" / platform).mkdir(parents=True)
    return {
        "RUNNER_TEMP": str(tmp_path / "runner"),
        "ANACONDA_USER": "idanmorad",
        "LOG": str(tmp_path / "log.txt"),
        "COUNT": str(tmp_path / "count.txt"),
        "CURL_LOG": str(tmp_path / "curl.txt"),
        "PY_LOG": str(tmp_path / "py.txt"),
        "PYTHON_VERSIONS": '["3.14"]',
        "CURL_FAILS": "0",
        "SUCCEEDS_AT": "1",
        **values,
    }


@needs_bash
@pytest.mark.parametrize(("succeeds_at", "sleeps"), [(1, 0), (3, 2)])
def test_the_channel_check_asks_again_until_the_script_is_satisfied(tmp_path: Path, succeeds_at: int, sleeps: int):
    """The channel catches up some time after an upload: two failed attempts and a third that works are fine."""
    env = _verify_env(tmp_path, SUCCEEDS_AT=str(succeeds_at))
    (tmp_path / "runner").mkdir()
    code, out = _run_script(
        _step_script("verify", "Check that the channel lists every uploaded file"), VERIFY_STUBS, env, tmp_path
    )
    assert code == 0, out
    log = (tmp_path / "log.txt").read_text(encoding="utf-8").splitlines() if (tmp_path / "log.txt").exists() else []
    assert log == ["sleep 30"] * sleeps
    assert (tmp_path / "runner" / "repodata" / "linux-64.json").is_file()
    assert (tmp_path / "runner" / "repodata" / "win-64.json").is_file()
    last = (tmp_path / "py.txt").read_text(encoding="utf-8").splitlines()[-1]
    assert last.endswith(
        "check-channel --packages-dir packages --repodata-dir "
        + str(tmp_path / "runner" / "repodata")
        + ' --python-versions ["3.14"]'
    )


@needs_bash
def test_every_download_of_the_channel_check_has_a_deadline_and_a_failed_one_ends_the_attempt(tmp_path: Path):
    """A stalling server must not use up the job: bounded transfers, and no more fetches after a failed one."""
    env = _verify_env(tmp_path, SUCCEEDS_AT="99", CURL_FAILS="1")
    (tmp_path / "runner").mkdir()
    code, _ = _run_script(
        _step_script("verify", "Check that the channel lists every uploaded file"), VERIFY_STUBS, env, tmp_path
    )
    assert code == 1
    calls = (tmp_path / "curl.txt").read_text(encoding="utf-8").splitlines()
    assert len(calls) == 10  # one failed fetch for each of the ten attempts, not one for each platform folder
    for call in calls:
        assert "--connect-timeout 10 --max-time 30 " in call
        assert "--retry" not in call  # the attempts of the loop are the retry; curl on its own would add to the time
    assert not (tmp_path / "py.txt").exists()  # the script is not run on repodata that was not fetched


def _times(path: Path, kind: str) -> list[int]:
    """Return the second at which each ``kind`` ("curl" or "sleep") of the verify step started."""
    lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    return [int(line.split()[1]) for line in lines if line.startswith(f"{kind} ")]


@needs_bash
@pytest.mark.parametrize("cost", [0, 15, 29])
def test_the_channel_check_stops_when_the_downloads_are_slow_and_ends_with_its_own_message(tmp_path: Path, cost: int):
    """Slow downloads that succeed, one after the other, must not run into the 20 minutes of the job (CodeRabbit)."""
    platforms = tuple(f"platform-{number}" for number in range(13))
    env = _verify_env(
        tmp_path, platforms, SUCCEEDS_AT="9999", CURL_COST=str(cost), TIME_LOG=str(tmp_path / "times.txt")
    )
    (tmp_path / "runner").mkdir()
    code, out = _run_script(
        _step_script("verify", "Check that the channel lists every uploaded file"), VERIFY_STUBS, env, tmp_path
    )
    assert code == 1, out
    assert "does not list every uploaded package. Run this workflow again" in out
    starts = _times(tmp_path / "times.txt", "curl") + _times(tmp_path / "times.txt", "sleep")
    # nothing starts after the budget of 12 minutes, so the end is at most that plus one download and one pause:
    # 720 + 30 + 30 seconds, far below the 20 minutes of the job
    assert max(starts) < 720
    assert max(starts) + 30 <= 720 + 30
    if cost >= 15:  # the attempts did not all fit: the check gave up before attempt 10
        assert "Attempt 10 of 10" not in out
        assert len(_times(tmp_path / "times.txt", "sleep")) < 10


def test_the_budget_of_the_channel_check_leaves_time_in_the_job_for_the_last_download_the_pause_and_the_message():
    """The budget plus one download (30 s) and one pause (30 s) must stay well below the timeout of the job."""
    job = _job("verify")
    budget = int(re.search(r"deadline=\$\(\(SECONDS \+ (\d+)\)\)", job).group(1))
    minutes = int(re.search(r"timeout-minutes: (\d+)", job).group(1))
    assert budget + 30 + 30 + 5 * 60 <= minutes * 60  # at least five minutes for the checkout, the download and the end
    assert "--max-time 30" in job
    assert "sleep 30" in job


@needs_bash
@pytest.mark.parametrize("variant", ["script", "download"])
def test_the_channel_check_fails_after_ten_attempts_when_the_channel_never_lists_the_files(
    tmp_path: Path, variant: str
):
    """A script that is never satisfied, or a download that never works, ends in an error that says how to go on."""
    env = _verify_env(tmp_path, SUCCEEDS_AT="99", CURL_FAILS="1" if variant == "download" else "0")
    (tmp_path / "runner").mkdir()
    code, out = _run_script(
        _step_script("verify", "Check that the channel lists every uploaded file"), VERIFY_STUBS, env, tmp_path
    )
    assert code == 1, out
    assert (tmp_path / "log.txt").read_text(encoding="utf-8").splitlines() == ["sleep 30"] * 10
    assert "does not list every uploaded package. Run this workflow again" in out
    assert "Attempt 10 of 10" in out
