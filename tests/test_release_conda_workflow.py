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


def _run_script(script: str, stubs: str, env: dict[str, str], cwd: Path) -> tuple[int, str]:
    """Run a step script with bash like the runner does (``-e -o pipefail``); ``stubs`` are shell functions."""
    result = subprocess.run(  # noqa: S603
        [BASH, "-e", "-o", "pipefail", "-c", f"{stubs}\n{script}"],
        capture_output=True,
        text=True,
        env={**os.environ, **env},
        cwd=cwd,
        check=False,
        timeout=60,
    )
    return result.returncode, result.stdout + result.stderr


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
    assert "anaconda.org" in name.group(1).lower()
    assert "release page is created" in name.group(1).lower()
    assert WORKFLOW.name == "release-conda.yml"


def test_the_other_release_workflows_list_it_in_their_headers():
    """The headers of the first two workflows show the whole chain, with this one as the third."""
    for name in ("release-notes.yml", "release.yml"):
        header = (REPO_ROOT / ".github" / "workflows" / name).read_text(encoding="utf-8").split("\nname:", 1)[0]
        assert "3. Release - Publish the conda packages to Anaconda.org" in header, name
        assert "release-conda.yml" in header, name
        assert "(later: the posts)" in header, name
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
    """Every checkout drops the credentials: nothing in this workflow runs git against GitHub except ls-remote."""
    assert TEXT.count("persist-credentials: false") == TEXT.count("actions/checkout@")
    assert TEXT.count("fetch-depth: 1") == TEXT.count("actions/checkout@")


def test_the_tag_is_checked_before_anything_is_built():
    """The plan job stops when the release was not made (workflow 2 creates the tag), then reads its source."""
    plan = _job("plan")
    assert 'git ls-remote --exit-code --tags "https://github.com/$GITHUB_REPOSITORY.git" "refs/tags/$TAG"' in plan
    assert plan.index("conda_publish.py version") < plan.index("ls-remote") < plan.index("refs/tags/${{")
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
        assert "environment:" not in _job(job), job
    assert re.search(r"environment:\n      name: anaconda\n", _job("upload"))
    assert CODE.count("environment:\n      name:") == 1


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
    assert "ANACONDA_API_TOKEN" not in job
    assert "for attempt in 1 2 3 4 5 6 7 8 9 10; do" in job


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


VERIFY_STUBS = """\
sleep() { echo "sleep $1" >> "$LOG"; }
curl() {
  local out=""
  while [ $# -gt 0 ]; do
    if [ "$1" = "--output" ]; then out="$2"; fi
    shift
  done
  if [ "$CURL_FAILS" = 1 ]; then return 22; fi
  echo '{}' > "$out"
}
python3() {
  local n; n="$(cat "$COUNT" 2>/dev/null || echo 0)"; n=$((n + 1)); echo "$n" > "$COUNT"
  [ "$n" -ge "$SUCCEEDS_AT" ]
}
"""


def _verify_env(tmp_path: Path, **values: str) -> dict[str, str]:
    (tmp_path / "packages" / "linux-64").mkdir(parents=True)
    (tmp_path / "packages" / "win-64").mkdir(parents=True)
    return {
        "RUNNER_TEMP": str(tmp_path / "runner"),
        "ANACONDA_USER": "idanmorad",
        "LOG": str(tmp_path / "log.txt"),
        "COUNT": str(tmp_path / "count.txt"),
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
