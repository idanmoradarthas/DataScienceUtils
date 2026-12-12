"""Tests for ``.github/release/release_publish.py``: the checks before anything is published.

A file that PyPI has accepted can never be uploaded again under the same name, so the second release workflow checks
from files only, before the first upload: the version is a final one, the merged changelog pull request left the section
and the record of exactly that version, the date and the tag agree, and the folder of the built files holds one source
archive and one wheel of that version and nothing else.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / ".github" / "release"))
import notes_checks as nc  # noqa: E402
import release_files as rf  # noqa: E402
import release_publish as rp  # noqa: E402

NOTES = {
    "release_title": "Error Analysis, REC Curves and Submodule Imports",
    "breaking_changes": [{"title": "Python Version Support", "text": "Python 3.10 is dropped."}],
    "added": [{"title": "Error Analysis", "text": "Added `generate_error_analysis_report`."}],
    "changed": [],
    "fixed": [],
}
SECTION = nc.render_changelog(NOTES, "1.10.0", "2026-12-05")
OLD = "# Change Log\nAll notable changes are here.\n\n## [1.9.0] - 2025-10-08\n\n### Added\n\n- **Old**: Old text.\n"
RECORD = {
    "version": "1.10.0",
    "tag": "v1.10.0",
    "date": "2026-12-05",
    "title": NOTES["release_title"],
    "previous_tag": "1.9.0",
    "model": "some-model",
}


def _repo(tmp_path: Path, *, version: str = "1.10.0", record: dict | None = None, section: str | None = SECTION):
    """Write the three files of a repository after the changelog pull request was merged; return their paths."""
    pyproject = tmp_path / "pyproject.toml"
    pyproject.write_text(f'[project]\nname = "data_science_utils"\nversion = "{version}"\n', encoding="utf-8")
    changelog = tmp_path / "CHANGELOG.md"
    changelog.write_text(rf.insert_section(OLD, section, "1.10.0") if section else OLD, encoding="utf-8")
    records = tmp_path / "notes"
    if record is not None:
        rf.write_record(records, record)
    return pyproject, changelog, records


def _plan(tmp_path: Path, **kwargs):
    pyproject, changelog, records = _repo(tmp_path, **kwargs)
    return rp.make_plan(pyproject, changelog, records)


def test_a_merged_release_gives_the_version_the_tag_the_title_and_the_text_of_the_page(tmp_path: Path):
    """The page text is the section without its heading line, word for word, and the tag is ``v`` plus the version."""
    plan = _plan(tmp_path, record=RECORD)
    assert (plan.version, plan.tag, plan.date, plan.name) == ("1.10.0", "v1.10.0", "2026-12-05", "data_science_utils")
    assert plan.title == NOTES["release_title"]
    assert plan.body == rf.release_body(SECTION)
    assert plan.body.startswith("### Breaking Changes\n")


def test_the_real_1_10_0_files_of_the_repository_make_a_plan(tmp_path: Path):
    """The files that the first live run produced (the merged changelog pull request) are a valid release."""
    pyproject = tmp_path / "pyproject.toml"
    pyproject.write_text('[project]\nname = "data_science_utils"\nversion = "1.10.0"\n', encoding="utf-8")
    plan = rp.make_plan(pyproject, REPO_ROOT / rf.DEFAULT_CHANGELOG, REPO_ROOT / rf.DEFAULT_RECORDS)
    assert plan.tag == "v1.10.0"
    assert plan.title == "Error Analysis, REC Curves, Cluster Plots and Submodule Imports"
    assert "### Breaking Changes" in plan.body
    assert plan.body == rf.release_body(rf.extract_section((REPO_ROOT / "CHANGELOG.md").read_text("utf-8"), "1.10.0"))


@pytest.mark.parametrize("version", ["1.11.0rc1", "1.11.0.dev3", "1.11", "v1.10.0"])
def test_only_a_final_version_is_released(tmp_path: Path, version: str):
    """A release candidate or a development version is never published by this workflow."""
    with pytest.raises(rf.ReleaseFilesError, match="final version"):
        _plan(tmp_path, version=version, record=RECORD)


def test_a_version_without_a_record_is_refused_and_says_what_is_missing(tmp_path: Path):
    """No record: the changelog pull request was not merged (or is for another version)."""
    with pytest.raises(rf.ReleaseFilesError, match="there is no record of the release 1.10.0"):
        _plan(tmp_path, record=None)


def test_a_version_without_a_section_in_the_changelog_is_refused(tmp_path: Path):
    """The record is there but the section of the version is not in ``CHANGELOG.md``."""
    with pytest.raises(rf.ReleaseFilesError, match="has no section for 1.10.0"):
        _plan(tmp_path, record=RECORD, section=None)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"tag": "1.10.0"}, "the tag v1.10.0"),
        ({"title": "  "}, "the release title is empty"),
        ({"title": "Error Analysis " * 12}, "characters long"),
        ({"date": "2026-12-06"}, "make them the same"),
    ],
)
def test_a_record_that_does_not_fit_the_section_or_the_version_is_refused(tmp_path: Path, change: dict, message: str):
    """The tag, the title and the date are what the release page shows, so they must be right before an upload."""
    with pytest.raises(rf.ReleaseFilesError, match=message):
        _plan(tmp_path, record={**RECORD, **change})


def test_a_record_file_that_holds_another_version_is_refused(tmp_path: Path):
    """The file is named after the version it is for; what is inside must say the same."""
    pyproject, changelog, records = _repo(tmp_path)
    records.mkdir()
    (records / "1.10.0.json").write_text(json.dumps({**RECORD, "version": "1.9.0"}), encoding="utf-8")
    with pytest.raises(rf.ReleaseFilesError, match="the tag v1.10.0"):
        rp.make_plan(pyproject, changelog, records)


def test_a_section_without_entries_is_refused(tmp_path: Path):
    """A heading alone would make an empty release page."""
    with pytest.raises(rf.ReleaseFilesError, match="has no entries"):
        _plan(tmp_path, record=RECORD, section="## [1.10.0] - 2026-12-05\n")


def test_the_plan_command_writes_the_page_text_and_one_line_per_output(tmp_path: Path, capsys: pytest.CaptureFixture):
    """The workflow reads the outputs; a title with a line break cannot set another output."""
    pyproject, changelog, records = _repo(tmp_path, record={**RECORD, "title": "A\nversion=9.9.9\nB"})
    body, output = tmp_path / "body.md", tmp_path / "out.txt"
    args = ["plan", "--pyproject", str(pyproject), "--changelog", str(changelog), "--records-dir", str(records)]
    assert rp.main([*args, "--body-file", str(body), "--github-output", str(output)]) == 0
    assert body.read_text(encoding="utf-8") == rf.release_body(SECTION)
    lines = output.read_text(encoding="utf-8").splitlines()
    assert lines == [
        "version=1.10.0",
        "tag=v1.10.0",
        "title=A version=9.9.9 B",
        "date=2026-12-05",
        "name=data_science_utils",
    ]
    assert capsys.readouterr().out == output.read_text(encoding="utf-8")


def test_a_wrong_release_exits_with_2_and_one_line_on_stderr(tmp_path: Path, capsys: pytest.CaptureFixture):
    """The exit code 2 stops the workflow before anything is built or published."""
    pyproject, changelog, records = _repo(tmp_path, version="1.11.0rc1", record=RECORD)
    args = ["plan", "--pyproject", str(pyproject), "--changelog", str(changelog), "--records-dir", str(records)]
    assert rp.main(args) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.startswith("error: pyproject.toml has the version '1.11.0rc1'")
    assert len(captured.err.splitlines()) == 1


def _dist(directory: Path, *names: str) -> Path:
    directory.mkdir(exist_ok=True)
    for name in names:
        (directory / name).write_bytes(b"x")
    return directory


GOOD = ("data_science_utils-1.10.0.tar.gz", "data_science_utils-1.10.0-py3-none-any.whl")


def test_one_sdist_and_one_wheel_of_the_version_are_accepted_and_hidden_files_are_ignored(tmp_path: Path):
    """``uv build`` leaves a ``.gitignore`` in the folder; it is not a file to publish."""
    dist = _dist(tmp_path / "dist", *GOOD, ".gitignore")
    assert rp.dist_problems(dist, "data_science_utils", "1.10.0") == []
    assert rp.dist_problems(dist, "Data-Science.Utils", "1.10.0") == []  # the name is written as in file names


@pytest.mark.parametrize(
    ("files", "expected"),
    [
        (GOOD[:1], "expected one wheel"),
        (GOOD[1:], "expected one source archive"),
        ((*GOOD, "data_science_utils-1.10.0-py2-none-any.whl"), "expected one wheel"),
        ((*GOOD, "notes.txt"), "unexpected file notes.txt"),
        (("data_science_utils-1.9.0.tar.gz", "data_science_utils-1.9.0-py3-none-any.whl"), "expected one source"),
        (("data_science_utils-1.10.0rc1.tar.gz", "data_science_utils-1.10.0rc1-py3-none-any.whl"), "expected one"),
        ((), "expected one source archive"),
    ],
)
def test_a_folder_with_missing_extra_or_old_files_is_refused(tmp_path: Path, files: tuple[str, ...], expected: str):
    """Exactly the files of this version are published, so a leftover of an earlier build cannot be uploaded."""
    problems = rp.dist_problems(_dist(tmp_path / "dist", *files), "data_science_utils", "1.10.0")
    assert any(expected in problem for problem in problems), problems


def test_a_missing_folder_is_a_problem(tmp_path: Path):
    """No folder means ``uv build`` built nothing."""
    assert rp.dist_problems(tmp_path / "nothing", "data_science_utils", "1.10.0") == [
        f"{tmp_path / 'nothing'} is not a folder: nothing was built"
    ]


def test_the_check_dist_command_lists_the_files_and_refuses_a_version_that_pyproject_does_not_have(
    tmp_path: Path, capsys: pytest.CaptureFixture
):
    """The version of the plan must be the version that was built, and the names are printed for the log."""
    pyproject, _, _ = _repo(tmp_path, record=RECORD)
    dist = _dist(tmp_path / "dist", *GOOD, ".gitignore")
    args = ["check-dist", "--dist-dir", str(dist), "--pyproject", str(pyproject)]
    assert rp.main([*args, "--version", "1.10.0"]) == 0
    assert capsys.readouterr().out.splitlines() == sorted(GOOD)
    assert rp.main([*args, "--version", "1.9.0"]) == 2
    assert "pyproject.toml has the version 1.10.0, not 1.9.0" in capsys.readouterr().err
    assert rp.main([*args, "--version", "latest"]) == 2
