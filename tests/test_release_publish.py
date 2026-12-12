"""Tests for ``.github/release/release_publish.py``: the checks before anything is published.

A file that PyPI has accepted can never be uploaded again under the same name, so the second release workflow checks
from files only, before the first upload: the version is a final one, the merged changelog pull request left the section
and the record of exactly that version, the date and the tag agree, and the folder of the built files holds one source
archive and one wheel of that version and nothing else.
"""

from __future__ import annotations

import hashlib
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


@pytest.mark.parametrize(
    ("section", "message"),
    [
        ("## [1.10.0] - 2026-12-05\n\n### Added\n", "no entry under '### Added'"),
        ("## [1.10.0] - 2026-12-05\n\n### Added\n\n- **A**: Text.\n\n### Fixed\n", "no entry under '### Fixed'"),
        (
            "## [1.10.0] - 2026-12-05\n\n### Added\n\n### Fixed\n\n#### Detail\n",
            "no entry under '### Added', '### Fixed'",
        ),
    ],
)
def test_a_subsection_without_an_entry_is_refused(tmp_path: Path, section: str, message: str):
    """When the last entry of a subsection is removed its heading must go too, or the page shows an empty list."""
    with pytest.raises(rf.ReleaseFilesError, match=message):
        _plan(tmp_path, record=RECORD, section=section)


def test_an_entry_can_be_any_line_that_is_not_a_heading():
    """Bullets, nested bullets and plain paragraphs count; a heading of a deeper level is not an entry."""
    assert (
        rp.body_problem("### Added\n\n- **A**: one.\n  - nested\n\n### Fixed\n\nA plain paragraph.\n", "1.10.0") == ""
    )
    assert rp.body_problem(rf.release_body(SECTION), "1.10.0") == ""
    assert "no entry under '### Fixed'" in rp.body_problem("### Added\n- x\n\n### Fixed\n#### Not an entry\n", "1.10.0")


def _page(files: dict[str, str]) -> str:
    """Return the JSON page of a release on PyPI (``/pypi/<name>/<version>/json``) with these files and digests."""
    urls = [{"filename": name, "digests": {"md5": "x", "sha256": digest}} for name, digest in files.items()]
    return json.dumps({"info": {"name": "data-science-utils", "version": "1.10.0"}, "urls": urls})


def _built(tmp_path: Path) -> tuple[Path, dict[str, str]]:
    """Write the two built files (and the hidden file of ``uv build``) and return the folder and their digests."""
    dist = tmp_path / "dist"
    dist.mkdir()
    (dist / GOOD[0]).write_bytes(b"sdist")
    (dist / GOOD[1]).write_bytes(b"wheel")
    (dist / ".gitignore").write_text("*", encoding="utf-8")
    return dist, {GOOD[0]: hashlib.sha256(b"sdist").hexdigest(), GOOD[1]: hashlib.sha256(b"wheel").hexdigest()}


def test_the_page_of_a_release_on_pypi_gives_the_digest_of_every_file():
    """The digests are compared as lower case hex."""
    assert rp.pypi_files(_page({GOOD[0]: "AB" * 32, GOOD[1]: "cd" * 32})) == {GOOD[0]: "ab" * 32, GOOD[1]: "cd" * 32}
    assert rp.pypi_files(_page({})) == {}


@pytest.mark.parametrize("answer", ["not json", "{}", "[]", '{"urls": [{"filename": "a"}]}', '{"urls": 3}'])
def test_an_answer_that_is_not_the_page_of_a_release_is_refused(answer: str):
    """An error page of a proxy or a changed format must stop the release, not pass for 'no file on PyPI'."""
    with pytest.raises(rf.ReleaseFilesError, match="not the page of a release"):
        rp.pypi_files(answer)


def test_the_built_files_hold_the_digest_of_each_file_and_skip_hidden_files(tmp_path: Path):
    """Only the files that are published are compared."""
    dist, digests = _built(tmp_path)
    assert rp.built_files(dist) == digests


def test_files_that_pypi_holds_must_be_the_files_that_are_built_now(tmp_path: Path):
    """PyPI never replaces a file: the same bytes are a repeated run, anything else is two packages of one version."""
    _, digests = _built(tmp_path)
    assert rp.uploaded_problems(digests, {}) == []  # nothing uploaded yet
    assert rp.uploaded_problems(digests, {GOOD[0]: digests[GOOD[0]]}) == []  # the first upload stopped half way
    assert rp.uploaded_problems(digests, digests) == []  # everything uploaded, the release page failed
    changed = rp.uploaded_problems(digests, {**digests, GOOD[1]: "0" * 64})
    assert len(changed) == 1
    assert changed[0].startswith(f"PyPI holds another {GOOD[1]} (sha256 {'0' * 12})")
    other = rp.uploaded_problems(digests, {"data_science_utils-1.10.0-py2-none-any.whl": "1" * 64})
    assert other == ["PyPI holds data_science_utils-1.10.0-py2-none-any.whl, which this build does not make"]


def test_the_check_uploaded_command_says_what_is_on_pypi_and_stops_on_a_different_file(
    tmp_path: Path, capsys: pytest.CaptureFixture
):
    """Exit 0 lists each file; a different file exits with 2 and one line on stderr."""
    dist, digests = _built(tmp_path)
    page = tmp_path / "pypi-release.json"
    page.write_text(_page({GOOD[0]: digests[GOOD[0]]}), encoding="utf-8")
    args = ["check-uploaded", "--dist-dir", str(dist), "--pypi-json", str(page)]
    assert rp.main(args) == 0
    assert capsys.readouterr().out.splitlines() == [
        f"{name}: " + ("the same file is on PyPI" if name == GOOD[0] else "not on PyPI yet") for name in sorted(GOOD)
    ]
    page.write_text(_page({GOOD[1]: "0" * 64}), encoding="utf-8")
    assert rp.main(args) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.startswith("error: PyPI already holds files of this version that are not the files built now: ")
    assert f"PyPI holds another {GOOD[1]}" in captured.err
    assert len(captured.err.splitlines()) == 1
    page.write_text("<html>Bad gateway</html>", encoding="utf-8")
    assert rp.main(args) == 2
    assert "not the page of a release" in capsys.readouterr().err
