"""Tests for ``.github/release/release_files.py``: how the drafted notes get into the repository and back out.

The first release workflow writes the section into ``CHANGELOG.md`` and the release title into a record file; the later
workflows (the release page and the posts) read both. These tests keep that contract: what is written can be read back
word for word, a version cannot be added twice, and files the model could influence are only ever read as text.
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

NOTES = {
    "release_title": "Error Analysis, REC Curves and Submodule Imports",
    "breaking_changes": [{"title": "Python Version Support", "text": "Python 3.10 is dropped."}],
    "added": [{"title": "Error Analysis", "text": "Added `generate_error_analysis_report`."}],
    "changed": [],
    "fixed": [{"title": "Learning Curve Labels", "text": "Fixed `plot_metric_growth_per_labeled_instances`."}],
}
UNRELEASED = "99.0.0"  # a version that no real changelog has
SECTION = nc.render_changelog(NOTES, "1.10.0", "2026-12-05")
OLD = "# Change Log\nAll notable changes are here.\n\n## [1.9.0] - 2025-10-08\n\n### Added\n\n- **Old**: Old text.\n"


def _draft(directory: Path, *, version: str = "1.10.0", checks: list[dict] | None = None, title: str | None = None):
    """Write the files the draft step leaves in its output directory."""
    directory.mkdir()
    (directory / "changelog.md").write_text(nc.render_changelog(NOTES, version, "2026-12-05"), encoding="utf-8")
    report = {
        "version": version,
        "date": "2026-12-05",
        "model": "hf.co/unsloth/Qwen3.8-27B-GGUF:UD-Q2_K_XL",
        "range": {"base": "1.9.0", "head": "HEAD"},
        "release_title": NOTES["release_title"] if title is None else title,
        "checks": checks if checks is not None else [{"ok": True, "text": "fine"}],
    }
    (directory / "run_report.json").write_text(json.dumps(report), encoding="utf-8")


def test_a_section_goes_above_the_newest_entry_and_the_old_text_is_untouched():
    """The header stays first, the new section comes next and the old entries follow after one blank line."""
    result = rf.insert_section(OLD, SECTION, "1.10.0")
    assert result.startswith("# Change Log\nAll notable changes are here.\n\n## [1.10.0] - 2026-12-05\n")
    assert result.endswith("\n\n## [1.9.0] - 2025-10-08\n\n### Added\n\n- **Old**: Old text.\n")
    assert result.count("## [") == 2


def test_what_was_inserted_is_read_back_word_for_word_and_the_old_section_too():
    """``extract_section`` returns exactly the section that was written, and the next one is not mixed in."""
    result = rf.insert_section(OLD, SECTION, "1.10.0")
    assert rf.extract_section(result, "1.10.0") == SECTION
    assert rf.extract_section(result, "1.9.0") == "## [1.9.0] - 2025-10-08\n\n### Added\n\n- **Old**: Old text.\n"


def test_it_works_on_the_real_changelog_of_the_repository():
    """The real file is the one that is changed in the pull request, so the contract is tested against it.

    The version is one the real file can never have: once the release pull request has added 1.10.0 to it, that
    version is refused (a version cannot be added twice).
    """
    real = (REPO_ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    section = nc.render_changelog(NOTES, UNRELEASED, "2026-12-05")
    result = rf.insert_section(real, section, UNRELEASED)
    assert rf.extract_section(result, UNRELEASED) == section
    assert result.endswith(real[real.index("## [") :])  # every old entry is still there, unchanged
    first_old = rf._versions(real)[0]  # noqa: SLF001
    assert rf.extract_section(result, first_old) == rf.extract_section(real, first_old)


def test_a_version_cannot_be_added_twice_and_the_heading_must_match():
    """A second run for the same version fails instead of writing the notes again."""
    once = rf.insert_section(OLD, SECTION, "1.10.0")
    with pytest.raises(rf.ReleaseFilesError, match="already has a section for 1.10.0"):
        rf.insert_section(once, SECTION, "1.10.0")
    with pytest.raises(rf.ReleaseFilesError, match="does not start with the heading of 1.11.0"):
        rf.insert_section(OLD, SECTION, "1.11.0")
    with pytest.raises(rf.ReleaseFilesError, match="exactly one version heading"):
        rf.insert_section(OLD, SECTION + "\n## [1.8.0] - 2025-01-01\n", "1.10.0")


def test_a_changelog_without_entries_gets_the_section_at_the_end():
    """The first release of a project: there is no heading to put the section above."""
    assert rf.insert_section("# Change Log\n", SECTION, "1.10.0") == "# Change Log\n\n" + SECTION
    assert rf.insert_section("", SECTION, "1.10.0") == SECTION


def test_the_body_of_a_release_is_the_section_without_its_heading():
    """The release page has its own title, so its text starts with the first ``###`` heading."""
    body = rf.release_body(SECTION)
    assert body.startswith("### Breaking Changes\n")
    assert "## [1.10.0]" not in body
    assert body.endswith("`plot_metric_growth_per_labeled_instances`.\n")


def test_the_release_title_is_one_line_and_a_long_one_is_a_problem_not_a_stop():
    """A title with line breaks becomes one line; an empty one and a long one are reported, not refused."""
    assert rf.clean_title("  Error  Analysis,\nREC Curves ") == "Error Analysis, REC Curves"
    assert rf.clean_title(" \n ") == ""
    assert "title is empty" in rf.title_problem("")
    assert rf.clean_title("x" * 111) == "x" * 111
    assert rf.title_problem("x" * 110) == ""
    assert "111 characters long and the limit is 110" in rf.title_problem("x" * 111)


def test_a_record_is_named_by_the_version_and_a_version_cannot_leave_the_directory(tmp_path: Path):
    """Only ``X.Y.Z`` is a version, so ``../`` and friends cannot reach another place."""
    assert rf.record_path(tmp_path, "1.10.0") == tmp_path / "1.10.0.json"
    for bad in ("../1.10.0", "1.10.0rc1", "1.10", "v1.10.0", "1.10.0/x", ""):
        with pytest.raises(rf.ReleaseFilesError):
            rf.record_path(tmp_path, bad)


def test_apply_writes_the_section_the_record_the_pull_request_text_and_the_outputs(tmp_path: Path, capsys):
    """One command does everything the write job needs and reports the values the next steps use."""
    _draft(tmp_path / "out")
    changelog = tmp_path / "CHANGELOG.md"
    changelog.write_text(OLD, encoding="utf-8")
    output = tmp_path / "github_output.txt"
    body = tmp_path / "body.md"
    code = rf.main(
        [
            "apply",
            "--notes-dir",
            str(tmp_path / "out"),
            "--changelog",
            str(changelog),
            "--records-dir",
            str(tmp_path / "notes"),
            "--pr-body-file",
            str(body),
            "--github-output",
            str(output),
        ]
    )
    assert code == 0
    assert rf.extract_section(changelog.read_text(encoding="utf-8"), "1.10.0") == SECTION
    record = json.loads((tmp_path / "notes" / "1.10.0.json").read_text(encoding="utf-8"))
    assert record == {
        "version": "1.10.0",
        "tag": "v1.10.0",
        "date": "2026-12-05",
        "title": "Error Analysis, REC Curves and Submodule Imports",
        "previous_tag": "1.9.0",
        "model": "hf.co/unsloth/Qwen3.8-27B-GGUF:UD-Q2_K_XL",
    }
    assert output.read_text(encoding="utf-8").splitlines() == [
        "version=1.10.0",
        "tag=v1.10.0",
        "title=Error Analysis, REC Curves and Submodule Imports",
        "branch=release-notes/v1.10.0",
        "problems=0",
    ]
    assert capsys.readouterr().out == output.read_text(encoding="utf-8")
    text = body.read_text(encoding="utf-8")
    assert "**Release title:** Error Analysis, REC Curves and Submodule Imports" in text
    assert "All the checks of the draft passed." in text
    assert "Close this pull request and reopen it once" in " ".join(text.split())


def test_a_draft_with_failed_checks_says_so_in_the_pull_request_text(tmp_path: Path):
    """The count goes to the workflow (it opens a draft pull request) and the failed lines go to the reader."""
    failed = [{"ok": True, "text": "fine"}, {"ok": False, "text": "all 16 must-mention facts are in the notes"}]
    _draft(tmp_path / "out", checks=failed)
    changelog = tmp_path / "CHANGELOG.md"
    changelog.write_text(OLD, encoding="utf-8")
    output = tmp_path / "out.txt"
    body = tmp_path / "body.md"
    args = ["apply", "--notes-dir", str(tmp_path / "out"), "--changelog", str(changelog)]
    args += ["--records-dir", str(tmp_path / "n"), "--pr-body-file", str(body), "--github-output", str(output)]
    assert rf.main(args) == 0
    assert "problems=1" in output.read_text(encoding="utf-8").splitlines()
    text = body.read_text(encoding="utf-8")
    assert "**1 check(s) of the draft failed.**" in text
    assert "- all 16 must-mention facts are in the notes" in text


def test_a_title_cannot_add_an_output_line(tmp_path: Path):
    """``name=value`` lines are one line each, whatever the title holds, so a title cannot set another output."""
    _draft(tmp_path / "out", title="A\nbranch=main\nB")
    (tmp_path / "CHANGELOG.md").write_text(OLD, encoding="utf-8")
    output = tmp_path / "out.txt"
    args = ["apply", "--notes-dir", str(tmp_path / "out"), "--changelog", str(tmp_path / "CHANGELOG.md")]
    assert rf.main([*args, "--records-dir", str(tmp_path / "n"), "--github-output", str(output)]) == 0
    lines = output.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 5
    assert lines[2] == "title=A branch=main B"
    assert lines[3] == "branch=release-notes/v1.10.0"


def test_a_title_over_the_limit_opens_a_draft_pull_request_instead_of_stopping(tmp_path: Path):
    """The notes are still written; the length is one more failed check, so the workflow opens a draft."""
    _draft(tmp_path / "out", title="Error Analysis " * 12)
    changelog = tmp_path / "CHANGELOG.md"
    changelog.write_text(OLD, encoding="utf-8")
    output, body = tmp_path / "out.txt", tmp_path / "body.md"
    args = ["apply", "--notes-dir", str(tmp_path / "out"), "--changelog", str(changelog)]
    assert (
        rf.main(
            [*args, "--records-dir", str(tmp_path / "n"), "--pr-body-file", str(body), "--github-output", str(output)]
        )
        == 0
    )
    assert "problems=1" in output.read_text(encoding="utf-8").splitlines()
    assert "characters long and the limit is 110" in body.read_text(encoding="utf-8")
    assert (tmp_path / "n" / "1.10.0.json").is_file()


def test_a_title_that_is_empty_after_the_cleanup_opens_a_draft_pull_request_with_a_placeholder(tmp_path: Path):
    """Twelve spaces pass the schema and are empty after the cleanup: the pull request still opens, as a draft."""
    _draft(tmp_path / "out", title=" " * 12)
    changelog = tmp_path / "CHANGELOG.md"
    changelog.write_text(OLD, encoding="utf-8")
    output, body = tmp_path / "out.txt", tmp_path / "body.md"
    args = ["apply", "--notes-dir", str(tmp_path / "out"), "--changelog", str(changelog)]
    assert (
        rf.main(
            [*args, "--records-dir", str(tmp_path / "n"), "--pr-body-file", str(body), "--github-output", str(output)]
        )
        == 0
    )
    assert "problems=1" in output.read_text(encoding="utf-8").splitlines()
    assert "the release title is empty" in body.read_text(encoding="utf-8")
    record = json.loads((tmp_path / "n" / "1.10.0.json").read_text(encoding="utf-8"))
    assert record["title"] == "Release 1.10.0"


@pytest.mark.parametrize(
    "checks", [None, "fine", [{"ok": True}], ["fine"]], ids=["missing", "text", "no text", "no dict"]
)
def test_a_report_without_a_list_of_checks_is_refused_before_anything_is_written(tmp_path: Path, capsys, checks):
    """A report that lost its checks must not pass for a draft that passed all of them."""
    _draft(tmp_path / "out")
    path = tmp_path / "out" / "run_report.json"
    report = json.loads(path.read_text(encoding="utf-8"))
    report.pop("checks")
    if checks is not None:
        report["checks"] = checks
    path.write_text(json.dumps(report), encoding="utf-8")
    changelog = tmp_path / "CHANGELOG.md"
    changelog.write_text(OLD, encoding="utf-8")
    args = ["apply", "--notes-dir", str(tmp_path / "out"), "--changelog", str(changelog)]
    assert rf.main([*args, "--records-dir", str(tmp_path / "n")]) == 2
    assert "no list of checks" in capsys.readouterr().err
    assert changelog.read_text(encoding="utf-8") == OLD
    assert not (tmp_path / "n").exists()


@pytest.mark.parametrize(
    ("version", "message"),
    [("1.10.0rc17", "not a release version"), ("1.10", "not a release version")],
)
def test_apply_refuses_a_version_that_is_not_a_release(tmp_path: Path, capsys, version: str, message: str):
    """A release candidate in pyproject.toml must not produce release notes for a tag; nothing is written."""
    _draft(tmp_path / "out", version=version)
    changelog = tmp_path / "CHANGELOG.md"
    changelog.write_text(OLD, encoding="utf-8")
    records = tmp_path / "records"
    code = rf.main(
        ["apply", "--notes-dir", str(tmp_path / "out"), "--changelog", str(changelog)] + ["--records-dir", str(records)]
    )
    assert code == 2
    assert message in capsys.readouterr().err
    assert changelog.read_text(encoding="utf-8") == OLD
    assert not records.exists()  # the directory the command writes to: no record was made


def test_apply_stops_when_the_draft_step_left_no_files(tmp_path: Path, capsys):
    """A failed draft step must not turn into an empty pull request."""
    (tmp_path / "out").mkdir()
    code = rf.main(["apply", "--notes-dir", str(tmp_path / "out"), "--changelog", str(tmp_path / "CHANGELOG.md")])
    assert code == 2
    assert "the draft step did not finish" in capsys.readouterr().err


def test_apply_stops_when_the_files_disagree_about_the_version(tmp_path: Path, capsys):
    """The heading of the section and the run report must name the same version."""
    _draft(tmp_path / "out")
    report = json.loads((tmp_path / "out" / "run_report.json").read_text(encoding="utf-8"))
    report["version"] = "1.11.0"
    (tmp_path / "out" / "run_report.json").write_text(json.dumps(report), encoding="utf-8")
    code = rf.main(["apply", "--notes-dir", str(tmp_path / "out"), "--changelog", str(tmp_path / "CHANGELOG.md")])
    assert code == 2
    assert "do not agree on the version" in capsys.readouterr().err


def test_show_reads_back_what_apply_wrote(tmp_path: Path, capsys):
    """The later workflows ask for the title, the tag, the date and the body of a release by its version."""
    _draft(tmp_path / "out")
    changelog = tmp_path / "CHANGELOG.md"
    changelog.write_text(OLD, encoding="utf-8")
    common = ["--changelog", str(changelog), "--records-dir", str(tmp_path / "notes")]
    assert rf.main(["apply", "--notes-dir", str(tmp_path / "out"), *common]) == 0
    capsys.readouterr()
    for field, expected in (
        ("title", "Error Analysis, REC Curves and Submodule Imports\n"),
        ("tag", "v1.10.0\n"),
        ("date", "2026-12-05\n"),
        ("body", rf.release_body(SECTION)),
        ("section", SECTION),
    ):
        assert rf.main(["show", "1.10.0", "--field", field, *common]) == 0
        assert capsys.readouterr().out == expected, field
    assert rf.main(["show", "1.10.0", *common]) == 0
    everything = json.loads(capsys.readouterr().out)
    assert everything["title"] == "Error Analysis, REC Curves and Submodule Imports"
    assert everything["body"] == rf.release_body(SECTION)
    assert everything["previous_tag"] == "1.9.0"


def test_show_says_what_is_missing(tmp_path: Path, capsys):
    """Asking for a release that was never written is an error with a clear message, not a traceback."""
    changelog = tmp_path / "CHANGELOG.md"
    changelog.write_text(OLD, encoding="utf-8")
    code = rf.main(["show", "1.10.0", "--changelog", str(changelog), "--records-dir", str(tmp_path / "none")])
    assert code == 2
    assert "there is no record of the release 1.10.0" in capsys.readouterr().err
