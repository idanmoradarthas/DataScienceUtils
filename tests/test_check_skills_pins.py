"""Tests for the advisory skills pin freshness check (no network)."""

import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "check_skills_pins",
    Path(__file__).parent.parent / ".github" / "check_skills_pins.py",
)
check_skills_pins = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(check_skills_pins)


def test_parse_pins_skips_comments_and_keeps_extras_out():
    """Parsing skips comments and blanks and drops extras from names."""
    text = "# comment\n\nskillevaluator[tier2]==1.5.0\nskillspector==2.14.0\n"
    assert check_skills_pins.parse_pins(text) == [
        ("skillevaluator", "1.5.0"),
        ("skillspector", "2.14.0"),
    ]


def test_check_reports_latest_and_stale():
    """A current pin and a stale pin are reported as such."""
    lines = check_skills_pins.check([("a", "1.0"), ("b", "1.0")], fetch=lambda name: "1.0" if name == "a" else "2.0")
    assert "is the latest" in lines[0]
    assert "2.0 is available" in lines[1]


def test_check_never_raises_on_network_error():
    """A fetch failure becomes a note, not an exception."""

    def boom(name):
        raise OSError("offline")

    (line,) = check_skills_pins.check([("a", "1.0")], fetch=boom)
    assert "could not check" in line


def test_check_never_raises_on_invalid_pin_version():
    """An invalid pinned version becomes a note, not an exception."""
    (line,) = check_skills_pins.check([("a", "x!1.5.0")], fetch=lambda name: "1.5.0")
    assert "could not check" in line


def test_check_treats_equivalent_versions_as_latest():
    """1.5 and 1.5.0 are the same version under PEP 440."""
    (line,) = check_skills_pins.check([("a", "1.5")], fetch=lambda name: "1.5.0")
    assert "is the latest" in line


def test_check_treats_pep440_aliases_as_latest():
    """PEP 440 aliases such as 1.0c1 and 1.0rc1 are the same version."""
    for pinned, latest in [
        ("1.0c1", "1.0rc1"),
        ("1.0alpha1", "1.0a1"),
        ("1.0beta2", "1.0b2"),
        ("1.0pre1", "1.0rc1"),
        ("1.0preview1", "1.0rc1"),
        ("1.0r1", "1.0post1"),
        ("1.0rev1", "1.0post1"),
        ("1.0-1", "1.0post1"),
        ("1.0rc01", "1.0rc1"),
        ("1.0a01", "1.0a1"),
        ("1.0post01", "1.0post1"),
        ("1.0dev01", "1.0dev1"),
        ("1.0rc.post1", "1.0rc0.post1"),
        ("1.0rc.dev1", "1.0rc0.dev1"),
        ("1.0alpha.post1", "1.0a0.post1"),
        ("1.0c.post1", "1.0rc0.post1"),
        ("1.0post.dev1", "1.0post0.dev1"),
        ("1.0rcpost1", "1.0rc0.post1"),
    ]:
        (line,) = check_skills_pins.check([("a", pinned)], fetch=lambda name, latest=latest: latest)
        assert "is the latest" in line, (pinned, latest, line)
