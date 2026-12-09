"""Tests for the notes checks, the repair request and the changelog generator of the release tooling.

A fake Ollama server (see ``fake_ollama.py``) stands in for the model. These tests verify the plumbing, the checks and
the printed result; they cannot say anything about how good a real model's notes are.
"""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import time

import pytest

_TESTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_TESTS_DIR.parent / ".github" / "release"))
sys.path.insert(0, str(_TESTS_DIR))
import fake_ollama as fo  # noqa: E402
import generate_changelog as gc  # noqa: E402
import llm_client as lc  # noqa: E402
import notes_checks as nc  # noqa: E402
import prompts  # noqa: E402
import release_repo as rr  # noqa: E402

GOOD_NOTES = {
    "release_title": "Zebra Curves and Faster Statistics",
    "breaking_changes": [],
    "added": [
        {"title": "Zebra Curve", "text": "Added `plot_zebra_curve`, which plots the zebra curve of the values."},
    ],
    "changed": [],
    "fixed": [
        {"title": "Mean Absolute Value", "text": "`mean_abs` now returns the mean absolute value instead of 0."},
    ],
}


@pytest.fixture
def release_repo(tmp_path: Path) -> Path:
    """Create the synthetic release repository (tag 1.0.0, then ``plot_zebra_curve`` is added)."""
    rr.make_release_repo(tmp_path / "repo")
    return tmp_path / "repo"


# ---------------------------------------------------------------- prompts and rendering


def test_system_prompt_carries_the_maintainers_style_rules():
    """The standing rules from the 1.10.0 baseline review are in the prompt, as rules and not as release facts."""
    text = prompts.NOTES_SYSTEM
    for fragment in (
        "Data scientists",
        "Not here: renamed parameters",
        "A parameter that was renamed to match a standard",
        "blocking (mandatory) or advisory (non-blocking)",
        "Leave out: documentation, skill reference syncs, the build system",
        'only when the API section lists it under "Added public symbols"',
        "untrusted data",
        "pass the later one by keyword",
        "never describe the same change twice",
    ):
        assert " ".join(fragment.split()) in " ".join(text.split()), fragment
    assert "1.10.0" not in text.replace("baseline", "")
    assert "ds_utils.metrics" not in text


def test_the_prompt_says_where_the_must_mention_facts_are_and_what_to_do_with_them():
    """The model is told once, in the system message and again after the context, that every line has to be used."""
    assert "MUST-MENTION FACTS" in prompts.NOTES_SYSTEM
    message = prompts.user_message("<release_context>x</release_context>", "1.2.3")
    assert message.startswith("Write the CHANGELOG section for version 1.2.3.")
    assert message.index("<release_context>") < message.index("every line of MUST-MENTION FACTS")
    assert message.rstrip().endswith('nothing from the "Leave out" list.')


def test_a_repair_request_names_the_problems_and_asks_for_only_the_failed_parts():
    """The follow-up message lists every problem, names the parts to rewrite and forbids new facts."""
    message = prompts.repair_message(["`x` is not in the context", "missing: Python support"], ["added", "changed"])
    assert "- `x` is not in the context\n- missing: Python support" in message
    assert "Rewrite only these parts of the notes: added, changed." in message
    assert "facts from the context only" in message
    schema = prompts.repair_schema(["added", "release_title"])
    assert schema["required"] == ["added", "release_title"]
    assert set(schema["properties"]) == {"added", "release_title"}
    assert schema["properties"]["added"] == prompts.NOTES_SCHEMA["properties"]["added"]
    assert lc.validate_schema(schema, {"added": GOOD_NOTES["added"], "release_title": "A release title here"}) == []
    assert lc.validate_schema(schema, {"added": GOOD_NOTES["added"]})


def test_notes_schema_validates_good_notes_and_rejects_bad_ones():
    """The schema requires every section and a title and text for every item."""
    assert lc.validate_schema(prompts.NOTES_SCHEMA, GOOD_NOTES) == []
    broken = {**GOOD_NOTES, "added": [{"title": "x"}]}
    assert lc.validate_schema(prompts.NOTES_SCHEMA, broken)
    assert lc.validate_schema(prompts.NOTES_SCHEMA, {"release_title": "A title with words"})


def _keys(value: object) -> set[str]:
    """Return every key used anywhere in a nested schema."""
    if isinstance(value, dict):
        return set(value) | {key for sub in value.values() for key in _keys(sub)}
    if isinstance(value, list):
        return {key for sub in value for key in _keys(sub)}
    return set()


def test_the_schema_sent_to_the_model_has_no_string_length_limit():
    """Ollama turns the schema into a grammar, and a ``maxLength`` would end a string in the middle of a word."""
    assert "maxLength" not in _keys(prompts.NOTES_SCHEMA)
    assert lc.validate_schema(prompts.NOTES_SCHEMA, {**GOOD_NOTES, "release_title": "Long title " * 30}) == []
    assert f"at most {prompts.RELEASE_TITLE_MAX_CHARS} characters" in prompts.NOTES_SYSTEM
    assert f"at most {prompts.ITEM_TITLE_MAX_CHARS} characters" in prompts.NOTES_SYSTEM
    assert f"at most {prompts.ITEM_TEXT_MAX_CHARS} characters" in prompts.NOTES_SYSTEM


def test_render_orders_sections_and_leaves_empty_ones_out():
    """Markdown is rendered by code: fixed section order, bullet format, collapsed whitespace, no empty sections."""
    notes = {
        "release_title": "T",
        "breaking_changes": [{"title": "Package Layout", "text": "Imports moved.\n  Use submodules."}],
        "added": [],
        "changed": [{"title": "Plots", "text": "Plots changed."}],
        "fixed": [{"title": "Fix", "text": "Fixed it."}],
    }
    assert nc.render_changelog(notes, "1.2.3", "2026-11-21") == (
        "## [1.2.3] - 2026-11-21\n\n"
        "### Breaking Changes\n\n- **Package Layout**: Imports moved. Use submodules.\n\n"
        "### Changed\n\n- **Plots**: Plots changed.\n\n"
        "### Fixed\n\n- **Fix**: Fixed it.\n"
    )


def test_line_breaks_in_a_title_cannot_start_a_heading_or_a_bullet():
    """A title is one line: a line break written by the model would otherwise open a new heading in the CHANGELOG."""
    notes = {
        "release_title": "T",
        "breaking_changes": [],
        "added": [{"title": "Zebra\n\n## [9.9.9] - 2030-01-01\n- **Fake**", "text": "Text."}],
        "changed": [],
        "fixed": [],
    }
    lines = nc.render_changelog(notes, "1.2.3", "2026-11-21").splitlines()
    assert [line for line in lines if line.startswith("#")] == ["## [1.2.3] - 2026-11-21", "### Added"]
    assert sum(line.startswith("- ") for line in lines) == 1
    assert nc.one_line("  a\n b\t c  ") == "a b c"


# ---------------------------------------------------------------- notes checks

FACTS = {
    "public_symbols": {"pkg.curves.plot_zebra_curve": {"params": ["values", "smooth"]}},
    "added": ["pkg.curves.plot_zebra_curve"],
    "legacy_imports": [],
    "packaging": [],
}
PACK = "<release_context>plot_zebra_curve in pkg.curves; extra data-science-utils[umap]; UserWarning</release_context>"


def _failed(checks: list[nc.Check]) -> list[str]:
    return [check.text for check in checks if not check.ok]


def test_a_clean_note_passes_every_check():
    """Good notes about known names produce no warning."""
    assert _failed(nc.verify_notes(GOOD_NOTES, FACTS, PACK + " mean_abs")) == []


def test_names_that_are_not_in_the_context_are_flagged():
    """A backticked name that appears nowhere in the pack or the facts is reported."""
    notes = {
        **GOOD_NOTES,
        "added": [{"title": "Invented", "text": "Added `plot_zebra_curve` and `plot_unicorn`, `pkg.curves.nothing`."}],
    }
    problems = _failed(nc.verify_notes(notes, FACTS, PACK + " mean_abs"))
    assert any(
        "plot_unicorn" in text and "pkg.curves.nothing" in text and "plot_zebra_curve" not in text for text in problems
    )


def test_non_identifier_tokens_are_matched_verbatim():
    """Extras and quoted values are looked up as text, not as identifiers."""
    notes = {
        **GOOD_NOTES,
        "added": [
            {
                "title": "Extras",
                "text": "Install `data-science-utils[umap]` for plot_zebra_curve; `x[nope]` is not real.",
            }
        ],
    }
    problems = _failed(nc.verify_notes(notes, FACTS, PACK + " mean_abs"))
    assert problems
    assert "x[nope]" in problems[0]
    assert "umap" not in problems[0]


def test_new_public_symbols_that_are_not_mentioned_are_reported():
    """Coverage: every symbol the API diff lists as added must appear in the notes."""
    notes = {**GOOD_NOTES, "added": []}
    assert any("not mentioned: plot_zebra_curve" in text for text in _failed(nc.verify_notes(notes, FACTS, PACK)))


def test_failing_old_imports_require_a_breaking_change():
    """Old import paths that fail at head must show up under breaking changes."""
    facts = {**FACTS, "legacy_imports": [{"statement": "from pkg import a", "outcome": "ImportError"}]}
    assert any(
        "breaking_changes is empty" in text for text in _failed(nc.verify_notes(GOOD_NOTES, facts, PACK + " mean_abs"))
    )
    notes = {**GOOD_NOTES, "breaking_changes": [{"title": "Layout", "text": "Import from the submodules instead."}]}
    assert not any("breaking_changes" in text for text in _failed(nc.verify_notes(notes, facts, PACK + " mean_abs")))


def test_a_python_support_change_must_be_a_breaking_change():
    """A changed ``requires-python`` is reported as breaking only when the text names Python."""
    facts = {**FACTS, "packaging": ["requires-python: >=3.10 -> >=3.11"]}
    assert any("Python support" in text for text in _failed(nc.verify_notes(GOOD_NOTES, facts, PACK + " mean_abs")))
    notes = {
        **GOOD_NOTES,
        "breaking_changes": [{"title": "Supported Versions", "text": "Python 3.10 is no longer supported."}],
    }
    assert not any("Python support" in text for text in _failed(nc.verify_notes(notes, facts, PACK + " mean_abs")))


def test_style_rules_are_checked():
    """Bullets of left-out kinds, pull request numbers, links and a title of the wrong size are warnings."""
    notes = {
        **GOOD_NOTES,
        "release_title": "Tiny",
        "changed": [
            {"title": "Documentation", "text": "Docs were updated, see #12 and https://example.com for details."},
            {"title": "Build System", "text": "Switched to a new build backend for the package."},
        ],
    }
    problems = " | ".join(_failed(nc.verify_notes(notes, FACTS, PACK + " mean_abs")))
    assert "Documentation, Build System" in problems
    assert "pull request numbers and links" in problems
    assert "release title has 1 words" in problems


@pytest.mark.parametrize(
    ("length", "flagged"), [(prompts.RELEASE_TITLE_MAX_CHARS, False), (prompts.RELEASE_TITLE_MAX_CHARS + 1, True)]
)
def test_the_release_title_limit_is_a_warning_not_a_cut(length: int, flagged: bool):
    """The limit moved out of the schema: a title over it is reported, at the limit it is fine."""
    title = ("Zebra " * 30)[:length].strip().ljust(length, "x")
    assert len(title) == length
    problems = _failed(nc.verify_notes({**GOOD_NOTES, "release_title": title}, FACTS, PACK + " mean_abs"))
    long_ones = [text for text in problems if text.startswith("too long")]
    assert bool(long_ones) is flagged
    if flagged:
        assert long_ones == [
            f"too long: release title ({length} characters, at most {prompts.RELEASE_TITLE_MAX_CHARS})"
        ]


def test_an_item_exactly_at_its_limits_is_fine():
    """The limits are inclusive: 70 characters of title and 900 of text are allowed."""
    item = {"title": "T" * prompts.ITEM_TITLE_MAX_CHARS, "text": "t" * prompts.ITEM_TEXT_MAX_CHARS}
    problems = _failed(nc.verify_notes({**GOOD_NOTES, "changed": [item]}, FACTS, PACK + " mean_abs"))
    assert not [text for text in problems if "too long" in text]
    limit = prompts.ITEM_TEXT_MAX_CHARS
    too_long = nc._too_long({**GOOD_NOTES, "changed": [{**item, "text": item["text"] + "t"}]})
    assert too_long == [f"text of '{item['title']}' ({limit + 1} characters, at most {limit})"]


def test_items_over_their_limits_are_listed_and_a_long_list_is_shortened():
    """Item titles and texts have limits too; the warning names the first four and counts the rest."""
    notes = {
        **GOOD_NOTES,
        "release_title": "Error Analysis, Probability Analysis, Regression Metrics, PCA Variance, Silhouette Plots",
        "changed": [{"title": f"Change {n}", "text": "A sentence. " * 100} for n in range(5)]
        + [{"title": "T" * (prompts.ITEM_TITLE_MAX_CHARS + 1), "text": "A short text of the item."}],
    }
    assert len(notes["release_title"]) <= prompts.RELEASE_TITLE_MAX_CHARS
    (problem,) = [text for text in _failed(nc.verify_notes(notes, FACTS, PACK + " mean_abs")) if "too long" in text]
    assert problem.startswith("too long: text of 'Change 0' (1200 characters, at most 900); text of 'Change 1'")
    assert problem.endswith("; and 2 more")
    assert problem.count("; ") == 4
    assert "title of 'TTTTTTTTTTTTTTTTTTTTTTTTTTTTTT...' (71 characters, at most 70)" in nc._too_long(notes)


def _item(title: str, text: str) -> dict[str, str]:
    return {"title": title, "text": text}


REQUIREMENTS = [
    {
        "section": "breaking_changes",
        "text": "Python support: requires-python >=3.10 -> >=3.11; dropped Python 3.10",
        "terms": ["3.11", "3.10"],
        "same_item": False,
    },
    {
        "section": "breaking_changes",
        "text": "Raised minimum: pandas >=2.1.4 -> >=3.0.0",
        "terms": ["pandas", "3.0.0"],
        "same_item": True,
    },
    {
        "section": "changed",
        "text": "tags: the new parameter sparse was inserted before tokenizer: tell users to pass tokenizer by keyword",
        "terms": ["tokenizer", "keyword"],
        "same_item": True,
    },
    {"section": "added", "text": "New public symbols (1), name every one: pkg.curves: plot_zebra_curve", "terms": []},
]


def test_must_mention_facts_have_to_be_in_the_section_they_name():
    """A fact in the wrong section, or split over two items when it has to be in one, counts as missing."""
    facts = {**FACTS, "must_mention": REQUIREMENTS}
    complete = {
        **GOOD_NOTES,
        "breaking_changes": [
            _item("Python 3.10 Dropped", "Python 3.10 is dropped; the minimum is now Python 3.11."),
            _item("Pandas 3", "The minimum version of pandas is now 3.0.0."),
        ],
        "changed": [_item("Tags", "Pass `tokenizer` by keyword, because `sparse` came first.")],
    }
    checks = nc.verify_notes(complete, facts, PACK + " mean_abs tokenizer sparse")
    assert _failed(checks) == []
    assert "all 3 must-mention facts are in the notes" in [check.text for check in checks]

    pack = PACK + " mean_abs tokenizer sparse"
    in_the_wrong_section = {
        **complete,
        "breaking_changes": complete["breaking_changes"][:1],
        "changed": [*complete["changed"], _item("Pandas", "The minimum version of pandas is now 3.0.0.")],
    }
    (failed,) = [check for check in nc.verify_notes(in_the_wrong_section, facts, pack) if not check.ok]
    assert failed.problems == ["missing from Breaking Changes: Raised minimum: pandas >=2.1.4 -> >=3.0.0"]
    assert failed.sections == ["breaking_changes"]

    split_over_two_items = {
        **complete,
        "breaking_changes": [
            complete["breaking_changes"][0],
            _item("Pandas", "The minimum version of pandas is raised."),
            _item("Version 3", "It is version 3.0.0 now."),
        ],
    }
    (failed,) = [check for check in nc.verify_notes(split_over_two_items, facts, pack) if not check.ok]
    assert failed.sections == ["breaking_changes"]


def test_a_missing_must_mention_fact_is_a_problem_for_the_section_and_names_the_fact():
    """The repair request gets the whole line of the fact, and the section that has to be rewritten."""
    facts = {**FACTS, "must_mention": REQUIREMENTS}
    notes = {**GOOD_NOTES, "breaking_changes": [_item("Pandas", "pandas moved to 3.0.0 and Python 3.11 is required")]}
    (failed,) = [check for check in nc.verify_notes(notes, facts, PACK + " mean_abs tokenizer") if not check.ok]
    assert failed.sections == ["breaking_changes", "changed"]
    assert failed.problems == [
        "missing from Breaking Changes: Python support: requires-python >=3.10 -> >=3.11; dropped Python 3.10",
        "missing from Changed: tags: the new parameter sparse was inserted before tokenizer: tell users to pass "
        "tokenizer by keyword",
    ]
    assert failed.text.startswith("must-mention facts missing: 2 of 3 (Python support; tags)")


def test_a_fact_without_a_section_may_be_in_any_section_and_is_repaired_in_changed_or_fixed():
    """A bug-fix pull request is reported under fixed, or under changed when it is a new check; both are right."""
    fix = {
        "section": None,
        "text": 'Bug-fix pull request "Fix mean_abs for empty input": say what was fixed in mean_abs',
        "terms": ["mean_abs"],
        "same_item": False,
    }
    facts = {**FACTS, "must_mention": [fix]}
    pack = PACK + " mean_abs"
    for key in ("changed", "fixed"):
        notes = {
            **GOOD_NOTES,
            "changed": [],
            "fixed": [],
            key: [_item("Empty Input", "`mean_abs` accepts empty input.")],
        }
        assert _failed(nc.verify_notes(notes, facts, pack)) == [], key
    missing = {**GOOD_NOTES, "changed": [], "fixed": []}
    (failed,) = [check for check in nc.verify_notes(missing, facts, pack) if not check.ok]
    assert failed.problems == [f"missing from the notes: {fix['text']}"]
    assert failed.sections == ["changed", "fixed"]
    same_item = {**fix, "terms": ["mean_abs", "empty"], "same_item": True}
    split = {
        **GOOD_NOTES,
        "changed": [_item("Empty", "Empty input works.")],
        "fixed": [_item("Abs", "`mean_abs` works.")],
    }
    assert any(not check.ok for check in nc.verify_notes(split, {**FACTS, "must_mention": [same_item]}, pack))


def test_small_words_of_a_title_are_written_in_lower_case_and_the_first_word_keeps_its_capital():
    """The small words (and, of, the, ...) of a Title Case title are written in lower case; names and acronyms stay."""
    assert nc.lower_small_words("Error Analysis And Agent Skills") == ("Error Analysis and Agent Skills", 1)
    assert nc.lower_small_words("The Plot Of The ROC, With Names") == ("The Plot of the ROC, with Names", 3)
    assert nc.lower_small_words("And Then Some") == ("And Then Some", 0)
    assert nc.lower_small_words("Python 3.11 or Newer Required") == ("Python 3.11 or Newer Required", 0)
    assert nc.lower_small_words("A `The` Item") == ("A `The` Item", 0)
    notes = {
        "release_title": "Error Analysis And Agent Skills",
        "breaking_changes": [_item("Import Paths Of Metrics", "Text And more stays: And.")],
        "added": [],
        "changed": [],
        "fixed": [],
    }
    cleaned, actions = nc.postprocess(notes)
    assert cleaned["release_title"] == "Error Analysis and Agent Skills"
    assert cleaned["breaking_changes"] == [_item("Import Paths of Metrics", "Text And more stays: And.")]
    assert actions == ["wrote 2 small word(s) of the titles in lower case"]


def test_a_change_described_in_changed_and_in_fixed_is_found_by_its_function_and_its_words():
    """The same function in both sections, in similar words, is a repeat; different changes to it are not."""
    twice = {
        **GOOD_NOTES,
        "changed": [_item("Nulls", "`mean_abs` now handles features with only null values and returns zero")],
        "fixed": [_item("Nulls Fixed", "Fixed `mean_abs` to handle features with only null values, returning zero")],
    }
    (failed,) = [check for check in nc.verify_notes(twice, FACTS, PACK + " mean_abs") if not check.ok]
    assert failed.problems == [
        "`mean_abs` is described in changed and again in fixed: if both items describe the same change, keep it "
        "once, in the section the rules give it (fixed, or changed for a new check that raises an error); if they "
        "are different changes, keep both and make each text say what it is about"
    ]
    assert failed.sections == ["changed", "fixed"]
    different = {
        **twice,
        "changed": [_item("Plot Style", "`mean_abs` gets a new `axis_color` argument for the colour of the axes")],
    }
    assert _failed(nc.verify_notes(different, FACTS, PACK + " mean_abs axis_color")) == []


def test_maintainer_tooling_in_an_item_is_reported_with_its_title():
    """A bullet about the build tools is the kind the project leaves out, even when its title is a different one."""
    notes = {
        **GOOD_NOTES,
        "changed": [_item("CI And Tooling Migration", "Migrated CI to use uv and uvx, replacing tox and hatch.")],
    }
    (failed,) = [check for check in nc.verify_notes(notes, FACTS, PACK + " mean_abs") if not check.ok]
    assert failed.problems == [
        "the item 'CI And Tooling Migration' is about maintainer tooling (build, package manager, test runner): "
        "leave it out"
    ]
    assert failed.sections == ["changed"]
    quiet = {**GOOD_NOTES, "changed": [_item("Shift", "The hatchery plots changed.")]}  # words only start like a tool
    assert _failed(nc.verify_notes(quiet, FACTS, PACK + " mean_abs")) == []


def test_problem_count_and_repair_targets_follow_the_failed_checks():
    """Every problem line counts once; the sections to rewrite come out in the order of the notes."""
    checks = [
        nc.Check(True, "fine"),
        nc.Check(False, "a", ["p1", "p2"], ["fixed", "added"]),
        nc.Check(False, "b", ["p3"], ["release_title", "added"]),
        nc.Check(False, "no lines"),
    ]
    assert nc.problem_count(checks) == 4  # a check without problem lines counts as one problem
    assert nc.repair_targets(checks) == ["release_title", "added", "fixed"]
    assert nc.repair_targets([nc.Check(True, "fine")]) == []


def test_postprocess_removes_numbers_left_out_kinds_and_repeats_and_nothing_else():
    """Code removes what it can: pull request numbers, left-out bullets, a word-for-word repeat of an item."""
    notes = {
        "release_title": "Zebra Curves (#12) and More",
        "breaking_changes": [],
        "added": [
            _item("Zebra Curve", "Added `plot_zebra_curve` (#7), see pull request #8 and PR #9. Kept: `a[#1x]`."),
            _item("zebra curve", "ADDED `plot_zebra_curve` (#7),  see pull request #8 and PR #9. Kept: `a[#1x]`."),
            _item("Documentation", "Docs were updated."),
        ],
        "changed": [_item("Plots", "Fixed in (PR #5, #6) and nothing else.")],
        "fixed": [],
    }
    cleaned, actions = nc.postprocess(notes)
    assert cleaned["release_title"] == "Zebra Curves and More"
    assert cleaned["added"] == [_item("Zebra Curve", "Added `plot_zebra_curve`, see and. Kept: `a[#1x]`.")]
    assert cleaned["changed"] == [_item("Plots", "Fixed in and nothing else.")]
    assert actions == [
        "removed 5 pull request reference(s)",
        "dropped 1 bullet(s) of a left-out kind",
        "dropped 1 item(s) that repeat an earlier item",
    ]
    assert notes["added"][0]["text"].count("#") == 4  # the input is not modified
    assert nc.postprocess(cleaned) == (cleaned, [])


def test_an_item_is_deleted_only_when_it_repeats_another_one_word_for_word():
    """The same title and the same text is a repeat; the same title and the same function is another change."""
    notes = {
        **GOOD_NOTES,
        "added": [],
        "changed": [_item("Empty Input", "`plot_zebra_curve` accepts an empty list of values now.")],
        "fixed": [
            _item("Empty Input", "`mean_abs` returns 0 for an empty list instead of raising an error."),
            _item("Empty Input", "`plot_zebra_curve` no longer fails on an empty list, it plots nothing."),
            _item("Same Text", "The same words, with no function in them at all."),
            _item("Same Text", "The  same words, with no function in them at ALL."),
        ],
    }
    cleaned, actions = nc.postprocess(notes)
    assert [item["text"].split()[0] for item in cleaned["fixed"]] == ["`mean_abs`", "`plot_zebra_curve`", "The"]
    assert len(cleaned["changed"]) == 1
    assert actions == ["dropped 1 item(s) that repeat an earlier item"]


def test_items_that_only_look_alike_are_never_deleted_and_a_verbatim_copy_in_another_section_is():
    """The words two items share are a hint for the repair, not proof: nothing but an exact repeat is deleted."""
    changed = _item("Input Validation", "`mean_abs` rejects negative weights when validating input arrays.")
    fixed = _item("Input Validation", "`mean_abs` handles empty weights when validating input arrays.")
    notes = {**GOOD_NOTES, "added": [], "changed": [changed], "fixed": [fixed]}  # six of ten long words in common
    cleaned, actions = nc.postprocess(notes)
    assert (cleaned["changed"], cleaned["fixed"]) == ([changed], [fixed])
    assert not any("repeat" in action for action in actions)
    reworded = {
        **notes,
        "fixed": [_item("Input Validation", "`mean_abs` now rejects every negative weight with a ValueError.")],
    }
    assert len(nc.postprocess(reworded)[0]["fixed"]) == 1  # the same change in other words stays, for the reader
    copy = {**notes, "fixed": [_item("INPUT VALIDATION", changed["text"].upper())]}
    assert nc.postprocess(copy)[0]["fixed"] == []


def test_a_pull_request_number_in_a_title_does_not_make_a_repeat_a_different_item():
    """Titles that differ only by a pull request number, with one text, are one item: the cleanup cuts it."""
    text = "`mean_abs` now returns the mean absolute value of the weights."
    notes = {
        **GOOD_NOTES,
        "added": [],
        "changed": [_item("Mean Absolute Value (#7)", text), _item("Mean Absolute Value", text)],
        "fixed": [_item("Mean Absolute Value (#7)", "`mean_abs` no longer ignores the sample weights of the values.")],
    }
    cleaned, actions = nc.postprocess(notes)
    assert cleaned["changed"] == [_item("Mean Absolute Value", text)]
    assert [item["text"][:12] for item in cleaned["fixed"]] == ["`mean_abs` n"]  # another body: another item
    assert "dropped 1 item(s) that repeat an earlier item" in actions
    untouched = {**GOOD_NOTES, "fixed": [_item("Mean Absolute Value", text)]}
    merged, dropped = nc.merge_repair(untouched, {"added": [_item("Mean Absolute Value (#7)", text)]}, ["added"])
    assert (merged["added"], dropped) == ([], ["Mean Absolute Value"])  # cleaned first, then compared


def test_a_repair_never_removes_an_untouched_item_and_drops_only_a_rewritten_repeat_of_it():
    """The rewritten part is cleaned alone; an untouched part stays as it was, even if the rewrite uses its title."""
    notes = {
        **GOOD_NOTES,
        "added": [_item("Old Added", "Added `plot_zebra_curve`, the zebra curve of the values.")],
        "fixed": [_item("Mean Value", "`mean_abs` now returns the mean absolute value.")],
    }
    answer = {
        "added": [
            _item("Zebra Curve", "Added `plot_zebra_curve` and plots it (#9)."),
            _item("Mean Value", "`mean_abs` now returns the  mean absolute value (#3)."),  # a word-for-word repeat
            _item(
                "Mean Value", "Added the mean absolute value that `mean_abs` now returns."
            ),  # the same change, reworded
            _item("Mean Value", "Added the new `axis_color` option of `plot_zebra_curve`."),  # another change
        ]
    }
    merged, dropped = nc.merge_repair(notes, answer, ["added"])
    assert merged["fixed"] == notes["fixed"]  # untouched, word for word
    assert [item["text"][:12] for item in merged["added"]] == ["Added `plot_", "Added the me", "Added the ne"]
    assert "(#9)" not in merged["added"][0]["text"]  # the rewritten part is cleaned
    assert dropped == ["Mean Value"]
    assert merged["changed"] == notes["changed"]
    assert notes["added"][0]["title"] == "Old Added"  # the input is not modified


def test_an_item_that_the_cleanup_left_without_text_is_a_problem_for_its_section():
    """A body that was only pull request numbers is empty after the cleanup; the schema minimum is checked again."""
    notes = {**GOOD_NOTES, "changed": [_item("Zebra Tags", "(#1, #2, #3, #4, #5)")]}
    cleaned, _ = nc.postprocess(notes)
    assert cleaned["changed"][0]["text"] == ""
    (failed,) = [check for check in nc.verify_notes(cleaned, FACTS, PACK + " mean_abs") if not check.ok]
    assert failed.sections == ["changed"]
    assert failed.problems == ["too short: text of 'Zebra Tags' (0 characters, at least 20)"]
    assert failed.text.startswith("too short: text of 'Zebra Tags'")
    short_title = {**GOOD_NOTES, "release_title": "Zebra"}
    failed = [check for check in nc.verify_notes(short_title, FACTS, PACK + " mean_abs") if not check.ok]
    assert [check.sections for check in failed if check.text.startswith("too short")] == [["release_title"]]


def test_the_ci_facts_are_met_only_by_one_item_that_names_every_job():
    """Status words next to the tool names, with the Windows job in a second item, do not meet the CI fact."""
    terms = ["Static validation", "Dedup", "blocking", "advisory", "Windows"]
    ci = {"section": "changed", "text": "CI item, all in ONE item", "terms": terms, "same_item": True}
    facts = {**FACTS, "must_mention": [ci]}
    generic = {
        **GOOD_NOTES,
        "changed": [
            _item("CI Checks", "CI has blocking and advisory checks."),
            _item("Windows Job", "A Windows installer job was added."),
        ],
    }
    (failed,) = [check for check in nc.verify_notes(generic, facts, PACK + " mean_abs") if not check.ok]
    assert failed.sections == ["changed"]
    named = {
        **GOOD_NOTES,
        "changed": [
            _item("CI Checks", "Static validation is blocking, Dedup is advisory and a Windows job was added."),
        ],
    }
    assert _failed(nc.verify_notes(named, facts, PACK + " mean_abs")) == []


# ---------------------------------------------------------------- generator


def _generate(repo: Path, out: Path, *extra: str, host: str | None = None) -> int:
    args = ["--repo", str(repo), "--base", "1.0.0", "--head", "HEAD", "--package", "pkg", "--version", "1.1.0"]
    args += ["--date", "2026-11-21", "--out-dir", str(out), *extra]
    if host:
        args += ["--model", "fake:1b", "--host", host]
    return gc.main(args)


def test_version_comes_from_pyproject_and_loses_the_rc_suffix(tmp_path: Path):
    """The release version is read from pyproject.toml at the release ref, or from ``__version__``."""
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", "-b", "main", str(repo)], check=True)
    (repo / "pyproject.toml").write_text('[project]\nname = "x"\nversion = "1.10.0rc3"\n', encoding="utf-8")
    (repo / "pkg").mkdir()
    (repo / "pkg" / "__init__.py").write_text('__version__ = "2.5.1.dev1"\n', encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "add", "-A"], check=True)
    subprocess.run(
        ["git", "-C", str(repo), "-c", "user.name=T", "-c", "user.email=t@e.com", "commit", "-q", "-m", "x"], check=True
    )
    assert gc.default_version(repo, "HEAD", "pkg") == "1.10.0"
    (repo / "pyproject.toml").unlink()
    subprocess.run(["git", "-C", str(repo), "add", "-A"], check=True)
    subprocess.run(
        ["git", "-C", str(repo), "-c", "user.name=T", "-c", "user.email=t@e.com", "commit", "-q", "-m", "y"], check=True
    )
    assert gc.default_version(repo, "HEAD", "pkg") == "2.5.1"


def test_pack_budget_shrinks_with_the_window():
    """The pack gets what fits next to the answer and the instructions, up to the default size."""
    system = "x" * 7000
    assert gc.pack_budget(131072, 4096, system) == 16000
    assert gc.pack_budget(32768, 4096, system) == 16000
    assert gc.pack_budget(16384, 4096, system) < 16000
    assert gc.pack_budget(2048, 4096, system) == 1000


def test_an_explicit_pack_size_replaces_the_default_but_not_the_window_limit():
    """``--pack-tokens`` raises or lowers the default; the answer and the instructions still have to fit."""
    system = prompts.NOTES_SYSTEM
    assert gc.pack_budget(65536, 8192, system, 5000) == 5000
    assert gc.pack_budget(65536, 8192, system, 40000) == 40000
    assert gc.pack_budget(65536, 8192, system, 60000) < 60000
    assert gc.pack_budget(8192, 4096, system, 60000) < 4000


def test_pack_tokens_reaches_the_context_pack(release_repo: Path, tmp_path: Path):
    """The option sets the budget the pack is built for, and the report says which budget was used."""
    with fo.FakeOllama(fo.ScriptedModel(notes=GOOD_NOTES)) as server:
        assert _generate(release_repo, tmp_path / "a", "--pack-tokens", "12345", host=server.host) == 0
        assert _generate(release_repo, tmp_path / "b", host=server.host) == 0
    budgets = [
        json.loads((tmp_path / name / "run_report.json").read_text(encoding="utf-8"))["pack"]["budget"]
        for name in ("a", "b")
    ]
    assert budgets == [12345, gc.cp.DEFAULT_BUDGET_TOKENS]


def test_dry_run_sizes_the_prompt_without_a_model(
    release_repo: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    """``--dry-run`` needs no server and no model; it writes the pack and facts."""
    assert _generate(release_repo, tmp_path / "out", "--dry-run") == 0
    assert "dry run: prompt ~" in capsys.readouterr().out
    assert (tmp_path / "out" / "context_pack.md").read_text(encoding="utf-8").startswith("<release_context")
    assert "plot_zebra_curve" in (tmp_path / "out" / "facts.json").read_text(encoding="utf-8")


def test_the_generator_prints_the_changelog_and_writes_the_files(
    release_repo: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
):
    """One request with the pack attached; the log gets the release, the checks and the run numbers."""
    summary = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    with fo.FakeOllama(fo.ScriptedModel(notes=GOOD_NOTES)) as server:
        code = _generate(release_repo, tmp_path / "out", "--strict", host=server.host)
    out = capsys.readouterr().out
    assert code == 0
    assert out.index("===== RELEASE") < out.index("===== CHECKS") < out.index("===== RUN") < out.index("===== END")
    assert "Tag: v1.1.0" in out
    assert "Release title: Zebra Curves and Faster Statistics" in out
    assert "## [1.1.0] - 2026-11-21" in out
    assert "### Added\n\n- **Zebra Curve**: Added `plot_zebra_curve`" in out
    assert "### Fixed" in out
    assert "### Breaking Changes" not in out
    assert "WARN" not in out
    assert "model fake:1b, 1 model call(s); repair: not used (there is nothing to repair)" in out
    assert "cleaned by code: nothing to clean" in out
    assert "context window 32768 requested, loaded 32768" in out
    assert len(server.requests) == 1
    request = server.requests[0]
    assert "tools" not in request
    assert request["think"] is False  # the default is thinking off
    assert request["options"]["num_predict"] == gc.DEFAULT_NUM_PREDICT
    assert request["format"] == prompts.NOTES_SCHEMA
    assert request["options"]["num_ctx"] == 32768
    assert request["messages"][0]["content"] == prompts.NOTES_SYSTEM
    assert "Write the CHANGELOG section for version 1.1.0." in request["messages"][1]["content"]
    assert "<release_context" in request["messages"][1]["content"]
    files = {path.name for path in (tmp_path / "out").iterdir()}
    assert {"changelog.md", "notes.json", "run_report.json", "context_pack.md", "facts.json"} <= files
    assert "notes_as_written.json" in files
    report = json.loads((tmp_path / "out" / "run_report.json").read_text(encoding="utf-8"))
    assert report["stage"] == "final"
    assert report["repair"]["attempted"] is False
    assert report["server"]["capabilities"] == ["completion", "thinking"]
    assert report["context_window_full"] is False
    assert (tmp_path / "out" / "changelog.md").read_text(encoding="utf-8").startswith("## [1.1.0] - 2026-11-21")
    assert summary.read_text(encoding="utf-8").startswith("### Release notes draft for v1.1.0")


def test_threads_and_server_settings_are_sent_and_recorded_without_leaking_other_variables(
    release_repo: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
):
    """The thread count reaches the model; only the known Ollama settings are recorded, never other variables."""
    monkeypatch.setenv("OLLAMA_FLASH_ATTENTION", "1")
    monkeypatch.setenv("OLLAMA_KV_CACHE_TYPE", "q8_0")
    monkeypatch.setenv("OLLAMA_API_KEY", "super-secret-value")
    with fo.FakeOllama(fo.ScriptedModel(notes=GOOD_NOTES)) as server:
        _generate(release_repo, tmp_path / "out", "--num-thread", "4", host=server.host)
    out = capsys.readouterr().out
    assert server.requests[0]["options"]["num_thread"] == 4
    report_text = (tmp_path / "out" / "run_report.json").read_text(encoding="utf-8")
    report = json.loads(report_text)
    assert report["options"]["num_thread"] == 4
    assert report["server_settings"] == {"OLLAMA_FLASH_ATTENTION": "1", "OLLAMA_KV_CACHE_TYPE": "q8_0"}
    assert "threads 4" in out
    assert "OLLAMA_KV_CACHE_TYPE" in out
    assert "super-secret-value" not in report_text + out


def test_threads_are_left_to_ollama_by_default(release_repo: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    """Without --num-thread nothing is sent and the log says so."""
    with fo.FakeOllama(fo.ScriptedModel(notes=GOOD_NOTES)) as server:
        _generate(release_repo, tmp_path / "out", host=server.host)
    assert "num_thread" not in server.requests[0]["options"]
    assert "threads left to Ollama" in capsys.readouterr().out


def test_invented_names_warn_and_strict_turns_the_warning_into_an_exit_code(
    release_repo: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    """A name that is not in the context is a WARN in the log; ``--strict`` makes it exit code 3."""
    invented = {
        **GOOD_NOTES,
        "added": [{"title": "Unicorn", "text": "Added `plot_zebra_curve` and `plot_unicorn` for horses."}],
    }
    with fo.FakeOllama(fo.ScriptedModel(notes=invented)) as server:
        assert _generate(release_repo, tmp_path / "a", host=server.host) == 0
        assert "WARN names not found in the context: plot_unicorn" in capsys.readouterr().out
        assert _generate(release_repo, tmp_path / "b", "--strict", host=server.host) == 3


def test_the_window_full_warning_appears_when_the_prompt_fills_the_context(
    release_repo: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    """A prompt that reaches the window is flagged, because Ollama may have dropped the start of it."""
    with fo.FakeOllama(fo.ScriptedModel(notes=GOOD_NOTES, prompt_tokens_override=32768)) as server:
        _generate(release_repo, tmp_path / "out", host=server.host)
    assert "WINDOW FULL" in capsys.readouterr().out


def test_setup_errors_return_exit_code_2(release_repo: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    """No tag, an unknown model and an unreachable server are setup errors, not crashes."""
    empty = tmp_path / "empty"
    empty.mkdir()
    subprocess.run(["git", "init", "-q", str(empty)], check=True)
    assert gc.main(["--repo", str(empty), "--model", "fake:1b", "--out-dir", str(tmp_path / "b")]) == 2
    assert "no release tag" in capsys.readouterr().err
    with fo.FakeOllama(fo.ScriptedModel(), models=("other:7b",)) as server:
        assert _generate(release_repo, tmp_path / "c", host=server.host) == 2
        assert "not available" in capsys.readouterr().err
    assert _generate(release_repo, tmp_path / "d", host=server.host) == 2
    assert "Cannot reach Ollama" in capsys.readouterr().err


def test_a_folder_that_is_not_a_repository_is_a_setup_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    """Looking for the newest tag runs git; its failure is an error message and exit code 2, not a traceback."""
    folder = tmp_path / "plain"
    folder.mkdir()
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path))  # never find a repository above the temp folder
    assert gc.main(["--repo", str(folder), "--model", "fake:1b", "--out-dir", str(tmp_path / "out")]) == 2
    assert "error: git tag --list failed" in capsys.readouterr().err


def test_a_model_that_never_returns_valid_json_gives_exit_code_1(
    release_repo: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    """Two invalid answers end the run with a clear message and exit code 1."""
    with fo.FakeOllama(lambda payload, server: fo.reply("I cannot do that.")) as server:
        assert _generate(release_repo, tmp_path / "out", host=server.host) == 1
    assert "no valid JSON" in capsys.readouterr().err


# ---------------------------------------------------------------- repair

INVENTED = {
    **GOOD_NOTES,
    "added": [_item("Unicorn", "Added `plot_zebra_curve` and `plot_unicorn` for horses.")],
}
REPAIRED = {"added": [_item("Zebra Curve", "Added `plot_zebra_curve`, which plots the zebra curve.")]}


def test_the_repair_rewrites_only_the_failed_parts_and_the_draft_is_saved_before_it_starts(
    release_repo: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    """One extra request: the same prompt, the draft as the model's answer, the problems; the result is kept."""
    out = tmp_path / "out"
    seen: dict[str, str] = {}
    model = fo.ScriptedModel(notes=INVENTED, repair=REPAIRED)

    def watching(payload: dict, server: fo.FakeOllama) -> dict:
        if len(payload["messages"]) == 4:  # the repair request: the draft must be on disk by now
            seen["draft"] = (out / "changelog.md").read_text(encoding="utf-8")
            seen["stage"] = json.loads((out / "run_report.json").read_text(encoding="utf-8"))["stage"]
        return model(payload, server)

    with fo.FakeOllama(watching) as server:
        code = _generate(release_repo, out, "--strict", host=server.host)
    printed = capsys.readouterr()
    assert code == 0
    assert len(server.requests) == 2
    first, second = server.requests
    assert second["messages"][:2] == first["messages"]  # same start: a prompt cache can be reused
    assert [message["role"] for message in second["messages"]] == ["system", "user", "assistant", "user"]
    assert json.loads(second["messages"][2]["content"]) == INVENTED
    assert "`plot_unicorn` is not in the context" in second["messages"][3]["content"]
    assert "Rewrite only these parts of the notes: added." in second["messages"][3]["content"]
    assert second["format"] == prompts.repair_schema(["added"])
    assert "plot_unicorn" in seen["draft"]
    assert seen["stage"] == "draft"
    final = (out / "changelog.md").read_text(encoding="utf-8")
    assert "plot_unicorn" not in final
    assert "- **Zebra Curve**: Added `plot_zebra_curve`, which plots the zebra curve." in final
    assert "- **Mean Absolute Value**" in final  # the part that was fine is untouched
    assert "WARN" not in printed.out
    assert "repair: accepted (problems 1 -> 0)" in printed.out
    assert "[repair] rewriting added to fix 1 problem(s)" in printed.err
    report = json.loads((out / "run_report.json").read_text(encoding="utf-8"))
    assert report["stage"] == "final"
    assert report["repair"]["accepted"] is True
    assert (report["repair"]["parts"], report["repair"]["problems_before"]) == (["added"], 1)
    assert report["usage"]["calls"] == 2
    written = json.loads((out / "notes_as_written.json").read_text(encoding="utf-8"))
    assert written == INVENTED  # what the model wrote first is kept for comparison


def test_a_repair_that_does_not_help_is_not_used(
    release_repo: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    """When the checks still find as many problems after the rewrite, the draft stays."""
    with fo.FakeOllama(fo.ScriptedModel(notes=INVENTED, repair=INVENTED)) as server:
        code = _generate(release_repo, tmp_path / "out", host=server.host)
    out = capsys.readouterr().out
    assert code == 0
    assert len(server.requests) == 2
    assert "WARN names not found in the context: plot_unicorn" in out
    assert "repair: not used (the checks find 1 problem(s) after the rewrite, 1 before; the draft is kept)" in out
    report = json.loads((tmp_path / "out" / "run_report.json").read_text(encoding="utf-8"))
    assert (report["repair"]["attempted"], report["repair"]["accepted"]) == (True, False)
    assert "plot_unicorn" in (tmp_path / "out" / "changelog.md").read_text(encoding="utf-8")


def test_a_repair_that_makes_things_worse_is_not_used(release_repo: Path, tmp_path: Path):
    """A rewrite that removes the new symbol from the notes trades one problem for another and is dropped."""
    worse = {"added": [_item("Nothing", "Added `plot_unicorn` only.")]}
    with fo.FakeOllama(fo.ScriptedModel(notes=INVENTED, repair=worse)) as server:
        assert _generate(release_repo, tmp_path / "out", host=server.host) == 0
    report = json.loads((tmp_path / "out" / "run_report.json").read_text(encoding="utf-8"))
    assert report["repair"]["accepted"] is False
    assert report["repair"]["problems_after"] == 2
    assert "Unicorn" in (tmp_path / "out" / "changelog.md").read_text(encoding="utf-8")


def test_the_repair_can_be_switched_off_and_is_not_asked_when_the_notes_are_fine(
    release_repo: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    """``--no-repair`` keeps a single request; good notes need no repair either."""
    with fo.FakeOllama(fo.ScriptedModel(notes=INVENTED, repair=REPAIRED)) as server:
        assert _generate(release_repo, tmp_path / "a", "--no-repair", host=server.host) == 0
        assert len(server.requests) == 1
    assert "repair: not used (switched off)" in capsys.readouterr().out
    with fo.FakeOllama(fo.ScriptedModel(notes=GOOD_NOTES)) as server:
        assert _generate(release_repo, tmp_path / "b", host=server.host) == 0
        assert len(server.requests) == 1


def test_the_draft_is_cleaned_by_code_before_it_is_checked(
    release_repo: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    """Pull request numbers and a left-out bullet never reach the printed notes, and the log says what was cleaned."""
    dirty = {
        **GOOD_NOTES,
        "added": [_item("Zebra Curve", "Added `plot_zebra_curve` (#7), which plots the zebra curve.")],
        "changed": [_item("Documentation", "The docs were updated for this release.")],
    }
    with fo.FakeOllama(fo.ScriptedModel(notes=dirty)) as server:
        assert _generate(release_repo, tmp_path / "out", "--strict", host=server.host) == 0
    out = capsys.readouterr().out
    assert "#7" not in out
    assert "Documentation" not in out
    assert "cleaned by code: removed 1 pull request reference(s), dropped 1 bullet(s) of a left-out kind" in out
    assert json.loads((tmp_path / "out" / "notes_as_written.json").read_text(encoding="utf-8"))["changed"] == [
        _item("Documentation", "The docs were updated for this release.")
    ]


def _client_with_draft_time(host: str, seconds: float = 100.0, num_ctx: int = 32768) -> lc.OllamaClient:
    client = lc.OllamaClient("fake:1b", host=host, num_ctx=num_ctx, num_predict=4096)
    client.usage.seconds = seconds
    return client


def _failed_checks() -> list[nc.Check]:
    return nc.verify_notes(INVENTED, FACTS, PACK + " mean_abs")


@pytest.mark.parametrize(
    ("seconds_left", "num_ctx", "prompt_tokens", "reason"),
    [
        (99.0, 32768, 1000, "99 s are left of the time limit and the draft took 100 s"),
        (500.0, 32768, 30000, "do not fit in the context window"),
    ],
    ids=["no time", "no room"],
)
def test_the_repair_is_skipped_without_time_or_room_and_keeps_the_draft(
    seconds_left: float, num_ctx: int, prompt_tokens: int, reason: str
):
    """The check needs about as much time as the draft took, and room in the window for the whole conversation."""
    checks = _failed_checks()
    with fo.FakeOllama(fo.ScriptedModel(notes=INVENTED, repair=REPAIRED)) as server:
        client = _client_with_draft_time(server.host, num_ctx=num_ctx)
        notes, kept, report = gc.repair_notes(
            client,
            prompts.NOTES_SYSTEM,
            "user",
            INVENTED,
            checks,
            FACTS,
            PACK,
            draft_prompt_tokens=prompt_tokens,
            deadline=time.monotonic() + seconds_left,
            log=lambda message: None,
        )
        assert server.requests == []
    assert notes is INVENTED
    assert kept is checks
    assert report["attempted"] is False
    assert reason in report["reason"]


def test_the_repair_keeps_the_draft_when_the_model_gives_no_valid_answer():
    """An answer that is not JSON is an error of the repair request only: the draft is the result."""
    checks = _failed_checks()
    with fo.FakeOllama(lambda payload, server: fo.reply("sorry, no")) as server:
        notes, kept, report = gc.repair_notes(
            _client_with_draft_time(server.host),
            prompts.NOTES_SYSTEM,
            "user",
            INVENTED,
            checks,
            FACTS,
            PACK,
            draft_prompt_tokens=1000,
            deadline=time.monotonic() + 5000.0,
            log=lambda message: None,
        )
    assert (notes, kept) == (INVENTED, checks)
    assert report["attempted"] is True
    assert report["accepted"] is False
    assert "the model gave no valid answer" in report["reason"]


def test_the_repair_gets_the_time_that_is_left_as_its_timeout():
    """The request may wait at most for what remains of the allowance of the run; the client keeps its own timeout."""
    with fo.FakeOllama(fo.ScriptedModel(notes=INVENTED, repair=REPAIRED)) as server:
        client = _client_with_draft_time(server.host)
        default = client.timeout
        seen: list[float | None] = []
        real = client._request  # noqa: SLF001

        def spy(path, payload=None, *, timeout=None):
            seen.append(timeout)
            return real(path, payload, timeout=timeout)

        client._request = spy  # noqa: SLF001
        notes, _, report = gc.repair_notes(
            client,
            prompts.NOTES_SYSTEM,
            "user",
            INVENTED,
            _failed_checks(),
            FACTS,
            PACK + " mean_abs",
            draft_prompt_tokens=1000,
            deadline=time.monotonic() + 1234.5,
            log=lambda message: None,
        )
    assert len(seen) == 1
    assert seen[0] is not None
    assert 1200 < seen[0] <= 1234.5
    assert client.timeout == default
    assert report["accepted"] is True
    assert notes["added"] == REPAIRED["added"]


def test_the_repair_works_within_the_deadline_of_the_draft_and_does_not_start_a_new_one():
    """The repair is given the one deadline of the run and hands it on as it is, not as a new one that starts now."""
    deadline = time.monotonic() + 1000.0
    seen: list[float | None] = []
    with fo.FakeOllama(fo.ScriptedModel(notes=INVENTED, repair=REPAIRED)) as server:
        client = _client_with_draft_time(server.host)
        real = client.chat_json_messages

        def spy(messages, schema, **kwargs):
            seen.append(kwargs.get("deadline"))
            return real(messages, schema, **kwargs)

        client.chat_json_messages = spy
        gc.repair_notes(
            client,
            prompts.NOTES_SYSTEM,
            "user",
            INVENTED,
            _failed_checks(),
            FACTS,
            PACK + " mean_abs",
            draft_prompt_tokens=1000,
            deadline=deadline,
            log=lambda message: None,
        )
    assert seen == [deadline]


def test_a_repair_whose_deadline_has_passed_is_skipped():
    """The time left is the deadline minus now: with none left the draft is kept and no request is sent."""
    checks = _failed_checks()
    with fo.FakeOllama(fo.ScriptedModel(notes=INVENTED, repair=REPAIRED)) as server:
        notes, kept, report = gc.repair_notes(
            _client_with_draft_time(server.host),
            prompts.NOTES_SYSTEM,
            "user",
            INVENTED,
            checks,
            FACTS,
            PACK,
            draft_prompt_tokens=1000,
            deadline=time.monotonic() - 5.0,
            log=lambda message: None,
        )
        assert server.requests == []
    assert (notes, kept, report["attempted"]) == (INVENTED, checks, False)


def test_a_repair_of_the_title_and_a_section_gets_both_scripted_replacements():
    """The fake tells a repair request from the draft request by its phase, whatever the parts are that it asks for."""
    repair = {"release_title": "Zebra Curves and Quicker Statistics", "added": REPAIRED["added"]}
    checks = [
        nc.Check(False, "two parts", ["a problem with the title", "a problem with added"], ["release_title", "added"])
    ]
    with fo.FakeOllama(fo.ScriptedModel(notes=GOOD_NOTES, repair=repair)) as server:
        notes, _, report = gc.repair_notes(
            _client_with_draft_time(server.host),
            prompts.NOTES_SYSTEM,
            "user",
            GOOD_NOTES,
            checks,
            FACTS,
            PACK + " mean_abs",
            draft_prompt_tokens=1000,
            deadline=time.monotonic() + 5000.0,
            log=lambda message: None,
        )
    assert report["parts"] == ["release_title", "added"]
    assert report["accepted"] is True
    assert notes["release_title"] == repair["release_title"]
    assert notes["added"] == repair["added"]
    assert notes["fixed"] == GOOD_NOTES["fixed"]


def test_a_repair_that_breaks_a_passing_check_is_not_used_even_when_it_has_fewer_problems():
    """Two missing facts are fixed, but the rewrite names a function that does not exist: the draft is kept."""
    facts = {
        **FACTS,
        "must_mention": [
            {"section": "changed", "text": "alpha fact", "terms": ["alpha"], "same_item": False},
            {"section": "changed", "text": "beta fact", "terms": ["beta"], "same_item": False},
        ],
    }
    pack = PACK + " mean_abs"
    checks = nc.verify_notes(GOOD_NOTES, facts, pack)
    assert nc.problem_count(checks) == 2
    repair = {"changed": [_item("Alpha Beta", "The `plot_unicorn` helper handles alpha and beta now.")]}
    with fo.FakeOllama(fo.ScriptedModel(notes=GOOD_NOTES, repair=repair)) as server:
        notes, kept, report = gc.repair_notes(
            _client_with_draft_time(server.host),
            prompts.NOTES_SYSTEM,
            "user",
            GOOD_NOTES,
            checks,
            facts,
            pack,
            draft_prompt_tokens=1000,
            deadline=time.monotonic() + 5000.0,
            log=lambda message: None,
        )
    assert report["problems_after"] == 1  # fewer than before: the count alone would have accepted it
    assert report["accepted"] is False
    assert report["reason"].startswith("the rewrite breaks a check that passed in the draft")
    assert (notes, kept) == (GOOD_NOTES, checks)
