"""Tests for .github/ci_scope.py, the classifier that scopes CI jobs by changed files."""

import importlib.util
import json
import re
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("ci_scope", REPO_ROOT / ".github" / "ci_scope.py")
ci_scope = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ci_scope)


def _flags(scope):
    return (
        scope["test_mode"],
        scope["run_skills_scripts"],
        scope["run_installer_windows"],
        scope["run_tier1"],
        scope["run_docs"],
    )


@pytest.mark.parametrize(
    ("changed", "expected"),
    [
        # docs only: no tests, no skills, docs build
        (["docs/source/index.rst"], ("skip", False, False, False, True)),
        ([".readthedocs.yaml"], ("skip", False, False, False, True)),
        (["requirements-docs.txt"], ("skip", False, False, False, True)),
        # package code: full matrix and docs (autodoc reads the code)
        (["ds_utils/metrics.py"], ("full", False, False, False, True)),
        # tests only: full matrix, nothing else
        (["tests/test_strings.py"], ("full", False, False, False, False)),
        ([".coveragerc"], ("full", False, False, False, False)),
        # installer tests also exercise the skills scripts and Windows installer
        (["tests/test_installer.sh"], ("full", True, True, False, False)),
        (["tests/test_evaluator.sh"], ("full", True, True, False, False)),
        # skills: single cell plus skills jobs and Tier 1
        (["skills/metrics/SKILL.md"], ("single", True, True, True, False)),
        (["eval-skills.sh"], ("single", True, True, True, False)),
        (["requirements-skills.txt"], ("single", True, True, True, False)),
        # installers: single cell plus skills jobs, no Tier 1
        (["install.sh"], ("single", True, True, False, False)),
        (["install.ps1"], ("single", True, True, False, False)),
        # packaging metadata: full matrix and docs
        (["README.md"], ("full", False, False, False, True)),
        (["LICENSE"], ("full", False, False, False, True)),
        (["MANIFEST.in"], ("full", False, False, False, True)),
        (["data-science-utils/meta.yaml"], ("full", False, False, False, True)),
        # changelog and other root files: lint only, which always runs
        (["CHANGELOG.md"], ("skip", False, False, False, False)),
        ([".gitignore"], ("skip", False, False, False, False)),
    ],
)
def test_classify_single_change(changed, expected):
    """Each change type maps to exactly the jobs it needs."""
    assert _flags(ci_scope.classify(changed)) == expected


@pytest.mark.parametrize("changed", [[".github/workflows/test.yml"], [".github/ci_scope.py"], ["pyproject.toml"]])
def test_shared_infrastructure_runs_everything(changed):
    """CI itself and pyproject.toml touch everything, so every job runs."""
    assert _flags(ci_scope.classify(changed)) == ("full", True, True, True, True)


def test_union_of_changes():
    """Combined changes union their jobs, and the strongest test mode wins."""
    scope = ci_scope.classify(["docs/source/index.rst", "skills/metrics/SKILL.md"])
    assert _flags(scope) == ("single", True, True, True, True)

    scope = ci_scope.classify(["skills/metrics/SKILL.md", "ds_utils/metrics.py"])
    assert _flags(scope) == ("full", True, True, True, True)

    scope = ci_scope.classify(["CHANGELOG.md", "docs/source/index.rst"])
    assert _flags(scope) == ("skip", False, False, False, True)


def test_empty_and_unknown_run_everything():
    """An empty diff, an unknown base, and an unrecognized path all fail safe to everything."""
    assert _flags(ci_scope.classify([])) == ("full", True, True, True, True)
    assert _flags(ci_scope.classify(["some_new_dir/module.py"])) == ("full", True, True, True, True)
    assert _flags(ci_scope.compute_scope("0" * 40, "HEAD", repo_root=REPO_ROOT)) == (
        "full",
        True,
        True,
        True,
        True,
    )
    assert _flags(ci_scope.compute_scope("not-a-real-revision", "HEAD", repo_root=REPO_ROOT)) == (
        "full",
        True,
        True,
        True,
        True,
    )


def test_full_matrix_is_twelve_cells_with_coverage_and_mpl():
    """The full matrix is 3 operating systems x 4 Python versions, all with coverage and image comparison."""
    matrix = ci_scope.classify(["ds_utils/metrics.py"])["test_matrix"]
    assert len(matrix) == 12
    assert {(cell["os"], cell["python-version"]) for cell in matrix} == {
        (os_name, version)
        for os_name in ("ubuntu-latest", "windows-latest", "macos-latest")
        for version in ("3.11", "3.12", "3.13", "3.14")
    }
    assert all(cell["coverage"] and cell["mpl"] for cell in matrix)


def test_single_matrix_is_one_cell_without_coverage_or_mpl():
    """The single cell is ubuntu/Python 3.13 with neither coverage nor image comparison."""
    matrix = ci_scope.classify(["skills/metrics/SKILL.md"])["test_matrix"]
    assert matrix == [{"os": "ubuntu-latest", "python-version": "3.13", "coverage": False, "mpl": False}]


def test_skip_matrix_is_empty():
    """A skipped test job gets an empty matrix; the workflow also gates on test_mode."""
    assert ci_scope.classify(["docs/source/index.rst"])["test_matrix"] == []


def test_workflow_fallback_matrix_matches_classifier():
    """The inline fallback in test.yml must build the same full matrix as ci_scope.

    The fallback runs only when ci_scope.py itself cannot start (deleted or syntax
    error), so it cannot import the constants; this test keeps the copies in sync.
    """
    workflow = (REPO_ROOT / ".github" / "workflows" / "test.yml").read_text(encoding="utf-8")
    fallback = re.search(r"test_matrix=.*", workflow).group(0)
    sequences = re.findall(r"for \w+ in \(([^)]*)\)", fallback)
    assert len(sequences) == 2, fallback
    fallback_os = re.findall(r'"([^"]+)"', sequences[0])
    fallback_python = re.findall(r'"([^"]+)"', sequences[1])
    assert fallback_os == list(ci_scope._OPERATING_SYSTEMS)
    assert fallback_python == list(ci_scope._PYTHON_VERSIONS)
    assert '"coverage": True, "mpl": True' in fallback
    for key in ("test_mode=full", "run_skills_scripts=true", "run_installer_windows=true", "run_docs=true"):
        assert key in workflow
    tier1 = (REPO_ROOT / ".github" / "workflows" / "skills-tier1-pr.yml").read_text(encoding="utf-8")
    assert "run_tier1=true" in tier1


def _yaml_scalar(value):
    """Decode a one-line YAML scalar: quoted forms and trailing comments."""
    value = value.strip()
    if value[:1] == '"':
        return json.JSONDecoder().raw_decode(value)[0]
    if value[:1] == "'":
        chars, index = [], 1
        while index < len(value):
            if value[index] == "'":
                if value[index + 1 : index + 2] == "'":
                    chars.append("'")
                    index += 2
                    continue
                break
            chars.append(value[index])
            index += 1
        return "".join(chars)
    return value.split(" #", 1)[0].strip()


def test_scope_job_names_are_unique_across_workflows():
    """Each workflow's scope job needs its own check name.

    Required status checks are matched by name, so Build and Tier 1 reporting
    the same scope check name would make the result ambiguous.
    """
    names = []
    for workflow_name in ("test.yml", "skills-tier1-pr.yml"):
        workflow = (REPO_ROOT / ".github" / "workflows" / workflow_name).read_text(encoding="utf-8")
        scope_names = []
        for line in workflow.splitlines():
            if "Determine" not in line or "scope" not in line:
                continue
            scope_names.append(_yaml_scalar(line.split("name:", 1)[1]))
        assert len(scope_names) == 1, workflow_name
        names.extend(scope_names)
    assert len(set(names)) == len(names), names


@pytest.mark.parametrize(
    "declaration",
    [
        "Determine Tier 1 scope",
        "Determine Tier 1 scope # required check",
        '"Determine Tier 1 scope"',
        '"Determine Tier\\u00201 scope"',
        "'Determine Tier 1 scope'",
    ],
)
def test_yaml_scalar_decodes_equivalent_names(declaration):
    """Equivalent YAML spellings of one name decode identically."""
    assert _yaml_scalar(declaration) == "Determine Tier 1 scope"


def test_yaml_scalar_decodes_doubled_apostrophe():
    """A doubled apostrophe inside single quotes decodes to one."""
    assert _yaml_scalar("'Determine Tier 1''s scope'") == "Determine Tier 1's scope"
