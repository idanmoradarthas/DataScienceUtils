"""Consistency checks between pyproject.toml, the conda recipe and the CI matrix.

pyproject.toml is the single source of truth for the version, the supported Python versions and the runtime
dependencies. These tests fail when the conda recipe drifts away from it. (The conda release workflow reads the
Python versions to build from the classifiers itself; its own tests are in test_conda_publish.py.)
"""

import importlib.util
import re
import sys
import tomllib
from pathlib import Path

import pytest

import ds_utils

REPO_ROOT = Path(__file__).resolve().parent.parent
PYPROJECT = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
META_YAML = (REPO_ROOT / "data-science-utils" / "meta.yaml").read_text(encoding="utf-8")
CI_SCOPE = (REPO_ROOT / ".github" / "ci_scope.py").read_text(encoding="utf-8")


def _normalize(spec: str) -> str:
    """Remove all whitespace so that 'python >=3.11' and 'python>=3.11' compare equal."""
    return re.sub(r"\s+", "", spec)


def _meta_requirements(section: str) -> list[str]:
    """Return the normalized entries of requirements/<section> in meta.yaml."""
    entries: list[str] = []
    in_requirements = False
    in_section = False
    for line in META_YAML.splitlines():
        if re.match(r"^requirements:\s*$", line):
            in_requirements = True
            continue
        if in_requirements and re.match(r"^\S", line):
            break
        if not in_requirements:
            continue
        header = re.match(r"^  (\w+):\s*$", line)
        if header:
            in_section = header.group(1) == section
            continue
        item = re.match(r"^    - (.+?)\s*$", line)
        if in_section and item:
            entries.append(_normalize(item.group(1)))
    return entries


def _meta_version() -> str:
    match = re.search(r'^  version:\s*"([^"]+)"', META_YAML, re.MULTILINE)
    assert match, "version not found in data-science-utils/meta.yaml"
    return match.group(1)


def _classifier_python_versions() -> list[str]:
    versions = []
    for classifier in PYPROJECT["project"]["classifiers"]:
        match = re.fullmatch(r"Programming Language :: Python :: (3\.\d+)", classifier)
        if match:
            versions.append(match.group(1))
    return sorted(versions, key=lambda v: int(v.split(".")[1]))


def test_version_is_identical_in_pyproject_conda_recipe_and_package():
    """The version lives in pyproject.toml; the conda recipe and the imported package must report the same one."""
    project_version = PYPROJECT["project"]["version"]
    assert _meta_version() == project_version, "data-science-utils/meta.yaml version differs from pyproject.toml"
    assert ds_utils.__version__ == project_version, (
        "ds_utils.__version__ differs from pyproject.toml; re-install the package (uv sync) after bumping the version"
    )


def test_pyproject_does_not_use_a_dynamic_version():
    """uv_build needs a static version, so a leftover dynamic version entry would break the build."""
    assert "version" not in PYPROJECT["project"].get("dynamic", [])
    assert PYPROJECT["build-system"]["build-backend"] == "uv_build"


def test_requires_python_matches_the_oldest_classifier():
    """requires-python must start at the oldest Python version that is advertised in the classifiers."""
    versions = _classifier_python_versions()
    assert versions, "no 'Programming Language :: Python :: 3.x' classifiers found"
    assert PYPROJECT["project"]["requires-python"] == f">={versions[0]}"


def test_conda_recipe_run_python_constraint_matches_requires_python():
    """The installed package must not allow Python versions that pyproject.toml excludes."""
    expected = _normalize("python" + PYPROJECT["project"]["requires-python"])
    assert expected in _meta_requirements("run"), f"meta.yaml requirements/run must contain '{expected}'"


def test_conda_recipe_host_python_is_unconstrained_so_conda_build_inserts_the_variant():
    """conda-build only inserts the --python variant (the conda release workflow) for a bare 'python' host requirement.

    A constraint such as 'python >=3.11' disables that substitution, so a '--python 3.11' build would be
    solved against the newest Python and produce a package that does not match its py311 build string.
    """
    assert "python" in _meta_requirements("host")


def _conda_name(requirement: str) -> str:
    """Convert a PyPI requirement such as 'uv_build>=0.13.8,<0.14' to its conda spelling 'uv-build>=0.13.8,<0.14'."""
    name, rest = re.match(r"([A-Za-z0-9_.-]+)(.*)", _normalize(requirement)).groups()
    return name.replace("_", "-").lower() + rest


def test_conda_recipe_host_contains_the_build_backend_of_pyproject():
    """conda-build disables pip's build isolation and PyPI access, so the backend must come from the host env."""
    expected = {_conda_name(req) for req in PYPROJECT["build-system"]["requires"]}
    assert expected <= {_normalize(entry) for entry in _meta_requirements("host")}


@pytest.mark.parametrize("section", ["host", "run"])
def test_conda_recipe_dependencies_match_pyproject(section):
    """Every runtime dependency of pyproject.toml appears, with the same specifier, in the conda recipe."""
    expected = {_normalize(dep) for dep in PYPROJECT["project"]["dependencies"]}
    build_requirements = {_conda_name(req) for req in PYPROJECT["build-system"]["requires"]}
    actual = {
        entry
        for entry in _meta_requirements(section)
        if not entry.startswith(("python", "pip")) and entry not in build_requirements
    }
    assert actual == expected, (
        f"meta.yaml requirements/{section} differs from pyproject.toml dependencies; "
        f"missing: {sorted(expected - actual)}, unexpected: {sorted(actual - expected)}"
    )


def test_docs_version_falls_back_to_pyproject_when_the_package_is_not_installed(monkeypatch):
    """docs/source/conf.py must not publish 'unknown' when ds_utils is importable but not installed."""
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setattr(ds_utils, "__version__", "unknown")
    spec = importlib.util.spec_from_file_location("docs_conf_under_test", REPO_ROOT / "docs" / "source" / "conf.py")
    conf = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(conf)
    assert conf.get_version() == PYPROJECT["project"]["version"]


def test_ci_test_matrix_covers_the_classifier_python_versions():
    """The full test matrix in .github/ci_scope.py must cover the classifier Python versions.

    The Build workflow builds its matrix dynamically from ci_scope.py, so that
    script, not test.yml, is where the Python versions are listed.
    """
    match = re.search(r"_PYTHON_VERSIONS = \(([^)]+)\)", CI_SCOPE)
    assert match, "_PYTHON_VERSIONS not found in .github/ci_scope.py"
    matrix = [value.strip().strip("\"'") for value in match.group(1).split(",") if value.strip()]
    assert matrix == _classifier_python_versions()


def test_py_typed_marker_and_classifier():
    """The package ships a py.typed marker and advertises it."""
    assert (REPO_ROOT / "ds_utils" / "py.typed").is_file()
    assert "Typing :: Typed" in PYPROJECT["project"]["classifiers"]
