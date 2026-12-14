"""Tests for ``.github/release/conda_publish.py``: what the conda workflow builds, uploads and finds on the channel.

The packages in these tests are real conda packages in miniature (a ``.tar.bz2`` with ``info/index.json``, which is
what the checks read), so no conda, no network and no channel is needed.
"""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile
import tomllib

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / ".github" / "release"))
import conda_publish as cp  # noqa: E402
from release_files import ReleaseFilesError  # noqa: E402

PACKAGE = "data-science-utils"
VERSION = "1.10.0"
# The platforms that ``conda convert --platform all`` makes (conda-build 26.9.1).
PLATFORMS = (
    "linux-32",
    "linux-64",
    "linux-aarch64",
    "linux-armv6l",
    "linux-armv7l",
    "linux-ppc64",
    "linux-ppc64le",
    "linux-s390x",
    "osx-64",
    "osx-arm64",
    "win-32",
    "win-64",
    "win-arm64",
)
PYPROJECT_TEXT = """\
[project]
name = "data_science_utils"
version = "{version}"
classifiers = [
    "Programming Language :: Python :: 3 :: Only",
    "Programming Language :: Python :: 3.9",
    "Programming Language :: Python :: 3.10",
    "Programming Language :: Python :: 3.11",
    "Programming Language :: Python :: Implementation :: CPython",
    "License :: OSI Approved :: MIT License",
]
"""
RECIPE_TEXT = """\
package:
  name: {name}
  version: "{version}"

source:
  path: ../
"""


def make_package(root: Path, platform: str, python: str = "3.14", number: int = 0, **changes: object) -> Path:
    """Write a package of one platform as ``conda build`` and ``conda convert`` leave it; ``changes`` edit its index."""
    tag = "py" + python.replace(".", "")
    major, minor = python.split(".")
    index = {
        "name": PACKAGE,
        "version": VERSION,
        "build": f"{tag}_{number}",
        "build_number": number,
        "subdir": platform,
        "depends": [f"python >={python},<{major}.{int(minor) + 1}.0a0", "numpy >=1.26.3"],
    }
    index.update(changes)
    folder = root / platform
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{PACKAGE}-{VERSION}-{tag}_{number}.tar.bz2"
    payload = json.dumps(index).encode()
    with tarfile.open(path, "w:bz2") as archive:
        member = tarfile.TarInfo("info/index.json")
        member.size = len(payload)
        archive.addfile(member, io.BytesIO(payload))
    return path


def write_raw_index(path: Path, payload: bytes) -> None:
    """Replace a package by one whose ``info/index.json`` holds exactly these bytes."""
    with tarfile.open(path, "w:bz2") as archive:
        member = tarfile.TarInfo("info/index.json")
        member.size = len(payload)
        archive.addfile(member, io.BytesIO(payload))


def make_build(root: Path, python: str = "3.14", platforms: tuple[str, ...] = PLATFORMS) -> None:
    """Write the folder of one build: one package for each platform."""
    for platform in platforms:
        make_package(root, platform, python)


def write_repodata(directory: Path, platform: str, files: dict[str, str], key: str = "packages") -> None:
    """Write the repodata of one platform of a channel, with the ``sha256`` of each file."""
    directory.mkdir(parents=True, exist_ok=True)
    entries = {name: {"name": PACKAGE, "sha256": digest, "size": 1} for name, digest in files.items()}
    (directory / f"{platform}.json").write_text(
        json.dumps({"info": {"subdir": platform}, "packages": {}, "packages.conda": {}, key: entries}), encoding="utf-8"
    )


def digests(root: Path) -> dict[str, dict[str, str]]:
    """Return ``{platform: {file name: sha256}}`` of a folder of packages."""
    return {
        folder.name: {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(folder.glob("*.tar.bz2"))
        }
        for folder in sorted(root.iterdir())
        if folder.is_dir()
    }


def write_source(root: Path, version: str = VERSION, recipe_version: str = VERSION, recipe: bool = True) -> Path:
    """Write the files of a checkout of a release tag that the plan reads."""
    root.mkdir(parents=True, exist_ok=True)
    (root / "pyproject.toml").write_text(PYPROJECT_TEXT.format(version=version), encoding="utf-8")
    if recipe:
        (root / cp.RECIPE_DIR).mkdir(exist_ok=True)
        (root / cp.RECIPE_DIR / "meta.yaml").write_text(
            RECIPE_TEXT.format(name=PACKAGE, version=recipe_version), encoding="utf-8"
        )
    return root


# ------------------------------------------------------------------ the version and the plan


@pytest.mark.parametrize("version", ["1.10.0", "2.0.1"])
def test_a_final_version_is_the_version_to_publish(tmp_path: Path, version: str):
    """The version of pyproject.toml is published as it is, when it is a final release version."""
    write_source(tmp_path, version=version)
    assert cp.release_version(tmp_path / "pyproject.toml") == version


@pytest.mark.parametrize("version", ["1.10.0rc1", "1.10", "1.10.0.dev1", "v1.10.0"])
def test_a_version_that_is_not_final_is_refused(tmp_path: Path, version: str):
    """A release candidate or a development version has no conda packages."""
    write_source(tmp_path, version=version)
    with pytest.raises(ReleaseFilesError, match="not a release version"):
        cp.release_version(tmp_path / "pyproject.toml")


def test_the_python_versions_are_the_classifiers_in_numeric_order_and_nothing_else(tmp_path: Path):
    """``3.9`` comes before ``3.10``; ``3 :: Only``, implementations and licenses are not Python versions."""
    write_source(tmp_path)
    assert cp.classifier_python_versions(tmp_path / "pyproject.toml") == ("3.9", "3.10", "3.11")


def test_a_project_without_python_classifiers_is_refused(tmp_path: Path):
    """Nothing would be built, which must not look like a successful run."""
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname = "x"\nversion = "1.0.0"\nclassifiers = ["License :: OSI Approved :: MIT License"]\n',
        encoding="utf-8",
    )
    with pytest.raises(ReleaseFilesError, match="no 'Programming Language :: Python :: 3.x' classifier"):
        cp.classifier_python_versions(tmp_path / "pyproject.toml")
    (tmp_path / "pyproject.toml").write_text('[project]\nname = "x"\nversion = "1.0.0"\n', encoding="utf-8")
    with pytest.raises(ReleaseFilesError, match="classifiers"):
        cp.classifier_python_versions(tmp_path / "pyproject.toml")


def test_the_builds_are_for_the_python_versions_of_the_classifiers_of_this_repository():
    """What the old deploy scripts listed by hand is now read from the classifiers, the single source of truth."""
    project = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    expected = sorted(
        (
            text.rsplit(" ", 1)[1]
            for text in project["classifiers"]
            if text.startswith("Programming Language :: Python :: 3.")
        ),
        key=lambda text: int(text.split(".")[1]),
    )
    assert expected
    assert cp.classifier_python_versions(REPO_ROOT / "pyproject.toml") == tuple(expected)


@pytest.mark.parametrize("text", ['"1.10.0"', "1.10.0", "'1.10.0'"])
def test_the_recipe_name_and_version_are_read_with_or_without_quotes(tmp_path: Path, text: str):
    """``version: "1.10.0"`` is how the recipe is written, and the other spellings mean the same."""
    recipe = tmp_path / "meta.yaml"
    recipe.write_text(f"package:\n  name: some-name\n  version: {text}\n\nsource:\n  path: ../\n", encoding="utf-8")
    assert cp.read_recipe(recipe) == ("some-name", "1.10.0")


def test_a_recipe_without_the_package_block_is_refused(tmp_path: Path):
    """The version of the recipe is what the channel shows, so a recipe that cannot be read stops the run."""
    recipe = tmp_path / "meta.yaml"
    recipe.write_text("source:\n  path: ../\n", encoding="utf-8")
    with pytest.raises(ReleaseFilesError, match="package: name and version"):
        cp.read_recipe(recipe)


def test_the_plan_of_a_matching_source_is_the_package_and_the_python_versions(tmp_path: Path):
    """The source of the tag, the recipe and the version to publish agree."""
    plan = cp.make_plan(write_source(tmp_path), VERSION)
    assert plan == cp.CondaPlan(package=PACKAGE, python_versions=("3.9", "3.10", "3.11"))


def test_the_plan_refuses_a_source_of_another_version(tmp_path: Path):
    """The tag of another version, or a default branch that moved on to the next version, builds nothing."""
    write_source(tmp_path, version="1.9.0", recipe_version="1.9.0")
    with pytest.raises(ReleaseFilesError, match="has the version 1.9.0 in pyproject.toml, not 1.10.0"):
        cp.make_plan(tmp_path, VERSION)


def test_the_plan_refuses_a_recipe_of_another_version(tmp_path: Path):
    """A recipe that was not updated would publish packages under the old version."""
    write_source(tmp_path, recipe_version="1.9.0")
    with pytest.raises(ReleaseFilesError, match=r"meta.yaml has the version 1.9.0, not 1.10.0"):
        cp.make_plan(tmp_path, VERSION)


def test_the_plan_refuses_a_source_without_a_recipe(tmp_path: Path):
    """The recipe is part of the release, so a tag without one cannot be built."""
    write_source(tmp_path, recipe=False)
    with pytest.raises(ReleaseFilesError, match="no conda recipe"):
        cp.make_plan(tmp_path, VERSION)


def test_the_plan_reads_this_repository_when_its_version_is_the_one_to_publish():
    """The recipe folder of the workflow is the real one, with the real package name."""
    version = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
    plan = cp.make_plan(REPO_ROOT, version)
    assert plan.package == "data-science-utils"
    assert plan.python_versions


@pytest.mark.parametrize(("python", "tag"), [("3.14", "py314"), ("3.9", "py39"), ("3.10", "py310")])
def test_the_build_tag_is_the_python_version_without_the_dot(python: str, tag: str):
    """``conda build --python 3.14`` names the build ``py314_0``."""
    assert cp.python_tag(python) == tag


@pytest.mark.parametrize("python", ["3", "3.14.1", "py314", "", "3.x"])
def test_a_python_version_that_is_not_major_dot_minor_is_refused(python: str):
    """The tag is made from the version, so a text that is not one is refused before it is used."""
    with pytest.raises(ReleaseFilesError, match="not a Python version"):
        cp.python_tag(python)


# ------------------------------------------------------------------ the packages of one build


def test_a_build_with_one_right_package_for_every_platform_has_no_problem(tmp_path: Path):
    """The packages of all 13 platforms of ``conda convert --platform all`` are accepted."""
    make_build(tmp_path)
    assert cp.package_problems(tmp_path, PACKAGE, VERSION, "3.14") == []


def test_a_build_needs_the_main_platforms_so_that_a_conversion_that_did_nothing_is_found(tmp_path: Path):
    """Only the package that ``conda build`` made is there when ``conda convert`` made nothing."""
    make_build(tmp_path, platforms=("linux-64",))
    problems = cp.package_problems(tmp_path, PACKAGE, VERSION, "3.14")
    assert [text for text in problems if text.startswith("no package for the platform")] == [
        "no package for the platform linux-aarch64",
        "no package for the platform osx-64",
        "no package for the platform osx-arm64",
        "no package for the platform win-64",
    ]


def test_a_platform_with_a_package_of_another_python_version_or_two_packages_is_a_problem(tmp_path: Path):
    """The folder of one build holds only that build: another Python version in it means the folders were mixed up."""
    make_build(tmp_path)
    make_package(tmp_path, "win-64", python="3.13")
    problems = " ".join(cp.package_problems(tmp_path, PACKAGE, VERSION, "3.14"))
    assert "win-64 holds files that are not data-science-utils 1.10.0 for Python 3.14" in problems
    assert "data-science-utils-1.10.0-py313_0.tar.bz2" in problems


def test_a_platform_without_the_package_of_the_build_is_a_problem(tmp_path: Path):
    """A platform that holds only packages of another build has no package of this one."""
    make_build(tmp_path)
    (tmp_path / "osx-64" / f"{PACKAGE}-{VERSION}-py314_0.tar.bz2").unlink()
    make_package(tmp_path, "osx-64", python="3.13")
    assert "osx-64 must hold exactly one data-science-utils 1.10.0 package for Python 3.14" in " ".join(
        cp.package_problems(tmp_path, PACKAGE, VERSION, "3.14")
    )


def test_a_package_of_another_version_is_not_accepted(tmp_path: Path):
    """The packages of the version being published are the only ones in the folder."""
    make_build(tmp_path)
    old = tmp_path / "linux-64" / f"{PACKAGE}-1.9.0-py314_0.tar.bz2"
    old.write_bytes(b"x")
    assert "linux-64 holds files that are not" in " ".join(cp.package_problems(tmp_path, PACKAGE, VERSION, "3.14"))


@pytest.mark.parametrize(
    ("changes", "text"),
    [
        ({"name": "other-name"}, "says name 'other-name'"),
        ({"version": "1.9.0"}, "says version '1.9.0'"),
        ({"subdir": "linux-64"}, "says subdir 'linux-64'"),
        ({"build": "py313_0"}, "says build 'py313_0'"),
        ({"depends": ["python >=3.13,<3.14.0a0"]}, "does not depend on python 3.14 only"),
        ({"depends": ["python >=3.11"]}, "does not depend on python 3.14 only"),
        ({"depends": []}, "does not depend on python 3.14 only"),
        ({"depends": ["python >=3.14,<3.16.0a0"]}, "does not depend on python 3.14 only"),
        ({"depends": ["python >=3.14,<4.0a0"]}, "does not depend on python 3.14 only"),
        ({"depends": ["python >=3.14"]}, "does not depend on python 3.14 only"),
        ({"depends": "python >=3.14,<3.15.0a0"}, "depends in info/index.json is not a list"),
        ({"depends": None}, "depends in info/index.json is not a list"),
    ],
)
def test_a_package_that_says_something_else_than_its_file_and_folder_is_a_problem(
    tmp_path: Path, changes: dict[str, object], text: str
):
    """``conda convert`` writes the platform into the package; a package in the wrong folder or build is found."""
    make_build(tmp_path, platforms=cp.CORE_PLATFORMS)
    make_package(tmp_path, "win-64", **changes)
    problems = cp.package_problems(tmp_path, PACKAGE, VERSION, "3.14")
    assert any("win-64/" in problem and text in problem for problem in problems), problems


@pytest.mark.parametrize(("python", "wanted"), [("3.14", "python >=3.14,<3.15.0a0"), ("3.9", "python >=3.9,<3.10.0a0")])
def test_the_python_requirement_of_a_build_stops_at_the_next_minor_version(python: str, wanted: str):
    """A package for Python 3.14 that allows 3.15 was not built for 3.14 only."""
    assert cp.python_requirement(python) == wanted


def test_a_package_that_allows_the_next_python_version_too_is_a_problem_and_the_exact_bound_is_not(tmp_path: Path):
    """``<3.16.0a0`` passed a check of the prefix; only the bound that conda-build writes is right."""
    make_build(tmp_path, platforms=cp.CORE_PLATFORMS)
    assert cp.package_problems(tmp_path, PACKAGE, VERSION, "3.14") == []
    make_package(tmp_path, "win-64", depends=["python >=3.14,<3.16.0a0"])
    problems = cp.package_problems(tmp_path, PACKAGE, VERSION, "3.14")
    assert len(problems) == 1
    assert "win-64/" in problems[0]
    assert "expected 'python >=3.14,<3.15.0a0'" in problems[0]


@pytest.mark.parametrize("payload", [b"null", b"[]", b'"text"', b"7", b"true"])
def test_an_index_that_is_not_a_json_object_is_a_problem_and_not_a_traceback(tmp_path: Path, payload: bytes):
    """``json.load`` accepts ``null`` and ``[]``; the script must say so instead of failing on ``.get``."""
    make_build(tmp_path, platforms=cp.CORE_PLATFORMS)
    write_raw_index(tmp_path / "win-64" / f"{PACKAGE}-{VERSION}-py314_0.tar.bz2", payload)
    problems = cp.package_problems(tmp_path, PACKAGE, VERSION, "3.14")
    assert len(problems) == 1
    assert "win-64/" in problems[0]
    assert "info/index.json is not a JSON object" in problems[0]


def test_the_check_packages_command_ends_with_exit_code_2_for_an_index_that_is_not_an_object(tmp_path: Path, capsys):
    """The documented result for a package that is not right is the message and the code 2, never a traceback."""
    make_build(tmp_path, platforms=cp.CORE_PLATFORMS)
    write_raw_index(tmp_path / "win-64" / f"{PACKAGE}-{VERSION}-py314_0.tar.bz2", b"null")
    argv = ["check-packages", "--packages-dir", str(tmp_path), "--package", PACKAGE, "--version", VERSION]
    assert cp.main([*argv, "--python", "3.14"]) == 2
    assert "info/index.json is not a JSON object" in capsys.readouterr().err


def test_a_file_that_is_not_a_conda_package_is_a_problem_and_not_a_traceback(tmp_path: Path):
    """A truncated download or a text file named like a package is reported by name."""
    make_build(tmp_path, platforms=cp.CORE_PLATFORMS)
    (tmp_path / "win-64" / f"{PACKAGE}-{VERSION}-py314_0.tar.bz2").write_bytes(b"not a bz2 archive")
    problems = cp.package_problems(tmp_path, PACKAGE, VERSION, "3.14")
    assert any("win-64/" in problem and "is not a readable conda package" in problem for problem in problems)


def test_a_package_without_index_json_is_a_problem(tmp_path: Path):
    """The index is what the channel and conda read; a package without it is not a package."""
    make_build(tmp_path, platforms=cp.CORE_PLATFORMS)
    path = tmp_path / "win-64" / f"{PACKAGE}-{VERSION}-py314_0.tar.bz2"
    with tarfile.open(path, "w:bz2") as archive:
        member = tarfile.TarInfo("info/about.json")
        member.size = 2
        archive.addfile(member, io.BytesIO(b"{}"))
    assert any(
        "is not a readable conda package" in problem
        for problem in cp.package_problems(tmp_path, PACKAGE, VERSION, "3.14")
    )


def test_a_folder_that_does_not_exist_is_refused(tmp_path: Path):
    """No build output at all stops the run with the name of the folder."""
    with pytest.raises(ReleaseFilesError, match="is not a folder"):
        cp.package_problems(tmp_path / "missing", PACKAGE, VERSION, "3.14")


def test_a_build_number_other_than_zero_is_accepted_when_the_package_agrees_with_its_file_name(tmp_path: Path):
    """The old script wrote ``_0`` into the file names; a recipe with ``number: 1`` must still work."""
    for platform in PLATFORMS:
        make_package(tmp_path, platform, number=1)
    assert cp.package_problems(tmp_path, PACKAGE, VERSION, "3.14") == []


def test_the_listing_has_the_sha256_and_the_platform_folder_of_every_package(tmp_path: Path):
    """The job summary lists exactly what is uploaded, so the approval is given on what will be on the channel."""
    make_build(tmp_path, platforms=("osx-64", "linux-64"))
    expected = [
        f"{hashlib.sha256((tmp_path / platform / f'{PACKAGE}-{VERSION}-py314_0.tar.bz2').read_bytes()).hexdigest()}"
        f"  {platform}/{PACKAGE}-{VERSION}-py314_0.tar.bz2"
        for platform in ("linux-64", "osx-64")
    ]
    assert cp.package_listing(tmp_path) == expected


# ------------------------------------------------------------------ the channel after the upload


def test_the_files_of_the_channel_come_from_both_kinds_of_packages():
    """Repodata has ``packages`` (.tar.bz2) and ``packages.conda`` (.conda); the digests are compared in lower case."""
    repodata = {"packages": {"a.tar.bz2": {"sha256": "ABC"}}, "packages.conda": {"b.conda": {"sha256": "def"}}}
    assert cp.channel_files(repodata) == {"a.tar.bz2": "abc", "b.conda": "def"}
    assert cp.channel_files({"packages": {"c.tar.bz2": {"md5": "only"}}}) == {"c.tar.bz2": ""}


@pytest.mark.parametrize(
    "repodata",
    [
        [],
        "text",
        {"packages": []},
        {"packages.conda": "x"},
        {"packages": {"x.tar.bz2": None}},
        {"packages": {"x.tar.bz2": "abc"}},
        {"packages.conda": {"y.conda": []}},
    ],
)
def test_repodata_that_is_not_the_repodata_of_a_platform_is_refused(repodata: object):
    """An error page or an empty answer is not read as an empty channel."""
    with pytest.raises(ValueError, match="repodata"):
        cp.channel_files(repodata)


def test_a_channel_that_lists_every_uploaded_file_with_the_same_bytes_has_no_problem(tmp_path: Path):
    """The state after a good upload."""
    packages, repodata = tmp_path / "packages", tmp_path / "repodata"
    make_build(packages)
    make_build(packages, python="3.13")
    for platform, files in digests(packages).items():
        write_repodata(repodata, platform, files)
    problems, notes = cp.channel_problems(packages, repodata, ("3.13", "3.14"))
    assert problems == []
    assert len(notes) == 2 * len(PLATFORMS)
    assert all("on the channel, the same file" in note for note in notes)


def test_a_file_that_the_channel_does_not_list_yet_is_a_problem(tmp_path: Path):
    """The channel serves its repodata some time after an upload, so the workflow asks again until it is listed."""
    packages, repodata = tmp_path / "packages", tmp_path / "repodata"
    make_build(packages, platforms=("linux-64", "win-64"))
    state = digests(packages)
    write_repodata(repodata, "linux-64", state["linux-64"])
    write_repodata(repodata, "win-64", {})
    problems, _ = cp.channel_problems(packages, repodata, ("3.14",))
    assert problems == [f"win-64/{PACKAGE}-{VERSION}-py314_0.tar.bz2 is not on the channel"]


def test_a_file_of_the_same_name_with_other_bytes_is_a_note_and_not_a_problem(tmp_path: Path):
    """Conda builds are not reproducible and the upload keeps the first file: a repeated run is not a failure."""
    packages, repodata = tmp_path / "packages", tmp_path / "repodata"
    make_build(packages, platforms=("linux-64",))
    write_repodata(repodata, "linux-64", {f"{PACKAGE}-{VERSION}-py314_0.tar.bz2": "0" * 64})
    problems, notes = cp.channel_problems(packages, repodata, ("3.14",))
    assert problems == []
    assert notes == [
        f"linux-64/{PACKAGE}-{VERSION}-py314_0.tar.bz2: "
        "the channel holds another file of this name (from an earlier run)"
    ]


def test_a_platform_whose_repodata_could_not_be_read_is_a_problem(tmp_path: Path):
    """A missing or broken repodata file is a failed download, which the workflow tries again."""
    packages, repodata = tmp_path / "packages", tmp_path / "repodata"
    make_build(packages, platforms=("linux-64", "win-64", "osx-64"))
    state = digests(packages)
    write_repodata(repodata, "linux-64", state["linux-64"])
    (repodata / "win-64.json").write_text("<html>Bad Gateway</html>", encoding="utf-8")
    problems, _ = cp.channel_problems(packages, repodata, ("3.14",))
    assert sorted(text.split(":")[0] for text in problems) == ["osx-64", "win-64"]
    assert all("no usable repodata of the channel" in text for text in problems)


@pytest.mark.parametrize("entry", ["null", "[]", '"text"', "7"])
def test_a_repodata_entry_that_is_not_an_object_is_a_problem_of_its_platform_and_not_a_traceback(
    tmp_path: Path, entry: str
):
    """``{"packages": {"x.tar.bz2": null}}`` is what a broken answer can look like; the workflow asks again."""
    packages, repodata = tmp_path / "packages", tmp_path / "repodata"
    make_build(packages, platforms=("linux-64", "win-64"))
    write_repodata(repodata, "linux-64", digests(packages)["linux-64"])
    repodata.mkdir(exist_ok=True)
    (repodata / "win-64.json").write_text(f'{{"packages": {{"x.tar.bz2": {entry}}}}}', encoding="utf-8")
    problems, _ = cp.channel_problems(packages, repodata, ("3.14",))
    assert len(problems) == 1
    assert problems[0].startswith("win-64: no usable repodata of the channel")
    assert "that is not a JSON object" in problems[0]


def test_python_versions_built_for_different_platforms_are_a_problem(tmp_path: Path):
    """Every Python version is converted to the same platforms; a build that lost some is found before the upload."""
    packages, repodata = tmp_path / "packages", tmp_path / "repodata"
    make_build(packages, python="3.14", platforms=("linux-64", "win-64"))
    make_build(packages, python="3.13", platforms=("linux-64",))
    for platform, files in digests(packages).items():
        write_repodata(repodata, platform, files)
    problems, _ = cp.channel_problems(packages, repodata, ("3.13", "3.14"))
    assert len(problems) == 1
    assert problems[0].startswith("the Python versions were not built for the same platforms")
    assert '"py313": ["linux-64"]' in problems[0]
    assert '"py314": ["linux-64", "win-64"]' in problems[0]


def test_a_planned_build_that_was_not_downloaded_is_a_problem_even_when_the_others_are_on_the_channel(tmp_path: Path):
    """The artifact of one build can be gone while the others are fine: the files that are left must not decide."""
    packages, repodata = tmp_path / "packages", tmp_path / "repodata"
    make_build(packages, python="3.13")
    make_build(packages, python="3.12")
    for platform, files in digests(packages).items():
        write_repodata(repodata, platform, files)
    problems, _ = cp.channel_problems(packages, repodata, ("3.12", "3.13", "3.14"))
    assert problems == [f"no package of the build for Python 3.14 (py314) is in {packages}"]
    assert cp.channel_problems(packages, repodata, ("3.12", "3.13"))[0] == []


def test_a_folder_without_packages_is_refused(tmp_path: Path):
    """An artifact that was not downloaded must not pass as an upload of nothing."""
    (tmp_path / "packages").mkdir()
    with pytest.raises(ReleaseFilesError, match="no package in"):
        cp.channel_problems(tmp_path / "packages", tmp_path / "repodata", ("3.14",))


def test_the_planned_python_versions_are_read_from_the_json_list_of_the_plan_job():
    """The plan job writes ``["3.11","3.12"]``; anything else is refused before the channel is asked."""
    assert cp.planned_python_versions('["3.11","3.12","3.13","3.14"]') == ("3.11", "3.12", "3.13", "3.14")
    for text in ("", "3.14", "[]", "{}", "[3.14]", '["3.14", 3]', '["py314"]', '["3.14.1"]', "not json"):
        with pytest.raises(ReleaseFilesError):
            cp.planned_python_versions(text)


# ------------------------------------------------------------------ the command line


def test_the_version_command_writes_the_version_and_the_tag_to_the_output_file(tmp_path: Path, monkeypatch, capsys):
    """The outputs are what the later steps of the plan job read: ``version`` and ``tag``."""
    write_source(tmp_path, version="2.3.4")
    monkeypatch.chdir(tmp_path)
    output = tmp_path / "output.txt"
    assert cp.main(["version", "--github-output", str(output)]) == 0
    assert output.read_text(encoding="utf-8") == "version=2.3.4\ntag=v2.3.4\n"
    assert capsys.readouterr().out == "version=2.3.4\ntag=v2.3.4\n"


def test_the_version_command_stops_for_a_version_that_is_not_final(tmp_path: Path, monkeypatch, capsys):
    """A release candidate in pyproject.toml ends the plan job with a message and exit code 2."""
    write_source(tmp_path, version="1.10.0rc1")
    monkeypatch.chdir(tmp_path)
    assert cp.main(["version"]) == 2
    assert "not a release version" in capsys.readouterr().err


def test_the_plan_command_writes_the_package_and_a_one_line_json_list_of_python_versions(tmp_path: Path, capsys):
    """``fromJSON`` of the workflow reads the list: one line, no spaces to lose."""
    source = write_source(tmp_path / "source")
    output = tmp_path / "output.txt"
    assert cp.main(["plan", "--source", str(source), "--version", VERSION, "--github-output", str(output)]) == 0
    assert output.read_text(encoding="utf-8") == 'package=data-science-utils\npython_versions=["3.9","3.10","3.11"]\n'
    assert "python_versions=" in capsys.readouterr().out


def test_the_plan_command_refuses_a_version_that_is_not_a_release_version(tmp_path: Path, capsys):
    """The version is checked before the source is read."""
    assert cp.main(["plan", "--source", str(write_source(tmp_path)), "--version", "main"]) == 2
    assert "not a release version" in capsys.readouterr().err


def test_the_check_packages_command_prints_the_listing_or_says_what_is_wrong(tmp_path: Path, capsys):
    """Exit code 0 and one line for each package; exit code 2 and the problems when the build is not right."""
    make_build(tmp_path)
    argv = [
        "check-packages",
        "--packages-dir",
        str(tmp_path),
        "--package",
        PACKAGE,
        "--version",
        VERSION,
        "--python",
        "3.14",
    ]
    assert cp.main(argv) == 0
    assert capsys.readouterr().out.count("\n") == len(PLATFORMS)
    assert cp.main([*argv[:-1], "3.13"]) == 2
    assert "the packages are not right" in capsys.readouterr().err


def test_the_check_channel_command_ends_with_the_exit_code_that_the_workflow_loop_reads(tmp_path: Path, capsys):
    """0 when the channel lists everything; 2 when it does not, with the notes printed in both cases."""
    packages, repodata = tmp_path / "packages", tmp_path / "repodata"
    make_build(packages, platforms=("linux-64",))
    argv = [
        "check-channel",
        "--packages-dir",
        str(packages),
        "--repodata-dir",
        str(repodata),
        "--python-versions",
        '["3.14"]',
    ]
    write_repodata(repodata, "linux-64", {})
    assert cp.main(argv) == 2
    assert "is not on the channel" in capsys.readouterr().err
    write_repodata(repodata, "linux-64", digests(packages)["linux-64"])
    assert cp.main(argv) == 0
    assert "on the channel, the same file" in capsys.readouterr().out


def test_the_check_channel_command_needs_the_planned_python_versions_and_reports_a_missing_build(
    tmp_path: Path, capsys
):
    """Without the plan there is nothing to compare the downloaded builds with, so the option is required."""
    packages, repodata = tmp_path / "packages", tmp_path / "repodata"
    make_build(packages, platforms=("linux-64",))
    write_repodata(repodata, "linux-64", digests(packages)["linux-64"])
    base = ["check-channel", "--packages-dir", str(packages), "--repodata-dir", str(repodata)]
    with pytest.raises(SystemExit) as stopped:
        cp.main(base)
    assert stopped.value.code == 2
    capsys.readouterr()
    assert cp.main([*base, "--python-versions", '["3.13","3.14"]']) == 2
    assert "no package of the build for Python 3.13" in capsys.readouterr().err
    assert cp.main([*base, "--python-versions", "3.14"]) == 2
    assert "are not a JSON list" in capsys.readouterr().err
