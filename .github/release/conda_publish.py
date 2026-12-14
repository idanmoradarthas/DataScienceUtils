"""Checks for the third release workflow: the conda packages that are built from a release and uploaded to Anaconda.org.

The conda packages are built from the files of the release tag (the commit that PyPI and the release page came from),
one build for each Python version of the classifiers, and each build is converted to every platform. Uploading to a
channel is hard to take back, so everything is checked from files before the upload, and the channel is checked after
it. Nothing here calls the network, a model or a package index, and nothing here ever sees the Anaconda token.

``version`` reads the version of ``pyproject.toml`` (it must be a final one, ``X.Y.Z``) and gives the tag to look for.
``plan`` reads the source of that tag: its version, the version and the name of the conda recipe, and the Python
versions of its classifiers (one build for each). ``check-packages`` looks at the folder of one build: for every
platform exactly one package of the version and of that Python version, and what the package says about itself
(``info/index.json``) must agree with its file name and its folder. ``check-channel`` compares the uploaded files with
the repodata that the channel serves for each platform (saved to files by the workflow), and every Python
version that the plan named must have been built, so a build that is missing is a problem and not a gap.

    python .github/release/conda_publish.py version --github-output "$GITHUB_OUTPUT"
    python .github/release/conda_publish.py plan --source release-source --version 1.10.0 \
        --github-output "$GITHUB_OUTPUT"
    python .github/release/conda_publish.py check-packages --python 3.14 --package data-science-utils --version 1.10.0
    python .github/release/conda_publish.py check-channel --packages-dir packages --repodata-dir repodata \
        --python-versions '["3.11","3.12","3.13","3.14"]'
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import re
import sys
import tarfile
import tomllib

from release_files import RELEASE_VERSION, ReleaseFilesError, write_outputs
from release_publish import DEFAULT_PYPROJECT, read_project, sha256_of

RECIPE_DIR = "data-science-utils"
# ``conda convert`` makes the packages of all the other platforms from the one that is built, so the build platform and
# the main platforms must be there; a run that made none of them did not convert anything.
CORE_PLATFORMS = ("linux-64", "linux-aarch64", "osx-64", "osx-arm64", "win-64")
RECIPE_HEAD = re.compile(
    r"""^package:[ \t]*\n[ \t]+name:[ \t]*["']?([\w.-]+)["']?[ \t]*\n[ \t]+version:[ \t]*["']?([^"'\s]+)["']?[ \t]*$""",
    re.MULTILINE,
)
PYTHON_CLASSIFIER = re.compile(r"Programming Language :: Python :: (3\.\d+)")
BUILD_OF_FILE = re.compile(r"-(py\d+)_(\d+)\.tar\.bz2$")


@dataclass(frozen=True)
class CondaPlan:
    """What the workflow builds: the conda package name and one build for each Python version."""

    package: str
    python_versions: tuple[str, ...]


def release_version(pyproject: Path) -> str:
    """Return the version of the project, which must be a final release version."""
    _, version = read_project(pyproject)
    if not RELEASE_VERSION.match(version):
        raise ReleaseFilesError(f"{version!r} is not a release version like 1.10.0 (is pyproject.toml still an rc?)")
    return version


def classifier_python_versions(pyproject: Path) -> tuple[str, ...]:
    """Return the Python versions of the classifiers, oldest first (``("3.11", "3.12", ...)``)."""
    try:
        classifiers = tomllib.loads(pyproject.read_text(encoding="utf-8"))["project"]["classifiers"]
    except (KeyError, tomllib.TOMLDecodeError) as error:
        raise ReleaseFilesError(f"{pyproject} has no [project] classifiers ({error})") from error
    found = {match.group(1) for text in classifiers if (match := PYTHON_CLASSIFIER.fullmatch(text))}
    if not found:
        raise ReleaseFilesError(f"{pyproject} has no 'Programming Language :: Python :: 3.x' classifier")
    return tuple(sorted(found, key=lambda text: int(text.split(".")[1])))


def read_recipe(recipe: Path) -> tuple[str, str]:
    """Return the package name and the version of a conda recipe (``meta.yaml``)."""
    found = RECIPE_HEAD.search(recipe.read_text(encoding="utf-8"))
    if not found:
        raise ReleaseFilesError(f"{recipe} does not start with a package: name and version")
    return found.group(1), found.group(2)


def make_plan(source: Path, version: str) -> CondaPlan:
    """Check the source of the release tag against the version to publish and return what is built from it."""
    _, source_version = read_project(source / DEFAULT_PYPROJECT)
    if source_version != version:
        raise ReleaseFilesError(
            f"the source of the tag has the version {source_version} in pyproject.toml, not {version}"
        )
    recipe = source / RECIPE_DIR / "meta.yaml"
    if not recipe.is_file():
        raise ReleaseFilesError(f"the source of the tag has no conda recipe at {RECIPE_DIR}/meta.yaml")
    package, recipe_version = read_recipe(recipe)
    if recipe_version != version:
        raise ReleaseFilesError(f"{RECIPE_DIR}/meta.yaml has the version {recipe_version}, not {version}")
    return CondaPlan(package, classifier_python_versions(source / DEFAULT_PYPROJECT))


def python_tag(python: str) -> str:
    """Return the tag that conda puts in the build of a Python version (``3.14`` gives ``py314``)."""
    if not re.fullmatch(r"3\.\d+", python):
        raise ReleaseFilesError(f"{python!r} is not a Python version like 3.14")
    return "py" + python.replace(".", "")


def python_requirement(python: str) -> str:
    """Return the dependency that conda-build writes for a build of one Python version (``python >=3.14,<3.15.0a0``)."""
    python_tag(python)  # the version must look like 3.14
    major, minor = python.split(".")
    return f"python >={python},<{major}.{int(minor) + 1}.0a0"


def platform_folders(packages_dir: Path) -> dict[str, list[Path]]:
    """Return ``{platform: package files}`` for the folders of ``packages_dir`` that hold ``.tar.bz2`` packages."""
    if not packages_dir.is_dir():
        raise ReleaseFilesError(f"{packages_dir} is not a folder")
    found = {}
    for folder in sorted(path for path in packages_dir.iterdir() if path.is_dir()):
        if files := sorted(folder.glob("*.tar.bz2")):
            found[folder.name] = files
    return found


def _index_problems(path: Path, platform: str, package: str, version: str, python: str, build: str) -> list[str]:
    """Return what is wrong when a package says something else about itself than its file name and folder do."""
    try:
        with tarfile.open(path, "r:bz2") as archive:
            member = archive.extractfile("info/index.json")
            if member is None:
                raise KeyError("info/index.json")
            index = json.load(member)
    except (tarfile.TarError, KeyError, ValueError, OSError, EOFError) as error:
        return [f"{platform}/{path.name} is not a readable conda package ({error!r})"]
    if not isinstance(index, dict):
        return [f"{platform}/{path.name} is not a conda package: info/index.json is not a JSON object"]
    raw_depends = index.get("depends", [])
    if not isinstance(raw_depends, list):
        return [f"{platform}/{path.name} is not a conda package: depends in info/index.json is not a list"]
    problems = []
    wanted = {"name": package, "version": version, "subdir": platform, "build": build}
    problems.extend(
        f"{platform}/{path.name} says {key} {index.get(key)!r}, not {expected!r}"
        for key, expected in wanted.items()
        if index.get(key) != expected
    )
    depends = [str(text) for text in raw_depends]
    if python_requirement(python) not in depends:
        problems.append(
            f"{platform}/{path.name} does not depend on python {python} only ({depends}); "
            f"expected {python_requirement(python)!r}"
        )
    return problems


def package_problems(packages_dir: Path, package: str, version: str, python: str) -> list[str]:
    """Return what is wrong with the folder of one build: exactly one right package for every platform it holds."""
    tag = python_tag(python)
    name = re.compile(rf"{re.escape(package)}-{re.escape(version)}-{tag}_(\d+)\.tar\.bz2")
    folders = platform_folders(packages_dir)
    problems = [f"no package for the platform {platform}" for platform in CORE_PLATFORMS if platform not in folders]
    for platform, files in folders.items():
        own = [path for path in files if name.fullmatch(path.name)]
        if others := [path.name for path in files if path not in own]:
            problems.append(f"{platform} holds files that are not {package} {version} for Python {python}: {others}")
        if len(own) != 1:
            problems.append(f"{platform} must hold exactly one {package} {version} package for Python {python}")
            continue
        number = name.fullmatch(own[0].name).group(1)  # type: ignore[union-attr]
        problems.extend(_index_problems(own[0], platform, package, version, python, f"{tag}_{number}"))
    return problems


def package_listing(packages_dir: Path) -> list[str]:
    """Return one ``sha256  platform/file`` line for every package in the folder."""
    return [
        f"{sha256_of(path)}  {platform}/{path.name}"
        for platform, files in platform_folders(packages_dir).items()
        for path in files
    ]


def channel_files(repodata: object) -> dict[str, str]:
    """Return ``{file name: sha256}`` from the repodata of one platform of a channel."""
    if not isinstance(repodata, dict):
        raise ValueError("repodata is not a JSON object")  # noqa: TRY004
    held = {}
    for key in ("packages", "packages.conda"):
        entries = repodata.get(key, {})
        if not isinstance(entries, dict):
            raise ValueError(f"repodata has a {key} that is not a JSON object")  # noqa: TRY004
        for name, meta in entries.items():
            if not isinstance(meta, dict):
                raise ValueError(f"repodata has an entry {name!r} that is not a JSON object")  # noqa: TRY004
            held[name] = str(meta.get("sha256", "")).lower()
    return held


def planned_python_versions(text: str) -> tuple[str, ...]:
    """Read the Python versions of the plan from the JSON list that the plan job writes (``["3.11","3.12"]``)."""
    try:
        versions = json.loads(text)
    except ValueError as error:
        raise ReleaseFilesError(f"the Python versions {text!r} are not a JSON list ({error})") from error
    if not isinstance(versions, list) or not versions or not all(isinstance(item, str) for item in versions):
        raise ReleaseFilesError(f'the Python versions {text!r} are not a JSON list of versions like ["3.14"]')
    for item in versions:
        python_tag(item)
    return tuple(versions)


def channel_problems(
    packages_dir: Path, repodata_dir: Path, python_versions: tuple[str, ...]
) -> tuple[list[str], list[str]]:
    """Return ``(problems, notes)``: what the channel does not hold, and what it holds from an earlier run.

    Every Python version of the plan must have been built: a build whose artifact is missing from ``packages_dir`` is
    a problem, not a build that is left out of the comparison.

    A package that the channel holds under the same name but with other bytes is only noted: conda builds are not
    reproducible, and ``anaconda upload --skip-existing`` keeps the file that an earlier run uploaded.
    """
    folders = platform_folders(packages_dir)
    if not folders:
        raise ReleaseFilesError(f"no package in {packages_dir}")
    problems: list[str] = []
    notes: list[str] = []
    present = {
        found.group(1) for files in folders.values() for path in files if (found := BUILD_OF_FILE.search(path.name))
    }
    problems.extend(
        f"no package of the build for Python {python} ({python_tag(python)}) is in {packages_dir}"
        for python in python_versions
        if python_tag(python) not in present
    )
    builds: dict[str, set[str]] = {}
    for platform, files in folders.items():
        try:
            on_channel = channel_files(json.loads((repodata_dir / f"{platform}.json").read_text(encoding="utf-8")))
        except (OSError, ValueError) as error:
            problems.append(f"{platform}: no usable repodata of the channel ({error})")
            continue
        for path in files:
            if found := BUILD_OF_FILE.search(path.name):
                builds.setdefault(found.group(1), set()).add(platform)
            held = on_channel.get(path.name)
            if held is None:
                problems.append(f"{platform}/{path.name} is not on the channel")
            elif held != sha256_of(path):
                notes.append(
                    f"{platform}/{path.name}: the channel holds another file of this name (from an earlier run)"
                )
            else:
                notes.append(f"{platform}/{path.name}: on the channel, the same file")
    if len({frozenset(platforms) for platforms in builds.values()}) > 1:
        problems.append(
            "the Python versions were not built for the same platforms: "
            + json.dumps({tag: sorted(platforms) for tag, platforms in sorted(builds.items())})
        )
    return problems, notes


def _version(args: argparse.Namespace) -> int:
    version = release_version(args.pyproject)
    write_outputs(args.github_output, {"version": version, "tag": f"v{version}"})
    return 0


def _plan(args: argparse.Namespace) -> int:
    if not RELEASE_VERSION.match(args.version):
        raise ReleaseFilesError(f"{args.version!r} is not a release version like 1.10.0")
    plan = make_plan(args.source, args.version)
    write_outputs(
        args.github_output,
        {"package": plan.package, "python_versions": json.dumps(list(plan.python_versions), separators=(",", ":"))},
    )
    return 0


def _check_packages(args: argparse.Namespace) -> int:
    if problems := package_problems(args.packages_dir, args.package, args.version, args.python):
        raise ReleaseFilesError("the packages are not right: " + "; ".join(problems))
    sys.stdout.write("\n".join(package_listing(args.packages_dir)) + "\n")
    return 0


def _check_channel(args: argparse.Namespace) -> int:
    problems, notes = channel_problems(
        args.packages_dir, args.repodata_dir, planned_python_versions(args.python_versions)
    )
    sys.stdout.write("\n".join(notes) + "\n" if notes else "")
    if problems:
        raise ReleaseFilesError("the channel does not hold the uploaded packages: " + "; ".join(problems))
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Return the command line parser."""
    parser = argparse.ArgumentParser(
        description="Check what the conda workflow builds, uploads and finds on the channel."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    version = commands.add_parser("version", help="read the version to publish and the tag to look for")
    version.add_argument("--pyproject", type=Path, default=DEFAULT_PYPROJECT)
    version.add_argument("--github-output", type=Path, help="file of step outputs (GITHUB_OUTPUT)")
    version.set_defaults(handler=_version)
    plan = commands.add_parser("plan", help="check the source of the release tag and read what is built from it")
    plan.add_argument("--source", type=Path, required=True, help="checkout of the release tag")
    plan.add_argument("--version", required=True, help="release version, for example 1.10.0")
    plan.add_argument("--github-output", type=Path, help="file of step outputs (GITHUB_OUTPUT)")
    plan.set_defaults(handler=_plan)
    packages = commands.add_parser("check-packages", help="check the folder of one build")
    packages.add_argument("--packages-dir", type=Path, default=Path("outputdir"))
    packages.add_argument("--package", required=True, help="conda package name")
    packages.add_argument("--version", required=True, help="release version, for example 1.10.0")
    packages.add_argument("--python", required=True, help="Python version of the build, for example 3.14")
    packages.set_defaults(handler=_check_packages)
    channel = commands.add_parser(
        "check-channel", help="compare the uploaded packages with the repodata of the channel"
    )
    channel.add_argument("--packages-dir", type=Path, default=Path("packages"))
    channel.add_argument("--repodata-dir", type=Path, required=True, help="folder of <platform>.json repodata files")
    channel.add_argument(
        "--python-versions",
        required=True,
        help='the Python versions of the plan as a JSON list, for example ["3.11","3.14"]; each must have been built',
    )
    channel.set_defaults(handler=_check_channel)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run a command and return the exit code (0 ok, 2 something is wrong: the message says what)."""
    args = build_parser().parse_args(argv)
    try:
        return args.handler(args)
    except (ReleaseFilesError, OSError, ValueError, KeyError) as error:
        sys.stderr.write(f"error: {error}\n")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
