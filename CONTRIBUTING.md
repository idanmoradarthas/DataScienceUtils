# Contributing to Data Science Utils

Thank you for your interest in contributing! This file covers the practical
setup. For the general introduction to contributing, see the
[Contributing page in the documentation](https://datascienceutils.readthedocs.io/en/latest/contributing.html)
(source: `docs/source/contributing.rst`).

Please also read our [Code of Conduct](CODE_OF_CONDUCT.md). For security
issues, follow [SECURITY.md](SECURITY.md) instead of opening a public issue.

## Local Setup

Data Science Utils supports Python 3.11, 3.12, 3.13, and 3.14, and uses
[uv](https://docs.astral.sh/uv/) for environment and dependency management.

```bash
git clone https://github.com/idanmoradarthas/DataScienceUtils.git
cd DataScienceUtils
uv sync --all-extras --dev
```

This installs the package together with all optional extras and the pinned
development tools (pytest, pytest-mpl, Ruff, and friends), matching CI.

Some tests need system tools that pip cannot install:

- **Graphviz** binaries, used by the tree-plotting code and its tests.
  Install them with your system package manager, for example
  `sudo apt-get install graphviz` on Debian/Ubuntu, `brew install graphviz`
  on macOS, or `choco install graphviz` on Windows.
- **Chromium**, used by Kaleido to render Plotly figures in tests on
  Windows CI. If Plotly image tests fail locally, check that a Chromium
  based browser is available.

## Running the Tests

```bash
uv run pytest -n auto
```

CI runs the full suite on Linux, Windows, and macOS across Python
3.11-3.14, and only runs the test jobs relevant to the files a pull
request changes.

### Image Tests

Figure tests use [pytest-mpl](https://pytest-mpl.readthedocs.io/) and
compare rendered figures against the baseline images in
`tests/baseline_images/`. The comparison only happens when `--mpl` is
passed, as CI does:

```bash
uv run pytest --mpl -n auto
```

Without `--mpl`, the image tests still run and create their figures, but
no pixel comparison is performed. Only regenerate baseline images when a
figure change is intentional, and review the image diffs carefully before
committing them: rendering differences between matplotlib or FreeType
versions can otherwise sneak in as unrelated baseline changes.

## Linting and Formatting

The project uses [Ruff](https://docs.astral.sh/ruff/) for both linting and
formatting, with the configuration in `pyproject.toml`:

```bash
uv run ruff format .
uv run ruff check .
```

CI checks `ruff format --check .` and `ruff check .`, so please run both
before opening a pull request.

## Documentation

Documentation sources live in `docs/source/` and are built with Sphinx.
CI builds them with warnings treated as errors. The pinned Sphinx version requires Python 3.13 or later, so the command below selects Python 3.13 even if your project environment uses an older supported version. It runs in an isolated environment, so it does not replace your project `.venv`:

```bash
uv run --no-project --isolated --python 3.13 \
  --with-requirements requirements-docs.txt --with . \
  sphinx-build -W --keep-going -b html docs/source docs/build/html
```

## Agent Skills

If you change anything under `skills/`, validate it with NVIDIA's
SkillEvaluator by running `./eval-skills.sh` (`eval-skills.bat` on
Windows). See the "Validating Skills with NVIDIA SkillEvaluator" section
of the documentation for prerequisites.

## Changelog

Do not edit `CHANGELOG.md` in an ordinary pull request. Release notes are drafted
by the release workflow, which inserts the new version section at the top
of the changelog when a release is prepared, so a hand-written
`## [Unreleased]` section would be left behind, still labeled unreleased,
after the release. Instead, describe user-visible changes clearly in the
pull request description, noting whether they are additions, changes,
fixes, or breaking changes, so they can be picked up in the release
notes. The one exception is a generated release pull request:
correcting the drafted changelog section there is exactly what its
instructions ask for.

## Pull Requests

- Create a branch from `master` and keep the change focused.
- Make sure the tests, Ruff, and, when relevant, the documentation build
  pass locally.
- Open the pull request with a clear title and a description of what
  changed and why, and link any related issue.
- Every pull request is reviewed automatically by CodeRabbit in addition
  to maintainer review.
