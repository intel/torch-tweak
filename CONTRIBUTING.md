<!--
Copyright (c) 2026 Intel Corporation
SPDX-License-Identifier: Apache-2.0
-->

# Contributing to Torch Tweak

Thank you for your interest in contributing to Torch Tweak. This document
describes how to set up a development environment, run tests and linters,
and submit changes.

Torch Tweak is in pre-release (pre-1.0). For any larger changes, please
open an issue to discuss it before starting work on it.

## Ways to contribute

- Report bugs and request features via
  [GitHub Issues](https://github.com/intel/torch-tweak/issues).
- Work on any existing feature requests, or fix bugs via pull requests.
- Improve documentation in `docs/`, `notebooks/` or `examples/`.

When reporting a bug, please include:

- Torch Tweak commit hash, Python, PyTorch and OpenVINO versions, if applicable.
- GPU model and driver version
- A minimal snippet reproducing the problem and the full error message.

Security vulnerabilities must **not** be reported as public issues. Follow
the process described in [SECURITY.md](SECURITY.md).

## Development environment

Torch Tweak targets Linux x86_64 with Intel GPUs (XPU). The project uses
[uv](https://docs.astral.sh/uv/) to manage dependencies and virtual
environments. See the [install guide](docs/learn/install.md) for prerequisites and the full
uv setup, including the optional PyTorch XPU nightly environment. For
everyday development, run this from the repository root:

```bash
uv sync --extra xpu --extra dev
```

This creates `.venv` with stable PyTorch XPU wheels, TorchAO, and all development
dependencies (for tests, docs, linters). Prefer `uv run ...` over activating the
virtual environment manually.

### Adding dependencies

If you add or change a dependency, update `pyproject.toml`, then regenerate
the lock file and re-sync:

```bash
uv lock
uv sync --extra xpu --extra dev
```

Commit `pyproject.toml` and `uv.lock` together.

## Running tests

```bash
# Unit tests and library doctests, one pytest-xdist worker per CPU core
uv run pytest -n auto -m "not functional and not nightly"

# Functional tests
uv run pytest -m functional

# A single test file
uv run pytest tests/unit/torch/backend/test_openvino_backend.py -v
```

Test markers:

- `functional` - slower integration tests that use real models and third-party
  libraries (timm, transformers, diffusers) and may download pretrained models.
- `nightly` - long-running tests that run only in the nightly workflow.

Most tests require an Intel GPU. Use `ONEAPI_DEVICE_SELECTOR=level_zero:gpu`
environment variable to select the device, as CI does.

New features and bug fixes should come with tests. Place them under
'test/unit' or 'test/functional', respectively.

### Measuring coverage

CI measures line coverage of `torch_tweak` across unit tests, functional tests
and examples. The Tests workflow summary shows the total compared to the latest
`main` run, plus diff-cover coverage of the lines changed by the PR. A PR fails
if total coverage drops noticeably. To measure coverage locally:

```bash
uv run coverage run -m pytest -n auto -m "not functional and not nightly"
uv run coverage combine
uv run coverage report      # or `coverage html` for a browsable report
```

## Building Packages

### Core library

The `torch-tweak` package is built from the repository root and produces both a
source distribution and a wheel:
```shell
uv build
```
`LICENSE` and `third-party-programs.txt` are declared in `license-files` in the
root `pyproject.toml`, so the build places them in
`torch_tweak-*.dist-info/licenses/` in the wheel and at the top level of the
sdist. No extra flags are needed.

### Examples

Each example is a standalone package and is built the same way:
```shell
cd examples/ResNet
uv build --wheel
```

Each example's `LICENSE` and `third-party-programs.txt` entries are **symlinks**
to the canonical files at the repository root. Hatchling includes their contents
in the wheel's `.dist-info/licenses/` directory. Build wheels (and wheels only)
directly from the checkout; example's sdist cannot safely carry symlinks that
point outside its source tree.

Everyday workflows:
```shell
uv sync          # installs the example into .venv
uv run tune      # entry points keep working
pip install .    # pip path, checked by the nightly workflow in a representative example
```

### Building the docs locally

If you already ran `uv sync --extra xpu --extra dev`, the doc dependencies are installed
and you can skip the first step.

Install only the doc dependencies (the same setup CI uses):

```shell
uv sync --no-default-groups --extra doc
```

Build the static site into `./site/`:

```shell
uv run properdocs build
```

Start a live-reload server at <http://127.0.0.1:8000>. It rebuilds the site
whenever you save a file under `docs/`, `torch_tweak/` or `examples/`:

```bash
uv run properdocs serve
```

#### How staging works

A few pages of the site come from files outside `docs/`: `ChangeLog.md`,
`LICENSE`, and the READMEs under `examples/`. The `scripts/stage_docs.py`
ProperDocs hook copies them into `docs/` before every build, including
live-reload rebuilds, so you never need to copy them manually. One file is
renamed when staged:

- `LICENSE` is staged as `docs/LICENSE.md`. ProperDocs renders only Markdown
  files as pages, so without the `.md` extension it could not be listed in the
  navigation.

The copies are gitignored and overwritten on every build. Always edit the
original files, not the copies in `docs/`.

Community files such as this guide, `SECURITY.md`, `CODE_OF_CONDUCT.md` and
`COMMIT_CONVENTION.md` are not part of the site. The navigation links to them
on GitHub, because they always apply as they are on `main`, not per release.

#### Writing links

Links in `docs/` and in staged files are written for the docs site, not for
GitHub. Link only to other pages of the site, with paths relative to the
staged location in `docs/` (e.g. `../LICENSE.md` from `docs/learn/`). Such
links may not work when browsing the files on GitHub. Do not link to other
files in this repository, such as `README.md` or scripts in `examples/`,
because the site does not contain them.

CI builds the docs with `properdocs build --strict`, so broken links between
pages fail the build. Links to external sites are not checked. Run the same
command locally before opening a pull request.

## Code style

- Formatting and linting are done with [Ruff](https://docs.astral.sh/ruff/).
- Docstrings follow the Google convention.
- Use plain ASCII in code and comments (for example, use `-` instead of
  typographic dashes, and avoid arrows or other special symbols).

Run the linters before pushing:

```bash
uv run ruff check --fix && uv run ruff format
uv run pre-commit run --all-files
```


Installing the hooks lets them run automatically on every commit:

```bash
uv run pre-commit install
```

The `ruff` version pinned in `pyproject.toml` must match the
`ruff-pre-commit` revision in `.pre-commit-config.yaml`. CI fails if they
differ. Bare that in mind when updating ruff checker.

## License headers

Every new source file must start with an SPDX license header, for example:

```python
# Copyright (c) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
```

Parts of this project were forked from
[ai-dynamo/aitune](https://github.com/ai-dynamo/aitune). When modifying a file
that carries an NVIDIA copyright line, keep that line unchanged, and add the
Intel copyright and the `NOTE: This file has been modified by Intel
Corporation.` notice.

The `fix-copyright-headers` pre-commit hook adds missing headers, and the
License Check workflow (`.github/scripts/check_licenses.py`) enforces these
rules on every pull request.

## Commit messages

Commit titles follow the convention described in
[COMMIT_CONVENTION.md](COMMIT_CONVENTION.md):

```
<type>(<scope>): <short description>
```

For example: `chore(ci): fix nightly workflow`.

### Sign your work

All commits must be signed off to certify that you wrote the change or
otherwise have the right to submit it under the project license, as stated in
the [Developer Certificate of Origin](https://developercertificate.org/)
(DCO). Add a sign-off line using `git commit -s`:

```
Signed-off-by: Jane Doe <jane.doe@example.com>
```

Use your real name and an email address that matches your Git configuration.

## Pull requests

1. Fork the repository and create a topic branch from `main`. Direct commits
   to `main` are blocked by a pre-commit hook.
2. Keep pull requests focused on a single change. Split unrelated changes into
   separate pull requests.
3. Make sure tests, linters and the license check pass locally.
4. For new features, update documentation in `docs/` and `README.md` when the behavior a user sees changes.
   Leave `ChangeLog.md` for the release. `RELEASE_STEPS.md` says how that section is written.
5. Open a pull request against `main` with a clear description of the change
   and links to related issues (for example, `Closes #123`), if applicable.

CI runs linting and the license check on every pull request. GPU tests run
only on the upstream repository, since forks do not have access to the
required hardware.

A maintainer will review your pull request and may ask for changes before
merging it.

### Docker security checks

The reusable Checks workflow scans the Dockerfiles under `.github/docker/`
for misconfigurations and fails on High or Critical findings.

The GPU image upgrades base packages during each build, omits recommended
packages, and runs as the unprivileged `runner` user by default. For CI setup
that installs packages, explicitly use `docker run --user root` or set the
job container's `options: --user root`. For GPU access as `runner`, pass
`--device=/dev/dri` and `--group-add` with the host GPU device's group ID.

## License

By contributing to Torch Tweak, you agree that your contributions will be
licensed under the [Apache License 2.0](LICENSE).
