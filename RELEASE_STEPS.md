<!--
Copyright (c) 2026 Intel Corporation
SPDX-License-Identifier: Apache-2.0
-->
## Torch Tweak Release Steps

This document contains all the steps required to make a new release of Torch Tweak.

As a helper, we use in this guide this variable:
```bash
  VERSION=0.1.0rc1   # New version, including an optional rc suffix (set here as an example)
```

**Note:**
> Before doing the final release, it's recommended to prepare a pre-release version - a "release candidate"
> (or "rc" in short). This requires adding, e.g., `rc1` to the VERSION string. When all tests and checks
> end properly, you can follow up with the final release. If any fix is required, it should be included in
> another rc version (e.g., `0.1.0rc2`).

1. Make sure remotes are up-to-date on your machine (`git remote update`).
1. Make changes for the release.
1. Do the PR.
1. After the PR is merged, create a new tag on the latest commit - it should follow the format:
  `v<major>.<minor>.<patch>` (e.g., `v0.1.0`).
1. Push the tag to the repository.
1. Create a new GitHub release using the tag created in the previous step.

## Prepare a release PR

### Using GitHub Actions

To simplify the process you can run **Prepare release** from the **Actions**
tab on `main`. Its only input is `version`, without the `v` prefix, for example
`0.1.0` or `0.1.0rc1`. The version must not already have a release tag.

The workflow opens a draft PR from `rel-v<VERSION>` to `main`. It prepares release
versions and metadata and drafts a changelog when needed. The section below describes
the steps for a manual release and how to review the PR. Running this workflow again
updates the same branch and PR - **but please note** - it overrides any changes done
on the PR (it starts from `main` again).

The changelog draft groups conventional `feat`/`perf` and `fix`/`security` commits,
plus breaking changes, since the latest reachable stable release tag. CI, docs,
tests, and build scopes are excluded. For a final release after an RC, the workflow
renames the latest RC's changelog entry and adds changes since that RC.

This workflow only prepares the PR. After merging, follow the signing, tagging,
publishing, and announcement steps below. It does not create a tag or publish packages.

### Manually on your machine

Prepare changes for the release:
- Update remotes
  - `git remote update`
- Create local branch, e.g.:
  - `git checkout -b rel-v$VERSION`
- Update the `uv` command:
  - `uv self update`
- Write this version's section in `ChangeLog.md`.
  - Feature pull requests do not add it. This release does.
  - Read the changes since the previous version: the commits after the last release, and the previous section of `ChangeLog.md`.
  - Keep what a user of the library can see.
  - Leave out refactors, CI, and documentation that does not change behavior.
  - Each bullet is one or two lines. Say what is different, then the effect.
  - Use the headings already in the file when this release has them: **Breaking changes**, **Features**, **Fixes**.
  - A breaking change says what breaks and how to migrate.
  - For a major release, say how the API compares with the previous release.
- Update `fallback_version` in `[tool.hatch.version] raw-options` in all `pyproject.toml` files,
  including top-level and examples, and refresh the `uv.lock` files
  - Run commands like:
    ```bash
    sed -i -E "s/(fallback_version = \")[^\"]*\"/\1${VERSION}\"/" pyproject.toml examples/*/pyproject.toml
    git diff --stat   # expect one changed line in every pyproject.toml
    rm uv.lock && uv lock
    for example in examples/*/pyproject.toml; do cd "$(dirname "${example}")" && rm uv.lock && uv lock && cd -; done
    ```
  - The fallback is the last released version, for a build on a machine without access to github's tags
- Update `version` and `date-released` in `CITATION.cff`
- Commit these changes:
  - `git add uv.lock examples CITATION.cff pyproject.toml ChangeLog.md`
  - `git status --porcelain`  # this should print nothing
  - `git commit -m "chore: release v$VERSION"`
- Once all changes are done, [build locally](CONTRIBUTING.md#building-packages) from a clean worktree
  (and/or verify changes on CI), including:
  - Verify if scanners/linters/checkers passed
  - Make sure packaging workflow builds properly (you can check that on your fork)
  - Verify if version is set properly in the package
- Do the Pull Request

## Publish changes

- Once the PR is merged, tag its commit and verify the tag is properly signed:
  - `git remote update`
  - `git switch -C main origin/main`
  - `git tag -a -s -m "Version $VERSION" v$VERSION`
  - `git verify-tag v$VERSION`
- Push the new tag
  - `git push origin v$VERSION --dry-run`
  - Note `--dry-run` in the above command - before actual push, make sure you're using the right remote!
- Once the tag is pushed, run `release.yml` workflow from the new tag to publish it
  - Firstly publish it to testPyPi and verify if workflow passed,
  - If the release is good, publish it once more, this time to PyPi

## Announce release

To make the release official:
- Go to [GitHub's releases tab](https://github.com/intel/torch-tweak/releases/new):
  - Tag version: `v$VERSION`
  - Release title: `Torch Tweak $VERSION`
  - Description: copy entry from `ChangeLog.md` and format it (e.g., no characters limit in line)
- Announce the release in all appropriate channels

## More information

To assure the community that the release is a valid package from Torch Tweak maintainers, it's recommended to sign the release
commit and the tag (`-S`/`-s` parameters in commands above). If you require to generate a GPG key follow
[these steps](https://docs.github.com/en/authentication/managing-commit-signature-verification/generating-a-new-gpg-key).
After that you'd also have to add this new key to your GitHub account - please do the steps in
[this guide](https://docs.github.com/en/authentication/managing-commit-signature-verification/telling-git-about-your-signing-key).
