<!--
Copyright (c) 2026 Intel Corporation
SPDX-License-Identifier: Apache-2.0
-->
---
name: performance-report
description: >-
  Measures Torch Tweak on a set of models and publishes the results in
  PERFORMANCE.md. Use when the user asks to benchmark a release, refresh the
  performance report, add GPUs or models to it, or reproduce its numbers.
---

# Measure and publish performance

`PERFORMANCE.md` at the repository root reports one Torch Tweak release.
The harness lives in `benchmarks/performance/`:

- `cases.py` lists the cases: model, input shape, dtype, batch size, and `tweak` arguments.
- `run.py` runs `tweak` on every case in its own process and writes one JSON per case.
- `report.py` reads the JSON files, draws the SVG figures, and fills the blocks of `PERFORMANCE.md`.

Results live in `benchmarks/performance/results/<version>/<gpu>/`.
Figures live in `benchmarks/performance/results/<version>/figures/`.
Results of earlier versions stay in the tree.

## Ask first

- **Hardware.** The user names the GPUs and the hosts that carry them.
  When the user names none, use the GPU of the local host.
  Never assume a host or a GPU the user did not name.
- **Version.** Measure a released wheel or a wheel built from a named commit.
  Never measure an editable install of a dirty tree.
- **Time budget.** A case takes 5 to 60 minutes on one GPU; image generation takes the longest.
  Drop cases or lower `max_depth` in `cases.py` before the run, not during it.

## Build and install the package

Install the package the way a user does.
A released version comes from PyPI.
An unreleased version is built from a clean checkout, as `.github/workflows/reusable_packaging.yml` does:

```bash
git worktree add --detach ../tt-release <commit>
cd ../tt-release
SETUPTOOLS_SCM_PRETEND_VERSION=<version> uv build --out-dir ../perf-<version>/dist
```

Without `SETUPTOOLS_SCM_PRETEND_VERSION` the wheel gets a development version from git.

Create a fresh venv on every host and install with `pip`, not `uv pip`.
`uv pip` reads `[tool.uv.sources]` of a nearby `pyproject.toml` and does not resolve like a user's `pip`.

```bash
uv venv --python 3.14 --seed venv
venv/bin/pip install --index-url https://download.pytorch.org/whl/xpu \
  --extra-index-url https://pypi.org/simple \
  "./dist/torch_tweak-<version>-py3-none-any.whl[xpu]" \
  torchvision timm transformers diffusers accelerate pillow sentencepiece matplotlib
```

Install on the first host, freeze it, and install the other hosts with the frozen versions:

```bash
venv/bin/pip freeze | grep -v '^torch.tweak' > constraints.txt
venv/bin/pip install -c constraints.txt ...   # same command as above, on every other host
```

Check that `pip freeze` matches on every host before the run.
Commit `constraints.txt` next to the results.

## Run

Copy `cases.py` and `run.py` out of the repository before the run.
`run.py` imports `cases.py` once per case, so an edit in the tree changes the cases that have not run yet.

```bash
EnableLEO=1 ZE_AFFINITY_MASK=0 HF_HUB_DISABLE_PROGRESS_BARS=1 \
  nohup venv/bin/python harness/run.py --output results/<gpu> --skip-existing > results/<gpu>/run.log 2>&1 &
```

- `EnableLEO=1` is required on Battlemage GPUs.
  Without it OpenVINO raises `LevelZeroInteropError`, never wins, and the speedups drop.
  The driver reads the variable once per process, so it must be set before Python starts.
- `ZE_AFFINITY_MASK=0` keeps one GPU visible on a host with several GPUs.
- Run one case at a time per GPU, with no other GPU work on the host.
- The models download from Hugging Face on first use.
  On a host behind a proxy, set `https_proxy` before the run.
- `--skip-existing` resumes a stopped run.
  It runs again the cases whose process crashed or was stopped.
  `--case <name>` (repeatable) runs single cases again.
- `--timeout <minutes>` (180 by default) stops a case that hangs and records it as unfinished.
- `--max-depth <n>` overrides the deepest cut for the cases of that run.
  The report shows the override next to the result.

Each case writes `<case>.json` and `<case>.log`.
A case that fails still writes its JSON with an `error` field.
Check every case while the run is going, not only at the end:

- Read the log of every failed case.
- A failure of the model or of a backend is a result and stays in the report.
- A failure of the harness is a bug: fix it in the tree, copy the fix, and run that case again.
- A case that writes nothing to its log for 30 minutes is probably hung.
  Dump its stack with `py-spy dump --native --pid <pid>` before you stop it.
  `py-spy` needs root when `/proc/sys/kernel/yama/ptrace_scope` is 1; ask the user before using `sudo` on a shared host.
  A wait inside the Level Zero driver after an out-of-resources error never returns.
- On a GPU with little memory, deep cuts of large pipelines run out of device memory.
  Run those cases again with a lower `--max-depth` and state the reason in the report.

The full message of a backend error is in its build log under `~/.cache/torch_tweak`.
`run.py` copies the last line of it into the JSON while the log still exists.

## Report

1. Copy the JSON files, not the logs, to `benchmarks/performance/results/<version>/<gpu>/`.
   Copy `constraints.txt` to `benchmarks/performance/results/<version>/`.
2. Point the figure links in `PERFORMANCE.md` at `results/<version>/figures/`.
3. Generate the tables and figures:

   ```bash
   cd benchmarks/performance
   uv run --with matplotlib python report.py --results results/<version> --report ../../PERFORMANCE.md
   ```

4. Write the prose outside the generated blocks: the abstract, the observations, the build commit, and the limitations.
   Every claim cites a number in the tables.
   Keep the sentence "Performance varies by use, configuration and other factors."
   Credit the speedup to the backends, not to Torch Tweak.
   Torch Tweak measures the backends and selects one; the code of the backend makes the model faster.
   Only the part that a cut adds above the fastest single backend belongs to Torch Tweak.
   Write "the backends that `tweak` selects run the model 1.5x faster", not "`tweak` makes the model 1.5x faster".
   Name the backend next to a speedup quoted in the prose.
5. Open the Markdown preview and the SVG files.
   Check that every figure renders and that no table is cut.

`report.py` draws one speedup figure per GPU, `speedup-<gpu>.svg`, and leaves out the cases that failed on that GPU.
Each bar carries the speedup and the backends of the selected cut, and the depth when the cut is deeper than 0.
A backend that runs several modules of the cut carries their count, `Eager ×6`; a cut of one module shows the backend alone.
The Summary table uses the same notation.
The bar ends in green for the part of the speedup that the cut adds above the fastest single backend on the whole model.
The fastest single backend is the speedup at depth 0, or 1x when no backend beats eager there.
The label and the Summary cell give that part as `1.66x (incl. TT 0.05x)`, and omit it when it is zero.
A pipeline has several modules at depth 0 and no single-backend measurement, so it never shows that part.
Credit the green part to Torch Tweak in the prose; credit the rest to the backends.
Link one figure per GPU in the Summary of `PERFORMANCE.md`.

`report.py` overwrites only the text between `<!-- BEGIN name -->` and `<!-- END name -->`.
A new release replaces the report.
The results and figures of the previous release stay under their version directory.
List them under "Earlier releases" in `PERFORMANCE.md`.

## How to read the numbers

- The speedup is the eager latency over the tuned latency, both measured end to end by `tweak`.
  The eager latency is the lower of the two eager measurements before and after tuning.
- The per-module backend numbers come from the profiling of the tune strategy, not from end-to-end timing.
  The tuned model can be faster or slower than the product of its module speedups.
- The harness reads per-module results from the log of the `torch_tweak` logger.
  `tweak` replaces the handlers of the root logger, so the handler is attached to `torch_tweak`.
  A change in the wording of these log messages breaks the harness; `report.py` then shows no modules.

## Add a case

Add a `Case` to `CASES` in `cases.py` with a builder that returns the model, the dataset, and extra `tweak` arguments.
Use synthetic inputs with a fixed seed, unless the model needs real data to take its normal path.
Random token ids must lie inside the vocabulary of the model; small vocabularies need an explicit range.
Run a new case once with `--max-depth 1` before the full run to catch harness errors early.
Keep language models out: the report covers vision, audio, embeddings, and image generation.

## Publish

Follow `.cursor/skills/pr-description/SKILL.md` for the pull request.
Run `uv run pre-commit run --all-files` before the commit.
Name the version, the commit of the wheel, and the GPUs in the description.
