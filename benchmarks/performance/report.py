# Copyright (c) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Build the figures and tables of PERFORMANCE.md from the JSON results of `run.py`.

Generated content goes between `<!-- BEGIN name -->` and `<!-- END name -->` markers.
Text outside the markers is kept.
"""

import argparse
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from cases import CASES  # noqa: E402
from matplotlib.colors import LogNorm  # noqa: E402
from run import DRIVER_PACKAGES  # noqa: E402

BACKENDS = {
    "XPUGraphBackend()": "XPU graph",
    "TorchInductorBackend()": "Inductor",
    "OpenVINOBackend()": "OpenVINO",
    "TorchEagerBackend()": "Eager",
}
COLORS = ["#0068B5", "#E69F00", "#009E73", "#CC79A7", "#56B4E9"]
CUT_GAIN_COLOR = "#009E73"
FAILED_COLOR = "#D9D9D9"
CASE_ORDER = {case.name: index for index, case in enumerate(CASES)}
MAX_MODULE_ROWS = 15
MAX_FAILURE_EXAMPLES = 3
FAILURE_MARKS = {"failed": "fail", "wrong output": "wrong"}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "svg.fonttype": "path",
    "svg.hashsalt": "torch-tweak",
})


@dataclass
class Run:
    """The result of one case on one GPU."""

    gpu: str
    record: dict[str, Any]

    @property
    def case(self) -> dict[str, Any]:
        return self.record["case"]

    @property
    def result(self) -> dict[str, Any] | None:
        return self.record.get("result")

    @property
    def speedup(self) -> float | None:
        if not self.result:
            return None
        return self.result["baseline_s"] / self.result["tuned_s"]

    @property
    def single_backend_speedup(self) -> float | None:
        """Speedup of the fastest single backend on the whole model, or of the selected cut when it is the whole model.

        Depth 0 of a model of one module runs it in the one backend that the strategy selects.
        Eager PyTorch is one of the backends, so the speedup is at least 1.
        """
        if not self.result:
            return None
        if not self.result["best_depth"] or self.whole_model() is None:
            return self.speedup
        return max(1.0, self.depth_speedups().get(0) or 1.0)

    @property
    def cut_gain(self) -> float:
        """The part of the speedup that comes from cutting the model and running its parts in different backends."""
        return max(0.0, self.speedup - self.single_backend_speedup) if self.result else 0.0

    def depth_speedups(self) -> dict[int, float | None]:
        baseline = self.result["baseline_s"]
        return {d["depth"]: baseline / d["latency_s"] if d["latency_s"] else None for d in self.result["depths"]}

    def cut_modules(self, depth: int) -> list[dict[str, Any]]:
        """Module records of the cut at `depth`, in the order of the cut."""
        paths = next(d["modules"] for d in self.result["depths"] if d["depth"] == depth)
        records = []
        for path in paths:
            if path:
                found = [m for m in self.record["modules"] if m["module"] == path.lstrip(".")]
            else:
                found = [m for m in self.record["modules"] if m["depth"] == 0][:1]
            # A module whose tuning failed before any backend ran has no record.
            records += found or [{"module": path.lstrip("."), "graph": "0", "depth": depth, "backends": {}}]
        return records

    def whole_model(self) -> dict[str, Any] | None:
        """The module record of the whole model, when the cut at depth 0 is one module."""
        depth_0 = [d for d in self.result["depths"] if d["depth"] == 0] if self.result else []
        if not depth_0 or depth_0[0]["modules"] != [""]:
            return None
        modules = self.cut_modules(0)
        return modules[0] if len(modules) == 1 else None


def gpu_label(name: str) -> str:
    """'Intel(R) Arc(TM) Pro B70 Graphics' -> 'Arc Pro B70'."""
    return re.sub(r"\s+", " ", re.sub(r"Intel\(R\)|\(TM\)|Graphics", "", name)).strip()


def relative_speed(backends: dict[str, Any]) -> dict[str, float | None]:
    """Throughput of every backend divided by the eager throughput. None for a failed backend."""
    eager = backends.get("TorchEagerBackend()", {}).get("throughput")
    return {
        name: (entry["throughput"] / eager if eager and "throughput" in entry else None)
        for name, entry in backends.items()
    }


def failure(entry: dict[str, Any]) -> str | None:
    """'wrong output' for a backend rejected by the correctness check, 'failed' for another error, else None."""
    if "error" not in entry:
        return None
    return "wrong output" if entry["error"].startswith("CorrectnessMismatchError") else "failed"


def selected_counts(modules: list[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for module in modules:
        label = BACKENDS.get(module.get("selected"), "untuned")
        counts[label] = counts.get(label, 0) + 1
    return dict(sorted(counts.items(), key=lambda item: -item[1]))


def describe_counts(counts: dict[str, int]) -> str:
    if len(counts) == 1 and next(iter(counts.values())) == 1:
        return next(iter(counts))
    return ", ".join(f"{label} \u00d7{count}" for label, count in counts.items())


def geomean(values: list[float]) -> float:
    return math.exp(sum(math.log(v) for v in values) / len(values))


def load(results: Path) -> dict[str, list[Run]]:
    runs: dict[str, list[Run]] = {}
    for path in sorted(results.glob("*/*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        gpu = gpu_label(record["environment"]["gpu"])
        runs.setdefault(gpu, []).append(Run(gpu, record))
    for gpu_runs in runs.values():
        gpu_runs.sort(key=lambda run: CASE_ORDER.get(run.case["name"], len(CASE_ORDER)))
    return dict(sorted(runs.items(), key=lambda item: -item[1][0].record["environment"]["gpu_memory_gib"]))


def case_names(runs: dict[str, list[Run]]) -> list[str]:
    names = {run.case["name"] for gpu_runs in runs.values() for run in gpu_runs}
    return sorted(names, key=lambda name: CASE_ORDER.get(name, len(CASE_ORDER)))


def find(runs: dict[str, list[Run]], gpu: str, name: str) -> Run | None:
    return next((run for run in runs[gpu] if run.case["name"] == name), None)


def _save(fig: Any, output: Path, **kwargs: Any) -> None:
    """Save `fig` as SVG without the trailing spaces that matplotlib writes."""
    fig.savefig(output, **kwargs)
    plt.close(fig)
    lines = output.read_text(encoding="utf-8").splitlines()
    output.write_text("\n".join(line.rstrip() for line in lines) + "\n", encoding="utf-8")


def speedup_figure_name(gpu: str) -> str:
    """'Arc Pro B70' -> 'speedup-arc-pro-b70.svg'."""
    return f"speedup-{gpu.lower().replace(' ', '-')}.svg"


def selection(run: Run) -> str:
    """The backends that run the selected cut, preceded by its depth when the cut is deeper than the whole model."""
    depth = run.result["best_depth"]
    if depth is None:
        return "left in eager"
    backends = describe_counts(selected_counts(run.cut_modules(depth)))
    return backends if depth == 0 else f"depth {depth}: {backends}"


def fmt_total(run: Run, bold: bool = False) -> str:
    """'1.66x (incl. TT 0.05x)', or '4.63x' when the cut adds nothing to the fastest single backend."""
    text = f"**{run.speedup:.2f}x**" if bold else f"{run.speedup:.2f}x"
    return text + (f" (incl. TT {run.cut_gain:.2f}x)" if round(run.cut_gain, 2) > 0 else "")


def figure_speedup(runs: list[Run], gpu: str, color: str, output: Path) -> None:
    """One bar per case that `tweak` finished on `gpu`, labeled with the speedup and the selected backends.

    The bar ends in `CUT_GAIN_COLOR` for the part of the speedup above the fastest single backend.
    """
    tuned = [run for run in runs if run.result]
    rows = range(len(tuned))
    fig, ax = plt.subplots(figsize=(7.5, 0.28 * len(tuned) + 1.0))
    single = [run.single_backend_speedup for run in tuned]
    ax.barh(rows, single, height=0.7, color=color, edgecolor="none", label="Fastest single backend on the whole model")
    gains = [run.cut_gain for run in tuned]
    if any(round(gain, 2) > 0 for gain in gains):
        ax.barh(
            rows,
            gains,
            left=single,
            height=0.7,
            color=CUT_GAIN_COLOR,
            edgecolor="none",
            label="Torch Tweak: cut into parts that run in different backends",
        )
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2, frameon=False, fontsize=7)
    for row, run in zip(rows, tuned, strict=True):
        ax.text(run.speedup + 0.05, row, f"{fmt_total(run)}, {selection(run)}", va="center", fontsize=7)
    ax.axvline(1.0, color="black", linewidth=0.8, linestyle="--")
    ax.set_yticks(range(len(tuned)), [run.case["name"] for run in tuned])
    ax.invert_yaxis()
    ax.set_title(gpu, fontsize=9)
    ax.set_xlabel("Speedup of the selected backends over eager PyTorch (higher is better, dashed line = 1x)")
    ax.set_xlim(0, max(run.speedup for run in tuned) * 1.15)
    _save(fig, output, bbox_inches="tight")


def _heatmap(
    ax: Any,
    matrix: list[list[float | None]],
    rows: list[str],
    columns: list[str],
    title: str,
    notes: list[list[str]] | None = None,
) -> Any:
    """`notes` holds the text of the cells without a value, "-" by default."""
    finite = [v for row in matrix for v in row if v]
    norm = LogNorm(vmin=min(min(finite), 1 / max(finite)), vmax=max(max(finite), 1 / min(finite)))
    ax.set_facecolor(FAILED_COLOR)
    masked = [[v if v else float("nan") for v in row] for row in matrix]
    image = ax.imshow(masked, cmap="RdBu", norm=norm, aspect="auto")
    for i, row in enumerate(matrix):
        for j, value in enumerate(row):
            text = (notes[i][j] if notes else "-") if value is None else f"{value:.2f}"
            dark = value is not None and abs(math.log(value)) > 0.6 * math.log(norm.vmax)
            ax.text(j, i, text, ha="center", va="center", fontsize=7, color="white" if dark else "black")
    ax.set_xticks(range(len(columns)), columns, rotation=30, ha="right")
    ax.set_yticks(range(len(rows)), rows)
    ax.set_title(title, fontsize=9)
    for spine in ax.spines.values():
        spine.set_visible(False)
    return image


def _colorbar(fig: Any, image: Any, axes: Any, label: str) -> None:
    bar = fig.colorbar(image, ax=axes[0].tolist(), label=label, shrink=0.8)
    ticks = [t for t in (1 / 8, 1 / 4, 1 / 2, 1, 2, 4, 8, 16) if image.norm.vmin <= t <= image.norm.vmax]
    bar.set_ticks(ticks, labels=[f"{t:g}" for t in ticks])
    bar.minorticks_off()


def figure_backends(runs: dict[str, list[Run]], output: Path) -> None:
    columns = list(BACKENDS.values())
    gpus = list(runs)
    names = [name for name in case_names(runs) if any((r := find(runs, g, name)) and r.whole_model() for g in gpus)]
    fig, axes = plt.subplots(1, len(gpus), figsize=(3.6 * len(gpus) + 1, 0.3 * len(names) + 1.6), squeeze=False)
    image = None
    for ax, gpu in zip(axes[0], gpus, strict=True):
        matrix = []
        notes = []
        for name in names:
            run = find(runs, gpu, name)
            whole = run.whole_model() if run else None
            backends = whole["backends"] if whole else {}
            speeds = relative_speed(backends)
            matrix.append([speeds.get(key) for key in BACKENDS])
            notes.append([FAILURE_MARKS.get(failure(backends.get(key, {})), "-") for key in BACKENDS])
        image = _heatmap(ax, matrix, names, columns, gpu, notes)
        if ax is not axes[0][0]:
            ax.set_yticklabels([])
    _colorbar(fig, image, axes, "Throughput relative to eager")
    _save(fig, output, bbox_inches="tight")


def figure_depths(runs: dict[str, list[Run]], output: Path) -> None:
    gpus = list(runs)
    names = case_names(runs)
    max_depth = max(d["depth"] for gpu_runs in runs.values() for r in gpu_runs if r.result for d in r.result["depths"])
    columns = [f"depth {d}" for d in range(max_depth + 1)]
    fig, axes = plt.subplots(1, len(gpus), figsize=(3.6 * len(gpus) + 1, 0.3 * len(names) + 1.6), squeeze=False)
    image = None
    for ax, gpu in zip(axes[0], gpus, strict=True):
        matrix = []
        selected = []
        for name in names:
            run = find(runs, gpu, name)
            speeds = run.depth_speedups() if run and run.result else {}
            matrix.append([speeds.get(d) for d in range(max_depth + 1)])
            selected.append(run.result["best_depth"] if run and run.result else None)
        image = _heatmap(ax, matrix, names, columns, gpu)
        for row, depth in enumerate(selected):
            if depth is not None:
                ax.add_patch(plt.Rectangle((depth - 0.5, row - 0.5), 1, 1, fill=False, linewidth=1.5, color="black"))
        if ax is not axes[0][0]:
            ax.set_yticklabels([])
    _colorbar(fig, image, axes, "Speedup over eager (box = selected depth)")
    _save(fig, output, bbox_inches="tight")


def table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines)


def fmt_speedup(value: float | None) -> str:
    return "failed" if value is None else f"{value:.2f}x"


def summary_table(runs: dict[str, list[Run]]) -> str:
    gpus = list(runs)
    header = ["Case", "Task", "Input", "Batch", *gpus]
    rows = []
    for name in case_names(runs):
        first = next(r for g in gpus if (r := find(runs, g, name)))
        case = first.case
        row = [f"[{name}](#{name})", case["family"], case["inputs"], str(case["batch_size"])]
        for gpu in gpus:
            run = find(runs, gpu, name)
            if not run or not run.result:
                row.append("failed" if run else "not run")
                continue
            depth = run.result["best_depth"]
            total = fmt_total(run, bold=True)
            if depth is None:
                cell = f"{total}, left in eager"
            else:
                cell = f"{total}, depth {depth}: {describe_counts(selected_counts(run.cut_modules(depth)))}"
            changed = {k: v for k, v in run.case["tweak_kwargs"].items() if case["tweak_kwargs"].get(k) != v}
            row.append(cell + "".join(f" (`{k}={v}`)" for k, v in changed.items()))
        rows.append(row)
    geo = ["**Geometric mean**", "", "", ""]
    for gpu in gpus:
        speedups = [r.speedup for r in runs[gpu] if r.speedup]
        geo.append(f"**{geomean(speedups):.2f}x** over {len(speedups)} cases")
    rows.append(geo)
    return table(header, rows)


def wins_table(runs: dict[str, list[Run]]) -> str:
    header = ["GPU", *BACKENDS.values(), "Cases"]
    rows = []
    for gpu, gpu_runs in runs.items():
        wins = dict.fromkeys(BACKENDS.values(), 0)
        modules = dict.fromkeys(BACKENDS.values(), 0)
        for run in gpu_runs:
            whole = run.whole_model()
            if whole and whole.get("selected") in BACKENDS:
                wins[BACKENDS[whole["selected"]]] += 1
            if run.result and run.result["best_depth"] is not None:
                for label, count in selected_counts(run.cut_modules(run.result["best_depth"])).items():
                    modules[label] = modules.get(label, 0) + count
        whole_cases = sum(1 for run in gpu_runs if run.whole_model())
        rows.append([
            f"{gpu}, fastest on the whole model",
            *(str(wins[b]) for b in BACKENDS.values()),
            str(whole_cases),
        ])
        rows.append([f"{gpu}, modules of the selected cuts", *(str(modules[b]) for b in BACKENDS.values()), ""])
    return table(header, rows)


def environment_table(runs: dict[str, list[Run]]) -> str:
    gpus = list(runs)
    environments = {gpu: runs[gpu][0].record["environment"] for gpu in gpus}
    fields = [
        ("GPU", lambda e: e["gpu"]),
        ("GPU memory", lambda e: f"{e['gpu_memory_gib']} GiB"),
        ("Level Zero driver", lambda e: e["gpu_driver"]),
        *(
            (f"`{package}`", lambda e, package=package: e.get("driver_packages", {}).get(package, "-"))
            for package in DRIVER_PACKAGES
        ),
        ("CPU", lambda e: e["cpu"]),
        ("OS", lambda e: e["os"]),
        ("Linux kernel", lambda e: e["kernel"]),
        ("Python", lambda e: e["python"]),
        ("EnableLEO", lambda e: str(e["env"].get("EnableLEO"))),
    ]
    packages = list(next(iter(environments.values()))["packages"])
    rows = [[label, *(f(environments[g]) for g in gpus)] for label, f in fields]
    rows += [[f"`{p}`", *(str(environments[g]["packages"].get(p)) for g in gpus)] for p in packages]
    return table(["", *gpus], rows)


def failures_tables(runs: dict[str, list[Run]]) -> str:
    """The cases that failed, and the backend errors over all cases, counted by tuned module."""
    failed_cases = [
        [f"[{run.case['name']}](#{run.case['name']})", gpu, f"`{run.record.get('error', '')[:160]}`"]
        for gpu, gpu_runs in runs.items()
        for run in gpu_runs
        if not run.result
    ]
    errors: dict[tuple[str, str], dict[str, Any]] = {}
    for gpu, gpu_runs in runs.items():
        for run in gpu_runs:
            for module in run.record["modules"]:
                for key, entry in module["backends"].items():
                    kind = failure(entry)
                    if not kind:
                        continue
                    message = (
                        "output differs from eager beyond the tolerance" if kind == "wrong output" else entry["error"]
                    )
                    message = re.sub(r"\d+", "N", message.split("(log file")[0].strip())[:120]
                    row = errors.setdefault((BACKENDS.get(key, key), message), {"modules": 0, "cases": set()})
                    row["modules"] += 1
                    row["cases"].add(f"{run.case['name']} ({gpu})")
    error_rows = [
        [label, f"`{message}`", str(row["modules"]), str(len(row["cases"]))]
        for (label, message), row in sorted(errors.items(), key=lambda item: -item[1]["modules"])
    ]
    return "\n\n".join([
        table(["Case", "GPU", "Error"], failed_cases),
        table(["Backend", "Error", "Tuned modules", "Case runs"], error_rows),
    ])


def _module_rows(modules: list[dict[str, Any]]) -> list[list[str]]:
    def eager_time(module: dict[str, Any]) -> float:
        eager = module["backends"].get("TorchEagerBackend()", {})
        return eager.get("batch_size", 1) / eager["throughput"] if "throughput" in eager else 0.0

    rows = []
    for module in sorted(modules, key=eager_time, reverse=True)[:MAX_MODULE_ROWS]:
        speeds = relative_speed(module["backends"])
        cells = []
        for key in BACKENDS:
            if speeds.get(key) is None:
                cells.append(failure(module["backends"].get(key, {})) or "-")
            else:
                text = f"{speeds[key]:.2f}x"
                cells.append(f"**{text}**" if module.get("selected") == key else text)
        name = module["module"] if module["graph"] == "0" else f"{module['module']} (graph {module['graph']})"
        eager_ms = f"{eager_time(module) * 1e3:.3f}" if eager_time(module) else "-"
        rows.append([f"`{name}`", eager_ms, *cells])
    return rows


def _failures(modules: list[dict[str, Any]]) -> list[str]:
    """One line per backend and error: how many modules failed, a few of their names, and the error."""
    failed: dict[tuple[str, str], list[str]] = {}
    for module in modules:
        for key, entry in module["backends"].items():
            kind = failure(entry)
            if kind == "wrong output":
                message = ""
            elif kind:
                message = entry["error"].split("(log file")[0].strip()[:200]
            else:
                continue
            failed.setdefault((BACKENDS.get(key, key), message), []).append(module["module"])
    lines = []
    for (label, message), names in failed.items():
        unique = list(dict.fromkeys(names))
        examples = ", ".join(f"`{name}`" for name in unique[:MAX_FAILURE_EXAMPLES])
        more = ", ..." if len(unique) > MAX_FAILURE_EXAMPLES else ""
        where = f"{len(names)} of {len(modules)} tuned modules ({examples}{more})"
        if message:
            lines.append(f"- {label} failed on {where}: `{message}`")
        else:
            lines.append(f"- {label} gave a wrong output on {where}.")
    return lines


def details(runs: dict[str, list[Run]]) -> str:
    sections = []
    for name in case_names(runs):
        first = next(r for g in runs if (r := find(runs, g, name)))
        case = first.case
        extra = f", `tweak` arguments `{case['tweak_kwargs']}`" if case["tweak_kwargs"] else ""
        lines = [
            f"### {name}",
            "",
            f"{case['family']}. `{case['model']}`, {case['inputs']}, batch size {case['batch_size']}, "
            f"{case['dtype']}{extra}.",
        ]
        for gpu in runs:
            run = find(runs, gpu, name)
            if not run:
                continue
            lines += ["", f"**{gpu}**", ""]
            if run.case["tweak_kwargs"] != case["tweak_kwargs"]:
                lines += [f"`tweak` arguments on this GPU: `{run.case['tweak_kwargs']}`.", ""]
            if not run.result:
                lines.append(f"The case failed: `{run.record.get('error', '')[:300]}`")
                continue
            result = run.result
            lines.append(
                f"Eager {result['baseline_s'] * 1e3:.2f} ms, tuned {result['tuned_s'] * 1e3:.2f} ms, "
                f"speedup {run.speedup:.2f}x, selected depth {result['best_depth']}, "
                f"tuning took {run.record.get('tweak_time_s', 0) / 60:.1f} min."
            )
            depth_rows = []
            for depth in result["depths"]:
                speed = result["baseline_s"] / depth["latency_s"] if depth["latency_s"] else None
                status = "selected" if depth["depth"] == result["best_depth"] else (depth["error"] or "")
                latency = f"{depth['latency_s'] * 1e3:.2f}" if depth["latency_s"] else "-"
                depth_rows.append([
                    str(depth["depth"]),
                    str(len(depth["modules"])),
                    latency,
                    fmt_speedup(speed),
                    status[:80],
                ])
            lines += ["", table(["Depth", "Modules", "Latency (ms)", "Speedup", "Status"], depth_rows)]
            if result["best_depth"] is not None:
                modules = run.cut_modules(result["best_depth"])
                shown = min(len(modules), MAX_MODULE_ROWS)
                lines += [
                    "",
                    "<details>",
                    f"<summary>Backends on the {len(modules)} module{'s' if len(modules) != 1 else ''} "
                    f"of the selected cut ({shown} slowest in eager shown)</summary>",
                    "",
                    "Throughput of every backend relative to eager, from the profiling of the tune strategy. "
                    "The selected backend is in bold.",
                    "",
                    table(["Module", "Eager call (ms)", *BACKENDS.values()], _module_rows(modules)),
                    "",
                    "</details>",
                ]
            failures = _failures(run.record["modules"])
            if failures:
                lines += ["", "Backend failures during tuning, at any depth:", "", *failures]
        sections.append("\n".join(lines))
    return "\n\n".join(sections)


def replace_block(text: str, name: str, content: str) -> str:
    pattern = re.compile(rf"(<!-- BEGIN {name} -->\n).*?(<!-- END {name} -->)", re.DOTALL)
    if not pattern.search(text):
        raise ValueError(f"PERFORMANCE.md has no block {name}")
    return pattern.sub(lambda match: match.group(1) + content + "\n" + match.group(2), text)


def main() -> None:
    """Entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True, help="Directory with one subdirectory per GPU.")
    parser.add_argument("--report", type=Path, required=True, help="The PERFORMANCE.md file to update.")
    args = parser.parse_args()

    runs = load(args.results)
    figures = args.results / "figures"
    figures.mkdir(exist_ok=True)
    for index, (gpu, gpu_runs) in enumerate(runs.items()):
        figure_speedup(gpu_runs, gpu, COLORS[index], figures / speedup_figure_name(gpu))
    figure_backends(runs, figures / "backends.svg")
    figure_depths(runs, figures / "depths.svg")

    text = args.report.read_text(encoding="utf-8")
    for name, content in {
        "summary": summary_table(runs),
        "wins": wins_table(runs),
        "failures": failures_tables(runs),
        "environment": environment_table(runs),
        "details": details(runs),
    }.items():
        text = replace_block(text, name, content)
    args.report.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
