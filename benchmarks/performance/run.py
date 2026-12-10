# Copyright (c) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Run `tweak` on the cases of the performance report and save the results as JSON.

Every case runs in its own process, so one case cannot change the memory or the caches of the next.
"""

import argparse
import json
import logging
import os
import platform
import subprocess  # nosec B404
import sys
import time
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

logger = logging.getLogger("benchmarks.performance")

PACKAGES = [
    "torch-tweak",
    "torch",
    "torchao",
    "openvino",
    "triton-xpu",
    "intel-sycl-rt",
    "timm",
    "transformers",
    "diffusers",
    "numpy",
]
DRIVER_PACKAGES = ["libze-intel-gpu1", "intel-opencl-icd", "libze1"]
UNFINISHED = "The case did not finish: the process crashed or was stopped."


class TuningLog(logging.Handler):
    """Collects the result of every backend on every tuned module from the log of the tune strategy.

    The strategy keeps throughputs without module names and reports failures only in the log.
    """

    def __init__(self) -> None:
        super().__init__(level=logging.INFO)
        self.modules: list[dict[str, Any]] = []
        self._depth: int | None = None
        self._backend: str | None = None

    def emit(self, record: logging.LogRecord) -> None:
        template = record.msg if isinstance(record.msg, str) else ""
        args = record.args if isinstance(record.args, tuple) else ()
        if template.startswith("Tuning the model cut at depth"):
            self._depth = args[0]
        elif "Executing strategy" in template:
            _, module, graph = args
            self.modules.append({"module": module, "graph": str(graph), "depth": self._depth, "backends": {}})
        elif template.endswith("backend: %s"):
            self._backend = args[0]
        elif "backend profiled" in template:
            throughput, batch_size = args
            self.modules[-1]["backends"][self._backend] = {"throughput": throughput, "batch_size": batch_size}
        elif "backend failed" in template:
            error_type, reason, log_file = args
            error = f"{error_type}: {reason}"
            detail = _error_end(log_file, str(reason))
            if detail and detail not in error:
                error += f" {detail}"
            self.modules[-1]["backends"][self._backend] = {"error": error}
        elif "failed to activate" in template:
            backend, error = args
            self.modules[-1]["backends"].setdefault(backend, {})["activation_error"] = str(error)
        elif "Selected %s for module" in template:
            self.modules[-1]["selected"] = args[0]


def _error_end(path: Any, reason: str) -> str | None:
    """The last line of the error in the build log of a backend, when the log holds the error.

    The `torch_tweak` log keeps only the first line of a multi-line error.
    `tweak` with `clear_cache=True` deletes the build log at the start of the next case.
    """
    try:
        text = Path(str(path)).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    start = text.rfind(reason.strip()) if reason.strip() else -1
    if start < 0:
        return None
    lines = [line.strip() for line in text[start:].splitlines() if line.strip()]
    return lines[-1] if len(lines) > 1 else None


def _package_versions() -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for package in PACKAGES:
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = None
    return versions


def _driver_packages() -> dict[str, str]:
    """Versions of the installed GPU driver packages. Empty without dpkg."""
    try:
        completed = subprocess.run(  # nosec B603 B607
            ["dpkg-query", "-W", "-f=${Package} ${Version}\\n", *DRIVER_PACKAGES],
            capture_output=True,
            text=True,
            check=False,
        )
    except FileNotFoundError:
        return {}
    return dict(line.split(" ", 1) for line in completed.stdout.splitlines() if " " in line)


def _os_name() -> str:
    try:
        return platform.freedesktop_os_release()["PRETTY_NAME"]
    except OSError:
        return platform.platform()


def _cpu_name() -> str:
    for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
        if line.startswith("model name"):
            return line.split(":", 1)[1].strip()
    return platform.processor()


def _environment() -> dict[str, Any]:
    import torch

    properties = torch.xpu.get_device_properties(0)
    return {
        "gpu": torch.xpu.get_device_name(0),
        "gpu_memory_gib": round(properties.total_memory / 2**30, 1),
        "gpu_driver": properties.driver_version,
        "driver_packages": _driver_packages(),
        "cpu": _cpu_name(),
        "os": _os_name(),
        "kernel": platform.release(),
        "python": platform.python_version(),
        "packages": _package_versions(),
        "env": {name: os.environ.get(name) for name in ("EnableLEO", "ZE_AFFINITY_MASK")},
    }


def _depth_record(depth: Any) -> dict[str, Any]:
    return {
        "depth": depth.depth,
        "modules": depth.module_paths,
        "latency_s": None if depth.error or not depth.latencies else depth.total_latency,
        "error": depth.error,
    }


def _write(record: dict[str, Any], output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(record, indent=1, default=str) + "\n", encoding="utf-8")


def run_case(name: str, output: Path, max_depth: int | None) -> None:
    """Tune one case and write its result to `output`.

    A record marked as unfinished is written first, so a crash or a hang still leaves one.
    """
    from cases import CASES_BY_NAME

    import torch_tweak.torch as tt

    case = CASES_BY_NAME[name]
    tweak_kwargs = case.tweak_kwargs if max_depth is None else {**case.tweak_kwargs, "max_depth": max_depth}
    tuning_log = TuningLog()
    # `tweak` replaces the handlers of the root logger, but not those of the `torch_tweak` logger.
    logging.getLogger("torch_tweak").addHandler(tuning_log)
    record: dict[str, Any] = {
        "case": {
            "name": case.name,
            "family": case.family,
            "model": case.model,
            "inputs": case.inputs,
            "dtype": str(case.dtype).removeprefix("torch."),
            "batch_size": case.batch_size,
            "tweak_kwargs": tweak_kwargs,
        },
        "environment": _environment(),
    }
    _write({**record, "error": UNFINISHED}, output)
    start = time.monotonic()
    try:
        obj, dataset, kwargs = case.build(case)
        tweak_start = time.monotonic()
        result = tt.tweak(obj, dataset, batch_sizes=[case.batch_size], clear_cache=True, **kwargs, **tweak_kwargs)
        record["tweak_time_s"] = time.monotonic() - tweak_start
        baseline = sum(result.baseline.values())
        best = next((depth for depth in result.depths if depth.depth == result.best_depth), None)
        record["result"] = {
            "baseline_s": baseline,
            "best_depth": result.best_depth,
            "tuned_s": best.total_latency if best else baseline,
            "depths": [_depth_record(depth) for depth in result.depths],
            "summary": str(result),
        }
    except Exception as error:
        logger.exception("Case %s failed.", name)
        record["error"] = f"{type(error).__name__}: {error}"
    record["modules"] = tuning_log.modules
    record["wall_time_s"] = time.monotonic() - start
    _write(record, output)


def main() -> None:
    """Entry point."""
    from cases import CASES

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", action="append", help="Case to run, all cases by default. Repeatable.")
    parser.add_argument("--output", type=Path, required=True, help="Directory for one JSON file per case.")
    parser.add_argument("--skip-existing", action="store_true", help="Skip cases that already have a result.")
    parser.add_argument("--max-depth", type=int, help="Override the deepest cut `tweak` tries in every case.")
    parser.add_argument("--timeout", type=float, default=180, help="Minutes before a case is stopped.")
    parser.add_argument("--single", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

    if args.single:
        run_case(args.case[0], args.output / f"{args.case[0]}.json", args.max_depth)
        return

    args.output.mkdir(parents=True, exist_ok=True)
    for name in args.case or [case.name for case in CASES]:
        output = args.output / f"{name}.json"
        if args.skip_existing and output.exists() and _load(output).get("error") != UNFINISHED:
            logger.info("Skipping %s, %s exists.", name, output)
            continue
        logger.info("Running %s.", name)
        command = [sys.executable, __file__, "--single", "--case", name, "--output", str(args.output)]
        if args.max_depth is not None:
            command += ["--max-depth", str(args.max_depth)]
        with open(args.output / f"{name}.log", "w", encoding="utf-8") as log_file:
            try:
                completed = subprocess.run(  # nosec B603
                    command, stdout=log_file, stderr=subprocess.STDOUT, check=False, timeout=args.timeout * 60
                )
            except subprocess.TimeoutExpired:
                logger.error("Case %s did not finish in %s min, see %s.log.", name, args.timeout, name)
                _mark_timeout(output, args.timeout)
                continue
        if completed.returncode != 0 or not output.exists():
            logger.error("Case %s exited with %s, see %s.log.", name, completed.returncode, name)


def _load(output: Path) -> dict[str, Any]:
    return json.loads(output.read_text(encoding="utf-8"))


def _mark_timeout(output: Path, timeout: float) -> None:
    if not output.exists():
        return
    record = _load(output)
    if record.get("error") == UNFINISHED:
        record["error"] = f"The case did not finish in {timeout:g} min."
        _write(record, output)


if __name__ == "__main__":
    main()
