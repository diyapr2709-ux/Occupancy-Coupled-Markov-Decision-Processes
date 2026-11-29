"""Run the jobs of an experiment script on Modal instead of in local processes.

    python experiments/train_agent.py --tier dev --backend modal
    python experiments/sweep_phase_diagram.py --tier dev --backend modal

A job is a call `module.function(job)` into one of SCRIPTS, and each runs in its own
one-CPU container; a launch runs up to MAX_CONTAINERS of them at once (the environment
variable OCMDP_MODAL_MAX_CONTAINERS, default 500, inside the workspace's own limit), so a
step's wall time approaches its longest job. The workspace is the active Modal profile or
the one MODAL_PROFILE names; reports record the --platform label, never the profile. The image pins numpy, torch (CPU build) and gymnasium to the versions
installed locally, and the ocmdp package and the scripts are added from the working
tree when the app starts, so a remote run executes the code the report's git state
describes. Containers are x86-64 Linux: floating-point results need not match a local
arm64 run bit for bit, which is why each report records its backend. Every job of one
report runs on the same backend.
"""

import importlib
import os
import platform
from importlib.metadata import version
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
SCRIPTS = ("train_agent", "sweep_phase_diagram")
PYTHON = ".".join(platform.python_version_tuple()[:2])
PINNED = {name: version(name) for name in ("numpy", "torch", "gymnasium")}
JOB_TIMEOUT = 24 * 3600  # seconds, Modal's ceiling; a 96 000-decision pair is projected from the step-1 probes before the long launches (tools/launch_step1_2026_11_30.sh probe-summary)
MAX_CONTAINERS = int(os.environ.get("OCMDP_MODAL_MAX_CONTAINERS", "500"))  # containers one launch may run at once; the workspace's own limit caps it

# Containers land on different x86 CPUs, and torch and MKL pick SIMD kernels per CPU, which changes
# rounding and, in a chaotic training run, the outcome. Both are pinned to their portable paths, but
# that does not make containers reproduce each other: numpy's and OpenBLAS's dispatch are not pinned,
# and two identical pinned launches trained identically on only 7 of 10 jobs. Seeds are draws.
ARITHMETIC = {"ATEN_CPU_CAPABILITY": "default", "MKL_CBWR": "COMPATIBLE"}

image = (
    modal.Image.debian_slim(python_version=PYTHON)
    .uv_pip_install(f"numpy=={PINNED['numpy']}", f"gymnasium=={PINNED['gymnasium']}")
    .uv_pip_install(f"torch=={PINNED['torch']}", index_url="https://download.pytorch.org/whl/cpu")
    .env(ARITHMETIC)
    .add_local_python_source("ocmdp")
)
for script in SCRIPTS:
    image = image.add_local_file(HERE / f"{script}.py", f"/root/{script}.py")
app = modal.App("ocmdp-experiments", image=image)


# a preempted or failed container is rerun from scratch, so one lost container does not lose its whole launch
@app.function(cpu=1.0, memory=1024, timeout=JOB_TIMEOUT, max_containers=MAX_CONTAINERS, retries=modal.Retries(max_retries=2, initial_delay=10.0))
def run_job(module: str, function: str, job: tuple):
    return getattr(importlib.import_module(module), function)(job)


def run_jobs(calls: list[tuple[str, str, tuple]]) -> list:
    """(module, function, job) triples -> their results, in the same order."""
    unknown = {module for module, _, _ in calls} - set(SCRIPTS)
    if unknown:
        raise ValueError(f"jobs must call into {SCRIPTS}, got {sorted(unknown)}")
    with modal.enable_output(), app.run():
        return list(run_job.starmap(calls))


def description() -> dict:
    return {"name": "modal", "python": PYTHON, "packages": PINNED, "cpu_per_job": 1.0, "environment": ARITHMETIC,
            "max_containers": MAX_CONTAINERS, "job_timeout_s": JOB_TIMEOUT,
            "memory_mib": 1024, "max_retries": 2}  # fmt: skip
