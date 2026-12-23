"""What the cluster tests in this folder share. They need only kubectl and Python.

Each test prints one line per change, so the CI log shows how the cluster scales.
"""

import json
import pathlib
import subprocess
import time
from collections.abc import Callable
from typing import Any

IMAGE = "geoml:ci"
START = time.monotonic()


def say(text: str) -> None:
    print(f"{time.monotonic() - START:5.0f} s  {text}", flush=True)


def kubectl(*args: str, stdin: str | None = None) -> str:
    command = ["kubectl", "-n", "geoml", *args]
    done = subprocess.run(command, input=stdin, capture_output=True, text=True)
    if done.returncode:
        raise SystemExit(f"kubectl {' '.join(args)[:200]} failed:\n{done.stderr}")
    return done.stdout


def get(*args: str) -> dict[str, Any]:
    return json.loads(kubectl("get", *args, "-o", "json"))


def ready(deployment: str) -> int:
    return get("deployment", deployment)["status"].get("readyReplicas", 0)


def wait_for(what: str, condition: Callable[[], bool], timeout: float, watch: str) -> None:
    """Wait for `condition`, printing how many replicas of the deployment `watch` are ready."""
    deadline, last = time.monotonic() + timeout, None
    while not condition():
        if (now := ready(watch)) != last:
            say(f"{now} x {watch}, waiting for {what}")
            last = now
        if time.monotonic() > deadline:
            raise SystemExit(f"timed out waiting for {what}")
        time.sleep(2)
    say(f"{ready(watch)} x {watch}, {what}: yes")


def submit(frames: int) -> str:
    """Start deploy/k8s/job.yaml with this many synthetic frames; returns the job's name."""
    manifest = (pathlib.Path(__file__).parent.parent / "k8s" / "job.yaml").read_text()
    manifest = manifest.replace("synthetic:200", f"synthetic:{frames}").replace(
        "ghcr.io/kamalsky-dev/insar-deformation-platform:latest", IMAGE
    )
    return kubectl("create", "-f", "-", "-o", "name", stdin=manifest).strip()


def finished(job: str) -> bool:
    status = get(job)["status"]
    if status.get("failed"):
        raise SystemExit(f"the job failed:\n{kubectl('logs', job, '--tail=40')}")
    return status.get("succeeded") == 1


def scored(job: str) -> int:
    """Frames in the job's final table that were scored."""
    return sum(",ok," in line for line in kubectl("logs", job).splitlines())
