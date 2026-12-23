"""Submit a batch job to the cluster and check that workers follow the load, up and down.

Needs only kubectl and Python. Prints one line per change, so the CI log shows the scaling.
"""

import json
import pathlib
import subprocess
import time

FRAMES = 160
START = time.monotonic()


def kubectl(*args: str, stdin: str | None = None) -> str:
    command = ["kubectl", "-n", "geoml", *args]
    return subprocess.run(command, input=stdin, check=True, capture_output=True, text=True).stdout


def ready_workers() -> int:
    status = json.loads(kubectl("get", "deployment", "worker", "-o", "json"))["status"]
    return status.get("readyReplicas", 0)


def wait_for(what: str, condition, timeout: float) -> None:
    deadline, last = time.monotonic() + timeout, None
    while not condition():
        if (now := ready_workers()) != last:
            print(
                f"{time.monotonic() - START:5.0f} s  {now} workers, waiting for {what}", flush=True
            )
            last = now
        if time.monotonic() > deadline:
            raise SystemExit(f"timed out waiting for {what}")
        time.sleep(2)
    print(f"{time.monotonic() - START:5.0f} s  {what}: yes, {ready_workers()} workers", flush=True)


manifest = (pathlib.Path(__file__).parent.parent / "k8s" / "job.yaml").read_text()
manifest = manifest.replace("synthetic:200", f"synthetic:{FRAMES}").replace(
    "ghcr.io/kamalsky-dev/insar-deformation-platform:latest", "geoml:ci"
)
job = kubectl("create", "-f", "-", "-o", "name", stdin=manifest).strip()


def finished() -> bool:
    status = json.loads(kubectl("get", job, "-o", "json"))["status"]
    if status.get("failed"):
        raise SystemExit(f"the job failed:\n{kubectl('logs', job, '--tail=40')}")
    return status.get("succeeded") == 1


def scaled_up() -> bool:
    if ready_workers() >= 3:
        return True
    if finished():  # raises with the log if the job failed
        raise SystemExit("the job finished before there were 3 workers")
    return False


wait_for("scale-up to 3 workers", scaled_up, timeout=300)
wait_for("the job to finish", finished, timeout=900)
rows = [line for line in kubectl("logs", job).splitlines() if ",ok," in line]
assert len(rows) == FRAMES, f"{len(rows)} of {FRAMES} frames scored"
wait_for("scale-down to 1 worker", lambda: ready_workers() == 1, timeout=420)
