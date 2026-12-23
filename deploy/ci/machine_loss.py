"""Take a machine away in the middle of a batch job and check that every frame is still scored.

The network of one simulated machine is cut. That is what the others see of a machine that
loses power: it says nothing, its connections just go silent. Killing a program is easier to
survive, because its connections are closed at once.
"""

import subprocess
from collections import Counter

from common import finished, get, kubectl, ready, say, scored, submit, wait_for

FRAMES = 100
job = submit(FRAMES)


def progress() -> int:
    return sum(" ok P =" in line for line in kubectl("logs", job).splitlines())


def machines() -> dict[str, Counter[str]]:
    """How many ready pods of each app there are on every machine."""
    result: dict[str, Counter[str]] = {}
    for pod in get("pods")["items"]:
        conditions = pod["status"].get("conditions", [])
        if any(c["type"] == "Ready" and c["status"] == "True" for c in conditions):
            apps = result.setdefault(pod["spec"]["nodeName"], Counter())
            apps[pod["metadata"]["labels"]["app"]] += 1
    return result


def expendable() -> list[str]:
    """Machines with workers, but without the scheduler and the job's own pod."""
    return [m for m, n in machines().items() if n["worker"] and not n["scheduler"] + n["batch"]]


def workers_lost() -> int:
    log = kubectl("logs", "deployment/scheduler").splitlines()
    return sum("Remove worker addr" in line for line in log)


def running(condition: bool, what: str) -> bool:
    if not condition and finished(job):
        raise SystemExit(f"the job finished before {what}")
    return condition


def under_way() -> bool:
    return ready("worker") >= 3 and bool(expendable()) and progress() >= 8


def missed() -> bool:
    conditions = get("node", victim)["status"]["conditions"]
    return all(c["status"] != "True" for c in conditions if c["type"] == "Ready")


wait_for(
    "3 workers on several machines",
    lambda: running(under_way(), "there were 3 workers"),
    300,
    "worker",
)
for machine, apps in sorted(machines().items()):
    say(f"{machine}: {dict(apps)}")
victim = expendable()[0]
lost, before = machines()[victim]["worker"], workers_lost()
subprocess.run(["docker", "network", "disconnect", "--force", "kind", victim], check=True)
say(f"cut the network of {victim} with {lost} worker(s) after {progress()} of {FRAMES} frames")

wait_for(
    "Dask to give up on its workers",
    lambda: running(workers_lost() >= before + lost, "Dask missed the machine"),
    120,
    "worker",
)
wait_for(
    "Kubernetes to mark the machine as lost",
    lambda: running(missed(), "Kubernetes missed the machine"),
    120,
    "worker",
)
wait_for("the job to finish", lambda: finished(job), 900, "worker")
assert scored(job) == FRAMES, f"{scored(job)} of {FRAMES} frames scored"
say(f"all {FRAMES} frames scored without {victim}")
