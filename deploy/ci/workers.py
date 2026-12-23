"""Submit a batch job and check that Dask workers follow the load, up and down."""

from common import finished, ready, scored, submit, wait_for

FRAMES = 160
job = submit(FRAMES)


def scaled_up() -> bool:
    if ready("worker") >= 3:
        return True
    if finished(job):  # raises with the log if the job failed
        raise SystemExit("the job finished before there were 3 workers")
    return False


wait_for("scale-up to 3 workers", scaled_up, 300, "worker")
wait_for("the job to finish", lambda: finished(job), 900, "worker")
assert scored(job) == FRAMES, f"{scored(job)} of {FRAMES} frames scored"
wait_for("scale-down to 1 worker", lambda: ready("worker") == 1, 420, "worker")
