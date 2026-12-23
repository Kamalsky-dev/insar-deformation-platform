"""Send requests to the API and check that replicas follow the load, and that none are lost."""

import json
import pathlib
import re
import time

from common import IMAGE, get, kubectl, ready, say, wait_for

script = pathlib.Path(__file__).with_name("api_load.py").read_text()
kubectl(
    "run", "load", f"--image={IMAGE}", "--restart=Never", "--command", "--", "python", "-c", script
)


def replicas(n: int, at_least: bool = False) -> bool:
    if get("pod", "load")["status"]["phase"] == "Failed":
        raise SystemExit(f"the load generator failed:\n{kubectl('logs', 'load')}")
    now = ready("api")
    return now >= n if at_least else now == n


def rasters_per_replica() -> dict[str, int]:
    """From each replica's own metrics, so this shows who did the work."""
    counts = {}
    for pod in get("pods", "-l", "app=api")["items"]:
        name = pod["metadata"]["name"]
        path = f"/api/v1/namespaces/geoml/pods/{name}:8000/proxy/metrics"
        done = re.search(
            r'^geoml_predict_requests_total\{endpoint="predict",outcome="ok"\} (\S+)',
            kubectl("get", "--raw", path),
            re.MULTILINE,
        )
        counts[name] = int(float(done[1])) if done else 0
    return counts


wait_for("scale-up to 3 API replicas", lambda: replicas(3, at_least=True), 300, "api")
time.sleep(30)  # for the new replicas to take their share
shares = rasters_per_replica()
say(f"rasters scored by each replica: {shares}")
restarts = sum(
    s["restartCount"]
    for pod in get("pods", "-l", "app=api")["items"]
    for s in pod["status"]["containerStatuses"]
)
kubectl("exec", "load", "--", "touch", "/tmp/calm")
wait_for("scale-down to 1 API replica", lambda: replicas(1), 420, "api")
time.sleep(15)  # the removed replicas are gone after this
kubectl("exec", "load", "--", "touch", "/tmp/stop")
kubectl("wait", "pod/load", "--for=jsonpath={.status.phase}=Succeeded", "--timeout=90s")
report = json.loads(kubectl("logs", "load").splitlines()[-1])
say(f"report of the load generator: {json.dumps(report)}")

assert sum(n > 0 for n in shares.values()) >= 3, "fewer than 3 replicas scored rasters"
assert restarts == 0, f"busy replicas were restarted {restarts} times"
for path, results in report["replies"].items():
    assert set(results) == {"ok"}, f"lost requests to {path}: {results}"
