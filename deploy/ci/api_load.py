"""Load for api.py. It runs in a pod, because only there does the Service spread the requests.

Eight clients send rasters without a pause until /tmp/calm exists. One more client sends a
small request every 0.1 s until /tmp/stop exists, so it is still calling while replicas are
removed. Every request opens a new connection, which can go to another replica. The last line
of the output is a JSON report.
"""

import json
import os
import pathlib
import threading
import time
import urllib.request
from collections import Counter

from geoml.serving.bench import WINDOW, write_frames

URL = os.environ.get("URL", "http://api")
CALM, STOP = pathlib.Path("/tmp/calm"), pathlib.Path("/tmp/stop")
CLIENTS = 8
BOUNDARY = "geoml-load"

folder = pathlib.Path("/tmp/frames")
folder.mkdir(exist_ok=True)
scene = write_frames(folder, 1, WINDOW)[0]
body = (
    b"".join(
        f'--{BOUNDARY}\r\nContent-Disposition: form-data; name="{name}"; filename="{name}.tif"\r\n'
        "Content-Type: image/tiff\r\n\r\n".encode()
        + pathlib.Path(path).read_bytes()
        + b"\r\n"
        for name, path in (("phase", scene.phase), ("coherence", scene.coherence))
    )
    + f"--{BOUNDARY}--\r\n".encode()
)

start = time.monotonic()
replies = {"/predict": Counter(), "/readyz": Counter()}
per_10_s: Counter[int] = Counter()
slowest = {"/predict": 0.0, "/readyz": 0.0}
lock = threading.Lock()


def call(path: str, data: bytes | None = None) -> None:
    headers = {"Content-Type": f"multipart/form-data; boundary={BOUNDARY}"} if data else {}
    began = time.monotonic()
    try:
        request = urllib.request.Request(URL + path, data, headers)
        with urllib.request.urlopen(request, timeout=60) as reply:
            reply.read()
        result = "ok"
    except Exception as e:
        result = f"{type(e).__name__}: {e}"
    now = time.monotonic()
    with lock:
        replies[path][result] += 1
        slowest[path] = max(slowest[path], round(now - began, 2))
        if data and result == "ok":
            per_10_s[int(now - start) // 10] += 1


def heavy() -> None:
    while not CALM.exists():
        call("/predict", body)


def light() -> None:
    while not STOP.exists():
        call("/readyz")
        time.sleep(0.1)


threads = [threading.Thread(target=f) for f in [heavy] * CLIENTS + [light]]
for t in threads:
    t.start()
for t in threads:
    t.join()
rasters = [per_10_s[i] for i in range(max(per_10_s, default=-1) + 1)]
print(json.dumps({"replies": replies, "slowest_s": slowest, "rasters_per_10_s": rasters}))
