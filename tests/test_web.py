"""The browser demo's raster code (web/js/raster.js) against the Python it ports.

Runs the JavaScript with Node, so it is skipped where Node is not installed.
"""

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from geoml.data.licsar import multilook
from geoml.serving.engine import _feather, _starts

NODE = shutil.which("node")
RASTER = Path(__file__).resolve().parents[1] / "web" / "js" / "raster.js"

SCRIPT = """
import { readFileSync } from "node:fs";
const m = await import(process.argv[1]);
const a = JSON.parse(readFileSync(0, "utf8"));
const ml = m.multilook(Float32Array.from(a.phase), Uint8Array.from(a.coh), a.w, a.h, a.f);
console.log(JSON.stringify({
  phase: Array.from(ml.phase), coh: Array.from(ml.coh), w: ml.w, h: ml.h,
  starts: a.lengths.map((n) => m.starts(n, 64, 54)),
  feather: Array.from(m.feather(64, 10)),
}));
"""


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_browser_raster_code_matches_python():
    rng = np.random.default_rng(0)
    h, w, f = 37, 52, 2
    phase = rng.uniform(-np.pi, np.pi, (h, w)).astype(np.float32)
    coh = rng.integers(0, 256, (h, w)).astype(np.uint8)
    coh[rng.random((h, w)) < 0.3] = 0  # no-data pixels, including whole blocks
    coh[:4, :4] = 0
    coh[10:12, 10:12] = (3, 4)  # mean 3.5: halves must round to even, as numpy does
    lengths = [40, 64, 150, 205]
    args = {
        "phase": phase.ravel().tolist(),
        "coh": coh.ravel().tolist(),
        "w": w,
        "h": h,
        "f": f,
        "lengths": lengths,
    }
    out = subprocess.run(
        [NODE, "--input-type=module", "-e", SCRIPT, RASTER.as_uri()],
        input=json.dumps(args),
        capture_output=True,
        text=True,
        check=True,
    )
    js = json.loads(out.stdout)

    ref_phase, ref_coh = multilook(phase, coh, f)
    assert (js["h"], js["w"]) == ref_phase.shape
    got_phase = np.asarray(js["phase"], np.float32).reshape(ref_phase.shape)
    diff = np.angle(np.exp(1j * (got_phase - ref_phase)))  # compare modulo 2 pi
    assert np.abs(diff).max() < 1e-4
    np.testing.assert_array_equal(np.asarray(js["coh"]).reshape(ref_coh.shape), ref_coh)
    assert js["starts"] == [_starts(n, 64, 54) for n in lengths]
    js_feather = np.asarray(js["feather"]).reshape(64, 64)
    np.testing.assert_allclose(js_feather, _feather(64, 10), atol=1e-6)
