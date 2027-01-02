"""The registered analysis of q4: analyze.py data.json -> verdicts as JSON.

Every window is its own pair: the same 64 tokens after two contexts. Positive means the first context is worse."""
import json, sys
from pathlib import Path

import numpy as np

DRAWS = 20_000
# hypothesis: (first context, second context, the line the whole interval must clear, on which side)
TESTS = {
    "H1": ("summary and pieces", "raw 8192", 0.10, "above"),
    "H2": ("pieces", "near 1024", -0.05, "above"),
    "H3": ("summary", "near 512", -0.03, "above"),
    "H4": ("pieces", "random pieces", 0.0, "below"),
}


def main(data):
    rows = data["rows"]
    names = sorted({r["source"] for r in rows})
    assert len(names) == 4 and all(sum(r["source"] == n for r in rows) == 16 for n in names)
    bits = {a: np.array([[np.mean(r["bits_e4"][a]) / 1e4 for r in rows if r["source"] == n] for n in names]) for a in rows[0]["bits_e4"]}
    rng = np.random.default_rng(20270105)
    pick = rng.integers(0, 16, (DRAWS, 4, 16))

    def compare(a, b):
        """Mean difference and its 95% interval, drawing windows within each source."""
        d = bits[a] - bits[b]
        lo, hi = np.percentile(d[np.arange(4)[None, :, None], pick].mean((1, 2)), [2.5, 97.5])
        return {"diff": float(d.mean()), "ci": [float(lo), float(hi)], "by source": dict(zip(names, d.mean(1).round(3).tolist()))}

    far = compare("near 512", "raw 8192")
    gate = {**far, "passed": far["diff"] > 0.1}
    out = {}
    for h, (a, b, line, side) in TESTS.items():
        out[h] = {"what": f"{a} - {b}", **compare(a, b)}
        lo, hi = out[h]["ci"]
        good, bad = (lo > line, hi < line) if side == "above" else (hi < line, lo > line)
        out[h]["verdict"] = "inconclusive" if not gate["passed"] else "supported" if good else "contradicted" if bad else "inconclusive"
    return {"verdicts": out, "control": gate, "against raw 8192": {a: compare(a, "raw 8192") for a in bits if a != "raw 8192"},
            "bits": {a: float(x.mean()) for a, x in bits.items()},
            "tokens": {a: float(np.mean([r["length"][a] for r in rows])) for a in bits}}


if __name__ == "__main__":
    print(json.dumps(main(json.loads(Path(sys.argv[1]).read_text())), indent=1))
