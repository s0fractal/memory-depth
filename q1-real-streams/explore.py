"""Not registered: looked at after the verdicts, on the same data, so it suggests and does not decide.
How much does climbing lose on a single window if it looks 1, 2 or 3 doublings ahead before it gives up?
Two numbers per corpus: the share of windows with a loss above 0.25 bits at their worst price (1 ahead is H4's
measure), and the mean loss over windows and over the prices at which the best depth is neither the first nor the last."""
import json
from pathlib import Path

import numpy as np

import analyze as A

data = json.loads((Path(__file__).parent / "results/data.json").read_text())
D = np.array(data["depths"], float)


def climb(total, ahead):
    at = 0
    while True:
        seen = total[at + 1:at + 1 + ahead]
        if not len(seen) or seen.min() >= total[at]:
            return at
        at += 1 + int(np.argmin(seen))


def losses(y, ahead):
    out, inner = [], []
    for p in np.logspace(-6, -1, 51):
        t = y + p * D
        out.append(t[climb(t, ahead)] - t.min())
        if 0 < np.argmin(t) < len(D) - 1:
            inner.append(out[-1])
    return max(out), inner


for corpus in A.NATURAL + ["random"]:
    ys = [np.array(r["bits_e4"], float).mean(1) / 1e4 for r in data["rows"] if r["corpus"] == corpus]
    line = []
    for ahead in (1, 2, 3):
        got = [losses(y, ahead) for y in ys]
        line.append(f"{sum(g[0] > 0.25 for g in got)}/{len(ys)} {np.mean([x for g in got for x in g[1]]):.2f}")
    print(f"{corpus:7}", " | ".join(line))
