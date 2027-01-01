"""The registered analysis of q3: analyze.py data.json -> verdicts as JSON.

One fixed depth, chosen per price from the texts of q1 and q2 before any text of q3 was read, against the controller of
src/lib.rs on continuous real text. Each level sees the real bits of the token at hand, so the stream changes as the text
does, and every trial is paid for."""
import json, sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

# Mean millibits per token at 16, 32, ... 8192 tokens of context; docs, code and log weigh the same.
CURVE = np.array([7317.9, 6451.3, 5641.7, 5126.5, 4463.8, 3977.6, 3652.9, 3433.6, 3235.4, 3098.2])
DEPTHS = np.array([16 << k for k in range(10)])
PRICES = [p for p in np.logspace(-6, -1, 16) if 0 < (CURVE + 1000 * p * DEPTHS).argmin() < 9]
T7 = 2.3646  # two-sided 95% for the mean of eight streams


def levels(bits, cost, reach, max_rest, margin=100, shift=500, level=0):
    """The controller of src/lib.rs as in q2-two-ahead/analyze.py, with the level it starts at as a parameter."""
    """bits[w][L]: what window w would measure at level L. Returns the level used in each window."""
    top, trial, last = len(cost) - 1, 0, None
    rest, next_rest, deeper, home, start, used = 0, 1, True, 0, 0, []
    for row in bits:
        used.append(level)
        total = row[level] + cost[level]
        if trial == 0:
            if last is not None and abs(last - total) > shift:
                rest, next_rest = 0, 1
            last = total
            if rest > 0:
                rest -= 1
                continue
            if top == 0:
                continue
            if level == 0:
                deeper = True
            elif level == top:
                deeper = False
            start, home, trial = level, total, 1
            level += 1 if deeper else -1
        elif total + margin < home:
            trial, rest, next_rest = 0, 0, 1
        elif deeper and trial < reach and level < top:
            trial, level = trial + 1, level + 1
        else:
            level, trial, deeper = start, 0, not deeper
            rest, next_rest = next_rest, min(2 * next_rest, max_rest)
    return used


def one(row):
    """{arm: mean bits per step above the fixed depth}, averaged over PRICES."""
    bits = np.array(row["bits_e4"], float) / 10
    steps, out = np.arange(bits.shape[1]), {}
    for p in PRICES:
        cost = np.rint(1000 * p * DEPTHS).astype(int)
        total, pick = bits + cost[:, None], int((CURVE + cost).argmin())
        seen = np.rint(bits.reshape(len(DEPTHS), -1, 64).mean(2).T).astype(int).tolist()
        arms = {"cold": levels(seen, cost.tolist(), 2, 64, 100, 2000), "warm": levels(seen, cost.tolist(), 2, 64, 100, 2000, pick)}
        loss = {a: total[np.repeat(u, 64), steps].mean() for a, u in arms.items()}
        loss["cold, second half"] = total[np.repeat(arms["cold"], 64), steps][len(steps) // 2:].mean() - total[pick][len(steps) // 2:].mean() + total[pick].mean()
        loss["best fixed in hindsight"] = total.mean(1).min()
        loss["best per 256 steps in hindsight"] = total.reshape(len(DEPTHS), -1, 256).mean(2).min(0).mean()
        for a, x in loss.items():
            out.setdefault(a, []).append((x - total[pick].mean()) / 1000)
    return {a: float(np.mean(v)) for a, v in out.items()}


def main(data):
    with Pool(4) as pool:
        got = pool.map(one, data["rows"])
    assert len(got) == 8

    def mean(arm, sign=1):
        x = sign * np.array([g[arm] for g in got])
        half = T7 * x.std(ddof=1) / np.sqrt(len(x))
        return {"diff": float(x.mean()), "ci": [float(x.mean() - half), float(x.mean() + half)]}

    gain = [float(np.mean(r["bits_e4"][0]) - np.mean(r["bits_e4"][-1])) / 1e4 for r in data["rows"]]
    gate = {"gain": gain, "passed": bool(np.mean(gain) > 0.3)}
    out = {"H1": mean("cold"), "H2": mean("warm"), "H3": mean("best fixed in hindsight", -1)}
    for h, line in (("H1", 0), ("H2", 0), ("H3", 0.15)):
        lo, hi = out[h]["ci"]
        good, bad = (hi < line, lo > line) if h == "H3" else (lo > line, hi < line)
        out[h]["verdict"] = "inconclusive" if not gate["passed"] else "supported" if good else "contradicted" if bad else "inconclusive"
    return {"verdicts": out, "control": gate, "streams": [{"source": r["source"], "start": r["start"], **g} for r, g in zip(data["rows"], got)], "described": {a: mean(a) for a in got[0]}}


if __name__ == "__main__":
    print(json.dumps(main(json.loads(Path(sys.argv[1]).read_text())), indent=1))
