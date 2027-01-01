"""The registered analysis of q2: analyze.py data.json -> verdicts as JSON.

A window measured at ten depths becomes a steady stream: each step draws one of its 32 tokens, and the controller sees
the mean bits of its own window of steps at the level it is on. So every trial is paid for, in bits and in price."""
import json, sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

CORPORA = ["code", "log"]
PRICES = np.logspace(-6, -1, 16)   # bits per step per token of context
STEPS, DRAWS = 8192, 4000
NOW = {"window": 16, "shift": 500, "max_rest": 16}        # the settings src/lib.rs is tested with
CALM = {"window": 64, "shift": 2000, "max_rest": 64}
ARMS = {"now-1": (NOW, 1), "now-2": (NOW, 2), "calm-1": (CALM, 1), "calm-2": (CALM, 2)}


def levels(bits, cost, reach, max_rest, margin=100, shift=500):
    """src/lib.rs's controller, one step per window, with the reach of a trial as a parameter.
    
    reach 1 is the controller as it stands. With reach 2, when the next deeper level is not cheaper, the trial goes on for one
    more window to the level after it, and only then gives up. Going shallower always looks one level away. Integers, in
    millibits per step; a window counts as its mean. `crosscheck.py` holds reach 1 to the Rust code, decision by decision."""
    """bits[w][L]: what window w would measure at level L. Returns the level used in each window."""
    top, level, trial, last = len(cost) - 1, 0, 0, None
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


def one(job):
    """Per arm, the mean loss in bits per step against the best fixed depth, over the prices where that depth is neither
    the first nor the last. None when there is no such price."""
    k, row = job
    bits, depths = np.array(row["bits_e4"], float) / 10, np.array([16 << i for i in range(10)], float)
    pick, y = np.random.default_rng([20270103, k]).integers(0, 32, STEPS), bits.mean(1)
    loss = {a: [] for a in ARMS}
    for p in PRICES:
        cost = np.rint(1000 * p * depths).astype(int)
        total = y + cost
        if not 0 < total.argmin() < 9:
            continue
        for arm, (cfg, reach) in ARMS.items():
            w = cfg["window"]
            seen = np.rint(bits[:, pick.reshape(-1, w)].mean(2).T).astype(int).tolist()
            used = levels(seen, cost.tolist(), reach, cfg["max_rest"], 100, cfg["shift"])
            loss[arm].append((total[used].mean() - total.min()) / 1000)
    return {a: float(np.mean(v)) for a, v in loss.items()} if loss["now-1"] else None


def main(data):
    with Pool(6) as pool:
        got = pool.map(one, list(enumerate(data["rows"])))
    rows = [(r["corpus"], r["source"] if r["corpus"] == "code" else f"{r['source']}:{r['start']}", g) for r, g in zip(data["rows"], got) if g]
    rng = np.random.default_rng(20270104)

    def compare(a, b, corpora=CORPORA):
        """loss(b) - loss(a), each corpus weighing the same; 95% bootstrap, drawing files for code and windows for the log."""
        point, boot = [], []
        for c in corpora:
            groups = {}
            for k, s, g in rows:
                if k == c:
                    groups.setdefault(s, []).append(g[b] - g[a])
            x, n = np.array([sum(v) for v in groups.values()]), np.array([len(v) for v in groups.values()])
            i = rng.integers(0, len(x), (DRAWS, len(x)))
            point.append(x.sum() / n.sum())
            boot.append(x[i].sum(1) / n[i].sum(1))
        lo, hi = np.percentile(np.mean(boot, 0), [2.5, 97.5])
        return {"diff": float(np.mean(point)), "ci": [float(lo), float(hi)]}

    out = {"H1": compare("now-1", "now-2"), "H2": compare("calm-1", "calm-2"), "H3": compare("now-1", "calm-2")}
    late = [np.mean(r["bits_e4"][-4]) / 1e4 - np.mean(r["bits_e4"][-1]) / 1e4 for r in data["rows"] if r["corpus"] == "random"]
    harm = compare("now-1", "calm-2", ["random"])
    gate = {"late": float(np.mean(late)), "harm": harm, "passed": bool(np.mean(late) < 0.05 and harm["diff"] < 0.05)}
    for h in out.values():
        lo, hi = h["ci"]
        h["verdict"] = "inconclusive" if not gate["passed"] else "supported" if hi < 0 else "contradicted" if lo > 0 else "inconclusive"
    means = {c: {a: float(np.mean([g[a] for k, _, g in rows if k == c])) for a in ARMS} for c in [*CORPORA, "random"]}
    parts = {h: {c: compare(a, b, [c]) for c in CORPORA} for h, (a, b) in {"H1": ("now-1", "now-2"), "H2": ("calm-1", "calm-2"), "H3": ("now-1", "calm-2")}.items()}
    return {"verdicts": out, "control": gate, "loss": means, "by_corpus": parts, "windows": {c: sum(k == c for k, *_ in rows) for c in [*CORPORA, "random"]}}


if __name__ == "__main__":
    print(json.dumps(main(json.loads(Path(sys.argv[1]).read_text())), indent=1))
