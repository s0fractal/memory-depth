"""The registered analysis: analyze.py data.json -> verdicts as JSON. Reads nothing else."""
import json, sys

import numpy as np

NATURAL = ["docs", "code", "log"]
ALPHAS = np.arange(1, 301) / 100.0
DRAWS = 2000


def curves(data, corpus, rng):
    """Mean bits at each depth, and its bootstrap: files are drawn with replacement (for the log and the control, windows)."""
    rows = [r for r in data["rows"] if r["corpus"] == corpus]
    groups = {}
    for r in rows:
        key = r["source"] if corpus in ("docs", "code") else (r["source"], r["start"])
        groups.setdefault(key, []).append(np.array(r["bits_e4"], float).mean(axis=1) / 1e4)
    sums = np.array([np.sum(g, axis=0) for g in groups.values()])
    size = np.array([len(g) for g in groups.values()], float)
    pick = rng.integers(0, len(sums), (DRAWS, len(sums)))
    return sums.sum(0) / size.sum(), sums[pick].sum(1) / size[pick].sum(1)[:, None]


def fit(depths, ys):
    """Least squares of c + a * N^-alpha with c >= 0, alpha on a grid of 0.01..3.00. Returns alpha, c, a per row."""
    ys = np.atleast_2d(ys)
    best = np.full(len(ys), np.inf)
    out = np.zeros((len(ys), 3))
    for al in ALPHAS:
        x = (depths / depths[0]) ** -al
        dx, dy = x - x.mean(), ys - ys.mean(1, keepdims=True)
        a = dy @ dx / (dx @ dx)
        c = ys.mean(1) - a * x.mean()
        flat = c < 0
        a = np.where(flat, ys @ x / (x @ x), a)
        c = np.where(flat, 0.0, c)
        err = ((ys - c[:, None] - a[:, None] * x) ** 2).sum(1)
        better = err < best - 1e-15
        best = np.where(better, err, best)
        out[better] = np.stack([np.full(len(ys), al), c, a], 1)[better]
    return out


def regret(depths, ys):
    """The largest loss, over prices, of climbing while the next doubling pays instead of seeing every depth at once.
    The price of depth N is p * N bits, p on a grid of 10^-6 .. 10^-1."""
    ys = np.atleast_2d(ys)
    worst = np.zeros(len(ys))
    for p in np.logspace(-6, -1, 51):
        total = ys + p * depths
        stop = np.argmax(np.concatenate([np.diff(total, axis=1) >= 0, np.ones((len(ys), 1), bool)], 1), 1)
        worst = np.maximum(worst, total[np.arange(len(ys)), stop] - total.min(1))
    return worst


def ci(x):
    return [float(v) for v in np.percentile(x, [2.5, 97.5])]


def below(lo, hi, t):
    return "supported" if hi < t else "contradicted" if lo > t else "inconclusive"


def measure(data):
    rng = np.random.default_rng(20270101)
    depths = np.array(data["depths"], float)
    m = {}
    for corpus in NATURAL + ["random"]:
        y, boot = curves(data, corpus, rng)
        f, fb = fit(depths, y)[0], fit(depths, boot)
        half = depths <= 512
        ahead = lambda ys: (lambda g: g[:, 1] + g[:, 2] * (depths[-1] / depths[0]) ** -g[:, 0])(fit(depths[half], ys[:, half])) - ys[:, -1]
        m[corpus] = {"curve": y, "alpha": f[0], "floor": f[1], "alpha_b": fb[:, 0], "miss": ahead(y[None])[0], "miss_b": ahead(boot),
                     "regret": regret(depths, y)[0], "regret_b": regret(depths, boot), "late": y[-4] - y[-1], "late_b": boot[:, -4] - boot[:, -1],
                     "rms": float(np.sqrt(np.mean((y - f[1] - f[2] * (depths / depths[0]) ** -f[0]) ** 2)))}
    return m


def describe(m):
    return {k: {"curve": [float(x) for x in v["curve"]], "alpha": float(v["alpha"]), "alpha_ci": ci(v["alpha_b"]), "floor": float(v["floor"]),
                "rms": v["rms"], "miss": float(v["miss"]), "miss_ci": ci(v["miss_b"]), "regret": float(v["regret"]), "regret_ci": ci(v["regret_b"]),
                "late": float(v["late"]), "late_ci": ci(v["late_b"])} for k, v in m.items()}


def stuck(data, corpora, rng):
    """The share of single windows on which climbing loses more than 0.25 bits at some price, with its bootstrap by window."""
    ys = np.array([np.array(r["bits_e4"], float).mean(axis=1) / 1e4 for r in data["rows"] if r["corpus"] in corpora])
    hit = regret(np.array(data["depths"], float), ys) > 0.25
    return float(hit.mean()), ci(hit[rng.integers(0, len(hit), (DRAWS, len(hit)))].mean(1))


def verdicts(data):
    m, rng = measure(data), np.random.default_rng(20270102)
    out = {}

    a = {k: {"alpha": float(m[k]["alpha"]), "ci": ci(m[k]["alpha_b"])} for k in NATURAL}
    v = [below(*a[k]["ci"], 1.0) for k in NATURAL]
    out["H1"] = {"verdict": "supported" if set(v) == {"supported"} else "contradicted" if "contradicted" in v else "inconclusive", **a}

    pairs = {}
    for i, j in ((0, 1), (0, 2), (1, 2)):
        x, y = m[NATURAL[i]], m[NATURAL[j]]
        pairs[f"{NATURAL[i]}-{NATURAL[j]}"] = {"diff": float(x["alpha"] - y["alpha"]), "ci": ci(x["alpha_b"] - y["alpha_b"])}
    apart = any(p["ci"][0] > 0.2 or p["ci"][1] < -0.2 for p in pairs.values())
    alike = all(-0.2 < p["ci"][0] and p["ci"][1] < 0.2 for p in pairs.values())
    out["H2"] = {"verdict": "supported" if apart else "contradicted" if alike else "inconclusive", **pairs}

    r = {k: {"regret": float(m[k]["regret"]), "ci": ci(m[k]["regret_b"])} for k in NATURAL}
    v = [below(*r[k]["ci"], 0.5) for k in NATURAL]
    out["H3"] = {"verdict": "supported" if set(v) == {"supported"} else "contradicted" if "contradicted" in v else "inconclusive", **r}

    share, c = stuck(data, NATURAL, rng)
    out["H4"] = {"verdict": "supported" if c[0] > 0.4 else "contradicted" if c[1] < 0.4 else "inconclusive", "share": share, "ci": c}

    late, quiet = ci(m["random"]["late_b"]), stuck(data, ["random"], rng)[0]
    gate = {"late": float(m["random"]["late"]), "late_ci": late, "stuck": quiet, "passed": bool(late[1] < 0.05 and quiet <= 0.25)}
    if not gate["passed"]:
        for h in out.values():
            h["verdict"] = "inconclusive"
    return {"verdicts": out, "control": gate, "describe": describe(m)}


if __name__ == "__main__":
    print(json.dumps(verdicts(json.load(open(sys.argv[1]))), indent=1))
