"""The analysis on made-up curves: every verdict must be reachable from both sides, and the control must be able to stop it."""
import numpy as np

import analyze as A

D = [16 << k for k in range(10)]


def rows(corpus, alpha, floor, n=16, size=6.0, step=0.0, seed=0):
    rng = np.random.default_rng(seed)
    for w in range(n):
        at = D[3 + w % 6]
        yield {"corpus": corpus, "source": f"{corpus}{w % 8}", "start": w, "bits_e4": [
            [int(1e4 * max(0, x)) for x in (floor + size * (d / 16) ** -alpha - step * (d >= at)) * (1 + 0.005 * rng.standard_normal(32))]
            for d in D]}


def run(alphas, step=0.0, control=None):
    r = [x for i, (c, al) in enumerate(zip(A.NATURAL, alphas)) for x in rows(c, al, 2 + 3 * (step > 0), step=step, size=1.0 if step else 6.0, seed=i)]
    return A.verdicts({"depths": D, "rows": r + list(control or rows("random", 1.0, 8.6, 8, 0.5, seed=9))})


def states(x):
    return [x["verdicts"][h]["verdict"] for h in ("H1", "H2", "H3", "H4")]


smooth = run([0.3, 0.3, 0.3])
assert states(smooth) == ["supported", "contradicted", "supported", "contradicted"], states(smooth)
assert abs(smooth["describe"]["docs"]["alpha"] - 0.3) < 0.03
assert states(run([0.3, 0.9, 0.3]))[1] == "supported"
assert states(run([1.5, 0.3, 0.3]))[0] == "contradicted"
assert states(run([0.8, 0.8, 0.8], step=2.0))[3] == "supported"
cliff = [dict(r, bits_e4=[[x - 20000 * (d >= 4096) for x in b] for d, b in zip(D, r["bits_e4"])]) for c in A.NATURAL for r in rows(c, 1.5, 6)]
assert A.verdicts({"depths": D, "rows": cliff + list(rows("random", 1.0, 8.6, 8, 0.5))})["verdicts"]["H3"]["verdict"] == "contradicted"
broken = run([0.3, 0.3, 0.3], control=rows("random", 0.3, 5, 8))
assert not broken["control"]["passed"] and states(broken) == ["inconclusive"] * 4
print("ok")
