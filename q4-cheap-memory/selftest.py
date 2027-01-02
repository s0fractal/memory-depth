"""The analysis must be able to say yes, no and neither; and the pieces must come from the far text, matched by the query."""
import random

import numpy as np

import analyze as A
import run as R


def verdicts(levels):
    rng, rows = np.random.default_rng(4), []
    for k in range(64):
        base = rng.uniform(1, 4)
        rows.append({"source": "abcd"[k % 4], "length": dict.fromkeys(levels, 1), "bits_e4": {a: (1e4 * (base + x + rng.normal(0, .05, 64))).tolist() for a, x in levels.items()}})
    return [v["verdict"] for v in A.main({"rows": rows})["verdicts"].values()]


if __name__ == "__main__":
    poor = {"near 512": .3, "near 1024": .2, "raw 8192": 0, "pieces": .2, "random pieces": .25, "summary": .3, "summary and pieces": .2}
    assert verdicts(poor) == ["supported"] * 4
    assert verdicts({**poor, "pieces": .05, "summary": .1, "summary and pieces": .01, "random pieces": .01}) == ["contradicted"] * 4
    assert verdicts({**poor, "near 512": .05}) == ["inconclusive"] * 4
    rng = random.Random(1)
    for _ in range(200):
        far = [rng.randrange(5000, 9000) for _ in range(7680)]
        i = rng.randrange(0, 119)
        query = far[64 * i:64 * i + 64]
        got = R.pieces(far, query, 128)
        assert got == [far[64 * i:64 * i + 128]]                          # the match and what followed it
        many = R.pieces(far, far[:40] + far[3000:3040], 512)
        assert sum(map(len, many)) <= 512 and all(any(far[j:j + len(r)] == r for j in range(0, 7680, 64)) for r in many)
    print("ok")
