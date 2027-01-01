"""The controller in analyze.py, looking one, two and three ahead, against the Rust controller: the same level in every window of random and real streams."""
import json, random, subprocess, sys
from pathlib import Path

import analyze as C

ROOT = Path(__file__).resolve().parents[1]
rng, cases = random.Random(1), []
real = [r["bits_e4"] for r in json.loads((ROOT / "q1-real-streams/results/data.json").read_text())["rows"]]
for k in range(400):
    if k % 2:
        b = rng.choice(real)
        bits = [[sum(rng.choices(line, k=4)) // 40 for line in b] for _ in range(300)]
    else:
        n = rng.randrange(1, 7)
        bits = [[rng.randrange(0, 4000) for _ in range(n)]] * 120 + [[rng.randrange(0, 9000) for _ in range(n)] for _ in range(120)]
    p = 10 ** rng.uniform(-3, 2)
    cases.append((bits, [round(p * (16 << i)) for i in range(len(bits[0]))], (rng.choice([1, 4, 16, 64]), rng.choice([500, 2000]), rng.randrange(1, 4))))
lines = [f"{m[0]};{m[1]};{m[2]};{','.join(map(str, c))};" + "|".join(",".join(map(str, r)) for r in b) for b, c, m in cases]
out = subprocess.run(["cargo", "run", "-q", "--release", "--example", "levels"], input="\n".join(lines), text=True, capture_output=True, cwd=ROOT)
if out.returncode:
    sys.exit(out.stderr[-2000:])
rust = [[int(x) for x in l.split(",")] for l in out.stdout.split()]
assert len(rust) == len(cases)
for i, ((b, c, m), got) in enumerate(zip(cases, rust)):
    assert C.levels(b, c, m[2], m[0], shift=m[1]) == got, f"case {i}"
print("ok: 400 streams, same levels;", sum(len(set(g)) > 2 for g in rust), "of them went past the first neighbour")
