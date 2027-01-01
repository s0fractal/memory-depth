"""Expectations written down before the data, as Warrant 3 records. The form is time-lab's (its METHOD.md), cut to one
question and no CI.

    prereg.py schemas               file registration@1 and prediction@1 (once)
    prereg.py register DIR          the runner and the analysis as blobs, the registration, one prediction per hypothesis
    prereg.py beacon DIR            the push GitHub saw, and the first drand round after it: the seed of the data
    prereg.py seed DIR              print that seed
    prereg.py close DIR             run the registered analysis, file each prediction's closing version
    prereg.py decide DIR ACTOR KEY  run it again as another actor and attest what it reproduces
    prereg.py status                each prediction, its state and what it waits for

Records are signed as claude with the key at $MD_CLAUDE_SEED. A closing version is the author's word until an actor with
the role prediction/decider (not claude) reproduces it."""
import hashlib, json, os, subprocess, sys, urllib.request
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STORE = ROOT / ".warrant"
REPO = "s0fractal/memory-depth"
DRAND = "https://api.drand.sh/52db9ba70e0cc0f6eaf7803dd07447a1f5477735fd3f661792ba94600c84e971"
DECIDED = ["contradicted", "inconclusive", "supported"]
GUARD = {"quorum": 1, "roles": ["prediction/decider"], "match": {"verdict": "reproduces"}, "requires": []}
SCHEMAS = [
    {"name": "registration@1",
     "fields": {"state": "str", "question": "str", "design": "obj", "runner": "ref", "runner_path": "str",
                "analysis": "ref", "analysis_path": "str", "seeds": "str", "beacon": "str", "because": "str?"},
     "states": {"registered": None}, "closed": [], "successors": {}},
    {"name": "prediction@1",
     "fields": {"state": "str", "registration": "ref", "hypothesis": "str", "statement": "str", "rule": "str",
                "result": "obj?", "data": "ref?", "because": "str?"},
     "states": {"open": None, "withdrawn": None, **{s: GUARD for s in DECIDED}}, "closed": DECIDED, "successors": {}},
]


def sh(*cmd):
    p = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT)
    if p.returncode:
        sys.exit(f"{' '.join(cmd[:3])} failed: {p.stdout.strip()[-1500:]} {p.stderr.strip()[-1500:]}")
    return p.stdout


def warrant(cmd, *args, who=None):
    who = who or ("claude", os.environ.get("MD_CLAUDE_SEED") or sys.exit("MD_CLAUDE_SEED is not set"))
    sign = [] if cmd == "blob" else ["--actor", who[0], "--key", who[1]]
    return json.loads(sh("warrant", cmd, "--store", str(STORE), *sign, *args))


def put(kind, body, schema=None, lineage=None, refs=(), guard=None):
    a = ["--kind", kind]
    a += ["--schema", schema] if schema else []
    a += ["--lineage", lineage] if lineage else []
    a += [x for r in sorted(set(refs)) for x in ("--ref", r)]
    a += ["--guard", json.dumps(guard)] if guard else []
    return warrant("put", *a, json.dumps(body, ensure_ascii=False))["record"]


def micro(v):
    """Warrant carries no floats: x becomes round(x * 10^6)."""
    if isinstance(v, float):
        return round(v * 1_000_000)
    if isinstance(v, dict):
        return {k: micro(x) for k, x in v.items()}
    return [micro(x) for x in v] if isinstance(v, list) else v


def near(stored, raw):
    """The stored result is this rerun's: reals within one unit of 10^-6, everything else equal."""
    if isinstance(raw, float):
        return type(stored) is int and abs(raw * 1_000_000 - stored) <= 1
    if isinstance(raw, dict):
        return isinstance(stored, dict) and stored.keys() == raw.keys() and all(near(stored[k], raw[k]) for k in raw)
    if isinstance(raw, list):
        return isinstance(stored, list) and len(stored) == len(raw) and all(map(near, stored, raw))
    return type(stored) is type(raw) and stored == raw


def load(p):
    return json.loads(p.read_text())


def save(p, v):
    p.write_text(json.dumps(v, indent=1, ensure_ascii=False) + "\n")
    print(p.relative_to(ROOT))


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def seed(d):
    return f"{load(d / 'registration.lock.json')['registration']}:{load(d / 'beacon.json')['beacon']['randomness']}"


def verdicts(d, lk):
    """The registered bytes of the analysis, on data made by the registered runner from the registered seed."""
    for p, want in ((lk["analysis_path"], lk["analysis"]), (lk["runner_path"], lk["runner"])):
        if digest(ROOT / p) != want:
            sys.exit(f"{p} is not the registered file")
    if load(d / "results/data.json")["seed"] != seed(d):
        sys.exit("the data were not made from the registered seed")
    return json.loads(sh(str(ROOT / ".venv/bin/python"), "-I", lk["analysis_path"], str(d / "results/data.json")))["verdicts"]


def main(cmd, *a):
    d = (ROOT / a[0]) if a else None
    if cmd == "schemas":
        for s in SCHEMAS:
            print(s["name"], put("schema", s))
    elif cmd == "register":
        reg = load(d / "registration.json")
        if (d / "registration.lock.json").exists():
            sys.exit("already registered")
        code = {k: warrant("blob", str(ROOT / reg[f"{k}_path"]))["blob"] for k in ("runner", "analysis")}
        body = {"state": "registered", "design": micro(reg["design"]), **code,
                **{k: reg[k] for k in ("question", "runner_path", "analysis_path", "seeds", "beacon")}}
        rid = put("entity", body, schema="registration@1", refs=code.values())
        preds = {h["hypothesis"]: put("entity", {"state": "open", "registration": rid, **h}, schema="prediction@1", refs=[rid])
                 for h in reg["hypotheses"]}
        save(d / "registration.lock.json", {"registration": rid, **code, "runner_path": reg["runner_path"],
                                            "analysis_path": reg["analysis_path"], "predictions": preds})
    elif cmd == "beacon":
        rel = str((d / "registration.lock.json").relative_to(ROOT))
        commit = sh("git", "log", "--diff-filter=A", "--format=%H", "--", rel).split()[-1]
        acts = json.loads(sh("gh", "api", f"repos/{REPO}/activity?per_page=100"))
        seen = sorted((x["timestamp"], x["after"]) for x in acts if set(x["after"]) != {"0"} and subprocess.run(
            ["git", "merge-base", "--is-ancestor", commit, x["after"]], cwd=ROOT, capture_output=True).returncode == 0)
        if not seen:
            sys.exit("GitHub has not seen the registration yet")
        when, push = seen[0]
        t = int(datetime.fromisoformat(when.replace("Z", "+00:00")).timestamp())
        get = lambda u: json.load(urllib.request.urlopen(urllib.request.Request(f"{DRAND}/{u}", headers={"User-Agent": "prereg"}), timeout=60))
        info = get("info")
        b = get(f"public/{-(-(t - info['genesis_time']) // info['period']) + 1}")  # round r is at genesis + (r-1)*period
        body = {"verdict": "witnessed",
                "witness": {"source": f"GET repos/{REPO}/activity", "push": push, "timestamp": when, "holds": commit},
                "beacon": {"chain": info["hash"], "round": b["round"], "time": info["genesis_time"] + (b["round"] - 1) * info["period"],
                           "randomness": b["randomness"], "signature": b["signature"]}}
        rec = warrant("attest", load(d / "registration.lock.json")["registration"], "--body", json.dumps(body))["record"]
        save(d / "beacon.json", {"attest": rec, **body})
    elif cmd == "seed":
        print(seed(d))
    elif cmd == "close":
        if (d / "closure.lock.json").exists():
            sys.exit("already closed")
        lk = load(d / "registration.lock.json")
        res, reg = verdicts(d, lk), {h["hypothesis"]: h for h in load(d / "registration.json")["hypotheses"]}
        data = warrant("blob", str(d / "results/data.json"))["blob"]
        guard = {**GUARD, "match": {"verdict": "reproduces", "code": lk["analysis"]}}
        closing = {h: put("entity", {"state": res[h]["verdict"], "registration": lk["registration"], **reg[h],
                                     "result": micro(res[h]), "data": data},
                          schema="prediction@1", lineage=p, refs=[lk["registration"], data], guard=guard)
                   for h, p in lk["predictions"].items()}
        save(d / "closure.lock.json", {"data": data, "closing": closing})
    elif cmd == "decide":
        lk, cl, who = load(d / "registration.lock.json"), load(d / "closure.lock.json"), (a[1], a[2])
        if digest(d / "results/data.json") != cl["data"]:
            sys.exit("not the data the closing versions name")
        res = verdicts(d, lk)
        rec = {k: v for k, v in records()}
        for h, c in cl["closing"].items():
            ok = rec[c]["state"] == res[h]["verdict"] and near(rec[c]["result"], res[h])
            body = {"verdict": "reproduces" if ok else "does_not_reproduce", "code": lk["analysis"]}
            print(h, body["verdict"], warrant("attest", c, "--body", json.dumps(body), who=who)["record"])
    elif cmd == "status":
        rep = json.loads(sh("warrant", "assess", "--store", str(STORE)))
        where = {i: b["runner_path"].split("/")[0] for i, b in records() if "runner_path" in b}
        for i, b in sorted(records(), key=lambda x: (where.get(x[1].get("registration"), ""), x[1].get("hypothesis", ""))):
            l = rep["lineages"].get(i)
            if l and "hypothesis" in b:
                v = rep["versions"][l["leaf"]]
                print(f"{where[b['registration']]} {b['hypothesis']}  {l['state']:<13} {l['reliance']:<12} guard {v.get('guard')}  {json.dumps(v.get('waiting') or '')}")
        print("problems:", rep.get("problems"))
    else:
        sys.exit(__doc__)


def records():
    """(id, body) of every record, the id as the CLI names it."""
    for line in (STORE / "records.jsonl").read_text().splitlines():
        r = json.loads(line)["record"]
        yield hashlib.sha256(json.dumps(r, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest(), r["body"]


if __name__ == "__main__":
    main(*(sys.argv[1:] or ["help"]))
