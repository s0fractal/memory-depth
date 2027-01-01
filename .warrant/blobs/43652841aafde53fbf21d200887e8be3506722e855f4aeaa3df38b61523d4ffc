"""How surprising is the same token when the model sees N tokens before it? N = 16, 32 ... 8192.

    run.py DESIGN.json SEED OUT.json

Every target token is read at every N, so the depths are compared on the same tokens. To read a target the model gets
BOS and the tokens before it and nothing else. Targets are read in blocks of max(1, N/16), so a token at depth N sees
between N and N + N/16 tokens. OUT holds numbers and addresses (repository, commit, path, offset), never the text.
"""
import hashlib, json, math, random, subprocess, sys, time
from pathlib import Path

import numpy as np

DEPTHS = [16 << k for k in range(10)]
TOP = DEPTHS[-1]
TARGETS = 32


class Model:
    def __init__(self, path):
        import llama_cpp as L
        self.L = L
        L.llama_backend_init()
        mp = L.llama_model_default_params()
        mp.n_gpu_layers = 999
        self.model = L.llama_model_load_from_file(str(path).encode(), mp)
        if not self.model:
            sys.exit("model not loaded")
        cp = L.llama_context_default_params()
        cp.n_ctx, cp.n_batch, cp.n_ubatch = TOP + TOP // 16 + 8, TOP + TOP // 16 + 8, 512
        self.ctx = L.llama_init_from_model(self.model, cp)
        self.vocab = L.llama_model_get_vocab(self.model)
        self.size = L.llama_vocab_n_tokens(self.vocab)
        self.bos = L.llama_vocab_bos(self.vocab)
        self.batch = L.llama_batch_init(cp.n_batch, 0, 1)

    def close(self):
        self.L.llama_batch_free(self.batch)
        self.L.llama_free(self.ctx)
        self.L.llama_model_free(self.model)

    def tokens(self, text):
        raw = text.encode()
        buf = (self.L.llama_token * (len(raw) + 8))()
        n = self.L.llama_tokenize(self.vocab, raw, len(raw), buf, len(buf), False, False)
        if n < 0:
            sys.exit("tokenizer buffer")
        return list(buf[:n])

    def surprisal(self, context, block):
        """Bits of each token of `block`, read after BOS + context + the tokens of the block before it."""
        L, b = self.L, self.batch
        seq = [self.bos] + context + block[:-1]
        first = len(seq) - len(block)
        L.llama_memory_clear(L.llama_get_memory(self.ctx), True)
        b.n_tokens = len(seq)
        for i, t in enumerate(seq):
            b.token[i], b.pos[i], b.n_seq_id[i], b.seq_id[i][0], b.logits[i] = t, i, 1, 0, int(i >= first)
        if L.llama_decode(self.ctx, b):
            sys.exit("decode failed")
        out = []
        for k, t in enumerate(block):
            x = np.ctypeslib.as_array(L.llama_get_logits_ith(self.ctx, first + k), shape=(self.size,)).astype(np.float64)
            m = x.max()
            out.append(float((m + math.log(np.exp(x - m).sum()) - x[t]) / math.log(2)))
        return out


def git(repo, *a):
    return subprocess.run(["git", "-C", str(repo), *a], capture_output=True, check=True).stdout.decode("utf-8", "replace")


def sources(design, kind, root, model, rng):
    """[(address, tokens)]: texts long enough to hold a window, in an order drawn by rng, as many as there are windows."""
    found = []
    for repo, commit in sorted(design["repositories"].items()):
        where = root / repo
        if kind == "log":
            found.append((f"{repo}@{commit}:log", where, ("log", "--no-merges", "--format=%B", commit)))
            continue
        for p in git(where, "ls-tree", "-r", "--name-only", commit).splitlines():
            if p.endswith(tuple(design["endings"][kind])) and not any(x in p for x in design["skip"]):
                found.append((f"{repo}@{commit}:{p}", where, ("show", f"{commit}:{p}")))
    rng.shuffle(found)
    out = []
    for addr, where, cmd in found:
        text = git(where, *cmd)
        toks = model.tokens(text) if len(text) > 2 * TOP else []
        if len(toks) >= TOP + 8 * TARGETS:
            out.append((addr, toks))
            if len(out) == design["windows"][kind]:
                break
    return out


def windows(design, kind, root, model, seed):
    rng = random.Random(int(hashlib.sha256(f"{seed}:{kind}".encode()).hexdigest()[:16], 16))
    n = design["windows"][kind]
    if kind == "random":
        for k in range(n):
            toks = model.tokens("".join(rng.choice("abcdefghijklmnopqrstuvwxyz") for _ in range(4 * TOP)))
            yield f"random:{k}", 0, toks[:TOP + TARGETS]
        return
    src = sources(design, kind, root, model, rng)
    taken = {}
    for k in range(n):
        addr, toks = src[k % len(src)]
        for _ in range(1000):
            s = rng.randrange(len(toks) - TOP - TARGETS + 1)
            if all(abs(s - o) >= TARGETS for o in taken.get(addr, [])):
                break
        else:
            sys.exit(f"no room in {addr}")
        taken.setdefault(addr, []).append(s)
        yield addr, s, toks[s:s + TOP + TARGETS]


def main(design_path, seed, out_path):
    design = json.loads(Path(design_path).read_text())
    design = design.get("design", design)
    path = Path(design["model"]["path"]).expanduser()
    if hashlib.file_digest(path.open("rb"), "sha256").hexdigest() != design["model"]["sha256"]:
        sys.exit("not the registered model file")
    model, root, rows, t0 = Model(path), Path(__file__).resolve().parents[2], [], time.time()
    for kind in design["corpora"]:
        for addr, start, toks in windows(design, kind, root, model, seed):
            if len(toks) != TOP + TARGETS:
                sys.exit(f"short window {addr}")
            bits = []
            for n in DEPTHS:
                step, line = max(1, n // 16), []
                for j in range(0, TARGETS, step):
                    at = TOP + j
                    line += model.surprisal(toks[at - n:at], toks[at:min(at + step, TOP + TARGETS)])
                bits.append([round(x * 10_000) for x in line])
            rows.append({"corpus": kind, "source": addr, "start": start, "bits_e4": bits})
            print(f"{time.time() - t0:6.0f}s {kind} {addr} " + " ".join(f"{sum(b) / len(b) / 1e4:.2f}" for b in bits), flush=True)
    Path(out_path).write_text(json.dumps({"seed": seed, "depths": DEPTHS, "targets": TARGETS, "rows": rows}) + "\n")
    model.close()


if __name__ == "__main__":
    main(*sys.argv[1:])
