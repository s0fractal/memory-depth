"""How surprising is the same token when the model sees N tokens before it? N = 16, 32 ... 8192.

    run.py DESIGN.json SEED OUT.json

Every one of 4096 tokens in a row is read at every N, so the depths are compared on the same tokens. To read a target the model gets
BOS and the tokens before it and nothing else. Tokens are read in blocks of max(1, N/8), so a token at depth N sees
between N and N + N/8 tokens (q1 and q2 used N/16). OUT holds numbers and addresses (source, offset in characters), never the text.
"""
import hashlib, json, math, random, subprocess, sys, time
from pathlib import Path

import numpy as np

DEPTHS = [16 << k for k in range(10)]
TOP = DEPTHS[-1]
STEPS = 4096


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
        cp.n_ctx, cp.n_batch, cp.n_ubatch = TOP + TOP // 8 + 8, TOP + TOP // 8 + 8, 512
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


def text(src, home):
    """The files of one source in path order, each after a line with its path."""
    root = Path(src["root"].replace("~", str(home), 1))
    if "commit" in src:
        names = git(root, "ls-tree", "-r", "--name-only", src["commit"]).splitlines()
        read = lambda n: git(root, "show", f"{src['commit']}:{n}")
    else:
        names = [str(p.relative_to(root)) for p in root.rglob("*") if p.is_file()]
        read = lambda n: (root / n).read_bytes().decode("utf-8", "replace")
    names = sorted(n for n in names if n.endswith(tuple(src["endings"])) and not any(x in f"/{n}" for x in src["skip"]))
    out = "".join(f"\n==> {n}\n{read(n)}" for n in names)
    if hashlib.sha256(out.encode()).hexdigest() != src["sha256"]:
        sys.exit(f"not the registered text: {src['name']} {hashlib.sha256(out.encode()).hexdigest()} {len(names)} files {len(out)} chars")
    return out


def streams(design, model, seed):
    """Two stretches from each source that share no token."""
    for src in design["sources"]:
        rng = random.Random(int(hashlib.sha256(f"{seed}:{src['name']}".encode()).hexdigest()[:16], 16))
        whole, span, used = text(src, Path.home()), TOP + STEPS, []
        for _ in range(10_000):
            # A place in characters; tokens are counted from there, so a large source need not be tokenized whole.
            at = rng.randrange(max(1, len(whole) - 8 * span))
            toks = model.tokens(whole[at:at + 8 * span])[:span]
            if len(toks) == span and all(abs(at - o) >= 8 * span for o in used):
                used.append(at)
                yield src["name"], at, toks
                if len(used) == 2:
                    break
        else:
            sys.exit(f"no room in {src['name']}")


def main(design_path, seed, out_path):
    design = json.loads(Path(design_path).read_text())
    design = design.get("design", design)
    path = Path(design["model"]["path"]).expanduser()
    if hashlib.file_digest(path.open("rb"), "sha256").hexdigest() != design["model"]["sha256"]:
        sys.exit("not the registered model file")
    model, rows, t0 = Model(path), [], time.time()
    for name, start, toks in streams(design, model, seed):
        bits = []
        for n in DEPTHS:
            step, line = max(1, n // 8), []
            for j in range(0, STEPS, step):
                at = TOP + j
                line += model.surprisal(toks[at - n:at], toks[at:min(at + step, TOP + STEPS)])
            bits.append([round(x * 10_000) for x in line])
        rows.append({"corpus": "text", "source": name, "start": start, "bits_e4": bits})
        print(f"{time.time() - t0:6.0f}s {name} " + " ".join(f"{sum(b) / len(b) / 1e4:.2f}" for b in bits), flush=True)
    Path(out_path).write_text(json.dumps({"seed": seed, "depths": DEPTHS, "steps": STEPS, "rows": rows}) + "\n")
    model.close()


if __name__ == "__main__":
    main(*sys.argv[1:])
