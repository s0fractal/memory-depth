"""Can a short summary and a few retrieved pieces stand in for 8192 tokens of raw context?

    run.py DESIGN.json SEED OUT.json

For each window the next TARGETS tokens are read after seven different contexts built from the same 8192 tokens before
them. Nothing here looks at the targets: pieces are found with the words of the newest tokens, and the summary is written
from the far part alone, by the same model. OUT holds numbers and addresses (source, offset in characters), never text.
"""
import hashlib, json, math, random, subprocess, sys, time
from collections import Counter
from pathlib import Path

import numpy as np

TOP, NEAR, MEMORY, TARGETS = 8192, 512, 512, 64
PIECE, QUERY = 64, 128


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
        cp.n_ctx, cp.n_batch, cp.n_ubatch = TOP + 512, TOP + 512, 512
        self.ctx = L.llama_init_from_model(self.model, cp)
        self.vocab = L.llama_model_get_vocab(self.model)
        self.size = L.llama_vocab_n_tokens(self.vocab)
        self.bos = L.llama_vocab_bos(self.vocab)
        self.batch = L.llama_batch_init(cp.n_batch, 0, 1)

    def close(self):
        self.L.llama_batch_free(self.batch)
        self.L.llama_free(self.ctx)
        self.L.llama_model_free(self.model)

    def tokens(self, text, special=False):
        raw = text.encode()
        buf = (self.L.llama_token * (len(raw) + 8))()
        n = self.L.llama_tokenize(self.vocab, raw, len(raw), buf, len(buf), False, special)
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

    def write(self, prompt, most):
        """Greedy continuation of `prompt`, at most `most` tokens, without the token that ends it."""
        L, b, out = self.L, self.batch, []
        L.llama_memory_clear(L.llama_get_memory(self.ctx), True)
        feed, pos = prompt, 0
        while True:
            b.n_tokens = len(feed)
            for i, t in enumerate(feed):
                b.token[i], b.pos[i], b.n_seq_id[i], b.seq_id[i][0], b.logits[i] = t, pos + i, 1, 0, int(i == len(feed) - 1)
            if L.llama_decode(self.ctx, b):
                sys.exit("decode failed")
            pos += len(feed)
            t = int(np.ctypeslib.as_array(L.llama_get_logits_ith(self.ctx, len(feed) - 1), shape=(self.size,)).argmax())
            if L.llama_vocab_is_eog(self.vocab, t):
                return out
            out.append(t)
            if len(out) == most:
                return out
            feed = [t]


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


def pieces(far, query, room):
    """Pieces of `far` worth reading again, in their own order, at most `room` tokens, separators not counted: BM25 over
    token ids. A piece that matches is taken with the piece after it, since what followed last time is what helps now."""
    cut = [far[i:i + PIECE] for i in range(0, len(far), PIECE)]
    bags, want = [Counter(c) for c in cut], set(query)
    seen = Counter(t for b in bags for t in b)
    idf = {t: math.log(1 + (len(cut) - seen[t] + 0.5) / (seen[t] + 0.5)) for t in want}
    score = [sum(idf[t] * b[t] * 2.2 / (b[t] + 1.2) for t in want if t in b) for b in bags]
    return gather(cut, sorted(range(len(cut)), key=lambda i: (-score[i], i)), room)


def gather(cut, order, room):
    """Takes pieces in `order`, each with the one after it, while they fit; returns them as runs of neighbours."""
    took = set()
    for i in order:
        new = {i, min(i + 1, len(cut) - 1)} - took
        if (len(took) + len(new)) * PIECE > room:
            break
        took |= new
    runs = []
    for i in sorted(took):
        if i - 1 in took:
            runs[-1] += cut[i]
        else:
            runs.append(list(cut[i]))
    return runs


def contexts(model, toks, rng):
    far, near = toks[:TOP - NEAR], toks[TOP - NEAR:TOP]
    gap, note = model.tokens("\n...\n"), model.tokens("Summary of the text so far:\n")
    ask = model.tokens("<|start_header_id|>user<|end_header_id|>\n\nBelow is the beginning of a text.\n\n", True)
    end = model.tokens("\n\nWrite a summary that would help someone continue this text: what it is about, the names, terms and "
                       "definitions it uses, and its style. At most 180 words, no introduction.<|eot_id|>"
                       "<|start_header_id|>assistant<|end_header_id|>\n\n", True)
    summary = model.write([model.bos] + ask + far + end, MEMORY // 2)
    join = lambda runs: [t for r in runs for t in r + gap]
    cut = [far[i:i + PIECE] for i in range(0, len(far), PIECE)]
    return {
        "near 512": near,
        "near 1024": toks[TOP - NEAR - MEMORY:TOP],
        "raw 8192": toks[:TOP],
        "pieces": join(pieces(far, near[-QUERY:], MEMORY)) + near,
        "random pieces": join(gather(cut, rng.sample(range(len(cut)), len(cut)), MEMORY)) + near,
        "summary": note + summary + gap + near,
        "summary and pieces": note + summary + gap + join(pieces(far, near[-QUERY:], MEMORY // 2)) + near,
    }


def windows(design, model, seed):
    """Stretches of each source that share no character."""
    for src in design["sources"]:
        rng = random.Random(int(hashlib.sha256(f"{seed}:{src['name']}".encode()).hexdigest()[:16], 16))
        whole, span, used = text(src, Path.home()), TOP + TARGETS, []
        for _ in range(100_000):
            at = rng.randrange(max(1, len(whole) - 6 * span))
            if any(abs(at - o) < 6 * span for o in used):
                continue
            toks = model.tokens(whole[at:at + 6 * span])[:span]
            if len(toks) == span:
                used.append(at)
                yield src["name"], at, toks, rng
                if len(used) == src["windows"]:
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
    for name, start, toks, rng in windows(design, model, seed):
        row = {"source": name, "start": start, "length": {}, "bits_e4": {}}
        for arm, context in contexts(model, toks, rng).items():
            row["length"][arm] = len(context)
            row["bits_e4"][arm] = [round(x * 10_000) for x in model.surprisal(context, toks[TOP:])]
        rows.append(row)
        print(f"{time.time() - t0:6.0f}s {name} " + " ".join(f"{sum(b) / len(b) / 1e4:.2f}" for b in row["bits_e4"].values()), flush=True)
    Path(out_path).write_text(json.dumps({"seed": seed, "targets": TARGETS, "rows": rows}) + "\n")
    model.close()


if __name__ == "__main__":
    main(*sys.argv[1:])
