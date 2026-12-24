"""Compare retrieval models on Belebele: 900 questions over 488 passages, human-translated English <-> Maori.

  python benchmark.py WORKDIR                 # WORKDIR holds eng.jsonl and mri.jsonl from facebook/belebele
  python benchmark.py WORKDIR e5=DIR labse=DIR arctic=DIR     # also run off-the-shelf ONNX models

Passages are split in two halves. The keyword weight is chosen on the first half and everything is reported on the second.
"""
import json, math, os, re, sys, unicodedata
from collections import Counter
import numpy as np, onnxruntime as ort
from tokenizers import Tokenizer
from embedder import Embedder

root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
work = sys.argv[1]
rows = lambda n: [json.loads(l) for l in open(f"{work}/{n}.jsonl", encoding="utf8")]
key = lambda r: (r["link"], r["question_number"])
en = {key(r): r for r in rows("eng")}
P, seen, Q, gold = [], {}, [], []
for m in rows("mri"):
    e = en[key(m)]; k = e["flores_passage"]
    if k not in seen: seen[k] = len(P); P.append((k, m["flores_passage"]))
    Q.append((e["question"], m["question"])); gold.append(seen[k])
gold = np.array(gold); L = ("en", "mi"); DIRS = [(a, b) for a in (0, 1) for b in (0, 1)]
first, second = gold % 2 == 0, gold % 2 == 1

def tok(s): return re.findall(r"[^\W_]+", "".join(c for c in unicodedata.normalize("NFD", s) if not unicodedata.combining(c)).lower())
def bm25(docs, qs):
    tf = [Counter(tok(d)) for d in docs]; ln = np.array([sum(t.values()) for t in tf]); df = Counter(w for t in tf for w in t); n = len(docs)
    inv = {}; S = np.zeros((len(qs), n))
    for i, t in enumerate(tf):
        for w, c in t.items(): inv.setdefault(w, []).append((i, c))
    for j, q in enumerate(qs):
        for w in set(tok(q)):
            for i, c in inv.get(w, []): S[j, i] += math.log(1 + (n - df[w] + .5) / (df[w] + .5)) * c * 2.2 / (c + 1.2 * (.25 + .75 * ln[i] / ln.mean()))
    return S

class Other:
    """Off-the-shelf ONNX models, each with its own prefixes and pooling."""
    def __init__(self, kind, folder):
        self.kind = kind; o = ort.SessionOptions(); o.intra_op_num_threads = 4
        self.s = ort.InferenceSession(f"{folder}/onnx/model_quantized.onnx", o)
        self.t = Tokenizer.from_file(f"{folder}/tokenizer.json"); self.t.no_padding(); self.t.enable_truncation(512)
        self.names = {i.name for i in self.s.get_inputs()}; self.pad = 0 if kind == "labse" else 1
        if kind == "labse":
            from safetensors.numpy import load_file
            w = load_file(f"{folder}/dense.st"); self.W, self.b = w["linear.weight"], w["linear.bias"]
    def __call__(self, texts, which):
        pre = {"e5": f"{which}: ", "labse": "", "arctic": "query: " if which == "query" else ""}[self.kind]
        enc = [self.t.encode(pre + x).ids for x in texts]; order = np.argsort([len(e) for e in enc]); out = [None] * len(texts)
        for b in range(0, len(order), 16):
            ix = order[b:b + 16]; n = max(len(enc[i]) for i in ix); ids = np.full((len(ix), n), self.pad, np.int64); mask = np.zeros_like(ids)
            for r, i in enumerate(ix): ids[r, :len(enc[i])] = enc[i]; mask[r, :len(enc[i])] = 1
            feed = {"input_ids": ids, "attention_mask": mask, "token_type_ids": ids * 0}
            o = self.s.run(["sentence_embedding"] if self.kind == "arctic" else None, {k: v for k, v in feed.items() if k in self.names})[0]
            v = {"e5": lambda: (o * mask[..., None]).sum(1) / mask.sum(1)[:, None], "labse": lambda: np.tanh(o[:, 0] @ self.W.T + self.b), "arctic": lambda: o}[self.kind]()
            for r, i in enumerate(ix): out[i] = v[r] / np.linalg.norm(v[r])
        return np.array(out)

def scores(model):
    D = [model([p[b] for p in P], "passage") for b in (0, 1)]; q = [model([x[a] for x in Q], "query") for a in (0, 1)]
    return {(a, b): q[a] @ D[b].T for a, b in DIRS}
def cached(name, fn):
    f = f"{work}/scores_{name}.npz"
    if name != "ours" and os.path.exists(f): z = np.load(f); return {(a, b): z[f"{a}{b}"] for a, b in DIRS}
    s = fn(); np.savez(f, **{f"{a}{b}": s[a, b] for a, b in DIRS}); return s
def hit(S, sel, k): r = (S > S[np.arange(len(gold)), gold][:, None]).sum(1); return float((r[sel] < k).mean())
z = lambda S: (S - S.mean(1, keepdims=True)) / (S.std(1, keepdims=True) + 1e-9)

table = {"Keyword search (BM25)": cached("bm25", lambda: {(a, b): bm25([p[b] for p in P], [x[a] for x in Q]) for a, b in DIRS})}
label = {"e5": "multilingual-e5-small, unchanged", "labse": "LaBSE", "arctic": "Snowflake Arctic Embed M v2"}
for arg in sys.argv[2:]:
    k, d = arg.split("="); table[label[k]] = cached(k, lambda: scores(Other(k, d)))
ours = cached("ours", lambda: scores(Embedder(f"{root}/model", 4))); kw = table["Keyword search (BM25)"]
table["This project, meaning only"] = ours
grid = (0, .1, .25, .5, .75, 1, 1.5)
pick = lambda dirs: max(grid, key=lambda w: sum(hit(z(ours[d]) + w * z(kw[d]), first, 1) + hit(z(ours[d]) + w * z(kw[d]), first, 5) for d in dirs))
same, cross = pick([(0, 0), (1, 1)]), pick([(0, 1), (1, 0)])
table["This project, meaning and keywords"] = {(a, b): z(ours[a, b]) + (same if a == b else cross) * z(kw[a, b]) for a, b in DIRS}

print(f"keyword weight: same language {same}, across languages {cross}; reported on {second.sum()} questions")
out = []
for name, S in table.items():
    h1, h5 = [hit(S[d], second, 1) for d in DIRS], [hit(S[d], second, 5) for d in DIRS]
    print(f"{name:38s} top-1 " + " ".join(f"{x:.3f}" for x in h1) + "   top-5 " + " ".join(f"{x:.3f}" for x in h5))
    out.append({"name": name, "hit1": h1, "hit5": h5})
json.dump({"weights": {"same": same, "cross": cross}, "questions": int(second.sum()), "directions": [f"{L[a]}->{L[b]}" for a, b in DIRS], "rows": out},
          open(f"{root}/data/benchmark.json", "w"), indent=1)
