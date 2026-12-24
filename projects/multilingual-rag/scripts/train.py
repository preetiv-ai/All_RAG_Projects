"""Teach multilingual-e5-small te reo Maori by distillation.

A frozen copy of the model (the teacher) embeds the English side of each pair. The student learns to give the
Maori side the same vector, so both languages end up in one space. The vocabulary is first cut from 250,000 to
about 31,000 pieces, which is what makes the model small enough for a web page.

  python train.py WORKDIR OUT [PAIRS]
WORKDIR: eng.jsonl and mri.jsonl (the test, so overlaps can be removed), pairs.json, ntrex.en, ntrex.mi (davidstap/NTREX), mi.parquet, simple.parquet (wikimedia/wikipedia),
         e5/ (model.safetensors and config.json from intfloat/multilingual-e5-small, tokenizer.json from Xenova/multilingual-e5-small)
About 30 minutes on a 4-core CPU with bfloat16 support.
"""
import collections, json, os, random, re, sys, time
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer
from transformers import BertModel

work, out = sys.argv[1:3]; limit = int(sys.argv[3]) if len(sys.argv) > 3 else 60000
torch.manual_seed(0); random.seed(0); os.makedirs(out, exist_ok=True)
pairs = [(a, b) for a, b, local, s in json.load(open(f"{work}/pairs.json")) if s >= (1.075 if local else 1.13)]
random.shuffle(pairs); pairs = pairs[:limit]

# --- cut the vocabulary to pieces that English and Maori text actually uses
cfg = json.load(open(f"{work}/e5/tokenizer.json")); big = Tokenizer.from_file(f"{work}/e5/tokenizer.json")
texts = [x for p in pairs for x in p] + [r["text"][:3000] for r in pq.read_table(f"{work}/mi.parquet").to_pylist()]
texts += [r["text"][:1500] for r in random.sample(pq.read_table(f"{work}/simple.parquet").to_pylist(), 40000)]
used = collections.Counter()
for i in range(0, len(texts), 4000):
    for e in big.encode_batch(texts[i:i + 4000]): used.update(e.ids)
vocab = cfg["model"]["vocab"]; bare = lambda t: t.replace("▁", "")
keep = set(range(4)) | {i for i, n in used.items() if n >= 4} | {len(vocab) - 1}
keep |= {i for i, (t, _) in enumerate(vocab) if len(bare(t)) <= 1 and ord(bare(t) or "a") < 0x250}
keep = sorted(k for k in keep if k < len(vocab)); new = {o: n for n, o in enumerate(keep)}
cfg["model"]["vocab"] = [vocab[k] for k in keep]; cfg["model"]["unk_id"] = new[cfg["model"]["unk_id"]]
for a in cfg["added_tokens"]: a["id"] = new[a["id"]]
for s in cfg["post_processor"].get("special_tokens", {}).values(): s["ids"] = [new[i] for i in s["ids"]]
json.dump(cfg, open(f"{out}/tokenizer.json", "w"), ensure_ascii=False)
small = Tokenizer.from_file(f"{out}/tokenizer.json")
for t in (big, small): t.no_padding(); t.enable_truncation(160)
print("vocabulary", len(vocab), "->", len(keep))

teacher = BertModel.from_pretrained(f"{work}/e5", add_pooling_layer=False).eval()
student = BertModel.from_pretrained(f"{work}/e5", add_pooling_layer=False)
emb = torch.nn.Embedding(len(keep), 384, padding_idx=1); emb.weight.data = student.embeddings.word_embeddings.weight.data[keep].clone()
student.embeddings.word_embeddings = emb; student.config.vocab_size = len(keep); student.train()

def embed(model, tok, xs):
    e = [tok.encode(x).ids for x in xs]; n = max(map(len, e))
    ids = torch.ones(len(e), n, dtype=torch.long); mask = torch.zeros_like(ids)
    for i, x in enumerate(e): ids[i, :len(x)] = torch.tensor(x); mask[i, :len(x)] = 1
    with torch.autocast("cpu", torch.bfloat16): h = model(input_ids=ids, attention_mask=mask).last_hidden_state
    h = h.float(); return F.normalize((h * mask[..., None]).sum(1) / mask.sum(1, keepdim=True), dim=1)

# --- 600 news sentences are held out to watch progress; the rest join training
news = list(zip(open(f"{work}/ntrex.en").read().split("\n"), open(f"{work}/ntrex.mi").read().split("\n")))[:1997]
held, news = news[:600], news[600:]
runs = lambda s, n=6: (lambda w: {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)})(re.findall(r"\w+", s.lower()))
test = set()                                                               # keep test text out of training here too
for name in ("eng", "mri"):
    for line in open(f"{work}/{name}.jsonl", encoding="utf8"):
        r = json.loads(line); test |= runs(r["flores_passage"]) | runs(r["question"])
news = [p for p in news if not (runs(p[0]) | runs(p[1])) & test]
with torch.no_grad(): target = torch.cat([embed(teacher, big, ["passage: " + a for a, _ in held[i:i + 50]]) for i in range(0, 600, 50)])
def check():
    student.eval()
    with torch.no_grad(): m = torch.cat([embed(student, small, ["query: " + b for _, b in held[i:i + 50]]) for i in range(0, 600, 50)])
    student.train(); return ((m @ target.T).argmax(1) == torch.arange(600)).float().mean().item()
print(len(news), "news sentences used; held-out Maori to English sentence match before training", round(check(), 3), flush=True)

join = lambda rows: (" ".join(r[0] for r in rows), " ".join(r[1] for r in rows))
def batches(rows, n): return [rows[i:i + n] for i in range(0, len(rows) - n + 1, n)]
cut = int(len(pairs) * .7)
todo = batches(sorted(pairs[:cut], key=lambda p: len(p[1])), 64)
rest = pairs[cut:]; todo += batches(sorted((join(rest[i:i + 3]) for i in range(0, len(rest) - 2, 3)), key=lambda p: len(p[1])), 32)
paras = [join(news[i:i + 4]) for i in range(0, len(news) - 3, 2)]
for _ in range(2): random.shuffle(news); random.shuffle(paras); todo += batches(news, 64) + batches(paras, 32)
random.shuffle(todo); steps = len(todo)

is_emb = lambda n: "word_embeddings" in n
rates = (3e-4, 5e-5)
opt = torch.optim.AdamW([{"params": [p for n, p in student.named_parameters() if is_emb(n)]}, {"params": [p for n, p in student.named_parameters() if not is_emb(n)]}], lr=5e-5, weight_decay=.01)
t0, avg = time.time(), 0
for i, b in enumerate(todo):
    for g, r in zip(opt.param_groups, rates): g["lr"] = r * min((i + 1) / 100, (steps - i) / steps)
    kind = random.choice(["query: ", "passage: "])
    with torch.no_grad(): y = embed(teacher, big, [kind + p[0] for p in b])
    english = random.random() < .12                                       # now and then revise English, so it is not forgotten
    x = embed(student, small, [kind + p[0 if english else 1] for p in b])
    s, want = x @ y.T, torch.arange(len(b))
    ce = F.cross_entropy(s / .02, want, reduction="none") + F.cross_entropy(s.T / .02, want, reduction="none")
    good = ce.detach().argsort()[:int(len(b) * .8)]                       # mined pairs are noisy: skip the fifth that fit worst
    loss = .5 * ce[good].mean() + 5 * (1 - (x * y).sum(1))[good].mean()
    loss.backward(); torch.nn.utils.clip_grad_norm_(student.parameters(), 1.); opt.step(); opt.zero_grad()
    avg = .98 * avg + .02 * loss.item()
    if i % 150 == 149: print(f"{i + 1}/{steps} loss {avg:.3f} held-out {check():.3f} {time.time() - t0:.0f}s", flush=True); student.save_pretrained(out)
student.save_pretrained(out); print("held-out after training", round(check(), 3))
