"""Pick cleaner English-Maori sentence pairs from the web-mined NLLB set, and drop anything that overlaps the test.

  curl -O https://storage.googleapis.com/allennlp-data-bucket/nllb/eng_Latn-mri_Latn.gz      (1 GB, ODC-BY)
  python select_pairs.py eng_Latn-mri_Latn.gz WORKDIR      # WORKDIR holds eng.jsonl and mri.jsonl from Belebele
"""
import collections, gzip, json, re, sys

src, work = sys.argv[1:3]
norm = lambda s: re.findall(r"\w+", s.lower())
def runs(s, n=6): w = norm(s); return {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)}
test = set()
for name in ("eng", "mri"):
    for line in open(f"{work}/{name}.jsonl", encoding="utf8"):
        r = json.loads(line); test |= runs(r["flores_passage"]) | runs(r["question"])

COMMON = set("te nga ngā o i ki he ko ka kua e a me mo mō no nō ma mā ona ōna tona tōna tetahi tētahi hoki ai ana mai atu kei tenei tēnei ratou rātou".split())
seen, per_site, out, dropped = set(), collections.Counter(), [], 0
for line in gzip.open(src, "rt", encoding="utf8"):
    f = line.rstrip("\n").split("\t")
    if len(f) < 3: continue
    en, mi, score = f[0], f[1], float(f[2])
    urls = [x for x in f[5:] if x.startswith("http")]
    m = re.match(r"https?://([^/:]+)", urls[-1] if urls else ""); site = m.group(1) if m else "none"
    a, b = norm(en), norm(mi)
    if not (4 <= len(a) <= 70 and 4 <= len(b) <= 90) or not .5 <= len(b) / len(a) <= 2.2: continue
    if sum(w in COMMON for w in b) / len(b) < .25: continue                                  # not Maori enough
    if sum(w in COMMON - {"a", "i", "me", "no", "he"} for w in a) > 1: continue              # "English" side is Maori
    local = site.endswith(".nz") or "wikipedia" in site                                      # human-written Maori is likelier here
    if score < (1.07 if local else 1.12): continue
    if set(re.findall(r"\d+", en)) != set(re.findall(r"\d+", mi)): continue                  # numbers must agree
    start = " ".join(b[:8])
    if start in seen or per_site[site] >= (6000 if local else 2500): continue
    if (runs(en) | runs(mi)) & test: dropped += 1; continue
    seen.add(start); per_site[site] += 1; out.append((en, mi, local, score))
json.dump(out, open(f"{work}/pairs.json", "w", encoding="utf8"), ensure_ascii=False)
print(len(out), "pairs kept;", dropped, "dropped because they overlap the test")
