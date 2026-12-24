"""Build data/corpus.json from openly licensed Wikipedia text (CC BY-SA).

Maori articles:   Maori Wikipedia (mi.wikipedia.org)
English articles: Simple English Wikipedia (simple.wikipedia.org)
Both come from the wikimedia/wikipedia dataset on Hugging Face, 1 November 2023 dump.

  python build_corpus.py mi.parquet simple.parquet ../data/corpus.json
"""
import json, re, sys
import pyarrow.parquet as pq

MI = """Tiriti o Waitangi|Aotearoa|Reo Māori|Kauri|Matariki|Kākāpō|Huia|Whina Cooper|Marae|Te Rauparaha|Pōhutukawa|Tongariro|Hawaiki|Te Wiki o te Reo Māori|Pāremata Māori|Kororā|Te Taura Whiri i te Reo Māori|Rewi Maniapoto|Te Atairangikaahu|Ture Reo Māori 1987|Te Kooti|Tāmati Wāka Nene|Ngā Puhi|Te Arawa|Māhoe|Kiwi|Tāmaki-makau-rau|Te Rangi Hīroa|Tūī|Moa|Kea|Te Whanga-nui-a-Tara|Ōtautahi|Hōne Heke|Māui|Meri Te Tai Mangakāhia|Hōri Kerei|Timi Kara|Weka|Takahē|Hoiho|Aoraki""".split("|")
EN = """New Zealand|Edmund Hillary|Wellington|Abel Tasman|Auckland|Ernest Rutherford|Polynesia|Kiwi|Māori language|Mount Ruapehu|Air New Zealand|Helen Clark|Christchurch|Moa|Dunedin|Haast's eagle|Kakapo|Haka|Kowhai|Dinornis|Animals of New Zealand|Pōhutukawa|North Island|South Island|Cook Strait|Pavlova (food)|David Lange|Kea|God Defend New Zealand|2010 Canterbury earthquake|Burt Munro|National parks of New Zealand|Takahē|HMS Endeavour|2011 Christchurch earthquake|Kate Edger|Little penguin|Phormium tenax|ANZAC Day|Yellow-eyed penguin|Māori people|Bill Apiata|Kate Wilson Sheppard|Whina Cooper|Southern Alps|Katherine Mansfield|New Zealand Parliament|Treaty of Waitangi|New Zealand national rugby union team|Moeraki Boulders|Flag of New Zealand|Battle of Kororāreka|2016 Kaikoura earthquake|Queenstown, New Zealand|Mount Cook|Waitangi Day|Tuatara|Kererū|Nelson, New Zealand|New Plymouth|University of Otago|Rotorua|Stewart Island""".split("|")

STOP = re.compile(r"^(tohutoro|tirohia hoki|ngā hononga|hononga|he tohutoro|he hononga|kōrero atu|pukapuka|ngā tohutoro|references|other websites|related pages|notes|gallery|more reading|further reading|sources|bibliography|footnotes|other sources)\b", re.I)

def chunks(text, limit=95):
    out, cur = [], []
    def flush():
        if cur:
            t = " ".join(cur)
            if len(t.split()) >= 12: out.append(t)
            cur.clear()
    for para in re.split(r"\n+", text):
        p = re.sub(r"\s+", " ", re.sub(r"\((?:[;,\s]*)\)\s?", "", para)).strip()
        p = re.sub(r"\([;,]\s*", "(", p); p = re.sub(r"\s*,(?:\s*,)+", ",", p)
        if not p: continue
        if STOP.match(p) and len(p.split()) < 5: break
        if len(p.split()) < 6 or "{{" in p or "|" in p or not re.search(r"[.!?:”\"']$", p):  # headings, templates, list rows
            continue
        for s in re.split(r"(?<=[.!?])\s+(?=[\"'“‘A-ZĀĒĪŌŪ])", p):
            if re.search(r"\s[.,]", s): continue  # the dump drops some measurements, leaving "a height of ."
            n = sum(len(c.split()) for c in cur)
            if n and n + len(s.split()) > limit: flush()
            cur.append(s)
        if sum(len(c.split()) for c in cur) > 45: flush()
    flush()
    return out

def load(path, titles, lang, site):
    rows = {r["title"]: r for r in pq.read_table(path).to_pylist() if r["title"] in set(titles)}
    for t in titles:
        if t not in rows: print("missing", lang, t); continue
        for i, c in enumerate(chunks(rows[t]["text"])[:14]):
            yield {"id": f"{lang}-{rows[t]['id']}-{i}", "lang": lang, "title": t, "text": c,
                   "url": f"https://{site}.wikipedia.org/wiki/{t.replace(' ', '_')}"}

if __name__ == "__main__":
    mi, en, out = sys.argv[1:4]
    docs = list(load(mi, MI, "mi", "mi")) + list(load(en, EN, "en", "simple"))
    json.dump(docs, open(out, "w", encoding="utf8"), ensure_ascii=False, indent=0)
    for l in ("mi", "en"):
        d = [x for x in docs if x["lang"] == l]
        print(l, len({x["title"] for x in d}), "articles", len(d), "passages")
