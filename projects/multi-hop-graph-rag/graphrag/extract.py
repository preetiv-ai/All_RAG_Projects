"""Rule-based relation extraction: one typed, directed edge per verb that joins two entities in a sentence.

This is the offline extractor. `llm_extract.py` produces the same records with Claude.
"""
import re

from .text import sentences

# (relation, active pattern, passive pattern). The passive swaps source and target.
RELATIONS = [
    ("creates", r"creat(?:es?|ing)|generat(?:es?|ing)|provision(?:s|ing)?|spawns?|launch(?:es)?", r"(?:created|generated|provisioned|launched) (?:by|from)"),
    ("manages", r"manag(?:es?|ing)|controls?|maintains?|responsible for|reconciles?|owns?|supervises?", r"(?:managed|controlled|maintained|owned) by"),
    ("requires", r"requires?|needs?|depends? on|must have|relies on", r"(?:required|needed) by"),
    ("uses", r"us(?:es?|ing)|mak(?:es?|ing) use of|consum(?:es?|ing)|mount(?:s|ing)?|references?|refers? to", r"(?:used|consumed|mounted|referenced) by"),
    ("replaces", r"replac(?:es?|ing)|supersedes?|instead of|successor (?:to|of)|alternative to", r"(?:replaced|superseded) (?:by|with)|in favou?r of"),
    ("enforces", r"enforc(?:es?|ing)|limits?|restricts?|constrains?|prevents?|blocks?|protects?", r"(?:enforced|limited|restricted|prevented|protected|constrained) by"),
    ("respects", r"respects?|honou?rs?|tolerates?", r"(?:respected|honou?red|tolerated) by"),
    ("schedules", r"schedul(?:es?|ing)|assigns?|binds?|plac(?:es?|ing)", r"(?:scheduled|assigned|bound|placed) (?:by|to|on|onto)"),
    ("evicts", r"evict(?:s|ing)?|preempt(?:s|ing)?|terminat(?:es?|ing)|delet(?:es?|ing)|removes?", r"(?:evicted|preempted|terminated|deleted|removed) by"),
    ("exposes", r"expos(?:es?|ing)|rout(?:es?|ing)|serv(?:es|ing)|publish(?:es)?|provid(?:es?|ing)", r"(?:exposed|provided|served|published) by"),
    ("implements", r"implement(?:s|ing)?|fulfils?|fulfills?|satisf(?:y|ies)|supports?", r"(?:implemented|fulfilled|supported) (?:by|in)"),
    ("stores", r"stor(?:es?|ing)|persists?|contain(?:s|ing)?|holds?|includ(?:es?|ing)|track(?:s|ing)?|represents?|describes?", r"(?:stored|contained|held|included|tracked|represented|described) (?:in|by)"),
    ("configures", r"configur(?:es?|ing)|sets?|setting|defin(?:es?|ing)|specif(?:y|ies|ying)|enabl(?:es?|ing)|allows?|updates?", r"(?:configured|set|defined|specified|enabled) (?:by|in|with|using|through)"),
    ("is_a", r"(?:is|are) (?:an?|the|one) (?:\w+ ){0,3}", r"(?!)"),
]
RELATIONS = [(name, re.compile(rf"\b(?:{act})\b" if name != "is_a" else rf"\b(?:{act})$", re.I), re.compile(rf"\b(?:{pas})\b", re.I))
             for name, act, pas in RELATIONS]
MAX_GAP = 90
NEGATION = re.compile(r"\b(?:not|never|cannot|without|n't)\b", re.I)


def relation_between(gap: str):
    """The relation whose verb sits closest to the target entity, or None."""
    best = None
    for name, active, passive in RELATIONS:
        for m in passive.finditer(gap):
            if best is None or m.end() > best[0]:
                best = (m.end(), name, True)
        for m in active.finditer(gap):
            if best is None or m.end() > best[0]:
                best = (m.end(), name, False)
    return best and best[1:]


def extract_chunk(chunk: dict, linker) -> list[dict]:
    triples, seen = [], set()
    for sent in sentences(chunk["text"]):
        if sent.startswith("|") or len(sent) > 600:
            continue
        mentions = linker.find(sent)
        for (s1, e1, a), (s2, e2, b) in zip(mentions, mentions[1:]):
            gap = sent[e1:s2]
            if a == b or len(gap) > MAX_GAP or re.search(r"[;:]", gap) or NEGATION.search(gap):
                continue
            hit = relation_between(gap)
            if not hit:
                continue
            name, swap = hit
            src, dst = (b, a) if swap else (a, b)
            if (src, name, dst) not in seen:
                seen.add((src, name, dst))
                triples.append({"source": src, "relation": name, "target": dst, "chunk": chunk["id"], "evidence": sent})
    return triples


def extract(chunks: list[dict], linker) -> list[dict]:
    return [t for chunk in chunks for t in extract_chunk(chunk, linker)]
