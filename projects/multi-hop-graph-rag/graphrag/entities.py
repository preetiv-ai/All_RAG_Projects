"""Entity dictionary and entity linking.

Entities come from the docs themselves, not a hand-written list:
  term        glossary entries (and their aliases)
  kind        API kinds declared in page front matter, plus CamelCase words used across pages
  field       `backticked` camelCase fields and flags used in more than one chunk
"""
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"

# Glossary entries about people, process or words too general to connect ideas.
SKIP = {
    "application-architect", "application-developer", "applications", "approver", "cla", "cluster-architect",
    "cluster-operator", "cncf", "code-contributor", "contributor", "developer", "downstream", "upstream", "member",
    "platform-developer", "reviewer", "sig", "wg", "name", "object", "cluster", "api-resource", "duration", "device",
    "Extensions", "infrastructure-resource", "proxy", "certificate", "condition", "logging", "cluster-operations",
    "cluster-infrastructure", "managed-service", "master", "spec", "uid", "watch", "quantity", "event", "image",
    "kubernetes-api", "manifest", "replica", "workload", "disruption", "docker",
}
# In the docs these mean the API kind only when capitalised ("a Service" against "a cloud service").
CASED = {"service", "job", "secret", "deployment", "ingress", "gateway", "lease", "volume", "probe", "selector",
         "drain", "eviction", "role", "endpoint", "workload", "operator", "event"}
EXTRA_ALIASES = {"rbac": ["RBAC"], "pod-security-policy": ["PSP"], "cni": ["network plugin", "CNI plugin"],
                 "persistent-volume-claim": ["PVC"], "persistent-volume": ["PV"],
                 "kube-scheduler": ["scheduler"], "cgroup": ["cgroup v2", "cgroup"],
                 "horizontal-pod-autoscaler": ["HorizontalPodAutoscaler"]}


def key(surface: str) -> str:
    """Case, spacing and plural-insensitive key: 'Persistent Volume Claims' -> 'persistentvolumeclaim'."""
    k = re.sub(r"[\s_-]+", "", surface.lower())
    if k.endswith("ies") and len(k) > 5:
        return k[:-3] + "y"
    if k.endswith("classes"):
        return k[:-2]
    return k[:-1] if k.endswith("s") and not k.endswith(("ss", "us", "is")) else k


WORD = re.compile(r"[A-Za-z0-9][A-Za-z0-9.]*(?:[-/][A-Za-z0-9.]+)*")


class Linker:
    """Longest-match dictionary linker."""

    def __init__(self, entities: dict):
        self.entities = entities
        self.lookup = {}
        self.longest = 1
        for eid, ent in entities.items():
            for alias in ent["aliases"]:
                self.lookup.setdefault(key(alias), eid)
                self.longest = max(self.longest, len(re.split(r"[\s-]+", alias)))

    def find(self, text: str, query: bool = False) -> list[tuple[int, int, str]]:
        words = [(m.start(), m.start() + len(m.group().rstrip(".")), m.group().rstrip(".")) for m in WORD.finditer(text)]
        out, i = [], 0
        while i < len(words):
            for n in range(min(self.longest, len(words) - i), 0, -1):
                start, end = words[i][0], words[i + n - 1][1]
                surface = text[start:end]
                if n > 1 and re.search(r"[^\w\s./-]|\n", surface):
                    continue
                eid = self.lookup.get(key(surface))
                if not eid:
                    continue
                if not query and n == 1 and key(surface) in CASED and surface[0].islower():
                    continue
                out.append((start, end, eid))
                i += n - 1
                break
            i += 1
        return out


def build_entities(chunks: list[dict], glossary: dict, min_chunks: int = 2) -> dict:
    entities, taken = {}, {}

    def add(eid, name, aliases, etype):
        aliases = [a for a in aliases if key(a) not in taken]
        if not aliases or eid in entities:
            return
        entities[eid] = {"name": name, "type": etype, "aliases": aliases}
        taken.update({key(a): eid for a in aliases})

    for term in glossary["terms"]:
        if term["id"] in SKIP:
            continue
        title = re.sub(r"\s*\((disambiguation|control group|software|[^)]*)\)", "", term["title"]).strip()
        short = re.findall(r"\(([A-Z]{2,5})\)", term["title"])
        add(term["id"], title, [title, term["id"], *term["aka"], *short, *EXTRA_ALIASES.get(term["id"], [])], "term")
    for kind in glossary["kinds"]:
        add(kind.lower(), kind, [kind], "kind")

    seen, forms = defaultdict(set), defaultdict(Counter)
    for chunk in chunks:
        # Each match is (surface, type).
        found = [(m, "kind") for m in re.findall(r"\b(?:[A-Z][a-z0-9]+){2,}\b", chunk["text"])]
        for code in re.findall(r"`([^`\n]{3,60})`", chunk["text"]):
            if re.fullmatch(r"(?:\.?[a-z][\w]*\.)*[a-z]+(?:[A-Z][a-z0-9]*)+", code):
                found.append((code.split(".")[-1], "field"))
            elif re.fullmatch(r"--[a-z-]+|[a-z.-]+\.kubernetes\.io/[a-zA-Z-]+", code):
                found.append((code.lstrip("-"), "field"))
        for surface, etype in found:
            seen[(key(surface), etype)].add(chunk["id"])
            forms[(key(surface), etype)][surface] += 1
    for (k, etype), where in sorted(seen.items()):
        if len(where) >= min_chunks and k not in taken:
            surface = forms[(k, etype)].most_common(1)[0][0]
            add(k, surface, [surface], etype)
    return entities


def load_corpus():
    corpus = json.loads((DATA / "chunks.json").read_text(encoding="utf-8"))
    glossary = json.loads((DATA / "glossary.json").read_text(encoding="utf-8"))
    return corpus, glossary
