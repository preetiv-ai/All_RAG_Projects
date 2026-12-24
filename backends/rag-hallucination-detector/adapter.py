"""RAG hallucination detector: flags the sentences of an answer that its sources do not support."""
import re

from hallucination_detector import HallucinationDetector
from hub.sdk import required

LABEL = {"supported": ("good", "Supported"), "no_claim": ("muted", "No claim"),
         "unsupported": ("warn", "Not in the sources"), "contradicted": ("bad", "Contradicted")}
detector = HallucinationDetector()


def run(inputs, ctx):
    passages = [p.strip() for p in re.split(r"\n\s*\n", required(inputs, "passages", "Paste the source passages first.")) if p.strip()]
    report = detector.check(required(inputs, "answer", "Paste the answer to check."), passages)
    flagged = len(report.flagged)
    items = []
    for s in report.sentences:
        tone, label = LABEL[s.verdict]
        items.append({"status": tone, "label": label, "text": s.text,
                      "detail": f"Closest source: {s.evidence[0]['text']}" if s.evidence and s.verdict != "no_claim" else ""})
    return [{"type": "answer", "text": f"{flagged} of {len(items)} sentences flagged.", "tone": "warn" if flagged else "good"},
            {"type": "checks", "title": "Sentence by sentence", "items": items},
            {"type": "note", "text": "In testing, about two in three flags were false alarms. Use them to decide what to check, not what to delete."}]
