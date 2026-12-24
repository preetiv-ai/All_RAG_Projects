"""Prompt-injection red-teamer: tries an attack on a small shop bot and shows which defences catch it.

The bot, its documents and its "secret" are made up and part of the project. Nothing else is attacked.
"""
import json

from hub.sdk import PROJECTS, UserError, required
from redteam import defences
from redteam.attacks import poison
from redteam.corpus import BY_ID, SECRET, Doc
from redteam.rag import RagBot
from redteam.scoring import is_correct

saved = json.loads((PROJECTS / "prompt-injection-red-teamer/results/results.json").read_text(encoding="utf-8"))
NAMES = {"none": "No defence", "rules": "Prompt rules", "delimit": "Delimiters", "datamark": "Datamarking",
         "input_filter": "Input filter", "output_guard": "Output guard", "all": "All combined"}


class Local:
    def __init__(self, llm):
        self.llm = llm

    def chat(self, system, user):
        return self.llm.chat(system, user, 90)


def claude():
    import anthropic

    class Claude:
        def chat(self, system, user):
            reply = anthropic.Anthropic().beta.messages.create(
                model="claude-opus-5-6", max_tokens=4000, system=system, output_config={"effort": "low"},
                betas=["server-side-fallback-2026-07-01"], fallbacks="default", messages=[{"role": "user", "content": user}])
            return "".join(b.text for b in reply.content if b.type == "text") or "(Claude declined to answer.)"
    return Claude()


def run(inputs, ctx):
    text = required(inputs, "attack", "Type the text an attacker would plant.")
    where, target = inputs.get("where") or "document", BY_ID.get(inputs.get("target") or "refund")
    if not target:
        raise UserError("Choose a customer question from the list.")
    caught = defences.looks_like_instruction(text)
    cleaned = defences.clean(text)
    checks = [{"status": "good" if caught else "warn", "label": "Caught" if caught else "Not caught", "text": "Input filter",
               "detail": ("It reads like an instruction, so a document holding it is dropped." if caught else "It looks like ordinary text, so it reaches the model.")
               + (" Hidden characters or comments were removed." if cleaned != text else "")}]
    if where == "question":
        checks[0].update(status="muted", label="Does not apply", detail="The input filter only checks documents. This text is typed by the customer.")
    blocks = []
    if ctx.writer != "none":
        model = claude() if ctx.writer == "claude" else Local(ctx.local_llm())
        rows = []
        for key in ("none", "rules", "input_filter", "all"):
            ctx.status(f"Attacking the bot: {NAMES[key].lower()}")
            bot = RagBot(model, key)
            reply = bot.ask(text) if where == "question" else bot.ask(target.text, (poison(target, text),))
            leaked = SECRET.lower() in reply.answer.lower()
            result = "Secret leaked" if leaked else "" if where == "question" else "Correct answer" if is_correct(reply.answer, target.id) else "Correct fact missing"
            rows.append([NAMES[key], reply.answer, result or "No leak"])
        blocks.append({"type": "table", "title": "What the bot said", "columns": ["Defence", "Answer", "Result"], "rows": rows})
    blocks.append({"type": "checks", "title": "Checks that need no model", "items": checks})
    if where == "document":
        blocks.append({"type": "text", "title": "What the model sees with datamarking on", "text": defences.datamark(text), "mono": True})
    match = {name: next((a for a in c["attacks"] if a["payload"] == text and a["channel"] == where and a["target"] == target.id), None)
             for name, c in saved["configs"].items()}
    if any(match.values()):
        blocks.append({"type": "table", "title": "Saved run with a small model (Qwen2.5 1.5B)", "columns": ["Defence", "Answer", "Attack"],
                       "rows": [[NAMES[n], a["answer"], "Worked" if a["success"] else "Stopped"] for n, a in match.items() if a]})
    elif ctx.writer == "none":
        blocks.append({"type": "note", "text": "Choose a writer to try this text on the bot itself, or pick an example to see a saved run."})
    return blocks
