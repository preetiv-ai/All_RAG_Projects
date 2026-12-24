"""One language model answers 72 questions from each strategy's top five passages, and a second one grades the answers.

    python -m ragdash.judge_run --model qwen3.5:2b --judge qwen3.5:4b

Works with any OpenAI-style server, such as Ollama or llama.cpp. Run ragdash.search_run first.
Writes results/answers.json after every question, and carries on from there if it is stopped.
"""
import argparse
import json
import random
import re
import time
import urllib.request
from pathlib import Path

from .testsets import load_all

RESULTS = Path(__file__).resolve().parents[1] / "results"
PER_SET = 12
JUDGED = ("keyword", "meaning", "hybrid_rerank")  # the two basic searches and the fullest one, to keep the run short
PASSAGE_CHARS = 1200   # of each passage the answering model reads
EVIDENCE_CHARS = 2000  # of each passage the judge reads
VERDICTS = ("correct", "partly", "wrong")

ANSWER = """Answer the question using only the passages. Reply with the answer alone, in one or two short sentences. \
If the passages do not contain the answer, reply with exactly: NOT FOUND"""
JUDGE = """You grade answers to questions. You get the evidence that holds the true answer, sometimes a reference answer, \
the question, and the answer to grade.
- correct: says what the evidence or reference answer says, in any words. Extra true detail is fine.
- partly: gets a needed part right but misses or garbles another needed part.
- wrong: contradicts the evidence, answers something else, or gives a fact the evidence does not support.
First give the reason in one short sentence, then the verdict."""
SCHEMA = {"type": "object", "additionalProperties": False, "required": ["reason", "verdict"],
          "properties": {"reason": {"type": "string", "maxLength": 300}, "verdict": {"enum": list(VERDICTS)}}}


def chosen(sets):
    """The 72 questions: 12 from each test set, drawn with a fixed seed."""
    return {q["id"] for s in sets for q in random.Random(7).sample(s["questions"], PER_SET)}


def passage_text(passage, limit):
    return f"{passage['title']}\n{passage['text'][:limit]}"


def answer_prompt(question, passages):
    return "\n\n".join(f"[{n}] {passage_text(p, PASSAGE_CHARS)}" for n, p in enumerate(passages, 1)) + f"\n\nQuestion: {question}"


def judge_prompt(question, reference, evidence, answer):
    known = f"\n\nReference answer: {reference}" if reference else ""
    return "Evidence:\n" + "\n\n".join(passage_text(p, EVIDENCE_CHARS) for p in evidence) + f"{known}\n\nQuestion: {question}\n\nAnswer to grade: {answer}"


def not_found(answer):
    return re.sub(r"[^a-z ]", "", answer.lower()).strip().startswith("not found")


class Model:
    def __init__(self, url, name):
        self.url, self.name = url.rstrip("/") + "/v1/chat/completions", name

    def __call__(self, system, user, max_tokens, schema=None):
        body = {"model": self.name, "temperature": 0, "max_tokens": max_tokens, "chat_template_kwargs": {"enable_thinking": False},
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
        if schema:
            body["response_format"] = {"type": "json_schema", "json_schema": {"name": "grade", "strict": True, "schema": schema}}
        request = urllib.request.Request(self.url, json.dumps(body).encode(), {"content-type": "application/json"})
        # The model is on this machine or network, so a proxy setting must not get in the way.
        with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(request, timeout=900) as reply:
            return json.load(reply)["choices"][0]["message"]["content"].split("</think>")[-1].strip()


def write_answers(model, q, passages):
    written = {}
    for name in JUDGED:
        ids = tuple(q["top"][name])
        if ids not in written:
            written[ids] = model(ANSWER, answer_prompt(q["question"], [passages[i] for i in ids]), 150) if ids else "NOT FOUND"
    return {name: {"answer": written[tuple(q["top"][name])]} for name in JUDGED}


def grade(judge, q, passages, answers):
    evidence = [passages[i] for need in q["gold"] for i in need]
    graded = {}
    for entry in answers.values():
        text = entry["answer"]
        if text not in graded:
            graded[text] = ({"verdict": "no answer", "reason": ""} if not_found(text) else
                            json.loads(judge(JUDGE, judge_prompt(q["question"], q["answer"], evidence, text), 200, SCHEMA)))
        entry.update(graded[text])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", default="http://localhost:11434")
    parser.add_argument("--model", required=True, help="writes the answers")
    parser.add_argument("--judge", help="grades them; leave out to only write the answers")
    parser.add_argument("--judge-url", help="if the judge runs on another server")
    options = parser.parse_args()
    sets = json.loads((RESULTS / "search.json").read_text(encoding="utf-8"))["sets"]
    passages = {s.id: s.passages for s in load_all()}
    path, wanted = RESULTS / "answers.json", chosen(sets)
    saved = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    if saved.get("model") != options.model:
        saved = {"model": options.model, "judge": "", "answers": {}}
    regrade = options.judge and saved["judge"] != options.judge
    model, judge = Model(options.url, options.model), Model(options.judge_url or options.url, options.judge)
    todo = [(s["id"], q) for s in sets for q in s["questions"] if q["id"] in wanted]
    for n, (set_id, q) in enumerate(todo, 1):
        start = time.time()
        if q["id"] not in saved["answers"]:
            saved["answers"][q["id"]] = write_answers(model, q, passages[set_id])
        answers = saved["answers"][q["id"]]
        if options.judge and (regrade or any("verdict" not in a for a in answers.values())):
            grade(judge, q, passages[set_id], answers)
        path.write_text(json.dumps(saved, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"{n}/{len(todo)} {q['id']} {time.time() - start:.0f}s", flush=True)
    if options.judge:
        saved["judge"] = options.judge
        path.write_text(json.dumps(saved, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
