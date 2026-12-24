"""Turn data/benchmark.json into the table shown on the page.   python make_results.py"""
import json, os
root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
b = json.load(open(f"{root}/data/benchmark.json"))
json.dump({
    "intro": f"Tested on {b['questions']} questions from Belebele, a reading test translated by people into both languages. Each score is how often the right passage came first out of 488.",
    "columns": ["Search method", "English question, English text", "English question, Māori text", "Māori question, English text", "Māori question, Māori text"],
    "rows": [{"name": r["name"], "values": r["hit1"], "ours": r["name"].endswith("keywords")} for r in b["rows"]],
    "note": "The model was trained on other text, and training sentences that share six or more words in a row with the test were removed. The test covers general topics, not only New Zealand ones.",
}, open(f"{root}/data/results.json", "w", encoding="utf8"), ensure_ascii=False, indent=1)
