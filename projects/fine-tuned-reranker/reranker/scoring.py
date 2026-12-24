"""Score question/answer pairs with a cross-encoder."""
import numpy as np
import torch

OFF_THE_SHELF = "cross-encoder/ms-marco-MiniLM-L6-v2"
MAX_LENGTH = 256


def load_model(name, max_length=MAX_LENGTH):
    from sentence_transformers import CrossEncoder
    model = CrossEncoder(str(name), max_length=max_length, num_labels=1)
    model.model.float()  # the saved fine-tuned weights are half precision, to keep the file small
    return model


def autocast():
    """bf16 where it is fast (recent GPUs, and CPUs with AMX); otherwise full precision."""
    if torch.cuda.is_available():
        return torch.autocast("cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_bf16_supported())
    amx = getattr(torch.cpu, "_is_amx_tile_supported", lambda: False)()
    return torch.autocast("cpu", dtype=torch.bfloat16, enabled=amx)


def score_pairs(model, pairs, batch_size=64):
    with autocast():
        return np.asarray(model.predict(pairs, batch_size=batch_size, show_progress_bar=False,
                                        activation_fn=torch.nn.Identity()), dtype=float)


def rerank_split(model, split, corpus, depth=100):
    """Reorder every question's BM25 candidates. Returns ({qid: ranking}, {qid: {doc: score}})."""
    pairs, owner = [], []
    for q, row in split.items():
        for d in row["candidates"][:depth]:
            pairs.append((row["query"], corpus[d]))
            owner.append((q, d))
    scores = {q: {} for q in split}
    for (q, d), s in zip(owner, score_pairs(model, pairs)):
        scores[q][d] = float(s)
    rankings = {q: sorted(s, key=lambda d: -s[d]) for q, s in scores.items()}
    return rankings, scores
