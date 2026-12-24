"""Natural-language inference: does the evidence entail the claim, contradict it, or neither?"""

import os
from pathlib import Path

import numpy as np

MODEL = "Xenova/nli-deberta-v3-xsmall"  # ONNX export of cross-encoder/nli-deberta-v3-xsmall, Apache-2.0
FILES = ("tokenizer.json", "onnx/model_quantized.onnx")
MAX_TOKENS = 384
# Column order of the model's output, from its config.json.
CONTRADICTION, ENTAILMENT, NEUTRAL = 0, 1, 2


class NLIModel:
    """Runs the 87 MB quantized model on CPU. It is downloaded once, then cached."""

    def __init__(self, folder: str | Path | None = None, threads: int = 0):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        folder = folder or os.environ.get("NLI_MODEL_DIR")
        if folder:
            tokenizer_path, model_path = (Path(folder) / name for name in FILES)
        else:
            from huggingface_hub import hf_hub_download

            tokenizer_path, model_path = (hf_hub_download(MODEL, name) for name in FILES)
        self.tokenizer = Tokenizer.from_file(str(tokenizer_path))
        self.tokenizer.enable_truncation(MAX_TOKENS, strategy="only_first")  # cut the evidence, never the claim
        self.tokenizer.enable_padding()
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        self.session = ort.InferenceSession(str(model_path), options, providers=["CPUExecutionProvider"])

    def predict(self, pairs: list[tuple[str, str]], batch_size: int = 16) -> np.ndarray:
        """Log-probabilities, one row per (evidence, claim) pair."""
        result = np.zeros((len(pairs), 3))
        order = sorted(range(len(pairs)), key=lambda i: len(pairs[i][0]) + len(pairs[i][1]))
        for start in range(0, len(order), batch_size):
            chosen = order[start : start + batch_size]
            encoded = self.tokenizer.encode_batch([pairs[i] for i in chosen])
            logits = self.session.run(
                None,
                {
                    "input_ids": np.array([e.ids for e in encoded], dtype=np.int64),
                    "attention_mask": np.array([e.attention_mask for e in encoded], dtype=np.int64),
                },
            )[0].astype(np.float64)
            result[chosen] = logits - np.logaddexp.reduce(logits, axis=1, keepdims=True)
        return result
