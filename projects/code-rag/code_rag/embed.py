"""Local embedding model. Nothing is sent to an outside service.

bge-small-en-v1.5, quantized to 34 MB. The web page loads the same ONNX file, so
a question gets the same vector in the browser as it does here.
"""

from __future__ import annotations

import os

import numpy as np

MODEL = "Xenova/bge-small-en-v1.5"
# The model was trained with this prefix on questions, but not on documents.
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def _model_file(name: str) -> str:
    """Download from Hugging Face once, or use a local copy if one is given."""
    local = os.environ.get("CODE_RAG_MODEL_DIR")
    if local:
        return os.path.join(local, name)
    from huggingface_hub import hf_hub_download

    return hf_hub_download(MODEL, name)


class Embedder:
    def __init__(self) -> None:
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self.tok = Tokenizer.from_file(_model_file("tokenizer.json"))
        self.tok.enable_truncation(max_length=512)
        self.session = ort.InferenceSession(
            _model_file("onnx/model_quantized.onnx"),
            providers=["CPUExecutionProvider"],
        )

    def encode(self, texts: list[str]) -> np.ndarray:
        out = []
        # One text at a time: with dynamic quantization, a text's vector shifts
        # slightly depending on what else is in its batch.
        for text in texts:
            enc = self.tok.encode(text)
            ids = np.array([enc.ids], dtype=np.int64)
            hidden = self.session.run(
                None,
                {
                    "input_ids": ids,
                    "attention_mask": np.ones_like(ids),
                    "token_type_ids": np.zeros_like(ids),
                },
            )[0]
            vec = hidden[0, 0]  # the [CLS] position summarises the text
            out.append(vec / np.linalg.norm(vec))
        return np.array(out, dtype=np.float32)

    def query(self, text: str) -> np.ndarray:
        return self.encode([QUERY_PREFIX + text])[0]
