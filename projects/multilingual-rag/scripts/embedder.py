"""Python twin of the page's embedder, used to build the index and run the benchmark."""
import json, os
import numpy as np, onnxruntime as ort
from tokenizers import Tokenizer

class Embedder:
    def __init__(self, folder, threads=2):
        m = json.load(open(os.path.join(folder, "manifest.json")))
        o = ort.SessionOptions(); o.intra_op_num_threads = threads
        self.s = ort.InferenceSession(b"".join(open(os.path.join(folder, p), "rb").read() for p in m["parts"]), o)
        self.t = Tokenizer.from_file(os.path.join(folder, "tokenizer.json")); self.t.no_padding(); self.t.enable_truncation(256)
    def __call__(self, texts, kind):
        enc = [self.t.encode(f"{kind}: {x}").ids for x in texts]; out = np.zeros((len(texts), 384), np.float32)
        order = np.argsort([len(e) for e in enc])
        for b in range(0, len(order), 16):
            ix = order[b:b + 16]; n = max(len(enc[i]) for i in ix)
            ids = np.ones((len(ix), n), np.int64); mask = np.zeros_like(ids)
            for r, i in enumerate(ix): ids[r, :len(enc[i])] = enc[i]; mask[r, :len(enc[i])] = 1
            out[ix] = self.s.run(None, {"input_ids": ids, "attention_mask": mask})[0]
        return out
