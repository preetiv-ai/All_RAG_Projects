"""Turn the trained checkpoint into the small quantised ONNX model the page loads.

  python export_model.py CHECKPOINT_DIR ../model
"""
import json, os, shutil, sys
import torch
from transformers import BertModel
from onnxruntime.quantization import quantize_dynamic, QuantType

src, out = sys.argv[1:3]
class Embed(torch.nn.Module):
    """Encoder, mean pooling and length normalisation in one graph."""
    def __init__(self, enc): super().__init__(); self.enc = enc
    def forward(self, input_ids, attention_mask):
        h = self.enc(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        m = attention_mask.unsqueeze(-1).to(h.dtype)
        return torch.nn.functional.normalize((h * m).sum(1) / m.sum(1), dim=1)

enc = BertModel.from_pretrained(src, add_pooling_layer=False, attn_implementation="eager").eval()
ids = torch.randint(5, 1000, (2, 12)); mask = torch.ones_like(ids)
os.makedirs(out, exist_ok=True)
full, small = "/tmp/embed_fp32.onnx", "/tmp/embed_int8.onnx"
torch.onnx.export(Embed(enc), (ids, mask), full, input_names=["input_ids", "attention_mask"], output_names=["embedding"],
                  dynamic_axes={"input_ids": {0: "b", 1: "n"}, "attention_mask": {0: "b", 1: "n"}, "embedding": {0: "b"}},
                  opset_version=17, dynamo=False)
quantize_dynamic(full, small, weight_type=QuantType.QInt8, per_channel=True, reduce_range=False)
# Split so every file is under GitHub's 25 MB browser-upload limit.
data = open(small, "rb").read(); size = 20_000_000; parts = []
for f in os.listdir(out):
    if f.startswith("embed.onnx."): os.remove(os.path.join(out, f))
for i in range(0, len(data), size):
    name = f"embed.onnx.{i // size}"; open(os.path.join(out, name), "wb").write(data[i:i + size]); parts.append(name)
json.dump({"parts": parts, "bytes": len(data)}, open(os.path.join(out, "manifest.json"), "w"))
shutil.copy(os.path.join(src, "tokenizer.json"), out)
json.dump({"tokenizer_class": "XLMRobertaTokenizer", "unk_token": "<unk>", "pad_token": "<pad>", "bos_token": "<s>", "eos_token": "</s>"},
          open(os.path.join(out, "tokenizer_config.json"), "w"))
print(parts, round(len(data) / 1e6, 1), "MB")
