"""Largest absolute activation per block of PaddleOCR-VL (fp32 torch, CPU) on one image: where FP16 would overflow.

usage: python -I act_range.py MODEL_DIR IMAGE TASK
"""
import os
import sys

os.environ.setdefault("HF_HUB_OFFLINE", "1")
import torch
from PIL import Image
from transformers import AutoModelForCausalLM, AutoProcessor

PROMPTS = {"ocr": "OCR:", "table": "Table Recognition:", "formula": "Formula Recognition:"}
model_dir, image, task = sys.argv[1:4]
torch.set_num_threads(4)
proc = AutoProcessor.from_pretrained(model_dir, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(model_dir, trust_remote_code=True, torch_dtype=torch.float32).eval()
img = Image.open(image).convert("RGB")
msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": PROMPTS[task]}]}]
text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
inputs = proc(text=[text], images=[img], return_tensors="pt")
rec = {}


def hook(name):
    def f(m, i, o):
        o = o[0] if isinstance(o, tuple) else o
        o = o.last_hidden_state if hasattr(o, "last_hidden_state") else o
        if isinstance(o, (list, tuple)):
            o = o[0]
        rec[name] = max(rec.get(name, 0.0), o.abs().max().item())
    return f


for i, l in enumerate(model.visual.vision_model.encoder.layers):
    l.register_forward_hook(hook(f"vis.block{i:02d}"))
    l.mlp.fc1.register_forward_hook(hook(f"vis.block{i:02d}.fc1"))
    l.mlp.fc2.register_forward_hook(hook(f"vis.block{i:02d}.fc2"))
model.visual.register_forward_hook(hook("vis.out"))
model.mlp_AR.register_forward_hook(hook("proj.out"))
model.mlp_AR.linear_1.register_forward_hook(hook("proj.fc1"))
for i, l in enumerate(model.model.layers):
    l.register_forward_hook(hook(f"lm.layer{i:02d}"))
    l.mlp.down_proj.register_forward_hook(hook(f"lm.layer{i:02d}.down"))
    l.mlp.gate_proj.register_forward_hook(hook(f"lm.layer{i:02d}.gate"))
model.lm_head.register_forward_hook(hook("lm.logits"))
with torch.no_grad():
    model.generate(**inputs, max_new_tokens=24, do_sample=False, use_cache=True)
top = sorted(rec.items(), key=lambda kv: -kv[1])[:12]
print(image, "overall max:", top)
print("vision residual max:", max(v for k, v in rec.items() if k.startswith("vis.block") and "." not in k[9:]))
print("lm residual max:", max(v for k, v in rec.items() if k.startswith("lm.layer") and k.count(".") == 1))
print("lm layer (mlp) inner max:", max(v for k, v in rec.items() if k.startswith("lm.layer") and k.count(".") == 2))
print("vis fc max:", max(v for k, v in rec.items() if k.startswith("vis.block") and k.count(".") == 2))
