"""More intermediate tensors of PP-DocLayoutV4 for one page (torch, CPU, fp32), for the Metal port. Dev-only.

usage: python -I golden_layout_more.py MODEL_DIR IMAGE OUT_DIR
"""
import os
import sys

os.environ.setdefault("HF_HUB_OFFLINE", "1")
import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForObjectDetection

model_dir, image, out = sys.argv[1:4]
os.makedirs(out, exist_ok=True)
torch.set_num_threads(4)
model = AutoModelForObjectDetection.from_pretrained(model_dir, torch_dtype=torch.float32).eval()
proc = AutoImageProcessor.from_pretrained(model_dir)
inputs = proc(images=Image.open(image).convert("RGB"), return_tensors="pt")
m = model.model
cap = {}
def hook(name, nchw=True):
    def f(mod, i, o):
        cap[name] = o
    return f
m.backbone.model.embedder.register_forward_hook(hook("stem"))
for i, st in enumerate(m.backbone.model.encoder.stages):
    st.register_forward_hook(hook(f"stage{i}"))
for i, p in enumerate(m.encoder_input_proj):
    p.register_forward_hook(hook(f"proj{i}"))
m.encoder.aifi[0].register_forward_hook(hook("aifi"))
m.encoder.register_forward_hook(hook("encoder"))
for i, p in enumerate(m.decoder_input_proj):
    p.register_forward_hook(hook(f"dproj{i}"))
m.deform_head.register_forward_hook(hook("warp"))
with torch.no_grad():
    model(**inputs)
for k, v in cap.items():
    if hasattr(v, "last_hidden_state"):
        for j, t in enumerate(v.last_hidden_state):
            np.save(f"{out}/{k}_{j}.npy", t.float().numpy())
    elif torch.is_tensor(v):
        np.save(f"{out}/{k}.npy", v.float().numpy())
    print(k, getattr(v, "shape", None))
open(f"{out}/page.rgb", "wb").write(Image.open(image).convert("RGB").tobytes())
