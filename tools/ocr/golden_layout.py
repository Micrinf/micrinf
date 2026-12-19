"""Reference values of PP-DocLayoutV4 for one page (torch, CPU, fp32; transformers >= 5.21): input, raw outputs and the
post-processed regions in reading order. Dev-only.

usage: python -I golden_layout.py MODEL_DIR IMAGE OUT_DIR
"""
import json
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
img = Image.open(image).convert("RGB")
inputs = proc(images=img, return_tensors="pt")
print({k: (tuple(v.shape), v.dtype) for k, v in inputs.items()})
cap = {}
m = model.model
for name in ("backbone", "encoder"):
    if hasattr(m, name):
        getattr(m, name).register_forward_hook(lambda mod, i, o, n=name: cap.__setitem__(n, o))
with torch.no_grad():
    outputs = model(**inputs)
for k, v in outputs.items():
    if torch.is_tensor(v):
        print(k, tuple(v.shape), v.dtype)
        np.save(f"{out}/out_{k}.npy", v.float().numpy())
np.save(f"{out}/pixel_values.npy", inputs["pixel_values"].numpy())
res = proc.post_process_object_detection(outputs, target_sizes=[img.size[::-1]])
regions = []
for r in res:
    for score, label, box, poly in zip(r["scores"], r["labels"], r["boxes"], r["polygon_points"]):
        regions.append({"label": model.config.id2label[label.item()], "score": round(score.item(), 4),
                        "box": [round(x, 2) for x in box.tolist()], "polygon": np.asarray(poly).round(2).tolist()})
json.dump(regions, open(f"{out}/regions.json", "w"), indent=1)
for i, r in enumerate(regions):
    print(i + 1, r["label"], r["score"], r["box"])
