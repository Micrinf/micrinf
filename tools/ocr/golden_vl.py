"""Reference values of PaddleOCR-VL for one image (torch, CPU, fp32): patches, vision-encoder output, projector output,
last-token logits, greedy text. Dev-only; needs torch + transformers 4.55 + einops.

usage: python -I golden_vl.py MODEL_DIR IMAGE TASK OUT_DIR [MAX_NEW_TOKENS]
"""
import json
import os
import sys

os.environ.setdefault("HF_HUB_OFFLINE", "1")
import numpy as np
import torch
from PIL import Image
from transformers import AutoModelForCausalLM, AutoProcessor

PROMPTS = {"ocr": "OCR:", "table": "Table Recognition:", "formula": "Formula Recognition:", "chart": "Chart Recognition:"}


def main(model_dir, image, task, out, max_new=1024):
    os.makedirs(out, exist_ok=True)
    torch.set_num_threads(4)
    proc = AutoProcessor.from_pretrained(model_dir, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(model_dir, trust_remote_code=True, torch_dtype=torch.float32).eval()
    img = Image.open(image).convert("RGB")
    msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": PROMPTS[task]}]}]
    text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inputs = proc(text=[text], images=[img], return_tensors="pt")
    cap = {}
    model.visual.register_forward_hook(lambda m, i, o: cap.__setitem__("vision", o.last_hidden_state if hasattr(o, "last_hidden_state") else o))
    model.mlp_AR.register_forward_hook(lambda m, i, o: cap.__setitem__("proj", torch.cat(o, 0) if isinstance(o, list) else o))
    with torch.no_grad():
        res = model(**inputs, use_cache=False)
    v = cap["vision"]
    v = torch.cat(v, 0) if isinstance(v, (list, tuple)) else v
    ids = inputs["input_ids"][0]
    np.save(f"{out}/pixel_values.npy", inputs["pixel_values"].numpy())
    np.save(f"{out}/vision.npy", v.reshape(-1, v.shape[-1]).numpy())
    np.save(f"{out}/proj.npy", cap["proj"].numpy())
    np.save(f"{out}/logits_last.npy", res.logits[0, -1].numpy())
    np.save(f"{out}/input_ids.npy", ids.numpy())
    with torch.no_grad():
        gen = model.generate(**inputs, max_new_tokens=int(max_new), do_sample=False, use_cache=True)
    new = gen[0, ids.shape[0]:].tolist()
    np.save(f"{out}/gen_ids.npy", np.array(new))
    txt = proc.tokenizer.decode(new, skip_special_tokens=True)
    open(f"{out}/text.txt", "w").write(txt)
    json.dump({"grid_thw": inputs["image_grid_thw"].tolist(), "prompt": text, "n_prompt": int(ids.shape[0]), "n_new": len(new)},
              open(f"{out}/meta.json", "w"), indent=1, ensure_ascii=False)
    print(image, task, inputs["image_grid_thw"].tolist(), ids.shape[0], len(new))
    print(txt)


main(*sys.argv[1:])
