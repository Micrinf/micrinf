#!/usr/bin/env python3
"""Tokenizer helper for the Muse folder (needs `tokenizers` and `jinja2`).
  tok.py <folder> chat "user text" [--effort low|medium|high|xhigh] [--system TEXT]  -> comma separated ids of the prompt
  tok.py <folder> text "plain text"                                                 -> ids with the BOS first
  tok.py <folder> decode 1,2,3                                                      -> the text (special tokens kept)
"""
import argparse, json, os, re
from datetime import date

from jinja2 import Environment
from tokenizers import Tokenizer

ap = argparse.ArgumentParser()
ap.add_argument("folder")
ap.add_argument("cmd", choices=["chat", "text", "decode"])
ap.add_argument("arg")
ap.add_argument("--effort", default=None)
ap.add_argument("--system", default=None)
a = ap.parse_args()
tk = Tokenizer.from_file(os.path.join(a.folder, "tokenizer.json"))
if a.cmd == "decode":
    print(tk.decode([int(x) for x in a.arg.split(",") if x], skip_special_tokens=False))
elif a.cmd == "text":
    print(",".join(map(str, [200000] + tk.encode(a.arg, add_special_tokens=False).ids)))
else:
    src = open(os.path.join(a.folder, "chat_template.jinja")).read()
    src = re.sub(r"\{%-?\s*(end)?generation\s*-?%\}", "", src)  # HF's generation tags: not needed for rendering
    cfg = json.load(open(os.path.join(a.folder, "tokenizer_config.json")))
    bos = cfg.get("bos_token")
    bos = bos["content"] if isinstance(bos, dict) else bos
    env = Environment(extensions=["jinja2.ext.loopcontrols"])
    env.globals["raise_exception"] = lambda m: (_ for _ in ()).throw(ValueError(m))
    env.globals["strftime_now"] = lambda f: date.today().strftime(f)
    msgs = ([{"role": "system", "content": a.system}] if a.system else []) + [{"role": "user", "content": a.arg}]
    kw = {"reasoning_effort": a.effort} if a.effort else {}
    text = env.from_string(src).render(messages=msgs, add_generation_prompt=True, bos_token=bos, **kw)
    if os.environ.get("SHOW"):
        print(text)
    print(",".join(map(str, tk.encode(text, add_special_tokens=False).ids)))
