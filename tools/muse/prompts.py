#!/usr/bin/env python3
"""prompts.py <muse folder> <out dir> <long text file>: writes the six draft-length test prompts as comma separated token ids
(<out dir>/<name>.ids): the chat template with reasoning effort low, a tool list for the tool request, about 2K tokens of
the text file for the summary. Needs `tokenizers` and `jinja2`."""
import json, os, re, sys
from datetime import date
from jinja2 import Environment
from tokenizers import Tokenizer

folder, out, longfile = sys.argv[1:4]
tk = Tokenizer.from_file(os.path.join(folder, "tokenizer.json"))
src = re.sub(r"\{%-?\s*(end)?generation\s*-?%\}", "", open(os.path.join(folder, "chat_template.jinja")).read())
bos = json.load(open(os.path.join(folder, "tokenizer_config.json"))).get("bos_token")
bos = bos["content"] if isinstance(bos, dict) else bos
env = Environment(extensions=["jinja2.ext.loopcontrols"])
env.globals["raise_exception"] = lambda m: (_ for _ in ()).throw(ValueError(m))
env.globals["strftime_now"] = lambda f: date.today().strftime(f)


def ids(user, tools=None):
    text = env.from_string(src).render(messages=[{"role": "user", "content": user}], tools=tools, add_generation_prompt=True,
                                       bos_token=bos, reasoning_effort="low")
    return tk.encode(text, add_special_tokens=False).ids


body = open(longfile).read()
cut = tk.decode(tk.encode(body, add_special_tokens=False).ids[:2000])
weather = [{"type": "function", "function": {"name": "get_weather", "description": "Current weather of a city",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}},
                           "required": ["city"]}}}]
P = {
    "korean": ("요즘 잠이 잘 안 오는데, 숙면에 도움이 되는 생활 습관을 알려줘.", None),
    "english": ("Explain how a hash table handles collisions, and compare chaining with open addressing.", None),
    "code": ("Write a Python function that merges overlapping intervals, with a short explanation and a few tests.", None),
    "math": ("A train leaves a station at 9:00 at 80 km/h; a second train leaves the same station at 10:00 at 110 km/h on the same track. "
             "When does the second catch up, and how far from the station? Show the reasoning.", None),
    "long": ("Summarize the following document in five bullet points.\n\n" + cut, None),
    "tool": ("What is the weather in Seoul and in Tokyo right now? Use celsius.", weather),
}
os.makedirs(out, exist_ok=True)
for k, (u, t) in P.items():
    v = ids(u, t)
    open(os.path.join(out, k + ".ids"), "w").write(",".join(map(str, v)))
    print(k, len(v))
