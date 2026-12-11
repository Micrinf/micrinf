"""Score a LightEval task from the LiteLLM disk cache only (no requests): finished documents are scored, unfinished ones
get the placeholder answer MISSING and are dropped afterwards.
usage: partial.py <task spec> <output dir> [lighteval args...]   -> prints done/total and the mean over finished docs"""
import glob, json, os, sys

import litellm
from litellm import Choices, Message, ModelResponse

orig = litellm.completion
stats = {"hit": 0, "miss": 0}


def cached_only(**kw):
    hit = litellm.cache.get_cache(**kw) if litellm.cache is not None else None
    if hit is not None:
        stats["hit"] += 1
        from litellm.litellm_core_utils.llm_response_utils.convert_dict_to_response import convert_to_model_response_object
        if isinstance(hit, str):
            hit = json.loads(hit)
        return convert_to_model_response_object(response_object=hit, model_response_object=ModelResponse())  # never the network
    stats["miss"] += 1
    n = kw.get("n") or 1
    return ModelResponse(choices=[Choices(index=i, finish_reason="stop", message=Message(content="MISSING")) for i in range(n)])


litellm.completion = cached_only
import lighteval.models.endpoints.litellm_model as lm  # noqa: E402

lm.litellm.completion = cached_only

task, out = sys.argv[1], sys.argv[2]
sys.argv = ["lighteval", "endpoint", "litellm", "/content/eval/micrinf_litellm.yaml", task, "--output-dir", out, "--save-details", *sys.argv[3:]]
from lighteval.__main__ import app  # noqa: E402

try:
    app()
except SystemExit:
    pass

import pandas as pd  # noqa: E402

f = sorted(glob.glob(f"{out}/details/**/*.parquet", recursive=True), key=os.path.getmtime)[-1]
d = pd.read_parquet(f)
done = d[[not all(t == "MISSING" for t in r["text"]) for r in d["model_response"]]]
# a first answer with no final text (cut at max tokens) makes LightEval redo the document without the cache: the redo is
# not in the cache, so those documents are left out here and counted apart
retry = done[[r["text"][0] == "" for r in done["model_response"]]]
done = done[[r["text"][0] != "" for r in done["model_response"]]]
key = list(d["metric"].iloc[0].keys())[0]
vals = [r[key] for r in done["metric"]]
res = {"task": task, "metric": key, "docs_done": len(done), "docs_total": len(d), "samples_done": sum(len(r["text"]) for r in done["model_response"]),
       "mean_over_done": (sum(vals) / len(vals)) if vals else None, "docs_redone_by_lighteval": len(retry), "cache_hits": stats["hit"], "cache_misses": stats["miss"]}
print("PARTIAL", json.dumps(res))
