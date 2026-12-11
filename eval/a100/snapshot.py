"""Write eval/a100/results.json and README.md in the a100-eval worktree from the partial (cache) and final results."""
import datetime, glob, json, os, re, subprocess

EV = "/content/eval"
OUT = "/content/micrinf-eval/eval/a100"
REF = {"aime25": 95.33, "gpqa_diamond": 88.72, "lcb_v6": 70.86}  # ISTA card, BF16
ISTA_IQ3XXS = {"aime25": 95.00, "gpqa_diamond": 87.54, "lcb_v6": 71.24}
TASKS = {"aime25": ("aime25@n=10|0", 30, 10), "gpqa_diamond": ("gpqa:diamond@n=3|0", 198, 3)}


def partial(spec):
    tmp = f"/tmp/claude-0/s/150434097313/scratchpad/partial_{re.sub(r'[^a-z0-9]', '_', spec)}"
    r = subprocess.run(f". {EV}/le/bin/activate && python {EV}/partial.py '{spec}' {tmp}", shell=True, cwd=EV,
                       capture_output=True, text=True, executable="/bin/bash")
    for line in r.stdout.splitlines()[::-1]:
        if line.startswith("PARTIAL "):
            return json.loads(line[8:])
    return {"error": (r.stdout + r.stderr)[-500:]}


def final_lighteval(name):
    key = {"aime25": "aime25", "gpqa_diamond": "gpqa:diamond"}[name]
    for f in sorted(glob.glob(f"{EV}/results/full/results/**/*.json", recursive=True), key=os.path.getmtime)[::-1]:
        j = json.load(open(f))
        for t, m in j.get("results", {}).items():
            if t.startswith(key) and t != "all":
                return {"file": os.path.basename(f), "metrics": m}
    return None


def final_lcb():
    fs = sorted(glob.glob(f"{EV}/LiveCodeBench/output/**/*_eval.json", recursive=True), key=os.path.getmtime)
    if not fs:
        return None
    j = json.load(open(fs[-1]))
    return {"file": os.path.basename(fs[-1]), "pass@1": (j[0] if isinstance(j, list) else j).get("pass@1")}


res = {"updated_utc": datetime.datetime.utcnow().strftime("%Y-%m-%d %H:%M"), "benchmarks": {}}
for name, (spec, ndocs, n) in TASKS.items():
    fin = final_lighteval(name)
    b = {"final": fin}
    if fin is None:
        b["partial"] = partial(spec)
    res["benchmarks"][name] = b
res["benchmarks"]["lcb_v6"] = {"final": final_lcb()}
# server progress: finished requests
log = open(f"{EV}/server.log").read()
res["server_requests_finished"] = len(re.findall(r"engine: req#\d+ .* end=", log))
json.dump(res, open(f"{OUT}/results.json", "w"), indent=2)


def score(name, b):
    if b.get("final"):
        m = b["final"].get("metrics") or {}
        v = b["final"].get("pass@1") if name == "lcb_v6" else next(iter(m.values()), None)
        return (f"{100 * v:.2f}" if isinstance(v, float) and v <= 1 else str(v)), "final"
    p = b.get("partial") or {}
    if p.get("mean_over_done") is not None:
        return f"{100 * p['mean_over_done']:.2f}", f"partial: {p['docs_done']}/{p['docs_total']} problems ({p['samples_done']} answers)" + (f"; {p['docs_redone_by_lighteval']} more being redone (first answer cut at 128K)" if p.get('docs_redone_by_lighteval') else "")
    return "–", "running"


rows = []
for name in ["aime25", "gpqa_diamond", "lcb_v6"]:
    s, st = score(name, res["benchmarks"][name])
    rows.append(f"| {name} | {s} | {st} | {ISTA_IQ3XXS[name]} | {REF[name]} |")
md = f"""# Qwen4-35B-A3B Trellis 3.8bit (Micrinf) on an A100 40 GB

Updated {res['updated_utc']} UTC. Partial numbers are means over the problems finished so far (every repetition of a
problem finishes together), not comparable until final.

| Benchmark | Micrinf 3.8bit | Status | ISTA GSQ-RCO IQ3_XXS | BF16 (ISTA card) |
|---|---|---|---|---|
{chr(10).join(rows)}

## Settings

- Harness as in https://github.com/IST-DASLab/GSQ-RCO-eval: LightEval 0.13.0 `aime25@n=10|0`, `gpqa:diamond@n=3|0`;
  LiveCodeBench runner `--release_version v6 --n 3`; max 128,000 new tokens; pass@1 / avg@n.
- Server: `micrinf-server --max-concurrency 8 --max-context 131072 --force-effort xhigh --force-sampling --no-system-hint --script-penalty 0`
  (branch a100-sm80). Sampling = the server's thinking defaults: temperature 0.6, top_p 0.95, top_k 20, presence 0;
  DRY repetition penalty and loop stop on (server defaults). MTP on.
- **Differs from ISTA:** they sample with temperature 1.0, top_p 1.0, top_k off, no penalties.
- `nproxy.py` splits `n > 1` requests into n single requests (the server serves n = 1). `partial.py` scores from the
  LiteLLM cache while a run is going.
- LightEval fixes for current packages: litellm < 1.79 (disk cache), `list_models(search=...)`, xxhash on bytes.
"""
open(f"{OUT}/README.md", "w").write(md)
print(json.dumps(res)[:800])
