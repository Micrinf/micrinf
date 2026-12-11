#!/bin/bash
# every 30 min: snapshot partial/final results into the a100-eval worktree, commit and push when changed; stop when all final
cd /content/micrinf-eval
while true; do
  python3 /content/eval/snapshot.py > /content/eval/snapshot.log 2>&1
  git add eval/a100
  if ! git diff --cached --quiet; then
    git commit -q -m "eval: A100 results snapshot $(date -u +%Y-%m-%dT%H:%MZ)

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_013vNpAF9Zyhhey5SKuVA5mM"
    git push -q -u origin a100-eval 2>&1 | tail -2
    echo "pushed $(date -u +%H:%M) $(git log --oneline -1)"
  fi
  python3 -c "import json,sys; b=json.load(open('eval/a100/results.json'))['benchmarks']; sys.exit(0 if all(v.get('final') for v in b.values()) else 1)" && { echo "all final"; break; }
  sleep 1800
done
