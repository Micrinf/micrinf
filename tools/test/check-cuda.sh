#!/bin/bash
# What a change to the CUDA engine must pass on a Linux machine with an NVIDIA GPU.
#
#   tools/test/check-cuda.sh [--offload]
#
# Builds with nvcc, runs the unit tests and the kernel tests; with MICRINF_TEST_MODEL=<model folder> also the engine
# tests on the real model (one at a time), with MICRINF_TEST_MUSE_MODEL=<Muse Glimmer folder> Muse Glimmer's (muse::). --offload adds the Offload test (it needs a GPU that runs the Offload
# strategy, e.g. an RTX 3080). The reference-vector tests read their files from MICRINF_TEST_DATA when it is set (the
# folders are named in crates/engine/cuda/tests/common/mod.rs). The last lines are one short block to copy into a
# message; the exit status is not zero when anything failed.
set -u
cd "$(dirname "$0")/../.." || exit 2
offload=0
case "${1:-}" in
    "") ;;
    --offload) offload=1 ;;
    *) echo "usage: tools/test/check-cuda.sh [--offload]"; exit 2 ;;
esac
command -v cargo >/dev/null || { echo "cargo not found"; exit 2; }
command -v nvidia-smi >/dev/null || { echo "no NVIDIA GPU found (nvidia-smi is missing)"; exit 2; }
nvcc=${NVCC:-$(command -v nvcc || echo "${CUDA_HOME:-/usr/local/cuda}/bin/nvcc")}
[ -x "$nvcc" ] || { echo "nvcc not found: set NVCC or CUDA_HOME"; exit 2; }

work=$(mktemp -d "${TMPDIR:-/tmp}/micrinf-check.XXXXXX") || exit 2
trap 'rm -rf "$work"' EXIT
trap 'exit 130' INT TERM

gpu=$(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | head -n 1 |
    awk -F', ' '{print $1 ", " $2 ", driver " $3}')
cuda=$("$nvcc" --version | sed -n 's/.*release \([0-9.]*\).*/\1/p')
commit=$(git rev-parse --short=12 HEAD)
git diff --quiet HEAD 2>/dev/null || commit="$commit + uncommitted changes"

names=() lines=()
failed=0
group() { # name command...: runs it, notes passed / failed / skipped
    local name=$1 log=$work/${#names[@]}.log rc passed bad skipped
    shift
    printf '%-8s ' "$name"
    "$@" >"$log" 2>&1
    rc=$?
    passed=$(awk '/^test result:/ {n += $4} END {print n + 0}' "$log")
    bad=$(awk '/^test result:/ {n += $6} END {print n + 0}' "$log")
    # a test that cannot run says "skipped" and returns
    skipped=$(grep -c 'skipped' "$log")
    # a test of what only the Resident strategy does says "not applicable" on an Offload GPU
    na=$(grep -c 'not applicable' "$log")
    # the strategy the engine ran with (its "plan:" line)
    local strategy
    strategy=$(grep -ohE 'plan: (Resident|Offload)' "$log" | sort -u | sed 's/plan: //' | paste -sd/ -)
    names+=("$name")
    local counts="$passed passed, $bad failed, $na not applicable (Resident only), $skipped skipped"
    [ -n "$strategy" ] && counts="$counts; strategy $strategy"
    grep -q '^test result:' "$log" || counts=
    if [ $rc -eq 0 ]; then
        lines+=("ok      $counts")
        echo ok
    else
        lines+=("FAILED  $counts")
        failed=1
        echo FAILED
        tail -n 40 "$log" | sed 's/^/    /'
    fi
}

build() {
    cargo build --release -p micrinf-engine-cuda --all-targets &&
        cargo build --release -p micrinf -p micrinf-server --bins
}
cuda_tests() { cargo test --release -p micrinf-engine-cuda "$@"; }

group build build
# the model variable is taken away: only the model group loads the model
group unit env -u MICRINF_TEST_MODEL -u MICRINF_TEST_MUSE_MODEL cargo test --release -p micrinf-engine-cuda --lib --bins
group kernels env -u MICRINF_TEST_MODEL -u MICRINF_TEST_MUSE_MODEL cargo test --release -p micrinf-engine-cuda --test kernels -- \
    --nocapture --test-threads=1
if [ -n "${MICRINF_TEST_MUSE_MODEL:-}" ]; then
    group muse env -u MICRINF_TEST_MODEL cargo test --release -p micrinf-engine-cuda --test model -- muse:: --nocapture \
        --test-threads=1
else
    names+=(muse)
    lines+=("not run (MICRINF_TEST_MUSE_MODEL is not set)")
fi
if [ -n "${MICRINF_TEST_MODEL:-}" ]; then
    group model env -u MICRINF_TEST_MUSE_MODEL cargo test --release -p micrinf-engine-cuda --test model \
        --test model_draft_rows -- --nocapture --test-threads=1 --skip offload::
    [ $offload -eq 1 ] && MICRINF_OFFLOAD_CPU_EXPERTS=0 group offload cuda_tests --test model -- offload:: \
        --nocapture --test-threads=1
else
    names+=(model)
    lines+=("not run (MICRINF_TEST_MODEL is not set)")
fi

echo
echo "== micrinf CUDA check"
echo "commit  $commit"
echo "GPU     $gpu"
echo "CUDA    nvcc $cuda"
[ -n "${MICRINF_TEST_MODEL:-}" ] && echo "model   $(basename "$MICRINF_TEST_MODEL")"
[ -n "${MICRINF_TEST_MUSE_MODEL:-}" ] && echo "muse    $(basename "$MICRINF_TEST_MUSE_MODEL")"
for i in "${!names[@]}"; do printf '%-8s%s\n' "${names[$i]}" "${lines[$i]}"; done
if [ $failed -eq 0 ]; then echo "result  PASSED"; else echo "result  FAILED"; fi
exit $failed
