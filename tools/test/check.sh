#!/bin/bash
# What a change must pass on the Mac before a pull request.
#
#   tools/test/check.sh                  every pull request: fmt, clippy (as in CI, and for Linux), the syntax of the CUDA
#                                        kernels, all tests that need no model
#   tools/test/check.sh --engine MODEL   the engine or a kernel changed: also the main model tests and the answers of
#                                        the model folder MODEL. A Muse Glimmer folder (config.json with model_type
#                                        muse_glimmer) runs the Muse model tests instead (tests/muse: pass sizes, trees,
#                                        the Neural Engine, the products, checkpoints, the repetition guard with the draft,
#                                        the first-start measurement); it has no stored answers. They take
#                                        MICRINF_TEST_MUSE_MODEL=MODEL from here, and MICRINF_TEST_DATA=<folder of reference
#                                        files: <id>.ids, .topi.i32, .topv.f32, .v2.lp.f32> for the logits against the BF16
#                                        reference; without it that test says "skipped: MICRINF_TEST_DATA is not set".
#   tools/test/check.sh --release MODEL  before a release: also all model tests and the answers of each speculation
#                                        (MICRINF_TEST_DATA=<folder>: the tests of the reference files too)
#   tools/test/check.sh --kernels-equal REV  only: is the Metal source handed to the compiler, kernel by kernel, the same
#                                       as at git revision REV? (a change that only moves code must say yes)
#                                       It compares the kernel texts, each instantiated with stand-in template
#                                       values; it does not prove that the engine asks for the same template values,
#                                       grids and arguments (the model tests cover that).
#
# Every step runs even if an earlier one failed; the summary at the end lists them all and the exit status is not
# zero when any failed. The kernel tests need an Apple M5 or later GPU (they skip themselves on other Macs).
set -u
cd "$(dirname "$0")/../.." || exit 2
root=$PWD
work=$(mktemp -d "${TMPDIR:-/tmp}/micrinf-check.XXXXXX") || exit 2
rev_tree=
cleanup() {
    [ -n "$rev_tree" ] && git -C "$root" worktree remove --force "$rev_tree" >/dev/null 2>&1
    rm -rf "$work"
}
trap cleanup EXIT
trap 'exit 130' INT TERM

sha256() { if command -v shasum >/dev/null 2>&1; then shasum -a 256 "$@"; else sha256sum "$@"; fi; }

# ------------------------------------------------------------------------------------------------ kernel sources
kernel_hashes() { # tree out-file: one line per kernel: hash, name
    local tree=$1 out=$2 dir=$work/src-$(basename "$1")
    rm -rf "$dir"
    # (a build folder of its own for the other revision: in a shared one cargo mixes the libraries of both trees)
    local target=${CARGO_TARGET_DIR:-$root/target}
    [ "$tree" = "$root" ] || target=$work/target
    (cd "$tree" && MICRINF_KERNEL_SOURCES=$dir CARGO_TARGET_DIR=$target \
        cargo test --release -p micrinf-engine-metal --test kernel_sources) \
        >"$out.log" 2>&1 || { tail -n 30 "$out.log"; return 1; }
    (cd "$dir" && sha256 ./*.metal | sed 's| \./| |' | sort -k2) >"$out"
}

kernels_equal() {
    local rev=$1 sha
    sha=$(git rev-parse --verify "$rev^{commit}" 2>/dev/null) || { echo "unknown revision: $rev"; return 2; }
    rev_tree=$work/rev
    git worktree add --detach "$rev_tree" "$sha" >/dev/null 2>&1 || { echo "cannot check out $rev"; return 2; }
    # a revision from before the dump test existed is compared with the dump test of this tree
    local dump=crates/engine/metal/tests/kernel_sources.rs
    [ -f "$rev_tree/$dump" ] || cp "$dump" "$rev_tree/$dump"
    echo "kernel sources of this tree and of ${sha:0:12}"
    kernel_hashes "$root" "$work/new.txt" || return 2
    kernel_hashes "$rev_tree" "$work/old.txt" || return 2
    local n
    n=$(wc -l <"$work/new.txt" | tr -d ' ')
    if diff "$work/old.txt" "$work/new.txt" >"$work/kernels.diff"; then
        echo "kernels equal: $n kernel sources, identical hashes"
        return 0
    fi
    echo "kernels differ ($n kernel sources in this tree):"
    awk '{print $2}' "$work/old.txt" | sort >"$work/old.names"
    awk '{print $2}' "$work/new.txt" | sort >"$work/new.names"
    comm -13 "$work/old.names" "$work/new.names" | sed 's/^/  new      /'
    comm -23 "$work/old.names" "$work/new.names" | sed 's/^/  removed  /'
    join -j 2 "$work/old.txt" "$work/new.txt" | awk '$2 != $3 {print "  changed  " $1}'
    return 1
}

if [ "${1:-}" = "--kernels-equal" ]; then
    [ $# -eq 2 ] || { echo "usage: tools/test/check.sh --kernels-equal <git revision>"; exit 2; }
    kernels_equal "$2"
    exit $?
fi
usage="usage: tools/test/check.sh [--engine <model folder> | --release <model folder> | --kernels-equal <git revision>]"
level=
model=
family=qwen4
case "${1:-}" in
    "") [ $# -eq 0 ] || { echo "$usage"; exit 2; } ;;
    --engine | --release)
        level=${1#--}
        [ $# -eq 2 ] || { echo "$usage"; exit 2; }
        if [ -f "$2/config.json" ] && grep -q '"muse_glimmer"' "$2/config.json"; then
            family=muse
        elif [ -f "$2/cpp-meta.txt" ]; then
            family=qwen4
        else
            echo "$usage"; echo "no model in ${2:-(no folder)}"; exit 2
        fi
        model=$(cd "$2" && pwd)
        ;;
    *) echo "$usage"; exit 2 ;;
esac

# ------------------------------------------------------------------------------------------------ the checks
names=() results=() times=() counts=()
failed=0
step() { # name command...
    local name=$1 log=$work/step-${#names[@]}.log t0=$SECONDS rc
    shift
    printf '%-34s ' "$name"
    "$@" >"$log" 2>&1
    rc=$?
    local passed failed_t ignored
    passed=$(awk '/^test result:/ {n += $4} END {print n + 0}' "$log")
    failed_t=$(awk '/^test result:/ {n += $6} END {print n + 0}' "$log")
    ignored=$(awk '/^test result:/ {n += $8} END {print n + 0}' "$log")
    names+=("$name")
    times+=("$((SECONDS - t0))s")
    if grep -q '^test result:' "$log"; then counts+=("$passed passed, $failed_t failed, $ignored ignored"); else counts+=(""); fi
    if [ $rc -eq 0 ]; then
        results+=(ok)
        echo "ok ($((SECONDS - t0))s)"
    else
        results+=(FAILED)
        failed=1
        echo "FAILED ($((SECONDS - t0))s)"
        grep -aE -A8 "^test .*FAILED|panicked at" "$log" | head -n 80 | sed 's/^/    /' # (which test, and why)
        tail -n 40 "$log" | sed 's/^/    /'
    fi
}

# What CI lints on Linux is linted here for that target, with stand-ins for the C++ compiler and the archiver: they
# only leave an empty file where an object is asked for (nothing is linked), clang answers everything else. The server
# and the CLI need the OpenSSL headers (OPENSSL_DIR, or Homebrew's openssl@3); without them only the CUDA crate is
# checked.
standins=$work/standins
mkdir -p "$standins"
cat >"$standins/cxx" <<'EOF'
#!/bin/bash
for a in "$@"; do [ "$a" = -c ] && object=1; done
[ -n "$object" ] || exec clang --target=x86_64-unknown-linux-gnu "$@"
o=; while [ $# -gt 0 ]; do [ "$1" = -o ] && { shift; o=$1; }; shift; done; [ -n "$o" ] && : > "$o"; exit 0
EOF
cat >"$standins/ar" <<'EOF'
#!/bin/bash
for a in "$@"; do case "$a" in *.a) : > "$a";; esac; done; exit 0
EOF
chmod +x "$standins/cxx" "$standins/ar"
linux_target=x86_64-unknown-linux-gnu
lint_for_linux() { # cargo subcommand, then the arguments after --
    if ! rustup target list --installed 2>/dev/null | grep -qx "$linux_target"; then
        echo "the Rust target $linux_target is missing: rustup target add $linux_target"
        return 1
    fi
    local packages=(-p micrinf-engine-cuda) openssl=${OPENSSL_DIR:-$(brew --prefix openssl@3 2>/dev/null)}
    if [ -f "$openssl/include/openssl/opensslv.h" ]; then
        packages+=(-p micrinf-models -p micrinf-server -p micrinf)
    else
        echo "no OpenSSL headers (brew install openssl@3): the server and the CLI are not checked for Linux"
    fi
    MICRINF_CUDA_SKIP=1 X86_64_UNKNOWN_LINUX_GNU_OPENSSL_DIR="$openssl" \
        CC_x86_64_unknown_linux_gnu="$standins/cxx" CXX_x86_64_unknown_linux_gnu="$standins/cxx" \
        AR_x86_64_unknown_linux_gnu="$standins/ar" \
        cargo "$1" --target $linux_target "${packages[@]}" --all-targets "${@:2}"
}

step "format" cargo fmt --all --check
step "clippy" cargo clippy --workspace --exclude micrinf-engine-cuda --all-targets -- -D warnings
step "clippy for Linux" lint_for_linux clippy -- -D warnings
step "CUDA kernels: syntax" tools/test/check-cuda-syntax.sh
# the model variable is taken away: only the model steps load the model
step "tests" env -u MICRINF_TEST_MODEL -u MICRINF_TEST_MUSE_MODEL cargo test --release --no-fail-fast --workspace --exclude micrinf-engine-cuda
# one step at a time: each loads the model
model_tests() { MICRINF_TEST_MODEL=$model cargo test --release -p micrinf-engine-metal "$@"; }
# (cargo is content when a name matches no test: after a rename the step must not pass with fewer)
main_tests() {
    local out=$work/main-tests.log
    model_tests --test model -- --test-threads=1 "${main_model_tests[@]}" 2>&1 | tee "$out"
    [ "${PIPESTATUS[0]}" -eq 0 ] || return 1
    local name missing=0
    for name in "${main_model_tests[@]}"; do
        grep -q "^test .*$name " "$out" || { echo "no test named $name"; missing=1; }
    done
    return $missing
}
# multi-row kernels, merged passes, KV pages, and the whole engine with the draft
main_model_tests=(block_verify_commits_like_decode_steps merged_passes_match_decode_steps
    swapped_out_sequence_continues_exactly trellis_model_end_to_end trellis_speculation_greedy_exact)
# Muse Glimmer: its model tests, one at a time (each loads the model); no stored answers
muse_tests() {
    local out=$work/muse-tests.log
    MICRINF_TEST_MUSE_MODEL=$model cargo test --release -p micrinf-engine-metal --test muse -- --test-threads=1 --nocapture 2>&1 | tee "$out"
    [ "${PIPESTATUS[0]}" -eq 0 ] || return 1
    # (a test that skipped itself passed without running: say so)
    grep -a "skipped:" "$out" | sort -u
    grep -aq '^test model::' "$out" || { echo "no Muse model test ran"; return 1; }
}
[ "$family" = muse ] && level=muse
case "$level" in
    muse)
        step "Muse model tests" muse_tests
        ;;
    engine)
        step "main model tests" main_tests
        step "answers" tools/test/answers.py "$model"
        ;;
    release)
        step "model tests" model_tests --no-fail-fast --test formats --test kernels --test model -- --test-threads=1
        for speculate in dflash2 mtp off; do
            step "answers, $speculate" tools/test/answers.py "$model" --speculate $speculate --alone
        done
        ;;
    *)
        names+=("model tests and answers") results+=("not run") times+=("") counts+=("--engine or --release <model folder>")
        ;;
esac

# ------------------------------------------------------------------------------------------------ summary
echo
echo "== check summary: $(git rev-parse --short=12 HEAD)$(git diff --quiet HEAD 2>/dev/null || echo ' + uncommitted changes')"
for i in "${!names[@]}"; do
    printf '  %-34s %-8s %-6s %s\n' "${names[$i]}" "${results[$i]}" "${times[$i]}" "${counts[$i]}"
done
if [ $failed -eq 0 ]; then echo "all checks passed"; else echo "FAILED: see above"; fi
exit $failed
