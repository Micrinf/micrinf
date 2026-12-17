#!/bin/bash
# What a change must pass on the Mac before a pull request.
#
#   tools/check.sh                      fmt, clippy (as in CI), the Linux check of the CUDA crate, all tests; with
#                                       MICRINF_TEST_MODEL=<model folder> also the engine's model tests (and with
#                                       MICRINF_TEST_DATA=<folder> the tests of the reference files)
#   tools/check.sh --kernels-equal REV  only: is the Metal source handed to the compiler, kernel by kernel, the same
#                                       as at git revision REV? (a change that only moves code must say yes)
#                                       It compares the kernel texts, each instantiated with stand-in template
#                                       values; it does not prove that the engine asks for the same template values,
#                                       grids and arguments (the model tests cover that).
#
# Every step runs even if an earlier one failed; the summary at the end lists them all and the exit status is not
# zero when any failed. The kernel tests need an Apple M5 or later GPU (they skip themselves on other Macs).
set -u
cd "$(dirname "$0")/.." || exit 2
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
    (cd "$tree" && MICRINF_KERNEL_SOURCES=$dir cargo test --release -p micrinf-engine-metal --test kernel_sources) \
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
    [ $# -eq 2 ] || { echo "usage: tools/check.sh --kernels-equal <git revision>"; exit 2; }
    kernels_equal "$2"
    exit $?
fi
[ $# -eq 0 ] || { echo "usage: tools/check.sh [--kernels-equal <git revision>]"; exit 2; }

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
step "CUDA kernels: syntax" tools/check-cuda-syntax.sh
# MICRINF_TEST_MODEL and MICRINF_TEST_DATA, when set, make the tests that need them run here too
step "tests" cargo test --release --no-fail-fast --workspace --exclude micrinf-engine-cuda
names+=("model tests")
if [ -n "${MICRINF_TEST_MODEL:-}" ]; then
    results+=("in tests")
    counts+=("MICRINF_TEST_MODEL is set")
else
    results+=("not run")
    counts+=("MICRINF_TEST_MODEL is not set")
fi
times+=("")

# ------------------------------------------------------------------------------------------------ summary
echo
echo "== check summary: $(git rev-parse --short=12 HEAD)$(git diff --quiet HEAD 2>/dev/null || echo ' + uncommitted changes')"
for i in "${!names[@]}"; do
    printf '  %-34s %-8s %-6s %s\n' "${names[$i]}" "${results[$i]}" "${times[$i]}" "${counts[$i]}"
done
if [ $failed -eq 0 ]; then echo "all checks passed"; else echo "FAILED: see above"; fi
exit $failed
