#!/bin/sh
# Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
#
# Installs Micrinf for Linux with an NVIDIA GPU (Jetson Thor, RTX 30xx or later), without root:
#
#   curl -fsSL https://raw.githubusercontent.com/Micrinf/micrinf/main/install.sh | sh
#   curl -fsSL https://raw.githubusercontent.com/Micrinf/micrinf/main/install.sh | sh -s -- --docker
#
# Checks the machine (architecture, glibc, NVIDIA driver, GPU, AVX2, RAM), puts `micrinf` and `micrinf-server` from
# the GitHub release into $MICRINF_HOME/bin (default ~/.micrinf/bin), adds that to PATH in ~/.bashrc / ~/.zshrc /
# ~/.profile, and makes sure the engine finds cuBLAS: the system's (CUDA toolkit, JetPack, pip) or, when there is
# none, NVIDIA's cuBLAS wheel from PyPI unpacked into $MICRINF_HOME/lib (about 0.5 GB), then downloads the model
# (about 43 GB, resumable). Running it again only does what is missing (a new session with the same MICRINF_HOME:
# just the PATH). Then: micrinf
#
# Options:
#   --from <file>       install from a release tarball (micrinf-<version>-linux-<arch>-cuda.tar.gz) on disk
#   --force             reinstall the binaries even when this version is installed
#   --no-modify-path    do not touch the shell start-up files
#   --no-download       do not download the model (later: micrinf download)
#   --docker            run the server in Docker instead (docker/compose.yaml into $MICRINF_HOME/docker, the Jetson
#                       Thor or RTX profile, the same model directory); `micrinf` starts and stops the container
#
# Environment: MICRINF_HOME (default ~/.micrinf: bin/, lib/, models/, claude-code.json, the server's state),
# MICRINF_MODELS_DIR (models elsewhere, e.g. a larger disk; default $MICRINF_HOME/models), MICRINF_VERSION (default:
# the latest GitHub release), MICRINF_SKIP_CHECKS=1 (install even when a check fails), MICRINF_NO_CUBLAS=1 (do not fetch cuBLAS),
# MICRINF_IMAGE / MICRINF_COMPOSE_FILE (--docker: another image, a local compose.yaml).
set -eu

VERSION="${MICRINF_VERSION:-}"
HOME_DIR="${MICRINF_HOME:-$HOME/.micrinf}"
BIN_DIR="$HOME_DIR/bin"
REPO="Micrinf/micrinf"
MIN_GLIBC="2.35"

say() { printf '%s\n' "$*"; }
warn() { printf 'warning: %s\n' "$*" >&2; }
die() { printf 'error: %s\n' "$*" >&2; exit 1; }
fail=0
bad() { printf 'error: %s\n' "$*" >&2; fail=1; }
have() { command -v "$1" >/dev/null 2>&1; }
fetch() { # url file
    if have curl; then curl -fL --retry 3 --progress-bar -o "$2" "$1"; elif have wget; then wget -q -O "$2" "$1"; else
        die "curl or wget is needed"; fi
}
fetch_stdout() {
    if have curl; then curl -fsSL --retry 3 "$1"; else wget -q -O - "$1"; fi
}
ver_ge() { # a >= b (dotted numbers)
    [ "$(printf '%s\n%s\n' "$2" "$1" | sort -t. -k1,1n -k2,2n -k3,3n | head -n1)" = "$2" ]
}

docker_mode=0 from="" force=0 modify_path=1 download=1
while [ $# -gt 0 ]; do
    case "$1" in
        --docker) docker_mode=1 ;;
        --from) [ $# -ge 2 ] || die "--from needs a tarball"; from="$2"; shift ;;
        --from=*) from="${1#--from=}" ;;
        --force) force=1 ;;
        --no-modify-path) modify_path=0 ;;
        --no-download) download=0 ;;
        -h | --help) sed -n '2,29p' "$0" 2>/dev/null || say "see the comments at the top of install.sh"; exit 0 ;;
        *) die "unknown option $1 (--from <file>, --force, --no-modify-path, --no-download, --docker)" ;;
    esac
    shift
done
if [ -n "$from" ]; then
    [ -f "$from" ] || die "no such file: $from"
    from="$(cd "$(dirname "$from")" && pwd)/$(basename "$from")"
fi
# the version: MICRINF_VERSION, else the one in the --from tarball's name, else the latest GitHub release (the
# /releases/latest redirect: no API call, no rate limit)
latest_version() {
    if have curl; then
        curl -fsSLI --retry 3 -o /dev/null -w '%{url_effective}' "https://github.com/$REPO/releases/latest" 2>/dev/null
    elif have wget; then
        wget -q -S --max-redirect=5 -O /dev/null "https://github.com/$REPO/releases/latest" 2>&1 |
            sed -n 's/^ *[Ll]ocation: *//p' | tail -n1
    fi | sed -n 's#.*/tag/v\([0-9][0-9.]*\).*#\1#p' | tr -d '\r'
}
if [ -z "$VERSION" ] && [ -n "$from" ]; then
    VERSION="$(basename "$from" | sed -n 's/^micrinf-\([0-9][0-9.]*\)-linux-.*/\1/p')"
fi
[ -n "$VERSION" ] || VERSION="$(latest_version || true)"
[ -n "$VERSION" ] || die "could not find the latest release (set MICRINF_VERSION, e.g. MICRINF_VERSION=0.2.0)"

say "Micrinf $VERSION for Linux / NVIDIA"

# ---- machine checks
case "$(uname -s)" in Linux) ;; *) die "this installer is for Linux (macOS: see README.md)" ;; esac
case "$(uname -m)" in
    x86_64 | amd64) arch=x86_64 ;;
    aarch64 | arm64) arch=aarch64 ;;
    *) die "unsupported CPU architecture $(uname -m) (x86_64 or aarch64)" ;;
esac
# the release is built with CUDA 12.9 on x86_64 (any driver for CUDA 12 or later) and CUDA 13.2 on aarch64 (JetPack 7)
if [ "$arch" = x86_64 ]; then cuda_major=12 min_driver="525"; else cuda_major=13 min_driver="580"; fi
glibc="$(getconf GNU_LIBC_VERSION 2>/dev/null | awk '{print $2}')"
if [ -z "$glibc" ]; then
    bad "glibc not found (musl distributions such as Alpine are not supported; use the Docker image)"
elif ! ver_ge "$glibc" "$MIN_GLIBC"; then
    bad "glibc $glibc is older than $MIN_GLIBC (Ubuntu 22.04 / Debian 12 or later; or use the Docker image)"
fi
say "  CPU      $arch, glibc ${glibc:-?}"

driver="" cuda="" gpu="" sm=""
if have nvidia-smi; then
    q="$(nvidia-smi --query-gpu=name,driver_version,compute_cap --format=csv,noheader 2>/dev/null | head -n1 || true)"
    gpu="$(printf '%s' "$q" | cut -d, -f1 | sed 's/^ *//')"
    driver="$(printf '%s' "$q" | cut -d, -f2 | tr -d ' ')"
    sm="$(printf '%s' "$q" | cut -d, -f3 | tr -d ' ')"
    # "CUDA Version: 12.4" (older drivers) or "CUDA UMD Version: 13.5"
    cuda="$(nvidia-smi 2>/dev/null | sed -n 's/.*CUDA \(UMD \)\{0,1\}Version: *\([0-9.]*\).*/\2/p' | head -n1)"
fi
if [ -z "$driver" ] && [ -r /proc/driver/nvidia/version ]; then
    driver="$(sed -n 's/.*Kernel Module[^0-9]*\([0-9.]*\).*/\1/p' /proc/driver/nvidia/version | head -n1)"
fi
case "$sm" in [0-9]*) ;; *) sm="" ;; esac
if [ -z "$driver" ] && [ -z "$cuda" ]; then
    bad "no NVIDIA driver found (nvidia-smi); install the NVIDIA driver (JetPack 7 on Jetson Thor)"
else
    say "  GPU      ${gpu:-?} (compute capability ${sm:-?}), driver ${driver:-?} (CUDA ${cuda:-?})"
    if [ -n "$cuda" ] && [ "${cuda%%.*}" -lt "$cuda_major" ]; then
        bad "the driver supports CUDA $cuda; this build needs a driver for CUDA $cuda_major ($min_driver or later)"
    elif [ -z "$cuda" ] && [ -n "$driver" ] && [ "${driver%%.*}" -lt "$min_driver" ] 2>/dev/null; then
        bad "driver $driver is too old; this build needs $min_driver or later (CUDA $cuda_major)"
    fi
    if [ -n "$sm" ]; then
        if [ "${sm%%.*}" -lt 8 ] || [ "$sm" = "8.0" ]; then
            bad "GPU compute capability $sm is not supported (RTX 30xx / 8.6 or later, Jetson Thor)"
        fi
    fi
fi
mem_kb="$(awk '/^MemTotal:/ {print $2}' /proc/meminfo)"
mem_gb=$((mem_kb / 1000000))
say "  RAM      $mem_gb GB"
if [ "$arch" = x86_64 ]; then
    if ! grep -q -w avx2 /proc/cpuinfo; then
        warn "the CPU has no AVX2: the experts kept in RAM run on the GPU only (slower) and must all fit in RAM"
    fi
    if [ "$mem_gb" -lt 24 ]; then
        bad "$mem_gb GB of RAM: an RTX GPU needs at least 24 GB (32 GB recommended)"
    elif [ "$mem_gb" -lt 31 ]; then
        warn "$mem_gb GB of RAM: with less than 32 GB the least used experts are read from the disk (slower)"
    fi
fi
if [ "$fail" = 1 ]; then
    if [ "${MICRINF_SKIP_CHECKS:-0}" = 1 ]; then warn "continuing anyway (MICRINF_SKIP_CHECKS=1)"; else
        say "Not installed. MICRINF_SKIP_CHECKS=1 installs anyway; the Docker image is the alternative (docs/cuda.md)." >&2
        exit 1
    fi
fi

# ---- binaries (skipped when this version is installed)
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT INT TERM
installed="$("$BIN_DIR/micrinf" --version 2>/dev/null | awk '{print $2}' || true)"
if [ "$installed" = "$VERSION" ] && [ -x "$BIN_DIR/micrinf-server" ] && [ -z "$from" ] && [ "$force" = 0 ]; then
    say "micrinf $VERSION is installed in $BIN_DIR (--force reinstalls)"
else
    name="micrinf-$VERSION-linux-$arch-cuda"
    if [ -n "$from" ]; then
        say "Installing from $from"
        cp "$from" "$tmp/release.tar.gz"
    else
        say "Downloading $name.tar.gz"
        base="https://github.com/$REPO/releases/download/v$VERSION"
        fetch "$base/$name.tar.gz" "$tmp/release.tar.gz"
        if fetch_stdout "$base/$name.tar.gz.sha256" >"$tmp/sum" 2>/dev/null && have sha256sum; then
            [ "$(awk '{print $1}' "$tmp/sum")" = "$(sha256sum "$tmp/release.tar.gz" | awk '{print $1}')" ] ||
                die "checksum mismatch for $name.tar.gz"
        fi
    fi
    mkdir -p "$tmp/x"
    tar -xzf "$tmp/release.tar.gz" -C "$tmp/x"
    src="$(find "$tmp/x" -type f -name micrinf-server -path '*/bin/*' | head -n1)"
    [ -n "$src" ] || die "the tarball has no bin/micrinf-server"
    src="$(dirname "$src")"
    mkdir -p "$BIN_DIR"
    for b in micrinf micrinf-server; do
        install -m 755 "$src/$b" "$BIN_DIR/$b.new" && mv -f "$BIN_DIR/$b.new" "$BIN_DIR/$b"
    done
    if ! out="$("$BIN_DIR/micrinf" --version 2>&1)"; then
        case "$out" in
            *libssl* | *libcrypto*) die "micrinf does not start: OpenSSL 3 is missing (apt install libssl3): $out" ;;
            *) die "micrinf does not start: $out" ;;
        esac
    fi
    say "Installed $out into $BIN_DIR"
fi

# ---- cuBLAS (prefill GEMMs; without it prompts run one token at a time). The engine searches these places too.
find_cublas() {
    for v in 13 12; do
        [ "$v" -le "${cuda%%.*}" ] 2>/dev/null || [ -z "$cuda" ] || continue
        for d in "$HOME_DIR/lib" ${MICRINF_CUBLAS_DIR:-} ${CUDA_HOME:+"$CUDA_HOME/lib64"} /usr/local/cuda/lib64 \
            /usr/local/cuda/targets/*/lib ${VIRTUAL_ENV:+"$VIRTUAL_ENV"/lib/python3*/site-packages/nvidia/*/lib} \
            "$HOME"/.local/lib/python3*/site-packages/nvidia/*/lib /usr/local/lib/python3*/*-packages/nvidia/*/lib \
            /usr/lib/python3/dist-packages/nvidia/*/lib /usr/lib/x86_64-linux-gnu /usr/lib/aarch64-linux-gnu /usr/lib64; do
            [ -e "$d/libcublas.so.$v" ] && { printf '%s\n' "$d/libcublas.so.$v"; return 0; }
        done
        if have ldconfig; then
            p="$(ldconfig -p 2>/dev/null | awk -v n="libcublas.so.$v" '$1 == n {print $NF; exit}')"
            [ -n "$p" ] && { printf '%s\n' "$p"; return 0; }
        fi
    done
    return 1
}
if [ "$docker_mode" = 1 ]; then
    : # the image has its own cuBLAS
elif f="$(find_cublas)"; then
    say "cuBLAS: $f"
elif [ "${MICRINF_NO_CUBLAS:-0}" = 1 ]; then
    warn "cuBLAS not found and not fetched (MICRINF_NO_CUBLAS=1): prompts are processed slowly"
elif ! have curl && ! have wget; then
    warn "cuBLAS not found, and curl or wget is needed to fetch it: prompts are processed slowly"
elif ! have unzip && ! have python3; then
    warn "cuBLAS not found, and unzip or python3 is needed to unpack it: prompts are processed slowly"
else
    if [ "$cuda_major" = 12 ]; then pkg=nvidia-cublas-cu12 whl=nvidia_cublas_cu12; else pkg=nvidia-cublas whl=nvidia_cublas; fi
    say "cuBLAS not found: fetching NVIDIA's $pkg wheel (about 0.5 GB) into $HOME_DIR/lib"
    url="$(fetch_stdout "https://pypi.org/pypi/$pkg/json" | tr ',' '\n' |
        sed -n 's/.*"url": *"\([^"]*\.whl\)".*/\1/p' | grep -E "/${whl}-$cuda_major\.[^/]*manylinux[^/]*_$arch\.whl$" | head -n1 || true)"
    if [ -z "$url" ]; then
        warn "no $pkg wheel for $arch found on PyPI: install cuBLAS (CUDA $cuda_major) yourself (docs/cuda.md)"
    elif ! fetch "$url" "$tmp/cublas.whl"; then
        warn "the cuBLAS download failed: prompts are processed slowly until you run install.sh again"
    else
        mkdir -p "$tmp/whl" "$HOME_DIR/lib"
        if have unzip; then
            unzip -q -o "$tmp/cublas.whl" '*libcublas*.so*' -d "$tmp/whl"
        else
            python3 -I -c 'import sys, zipfile; z = zipfile.ZipFile(sys.argv[1]); [z.extract(n, sys.argv[2]) for n in z.namelist() if "libcublas" in n and ".so" in n]' \
                "$tmp/cublas.whl" "$tmp/whl"
        fi
        find "$tmp/whl" -name "libcublas*.so.$cuda_major" -exec cp -f {} "$HOME_DIR/lib/" \;
        if [ -e "$HOME_DIR/lib/libcublas.so.$cuda_major" ]; then
            say "cuBLAS: $HOME_DIR/lib/libcublas.so.$cuda_major"
        else
            warn "the cuBLAS wheel had no libcublas.so.$cuda_major: prompts are processed slowly"
        fi
    fi
fi

# ---- the mode (`micrinf status` shows it): native = the CLI runs micrinf-server; docker = the CLI starts and stops the
# container of $MICRINF_HOME/docker/compose.yaml. Running install.sh with or without --docker switches it.
models="${MICRINF_MODELS_DIR:-$HOME_DIR/models}"
if [ "$docker_mode" = 1 ]; then
    have docker || die "docker is not installed (or run install.sh without --docker)"
    docker compose version >/dev/null 2>&1 || die "the docker compose plugin is not installed"
    # aarch64: Jetson Thor (unified memory); x86_64: an RTX GPU
    if [ "$arch" = aarch64 ]; then profile=thor; else profile=rtx; fi
    if ! docker info 2>/dev/null | grep -qi 'runtimes:.*nvidia'; then
        warn "Docker has no nvidia runtime: install the NVIDIA Container Toolkit (nvidia-ctk runtime configure)"
    fi
    # the same host directories as a native install, owned by this user (Docker would create missing ones as root)
    dir="$HOME_DIR/docker"
    mkdir -p "$dir" "$models/Qwen4-35B-A3B-Trellis-3.8bit-Cuda"
    if [ -n "${MICRINF_COMPOSE_FILE:-}" ]; then
        cp "$MICRINF_COMPOSE_FILE" "$dir/compose.yaml"
    else
        fetch_stdout "https://raw.githubusercontent.com/$REPO/v$VERSION/docker/compose.yaml" >"$dir/compose.yaml" ||
            fetch_stdout "https://raw.githubusercontent.com/$REPO/main/docker/compose.yaml" >"$dir/compose.yaml" ||
            die "could not fetch compose.yaml"
    fi
    {
        printf 'MICRINF_UID=%s\nMICRINF_GID=%s\nMICRINF_HOME=%s\nMICRINF_MODELS_DIR=%s\n' \
            "$(id -u)" "$(id -g)" "$HOME_DIR" "$models"
        [ -n "${MICRINF_IMAGE:-}" ] && printf 'MICRINF_IMAGE=%s\n' "$MICRINF_IMAGE"
        printf '# MICRINF_RESTART=unless-stopped starts the server with Docker (after a reboot too)\n'
    } >"$dir/.env"
    printf '{"mode": "docker", "profile": "%s", "url": "http://127.0.0.1:8484", "compose": "%s"}\n' \
        "$profile" "$dir/compose.yaml" >"$HOME_DIR/config.json"
    say "Docker: $dir/compose.yaml (profile $profile); pulling the image"
    docker compose -f "$dir/compose.yaml" --profile "$profile" pull ||
        warn "the image could not be pulled now; the first start pulls it"
else
    mkdir -p "$HOME_DIR"
    printf '{"mode": "native"}\n' >"$HOME_DIR/config.json"
fi

# ---- PATH (and a non-default home) for new shells
lines="export PATH=\"$BIN_DIR:\$PATH\""
[ -n "${MICRINF_HOME:-}" ] && lines="$lines
export MICRINF_HOME=\"$HOME_DIR\""
[ -n "${MICRINF_MODELS_DIR:-}" ] && lines="$lines
export MICRINF_MODELS_DIR=\"$MICRINF_MODELS_DIR\""
if [ "$modify_path" = 1 ]; then
    for rc in "$HOME/.bashrc" "$HOME/.zshrc" "$HOME/.profile"; do
        case "$rc" in */.bashrc | */.profile) ;; *) [ -e "$rc" ] || continue ;; esac
        # replace an earlier block of this installer
        if [ -f "$rc" ] && grep -q '^# >>> micrinf >>>$' "$rc"; then
            sed '/^# >>> micrinf >>>$/,/^# <<< micrinf <<<$/d' "$rc" >"$tmp/rc" && cat "$tmp/rc" >"$rc"
        fi
        printf '# >>> micrinf >>>\n%s\n# <<< micrinf <<<\n' "$lines" >>"$rc"
    done
    say "PATH: added $BIN_DIR in ~/.bashrc and ~/.profile (new shells)"
fi

# ---- the model (resumable; complete files are skipped)
if [ "$download" = 1 ]; then
    say ""
    say "Downloading the model (about 43 GB; --no-download skips this, \`micrinf download\` resumes it)"
    "$BIN_DIR/micrinf" download || warn "the model download did not finish: run \`micrinf download\` to resume it"
fi

say ""
case ":$PATH:" in *":$BIN_DIR:"*) ;; *) say "In this shell first:  $(printf '%s' "$lines" | tr '\n' ';' | sed 's/;/; /g')" ;; esac
if [ "$docker_mode" = 1 ]; then
    say "Run \`micrinf\` to start: the server starts in Docker on demand, \`micrinf stop\` stops it (frees the memory)."
else
    say "Chat:         micrinf"
fi
say "Claude Code:  micrinf start && micrinf connect claude-code   (docs/cuda.md)"
