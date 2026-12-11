#!/bin/sh
# Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
# Entry point of the Micrinf CUDA image: on the first start (no complete model in $MICRINF_MODEL) the model is
# downloaded there (about 43 GB, resumable; MICRINF_AUTO_DOWNLOAD=0 skips it), then the server runs with the given
# options (default: --host 0.0.0.0 --port 8484).
set -e
m="${MICRINF_MODEL:-/model}"
incomplete() {
    for f in cpp-meta.txt dense-remote.safetensors lm_head-q4.bin d4p-rows4/experts.bin d4p-rows4/index.npy \
        tokenizer/tokenizer.json; do
        [ -f "$m/$f" ] || return 0
    done
    # n-gram table: the FP8 one (ngram-fp8/ + ngram-tiers/) or the 6-bit trellis one (ngram-trellis/)
    if [ ! -f "$m/ngram-trellis/format.json" ] || [ ! -f "$m/ngram-trellis/resident.bin" ]; then
        for f in ngram-fp8/ngram-fp8-03.safetensors ngram-tiers/resident.bin; do
            [ -f "$m/$f" ] || return 0
        done
    fi
    [ -n "$(find "$m" -name '*.part' -print -quit 2>/dev/null)" ]
}
if incomplete && [ "${MICRINF_AUTO_DOWNLOAD:-1}" = 1 ]; then
    echo "micrinf: no complete model in $m: downloading it (about 43 GB, resumable)" >&2
    micrinf download --dir "$m"
fi
exec micrinf-server "$@"
