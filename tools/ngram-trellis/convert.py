#!/usr/bin/env python3
"""Converts the Qwen4-35B-A3B n-gram embedding table (BF16, 160,003,584 rows of 128) into Micrinf's trellis n-gram store
(<model>/ngram-trellis/, read by the CUDA engine instead of ngram-fp8/ when present).

Each row is one trellis segment, decodable on its own (random access by row id):
  record = FP16 scale (LE) | u16 initial state (LE) | 127 symbols of k bits, MSB first, zero-padded to a byte
  state_0 = initial state; state_t = (symbol_t << (16 - k)) | (state_{t-1} >> k)
  value_t = cb(state_t) * scale, cb = the "mul1" codebook (FP16 values, see codebook())
k = 6: 100 bytes per row (FP8: 128). Coding: the row divided by alpha0 x its RMS goes through an MSE-optimal Viterbi
(plain trellis: an embedding row has no input Hessian), the scale is the least-squares fit of the decoded codebook values
to the row; rows whose error exceeds RETRY_X x the median of their chunk are coded again at the RETRY_ALPHAS targets and
keep the best (these are rows with a value beyond the codebook's range at alpha0).

Commands:
  convert.py table <hf_dir> <out_dir> [--k 6] [--backend cpu|gpu] [--threads N] [--gpu-lib so] [--lock file]
                   [--hold-seconds 240] [--files 4]
      Codes every row into <out_dir>/ngram-t<k>-NN.bin + format.json. Chunks of one HF shard (1,250,028 rows); several
      processes (a CPU one and a GPU one) can work on the same <out_dir> at once (claims in <out_dir>/.work). With
      --lock the GPU backend takes the flock around each hold of at most --hold-seconds and frees its GPU memory in
      between (a shared GPU). Resumable: finished chunks are skipped.
  convert.py resident <out_dir> <resident-ids.npy>
      Writes <out_dir>/resident.bin (records of the listed rows, in order) and a copy of the ids (the RAM tiers that
      ngram-tiers/ holds for the FP8 table).
  convert.py check <out_dir> <hf_dir> [--rows N] [--fp8 <model_dir>]
      Decodes N random rows and reports the error against BF16 (and against the FP8 table of <model_dir>).
The CPU Viterbi (viterbi.c) is compiled on first use with cc; the GPU one (viterbi_gpu.cu) is built with nvcc by hand:
  nvcc -O3 -arch=sm_110a -shared -Xcompiler -fPIC -o libngv_gpu.so viterbi_gpu.cu
Needs numpy only."""
import argparse, ctypes, fcntl, json, os, struct, subprocess, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FORMAT = "micrinf-ngram-trellis-v1"
DIM = 128
PREFIX = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_"
ALPHA0 = 1.15
RETRY_X = 1.5
RETRY_ALPHAS = (1.0, 1.3, 1.5, 1.7)


# ---------------------------------------------------------------------------------------------------- codebook / format
def codebook_raw(name="mul1"):
    """The 65,536 codebook values (FP16, returned as float32). mul1: x = state * 0x83DCD12D mod 2^32, value =
    FP16((1024 + sum of the 4 bytes of x) * FP16(0x1EEE) + FP16(0xC931)) (ExLlamaV3's mul1 code)."""
    s = np.arange(1 << 16, dtype=np.uint64)
    if name != "mul1":
        raise ValueError(name)
    x = (s * np.uint64(0x83DCD12D)) & np.uint64(0xFFFFFFFF)
    bsum = sum((x >> np.uint64(t)) & np.uint64(0xFF) for t in (0, 8, 16, 24)).astype(np.float64)
    c1 = float(np.array(0x1EEE, np.uint16).view(np.float16))
    c2 = float(np.array(0xC931, np.uint16).view(np.float16))
    return ((1024 + bsum) * c1 + c2).astype(np.float16).astype(np.float32)


def record_bytes(k):
    return 4 + (127 * k + 7) // 8


def pack(states, scale, k):
    """states [n, 128] uint16 (valid right-shift paths), scale [n] float16 -> records [n, record_bytes(k)] uint8."""
    st = states.astype(np.int64)
    if not ((st[:, 1:] & ((1 << (16 - k)) - 1)) == (st[:, :-1] >> k)).all():
        raise ValueError("states are not a right-shift trellis path")
    n = len(st)
    out = np.zeros((n, record_bytes(k)), np.uint8)
    out[:, 0:2] = scale.astype("<f2").view(np.uint8).reshape(n, 2)
    out[:, 2:4] = st[:, 0].astype("<u2").view(np.uint8).reshape(n, 2)
    sym = (st[:, 1:] >> (16 - k)).astype(np.uint8)
    bits = ((sym[:, :, None] >> np.arange(k - 1, -1, -1, dtype=np.uint8)) & 1).reshape(n, 127 * k)
    out[:, 4:] = np.packbits(bits, axis=1)
    return out


def unpack_states(rec, k):
    n = len(rec)
    bits = np.unpackbits(rec[:, 4:], axis=1)[:, : 127 * k].reshape(n, 127, k).astype(np.int64)
    sym = (bits << np.arange(k - 1, -1, -1)).sum(2)
    st = np.empty((n, DIM), np.int64)
    st[:, 0] = rec[:, 2:4].copy().view("<u2").reshape(n)
    for t in range(1, DIM):
        st[:, t] = (sym[:, t - 1] << (16 - k)) | (st[:, t - 1] >> k)
    return st


def decode(rec, k, cb=None):
    """records [n, record_bytes(k)] -> rows [n, 128] float32 (the engine's values)."""
    cb = codebook_raw() if cb is None else cb
    scale = rec[:, 0:2].copy().view("<f2").reshape(len(rec)).astype(np.float32)
    return cb[unpack_states(rec, k)] * scale[:, None]


# -------------------------------------------------------------------------------------------------------------- Viterbi
class CpuViterbi:
    def __init__(self, threads):
        so = os.path.join(os.environ.get("NGV_BUILD_DIR", HERE), "libngv.so")
        src = os.path.join(HERE, "viterbi.c")
        if not os.path.exists(so) or os.path.getmtime(so) < os.path.getmtime(src):
            flags = ["-O3", "-shared", "-fPIC", "-lpthread"]
            flags += ["-mcpu=native"] if os.uname().machine in ("aarch64", "arm64") else ["-march=native"]
            subprocess.check_call([os.environ.get("CC", "cc"), *flags, "-o", so, src])
        self.lib = ctypes.CDLL(so)
        self.lib.ngv_encode.restype = ctypes.c_int
        self.threads = threads

    def run(self, w, k, cb_norm, cb_bits, cb_rms):
        w = np.ascontiguousarray(w, np.float32)
        out = np.empty(w.shape, np.uint16)
        P = ctypes.c_void_p
        r = self.lib.ngv_encode(P(w.ctypes.data), ctypes.c_int64(len(w)), ctypes.c_int(w.shape[1]), ctypes.c_int(k),
                                P(cb_norm.ctypes.data), P(out.ctypes.data), ctypes.c_int(self.threads))
        if r:
            raise RuntimeError("ngv_encode failed")
        return out


class GpuViterbi:
    def __init__(self, lib, batch=8192):
        self.lib = ctypes.CDLL(lib)
        self.lib.ngv_gpu_encode.restype = ctypes.c_int
        self.lib.ngv_gpu_release.restype = None
        self.batch = batch

    def run(self, w, k, cb_norm, cb_bits, cb_rms):
        w = np.ascontiguousarray(w, np.float32)
        out = np.empty(w.shape, np.uint16)
        P = ctypes.c_void_p
        r = self.lib.ngv_gpu_encode(P(w.ctypes.data), ctypes.c_longlong(len(w)), ctypes.c_int(w.shape[1]), ctypes.c_int(k),
                                    P(cb_bits.ctypes.data), ctypes.c_float(cb_rms), P(out.ctypes.data), ctypes.c_int(self.batch))
        if r:
            raise RuntimeError(f"ngv_gpu_encode: CUDA error {r}")
        return out

    def release(self):
        self.lib.ngv_gpu_release()


class Coder:
    def __init__(self, vit, k):
        self.vit, self.k = vit, k
        raw = codebook_raw()
        self.cb = raw
        self.cb_bits = np.ascontiguousarray(raw.astype(np.float16).view(np.uint16))
        self.cb_rms = float(np.sqrt((raw.astype(np.float64) ** 2).mean()))
        self.cb_norm = (raw / self.cb_rms).astype(np.float32)

    def _code(self, x, rms, alpha):
        st = self.vit.run(x / (alpha * rms), self.k, self.cb_norm, self.cb_bits, self.cb_rms)
        s = np.empty(len(x), np.float16)
        e = np.empty(len(x), np.float64)
        for i in range(0, len(x), 65536):   # slices: float64 temporaries of a whole chunk would take GBs
            q = self.cb[st[i:i + 65536]].astype(np.float64)
            xi = x[i:i + 65536].astype(np.float64)
            s[i:i + 65536] = ((q * xi).sum(1) / np.maximum((q * q).sum(1), 1e-30)).astype(np.float16)
            e[i:i + 65536] = ((q * s[i:i + 65536].astype(np.float64)[:, None] - xi) ** 2).sum(1)
        return st, s, e

    def encode(self, x):
        """x [n, 128] float32 -> (states [n, 128] uint16, scale [n] float16, squared error [n], retried rows)."""
        x = np.ascontiguousarray(x, np.float32)
        return self.encode_from(lambda sel: x[sel], len(x))[:4]

    def encode_from(self, rows, n, slice_rows=65536, emit=None):
        """As encode, the rows fetched in slices by rows(slice or index array) -> float32 [m, 128]. Returns also the
        row energies. With emit(sel, states, scales) the coded rows go out slice by slice (and again for the rows a
        retry improved) and no states are kept or returned (memory: one slice)."""
        st = np.empty((n if emit is None else 0, DIM), np.uint16)
        s = np.empty(n, np.float16)
        e = np.empty(n)
        en = np.empty(n)
        for i in range(0, n, slice_rows):
            sl = slice(i, min(n, i + slice_rows))
            x = np.ascontiguousarray(rows(sl), np.float32)
            en[sl] = (x.astype(np.float64) ** 2).sum(1)
            rms = np.sqrt(en[sl] / DIM).clip(1e-30).astype(np.float32)[:, None]
            st1, s[sl], e[sl] = self._code(x, rms, ALPHA0)
            if emit is None:
                st[sl] = st1
            else:
                emit(sl, st1, s[sl])
        rel = e / np.maximum(en, 1e-30)
        R = np.nonzero(rel > RETRY_X * np.median(rel))[0]
        if len(R):
            x = np.ascontiguousarray(rows(R), np.float32)
            rms = np.sqrt(en[R] / DIM).clip(1e-30).astype(np.float32)[:, None]
            for a in RETRY_ALPHAS:
                st2, s2, e2 = self._code(x, rms, a)
                b = e2 < e[R]
                if emit is None:
                    st[R[b]] = st2[b]
                else:
                    emit(R[b], st2[b], s2[b])
                s[R[b]], e[R[b]] = s2[b], e2[b]
        return st, s, e, len(R), en


# ----------------------------------------------------------------------------------------------------------- BF16 source
class Source:
    """The BF16 n-gram shards of a Hugging Face checkpoint (memory-mapped)."""

    def __init__(self, hf):
        wm = json.load(open(os.path.join(hf, "model.safetensors.index.json")))["weight_map"]
        self.shards = []
        s = 0
        while f"{PREFIX}{s}.weight" in wm:
            key = f"{PREFIX}{s}.weight"
            path = os.path.join(hf, wm[key])
            with open(path, "rb") as fh:
                n = struct.unpack("<Q", fh.read(8))[0]
                h = json.loads(fh.read(n))[key]
            if h["dtype"] != "BF16" or h["shape"][1] != DIM:
                raise ValueError(f"{key}: {h['dtype']} {h['shape']}")
            self.shards.append((path, 8 + n + h["data_offsets"][0], h["shape"][0]))
            s += 1
        if not self.shards:
            raise ValueError(f"no {PREFIX}* tensors in {hf}")
        self.starts = np.cumsum([0] + [r for _, _, r in self.shards])
        self.rows = int(self.starts[-1])

    def shard(self, i):
        """Rows of shard i as a function of a slice or an index array -> float32 [m, 128]; and the row count."""
        path, off, rows = self.shards[i]
        m = np.memmap(path, np.uint16, "r", offset=off, shape=(rows, DIM))
        return (lambda sel: (np.asarray(m[sel]).astype(np.uint32) << 16).view(np.float32)), rows

    def rows_at(self, ids):
        ids = np.asarray(ids, np.int64)
        out = np.empty((len(ids), DIM), np.float32)
        sh = np.searchsorted(self.starts, ids, side="right") - 1
        for s in np.unique(sh):
            path, off, rows = self.shards[s]
            m = np.memmap(path, np.uint16, "r", offset=off, shape=(rows, DIM))
            sel = sh == s
            out[sel] = (np.asarray(m[ids[sel] - self.starts[s]]).astype(np.uint32) << 16).view(np.float32)
        return out


# ---------------------------------------------------------------------------------------------------------------- table
def layout(rows, k, nfiles, chunk_rows):
    """Files of whole chunks: [(name, first row, rows)]."""
    nchunks = -(-rows // chunk_rows)
    per = -(-nchunks // nfiles)
    files = []
    for f in range(nfiles):
        c0, c1 = f * per, min(nchunks, (f + 1) * per)
        if c0 >= c1:
            break
        r0, r1 = c0 * chunk_rows, min(rows, c1 * chunk_rows)
        files.append((f"ngram-t{k}-{f:02d}.bin", r0, r1 - r0))
    return files


def cmd_table(a):
    src = Source(a.hf)
    k, RB = a.k, record_bytes(a.k)
    chunk_rows = src.shards[0][2]
    if any(r != chunk_rows for _, _, r in src.shards[:-1]):
        raise ValueError("shards of unequal size")
    files = layout(src.rows, k, a.files, chunk_rows)
    work = os.path.join(a.out, ".work")
    os.makedirs(work, exist_ok=True)
    for name, r0, n in files:   # preallocated: chunks are written in place (no second copy on disk)
        p = os.path.join(a.out, name)
        with open(p, "ab") as fh:
            if os.path.getsize(p) != n * RB:
                fh.truncate(n * RB)
                os.posix_fallocate(fh.fileno(), 0, n * RB)
    vit = GpuViterbi(a.gpu_lib) if a.backend == "gpu" else CpuViterbi(a.threads)
    coder = Coder(vit, k)
    lock = open(a.lock, "a") if a.lock else None
    order = range(len(src.shards)) if not a.reverse else range(len(src.shards) - 1, -1, -1)
    held, t_hold = False, 0.0
    for c in order:
        done = os.path.join(work, f"chunk-{c:03d}.json")
        claim = os.path.join(work, f"chunk-{c:03d}.claim")
        if os.path.exists(done):
            continue
        try:
            os.close(os.open(claim, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
        except FileExistsError:
            continue
        try:
            rows, nrows = src.shard(c)
            r0 = c * chunk_rows
            fi = next(i for i, (_, f0, fn) in enumerate(files) if f0 <= r0 < f0 + fn)
            with open(os.path.join(a.out, files[fi][0]), "r+b") as fh:
                base = (r0 - files[fi][1]) * RB

                def emit(sel, st, sc):   # records written in place as they are coded
                    rec = pack(st, sc, k)
                    if isinstance(sel, slice):
                        os.pwrite(fh.fileno(), rec.tobytes(), base + sel.start * RB)
                    else:
                        for i, r in enumerate(sel):
                            os.pwrite(fh.fileno(), rec[i].tobytes(), base + int(r) * RB)

                if lock and not held:
                    fcntl.flock(lock, fcntl.LOCK_EX)
                    held, t_hold = True, time.time()
                t0 = time.time()
                _, s, e, nre, energy = coder.encode_from(rows, nrows, emit=emit)
                t_enc = time.time() - t0
                if lock and held and (time.time() - t_hold > a.hold_seconds - 2 * t_enc or c == order[-1]):
                    vit.release()
                    fcntl.flock(lock, fcntl.LOCK_UN)
                    held = False
                os.fsync(fh.fileno())
                os.posix_fadvise(fh.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
            rel = e / np.maximum(energy, 1e-30)
            json.dump({"chunk": c, "rows": nrows, "backend": a.backend, "seconds": round(t_enc, 1), "retried": nre,
                       "sq_err": float(e.sum()), "energy": float(energy.sum()), "mean_row_rel": float(rel.mean()),
                       "max_row_rel": float(rel.max())}, open(done, "w"))
            print(f"chunk {c}: {nrows} rows in {t_enc:.1f} s ({a.backend}), retried {nre}, mean row rel. error "
                  f"{rel.mean():.3e}, max {rel.max():.2e}", flush=True)
        finally:
            if not os.path.exists(done) and os.path.exists(claim):
                os.remove(claim)
    if held:
        vit.release()
        fcntl.flock(lock, fcntl.LOCK_UN)
    stats = [json.load(open(os.path.join(work, f"chunk-{c:03d}.json"))) for c in range(len(src.shards))
             if os.path.exists(os.path.join(work, f"chunk-{c:03d}.json"))]
    if len(stats) == len(src.shards):
        meta = {"format": FORMAT, "codebook": "mul1", "k": k, "dim": DIM, "record_bytes": RB, "rows": src.rows,
                "files": [{"name": n, "rows": r} for n, _, r in files],
                "coding": {"alpha0": ALPHA0, "retry_x": RETRY_X, "retry_alphas": list(RETRY_ALPHAS),
                           "retried_rows": sum(s["retried"] for s in stats)},
                "error": {"mean_row_rel": float(sum(s["mean_row_rel"] * s["rows"] for s in stats) / src.rows),
                          "aggregate_rel": float(sum(s["sq_err"] for s in stats) / sum(s["energy"] for s in stats)),
                          "max_row_rel": float(max(s["max_row_rel"] for s in stats))}}
        json.dump(meta, open(os.path.join(a.out, "format.json"), "w"), indent=1)
        print(f"format.json written: {json.dumps(meta['error'])}", flush=True)
    else:
        print(f"{len(stats)} of {len(src.shards)} chunks done", flush=True)


def open_store(out):
    meta = json.load(open(os.path.join(out, "format.json")))
    if meta["format"] != FORMAT:
        raise ValueError(meta["format"])
    return meta


def read_records(out, meta, ids):
    ids = np.asarray(ids, np.int64)
    RB = meta["record_bytes"]
    rec = np.empty((len(ids), RB), np.uint8)
    r0 = 0
    for f in meta["files"]:
        sel = (ids >= r0) & (ids < r0 + f["rows"])
        if sel.any():
            m = np.memmap(os.path.join(out, f["name"]), np.uint8, "r", shape=(f["rows"], RB))
            rec[sel] = m[ids[sel] - r0]
        r0 += f["rows"]
    return rec


def cmd_resident(a):
    meta = open_store(a.out)
    ids = np.load(a.ids).astype(np.int64)
    if not (np.diff(ids) > 0).all():
        raise ValueError("resident ids not strictly increasing")
    with open(os.path.join(a.out, "resident.bin"), "wb") as fh:
        for i in range(0, len(ids), 1 << 20):
            fh.write(read_records(a.out, meta, ids[i:i + (1 << 20)]).tobytes())
    np.save(os.path.join(a.out, "resident-ids.npy"), ids.astype(np.int32))
    print(f"resident.bin: {len(ids)} rows, {len(ids) * meta['record_bytes'] / 1e9:.3f} GB", flush=True)


def fp8_rows(model, ids):
    sh, scale = [], None
    for line in open(os.path.join(model, "cpp-meta.txt")):
        f = line.split()
        if f and f[0] == "ngram_shard":
            sh.append((int(f[1]), f[2], int(f[3]), int(f[4])))
        if f and f[0] == "ngram_scale":
            scale = float(f[1])
    sh.sort()
    starts = np.cumsum([0] + [s[3] for s in sh])
    lut = np.zeros(256, np.float32)
    for b in range(256):
        sg, e, m = (-1.0 if b & 0x80 else 1.0), (b >> 3) & 15, b & 7
        lut[b] = np.nan if (e == 15 and m == 7) else (sg * m / 8 * 2.0 ** -6 if e == 0 else sg * (1 + m / 8) * 2.0 ** (e - 7))
    lut *= np.float32(scale)
    out = np.empty((len(ids), DIM), np.float32)
    s_of = np.searchsorted(starts, ids, side="right") - 1
    for s in np.unique(s_of):
        _, fn, off, rows = sh[s]
        m = np.memmap(os.path.join(model, "ngram-fp8", fn), np.uint8, "r", offset=off, shape=(rows, DIM))
        sel = s_of == s
        out[sel] = lut[np.asarray(m[ids[sel] - starts[s]])]
    return out


def cmd_check(a):
    meta = open_store(a.out)
    src = Source(a.hf)
    ids = np.sort(np.random.default_rng(a.seed).choice(src.rows, a.rows, replace=False))
    x = src.rows_at(ids).astype(np.float64)
    y = decode(read_records(a.out, meta, ids), meta["k"])
    en = (x ** 2).sum(1)
    rel = ((y - x) ** 2).sum(1) / np.maximum(en, 1e-30)
    print(f"trellis k={meta['k']}: {a.rows} random rows, mean row rel. error {rel.mean():.3e}, p99 {np.quantile(rel, .99):.2e}, "
          f"max {rel.max():.2e}")
    if a.fp8:
        f = fp8_rows(a.fp8, ids)
        rf = ((f - x) ** 2).sum(1) / np.maximum(en, 1e-30)
        print(f"FP8: mean row rel. error {rf.mean():.3e}, p99 {np.quantile(rf, .99):.2e}, max {rf.max():.2e}; "
              f"trellis / FP8 = {rel.mean() / rf.mean():.3f}; rows worse than FP8 {(rel > rf).mean():.4f}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = p.add_subparsers(dest="cmd", required=True)
    t = sp.add_parser("table")
    t.add_argument("hf")
    t.add_argument("out")
    t.add_argument("--k", type=int, default=6)
    t.add_argument("--backend", choices=("cpu", "gpu"), default="cpu")
    t.add_argument("--threads", type=int, default=os.cpu_count())
    t.add_argument("--gpu-lib", default=os.path.join(HERE, "libngv_gpu.so"))
    t.add_argument("--lock")
    t.add_argument("--hold-seconds", type=float, default=240)
    t.add_argument("--files", type=int, default=4)
    t.add_argument("--reverse", action="store_true", help="claim chunks from the end (a second process)")
    r = sp.add_parser("resident")
    r.add_argument("out")
    r.add_argument("ids")
    c = sp.add_parser("check")
    c.add_argument("out")
    c.add_argument("hf")
    c.add_argument("--rows", type=int, default=100000)
    c.add_argument("--fp8")
    c.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    {"table": cmd_table, "resident": cmd_resident, "check": cmd_check}[a.cmd](a)


if __name__ == "__main__":
    main()
