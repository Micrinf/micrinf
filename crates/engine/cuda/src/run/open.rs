// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//! Opening the engine: [`Engine::new`] reads the model, plans the memory, loads the weights and builds the buffers, the
//! graphs' parameters and the optional parts (n-gram, MTP head, Offload strategy).
use super::*;

impl Engine {
    pub fn new(o: &EngineOpts) -> Result<Engine> {
        let t0 = Instant::now();
        let cuda = Cuda::new()?;
        // programmatic dependent launch (SM 9.0+; MICRINF_CUDA_PDL=0 disables)
        crate::device::cuda::set_pdl(
            cuda.sm.0 >= 9 && std::env::var("MICRINF_CUDA_PDL").map(|v| v != "0").unwrap_or(true),
        );
        eprintln!(
            "CUDA device {} (sm_{}{}, {} SMs{})",
            cuda.name,
            cuda.sm.0,
            cuda.sm.1,
            cuda.sms,
            if cuda.integrated { ", integrated" } else { "" }
        );
        let hw = crate::device::hw::detect(Some(&cuda));
        eprintln!("{}", hw.summary());
        crate::device::hw::set_info("hardware", hw.to_json());
        let wd = o.weights_dir();
        let cfg = Config::load(&wd.join("cpp-meta.txt"))?;
        if cfg.hidden != H
            || cfg.hc != 4
            || cfg.head_dim != 256
            || cfg.n_heads != 16
            || cfg.n_kv != 2
            || cfg.top_k != 8
            || cfg.n_experts != 256
        {
            return Err(Error("unsupported model shape (engine is specialized for Qwen4-35B-A3B)".into()));
        }
        // ---------------------------------------------------------------- policy: residency, context, MTP, prefill rows
        let gpu = hw.gpu.clone().unwrap_or_default();
        let free0 = gpu.free(cuda.mem_info()?.0 as u64);
        let sizes = crate::offload::policy::Sizes::from_model(&wd, o.store.as_deref(), o.lm_head_full)?;
        let forced = if o.residency == Residency::Offload { Some(true) } else { None };
        let req = crate::offload::policy::request_from_env(Some(o.capacity), o.kv_cache, o.mtp, forced, o.prefill_rows);
        let pplan = crate::offload::policy::choose(&gpu, free0, &sizes, &req).map_err(Error)?;
        let cap = pplan.capacity.div_ceil(BLOCK) * BLOCK;
        // the prefill attention keeps a QSA group bitmap per row in shared memory (cap / 4 bits)
        let smem_cap = prefill::max_capacity_for_smem(cuda.max_smem.max(0) as usize);
        if o.prefill_rows > 0 && cap > smem_cap {
            return Err(Error(format!(
                "context {cap}: the prefill attention needs more shared memory than {} has ({} KB per block): use \
                 --max-context {smem_cap} or less",
                cuda.name,
                cuda.max_smem / 1024
            )));
        }
        let dense_path = wd.join("dense-remote.safetensors");
        let st = SafeTensors::open(&dense_path)?;
        reject_affine_int8(&st, &dense_path)?;
        let mut plan = Plan::new();
        let dfile = plan.open(&dense_path)?;
        // ---------------------------------------------------------------- dense arena (fused projections contiguous)
        // trellis-coded tensors (fmt2 spec 8.2 v2 draft: evaluation of the Mac editions): decoded to FP16 after the reads
        let c8t = crate::weights::c8::Table::of(&st)?;
        let groups = dense_groups(&st, cfg.layers, o.lm_head_full);
        let mut map: HashMap<String, (usize, Vec<usize>)> = HashMap::new();
        let mut off = 0usize;
        let mut jobs = Vec::new();
        let mut c8_jobs: Vec<(String, usize)> = Vec::new();
        // trellis codes run directly: (base, tag, arena offsets of the scales and signs)
        let mut tr_jobs: Vec<(String, String, usize, usize)> = Vec::new();
        // hyper projections decoded to INT8: (base, arena offsets of the weights, scales, biases)
        let mut hy_jobs: Vec<(String, usize, usize, usize)> = Vec::new();
        for g in &groups {
            off = off.div_ceil(256) * 256;
            if let Some((parts, total)) = direct_group(&st, &c8t, g) {
                for (n, p) in g.iter().zip(&parts) {
                    let t = st.info(&format!("{}.{}_words", p.base, p.tag))?;
                    jobs.push((t.begin, off + p.w_off, (t.end - t.begin) as usize));
                    map.insert(n.clone(), (off + p.w_off, vec![p.rows, p.cols, C8_DIRECT]));
                    map.insert(format!("{n}#s"), (off + p.s_off, vec![]));
                    map.insert(format!("{n}#g"), (off + p.g_off, vec![]));
                    map.insert(format!("{n}#t"), (0, vec![p.bits, p.rows1 as usize]));
                    tr_jobs.push((p.base.clone(), p.tag.clone(), off + p.s_off, off + p.g_off));
                }
                off += total;
                continue;
            }
            if let Some((list, total)) = int8_group(&st, &c8t, g) {
                for (n, (base, r, c, wo, so, bo)) in g.iter().zip(&list) {
                    map.insert(n.clone(), (off + wo, vec![*r, c / 4]));
                    map.insert(format!("{base}.scales"), (off + so, vec![*r, c / 128]));
                    map.insert(format!("{base}.biases"), (off + bo, vec![*r, c / 128]));
                    hy_jobs.push((base.clone(), off + wo, off + so, off + bo));
                }
                off += total;
                continue;
            }
            for n in g {
                if let Some(base) = n.strip_suffix(".weight").filter(|b| c8t.is_c8(b)) {
                    let (r, c) = crate::weights::c8::dense_shape(&st, &c8t, base)?;
                    map.insert(n.clone(), (off, vec![r, c, C8_F16]));
                    c8_jobs.push((base.to_string(), off));
                    off += r * c * 2;
                    continue;
                }
                let t = st.info(n)?;
                let len = (t.end - t.begin) as usize;
                map.insert(n.clone(), (off, t.shape.clone()));
                jobs.push((t.begin, off, len));
                off += len;
            }
        }
        let arena = DevBuf::new(off.div_ceil(256) * 256)?;
        for (fo, ao, len) in jobs {
            plan.add_dev(dfile, fo, arena.at(ao), len);
        }
        // the lm_head: vocabulary A's (vocab_map), or the full vocabulary's (identity map; the global mode)
        let lmb = if o.lm_head_full { "lm_head_full" } else { "lm_head" };
        let vocab_map = if o.lm_head_full {
            if !c8t.is_c8(lmb) || c8t.get(lmb, "s1").is_none() {
                return Err(Error("global mode: the model has no trellis-coded lm_head_full (.c8 and .s1)".into()));
            }
            (0..cfg.vocab as i32).collect::<Vec<i32>>()
        } else {
            let tv = st.info("vocab_map")?;
            let mut v = vec![0i32; ((tv.end - tv.begin) / 4) as usize];
            st.file.read_exact_at(crate::util::as_bytes_mut(&mut v), tv.begin)?;
            v
        };
        let vocab_a = vocab_map.len();
        if let Some(r) = crate::weights::c8::SsdRows::open(&st, &c8t, "model.embed_tokens", &wd)? {
            // v3: the embedding rows read from the SSD per token (scales and signs in RAM)
            eprintln!("embedding: trellis-coded, {} rows on the SSD (one read and decode per token)", r.rows());
            let _ = EMBED_SSD.set(r);
        } else if c8t.is_c8("model.embed_tokens") {
            // the embedding table decoded to FP16 rows in RAM (one transform per row: as fmt2_ref.lookup_row)
            let t = Instant::now();
            let (rows, cols, v) = crate::weights::c8::decode_dense(&st, &c8t, "model.embed_tokens")?;
            if cols != H {
                return Err(Error(format!("model.embed_tokens: {cols} columns")));
            }
            let _ = EMBED_RAM.set(EmbedRam::F16(v));
            eprintln!(
                "embedding: trellis-coded, {rows} rows decoded to fp16 in RAM in {:.1} s",
                t.elapsed().as_secs_f64()
            );
        } else if std::env::var("MICRINF_EMBED_RAM").map(|v| v == "1").unwrap_or(false) {
            load_embedding_ram(&st)?;
        }
        if !c8t.is_c8(lmb) {
            return Err(Error(format!(
                "{lmb} is not trellis-coded: this model edition is no longer supported, download the current one"
            )));
        }
        let lm_rows = crate::weights::c8::dense_shape(&st, &c8t, lmb)?.0;
        if vocab_a != lm_rows || vocab_a % 4 != 0 {
            return Err(Error(format!(
                "vocab_map has {vocab_a} entries; lm_head rows must match and be a multiple of 4"
            )));
        }
        let q = |p: &str| ql(&arena, &map, p);
        let q2 = |a: &str, b: &str| -> Result<QLin> {
            let x = q(a)?;
            let y = q(b)?;
            if x.f16 != y.f16 || x.tn != y.tn {
                return Err(Error(format!("{a} and {b}: one trellis-coded, one INT8 (fused projections must match)")));
            }
            Ok(QLin { n: x.n + y.n, ..x })
        };
        let hl = |p: &str| -> Result<HLin> {
            let (w, shp) =
                map.get(&format!("{p}.weight")).ok_or_else(|| Error(format!("weight {p}.weight missing")))?;
            Ok(HLin { w: arena.at(*w), n: shp[0], k: shp[1] })
        };
        let hl2 = |a: &str, b: &str| -> Result<HLin> {
            let x = hl(a)?;
            let y = hl(b)?;
            Ok(HLin { n: x.n + y.n, ..x })
        };
        let off = |n: &str| -> Result<u64> {
            map.get(n).map(|e| arena.at(e.0)).ok_or_else(|| Error(format!("weight {n} missing")))
        };
        let hyper = |p: &str, comb: bool| -> Result<HyperW> {
            Ok(HyperW {
                norm: off(&format!("{p}hc_norm.weight"))?,
                down: q(&format!("{p}input_mix_weight_down"))?,
                up: q(&format!("{p}input_mix_weight_up"))?,
                inject: if comb { Some(hl(&format!("{p}block_inject_weight"))?) } else { None },
            })
        };
        // ---------------------------------------------------------------- experts
        let store_dir = o.store.clone().unwrap_or_else(|| wd.join("d4p-rows4"));
        store::check_store(&store_dir)?;
        // 3INST constants of the store (store.json inst3): host decisions, the CPU experts and the kernels' c_inst3
        let inst3 = store::Inst3::of_store(&store_dir)?;
        store::set_inst3(inst3);
        upload_inst3(&cuda, &inst3)?;
        if inst3 != store::Inst3::QTIP {
            eprintln!("store: 3INST table (rate codes <= {}): {:?}", inst3.max_code, inst3.consts[0]);
        }
        let index = store::read_index(&store_dir.join("index.npy"))?;
        let efile_path = store_dir.join("experts.bin");
        // residency: the policy's (MICRINF_RESIDENCY overrides)
        let store_bytes: u64 = index.iter().filter(|e| (e.layer as usize) < cfg.layers).map(|e| e.size).sum();
        let offload = pplan.offload;
        if gpu.integrated {
            eprintln!("plan: Resident (store {:.1} GB, unified memory): {}", store_bytes as f64 / 1e9, pplan.reason);
        } else {
            eprintln!(
                "plan: {} (store {:.1} GB, VRAM {:.1} GB free of {:.1} GB): {}",
                if offload { "Offload" } else { "Resident" },
                store_bytes as f64 / 1e9,
                free0 as f64 / 1e9,
                gpu.total() as f64 / 1e9,
                pplan.reason
            );
        }
        let mut off_resident: Vec<Vec<DevBuf>> = Vec::new();
        // (a FIFO store is read once, by HostStore::load)
        let efile = match offload {
            true => None,
            false => {
                Some(std::fs::File::open(&efile_path).map_err(|e| Error(format!("{}: {e}", efile_path.display())))?)
            }
        };
        let eidx = if offload { 0 } else { plan.open(&efile_path)? };
        let mut layers = Vec::with_capacity(cfg.layers);
        let mut fmt_counts = [0usize; store::NCODES];
        for li in 0..cfg.layers {
            let p = format!("model.layers.{li}.");
            let ple = if cfg.ple_layers.contains(&li) {
                let qq = format!("{p}ple.");
                Some(PleW {
                    key: hl(&format!("{qq}key_proj"))?,
                    val: hl(&format!("{qq}value_proj"))?,
                    norm_key: off(&format!("{qq}norm_key.weight"))?,
                    norm_query: off(&format!("{qq}norm_query.weight"))?,
                    norm_conv: off(&format!("{qq}norm_conv.weight"))?,
                    conv_w: off(&format!("{qq}conv1d.weight"))?,
                })
            } else {
                None
            };
            let mixer = if cfg.linear[li] {
                let qq = format!("{p}linear_attn.");
                Mixer::Lin(LinW {
                    qkvz: q2(&format!("{qq}in_proj_qkv"), &format!("{qq}in_proj_z"))?,
                    ba: hl2(&format!("{qq}in_proj_b"), &format!("{qq}in_proj_a"))?,
                    conv_w: off(&format!("{qq}conv1d.weight"))?,
                    alog: off(&format!("{qq}A_log"))?,
                    dtb: off(&format!("{qq}dt_bias"))?,
                    nw: off(&format!("{qq}norm.weight"))?,
                    out: q(&format!("{qq}out_proj"))?,
                })
            } else {
                let qq = format!("{p}self_attn.");
                Mixer::Attn(AttnW {
                    q: q(&format!("{qq}q_proj"))?,
                    kv: hl2(&format!("{qq}k_proj"), &format!("{qq}v_proj"))?,
                    iqk: hl(&format!("{qq}indexer.index_qk_proj"))?,
                    qn: off(&format!("{qq}q_norm.weight"))?,
                    kn: off(&format!("{qq}k_norm.weight"))?,
                    iqn: off(&format!("{qq}indexer.q_layernorm.weight"))?,
                    ikn: off(&format!("{qq}indexer.k_layernorm.weight"))?,
                    o: q(&format!("{qq}o_proj"))?,
                })
            };
            let m = format!("{p}mlp.");
            // offload: the experts table is built after the dense weights are in (the store is read last)
            let ex = match offload {
                true => LayerExperts {
                    buf: DevBuf::new(256)?,
                    table: DevBuf::zeroed(EXPERTS * 12)?,
                    sign: DevBuf::zeroed(H)?,
                    counts: [0; store::NCODES],
                },
                false => store::plan_layer(&index, efile.as_ref().unwrap(), &mut plan, eidx, li as i32, cfg.n_experts)?,
            };
            for (a, b) in fmt_counts.iter_mut().zip(ex.counts) {
                *a += b;
            }
            let rb = DevBuf::zeroed(ROUTER_ROWS * H * 2)?;
            let moe = MoeW {
                router: HLin { w: rb.ptr, n: EXPERTS + 1, k: H },
                _router_buf: rb,
                sgu: q2(&format!("{m}shared_expert.gate_proj"), &format!("{m}shared_expert.up_proj"))?,
                sdown: q(&format!("{m}shared_expert.down_proj"))?,
                sgate: off(&format!("{m}shared_expert_gate.weight"))?,
                ex,
            };
            layers.push(LayerW {
                ple,
                attn_hc: hyper(&format!("{p}attn_hyper_connection."), true)?,
                mixer,
                mlp_hc: hyper(&format!("{p}mlp_hyper_connection."), true)?,
                moe,
            });
        }
        eprintln!("{}", store::format_counts(&fmt_counts));
        let mixer = hyper("model.hyper_connection_mixer.", false)?;
        let lm8 = q(lmb)?;
        if o.lm_head_full {
            eprintln!("lm_head: full vocabulary ({vocab_a} rows, identity map)");
        }
        let ng_store = crate::weights::ngram::Store::locate(&cfg, &wd)?;
        let ng_resident = ng_store.resident_path();
        let ngram = NGram::new(&cfg, ng_store, &mut plan)?;
        let mtp_path = wd.join("mtp").join("mtp-int8.safetensors");
        let mtp_load = match o.mtp {
            0 => None,
            _ if !pplan.mtp => {
                eprintln!("MTP off (plan; MICRINF_OFFLOAD_MTP=1 enables it with the offload strategy)");
                None
            }
            _ if mtp_path.exists() => {
                let main: Vec<i32> = index.iter().map(|e| e.format).collect();
                let m = mtp::MtpLoad::plan(&mut plan, &mtp_path, &main)?;
                if let Some(t) = m.inst3 {
                    store::set_inst3(t);
                    upload_inst3(&cuda, &t)?;
                    eprintln!("store: 3INST table for both expert stores (rate codes <= {})", t.max_code);
                }
                Some(m)
            }
            _ => {
                eprintln!("warning: {} missing: MTP off", mtp_path.display());
                None
            }
        };
        // ---------------------------------------------------------------- reads
        let threads = std::env::var("MICRINF_LOAD_THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or(8);
        let (bytes, secs) = plan.run(&cuda, threads)?;
        if let Some(m) = &mtp_load {
            m.fill_c8()?;
        }
        // hyper projections: decoded from their trellis codes, quantized to INT8 g128 (w = s q + b)
        if !hy_jobs.is_empty() {
            let t = Instant::now();
            for (base, wo, so, bo) in &hy_jobs {
                let (rows, cols, v) = crate::weights::c8::decode_dense(&st, &c8t, base)?;
                let g = cols / 128;
                let (mut q, mut sc, mut bi) = (vec![0u8; rows * cols], vec![0u16; rows * g], vec![0u16; rows * g]);
                for r in 0..rows * g {
                    let x: Vec<f32> = v[r * 128..(r + 1) * 128].iter().map(|&h| f16_to_f32(h)).collect();
                    let (lo, hi) = x.iter().fold((f32::INFINITY, f32::NEG_INFINITY), |a, &y| (a.0.min(y), a.1.max(y)));
                    // the scale and bias as stored (fp16): the codes are rounded against them
                    let s16 = f32_to_f16(if hi > lo { (hi - lo) / 255.0 } else { 1.0 });
                    let b16 = f32_to_f16(lo);
                    let (sf, bf) = (f16_to_f32(s16), f16_to_f32(b16));
                    sc[r] = s16;
                    bi[r] = b16;
                    for (o, &y) in q[r * 128..(r + 1) * 128].iter_mut().zip(&x) {
                        *o = ((y - bf) / sf).round().clamp(0.0, 255.0) as u8;
                    }
                }
                crate::device::cuda::copy_h2d(arena.at(*wo), &q)?;
                crate::device::cuda::copy_h2d(arena.at(*so), crate::util::as_bytes(&sc))?;
                crate::device::cuda::copy_h2d(arena.at(*bo), crate::util::as_bytes(&bi))?;
            }
            eprintln!("dense: {} projections quantized to INT8 in {:.1} s", hy_jobs.len(), t.elapsed().as_secs_f64());
        }
        // directly run codes: the scales (F32) and signs go to their places in the arena
        for (base, tag, so, go) in &tr_jobs {
            let (sc, sg) = crate::weights::c8::scales_signs(&st, base, tag)?;
            crate::device::cuda::copy_h2d(arena.at(*so), crate::util::as_bytes(&sc))?;
            crate::device::cuda::copy_h2d(arena.at(*go), crate::util::as_bytes(&sg))?;
        }
        if !tr_jobs.is_empty() {
            eprintln!("dense: {} trellis-coded tensors run directly from their codes (no FP16 copy)", tr_jobs.len());
        }
        if !c8_jobs.is_empty() {
            let t = Instant::now();
            for (base, off) in &c8_jobs {
                let (_, _, v) = crate::weights::c8::decode_dense(&st, &c8t, base)?;
                crate::device::cuda::copy_h2d(arena.at(*off), crate::util::as_bytes(&v))?;
            }
            eprintln!(
                "dense: {} trellis-coded tensors decoded to fp16 in {:.1} s",
                c8_jobs.len(),
                t.elapsed().as_secs_f64()
            );
        }
        // lm_head stage 1 trellis-coded (tag s1): run directly from its codes (lm1t), or
        // (not mul1 / not rows4 384 or 512 bits: the Mac editions) its rows decoded to FP16, an FP16 GEMV
        let mut lm1t = None;
        let lm1h = match c8t.get(lmb, "s1") {
            Some(c) => {
                let t = Instant::now();
                let (rows, cols) =
                    (st.info(&format!("{lmb}.s1_scales"))?.shape[0], st.info(&format!("{lmb}.s1_signs"))?.shape[0]);
                if rows != vocab_a || cols != H {
                    return Err(Error(format!("{lmb}.s1: {rows} x {cols}")));
                }
                if crate::weights::c8::direct_ok(&c, rows, cols)
                    && c.rows4
                    && matches!(c.n, 384 | 512)
                    && cols == H
                    && !std::env::var("MICRINF_DENSE_DIRECT").is_ok_and(|v| v == "0")
                {
                    let (sc, sg) = crate::weights::c8::scales_signs(&st, lmb, "s1")?;
                    let (words, _) = crate::weights::c8::read::<u32>(&st, &format!("{lmb}.s1_words"), "U32")?;
                    lm1t = Some(Lm1t {
                        w: DevBuf::from_slice(&words)?,
                        sc: DevBuf::from_slice(&sc)?,
                        sg: DevBuf::from_slice(&sg)?,
                        tn: c.n as i32,
                    });
                    eprintln!(
                        "{lmb} stage 1: trellis-coded, run directly from its codes ({rows} rows, {:.2} GB)",
                        (words.len() * 4) as f64 / 1e9
                    );
                    None
                } else {
                    let (rows, cols, v) = crate::weights::c8::decode_f16(&st, lmb, "s1", c)?;
                    let b = DevBuf::from_slice(&v)?;
                    eprintln!(
                        "{lmb} stage 1: trellis-coded, decoded to fp16 in {:.1} s ({rows} rows, {cols} cols)",
                        t.elapsed().as_secs_f64()
                    );
                    Some(b)
                }
            }
            None => {
                return Err(Error(format!(
                    "{lmb}: no trellis-coded stage 1 ({lmb}.s1_*): this model edition is no longer supported, download the current one"
                )))
            }
        };
        let lm_same_signs = match (lm1t.as_ref(), c8t.dense(lmb)) {
            (Some(l), Some((tag, _))) => {
                let a: Vec<i8> = l.sg.to_vec()?;
                a == crate::weights::c8::scales_signs(&st, lmb, &tag)?.1
            }
            _ => true,
        };
        // the files just read are in device memory / RAM now: their pages need not stay in the page cache
        for f in [dense_path.clone(), ng_resident, mtp_path.clone()].iter().chain(if offload {
            None
        } else {
            Some(&efile_path)
        }) {
            if let Ok(fh) = std::fs::File::open(f) {
                crate::weights::ngram::drop_cache(&fh, 0, 0);
            }
        }
        // MICRINF_EMBED_RAM: everything the engine needs from the dense file is read now; close it before the store
        // loads (its memory can go when it lives on a transient file system)
        let mut st = st;
        if EMBED_RAM.get().is_some() {
            st.file = std::fs::File::open("/dev/null")?;
            eprintln!("dense model file closed (embedding table in RAM)");
        }
        // offload: now the store (after the dense file, which may then be dropped from a transient file system)
        let kv_full = sizes.kv(o.kv_cache, cap, pplan.mtp);
        let mut ram_why = String::new();
        let host = if offload {
            let mem = crate::device::hw::detect_memory();
            let avail = mem.effective_available();
            let (budget, why) = crate::offload::policy::pinned_budget(store_bytes, avail, kv_full);
            if budget < store_bytes
                && !crate::offload::cpu_experts::trellis_supported()
                && index.iter().any(|e| store::is_trellis(e.format))
            {
                return Err(Error(format!(
                    "not enough RAM: the expert store ({:.1} GB) must be pinned whole on a CPU without AVX2 (trellis records \
                     cannot be computed on the CPU), but only {:.1} GB can be pinned ({why}); free memory or use a machine with more RAM",
                    store_bytes as f64 / 1e9,
                    budget as f64 / 1e9
                )));
            }
            if budget < store_bytes.min(crate::device::hw::MIN_PINNED) {
                return Err(Error(format!(
                    "not enough RAM for the Offload strategy: {:.1} GB available (effective: min(MemAvailable, cgroup limit - usage)), \
                     the pinned expert store needs at least {:.1} GB besides {:.1} GB of reserve ({why}); free memory, raise the \
                     container's memory limit, or use a smaller --max-context",
                    avail as f64 / 1e9,
                    crate::device::hw::MIN_PINNED as f64 / 1e9,
                    (crate::device::hw::os_headroom() + crate::offload::policy::ram_after_store(kv_full)) as f64 / 1e9
                )));
            }
            eprintln!("expert store: pinned budget {:.2} GB = {why}", budget as f64 / 1e9);
            ram_why = format!("pinned {:.1} GB of {:.1} GB ({why})", budget as f64 / 1e9, store_bytes as f64 / 1e9);
            let h = crate::offload::offload::HostStore::load(&store_dir, &index, cfg.layers, budget as usize)?;
            for (li, l) in layers.iter_mut().enumerate() {
                let (ex, res) = crate::offload::offload::layer_experts(&h, li)?;
                for (a, b) in fmt_counts.iter_mut().zip(ex.counts) {
                    *a += b;
                }
                l.moe.ex = ex;
                off_resident.push(res);
            }
            eprintln!("{}", store::format_counts(&fmt_counts));
            Some(h)
        } else {
            None
        };
        // n-gram: the whole table in RAM when the memory left allows it (MICRINF_NGRAM_FULL=1|0 forces), else tiers 0+1
        let mut ngram = ngram;
        let avail = crate::device::hw::effective_available();
        let ng_reserve = crate::device::hw::os_headroom() + crate::offload::policy::ram_after_store(kv_full);
        let ng_full = match std::env::var("MICRINF_NGRAM_FULL").as_deref() {
            Ok("1") => true,
            Ok("0") => false,
            _ => avail + ngram.ram_bytes() >= ngram.full_bytes() + ng_reserve,
        };
        if ng_full && !ngram.is_full() {
            ngram.load_full(16)?;
        }
        let ng_lock = ngram.lock();
        eprintln!(
            "n-gram: {}{} ({:.1} GB available, whole table {:.1} GB + reserve {:.1} GB{})",
            ngram.describe(),
            match &ng_lock {
                Err(e) => format!("; not mlocked: {e}"),
                Ok(()) => String::new(),
            },
            avail as f64 / 1e9,
            ngram.full_bytes() as f64 / 1e9,
            ng_reserve as f64 / 1e9,
            if ng_full { "" } else { ": tiers only" }
        );
        // router + shared expert gate as one fp16 GEMV (rows 0..256 router logits, row 256 the gate)
        for (li, l) in layers.iter().enumerate() {
            let m = format!("model.layers.{li}.mlp.");
            let r = hl(&format!("{m}gate"))?;
            if r.n != 256 || r.k != H {
                return Err(Error(format!("layer {li}: router shape {}x{}", r.n, r.k)));
            }
            crate::device::cuda::copy_d2d(l.moe.router.w, r.w, 256 * H * 2)?;
            crate::device::cuda::copy_d2d(l.moe.router.w + (256 * H * 2) as u64, l.moe.sgate, H * 2)?;
        }
        eprintln!(
            "weights {:.2} GB read in {:.1} s ({:.2} GB/s)",
            bytes as f64 / 1e9,
            secs,
            bytes as f64 / 1e9 / secs.max(1e-9)
        );
        // ---------------------------------------------------------------- state + activations
        let mut state = Vec::new();
        // elastic KV (offload; MICRINF_KV_ELASTIC=0 disables): kc / vc are VMM address ranges backed up to the
        // tokens in use, so the expert slots keep the VRAM a long context does not need yet
        let elastic = offload && std::env::var("MICRINF_KV_ELASTIC").map(|v| v != "0").unwrap_or(true);
        let mut kv_arenas: Vec<crate::device::cuda::VmmArena> = Vec::new();
        let mut kv_groups: Vec<crate::device::cuda::VmmArena> = Vec::new();
        let dev = cuda.dev;
        let kvbuf = |ar: &mut Vec<crate::device::cuda::VmmArena>, n: usize| -> Result<DevBuf> {
            if !elastic {
                return DevBuf::zeroed(n);
            }
            let a = crate::device::cuda::VmmArena::reserve(dev, n)?;
            let v = a.view();
            ar.push(a);
            Ok(v)
        };
        // recurrent state slots: a verify pass of k + 1 rows keeps the state after each row until the commit
        let kmax = if mtp_load.is_some() { o.mtp.min(RM - 1) } else { 0 };
        // offload: state slots for passes of RM rows only when short prompts run as multi-row decode passes
        // (MICRINF_OFFLOAD_PASS_MAX > 0); otherwise a sequence's passes have kmax + 1 rows as with Resident (each
        // further DeltaNet slot is 60 MB of VRAM per sequence that the expert slots keep)
        let slot_rows = if offload && offload_pass_max() > 0 { RM } else { kmax + 1 };
        let (nds, ncs) = (slot_rows, slot_rows + 1);
        if cfg.layers + 1 > TAB_ENTRIES {
            return Err(Error("too many layers for the state table".into()));
        }
        let cd = 2 * cfg.lin_nk * cfg.lin_dk + cfg.lin_nv * cfg.lin_dv;
        for li in 0..cfg.layers {
            if cfg.linear[li] {
                state.push(LayerState {
                    st: Some(
                        (0..nds)
                            .map(|_| DevBuf::zeroed(cfg.lin_nv * cfg.lin_dv * cfg.lin_dk * 4))
                            .collect::<Result<Vec<_>>>()?,
                    ),
                    conv: Some(
                        (0..ncs).map(|_| DevBuf::zeroed((cfg.conv_k - 1) * cd * 2)).collect::<Result<Vec<_>>>()?,
                    ),
                    kc: None,
                    vc: None,
                    ik: None,
                    kg: None,
                });
            } else {
                state.push(LayerState {
                    st: None,
                    conv: None,
                    kc: Some(kvbuf(&mut kv_arenas, 2 * cap * o.kv_cache.row_bytes())?),
                    vc: Some(kvbuf(&mut kv_arenas, 2 * cap * o.kv_cache.row_bytes())?),
                    // raw indexer keys: a ring of IK_RING rows (context/pages.rs), whatever the capacity
                    ik: Some(DevBuf::zeroed(crate::context::pages::IK_RING * ID * 2)?),
                    // (elastic: backed with the K / V rows, 84 MB per sequence at 128K stay with the slots)
                    kg: Some(kvbuf(&mut kv_groups, cap / RATIO * ID * 2)?),
                });
            }
        }
        let kvb = kv_bytes_per_token(o.kv_cache, false) * cap;
        eprintln!(
            "KV cache {} ({} positions, {:.0} MiB + indexer key ring {:.0} MiB)",
            o.kv_cache,
            cap,
            kvb as f64 / (1 << 20) as f64,
            crate::context::pages::ik_ring_bytes(1) as f64 / (1 << 20) as f64
        );
        let f16b = |n: usize| DevBuf::zeroed(n * 2);
        let nb = vocab_a.div_ceil(BLOCK);
        let pen_words = vocab_a.div_ceil(32);
        let act = Act {
            hx: f16b(BM * HC)?,
            hn: f16b(BM * HC)?,
            bip: DevBuf::zeroed(BM * 16 * 4)?,
            act: DevBuf::zeroed(BM * PER_TOKEN * INTER * 4)?,
            dn: f16b(BM * HL)?,
            mixed: f16b(BM * H)?,
            inj: f16b(BM * 8)?,
            qkvz: f16b(BM * DN_QKVZ)?,
            gx: f16b(BM * DN_V)?,
            gxs: DevBuf::zeroed(BM * (DN_V / 16) * 4)?,
            ba: f16b(BM * DN_BA)?,
            o: DevBuf::zeroed(BM * DN_V * 4)?,
            qg: f16b(BM * QG_DIM)?,
            kv: f16b(BM * KV_DIM)?,
            qk: f16b(BM * IQK_DIM)?,
            q: f16b(BM * Q_DIM)?,
            og: f16b(BM * Q_DIM)?,
            iq: f16b(IQ_DIM)?,
            sc: DevBuf::zeroed(cap / RATIO * 4)?,
            toks: DevBuf::zeroed((KG * RATIO + 4) * 4)?,
            part: DevBuf::zeroed(NH * SDPA_SPLITS * (2 + HD) * 4)?,
            rl: f16b(BM * ROUTER_ROWS)?,
            idx: DevBuf::zeroed(BM * PER_TOKEN * 4)?,
            w: f16b(BM * PER_TOKEN)?,
            xr: f16b(BM * H)?,
            gu: DevBuf::zeroed(BM * PER_TOKEN * 2 * INTER * 4)?,
            y: f16b(BM * PER_TOKEN * H)?,
            sgu: f16b(BM * 2 * INTER)?,
            sh: f16b(BM * H)?,
            knr: f16b(BM * HC)?,
            kn: f16b(BM * HC)?,
            qn: f16b(BM * HC)?,
            val: f16b(BM * H)?,
            gv: f16b(BM * HC)?,
            gvn: f16b(BM * HC)?,
            ple: (0..ncs).map(|_| f16b(9 * HC)).collect::<Result<Vec<_>>>()?,
            logits: f16b(BM * nb * BLOCK)?,
            cand: DevBuf::zeroed(BM * nb * TOPK * 4)?,
            cand_vals: DevBuf::zeroed(BM * nb * TOPK * 4)?,
            out: DevBuf::zeroed(BM * 8)?,
            inp: DevBuf::zeroed(INP_BYTES)?,
            vmap: DevBuf::from_slice(&vocab_map)?,
            pen: DevBuf::zeroed((PEN_HEAD + pen_words) * 4)?,
            scr: {
                // B = F = 0, no row flagged, the Latin-initial bitmap and the token groups from the token texts (all
                // zero without them)
                let mut w = vec![0u32; scr_words(vocab_map.len())];
                if let Some(tb) = &o.token_bytes {
                    for (i, &t) in vocab_map.iter().enumerate() {
                        let b = if t >= 0 { tb.0.get(t as usize) } else { None };
                        if b.is_some_and(|b| script::latin_initial(b)) {
                            w[SCR_HEAD + i / 32] |= 1 << (i % 32);
                        }
                        let g = b.map_or(0, |b| script::token_group(b)) as u32;
                        w[SCR_HEAD + pen_words + i / 8] |= g << (4 * (i % 8));
                    }
                }
                DevBuf::from_slice(&w)?
            },
            gd: DevBuf::from_slice(&head::Guard::new(pen_words).words())?,
            iota: match std::env::var("MICRINF_LM_EXACT").map(|v| v == "1").unwrap_or(false) {
                true => Some(DevBuf::from_slice(&(0..vocab_a as i32).collect::<Vec<_>>())?),
                false => None,
            },
        };
        let mut pen_h = vec![0u32; PEN_HEAD + pen_words];
        pen_h[1..PEN_HEAD].fill(u32::MAX);
        let mut pen_rev = vec![-1i32; cfg.vocab.max(1)];
        for (i, &t) in vocab_map.iter().enumerate() {
            if t >= 0 && (t as usize) < pen_rev.len() {
                pen_rev[t as usize] = i as i32;
            }
        }
        let mtp = match mtp_load {
            Some(l) => {
                let m = mtp::Mtp::new(l, cap, o.kv_cache, vocab_a)?;
                eprintln!("MTP head: up to {kmax} drafts per cycle ({:.2} GB)", m.bytes() as f64 / 1e9);
                Some(m)
            }
            None => None,
        };
        // identity of the model for persisted conversations (context/swap.rs)
        let model_id = swap::model_identity(&wd, &store_dir, mtp.as_ref().map(|_| mtp_path.as_path()));
        let mut e = Engine {
            ev: (Event::new()?, Event::new()?),
            prof: std::cell::RefCell::new(None),
            side: vec![
                crate::device::cuda::Stream::new()?,
                crate::device::cuda::Stream::new()?,
                crate::device::cuda::Stream::new()?,
            ],
            fork_ev: Event::new()?,
            join_ev: vec![Event::new()?, Event::new()?, Event::new()?],
            cur: std::cell::Cell::new(0),
            gm: std::cell::Cell::new(false),
            qmv_direct: std::env::var("MICRINF_QMV_STAGED").map(|v| v != "1").unwrap_or(true),
            pf: None,
            kv_el: if elastic {
                Some(KvElastic { arenas: kv_arenas, groups: kv_groups, tokens: 0, peak: (0, 0) })
            } else {
                None
            },
            off: match host {
                Some(h) => Some(Off {
                    _host: h,
                    layers: Vec::new(),
                    shared: crate::offload::offload::OffShared::new()?,
                    _cpu: None,
                    yielded: 0,
                    yield_peak: 0,
                    opts: crate::offload::offload::OffloadOpts::from_env(),
                    resident: off_resident,
                    staging: DevBuf::new(256)?,
                    staging_rec: 0,
                    staging_slots: 0,
                    round_table: DevBuf::zeroed(256 * 8)?,
                    pf_cpu: None,
                    pf_copy: None,
                    pf_freq: std::cell::RefCell::new(vec![0; 256 * cfg.layers]),
                    routed: 0,
                    next_rebalance: REBALANCE_FIRST,
                    rebalanced: (0, 0),
                }),
                None => None,
            },
            concurrent: o.concurrent && std::env::var("MICRINF_CUDA_CONCURRENT").map(|v| v != "0").unwrap_or(true),
            inp_h: HostBuf::new(INP_BYTES)?,
            out_h: HostBuf::new(BM * 8)?,
            cuda,
            cfg,
            st,
            _arena: arena,
            lm8,
            lm1h,
            lm1t,
            lm_xr: DevBuf::new(2 * 64 * H * 4)?,
            tr_xr: DevBuf::new(4 * TR_XR_STREAM * 2)?,
            pf_top: std::env::var("MICRINF_OFFLOAD_PF").ok().and_then(|v| v.parse().ok()).unwrap_or(8),
            pf_max: std::env::var("MICRINF_OFFLOAD_PF_MAX").ok().and_then(|v| v.parse().ok()).unwrap_or(1),
            pf_list: DevBuf::zeroed(2048)?,
            ng_ctl: crate::device::cuda::HostBuf::mapped(256, true)?,
            ng_row: crate::device::cuda::HostBuf::mapped(H * 2, true)?,
            ng_seq: 0,
            ng_defer: std::env::var("MICRINF_NG_DEFER").map(|v| v != "0").unwrap_or(true),
            pf_x: DevBuf::zeroed(H * 2)?,
            pf_fork: Event::new()?,
            pf_done: Event::new()?,
            pf_pending: std::cell::Cell::new(false),
            lm_same_signs,
            mixer,
            layers,
            state,
            act,
            ngram,
            vocab_map,
            capacity: cap,
            kv: o.kv_cache,
            pos: 0,
            scur: 0,
            ccur: 0,
            nds,
            ncs,
            kmax,
            spec: None,
            mtp,
            vocab_a,
            graphs: HashMap::new(),
            use_graph: o.icb,
            pen_h,
            pen_dirty: true,
            pen_on: false,
            pen_rev,
            scr_h: [0; SCR_HEAD],
            scr_dirty: false,
            text: o.token_bytes.clone(),
            script: None,
            foreign: false,
            guard: head::Guard::new(pen_words),
            plan: pplan.clone(),
            policy_in: Some((gpu.clone(), free0, sizes.clone(), req.clone())),
            plan_note: (ram_why.clone(), o.capacity_auto),
            hw: hw.clone(),
            batch: None,
            seqs: seq::Seqs::one(),
            swap: swap::SwapState::new(o.cache_dir.as_deref(), model_id),
            kvp: None,
            kv_cap: cap,
        };
        // offload (10 GB class GPUs): smaller prefill chunks and no FP16 weight copies (prefill dequantizes per GEMM)
        let rows = match std::env::var("MICRINF_PREFILL_ROWS").ok().and_then(|v| v.parse::<usize>().ok()) {
            Some(r) => r,
            None => pplan.pf_rows,
        };
        if rows > 0 {
            e.pf = e.new_prefill(rows)?;
        }
        if e.off.is_some() {
            // the first KV step is backed before the slots take the rest of the VRAM
            e.kv_need(KV_STEP)?;
            e.offload_init()?;
        }
        let tw = Instant::now();
        e.step(0)?;
        e.reset();
        // the first cuBLAS calls load their kernel libraries (~80 ms of GPU idle in the first prompt): a short dummy
        // prefill at start-up (MICRINF_PF_WARMUP rows, 0 = off)
        let wu: usize = std::env::var("MICRINF_PF_WARMUP")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(if e.off.is_some() { 16 } else { 512 });
        if e.pf.is_some() && wu > 4 {
            let ids = vec![e.cfg.eos as u32; wu.min(e.capacity)];
            e.prefill_chunked(&ids, &mut |_, _| {}, &|| false)?;
            e.reset();
        }
        e.ngram.resident_hits = 0;
        e.ngram.ssd_reads = 0;
        e.ngram.ssd_ns = 0;
        // (development: MICRINF_KV_PAGES=N runs every pass through a paged pool of N sequences)
        if let Some(n) = std::env::var("MICRINF_KV_PAGES").ok().and_then(|v| v.parse::<usize>().ok()) {
            e.kv_pages_init(n)?;
        }
        e.record_plan(&ram_why, o.capacity_auto);
        let (free, total) = e.cuda.mem_info()?;
        eprintln!(
            "warm-up step {:.2} s; engine ready in {:.1} s (device memory free {:.1} / {:.1} GB)",
            tw.elapsed().as_secs_f64(),
            t0.elapsed().as_secs_f64(),
            free as f64 / 1e9,
            total as f64 / 1e9
        );
        Ok(e)
    }

    /// Records the load-time decisions for `/engine/v1/status` and the TUI (hw::info "plan") and logs them.
    pub(crate) fn record_plan(&self, ram: &str, capacity_auto: bool) {
        let p = &self.plan;
        let slots = self.off.as_ref().map(|o| {
            let mut n = 0usize;
            let mut b = 0usize;
            for l in &o.layers {
                for f in 1..store::NFMT {
                    n += l.param.slots[f] as usize;
                    b += l.param.slots[f] as usize * l.param.slot_bytes[f] as usize;
                }
            }
            (n, b)
        });
        let mut summary = format!(
            "{} · context {}{} · MTP {}",
            if p.offload { "Offload" } else { "Resident" },
            self.capacity,
            if capacity_auto { " (default for this GPU)" } else { "" },
            if self.mtp.is_some() { format!("on (k={})", self.kmax) } else { "off".into() }
        );
        if let Some((n, b)) = slots {
            summary +=
                &format!(" · slot pool {:.2} GB ({n} slots; planned {:.2} GB)", b as f64 / 1e9, p.pool as f64 / 1e9);
        }
        if let Some(o) = &self.off {
            summary += &format!(" · CPU experts on {} threads", o.opts.cpu_threads);
        }
        if !ram.is_empty() {
            summary += &format!(" · {ram}");
        }
        summary += &format!(" · n-gram {}", self.ngram.describe());
        eprintln!("plan: {summary}");
        crate::device::hw::set_info(
            "plan",
            serde_json::json!({
                "strategy": if p.offload { "offload" } else { "resident" },
                "context": self.capacity,
                "context_default": capacity_auto,
                "mtp": self.mtp.is_some(),
                "mtp_drafts": self.kmax,
                "slot_pool_bytes": slots.map(|s| s.1),
                "slots": slots.map(|s| s.0),
                "pinned_store_bytes": self.off.as_ref().map(|o| o._host.bytes),
                "cold_store_bytes": self.off.as_ref().map(|o| o._host.cold_bytes),
                "cpu_threads": self.off.as_ref().map(|o| o.opts.cpu_threads),
                "cpu_trellis": crate::offload::cpu_experts::trellis_supported(),
                "prefill_rows": self.pf.as_ref().map(|p| p.rows),
                "f16_copies": p.f16_copies && self.off.is_none(),
                "ngram": self.ngram.describe(),
                "ngram_full": self.ngram.is_full(),
                "ngram_ram_bytes": self.ngram.ram_bytes(),
                "memory_locked_bytes": crate::device::mlock::stats().cpu,
                "reason": p.reason,
                "ram": ram,
                "summary": summary,
            }),
        );
    }

    /// n-gram counters since the start: rows from RAM, rows read from the SSD and their read time.
    pub fn ngram_stats(&self) -> String {
        let g = &self.ngram;
        format!(
            "n-gram: {} rows from RAM, {} from the SSD in {:.3} s ({:.1} us per row, {})",
            g.resident_hits,
            g.ssd_reads,
            g.ssd_ns as f64 / 1e9,
            if g.ssd_reads > 0 { g.ssd_ns as f64 / 1e3 / g.ssd_reads as f64 } else { 0.0 },
            g.describe()
        )
    }
}
