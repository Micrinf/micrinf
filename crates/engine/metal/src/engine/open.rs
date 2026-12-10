//! Loading the engine: weights, pipelines and buffers.

use super::*;

impl Engine {
    /// Loads the engine. All large reads (expert banks, dense arena, n-gram resident tiers, lm4 from a file, and with
    /// `with_mtp` the MTP head weights, kept for [`Engine::take_mtp_weights`]) run as one background [`Plan`] while the
    /// pipelines and buffers are built.
    pub(crate) fn open(o: &EngineOpts, with_mtp: bool) -> Result<Engine> {
        let t0 = Instant::now();
        let gpu = Gpu::new()?;
        let wd = o.weights_dir();
        let cfg = Config::load(&wd.join("cpp-meta.txt"))?;
        if cfg.hidden != H || cfg.hc != 4 || cfg.head_dim != 256 || cfg.n_heads != 16 || cfg.n_kv != 2 || cfg.top_k != 8
        {
            return Err(Error("unsupported model shape (engine is specialized for Qwen4-35B-A3B)".into()));
        }
        let cap = o.capacity.div_ceil(BLOCK) * BLOCK;
        let st = SafeTensors::open(&wd.join("dense-remote.safetensors"))?;
        ngram::set_nocache(&st.file); // embedding rows read per token
        let mut plan = Plan::new();
        let groups = weights::dense_groups(&st, cfg.layers);
        let dense_file = plan.open(&wd.join("dense-remote.safetensors"))?;
        let arena = Arena::plan(&gpu, &st, &groups, &mut plan, dense_file)?;
        let vocab_map = {
            let tv = st.info("vocab_map")?;
            let mut v = vec![0i32; ((tv.end - tv.begin) / 4) as usize];
            std::os::unix::fs::FileExt::read_exact_at(&st.file, crate::gpu::bytes_of_mut(&mut v), tv.begin)?;
            v
        };
        let vocab_a = vocab_map.len();
        check_vocab_a(vocab_a, st.info("lm_head.weight")?.shape[0])?;

        let ql = |p: &str, bits: usize| -> Result<QLin> {
            let w = format!("{p}.weight");
            let shp = arena.shape(&w)?.to_vec();
            Ok(QLin {
                w: arena.off(&w)?,
                s: arena.off(&format!("{p}.scales"))?,
                b: arena.off(&format!("{p}.biases"))?,
                n: shp[0],
                k: shp[1] * 32 / bits,
                bits,
            })
        };
        // fused (rows concatenated): first part's offsets, summed rows
        let ql2 = |p1: &str, p2: &str| -> Result<QLin> {
            let a = ql(p1, 8)?;
            let b2 = ql(p2, 8)?;
            Ok(QLin { n: a.n + b2.n, ..a })
        };
        let hl = |p: &str| -> Result<HLin> {
            let w = format!("{p}.weight");
            let shp = arena.shape(&w)?;
            Ok(HLin { w: arena.off(&w)?, n: shp[0], k: shp[1] })
        };
        let hl2 = |p1: &str, p2: &str| -> Result<HLin> {
            let a = hl(p1)?;
            let b2 = hl(p2)?;
            Ok(HLin { n: a.n + b2.n, ..a })
        };
        let off = |n: &str| arena.off(n);
        let hyper = |p: &str, comb: bool| -> Result<HyperW> {
            Ok(HyperW {
                norm: off(&format!("{p}hc_norm.weight"))?,
                down: ql(&format!("{p}input_mix_weight_down"), 8)?,
                up: ql(&format!("{p}input_mix_weight_up"), 8)?,
                inject: if comb { Some(hl(&format!("{p}block_inject_weight"))?) } else { None },
            })
        };

        // experts
        let store = wd.join("d4p-rows4");
        {
            let js = std::fs::read_to_string(store.join("store.json"))?;
            if !js.contains("\"trellis_layout\": \"rows4\"") {
                return Err(Error("expert store is not in rows4 order".into()));
            }
        }
        let index: Vec<IndexEntry> = read_index(&store.join("index.npy"))?;
        let ebin = plan.open(&store.join("experts.bin"))?;
        let mut bank_signs = Vec::with_capacity(cfg.layers);

        let mut layers = Vec::with_capacity(cfg.layers);
        for li in 0..cfg.layers {
            let p = format!("model.layers.{li}.");
            let ple = if cfg.ple_layers.contains(&li) {
                let q = format!("{p}ple.");
                Some(PleW {
                    key: hl(&format!("{q}key_proj"))?,
                    val: hl(&format!("{q}value_proj"))?,
                    norm_key: off(&format!("{q}norm_key.weight"))?,
                    norm_query: off(&format!("{q}norm_query.weight"))?,
                    norm_conv: off(&format!("{q}norm_conv.weight"))?,
                    conv_w: off(&format!("{q}conv1d.weight"))?,
                })
            } else {
                None
            };
            let mixer = if cfg.linear[li] {
                let q = format!("{p}linear_attn.");
                Mixer::Lin(LinW {
                    qkvz: ql2(&format!("{q}in_proj_qkv"), &format!("{q}in_proj_z"))?,
                    ba: hl2(&format!("{q}in_proj_b"), &format!("{q}in_proj_a"))?,
                    conv_w: off(&format!("{q}conv1d.weight"))?,
                    alog: off(&format!("{q}A_log"))?,
                    dtb: off(&format!("{q}dt_bias"))?,
                    nw: off(&format!("{q}norm.weight"))?,
                    out: ql(&format!("{q}out_proj"), 8)?,
                })
            } else {
                let q = format!("{p}self_attn.");
                Mixer::Attn(AttnW {
                    q: ql(&format!("{q}q_proj"), 8)?,
                    kv: hl2(&format!("{q}k_proj"), &format!("{q}v_proj"))?,
                    iqk: hl(&format!("{q}indexer.index_qk_proj"))?,
                    qn: off(&format!("{q}q_norm.weight"))?,
                    kn: off(&format!("{q}k_norm.weight"))?,
                    iqn: off(&format!("{q}indexer.q_layernorm.weight"))?,
                    ikn: off(&format!("{q}indexer.k_layernorm.weight"))?,
                    o: ql(&format!("{q}o_proj"), 8)?,
                })
            };
            let m = format!("{p}mlp.");
            let (bank, signs) = plan_layer_bank(&gpu, &index, &mut plan, ebin, li as i32)?;
            bank_signs.push(signs);
            let special = match bank.special.as_slice() {
                [] => None,
                [e] => {
                    let rec = index.iter().find(|r| r.layer == li as i32 && r.expert == *e).unwrap();
                    if rec.format != 0 {
                        return Err(Error(format!("L{li} E{e}: expert format {} not supported", rec.format)));
                    }
                    let gu = gpu.buffer(2 * 512 * H * 2)?;
                    let dn = gpu.buffer(H * 512 * 2)?;
                    // SAFETY: fresh buffers, not used before the plan ran
                    unsafe {
                        plan.add(ebin, rec.offset, gu.raw_ptr(), gu.len())?;
                        plan.add(ebin, rec.offset + (2 * 512 * H * 2) as u64, dn.raw_ptr(), dn.len())?;
                    }
                    Some(SpecialExpert { e: *e, gu, dn })
                }
                _ => return Err(Error(format!("layer {li}: more than one FP16 expert"))),
            };
            let moe = MoeW {
                router: hl(&format!("{m}gate"))?,
                sgu: ql2(&format!("{m}shared_expert.gate_proj"), &format!("{m}shared_expert.up_proj"))?,
                sdown: ql(&format!("{m}shared_expert.down_proj"), 8)?,
                sgate: off(&format!("{m}shared_expert_gate.weight"))?,
                bank,
                special,
            };
            layers.push(LayerW {
                ple,
                attn_hc: hyper(&format!("{p}attn_hyper_connection."), true)?,
                mixer,
                mlp_hc: hyper(&format!("{p}mlp_hyper_connection."), true)?,
                moe,
            });
        }
        let mixer = hyper("model.hyper_connection_mixer.", false)?;
        let lm8 = ql("lm_head", 8)?;
        let ngram = NGram::new(&cfg, &wd.join("ngram-fp8"), &wd.join("ngram-tiers"), &mut plan)?;
        let mtp_path = wd.join("mtp/mtp-int8.safetensors");
        let mtp_w = match with_mtp && mtp_path.exists() {
            true => Some(MtpWeights::plan(&gpu, &mtp_path, &mut plan)?),
            false => None,
        };
        let lm4 =
            [gpu.buffer(vocab_a * H / 2)?, gpu.buffer(vocab_a * H / 128 * 2)?, gpu.buffer(vocab_a * H / 128 * 2)?];
        let lm4_src = plan_lm4(o, &wd, &lm4, &mut plan)?;
        let plan_bytes = plan.bytes();
        let loading = plan.start();
        // ask for residency of the weight buffers now, while they are being filled: requested after the reads (at the
        // warm-up step) it cost 2.5-10 s on a loaded 32 GB machine, now ~0.3 s here + ~0.2 s at the warm-up
        gpu.sync_residency();

        // ---------------------------------------------------------------- pipelines
        let mut reg = Reg::default();
        let q8a: &[&'static str] = &["qw", "qsc", "qb"];
        let q8b: &[&'static str] = &["qdw", "qds", "qdb"];
        let mut add_ql = |reg: &mut Reg, l: &QLin| reg.add("kQmv", t_qmv(l.k, l.n, l.bits), &[]);
        let add_hl = |reg: &mut Reg, l: &HLin, gate: bool| reg.add("kGemvF16", t_gemv(l.n, l.k, gate), &[]);
        let hyper_regs = |reg: &mut Reg, h: &HyperW, _add_ql: &mut dyn FnMut(&mut Reg, &QLin)| {
            reg.add("kQmvHyperDown", t_hdown(h.down.k, h.down.n), &[]);
            if let Some(inj) = &h.inject {
                reg.add("kGemvHn", t_gemv_hn(inj.n, inj.k), &[]);
            }
        };
        reg.add("kRms", t_rms(H, H, H, 4), &[]);
        reg.add("kQmvHyperUp", t_hup(true), &[]);
        reg.add("kQmvHyperUp", t_hup(false), &[]);
        reg.add("kEmbed", vec![("H", i(H as i64)), ("NS", i(4))], &[]);
        for l in &layers {
            hyper_regs(&mut reg, &l.attn_hc, &mut add_ql);
            hyper_regs(&mut reg, &l.mlp_hc, &mut add_ql);
            if let Some(p) = &l.ple {
                add_hl(&mut reg, &p.key, false);
                add_hl(&mut reg, &p.val, false);
            }
            match &l.mixer {
                Mixer::Lin(w) => {
                    add_ql(&mut reg, &w.qkvz);
                    add_hl(&mut reg, &w.ba, false);
                    reg.add("kQmvInject", t_inject(w.out.k, w.out.n), &[]);
                }
                Mixer::Attn(w) => {
                    add_ql(&mut reg, &w.q);
                    add_hl(&mut reg, &w.kv, false);
                    add_hl(&mut reg, &w.iqk, false);
                    reg.add("kQmvInject", t_inject(w.o.k, w.o.n), &[]);
                }
            }
            add_hl(&mut reg, &l.moe.router, false);
            add_ql(&mut reg, &l.moe.sgu);
            if let Some(_sp) = &l.moe.special {
                reg.add("kGemvF16", t_gemv(1024, H, true), &[]);
                reg.add("kGemvF16", t_gemv(H, 512, true), &[]);
            }
        }
        hyper_regs(&mut reg, &mixer, &mut add_ql);
        reg.add("kQmv", t_qmv(H, vocab_a, 4), &[]);
        reg.add("kQmvSwiglu", t_swiglu_qmv(), &[]);
        reg.add("kDot", vec![("K", i(H as i64)), ("OUT_SIG", b(true))], &[]);
        reg.add("kHadamardSin", vec![], &[]);
        reg.add("kRouterTopK", t_router(), &[]);
        reg.add("kExpA", t_exp_a(), q8a);
        reg.add("kExpB", t_exp_b(), q8b);
        reg.add("kVExpA", vec![("RP", i(EXP_RP as i64))], q8a);
        reg.add("kVExpB", vec![("RB", i(EXP_RB as i64))], q8b);
        reg.add("kSwiglu", vec![("I", i(512))], &[]);
        reg.add("kMoeCombine", vec![("H", i(H as i64)), ("NS", i(4)), ("KE", i(8)), ("SP", b(false))], &[]);
        reg.add("kMoeCombine", vec![("H", i(H as i64)), ("NS", i(4)), ("KE", i(8)), ("SP", b(true))], &[]);
        reg.add("kDeltaStep", t_delta(), &["prm"]);
        for (src, targs) in cap_kernels(cap, o.kv_cache) {
            reg.add(src, targs, &[]);
        }
        reg.add("kIdxGroupKey", t_group_key(), &[]);
        reg.add("kIdxQ", vec![("ID", i(128)), ("RD", i(64))], &[]);
        reg.add("kIdxScore", t_idx_score(), &[]);
        reg.add("kIdxTopk", t_topk(), &[]);
        reg.add("kPleGate", vec![("H", i(H as i64)), ("NS", i(4))], &[]);
        reg.add("kPleConv", vec![("HC", i(HC as i64))], &[]);
        reg.add(
            "kBlockTopkR",
            vec![("V", i(vocab_a as i64)), ("BLOCK", i(BLOCK as i64)), ("TOPK", i(TOPK as i64))],
            &[],
        );
        let nb = vocab_a.div_ceil(BLOCK);
        reg.add("kQ8RowsScatter", vec![("K", i(H as i64)), ("M", i((nb * TOPK) as i64))], &[]);
        reg.add("kArgmax", vec![("V", i(vocab_a as i64))], &[]);
        reg.add("kPenTopk", vec![("V", i(vocab_a as i64)), ("BLOCK", i(BLOCK as i64)), ("TOPK", i(TOPK as i64))], &[]);
        reg.add("kPenArgmax", vec![("V", i(vocab_a as i64)), ("VP", i(vocab_a as i64))], &[]);
        reg.add("kDeq8", vec![("FMA", b(false))], &[]);
        reg.add("kQuant4", vec![], &[]);
        let t2 = Instant::now();
        gpu.icb_pipelines.set(true);
        let pipes = specs::build(&gpu, &reg.insts)?;
        eprintln!("{} pipelines in {:.1} s", pipes.len(), t2.elapsed().as_secs_f64());

        // ---------------------------------------------------------------- state + activations
        let mut state = Vec::new();
        for li in 0..cfg.layers {
            if cfg.linear[li] {
                let cd = 2 * cfg.lin_nk * cfg.lin_dk + cfg.lin_nv * cfg.lin_dv;
                state.push(LayerState {
                    st: Some(gpu.buffer(cfg.lin_nv * cfg.lin_dv * cfg.lin_dk * 4)?),
                    conv: Some([gpu.buffer((cfg.conv_k - 1) * cd * 2)?, gpu.buffer((cfg.conv_k - 1) * cd * 2)?]),
                    kc: None,
                    vc: None,
                    ik: None,
                    kg: None,
                });
            } else {
                state.push(LayerState {
                    st: None,
                    conv: None,
                    // capacity-sized, mostly unused rows: locked last (crate::mlock)
                    kc: Some(gpu.buffer_prio(2 * cap * o.kv_cache.row_bytes(), crate::mlock::Prio::State)?),
                    vc: Some(gpu.buffer_prio(2 * cap * o.kv_cache.row_bytes(), crate::mlock::Prio::State)?),
                    // raw indexer keys: a ring of IK_RING rows per sequence (crate::kv::IK_RING)
                    ik: Some(gpu.buffer_prio(o.seqs.max(1) * crate::kv::IK_RING * 128 * 2, crate::mlock::Prio::State)?),
                    kg: Some(gpu.buffer_prio(cap / 4 * 128 * 2, crate::mlock::Prio::State)?),
                });
            }
        }
        let kvb = kv_bytes_per_token(o.kv_cache, false) * cap;
        eprintln!("KV cache {} ({} positions, {:.0} MiB)", o.kv_cache, cap, kvb as f64 / (1 << 20) as f64);
        let f16b = |n: usize| gpu.buffer(n * 2);
        let theta = cfg.rope_theta;
        let fc: [f32; 5] = [theta.log2(), 1.0 / (256f32).sqrt(), (H as f32).sqrt(), (128f32).sqrt(), theta];
        let inv = 1.0 / (cfg.lin_dk as f32).sqrt();
        let dprm: [f32; 3] = [cfg.eps, 1e-6 * inv * inv, inv];
        let mut spprm = vec![0i32; 2 * cfg.layers];
        for (li, l) in layers.iter().enumerate() {
            spprm[2 * li] = l.moe.special.as_ref().map(|s| s.e).unwrap_or(-1);
        }
        let act = Act {
            hx: f16b(HC)?,
            inv: gpu.buffer(16)?,
            dn: f16b(256)?,
            bi: f16b(8)?,
            mixed: f16b(H)?,
            inj: f16b(8)?,
            qkvz: f16b(12288)?,
            ba: f16b(64)?,
            hout: f16b(4096)?,
            qg: f16b(8192)?,
            kv: f16b(1024)?,
            qk: f16b(640)?,
            q: f16b(4096)?,
            og: f16b(4096)?,
            iq: f16b(512)?,
            sc: gpu.buffer(cap / 4 * 4)?,
            toks: gpu.buffer((KG * 4 + 4) * 4)?,
            rl: f16b(256)?,
            idx: gpu.buffer(8 * 4 * if crate::stats::on() { cfg.layers } else { 1 })?,
            w: f16b(8)?,
            xh: f16b(H)?,
            h: f16b(8 * 512)?,
            y: f16b(8 * H)?,
            sgu: f16b(1024)?,
            sh: f16b(H)?,
            sg: f16b(8)?,
            spgu: f16b(1024)?,
            spa: f16b(512)?,
            spy: f16b(H)?,
            emb: f16b(H)?,
            emb_row: f16b(H)?,
            knr: f16b(HC)?,
            kn: f16b(HC)?,
            qn: f16b(HC)?,
            val: f16b(H)?,
            gv: f16b(HC)?,
            gvn: f16b(HC)?,
            ple: [f16b(9 * HC)?, f16b(9 * HC)?],
            logits: f16b(nb * BLOCK)?,
            cand: gpu.buffer(nb * TOPK * 4)?,
            out: gpu.buffer(16)?,
            prm: gpu.buffer(8 * 4)?,
            fc: gpu.buffer_from(&fc)?,
            dprm: gpu.buffer_from(&dprm)?,
            spprm: gpu.buffer_from(&spprm)?,
            du: gpu.buffer(16)?,
            dh: gpu.buffer(16)?,
            qslot: gpu.buffer_from(&[-1i32; 256])?,
            vmap: gpu.buffer_from(&vocab_map)?,
        };
        let pidx = reg.index.clone();
        let pen = penalty::Penalty::new(&gpu, &vocab_map, cfg.vocab, cfg.eos, o.token_bytes.clone())?;
        let kvp = seq::KvPages::new(&gpu, cap, o.seqs.max(1))?;
        let mut e = Engine {
            loading: Some(loading),
            gpu,
            cfg,
            st,
            arena,
            lm8,
            lm4,
            mixer,
            layers,
            state,
            act,
            pipes,
            pidx,
            ngram,
            vocab_map,
            capacity: cap,
            kv: o.kv_cache,
            pos: 0,
            par: 0,
            vocab_a,
            lists: HashMap::new(),
            icbs: HashMap::new(),
            pf: None,
            vf: None,
            bus_src: verify::BusSrc::None,
            pending_copy: std::cell::RefCell::new(None),
            mtp_w,
            pen,
            idx_stride: if crate::stats::on() { 8 * 4 } else { 0 },
            slot: 0,
            parked: (0..o.seqs.max(1)).map(|_| None).collect(),
            kvp,
            mtp_kv: None,
            swapped: (0..o.seqs.max(1)).map(|_| None).collect(),
            tier: None,
            long: None,
            long_pf: None,
            long_cfg: o.long.clone(),
        };
        // more pipelines and buffers while the reads run (no GPU work)
        if o.prefill_rows + 4 > crate::kv::IK_RING {
            return Err(Error(format!(
                "prefill_rows {} > {} (indexer key ring)",
                o.prefill_rows,
                crate::kv::IK_RING - 4
            )));
        }
        if o.prefill_rows > 0 {
            e.pf = Some(e.new_prefill(o.prefill_rows)?);
        }
        if with_mtp {
            e.enable_verify()?;
        }
        let tl = Instant::now();
        let ls = e.loading.take().unwrap().wait()?;
        eprintln!(
            "weights {:.2} GB read in {:.1} s ({:.2} GB/s), waited {:.1} s for them after building pipelines and buffers",
            plan_bytes as f64 / 1e9,
            ls.seconds,
            ls.gbps(),
            tl.elapsed().as_secs_f64()
        );
        for (l, sg) in e.layers.iter().zip(bank_signs) {
            sg.finish(&l.moe.bank)?;
        }
        let t3 = Instant::now();
        let lm4_cache = lm4_cache_path(o, &wd)?;
        let ok = match lm4_src {
            Lm4Src::Model(h) => {
                let src = e.lm8_hash();
                if src == (h.src_hash, h.src_bytes) {
                    true
                } else {
                    eprintln!(
                        "warning: {} was derived from a different lm_head; not used",
                        wd.join(lm4::FILE).display()
                    );
                    false
                }
            }
            Lm4Src::Cache => true,
            Lm4Src::None => false,
        };
        let cached = ok
            || match &lm4_cache {
                Some(p) => e.load_lm4(p).unwrap_or(false),
                None => false,
            };
        if !cached {
            e.build_lm4()?;
            if let Some(p) = &lm4_cache {
                if let Err(err) = e.save_lm4(p) {
                    eprintln!("warning: lm4 cache {} not written: {err}", p.display());
                }
            }
        }
        // one throw-away step: the first command buffer that references the 20 GB of weight buffers pays the GPU
        // residency / page-table setup (seconds); do it at load instead of during the first prompt
        let tw = Instant::now();
        e.reserve(1)?;
        e.step(0)?;
        e.release();
        eprintln!("warm-up step {:.2} s", tw.elapsed().as_secs_f64());
        e.gpu.sync_residency();
        eprintln!(
            "lm4 (4-bit copy of lm_head: {}) + warm-up in {:.2} s; engine ready in {:.1} s; resident set {:.2} GB",
            match (lm4_src, ok, cached) {
                (Lm4Src::Model(_), true, _) => "model file",
                (_, _, true) => "cache",
                _ => "built on the GPU",
            },
            t3.elapsed().as_secs_f64(),
            t0.elapsed().as_secs_f64(),
            e.gpu.pinned_bytes() as f64 / 1e9
        );
        Ok(e)
    }
}
