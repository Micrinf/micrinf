//! Loading the engine: weights, pipelines and buffers.

use super::*;

/// The longest a load waits for other apps to leave memory before the first GPU work (`mlock::lock_before_gpu`).
const MAKE_ROOM: std::time::Duration = std::time::Duration::from_secs(60);
/// Further tries of the warm-up step when the GPU finds too little memory.
const WARM_UP_RETRIES: u64 = 4;

impl Engine {
    /// Loads the engine. All large reads (expert banks, dense arena, n-gram resident tiers, and with
    /// `with_mtp` the MTP head weights, kept for [`Engine::take_mtp_weights`]) run as one background [`Plan`] while the
    /// pipelines and buffers are built.
    pub(crate) fn open(o: &EngineOpts, with_mtp: bool) -> Result<Engine> {
        let t0 = Instant::now();
        let gpu = Gpu::new()?;
        let wd = o.weights_dir();
        let cfg = Config::load(&wd.join("cpp-meta.txt"))?;
        if cfg.hidden != H
            || cfg.hc != NS
            || cfg.head_dim != HD
            || cfg.n_heads != NH
            || cfg.n_kv != NKV
            || cfg.top_k != PER_TOKEN
        {
            return Err(Error("unsupported model shape (engine is specialized for Qwen4-35B-A3B)".into()));
        }
        let cap = o.capacity.div_ceil(BLOCK) * BLOCK;
        let st = SafeTensors::open(&wd.join("dense-remote.safetensors"))?;
        ngram::set_nocache(&st.file); // embedding rows read per token
        let mut plan = Plan::new();
        // trellis-coded tensors of the dense file (weights/trellis.rs): a tensor with `<base>.c8_words` is never read as INT8
        let c8t = crate::qwen4::weights::trellis::C8Table::parse(&st)?.unwrap_or_default();
        // the selected lm_head (EngineOpts::lm_head): the other one's tensors are not read
        let (lmb, other) = match o.lm_head {
            LmHeadChoice::A => ("lm_head", "lm_head_full."),
            LmHeadChoice::Full => {
                if c8t.projection("lm_head_full").is_none()
                    || c8t.get("lm_head_full", crate::qwen4::weights::trellis::Tag::S1).is_none()
                {
                    return Err(Error(
                        "this model has no full-vocabulary lm_head (C5 or C8 with S1): use lm head `a`".into(),
                    ));
                }
                ("lm_head_full", "lm_head.")
            }
        };
        let groups: Vec<weights::Group> = weights::dense_groups(&st, cfg.layers)
            .into_iter()
            .filter(|g| !g.names.iter().any(|n| n.starts_with(other)))
            .collect();
        let dense_file = plan.open(&wd.join("dense-remote.safetensors"))?;
        let arena = Arena::plan(&gpu, &st, &groups, &mut plan, dense_file)?;
        let vocab_map = if o.lm_head == LmHeadChoice::Full {
            // the full head's rows are in token-id order
            (0..c8t.projection(lmb).unwrap().rows as i32).collect()
        } else {
            let tv = st.info("vocab_map")?;
            let mut v = vec![0i32; ((tv.end - tv.begin) / 4) as usize];
            std::os::unix::fs::FileExt::read_exact_at(&st.file, crate::device::gpu::bytes_of_mut(&mut v), tv.begin)?;
            v
        };
        let vocab_a = vocab_map.len();
        let c8lin = |t: &crate::qwen4::weights::trellis::TTensor| -> Result<QLin> {
            let bits = t.codec.nb / 128;
            Ok(QLin {
                w: arena.off(&t.key("words"))?,
                s: arena.off(&t.key("scales"))?,
                n: t.rows,
                k: t.cols,
                bits,
                c8: C8Lin { sg: arena.off(&t.key("signs"))?, n0: t.rows, bits2: 0, one_x: false },
            })
        };
        // (an affine INT8 / INT4 tensor `<p>.weight` + `.scales` + `.biases` is an earlier edition's)
        let earlier = |p: &str| {
            Error(format!(
                "{p}: not a trellis tensor: this model is an earlier edition, which this version no longer reads; \
                 download the model again"
            ))
        };
        let ql = |p: &str| -> Result<QLin> {
            let Some(t) = c8t.projection(p) else { return Err(earlier(p)) };
            if t.layout != crate::qwen4::weights::trellis::Layout::Rows4 {
                return Err(Error(format!("{p}: a trellis projection must be in the rows4 layout")));
            }
            c8lin(t)
        };
        // fused (rows concatenated): first part's offsets, summed rows; trellis pairs keep their own signs (back to
        // back: the second tensor's x' is rotated with the signs K further on)
        let ql2 = |p1: &str, p2: &str| -> Result<QLin> {
            let a = ql(p1)?;
            let b2 = ql(p2)?;
            let (ca, cb) = (a.c8, b2.c8);
            // (the two tensors may have different rates: the kernels take the second's bits as CK >> 4)
            let together = b2.w == a.w + a.n * a.k * a.bits / 8 && b2.s == a.s + a.n * 4 && cb.sg == ca.sg + a.k;
            if !together || a.k != b2.k {
                return Err(Error(format!("{p1} / {p2}: trellis pair not placed back to back")));
            }
            let one_x = c8t.signs_shared(p1, p2, c8t.projection(p1).unwrap().tag);
            let bits2 = if b2.bits == a.bits { 0 } else { b2.bits };
            Ok(QLin { n: a.n + b2.n, c8: C8Lin { n0: a.n, bits2, one_x, ..ca }, ..a })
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
            let (down, up) = (ql(&format!("{p}input_mix_weight_down"))?, ql(&format!("{p}input_mix_weight_up"))?);
            Ok(HyperW {
                norm: off(&format!("{p}hc_norm.weight"))?,
                down,
                up,
                inject: if comb { Some(hl(&format!("{p}block_inject_weight"))?) } else { None },
            })
        };

        // experts
        let store = wd.join("d4p-rows4");
        let index: Vec<IndexEntry> = read_index(&store.join("index.npy"))?;
        let inst3 = crate::qwen4::weights::store::check_store_json(&std::fs::read(store.join("store.json"))?, &index)?;
        let codecs = crate::qwen4::weights::store::codecs_of(&index, &inst3);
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
                    out: ql(&format!("{q}out_proj"))?,
                })
            } else {
                let q = format!("{p}self_attn.");
                Mixer::Attn(AttnW {
                    q: ql(&format!("{q}q_proj"))?,
                    kv: hl2(&format!("{q}k_proj"), &format!("{q}v_proj"))?,
                    iqk: hl(&format!("{q}indexer.index_qk_proj"))?,
                    qn: off(&format!("{q}q_norm.weight"))?,
                    kn: off(&format!("{q}k_norm.weight"))?,
                    iqn: off(&format!("{q}indexer.q_layernorm.weight"))?,
                    ikn: off(&format!("{q}indexer.k_layernorm.weight"))?,
                    o: ql(&format!("{q}o_proj"))?,
                })
            };
            let m = format!("{p}mlp.");
            let (bank, signs) = plan_layer_bank(&gpu, &index, &inst3, &mut plan, ebin, li as i32)?;
            bank_signs.push(signs);
            let special = match bank.special.as_slice() {
                [] => None,
                [e] => {
                    let rec = index.iter().find(|r| r.layer == li as i32 && r.expert == *e).unwrap();
                    if Format::of(rec.format).map(|f| f.kind) != Some(Kind::F16) {
                        return Err(Error(format!("L{li} E{e}: expert format {} not supported", rec.format)));
                    }
                    let gu = gpu.buffer_prio(2 * INTER * H * 2, crate::device::mlock::Prio::Experts)?;
                    let dn = gpu.buffer_prio(H * INTER * 2, crate::device::mlock::Prio::Experts)?;
                    // SAFETY: fresh buffers, not used before the plan ran
                    unsafe {
                        plan.add(ebin, rec.offset, gu.raw_ptr(), gu.len())?;
                        plan.add(ebin, rec.offset + (2 * INTER * H * 2) as u64, dn.raw_ptr(), dn.len())?;
                    }
                    Some(SpecialExpert { e: *e, gu, dn })
                }
                _ => return Err(Error(format!("layer {li}: more than one FP16 expert"))),
            };
            let moe = MoeW {
                router: hl(&format!("{m}gate"))?,
                sgu: ql2(&format!("{m}shared_expert.gate_proj"), &format!("{m}shared_expert.up_proj"))?,
                sdown: ql(&format!("{m}shared_expert.down_proj"))?,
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
        // lm_head: stage 2 rows (INT8, or trellis rows1) and the trellis stage 1 (the `s1` tensor)
        let lm8 = match c8t.projection(lmb) {
            Some(t) if t.layout == crate::qwen4::weights::trellis::Layout::Rows1 => c8lin(t)?,
            Some(_) => return Err(Error("lm_head.c8: the rescoring rows must be in the rows1 layout".into())),
            None => return Err(earlier(lmb)),
        };
        check_vocab_a(vocab_a, lm8.n)?;
        if lm8.k != H {
            return Err(Error(format!("{lmb}: {} columns, expected {H}", lm8.k)));
        }
        let Some(lm_s1) = c8t.get(lmb, crate::qwen4::weights::trellis::Tag::S1).map(c8lin).transpose()? else {
            return Err(Error(
                "this model has no trellis lm_head stage 1 (lm_head.s1): it is an earlier edition, which this version \
                 no longer reads; download the model again"
                    .into(),
            ));
        };
        if lm_s1.n != vocab_a || lm_s1.k != H {
            return Err(Error(format!("lm_head.s1: {}x{} (expected {vocab_a}x{H})", lm_s1.n, lm_s1.k)));
        }
        // one rotation of the final hidden state serves both stages when their signs agree
        let lm_share = match (c8t.get(lmb, crate::qwen4::weights::trellis::Tag::S1), c8t.projection(lmb)) {
            (Some(a), Some(b2)) => {
                let read = |t: &crate::qwen4::weights::trellis::TTensor| -> Result<Vec<u8>> {
                    let i = st.info(&t.key("signs"))?;
                    let mut v = vec![0u8; (i.end - i.begin) as usize];
                    std::os::unix::fs::FileExt::read_exact_at(&st.file, &mut v, i.begin)?;
                    Ok(v)
                };
                read(a)? == read(b2)?
            }
            _ => false,
        };
        let ngram = NGram::new(&cfg, ngram::Store::locate(&cfg, &wd)?, &mut plan)?;
        let mtp_path = wd.join("mtp/mtp-int8.safetensors");
        let mtp_w = match with_mtp && mtp_path.exists() {
            true => Some(MtpWeights::plan(&gpu, &mtp_path, &mut plan)?),
            false => None,
        };
        let plan_bytes = plan.bytes();
        let loading = plan.start();
        // ask for residency of the weight buffers now, while they are being filled: requested after the reads (at the
        // warm-up step) it cost 2.5-10 s on a loaded 32 GB machine, now ~0.3 s here + ~0.2 s at the warm-up
        // Before that, lock the buffers step by step: a request for all of them at once leaves macOS no time to move
        // other apps out, and the reads then compete with them for the same memory.
        let tl = Instant::now();
        let locked = crate::device::mlock::lock_before_gpu(MAKE_ROOM);
        eprintln!("{:.2} GB locked during the reads in {:.2} s", locked as f64 / 1e9, tl.elapsed().as_secs_f64());
        gpu.sync_residency();

        // ---------------------------------------------------------------- pipelines
        let mut reg = Reg::default();
        let add_hl = |reg: &mut Reg, l: &HLin, gate: bool| {
            if !gate && a1f16_fits(l.k, l.n) {
                reg.add("dense_int8_matvec_rows_nax", t_a1q8_kn(l.k, l.n, 0, 0, 1), &[]);
                if a1f16_alu(1) {
                    reg.add("dense_int8_matvec_rows", t_a1q8a_kn(l.k, l.n, 0, 0, 1), &[]);
                }
            } else {
                reg.add("dense_fp16_matvec", t_gemv(l.n, l.k, gate), &[]);
            }
        };
        let hyper_regs = |reg: &mut Reg, h: &HyperW| {
            reg.add_hyper(h);
            if let Some(inj) = &h.inject {
                reg.add("hyper_inject_matvec", t_gemv_hn(inj.n, inj.k, false), &[]);
                reg.add("hyper_inject_matvec", t_gemv_hn(inj.n, inj.k, true), &[]);
            }
        };
        reg.add("hyper_rms", t_rms(H, H, H, NS), &[]);
        reg.add("hyper_embed", vec![("H", i(H as i64)), ("NS", i(NS as i64))], &[]);
        for l in &layers {
            hyper_regs(&mut reg, &l.attn_hc);
            hyper_regs(&mut reg, &l.mlp_hc);
            if let Some(p) = &l.ple {
                add_hl(&mut reg, &p.key, false);
                add_hl(&mut reg, &p.val, false);
            }
            match &l.mixer {
                Mixer::Lin(w) => {
                    reg.add_ql(&w.qkvz);
                    add_hl(&mut reg, &w.ba, false);
                    reg.add_inject(&w.out);
                }
                Mixer::Attn(w) => {
                    reg.add_ql(&w.q);
                    add_hl(&mut reg, &w.kv, false);
                    add_hl(&mut reg, &w.iqk, false);
                    reg.add_inject(&w.o);
                }
            }
            add_hl(&mut reg, &l.moe.router, false);
            reg.add("dense_fp16_matvec", t_gemv_rz(l.moe.router.n, l.moe.router.k), &[]);
            reg.add_ql(&l.moe.sgu);
            reg.add_swiglu(&l.moe.sdown);
            if let Some(_sp) = &l.moe.special {
                reg.add("dense_fp16_matvec", t_gemv(2 * INTER, H, true), &[]);
                reg.add("dense_fp16_matvec", t_gemv(H, INTER, true), &[]);
            }
        }
        hyper_regs(&mut reg, &mixer);
        reg.add_lm(&lm_s1, &lm8, vocab_a.div_ceil(BLOCK) * TOPK);
        reg.add("experts_shared_gate_dot", t_dot(0), &[]);
        reg.add("experts_hadamard_sin", vec![("RZ", b(false))], &[]);
        reg.add("experts_hadamard_sin", vec![("RZ", b(true))], &[]);
        reg.add("experts_shared_gate_dot", t_dot(8), &[]);
        reg.add("experts_router_topk", t_router(), &[]);
        reg.add("experts_up", t_exp_a(), &[]);
        reg.add("experts_down", t_exp_b(), &[]);
        reg.add("experts_up_verify", vec![("RP", i(EXP_RP as i64))], &[]);
        reg.add("experts_down_verify", vec![("RB", i(EXP_RB as i64))], &[]);
        // verify passes of 2.. rows grouped by expert (from XTILE_MIN rows: expert tiles)
        for r in 2..XTILE_MIN as i64 {
            reg.add("experts_up_grouped_verify", t_exp_ag(r as usize), &[]);
            reg.add("experts_down_grouped_verify", t_exp_bg(r as usize), &[]);
        }
        reg.add("experts_down_input_verify", vec![], &[]);
        // expert tiles of grouped verify passes (column tiles)
        reg.add("experts_up_tiles_verify", vec![("RP", i(EXP_RP as i64))], &[]);
        reg.add("experts_down_tiles_verify", vec![("RB", i(EXP_RB as i64))], &[]);
        for r in GROUPED_MIN..=verify::TMAX {
            if let Some(c) = xcfg(r) {
                reg.add("experts_tiles_verify", t_xgroup(r, c), &[]);
            }
        }
        reg.add("experts_swiglu_fp16", vec![("I", i(INTER as i64))], &[]);
        reg.add(
            "experts_combine",
            vec![("H", i(H as i64)), ("NS", i(NS as i64)), ("KE", i(PER_TOKEN as i64)), ("SP", b(false))],
            &[],
        );
        reg.add(
            "experts_combine",
            vec![("H", i(H as i64)), ("NS", i(NS as i64)), ("KE", i(PER_TOKEN as i64)), ("SP", b(true))],
            &[],
        );
        reg.add("deltanet_step", t_delta(), &["prm"]);
        for (src, targs) in cap_kernels(cap, o.kv_cache) {
            reg.add(src, targs, &[]);
        }
        reg.add("attention_indexer_group_key", t_group_key(), &[]);
        reg.add("attention_indexer_query", vec![("ID", i(ID as i64)), ("RD", i(RD as i64))], &[]);
        reg.add("attention_join_gate", t_attn_join(), &[]);
        reg.add("attention_indexer_select", t_idx_sel(false), &[]);
        reg.add("attention_indexer_select", t_idx_sel(true), &[]);
        reg.add("hyper_ple_gate", vec![("H", i(H as i64)), ("NS", i(NS as i64))], &[]);
        reg.add("hyper_ple_conv", vec![("HC", i(HC as i64))], &[]);
        reg.add(
            "head_block_topk",
            vec![("V", i(vocab_a as i64)), ("BLOCK", i(BLOCK as i64)), ("TOPK", i(TOPK as i64))],
            &[],
        );
        let nb = vocab_a.div_ceil(BLOCK);
        // the multi-row (verify / merged) passes' trellis kernels (decode library)
        let hyper_multi = |reg: &mut Reg, h: &HyperW| {
            reg.add_multi(&h.down, 2, false);
            reg.add_multi(&h.up, 3, false);
        };
        for l in &layers {
            hyper_multi(&mut reg, &l.attn_hc);
            hyper_multi(&mut reg, &l.mlp_hc);
            match &l.mixer {
                Mixer::Lin(w) => {
                    reg.add_multi(&w.qkvz, 0, false);
                    reg.add_multi(&w.out, 0, true);
                }
                Mixer::Attn(w) => {
                    reg.add_multi(&w.q, 0, false);
                    reg.add_multi(&w.o, 0, true);
                }
            }
            reg.add_multi(&l.moe.sgu, 0, false);
            reg.add_multi(&l.moe.sdown, 1, false);
        }
        hyper_multi(&mut reg, &mixer);
        reg.add_multi(&lm_s1, 0, false);
        reg.add_multi_lm(&lm_s1, &lm8, verify::TMAX, nb * TOPK, H);
        reg.add(
            "head_penalty_topk",
            vec![("V", i(vocab_a as i64)), ("BLOCK", i(BLOCK as i64)), ("TOPK", i(TOPK as i64))],
            &[],
        );
        reg.add("head_penalty_argmax", vec![("V", i(vocab_a as i64)), ("VP", i(vocab_a as i64))], &[]);
        let t2 = Instant::now();
        gpu.icb_pipelines.set(true);
        let pipes = specs::build_for(&gpu, &reg.insts, &codecs)?;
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
                    // capacity-sized, mostly unused rows: locked last (crate::device::mlock)
                    kc: Some(gpu.buffer_prio(2 * cap * o.kv_cache.row_bytes(), crate::device::mlock::Prio::State)?),
                    vc: Some(gpu.buffer_prio(2 * cap * o.kv_cache.row_bytes(), crate::device::mlock::Prio::State)?),
                    // raw indexer keys: a ring of IK_RING rows per sequence (crate::qwen4::context::IK_RING)
                    ik: Some(gpu.buffer_prio(
                        o.seqs.max(1) * crate::qwen4::context::IK_RING * ID * 2,
                        crate::device::mlock::Prio::State,
                    )?),
                    kg: Some(gpu.buffer_prio(cap / RATIO * ID * 2, crate::device::mlock::Prio::State)?),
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
            dn: f16b(HL)?,
            bi: f16b(8)?,
            mixed: f16b(H)?,
            xlm: f16b(2 * H)?,
            c8h: gpu.buffer(2 * HC)?,
            inj: f16b(8)?,
            qkvz: f16b(QZ)?,
            ba: f16b(2 * NV)?,
            hout: f16b(NV * DV)?,
            qg: f16b(QG_ROW)?,
            kv: f16b(KV_ROW)?,
            qk: f16b(QK_ROW)?,
            q: f16b(Q_ROW)?,
            og: f16b(Q_ROW)?,
            part: gpu.buffer(ATTN_PART_BYTES)?,
            iq: f16b(SCORE_ROWS * IQ_ROW)?,
            sc: gpu.buffer(cap / RATIO * 4)?,
            toks: gpu.buffer(RATIO * (KG + 1) * 4)?,
            rl: f16b(EXPERTS)?,
            idx: gpu.buffer(PER_TOKEN * 4 * if crate::stats::on() { cfg.layers } else { 1 })?,
            w: f16b(PER_TOKEN)?,
            xh: f16b(H)?,
            h: f16b(PER_TOKEN * INTER)?,
            y: f16b(PER_TOKEN * H)?,
            sgu: f16b(2 * INTER)?,
            sh: f16b(H)?,
            sg: f16b(8)?,
            spgu: f16b(2 * INTER)?,
            spa: f16b(INTER)?,
            spy: f16b(H)?,
            emb: f16b(H)?,
            emb_row: f16b(H)?,
            knr: f16b(HC)?,
            kn: f16b(HC)?,
            qn: f16b(HC)?,
            val: f16b(H)?,
            gv: f16b(HC)?,
            gvn: f16b(HC)?,
            ple: [f16b(PLE_STATE_ROWS * HC)?, f16b(PLE_STATE_ROWS * HC)?],
            logits: f16b(nb * BLOCK)?,
            cand: gpu.buffer(nb * TOPK * 4)?,
            out: gpu.buffer(16)?,
            prm: gpu.buffer(PRM_INTS * 4)?,
            fc: gpu.buffer_from(&fc)?,
            dprm: gpu.buffer_from(&dprm)?,
            spprm: gpu.buffer_from(&spprm)?,
            dh: gpu.buffer(16)?,
            one: gpu.buffer_from(&[1i32])?,
            counts: gpu.buffer_from(&std::array::from_fn::<i32, { SCORE_ROWS + 1 }, _>(|i| i as i32))?,
            vmap: gpu.buffer_from(&vocab_map)?,
        };
        let pidx = reg.index.clone();
        let pen = head::Penalty::new(&gpu, &vocab_map, cfg.vocab, cfg.eos, o.token_bytes.clone())?;
        let kvp = seq::KvPages::new(&gpu, cap, o.seqs.max(1))?;
        let mut e = Engine {
            loading: Some(loading),
            gpu,
            cfg,
            st: weights::DenseFile::new(st),
            arena,
            lm8,
            lm_s1,
            lm_share,
            mixer,
            layers,
            codecs,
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
            icbs: HashMap::new(),
            pf: None,
            vf: None,
            bus_src: verify::BusSrc::None,
            bus_pos: 0,
            verify_rows: verify::SMAX,
            block_min: 3,
            capture: None,
            pending_copy: std::cell::RefCell::new(Vec::new()),
            mtp_w,
            pen,
            idx_stride: if crate::stats::on() { PER_TOKEN * 4 } else { 0 },
            rope: ImageSpans::default(),
            vision_dir: micrinf_engine_common::vision::vision_in(&o.model_dir),
            vis: Vec::new(),
            tower: None,
            rows_cache: super::rows_cache::RowsCache::new(super::rows_cache::limit()),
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
        if o.prefill_rows + 4 > crate::qwen4::context::IK_RING {
            return Err(Error(format!(
                "prefill_rows {} > {} (indexer key ring)",
                o.prefill_rows,
                crate::qwen4::context::IK_RING - 4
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
        if let Some(w) = e.mtp_w.as_mut() {
            w.finish()?;
        }
        let t3 = Instant::now();
        // one throw-away step: the first command buffer that references the 20 GB of weight buffers pays the GPU
        // residency / page-table setup (seconds); do it at load instead of during the first prompt
        crate::device::mlock::lock_before_gpu(MAKE_ROOM); // what was allocated since
        let tw = Instant::now();
        let mut tries = 0;
        loop {
            let r = e.reserve(1).and_then(|_| e.step(0));
            e.release();
            match r {
                Ok(_) => break,
                // other apps still hold the memory: the weights stay read, and each try pushes the others out further
                Err(x) if tries < WARM_UP_RETRIES && x.to_string().contains("Insufficient Memory") => {
                    tries += 1;
                    eprintln!("warm-up: not enough memory yet, try {tries} of {WARM_UP_RETRIES} ({x})");
                    std::thread::sleep(std::time::Duration::from_secs(2 * tries));
                    crate::device::mlock::lock_before_gpu(MAKE_ROOM);
                }
                Err(x) => return Err(x),
            }
        }
        eprintln!("warm-up step {:.2} s", tw.elapsed().as_secs_f64());
        e.gpu.sync_residency();
        eprintln!(
            "warm-up in {:.2} s; engine ready in {:.1} s; resident set {:.2} GB",
            t3.elapsed().as_secs_f64(),
            t0.elapsed().as_secs_f64(),
            e.gpu.pinned_bytes() as f64 / 1e9
        );
        Ok(e)
    }
}
