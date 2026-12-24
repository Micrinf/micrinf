// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//! The dense weights as the passes see them (`QLin`, `HLin` and the per-layer views), how the dense file is grouped for
//! the loader (plain, trellis-coded, run directly from the codes), and the embedding table.
use crate::run::*;

#[derive(Clone, Copy, Debug)]
pub(crate) struct QLin {
    pub(crate) w: u64,
    pub(crate) s: u64,
    pub(crate) b: u64,
    pub(crate) n: usize,
    pub(crate) k: usize,
    /// FP16 weights [n][k] (trellis-coded tensors decoded at load; no scales / biases): the `_h` kernels
    pub(crate) f16: bool,
    /// trellis codes run directly (dense_tr.cuh): bits per 128-weight segment (0: not coded); w the words, s the F32
    /// row scales, b the I8 column signs; `r1`: rows1 layout (the lm_head rescoring rows), else rows4
    pub(crate) tn: u32,
    pub(crate) r1: bool,
}

/// lm_head stage 1 from its trellis codes (lm1t kernels): words (rows4), F32 row scales, I8 column signs
pub(crate) struct Lm1t {
    pub(crate) w: DevBuf,
    pub(crate) sc: DevBuf,
    pub(crate) sg: DevBuf,
    /// bits per 128-weight segment (384 or 512)
    pub(crate) tn: i32,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct HLin {
    pub(crate) w: u64,
    pub(crate) n: usize,
    pub(crate) k: usize,
}

pub(crate) struct HyperW {
    pub(crate) norm: u64,
    pub(crate) down: QLin,
    pub(crate) up: QLin,
    pub(crate) inject: Option<HLin>,
}

pub(crate) struct LinW {
    pub(crate) qkvz: QLin,
    pub(crate) ba: HLin,
    pub(crate) conv_w: u64,
    pub(crate) alog: u64,
    pub(crate) dtb: u64,
    pub(crate) nw: u64,
    pub(crate) out: QLin,
}

pub(crate) struct AttnW {
    pub(crate) q: QLin,
    pub(crate) kv: HLin,
    pub(crate) iqk: HLin,
    pub(crate) qn: u64,
    pub(crate) kn: u64,
    pub(crate) iqn: u64,
    pub(crate) ikn: u64,
    pub(crate) o: QLin,
}

pub(crate) struct PleW {
    pub(crate) key: HLin,
    pub(crate) val: HLin,
    pub(crate) norm_key: u64,
    pub(crate) norm_query: u64,
    pub(crate) norm_conv: u64,
    pub(crate) conv_w: u64,
}

pub(crate) struct MoeW {
    /// router rows (256) + shared expert gate row + 3 zero rows, concatenated at load
    pub(crate) router: HLin,
    pub(crate) _router_buf: DevBuf,
    pub(crate) sgu: QLin,
    pub(crate) sdown: QLin,
    pub(crate) sgate: u64,
    pub(crate) ex: LayerExperts,
}

pub(crate) enum Mixer {
    Lin(LinW),
    Attn(AttnW),
}

pub(crate) struct LayerW {
    pub(crate) ple: Option<PleW>,
    pub(crate) attn_hc: HyperW,
    pub(crate) mixer: Mixer,
    pub(crate) mlp_hc: HyperW,
    pub(crate) moe: MoeW,
}

pub(crate) fn ql(arena: &DevBuf, map: &HashMap<String, (usize, Vec<usize>)>, p: &str) -> Result<QLin> {
    let g = |n: &str| map.get(n).ok_or_else(|| Error(format!("weight {n} missing")));
    let (w, shp) = g(&format!("{p}.weight"))?;
    if shp.len() == 3 && shp[2] == 2 {
        // a trellis-coded tensor decoded to FP16 at load (map shape [rows, cols, 2]: see C8_F16)
        return Ok(QLin { w: arena.at(*w), s: 0, b: 0, n: shp[0], k: shp[1], f16: true, tn: 0, r1: false });
    }
    if shp.len() == 3 && shp[2] == C8_DIRECT {
        // trellis codes run directly: the scales and signs follow in the arena ("<name>#s", "#g"), "#t" = [bits, rows1]
        let (s, _) = g(&format!("{p}.weight#s"))?;
        let (b, _) = g(&format!("{p}.weight#g"))?;
        let (_, t) = g(&format!("{p}.weight#t"))?;
        return Ok(QLin {
            w: arena.at(*w),
            s: arena.at(*s),
            b: arena.at(*b),
            n: shp[0],
            k: shp[1],
            f16: false,
            tn: t[0] as u32,
            r1: t[1] != 0,
        });
    }
    let (s, _) = g(&format!("{p}.scales"))?;
    let (b, _) = g(&format!("{p}.biases"))?;
    Ok(QLin {
        w: arena.at(*w),
        s: arena.at(*s),
        b: arena.at(*b),
        n: shp[0],
        k: shp[1] * 4,
        f16: false,
        tn: 0,
        r1: false,
    })
}

/// MICRINF_LM_HEAD=full: the global (full-vocabulary) lm_head by default.
pub fn lm_head_full_env() -> bool {
    std::env::var("MICRINF_LM_HEAD").is_ok_and(|v| v == "full")
}

/// Dense arena entries of trellis-coded tensors (weights/c8.rs): "<base>.weight" with map shape [rows, cols, C8_F16], FP16
/// [rows][cols] filled after the reads by the host decode.
pub(crate) const C8_F16: usize = 2;

/// ... and with the codes run directly: map shape [rows, cols, C8_DIRECT] (the words), plus "#s" / "#g" / "#t" entries
pub(crate) const C8_DIRECT: usize = 3;

/// Halves of one stream's scratch for the rotated rows of a multi-row qmvt pass or a qmv_mma chunk: 64 rows of K <= HC
/// (the hyper-connection down projection; K / 2 + K / 32 pairs per row).
pub(crate) const TR_XR_STREAM: usize = 64 * 2 * (HC / 2 + HC / 32);

/// Device bytes of a dense arena entry (dense_groups): the file range, or FP16 rows x cols of a coded tensor.
pub(crate) fn dense_bytes(st: &SafeTensors, t: &crate::weights::c8::Table, name: &str) -> Result<usize> {
    match name.strip_suffix(".weight").filter(|b| t.is_c8(b)) {
        Some(base) => crate::weights::c8::dense_shape(st, t, base).map(|(r, c)| r * c * 2),
        None => st.info(name).map(|i| (i.end - i.begin) as usize),
    }
}

/// A coded tensor of a dense group that runs directly from its codes.
pub(crate) struct DirectPart {
    pub base: String,
    pub tag: String,
    pub bits: usize,
    pub rows: usize,
    pub cols: usize,
    pub rows1: bool,
    /// offsets from the group's start: words, scales (F32), signs (I8)
    pub w_off: usize,
    pub s_off: usize,
    pub g_off: usize,
}

/// The hyper-connection projections (input_mix_weight_down / _up, 2 tensors per layer, 4 launches per layer) are
/// decoded to MLX-affine INT8 g128 at load and run by the INT8 kernels: their qmvt launches are latency bound (24 / 15 us
/// cold against 7.5 / 8 us for qmv8) for a quarter of the weight bytes. The down projections always (paired KL against
/// BF16: 3.8C +0.0004 [-0.0014, +0.0030]); the up projections when their trellis tensors have at most 6 bits (2.5C
/// +0.0004 [-0.0020, +0.0021]; 3.8C up only +0.0013; the 8-bit tensors of 3.8C / 5.2C would add +0.0022 / +0.0011).
/// MICRINF_HYPER_INT8=0 keeps them trellis-coded (exact codes, slower).
pub(crate) fn hyper_int8(t: &crate::weights::c8::Table, base: &str) -> bool {
    if std::env::var("MICRINF_HYPER_INT8").is_ok_and(|v| v == "0")
        || !(base.contains("hyper_connection")
            && (base.ends_with("input_mix_weight_down") || base.ends_with("input_mix_weight_up")))
    {
        return false;
    }
    base.ends_with("input_mix_weight_down") || t.dense(base).is_some_and(|(_, c)| c.n <= 768)
}

/// Dense tensors decoded to INT8 g128 at load: the hyper-connection projections.
pub(crate) fn int8_member(t: &crate::weights::c8::Table, base: &str) -> bool {
    hyper_int8(t, base)
}

/// The INT8 layout of a dense group when every member is converted: (base, rows, cols, weights, scales, biases offsets
/// from the group start) per member and the total. Weights, scales and biases of the members are contiguous (fused
/// projections).
#[allow(clippy::type_complexity)]
pub(crate) fn int8_group(
    st: &SafeTensors,
    t: &crate::weights::c8::Table,
    g: &[String],
) -> Option<(Vec<(String, usize, usize, usize, usize, usize)>, usize)> {
    let mut m = Vec::new();
    for n in g {
        let base = n.strip_suffix(".weight").filter(|b| int8_member(t, b))?;
        let (r, c) = crate::weights::c8::dense_shape(st, t, base).ok()?;
        if c % 128 != 0 || r % 4 != 0 {
            return None;
        }
        m.push((base.to_string(), r, c));
    }
    let al = |x: usize| x.div_ceil(16) * 16;
    let wsum: usize = m.iter().map(|x| al(x.1 * x.2)).sum();
    let ssum: usize = m.iter().map(|x| al(x.1 * x.2 / 64)).sum();
    let (mut w, mut sc, mut bi) = (0usize, wsum, wsum + ssum);
    let mut out = Vec::new();
    for (base, r, c) in m {
        out.push((base, r, c, w, sc, bi));
        w += al(r * c);
        sc += al(r * c / 64);
        bi += al(r * c / 64);
    }
    Some((out, wsum + 2 * ssum))
}

/// The direct layout of a dense group (every member a mul1 coded tensor of one segment size and one column count,
/// rows4; the lm_head's rescoring rows rows1): its parts and the group's bytes. None: the group is decoded to FP16
/// at load (MICRINF_DENSE_DIRECT=0 forces that).
pub(crate) fn direct_group(
    st: &SafeTensors,
    t: &crate::weights::c8::Table,
    g: &[String],
) -> Option<(Vec<DirectPart>, usize)> {
    if std::env::var("MICRINF_DENSE_DIRECT").is_ok_and(|v| v == "0") {
        return None;
    }
    let mut parts: Vec<DirectPart> = Vec::new();
    let mut off = 0usize;
    for n in g {
        let base = n.strip_suffix(".weight")?;
        if int8_member(t, base) {
            return None;
        }
        let (tag, c) = t.dense(base)?;
        let (rows, cols) = crate::weights::c8::dense_shape(st, t, base).ok()?;
        let rows1 = !c.rows4;
        let ok =
            crate::weights::c8::direct_ok(&c, rows, cols) && (!rows1 || (base.starts_with("lm_head") && cols == H));
        if !ok || parts.last().is_some_and(|p| p.bits != c.n || p.cols != cols || p.rows1 != rows1) {
            return None;
        }
        let wb = rows * cols / 128 * c.n / 8;
        if st.info(&format!("{base}.{tag}_words")).ok()?.end - st.info(&format!("{base}.{tag}_words")).ok()?.begin
            != wb as u64
        {
            return None;
        }
        parts.push(DirectPart { base: base.into(), tag, bits: c.n, rows, cols, rows1, w_off: off, s_off: 0, g_off: 0 });
        off += wb;
    }
    // a fused group (qkv + z, shared gate + up) rotates its input once: its members must share their signs
    if parts.len() > 1 {
        let sg: Vec<Vec<i8>> = parts
            .iter()
            .map(|p| crate::weights::c8::scales_signs(st, &p.base, &p.tag).map(|x| x.1))
            .collect::<Result<_>>()
            .ok()?;
        if sg.iter().any(|x| *x != sg[0]) {
            return None;
        }
    }
    off = off.div_ceil(16) * 16;
    for p in parts.iter_mut() {
        p.s_off = off;
        off += p.rows * 4;
    }
    off = off.div_ceil(16) * 16;
    for p in parts.iter_mut() {
        p.g_off = off;
        off += p.cols;
    }
    Some((parts, off))
}

/// Device bytes of a dense group (the arena's alignment is applied between groups).
pub(crate) fn group_bytes(st: &SafeTensors, t: &crate::weights::c8::Table, g: &[String]) -> Result<usize> {
    if let Some((_, total)) = direct_group(st, t, g) {
        return Ok(total);
    }
    if let Some((_, total)) = int8_group(st, t, g) {
        return Ok(total);
    }
    let mut n = 0;
    for name in g {
        n += dense_bytes(st, t, name)?;
    }
    Ok(n)
}

/// Models whose dense file holds affine INT8 tensors (`<name>.weight` with `<name>.scales`) are older editions: an
/// error naming the first such tensor.
pub(crate) fn reject_affine_int8(st: &SafeTensors, file: &std::path::Path) -> Result<()> {
    for n in st.tensors.keys() {
        if let Some(base) = n.strip_suffix(".scales").filter(|b| st.tensors.contains_key(&format!("{b}.weight"))) {
            return Err(Error(format!(
                "{}: {base} is stored as affine INT8: this model edition is no longer supported, download the current one",
                file.display()
            )));
        }
    }
    Ok(())
}

/// Every tensor of the dense file except the embedding table (read per token) and vocab_map, grouped so that the
/// fused projections (qkv + z, b + a, k + v, shared gate + up) are contiguous (as micrinf-engine's weights.rs).
///
/// A model with both heads (`lm_head` of vocabulary A, `lm_head_full`) loads the selected one only (`lm_full`).
pub(crate) fn dense_groups(st: &SafeTensors, layers: usize, lm_full: bool) -> Vec<Vec<String>> {
    // trellis-coded tensors: one FP16 "<base>.weight" entry each (its coded parts are not loaded)
    let c8t = crate::weights::c8::Table::of(st).unwrap_or_default();
    let has = |n: &str| st.tensors.contains_key(n) || n.strip_suffix(".weight").is_some_and(|b| c8t.is_c8(b));
    let mut used = std::collections::HashSet::new();
    let mut groups = Vec::new();
    let mut fuse = |parts: &[String], suffixes: &[&str], groups: &mut Vec<Vec<String>>| {
        // coded parts: their weight only
        let coded = parts.iter().all(|p| c8t.is_c8(p));
        for suf in suffixes.iter().filter(|s| !coded || **s == "weight") {
            let names: Vec<String> = parts.iter().map(|p| format!("{p}.{suf}")).collect();
            if names.iter().all(|n| has(n)) {
                for n in &names {
                    used.insert(n.clone());
                }
                groups.push(names);
            }
        }
    };
    for i in 0..layers {
        let p = format!("model.layers.{i}.");
        fuse(&[format!("{p}linear_attn.in_proj_qkv"), format!("{p}linear_attn.in_proj_z")], &["weight"], &mut groups);
        fuse(&[format!("{p}linear_attn.in_proj_b"), format!("{p}linear_attn.in_proj_a")], &["weight"], &mut groups);
        fuse(&[format!("{p}self_attn.k_proj"), format!("{p}self_attn.v_proj")], &["weight"], &mut groups);
        fuse(
            &[format!("{p}mlp.shared_expert.gate_proj"), format!("{p}mlp.shared_expert.up_proj")],
            &["weight"],
            &mut groups,
        );
    }
    let mut rest: Vec<String> = st
        .tensors
        .keys()
        .filter(|n| !c8t.is_part(n))
        .cloned()
        .chain(c8t.dense_bases().into_iter().map(|b| format!("{b}.weight")))
        .collect();
    rest.sort();
    for name in rest {
        let other_head = if lm_full { "lm_head." } else { "lm_head_full." };
        if used.contains(&name)
            || name.starts_with("model.embed_tokens.")
            || name == "vocab_map"
            || name.starts_with(other_head)
        {
            continue;
        }
        groups.push(vec![name]);
    }
    groups
}

/// The embedding table in RAM (MICRINF_EMBED_RAM=1: the model file is not read after the start, so it may live on a
/// transient file system): the fp16 rows.
pub(crate) static EMBED_RAM: std::sync::OnceLock<EmbedRam> = std::sync::OnceLock::new();

/// The trellis-coded embedding rows on the SSD (fmt2_c8 v3 "storage": "ssd"), read per token.
pub(crate) static EMBED_SSD: std::sync::OnceLock<crate::weights::c8::SsdRows> = std::sync::OnceLock::new();

pub(crate) enum EmbedRam {
    F16(Vec<u16>),
}

pub(crate) fn load_embedding_ram(st: &SafeTensors) -> Result<()> {
    let t = st.info("model.embed_tokens.weight")?;
    let mut v = vec![0u16; ((t.end - t.begin) / 2) as usize];
    st.file.read_exact_at(crate::util::as_bytes_mut(&mut v), t.begin)?;
    let _ = EMBED_RAM.set(EmbedRam::F16(v));
    Ok(())
}

/// One row of the fp16 embedding table, read from the file (or the RAM copy).
pub(crate) fn read_embedding(st: &SafeTensors, token: usize, out: &mut [u16]) -> Result<()> {
    let n = out.len();
    let oob = || Error(format!("token {token} out of the embedding table"));
    if let Some(r) = EMBED_SSD.get() {
        return r.row(token, out);
    }
    if let Some(EmbedRam::F16(v)) = EMBED_RAM.get() {
        out.copy_from_slice(v.get(token * n..(token + 1) * n).ok_or_else(oob)?);
        return Ok(());
    }
    let t = st.info("model.embed_tokens.weight")?;
    let row = 2 * n;
    if t.begin + ((token + 1) * row) as u64 > t.end {
        return Err(oob());
    }
    st.file.read_exact_at(crate::util::as_bytes_mut(out), t.begin + (token * row) as u64)?;
    Ok(())
}
