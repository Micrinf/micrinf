//! The MTP expert store (fmt2 spec 6: `mtp/experts/`, a one-layer trellis store) on a synthetic store directory:
//! mtp::MtpStore reads and checks it (store.json, layer 0 with experts 0..255, trellis records only, one sign vector),
//! and mtp::TrellisMoe (the MTP head's MoE on the routed-expert kernels: kHadamardSin per row, kExpA with XDIV = KE,
//! kExpB over rows x KE pairs) gives every (row, expert) pair bit for bit what the base layers' decode MoE (the same
//! kernels on one row) gives, on a mix of fmt2 (mul1 and 3INST) and free-first-state formats.
//! The MTP head itself (mtp-int8.safetensors without the expert tensors) needs a real model: not covered here.
//! Run:  cargo test --release -p micrinf-engine-metal --test mtp_experts -- --nocapture
mod common;

use std::{fs::File, io::Write, path::Path};

use micrinf_engine_metal::{
    gpu::{Arg, Gpu},
    loader::Plan,
    mtp::{weights::expert_store_dir, MtpStore, TrellisMoe},
    npy::f32_to_f16,
    specs::{self, i, spec},
    store::Format,
};

const H: usize = 2048;
const I: usize = 512;
const KE: usize = 8;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn f(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32
    }
}

/// index.npy of (layer, expert, format, offset, size) records (the store's structured dtype)
fn write_index(path: &Path, recs: &[(i32, i32, i32, u64, u64)]) {
    let descr =
        "[('layer', '<i4'), ('expert', '<i4'), ('format', '<i4'), ('pad', '<i4'), ('offset', '<i8'), ('size', '<i8')]";
    let mut hdr = format!("{{'descr': {descr}, 'fortran_order': False, 'shape': ({},), }}", recs.len());
    while (10 + hdr.len() + 1) % 64 != 0 {
        hdr.push(' ');
    }
    hdr.push('\n');
    let mut b = b"\x93NUMPY\x01\x00".to_vec();
    b.extend_from_slice(&(hdr.len() as u16).to_le_bytes());
    b.extend_from_slice(hdr.as_bytes());
    for &(l, e, f, o, s) in recs {
        for v in [l, e, f, 0] {
            b.extend_from_slice(&v.to_le_bytes());
        }
        b.extend_from_slice(&o.to_le_bytes());
        b.extend_from_slice(&s.to_le_bytes());
    }
    std::fs::write(path, b).unwrap();
}

/// store.json with the rows4 layout, the fmt2 parameters and the parts of `ids` (`fmt2`: include trellis.fmt2)
fn store_json(ids: &[i32], fmt2: bool) -> String {
    let parts: Vec<String> = ids
        .iter()
        .map(|&id| {
            let b = Format::of(id).unwrap().part_bytes().unwrap();
            format!(
                r#""{id}": [["uint32", [], {}], ["uint8", [], {}], ["uint32", [], {}], ["uint8", [], {}]]"#,
                b[0], b[1], b[2], b[3]
            )
        })
        .collect();
    let f2 = r#""fmt2": {"rate_bits": [192, 256, 320, 384, 448, 512, 640, 768], "tail_biting": true, "segment": 128}"#;
    format!(
        r#"{{"trellis_layout": "rows4", "layers": 1, "experts": 256, "trellis": {{"codebook": "mul1"{}}}, "parts": {{{}}}}}"#,
        if fmt2 { format!(", {f2}") } else { String::new() },
        parts.join(", ")
    )
}

/// Format of expert e: mostly 1.5-bit fmt2 (small records), some 4-bit fmt2 (the proposed MTP rate), 6 / 5-bit fmt2
/// format 6 (2-bit free first state) and a 3INST id (2 / 3.5 bits).
fn format_of(e: usize) -> i32 {
    match e % 16 {
        1 => 109,
        2 => 126,
        3 => 6,
        4 => 192 + 8 + 4,
        _ => 64,
    }
}

/// A one-layer store of 256 experts in `dir` (random code words and scales for the experts in `live`, zeros else;
/// one set of signs).
fn write_store(dir: &Path, live: &[i32], layer: i32) {
    std::fs::create_dir_all(dir).unwrap();
    let mut r = Rng(31);
    let sgn = |r: &mut Rng, n: usize| (0..n).map(|_| if r.next() & 1 == 0 { 1u8 } else { 0xFF }).collect::<Vec<u8>>();
    let (gsign, dsign) = (sgn(&mut r, 2048), sgn(&mut r, 512));
    let mut f = File::create(dir.join("experts.bin")).unwrap();
    let (mut index, mut off) = (Vec::new(), 0u64);
    for e in 0..256 {
        let format = format_of(e);
        let fm = Format::of(format).unwrap();
        let (gu, dn) = fm.layout().unwrap();
        let mut rec = vec![0u8; fm.bytes()];
        for (m, sc, sg) in [(gu, 1e-3, &gsign), (dn, 1e-2, &dsign)] {
            if live.contains(&(e as i32)) {
                for o in (m.vals..m.scale).step_by(4) {
                    rec[o..o + 4].copy_from_slice(&(r.next() as u32).to_le_bytes());
                }
                for k in 0..m.rows {
                    rec[m.scale + 4 * k..][..4].copy_from_slice(&((0.5 + r.f()) * sc).to_le_bytes());
                }
            }
            rec[m.sign..m.sign + sg.len()].copy_from_slice(sg);
        }
        let size = rec.len() as u64;
        f.write_all(&rec).unwrap();
        let pad = size.next_multiple_of(4096) - size;
        f.write_all(&vec![0u8; pad as usize]).unwrap();
        index.push((layer, e as i32, format, off, size));
        off += size + pad;
    }
    write_index(&dir.join("index.npy"), &index);
    std::fs::write(dir.join("store.json"), store_json(&[64, 109, 126, 204], true)).unwrap();
}

fn load(gpu: &Gpu, dir: &Path) -> micrinf_engine_metal::gpu::Result<MtpStore> {
    let mut plan = Plan::new();
    let mut s = MtpStore::plan(gpu, dir, &mut plan)?;
    plan.run()?;
    s.finish()?;
    Ok(s)
}

#[test]
fn mtp_expert_store() {
    let Some(gpu) = common::gpu() else { return };
    let root = std::env::temp_dir().join(format!("micrinf-mtp-experts-{}", std::process::id()));
    let dir = root.join("mtp/experts");
    // the experts the rows pick (every format; rows share some)
    let rows: [[i32; KE]; 3] =
        [[0, 1, 2, 3, 17, 18, 19, 4], [1, 33, 2, 35, 50, 51, 0, 19], [3, 2, 1, 0, 255, 34, 35, 49]];
    let live: Vec<i32> = rows.concat();
    write_store(&dir, &live, 0);
    assert_eq!(expert_store_dir(&root.join("mtp/mtp-int8.safetensors")), Some(dir.clone()));
    assert_eq!(expert_store_dir(&root.join("nothing/mtp-int8.safetensors")), None);
    let store = load(&gpu, &dir).unwrap();
    eprintln!("MTP store: {:.0} MB, codecs {:?}", store.bytes as f64 / 1e6, store.codecs);
    assert_eq!(store.codecs.len(), 7, "1.5-bit; 4-bit; 6-bit, 5-bit; 2-bit free first state; 2, 3.5-bit 3INST");

    // the MTP pass: 3 rows x KE pairs, kernels compiled for the store's codecs
    let moe = TrellisMoe::build(&gpu, &store.codecs).unwrap();
    let mut r = Rng(7);
    let x: Vec<u16> = (0..rows.len() * H).map(|_| f32_to_f16(r.f() * 2.0 - 1.0)).collect();
    let xb = gpu.buffer_from(&x).unwrap();
    let idx = gpu.buffer_from(&live).unwrap();
    let np = live.len();
    let [xh, h, y] = [H, I, H].map(|n| gpu.buffer(np * n * 2).unwrap());
    let bk = &store.bank;
    gpu.run(|enc| moe.encode(enc, bk, Arg::from(&xb), rows.len(), Arg::from(&idx), &xh, &h, &y)).unwrap();
    let (hv, yv) = (h.to_vec::<u16>(), y.to_vec::<u16>());
    assert!(yv.iter().any(|&v| v & 0x7FFF != 0), "all-zero output");

    // reference: the base decode MoE's kernels (built for every codec), one row at a time
    let insts = [
        spec("kHadamardSin").instance(&[("RZ", specs::b(false))], &[]),
        spec("kExpA").instance(&[("RP", i(1)), ("XDIV", i(8))], &[]),
        spec("kExpB").instance(&[("RB", i(1))], &[]),
    ];
    let [had, ea, eb] = specs::build(&gpu, &insts).unwrap().try_into().ok().unwrap();
    for (ri, row) in rows.iter().enumerate() {
        let xr = gpu.buffer_from(&x[ri * H..(ri + 1) * H]).unwrap();
        let ix = gpu.buffer_from(row).unwrap();
        let [xh1, h1, y1] = [H, KE * I, KE * H].map(|n| gpu.buffer(n * 2).unwrap());
        gpu.run(|enc| {
            enc.dispatch(&had, &[Arg::from(&xr), Arg::from(&bk.sin), Arg::from(&xh1)], [128, 1, 1], [128, 1, 1])?;
            enc.barrier();
            let a = [&xh1, &ix, &bk.emap, &bk.gv, &bk.gs, &h1].map(Arg::from);
            enc.dispatch(&ea, &a, [(I / 8) * 256, KE, 1], [256, 1, 1])?;
            enc.barrier();
            let b = [&h1, &bk.sdn, &ix, &bk.dmap, &bk.dv, &bk.ds, &y1].map(Arg::from);
            enc.dispatch(&eb, &b, [(H * 4 / 256) * 256, KE, 1], [256, 1, 1])
        })
        .unwrap();
        assert_eq!(h1.to_vec::<u16>()[..], hv[ri * KE * I..(ri + 1) * KE * I], "row {ri}: gate_up + SwiGLU");
        assert_eq!(y1.to_vec::<u16>()[..], yv[ri * KE * H..(ri + 1) * KE * H], "row {ri}: down");
    }

    // refused stores: no fmt2 parameters, another layer, a non-trellis record
    std::fs::write(dir.join("store.json"), store_json(&[64, 109, 126, 204], false)).unwrap();
    assert!(load(&gpu, &dir).err().unwrap().0.contains("trellis.fmt2"));
    write_store(&dir, &[], 1);
    assert!(load(&gpu, &dir).err().unwrap().0.contains("layer 0"));
    let recs: Vec<(i32, i32, i32, u64, u64)> =
        (0..256).map(|e| if e == 5 { (0, e, 0, 0, 6291456) } else { (0, e, 64, 0, 604672) }).collect();
    write_index(&dir.join("index.npy"), &recs);
    assert!(load(&gpu, &dir).err().unwrap().0.contains("E5: format 0 records are not supported"));
    let _ = std::fs::remove_dir_all(&root);
}
