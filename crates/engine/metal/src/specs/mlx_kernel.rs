//! Wraps an MLX `fast::metal_kernel` body into a complete Metal compute kernel, the way MLX does it.

/// Wraps an MLX `fast::metal_kernel` body into a complete Metal compute kernel, the way MLX does it:
///
/// ```text
/// <header>
/// template <int C, int NW, int KB, typename OutT>
/// [[kernel]] void <name>(
///   const device uint32_t* vals [[buffer(0)]],      // inputs, in order
///   const device float* scale [[buffer(1)]],
///   device float16_t* W [[buffer(2)]],               // outputs, after the inputs
///   uint3 thread_position_in_grid [[thread_position_in_grid]]) {   // attributes the body mentions
///   <body>
/// }
/// template [[host_name("<name>")]] [[kernel]] decltype(<name><2048, 17, 4, half>) <name><2048, 17, 4, half>;
/// ```
///
/// Like MLX: an input listed in [`MlxKernel::constant`] is declared in the `constant` address space (MLX does that for
/// every input with < 8 elements, e.g. the 1-element dummy banks of the fused expert kernels and deltanet's `prm`);
/// `<input>_shape` / `_strides` / `_ndim` parameters follow their input when the body names them (none of the engine's
/// bodies do, so buffer index = position in inputs ++ outputs for all of them). Differences: element types are spelled
/// `half` / `bfloat` instead of MLX's `float16_t` / `bfloat16_t` typedefs, bool template values `true` / `false`
/// instead of `1` / `0`, attributes are matched on whole identifiers instead of substrings, and instead of MLX's whole
/// `utils.h` the library starts with [`PRELUDE`] (the only utils.h helper the bodies use is `log1p`, in deltanet_step).
///
/// Element type of a buffer or a `typename` template argument (MSL spelling).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Dtype {
    U8,
    I8,
    U16,
    I16,
    U32,
    I32,
    F16,
    BF16,
    F32,
}

impl Dtype {
    pub fn msl(self) -> &'static str {
        match self {
            Dtype::U8 => "uint8_t",
            Dtype::I8 => "int8_t",
            Dtype::U16 => "uint16_t",
            Dtype::I16 => "int16_t",
            Dtype::U32 => "uint32_t",
            Dtype::I32 => "int32_t",
            Dtype::F16 => "half",
            Dtype::BF16 => "bfloat",
            Dtype::F32 => "float",
        }
    }
    pub fn size(self) -> usize {
        match self {
            Dtype::U8 | Dtype::I8 => 1,
            Dtype::U16 | Dtype::I16 | Dtype::F16 | Dtype::BF16 => 2,
            Dtype::U32 | Dtype::I32 | Dtype::F32 => 4,
        }
    }
}

/// A template argument, as MLX's `{{"C", 2048}, {"OutT", float16}, {"TRANS", true}}`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TArg {
    Int(i64),
    Bool(bool),
    Type(Dtype),
}

/// MLX's table of Metal kernel attributes that are added to the signature when the body uses them.
const ATTRIBUTES: &[(&str, &str)] = &[
    ("dispatch_quadgroups_per_threadgroup", "uint"),
    ("dispatch_simdgroups_per_threadgroup", "uint"),
    ("dispatch_threads_per_threadgroup", "uint3"),
    ("grid_origin", "uint3"),
    ("grid_size", "uint3"),
    ("quadgroup_index_in_threadgroup", "uint"),
    ("quadgroups_per_threadgroup", "uint"),
    ("simdgroup_index_in_threadgroup", "uint"),
    ("simdgroups_per_threadgroup", "uint"),
    ("thread_execution_width", "uint"),
    ("thread_index_in_quadgroup", "uint"),
    ("thread_index_in_simdgroup", "uint"),
    ("thread_index_in_threadgroup", "uint"),
    ("thread_position_in_grid", "uint3"),
    ("thread_position_in_threadgroup", "uint3"),
    ("threadgroup_position_in_grid", "uint3"),
    ("threadgroups_per_grid", "uint3"),
    ("threads_per_grid", "uint3"),
    ("threads_per_simdgroup", "uint"),
    ("threads_per_threadgroup", "uint3"),
];

fn uses_ident(src: &str, ident: &str) -> bool {
    let is_id = |c: char| c.is_ascii_alphanumeric() || c == '_';
    src.match_indices(ident).any(|(i, _)| {
        !src[..i].chars().next_back().is_some_and(is_id) && !src[i + ident.len()..].chars().next().is_some_and(is_id)
    })
}

/// One kernel body plus its signature description (the arguments of `mx::fast::metal_kernel` and of the call).
#[derive(Clone, Debug)]
pub struct MlxKernel<'a> {
    pub name: &'a str,
    pub inputs: &'a [(&'a str, Dtype)],
    pub outputs: &'a [(&'a str, Dtype)],
    pub body: &'a str,
    /// inputs declared `const constant T*` instead of `const device T*` (MLX: inputs with fewer than 8 elements)
    pub constant: &'a [&'a str],
}

impl MlxKernel<'_> {
    /// Unique host name of one instantiation, e.g. `trellis_dequant_C2048_NW17_KB4_OutThalf`.
    pub fn host_name(&self, targs: &[(&str, TArg)]) -> String {
        let mut s = self.name.to_string();
        for (n, a) in targs {
            s.push('_');
            s.push_str(n);
            s.push_str(&targ_value(*a));
        }
        s
    }

    /// The kernel function (template + one explicit instantiation), without includes or header.
    pub fn function(&self, targs: &[(&str, TArg)]) -> String {
        let host = self.host_name(targs);
        let mut s = String::new();
        if !targs.is_empty() {
            let params: Vec<String> = targs
                .iter()
                .map(|(n, a)| match a {
                    TArg::Int(_) => format!("int {n}"),
                    TArg::Bool(_) => format!("bool {n}"),
                    TArg::Type(_) => format!("typename {n}"),
                })
                .collect();
            s += &format!("template <{}>\n", params.join(", "));
        }
        let mut args = Vec::new();
        let mut index = 0;
        for (n, t) in self.inputs {
            let space = if self.constant.contains(n) { "constant" } else { "device" };
            args.push(format!("  const {space} {}* {n} [[buffer({index})]]", t.msl()));
            index += 1;
            for (suffix, ty) in [
                ("_shape", "const constant int*"),
                ("_strides", "const constant int64_t*"),
                ("_ndim", "const constant int&"),
            ] {
                let p = format!("{n}{suffix}");
                if uses_ident(self.body, &p) {
                    args.push(format!("  {ty} {p} [[buffer({index})]]"));
                    index += 1;
                }
            }
        }
        for (n, t) in self.outputs {
            args.push(format!("  device {}* {n} [[buffer({index})]]", t.msl()));
            index += 1;
        }
        for (a, t) in ATTRIBUTES {
            if uses_ident(self.body, a) {
                args.push(format!("  {t} {a} [[{a}]]"));
            }
        }
        s += &format!("[[kernel]] void {host}(\n{}) {{\n{}\n}}\n", args.join(",\n"), self.body);
        if !targs.is_empty() {
            let vals: Vec<String> = targs.iter().map(|(_, a)| targ_value(*a)).collect();
            let inst = format!("{host}<{}>", vals.join(", "));
            s += &format!("template [[host_name(\"{host}\")]] [[kernel]] decltype({inst}) {inst};\n");
        }
        s
    }

    /// True when the body takes `<input>_shape/_strides/_ndim` buffers (then buffer index != argument position).
    pub fn has_shape_params(&self) -> bool {
        self.inputs
            .iter()
            .any(|(n, _)| ["_shape", "_strides", "_ndim"].iter().any(|s| uses_ident(self.body, &format!("{n}{s}"))))
    }
}

fn targ_value(a: TArg) -> String {
    match a {
        TArg::Int(v) => v.to_string(),
        TArg::Bool(b) => b.to_string(),
        TArg::Type(t) => t.msl().to_string(),
    }
}

/// The part of MLX's `utils.h` (prepended by MLX to every custom kernel library) that the kernel bodies rely on:
/// `log1p` (deltanet_step's softplus) verbatim, with `Limits<float>::max` spelled out, plus the dtype typedefs.
pub const PRELUDE: &str = r"#include <metal_stdlib>
using namespace metal;
typedef half float16_t;
typedef bfloat bfloat16_t;
// mlx/backend/metal/kernels/utils.h (https://docs.oracle.com/cd/E19957-01/806-3568/ncg_goldberg.html#1202)
inline float log1p(float x) {
  float xp1 = 1.0f + x;
  if (xp1 == metal::numeric_limits<float>::max()) {
    return metal::numeric_limits<float>::max();
  }
  if (xp1 == 1.0f) {
    return x;
  }
  return x * (metal::log(xp1) / (xp1 - 1.0f));
}
";

/// The sizes of the model under the names the kernels use.
fn model_sizes() -> String {
    use micrinf_engine_common::model::{H, HC, HD, ID, INTER, NS};
    [("H", H), ("HC", HC), ("NS", NS), ("HD", HD), ("ID", ID), ("INTER", INTER)]
        .map(|(name, size)| format!("#define M_{name} {size}\n"))
        .concat()
}

/// Complete library source: [`PRELUDE`], the model's sizes, the shared header (once), then any number of kernel
/// functions.
pub fn library_source(header: &str, functions: &[String]) -> String {
    let mut s = String::from(PRELUDE);
    s += &model_sizes();
    s += header;
    s.push('\n');
    for f in functions {
        s += f;
        s.push('\n');
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn signature_like_mlx() {
        const BODY: &str =
            "\n  uint c = thread_position_in_grid.x;\n  W[c] = OutT(scale[0] * float(vals[c] & ((1u << KB) - 1)));\n";
        let k = MlxKernel {
            name: "trellis_dequant",
            inputs: &[("vals", Dtype::U32), ("scale", Dtype::F32)],
            outputs: &[("W", Dtype::F16)],
            body: BODY,
            constant: &[],
        };
        let targs =
            [("C", TArg::Int(2048)), ("NW", TArg::Int(17)), ("KB", TArg::Int(4)), ("OutT", TArg::Type(Dtype::F16))];
        let f = k.function(&targs);
        assert!(f.starts_with("template <int C, int NW, int KB, typename OutT>\n[[kernel]] void trellis_dequant_C2048_NW17_KB4_OutThalf(\n"));
        assert!(f.contains("  const device uint32_t* vals [[buffer(0)]],\n  const device float* scale [[buffer(1)]],\n  device half* W [[buffer(2)]],\n  uint3 thread_position_in_grid [[thread_position_in_grid]]) {\n"));
        assert!(!f.contains("threads_per_grid"));
        assert!(f.contains(BODY));
        assert!(f.ends_with("decltype(trellis_dequant_C2048_NW17_KB4_OutThalf<2048, 17, 4, half>) trellis_dequant_C2048_NW17_KB4_OutThalf<2048, 17, 4, half>;\n"));
    }

    #[test]
    fn whole_identifier_match() {
        assert!(uses_ident("x = threads_per_threadgroup.x;", "threads_per_threadgroup"));
        assert!(!uses_ident("x = dispatch_threads_per_threadgroup.x;", "threads_per_threadgroup"));
    }
}
