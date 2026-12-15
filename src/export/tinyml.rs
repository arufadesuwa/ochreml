// OchreML TinyML Zero-Heap Edge Codegen Exporter (C99 Header & #![no_std] Rust) (*≧ω≦*)
// Generates 100% self-contained, zero-allocation (no malloc / no Vec / no std) inference code
// ready for ESP32, STM32, Arduino, and bare-metal Cortex-M / RISC-V microcontrollers.

use crate::decision_tree::TreeNode;
use crate::dit_runtime::LoadedModel;
use crate::error::{OchreError, OchreResult};
use crate::nn::sequential::SequentialLayer;
use std::fmt::Write as _;

/// Minimal static node representation shared across DecisionTree and RandomForest codegen.
#[derive(Clone, Debug)]
struct EdgeTreeNode {
    feature: i32, // -1 for leaf
    left: i32,
    right: i32,
    threshold_or_value: f32,
    prob_offset: i32, // >= 0 for classifier leaf probabilities
}

fn flatten_dt_node(
    node: &TreeNode,
    classes: Option<&[f64]>,
    nodes: &mut Vec<EdgeTreeNode>,
    probs: &mut Vec<f32>,
) -> i32 {
    let idx = nodes.len() as i32;
    match node {
        TreeNode::Leaf {
            value,
            probabilities,
        } => {
            let prob_offset = if let Some(cls_list) = classes {
                let off = probs.len() as i32;
                for &c in cls_list {
                    let p = probabilities
                        .iter()
                        .find(|&&(k, _)| (k - c).abs() < 1e-9)
                        .map(|&(_, pr)| pr as f32)
                        .unwrap_or(0.0);
                    probs.push(p);
                }
                off
            } else {
                -1
            };
            nodes.push(EdgeTreeNode {
                feature: -1,
                left: -1,
                right: -1,
                threshold_or_value: *value as f32,
                prob_offset,
            });
            idx
        }
        TreeNode::Internal {
            feature_index,
            threshold,
            left,
            right,
        } => {
            nodes.push(EdgeTreeNode {
                feature: *feature_index as i32,
                left: -1,
                right: -1,
                threshold_or_value: *threshold as f32,
                prob_offset: -1,
            });
            let l_idx = flatten_dt_node(left, classes, nodes, probs);
            let r_idx = flatten_dt_node(right, classes, nodes, probs);
            nodes[idx as usize].left = l_idx;
            nodes[idx as usize].right = r_idx;
            idx
        }
    }
}

fn sanitize_c_prefix(prefix: &str) -> String {
    let mut out: String = prefix
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect();
    if out.is_empty() || out.as_bytes()[0].is_ascii_digit() {
        out.insert_str(0, "ochreml_");
    }
    out
}

fn fmt_f32_c(v: f32) -> String {
    if !v.is_finite() {
        return "0.0f".to_string();
    }
    let s = format!("{v:.9e}");
    format!("{s}f")
}

fn fmt_f32_rs(v: f32) -> String {
    if !v.is_finite() {
        return "0.0_f32".to_string();
    }
    format!("{v:.9e}_f32")
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum EdgeAct {
    Identity,
    Relu,
    Sigmoid,
    Tanh,
    Gelu,
    Silu,
}

struct DenseLayer {
    in_dim: usize,
    out_dim: usize,
    weights_row_major: Vec<f32>, // [out_dim * in_dim]
    bias: Vec<f32>,              // [out_dim]
    act: EdgeAct,
}

fn extract_mlp_layers(
    coefs: &[crate::matrix::Matrix],
    intercepts: &[Vec<f64>],
    hidden_act_name: &str,
) -> OchreResult<Vec<DenseLayer>> {
    let hidden_act = match hidden_act_name {
        "relu" => EdgeAct::Relu,
        "tanh" => EdgeAct::Tanh,
        "logistic" => EdgeAct::Sigmoid,
        "identity" => EdgeAct::Identity,
        other => {
            return Err(OchreError::InvalidParameter(format!(
                "Unsupported MLP activation '{other}' for TinyML export ( >_< )"
            )));
        }
    };
    let mut layers = Vec::with_capacity(coefs.len());
    for (idx, (w, b)) in coefs.iter().zip(intercepts.iter()).enumerate() {
        // Sklearn/OchreML MLP coefs are stored as [in_dim, out_dim]; transpose to [out_dim, in_dim]
        let in_dim = w.rows;
        let out_dim = w.cols;
        let mut w_rm = vec![0.0f32; out_dim * in_dim];
        for r in 0..in_dim {
            for c in 0..out_dim {
                w_rm[c * in_dim + r] = w[(r, c)] as f32;
            }
        }
        let bias: Vec<f32> = b.iter().map(|&v| v as f32).collect();
        let act = if idx + 1 < coefs.len() {
            hidden_act
        } else {
            EdgeAct::Identity
        };
        layers.push(DenseLayer {
            in_dim,
            out_dim,
            weights_row_major: w_rm,
            bias,
            act,
        });
    }
    Ok(layers)
}

fn extract_sequential_layers(
    seq: &crate::nn::sequential::Sequential,
) -> OchreResult<Vec<DenseLayer>> {
    let mut layers: Vec<DenseLayer> = Vec::new();
    for layer in &seq.layers {
        match layer {
            SequentialLayer::Linear(lin) => {
                let w_f32 = lin.weight.data.clone();
                let b_f32 = match &lin.bias {
                    Some(b) => b.data.clone(),
                    None => vec![0.0f32; lin.out_features],
                };
                layers.push(DenseLayer {
                    in_dim: lin.in_features,
                    out_dim: lin.out_features,
                    weights_row_major: w_f32,
                    bias: b_f32,
                    act: EdgeAct::Identity,
                });
            }
            SequentialLayer::ReLU
            | SequentialLayer::Sigmoid
            | SequentialLayer::Tanh
            | SequentialLayer::GELU
            | SequentialLayer::SiLU => {
                let mapped = match layer {
                    SequentialLayer::ReLU => EdgeAct::Relu,
                    SequentialLayer::Sigmoid => EdgeAct::Sigmoid,
                    SequentialLayer::Tanh => EdgeAct::Tanh,
                    SequentialLayer::GELU => EdgeAct::Gelu,
                    SequentialLayer::SiLU => EdgeAct::Silu,
                    _ => EdgeAct::Identity,
                };
                if let Some(last) = layers.last_mut() {
                    last.act = mapped;
                } else {
                    return Err(OchreError::InvalidParameter(
                        "Sequential model starts with activation before Linear layer ( >_< )"
                            .to_string(),
                    ));
                }
            }
            SequentialLayer::Dropout(_) => {}
            other => {
                return Err(OchreError::InvalidParameter(format!(
                    "TinyML zero-heap export supports Linear + Activation/Dropout Sequential models; unsupported layer {:?} ( >_< )",
                    other
                )));
            }
        }
    }
    if layers.is_empty() {
        return Err(OchreError::InvalidParameter(
            "Sequential model has no Linear layers to export ( >_< )".to_string(),
        ));
    }
    Ok(layers)
}

// =========================================================================
// C99 HEADER GENERATOR
// =========================================================================

fn emit_c_f32_array(out: &mut String, name: &str, vals: &[f32]) {
    let _ = writeln!(out, "static const float {name}[{}] = {{", vals.len().max(1));
    if vals.is_empty() {
        let _ = writeln!(out, "    0.0f");
    } else {
        for chunk in vals.chunks(8) {
            out.push_str("    ");
            for (i, &v) in chunk.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                out.push_str(&fmt_f32_c(v));
            }
            out.push_str(",\n");
        }
    }
    let _ = writeln!(out, "}};\n");
}

fn emit_c_linear_or_mlp(
    prefix: &str,
    model_name: &str,
    layers: &[DenseLayer],
    classes: Option<&[f64]>,
    is_logistic: bool,
) -> String {
    let guard = format!("{}_MODEL_H", prefix.to_ascii_uppercase());
    let n_features = layers[0].in_dim;
    let raw_out = layers.last().map(|l| l.out_dim).unwrap_or(1);
    let n_outputs = match classes {
        Some(cls) if cls.len() >= 2 => cls.len(),
        _ => raw_out,
    };
    let max_width = layers
        .iter()
        .map(|l| l.in_dim.max(l.out_dim))
        .max()
        .unwrap_or(1)
        .max(n_outputs);
    let needs_math = is_logistic
        || layers.iter().any(|l| {
            matches!(
                l.act,
                EdgeAct::Sigmoid | EdgeAct::Tanh | EdgeAct::Gelu | EdgeAct::Silu
            )
        });

    let mut s = String::with_capacity(4096);
    let _ = writeln!(
        s,
        "/* Auto-generated by OchreML TinyML Zero-Heap Exporter ({model_name}) (*≧ω≦*) */"
    );
    let _ = writeln!(s, "#ifndef {guard}");
    let _ = writeln!(s, "#define {guard}\n");
    let _ = writeln!(s, "#include <stdint.h>");
    if needs_math {
        let _ = writeln!(s, "#include <math.h>");
    }
    let _ = writeln!(
        s,
        "\n#define {}_N_FEATURES {}",
        prefix.to_ascii_uppercase(),
        n_features
    );
    let _ = writeln!(
        s,
        "#define {}_N_OUTPUTS {}\n",
        prefix.to_ascii_uppercase(),
        n_outputs
    );

    for (idx, layer) in layers.iter().enumerate() {
        emit_c_f32_array(
            &mut s,
            &format!("{prefix}_w{idx}"),
            &layer.weights_row_major,
        );
        emit_c_f32_array(&mut s, &format!("{prefix}_b{idx}"), &layer.bias);
    }
    if let Some(cls) = classes {
        let cls_f32: Vec<f32> = cls.iter().map(|&v| v as f32).collect();
        emit_c_f32_array(&mut s, &format!("{prefix}_classes"), &cls_f32);
    }

    let _ = writeln!(
        s,
        "static inline void {prefix}_predict_multi(const float x[{n_features}], float out[{n_outputs}]) {{"
    );
    let _ = writeln!(s, "    float buf_a[{max_width}];");
    let _ = writeln!(s, "    float buf_b[{max_width}];");
    let _ = writeln!(
        s,
        "    for (int i = 0; i < {n_features}; ++i) {{ buf_a[i] = x[i]; }}"
    );

    for (idx, layer) in layers.iter().enumerate() {
        let (src, dst) = if idx % 2 == 0 {
            ("buf_a", "buf_b")
        } else {
            ("buf_b", "buf_a")
        };
        let _ = writeln!(s, "    for (int o = 0; o < {}; ++o) {{", layer.out_dim);
        let _ = writeln!(s, "        float acc = {prefix}_b{idx}[o];");
        let _ = writeln!(s, "        const int row = o * {};", layer.in_dim);
        let _ = writeln!(s, "        for (int j = 0; j < {}; ++j) {{", layer.in_dim);
        let _ = writeln!(s, "            acc += {prefix}_w{idx}[row + j] * {src}[j];");
        let _ = writeln!(s, "        }}");
        match layer.act {
            EdgeAct::Identity => {}
            EdgeAct::Relu => {
                let _ = writeln!(s, "        if (acc < 0.0f) {{ acc = 0.0f; }}");
            }
            EdgeAct::Sigmoid => {
                let _ = writeln!(s, "        acc = 1.0f / (1.0f + expf(-acc));");
            }
            EdgeAct::Tanh => {
                let _ = writeln!(s, "        acc = tanhf(acc);");
            }
            EdgeAct::Gelu => {
                let _ = writeln!(
                    s,
                    "        acc = 0.5f * acc * (1.0f + tanhf(0.7978845608f * (acc + 0.044715f * acc * acc * acc)));"
                );
            }
            EdgeAct::Silu => {
                let _ = writeln!(s, "        acc = acc / (1.0f + expf(-acc));");
            }
        }
        let _ = writeln!(s, "        {dst}[o] = acc;");
        let _ = writeln!(s, "    }}");
    }

    let final_buf = if layers.len() % 2 == 1 {
        "buf_b"
    } else {
        "buf_a"
    };
    if let Some(cls) = classes {
        if is_logistic {
            if cls.len() == 2 && raw_out == 1 {
                let _ = writeln!(s, "    float z = {final_buf}[0];");
                let _ = writeln!(
                    s,
                    "    float p1 = (z >= 0.0f) ? (1.0f / (1.0f + expf(-z))) : (expf(z) / (1.0f + expf(z)));"
                );
                let _ = writeln!(s, "    out[0] = 1.0f - p1;");
                let _ = writeln!(s, "    out[1] = p1;");
            } else {
                let _ = writeln!(s, "    float max_v = {final_buf}[0];");
                let _ = writeln!(
                    s,
                    "    for (int c = 1; c < {raw_out}; ++c) {{ if ({final_buf}[c] > max_v) max_v = {final_buf}[c]; }}"
                );
                let _ = writeln!(s, "    float sum_e = 0.0f;");
                let _ = writeln!(
                    s,
                    "    for (int c = 0; c < {raw_out}; ++c) {{ out[c] = expf({final_buf}[c] - max_v); sum_e += out[c]; }}"
                );
                let _ = writeln!(
                    s,
                    "    for (int c = 0; c < {raw_out}; ++c) {{ out[c] /= sum_e; }}"
                );
            }
        } else if cls.len() == 2 && raw_out == 1 {
            let _ = writeln!(s, "    out[0] = -{final_buf}[0];");
            let _ = writeln!(s, "    out[1] = {final_buf}[0];");
        } else {
            let _ = writeln!(
                s,
                "    for (int c = 0; c < {n_outputs}; ++c) {{ out[c] = {final_buf}[c]; }}"
            );
        }
    } else {
        let _ = writeln!(
            s,
            "    for (int c = 0; c < {n_outputs}; ++c) {{ out[c] = {final_buf}[c]; }}"
        );
    }
    let _ = writeln!(s, "}}\n");

    let _ = writeln!(
        s,
        "static inline float {prefix}_predict(const float x[{n_features}]) {{"
    );
    let _ = writeln!(s, "    float out[{n_outputs}];");
    let _ = writeln!(s, "    {prefix}_predict_multi(x, out);");
    if classes.is_some() {
        let _ = writeln!(s, "    int best = 0;");
        let _ = writeln!(s, "    for (int c = 1; c < {n_outputs}; ++c) {{");
        let _ = writeln!(s, "        if (out[c] > out[best]) {{ best = c; }}");
        let _ = writeln!(s, "    }}");
        let _ = writeln!(s, "    return {prefix}_classes[best];");
    } else {
        let _ = writeln!(s, "    return out[0];");
    }
    let _ = writeln!(s, "}}\n");
    let _ = writeln!(s, "#endif /* {guard} */");
    s
}

fn emit_c_trees(
    prefix: &str,
    model_name: &str,
    n_features: usize,
    nodes: &[EdgeTreeNode],
    roots: &[usize],
    probs: &[f32],
    classes: Option<&[f64]>,
) -> String {
    let guard = format!("{}_MODEL_H", prefix.to_ascii_uppercase());
    let n_outputs = classes.map(|c| c.len().max(1)).unwrap_or(1);
    let n_trees = roots.len();
    let mut s = String::with_capacity(4096);
    let _ = writeln!(
        s,
        "/* Auto-generated by OchreML TinyML Zero-Heap Exporter ({model_name}) (*≧ω≦*) */"
    );
    let _ = writeln!(s, "#ifndef {guard}");
    let _ = writeln!(s, "#define {guard}\n");
    let _ = writeln!(s, "#include <stdint.h>\n");
    let _ = writeln!(
        s,
        "#define {}_N_FEATURES {}",
        prefix.to_ascii_uppercase(),
        n_features
    );
    let _ = writeln!(
        s,
        "#define {}_N_OUTPUTS {}\n",
        prefix.to_ascii_uppercase(),
        n_outputs
    );

    let _ = writeln!(s, "typedef struct {{");
    let _ = writeln!(s, "    int32_t feature;");
    let _ = writeln!(s, "    int32_t left;");
    let _ = writeln!(s, "    int32_t right;");
    let _ = writeln!(s, "    float threshold_or_value;");
    let _ = writeln!(s, "    int32_t prob_offset;");
    let _ = writeln!(s, "}} {prefix}_node_t;\n");

    let _ = writeln!(
        s,
        "static const {prefix}_node_t {prefix}_nodes[{}] = {{",
        nodes.len().max(1)
    );
    for n in nodes {
        let _ = writeln!(
            s,
            "    {{ {}, {}, {}, {}, {} }},",
            n.feature,
            n.left,
            n.right,
            fmt_f32_c(n.threshold_or_value),
            n.prob_offset
        );
    }
    let _ = writeln!(s, "}};\n");

    let _ = writeln!(s, "static const int32_t {prefix}_roots[{n_trees}] = {{");
    out_i32_list(&mut s, &roots.iter().map(|&r| r as i32).collect::<Vec<_>>());
    let _ = writeln!(s, "}};\n");

    if let Some(cls) = classes {
        let cls_f32: Vec<f32> = cls.iter().map(|&v| v as f32).collect();
        emit_c_f32_array(&mut s, &format!("{prefix}_classes"), &cls_f32);
        emit_c_f32_array(&mut s, &format!("{prefix}_probs"), probs);
    }

    let _ = writeln!(
        s,
        "static inline void {prefix}_predict_multi(const float x[{n_features}], float out[{n_outputs}]) {{"
    );
    let _ = writeln!(
        s,
        "    for (int c = 0; c < {n_outputs}; ++c) {{ out[c] = 0.0f; }}"
    );
    let _ = writeln!(s, "    for (int t = 0; t < {n_trees}; ++t) {{");
    let _ = writeln!(s, "        int32_t idx = {prefix}_roots[t];");
    let _ = writeln!(s, "        while ({prefix}_nodes[idx].feature >= 0) {{");
    let _ = writeln!(
        s,
        "            const int32_t f = {prefix}_nodes[idx].feature;"
    );
    let _ = writeln!(
        s,
        "            idx = (x[f] <= {prefix}_nodes[idx].threshold_or_value) ? {prefix}_nodes[idx].left : {prefix}_nodes[idx].right;"
    );
    let _ = writeln!(s, "        }}");
    if classes.is_some() {
        let _ = writeln!(
            s,
            "        const int32_t off = {prefix}_nodes[idx].prob_offset;"
        );
        let _ = writeln!(s, "        for (int c = 0; c < {n_outputs}; ++c) {{");
        let _ = writeln!(s, "            out[c] += {prefix}_probs[off + c];");
        let _ = writeln!(s, "        }}");
    } else {
        let _ = writeln!(
            s,
            "        out[0] += {prefix}_nodes[idx].threshold_or_value;"
        );
    }
    let _ = writeln!(s, "    }}");
    let inv_t = fmt_f32_c(1.0 / (n_trees.max(1) as f32));
    let _ = writeln!(
        s,
        "    for (int c = 0; c < {n_outputs}; ++c) {{ out[c] *= {inv_t}; }}"
    );
    let _ = writeln!(s, "}}\n");

    let _ = writeln!(
        s,
        "static inline float {prefix}_predict(const float x[{n_features}]) {{"
    );
    let _ = writeln!(s, "    float out[{n_outputs}];");
    let _ = writeln!(s, "    {prefix}_predict_multi(x, out);");
    if classes.is_some() {
        let _ = writeln!(s, "    int best = 0;");
        let _ = writeln!(s, "    for (int c = 1; c < {n_outputs}; ++c) {{");
        let _ = writeln!(s, "        if (out[c] > out[best]) {{ best = c; }}");
        let _ = writeln!(s, "    }}");
        let _ = writeln!(s, "    return {prefix}_classes[best];");
    } else {
        let _ = writeln!(s, "    return out[0];");
    }
    let _ = writeln!(s, "}}\n");
    let _ = writeln!(s, "#endif /* {guard} */");
    s
}

fn out_i32_list(out: &mut String, vals: &[i32]) {
    for chunk in vals.chunks(12) {
        out.push_str("    ");
        for (i, &v) in chunk.iter().enumerate() {
            if i > 0 {
                out.push_str(", ");
            }
            let _ = write!(out, "{v}");
        }
        out.push_str(",\n");
    }
}

// =========================================================================
// #![no_std] RUST GENERATOR (ZERO std, ZERO alloc, ZERO libm)
// =========================================================================

const NOSTD_MATH_RS: &str = r#"
#[inline]
fn expf_nostd(x: f32) -> f32 {
    let xc = if x < -87.0_f32 {
        -87.0_f32
    } else if x > 88.0_f32 {
        88.0_f32
    } else {
        x
    };
    const INV_LN2: f32 = 1.4426950408889634_f32;
    const LN2_HI: f32 = 0.693145751953125_f32;
    const LN2_LO: f32 = 1.428606765330187e-6_f32;
    let kf = xc * INV_LN2;
    let k = if kf >= 0.0_f32 {
        (kf + 0.5_f32) as i32
    } else {
        (kf - 0.5_f32) as i32
    };
    let r = (xc - (k as f32) * LN2_HI) - (k as f32) * LN2_LO;
    let poly = 1.0_f32
        + r * (1.0_f32
            + r * (0.5_f32
                + r * (0.16666667_f32 + r * (0.041666668_f32 + r * (0.008333334_f32 + r * 0.0013888889_f32)))));
    let scale_bits = ((k + 127) as u32) << 23;
    poly * f32::from_bits(scale_bits)
}

#[inline]
#[allow(dead_code)]
fn sigmoidf_nostd(x: f32) -> f32 {
    if x >= 0.0_f32 {
        1.0_f32 / (1.0_f32 + expf_nostd(-x))
    } else {
        let e = expf_nostd(x);
        e / (1.0_f32 + e)
    }
}

#[inline]
#[allow(dead_code)]
fn tanhf_nostd(x: f32) -> f32 {
    if x > 10.0_f32 {
        return 1.0_f32;
    }
    if x < -10.0_f32 {
        return -1.0_f32;
    }
    let e2 = expf_nostd(2.0_f32 * x);
    (e2 - 1.0_f32) / (e2 + 1.0_f32)
}
"#;

fn emit_rs_f32_array(out: &mut String, name: &str, vals: &[f32]) {
    let _ = writeln!(out, "const {name}: [f32; {}] = [", vals.len().max(1));
    if vals.is_empty() {
        let _ = writeln!(out, "    0.0_f32,");
    } else {
        for chunk in vals.chunks(6) {
            out.push_str("    ");
            for &v in chunk {
                let _ = write!(out, "{}, ", fmt_f32_rs(v));
            }
            out.push('\n');
        }
    }
    let _ = writeln!(out, "];\n");
}

fn emit_rs_linear_or_mlp(
    model_name: &str,
    layers: &[DenseLayer],
    classes: Option<&[f64]>,
    is_logistic: bool,
) -> String {
    let n_features = layers[0].in_dim;
    let raw_out = layers.last().map(|l| l.out_dim).unwrap_or(1);
    let n_outputs = match classes {
        Some(cls) if cls.len() >= 2 => cls.len(),
        _ => raw_out,
    };
    let max_width = layers
        .iter()
        .map(|l| l.in_dim.max(l.out_dim))
        .max()
        .unwrap_or(1)
        .max(n_outputs);
    let needs_math = is_logistic
        || layers.iter().any(|l| {
            matches!(
                l.act,
                EdgeAct::Sigmoid | EdgeAct::Tanh | EdgeAct::Gelu | EdgeAct::Silu
            )
        });

    let mut s = String::with_capacity(4096);
    let _ = writeln!(
        s,
        "// Auto-generated by OchreML TinyML Zero-Heap Exporter ({model_name}) (*≧ω≦*)"
    );
    let _ = writeln!(s, "#![no_std]");
    let _ = writeln!(
        s,
        "#![allow(clippy::excessive_precision, clippy::needless_range_loop)]\n"
    );
    let _ = writeln!(s, "pub const N_FEATURES: usize = {n_features};");
    let _ = writeln!(s, "pub const N_OUTPUTS: usize = {n_outputs};\n");
    if needs_math {
        s.push_str(NOSTD_MATH_RS);
        s.push('\n');
    }

    for (idx, layer) in layers.iter().enumerate() {
        emit_rs_f32_array(&mut s, &format!("W{idx}"), &layer.weights_row_major);
        emit_rs_f32_array(&mut s, &format!("B{idx}"), &layer.bias);
    }
    if let Some(cls) = classes {
        let cls_f32: Vec<f32> = cls.iter().map(|&v| v as f32).collect();
        emit_rs_f32_array(&mut s, "CLASSES", &cls_f32);
    }

    let _ = writeln!(
        s,
        "pub fn predict_multi(x: &[f32; N_FEATURES], out: &mut [f32; N_OUTPUTS]) {{"
    );
    let _ = writeln!(s, "    let mut buf_a = [0.0_f32; {max_width}];");
    let _ = writeln!(s, "    let mut buf_b = [0.0_f32; {max_width}];");
    let _ = writeln!(s, "    let mut i = 0;");
    let _ = writeln!(s, "    while i < N_FEATURES {{ buf_a[i] = x[i]; i += 1; }}");

    for (idx, layer) in layers.iter().enumerate() {
        let (src, dst) = if idx % 2 == 0 {
            ("buf_a", "buf_b")
        } else {
            ("buf_b", "buf_a")
        };
        let _ = writeln!(s, "    let mut o = 0;");
        let _ = writeln!(s, "    while o < {} {{", layer.out_dim);
        let _ = writeln!(s, "        let mut acc = B{idx}[o];");
        let _ = writeln!(s, "        let row = o * {};", layer.in_dim);
        let _ = writeln!(s, "        let mut j = 0;");
        let _ = writeln!(s, "        while j < {} {{", layer.in_dim);
        let _ = writeln!(s, "            acc += W{idx}[row + j] * {src}[j];");
        let _ = writeln!(s, "            j += 1;");
        let _ = writeln!(s, "        }}");
        match layer.act {
            EdgeAct::Identity => {}
            EdgeAct::Relu => {
                let _ = writeln!(s, "        if acc < 0.0_f32 {{ acc = 0.0_f32; }}");
            }
            EdgeAct::Sigmoid => {
                let _ = writeln!(s, "        acc = sigmoidf_nostd(acc);");
            }
            EdgeAct::Tanh => {
                let _ = writeln!(s, "        acc = tanhf_nostd(acc);");
            }
            EdgeAct::Gelu => {
                let _ = writeln!(
                    s,
                    "        acc = 0.5_f32 * acc * (1.0_f32 + tanhf_nostd(0.7978845608_f32 * (acc + 0.044715_f32 * acc * acc * acc)));"
                );
            }
            EdgeAct::Silu => {
                let _ = writeln!(s, "        acc *= sigmoidf_nostd(acc);");
            }
        }
        let _ = writeln!(s, "        {dst}[o] = acc;");
        let _ = writeln!(s, "        o += 1;");
        let _ = writeln!(s, "    }}");
    }

    let final_buf = if layers.len() % 2 == 1 {
        "buf_b"
    } else {
        "buf_a"
    };
    if let Some(cls) = classes {
        if is_logistic {
            if cls.len() == 2 && raw_out == 1 {
                let _ = writeln!(s, "    let p1 = sigmoidf_nostd({final_buf}[0]);");
                let _ = writeln!(s, "    out[0] = 1.0_f32 - p1;");
                let _ = writeln!(s, "    out[1] = p1;");
            } else {
                let _ = writeln!(s, "    let mut max_v = {final_buf}[0];");
                let _ = writeln!(s, "    let mut c = 1;");
                let _ = writeln!(
                    s,
                    "    while c < {raw_out} {{ if {final_buf}[c] > max_v {{ max_v = {final_buf}[c]; }} c += 1; }}"
                );
                let _ = writeln!(s, "    let mut sum_e = 0.0_f32;");
                let _ = writeln!(s, "    c = 0;");
                let _ = writeln!(
                    s,
                    "    while c < {raw_out} {{ out[c] = expf_nostd({final_buf}[c] - max_v); sum_e += out[c]; c += 1; }}"
                );
                let _ = writeln!(s, "    c = 0;");
                let _ = writeln!(s, "    while c < {raw_out} {{ out[c] /= sum_e; c += 1; }}");
            }
        } else if cls.len() == 2 && raw_out == 1 {
            let _ = writeln!(s, "    out[0] = -{final_buf}[0];");
            let _ = writeln!(s, "    out[1] = {final_buf}[0];");
        } else {
            let _ = writeln!(s, "    let mut c = 0;");
            let _ = writeln!(
                s,
                "    while c < N_OUTPUTS {{ out[c] = {final_buf}[c]; c += 1; }}"
            );
        }
    } else {
        let _ = writeln!(s, "    let mut c = 0;");
        let _ = writeln!(
            s,
            "    while c < N_OUTPUTS {{ out[c] = {final_buf}[c]; c += 1; }}"
        );
    }
    let _ = writeln!(s, "}}\n");

    let _ = writeln!(s, "pub fn predict(x: &[f32; N_FEATURES]) -> f32 {{");
    let _ = writeln!(s, "    let mut out = [0.0_f32; N_OUTPUTS];");
    let _ = writeln!(s, "    predict_multi(x, &mut out);");
    if classes.is_some() {
        let _ = writeln!(s, "    let mut best = 0;");
        let _ = writeln!(s, "    let mut c = 1;");
        let _ = writeln!(s, "    while c < N_OUTPUTS {{");
        let _ = writeln!(s, "        if out[c] > out[best] {{ best = c; }}");
        let _ = writeln!(s, "        c += 1;");
        let _ = writeln!(s, "    }}");
        let _ = writeln!(s, "    CLASSES[best]");
    } else {
        let _ = writeln!(s, "    out[0]");
    }
    let _ = writeln!(s, "}}");
    s
}

fn emit_rs_trees(
    model_name: &str,
    n_features: usize,
    nodes: &[EdgeTreeNode],
    roots: &[usize],
    probs: &[f32],
    classes: Option<&[f64]>,
) -> String {
    let n_outputs = classes.map(|c| c.len().max(1)).unwrap_or(1);
    let n_trees = roots.len();
    let mut s = String::with_capacity(4096);
    let _ = writeln!(
        s,
        "// Auto-generated by OchreML TinyML Zero-Heap Exporter ({model_name}) (*≧ω≦*)"
    );
    let _ = writeln!(s, "#![no_std]");
    let _ = writeln!(
        s,
        "#![allow(clippy::excessive_precision, clippy::needless_range_loop)]\n"
    );
    let _ = writeln!(s, "pub const N_FEATURES: usize = {n_features};");
    let _ = writeln!(s, "pub const N_OUTPUTS: usize = {n_outputs};\n");

    let _ = writeln!(s, "struct Node {{");
    let _ = writeln!(s, "    feature: i32,");
    let _ = writeln!(s, "    left: usize,");
    let _ = writeln!(s, "    right: usize,");
    let _ = writeln!(s, "    threshold_or_value: f32,");
    let _ = writeln!(s, "    prob_offset: usize,");
    let _ = writeln!(s, "}}\n");

    let _ = writeln!(s, "const NODES: [Node; {}] = [", nodes.len().max(1));
    for n in nodes {
        let _ = writeln!(
            s,
            "    Node {{ feature: {}, left: {}, right: {}, threshold_or_value: {}, prob_offset: {} }},",
            n.feature,
            n.left.max(0),
            n.right.max(0),
            fmt_f32_rs(n.threshold_or_value),
            n.prob_offset.max(0)
        );
    }
    let _ = writeln!(s, "];\n");

    let _ = writeln!(s, "const ROOTS: [usize; {n_trees}] = [");
    for chunk in roots.chunks(12) {
        s.push_str("    ");
        for &r in chunk {
            let _ = write!(s, "{r}, ");
        }
        s.push('\n');
    }
    let _ = writeln!(s, "];\n");

    if let Some(cls) = classes {
        let cls_f32: Vec<f32> = cls.iter().map(|&v| v as f32).collect();
        emit_rs_f32_array(&mut s, "CLASSES", &cls_f32);
        emit_rs_f32_array(&mut s, "PROBS", probs);
    }

    let _ = writeln!(
        s,
        "pub fn predict_multi(x: &[f32; N_FEATURES], out: &mut [f32; N_OUTPUTS]) {{"
    );
    let _ = writeln!(s, "    let mut c = 0;");
    let _ = writeln!(s, "    while c < N_OUTPUTS {{ out[c] = 0.0_f32; c += 1; }}");
    let _ = writeln!(s, "    let mut t = 0;");
    let _ = writeln!(s, "    while t < {n_trees} {{");
    let _ = writeln!(s, "        let mut idx = ROOTS[t];");
    let _ = writeln!(s, "        while NODES[idx].feature >= 0 {{");
    let _ = writeln!(s, "            let f = NODES[idx].feature as usize;");
    let _ = writeln!(
        s,
        "            idx = if x[f] <= NODES[idx].threshold_or_value {{ NODES[idx].left }} else {{ NODES[idx].right }};"
    );
    let _ = writeln!(s, "        }}");
    if classes.is_some() {
        let _ = writeln!(s, "        let off = NODES[idx].prob_offset;");
        let _ = writeln!(s, "        let mut k = 0;");
        let _ = writeln!(
            s,
            "        while k < N_OUTPUTS {{ out[k] += PROBS[off + k]; k += 1; }}"
        );
    } else {
        let _ = writeln!(s, "        out[0] += NODES[idx].threshold_or_value;");
    }
    let _ = writeln!(s, "        t += 1;");
    let _ = writeln!(s, "    }}");
    let inv_t = fmt_f32_rs(1.0 / (n_trees.max(1) as f32));
    let _ = writeln!(s, "    c = 0;");
    let _ = writeln!(
        s,
        "    while c < N_OUTPUTS {{ out[c] *= {inv_t}; c += 1; }}"
    );
    let _ = writeln!(s, "}}\n");

    let _ = writeln!(s, "pub fn predict(x: &[f32; N_FEATURES]) -> f32 {{");
    let _ = writeln!(s, "    let mut out = [0.0_f32; N_OUTPUTS];");
    let _ = writeln!(s, "    predict_multi(x, &mut out);");
    if classes.is_some() {
        let _ = writeln!(s, "    let mut best = 0;");
        let _ = writeln!(s, "    let mut c = 1;");
        let _ = writeln!(s, "    while c < N_OUTPUTS {{");
        let _ = writeln!(s, "        if out[c] > out[best] {{ best = c; }}");
        let _ = writeln!(s, "        c += 1;");
        let _ = writeln!(s, "    }}");
        let _ = writeln!(s, "    CLASSES[best]");
    } else {
        let _ = writeln!(s, "    out[0]");
    }
    let _ = writeln!(s, "}}");
    s
}

// =========================================================================
// PUBLIC ENTRYPOINTS
// =========================================================================

enum TinyModelIr<'a> {
    Dense {
        name: &'static str,
        layers: Vec<DenseLayer>,
        classes: Option<&'a [f64]>,
        is_logistic: bool,
    },
    Trees {
        name: &'static str,
        n_features: usize,
        nodes: Vec<EdgeTreeNode>,
        roots: Vec<usize>,
        probs: Vec<f32>,
        classes: Option<&'a [f64]>,
    },
}

fn lower_to_tiny_ir(model: &LoadedModel) -> OchreResult<TinyModelIr<'_>> {
    match model {
        LoadedModel::LinearRegression(m) => {
            let n_features = m.n_features_in_.ok_or(OchreError::NotFitted)?;
            let (out_dim, weights_rm, bias) = if m.is_multi_target_ {
                let cm = m.coef_multi_.as_ref().ok_or(OchreError::NotFitted)?;
                let im = m.intercept_multi_.as_ref().ok_or(OchreError::NotFitted)?;
                (
                    cm.rows,
                    cm.data.iter().map(|&v| v as f32).collect(),
                    im.iter().map(|&v| v as f32).collect(),
                )
            } else {
                let c = m.coef_.as_ref().ok_or(OchreError::NotFitted)?;
                (
                    1,
                    c.iter().map(|&v| v as f32).collect(),
                    vec![m.intercept_.unwrap_or(0.0) as f32],
                )
            };
            Ok(TinyModelIr::Dense {
                name: "LinearRegression",
                layers: vec![DenseLayer {
                    in_dim: n_features,
                    out_dim,
                    weights_row_major: weights_rm,
                    bias,
                    act: EdgeAct::Identity,
                }],
                classes: None,
                is_logistic: false,
            })
        }
        LoadedModel::Ridge(m) => {
            let n_features = m.n_features_in_.ok_or(OchreError::NotFitted)?;
            let (out_dim, weights_rm, bias) = if m.is_multi_target_ {
                let cm = m.coef_multi_.as_ref().ok_or(OchreError::NotFitted)?;
                let im = m.intercept_multi_.as_ref().ok_or(OchreError::NotFitted)?;
                (
                    cm.rows,
                    cm.data.iter().map(|&v| v as f32).collect(),
                    im.iter().map(|&v| v as f32).collect(),
                )
            } else {
                let c = m.coef_.as_ref().ok_or(OchreError::NotFitted)?;
                (
                    1,
                    c.iter().map(|&v| v as f32).collect(),
                    vec![m.intercept_.unwrap_or(0.0) as f32],
                )
            };
            Ok(TinyModelIr::Dense {
                name: "Ridge",
                layers: vec![DenseLayer {
                    in_dim: n_features,
                    out_dim,
                    weights_row_major: weights_rm,
                    bias,
                    act: EdgeAct::Identity,
                }],
                classes: None,
                is_logistic: false,
            })
        }
        LoadedModel::RidgeClassifier(m) => {
            let n_features = m.n_features_in_.ok_or(OchreError::NotFitted)?;
            let (out_dim, weights_rm, bias) = if m.is_multiclass_ {
                let cm = m.coef_multi_.as_ref().ok_or(OchreError::NotFitted)?;
                let im = m.intercept_multi_.as_ref().ok_or(OchreError::NotFitted)?;
                (
                    cm.rows,
                    cm.data.iter().map(|&v| v as f32).collect(),
                    im.iter().map(|&v| v as f32).collect(),
                )
            } else {
                let c = m.coef_.as_ref().ok_or(OchreError::NotFitted)?;
                (
                    1,
                    c.iter().map(|&v| v as f32).collect(),
                    vec![m.intercept_.unwrap_or(0.0) as f32],
                )
            };
            Ok(TinyModelIr::Dense {
                name: "RidgeClassifier",
                layers: vec![DenseLayer {
                    in_dim: n_features,
                    out_dim,
                    weights_row_major: weights_rm,
                    bias,
                    act: EdgeAct::Identity,
                }],
                classes: Some(&m.classes_),
                is_logistic: false,
            })
        }
        LoadedModel::LogisticRegression(m) => {
            let n_features = m.n_features_in_.ok_or(OchreError::NotFitted)?;
            let cm = m.coef_multi_.as_ref().ok_or(OchreError::NotFitted)?;
            let im = m.intercept_multi_.as_ref().ok_or(OchreError::NotFitted)?;
            Ok(TinyModelIr::Dense {
                name: "LogisticRegression",
                layers: vec![DenseLayer {
                    in_dim: n_features,
                    out_dim: cm.rows,
                    weights_row_major: cm.data.iter().map(|&v| v as f32).collect(),
                    bias: im.iter().map(|&v| v as f32).collect(),
                    act: EdgeAct::Identity,
                }],
                classes: Some(&m.classes_),
                is_logistic: true,
            })
        }
        LoadedModel::DecisionTreeClassifier(m) => {
            let n_features = m.n_features_in_.ok_or(OchreError::NotFitted)?;
            let root = m.root.as_ref().ok_or(OchreError::NotFitted)?;
            let mut nodes = Vec::new();
            let mut probs = Vec::new();
            let r_idx = flatten_dt_node(root, Some(&m.classes_), &mut nodes, &mut probs) as usize;
            Ok(TinyModelIr::Trees {
                name: "DecisionTreeClassifier",
                n_features,
                nodes,
                roots: vec![r_idx],
                probs,
                classes: Some(&m.classes_),
            })
        }
        LoadedModel::DecisionTreeRegressor(m) => {
            let n_features = m.n_features_in_.ok_or(OchreError::NotFitted)?;
            let root = m.root.as_ref().ok_or(OchreError::NotFitted)?;
            let mut nodes = Vec::new();
            let mut probs = Vec::new();
            let r_idx = flatten_dt_node(root, None, &mut nodes, &mut probs) as usize;
            Ok(TinyModelIr::Trees {
                name: "DecisionTreeRegressor",
                n_features,
                nodes,
                roots: vec![r_idx],
                probs,
                classes: None,
            })
        }
        LoadedModel::RandomForestClassifier(m) => {
            let n_features = m.n_features_in().ok_or(OchreError::NotFitted)?;
            let (flat_nodes, flat_roots, flat_probs, classes) = m.export_flat_data();
            let nodes = flat_nodes
                .iter()
                .map(|n| {
                    if n.right == u32::MAX {
                        EdgeTreeNode {
                            feature: -1,
                            left: -1,
                            right: -1,
                            threshold_or_value: 0.0,
                            prob_offset: n.feature_or_offset as i32,
                        }
                    } else {
                        EdgeTreeNode {
                            feature: n.feature_or_offset as i32,
                            left: n.left as i32,
                            right: n.right as i32,
                            threshold_or_value: n.threshold as f32,
                            prob_offset: -1,
                        }
                    }
                })
                .collect();
            let probs = flat_probs.iter().map(|&v| v as f32).collect();
            Ok(TinyModelIr::Trees {
                name: "RandomForestClassifier",
                n_features,
                nodes,
                roots: flat_roots.to_vec(),
                probs,
                classes: Some(classes),
            })
        }
        LoadedModel::RandomForestRegressor(m) => {
            let n_features = m.n_features_in().ok_or(OchreError::NotFitted)?;
            let (flat_nodes, flat_roots) = m.export_flat_data();
            let nodes = flat_nodes
                .iter()
                .map(|n| {
                    if n.right == u32::MAX {
                        EdgeTreeNode {
                            feature: -1,
                            left: -1,
                            right: -1,
                            threshold_or_value: n.value_or_threshold as f32,
                            prob_offset: -1,
                        }
                    } else {
                        EdgeTreeNode {
                            feature: n.feature as i32,
                            left: n.left as i32,
                            right: n.right as i32,
                            threshold_or_value: n.value_or_threshold as f32,
                            prob_offset: -1,
                        }
                    }
                })
                .collect();
            Ok(TinyModelIr::Trees {
                name: "RandomForestRegressor",
                n_features,
                nodes,
                roots: flat_roots.to_vec(),
                probs: Vec::new(),
                classes: None,
            })
        }
        LoadedModel::MLPClassifier(m) => {
            let (coefs, intercepts) = m.coefs_and_intercepts().ok_or(OchreError::NotFitted)?;
            let classes = m.classes().ok_or(OchreError::NotFitted)?;
            let layers = extract_mlp_layers(coefs, intercepts, m.activation_name())?;
            Ok(TinyModelIr::Dense {
                name: "MLPClassifier",
                layers,
                classes: Some(classes),
                is_logistic: true,
            })
        }
        LoadedModel::MLPRegressor(m) => {
            let (coefs, intercepts) = m.coefs_and_intercepts().ok_or(OchreError::NotFitted)?;
            let layers = extract_mlp_layers(coefs, intercepts, m.activation_name())?;
            Ok(TinyModelIr::Dense {
                name: "MLPRegressor",
                layers,
                classes: None,
                is_logistic: false,
            })
        }
        LoadedModel::Sequential(seq) => {
            let layers = extract_sequential_layers(seq)?;
            Ok(TinyModelIr::Dense {
                name: "Sequential",
                layers,
                classes: None,
                is_logistic: false,
            })
        }
        other => Err(OchreError::InvalidParameter(format!(
            "Model '{}' is not supported by TinyML zero-heap exporter ( >_< )",
            other.model_name()
        ))),
    }
}

/// Exports a fitted OchreML model into a single zero-heap C99 header (`model.h`) (*≧ω≦*).
pub fn export_edge_c(model: &LoadedModel, prefix: &str) -> OchreResult<String> {
    let pfx = sanitize_c_prefix(prefix);
    match lower_to_tiny_ir(model)? {
        TinyModelIr::Dense {
            name,
            layers,
            classes,
            is_logistic,
        } => Ok(emit_c_linear_or_mlp(
            &pfx,
            name,
            &layers,
            classes,
            is_logistic,
        )),
        TinyModelIr::Trees {
            name,
            n_features,
            nodes,
            roots,
            probs,
            classes,
        } => Ok(emit_c_trees(
            &pfx, name, n_features, &nodes, &roots, &probs, classes,
        )),
    }
}

/// Exports a fitted OchreML model into a single `#![no_std]` zero-heap Rust file (`model.rs`) (＾▽＾).
pub fn export_edge_rust(model: &LoadedModel) -> OchreResult<String> {
    match lower_to_tiny_ir(model)? {
        TinyModelIr::Dense {
            name,
            layers,
            classes,
            is_logistic,
        } => Ok(emit_rs_linear_or_mlp(name, &layers, classes, is_logistic)),
        TinyModelIr::Trees {
            name,
            n_features,
            nodes,
            roots,
            probs,
            classes,
        } => Ok(emit_rs_trees(
            name, n_features, &nodes, &roots, &probs, classes,
        )),
    }
}
