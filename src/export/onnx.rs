// OchreML Pure-Rust Zero-Dependency ONNX Exporter (IR v8, Opset 15+ & ai.onnx.ml Opset 3) (*≧ω≦*)
// Exports LinearRegression, Ridge, LogisticRegression, DecisionTree, RandomForest, MLP,
// and nn::Sequential (Linear + activations) to valid .onnx ModelProto binaries without external crates.

use crate::decision_tree::TreeNode;
use crate::dit_runtime::LoadedModel;
use crate::error::{OchreError, OchreResult};
use crate::export::protobuf::{ProtoWriter, WireValue, parse_wire_fields};
use crate::nn::sequential::SequentialLayer;

const ONNX_IR_VERSION: i64 = 8;
const ONNX_TENSOR_FLOAT: i32 = 1;
const ONNX_TENSOR_INT64: i32 = 7;

const ATTR_FLOAT: i32 = 1;
const ATTR_INT: i32 = 2;
const ATTR_STRING: i32 = 3;
const ATTR_FLOATS: i32 = 6;
const ATTR_INTS: i32 = 7;
const ATTR_STRINGS: i32 = 8;

/// Summary metadata returned after exporting a model to ONNX (＾▽＾).
#[derive(Debug, Clone)]
pub struct OnnxExportReport {
    pub bytes: Vec<u8>,
    pub opset: i64,
    pub uses_ml_domain: bool,
    pub node_count: usize,
    pub inputs: Vec<String>,
    pub outputs: Vec<String>,
}

fn build_opset_import(domain: &str, version: i64) -> ProtoWriter {
    let mut w = ProtoWriter::new();
    if !domain.is_empty() {
        w.write_string(1, domain);
    }
    w.write_int64(2, version);
    w
}

fn build_value_info(name: &str, elem_type: i32, dims: &[Option<i64>]) -> ProtoWriter {
    let mut shape = ProtoWriter::new();
    for d in dims {
        let mut dim_msg = ProtoWriter::new();
        match d {
            Some(v) => dim_msg.write_int64(1, *v),
            None => dim_msg.write_string(2, "batch"),
        }
        shape.write_message(1, &dim_msg);
    }
    let mut tensor_type = ProtoWriter::new();
    tensor_type.write_int32(1, elem_type);
    tensor_type.write_message(2, &shape);

    let mut type_proto = ProtoWriter::new();
    type_proto.write_message(1, &tensor_type);

    let mut vi = ProtoWriter::new();
    vi.write_string(1, name);
    vi.write_message(2, &type_proto);
    vi
}

fn build_tensor_f32(name: &str, dims: &[i64], data: &[f32]) -> ProtoWriter {
    let mut t = ProtoWriter::new();
    for &d in dims {
        t.write_int64(1, d);
    }
    t.write_int32(2, ONNX_TENSOR_FLOAT);
    t.write_string(8, name);
    t.write_f32_raw_bytes(9, data);
    t
}

fn build_tensor_i64(name: &str, dims: &[i64], data: &[i64]) -> ProtoWriter {
    let mut t = ProtoWriter::new();
    for &d in dims {
        t.write_int64(1, d);
    }
    t.write_int32(2, ONNX_TENSOR_INT64);
    t.write_string(8, name);
    t.write_i64_raw_bytes(9, data);
    t
}

fn attr_int(name: &str, val: i64) -> ProtoWriter {
    let mut a = ProtoWriter::new();
    a.write_string(1, name);
    a.write_int64(3, val);
    a.write_int32(20, ATTR_INT);
    a
}

fn attr_float(name: &str, val: f32) -> ProtoWriter {
    let mut a = ProtoWriter::new();
    a.write_string(1, name);
    a.write_float(2, val);
    a.write_int32(20, ATTR_FLOAT);
    a
}

fn attr_string(name: &str, val: &str) -> ProtoWriter {
    let mut a = ProtoWriter::new();
    a.write_string(1, name);
    a.write_bytes(4, val.as_bytes());
    a.write_int32(20, ATTR_STRING);
    a
}

fn attr_ints(name: &str, vals: &[i64]) -> ProtoWriter {
    let mut a = ProtoWriter::new();
    a.write_string(1, name);
    a.write_packed_int64(8, vals);
    a.write_int32(20, ATTR_INTS);
    a
}

fn attr_floats(name: &str, vals: &[f32]) -> ProtoWriter {
    let mut a = ProtoWriter::new();
    a.write_string(1, name);
    a.write_packed_float(7, vals);
    a.write_int32(20, ATTR_FLOATS);
    a
}

fn attr_strings(name: &str, vals: &[&str]) -> ProtoWriter {
    let mut a = ProtoWriter::new();
    a.write_string(1, name);
    for &s in vals {
        a.write_bytes(9, s.as_bytes());
    }
    a.write_int32(20, ATTR_STRINGS);
    a
}

fn build_node(
    op_type: &str,
    name: &str,
    domain: &str,
    inputs: &[&str],
    outputs: &[&str],
    attrs: &[ProtoWriter],
) -> ProtoWriter {
    let mut n = ProtoWriter::new();
    for &inp in inputs {
        n.write_string(1, inp);
    }
    for &out in outputs {
        n.write_string(2, out);
    }
    n.write_string(3, name);
    n.write_string(4, op_type);
    for a in attrs {
        n.write_message(5, a);
    }
    if !domain.is_empty() {
        n.write_string(7, domain);
    }
    n
}

struct GraphBuilder {
    name: String,
    nodes: Vec<ProtoWriter>,
    initializers: Vec<ProtoWriter>,
    inputs: Vec<(String, ProtoWriter)>,
    outputs: Vec<(String, ProtoWriter)>,
    uses_ml_domain: bool,
}

impl GraphBuilder {
    fn new(name: &str) -> Self {
        Self {
            name: name.to_string(),
            nodes: Vec::new(),
            initializers: Vec::new(),
            inputs: Vec::new(),
            outputs: Vec::new(),
            uses_ml_domain: false,
        }
    }

    fn add_input(&mut self, name: &str, elem_type: i32, dims: &[Option<i64>]) {
        self.inputs
            .push((name.to_string(), build_value_info(name, elem_type, dims)));
    }

    fn add_output(&mut self, name: &str, elem_type: i32, dims: &[Option<i64>]) {
        self.outputs
            .push((name.to_string(), build_value_info(name, elem_type, dims)));
    }

    fn add_gemm(
        &mut self,
        idx: usize,
        x_in: &str,
        out_name: &str,
        shape: (usize, usize),
        w_rm: &[f32],
        b: &[f32],
    ) {
        let (out_dim, in_dim) = shape;
        let w_name = format!("W_{idx}");
        let b_name = format!("B_{idx}");
        self.initializers.push(build_tensor_f32(
            &w_name,
            &[out_dim as i64, in_dim as i64],
            w_rm,
        ));
        self.initializers
            .push(build_tensor_f32(&b_name, &[out_dim as i64], b));
        let attrs = [
            attr_float("alpha", 1.0),
            attr_float("beta", 1.0),
            attr_int("transB", 1),
        ];
        self.nodes.push(build_node(
            "Gemm",
            &format!("gemm_{idx}"),
            "",
            &[x_in, &w_name, &b_name],
            &[out_name],
            &attrs,
        ));
    }

    fn add_activation(
        &mut self,
        idx: usize,
        act: &str,
        x_in: &str,
        out_name: &str,
    ) -> OchreResult<()> {
        match act {
            "identity" => {
                self.nodes.push(build_node(
                    "Identity",
                    &format!("id_{idx}"),
                    "",
                    &[x_in],
                    &[out_name],
                    &[],
                ));
            }
            "relu" => {
                self.nodes.push(build_node(
                    "Relu",
                    &format!("relu_{idx}"),
                    "",
                    &[x_in],
                    &[out_name],
                    &[],
                ));
            }
            "logistic" | "sigmoid" => {
                self.nodes.push(build_node(
                    "Sigmoid",
                    &format!("sigmoid_{idx}"),
                    "",
                    &[x_in],
                    &[out_name],
                    &[],
                ));
            }
            "tanh" => {
                self.nodes.push(build_node(
                    "Tanh",
                    &format!("tanh_{idx}"),
                    "",
                    &[x_in],
                    &[out_name],
                    &[],
                ));
            }
            "silu" => {
                let sig_out = format!("silu_sig_{idx}");
                self.nodes.push(build_node(
                    "Sigmoid",
                    &format!("silu_sig_{idx}"),
                    "",
                    &[x_in],
                    &[&sig_out],
                    &[],
                ));
                self.nodes.push(build_node(
                    "Mul",
                    &format!("silu_mul_{idx}"),
                    "",
                    &[x_in, &sig_out],
                    &[out_name],
                    &[],
                ));
            }
            "gelu" => {
                // Standard Opset 15 exact GELU: 0.5 * x * (1 + Erf(x / sqrt(2)))
                let c_sqrt2 = format!("gelu_inv_sqrt2_{idx}");
                let c_one = format!("gelu_one_{idx}");
                let c_half = format!("gelu_half_{idx}");
                self.initializers.push(build_tensor_f32(
                    &c_sqrt2,
                    &[],
                    &[std::f32::consts::FRAC_1_SQRT_2],
                ));
                self.initializers
                    .push(build_tensor_f32(&c_one, &[], &[1.0]));
                self.initializers
                    .push(build_tensor_f32(&c_half, &[], &[0.5]));
                let scaled = format!("gelu_scaled_{idx}");
                let erf_out = format!("gelu_erf_{idx}");
                let plus_one = format!("gelu_p1_{idx}");
                let half_x = format!("gelu_hx_{idx}");
                self.nodes.push(build_node(
                    "Mul",
                    &scaled,
                    "",
                    &[x_in, &c_sqrt2],
                    &[&scaled],
                    &[],
                ));
                self.nodes.push(build_node(
                    "Erf",
                    &erf_out,
                    "",
                    &[&scaled],
                    &[&erf_out],
                    &[],
                ));
                self.nodes.push(build_node(
                    "Add",
                    &plus_one,
                    "",
                    &[&erf_out, &c_one],
                    &[&plus_one],
                    &[],
                ));
                self.nodes.push(build_node(
                    "Mul",
                    &half_x,
                    "",
                    &[x_in, &c_half],
                    &[&half_x],
                    &[],
                ));
                self.nodes.push(build_node(
                    "Mul",
                    &format!("gelu_{idx}"),
                    "",
                    &[&half_x, &plus_one],
                    &[out_name],
                    &[],
                ));
            }
            other => {
                return Err(OchreError::InvalidParameter(format!(
                    "Unsupported ONNX activation '{other}' ( >_< )"
                )));
            }
        }
        Ok(())
    }

    fn finish(self, opset: i64) -> OnnxExportReport {
        let mut graph = ProtoWriter::new();
        for n in &self.nodes {
            graph.write_message(1, n);
        }
        graph.write_string(2, &self.name);
        for init in &self.initializers {
            graph.write_message(5, init);
        }
        let mut in_names = Vec::with_capacity(self.inputs.len());
        for (name, vi) in &self.inputs {
            in_names.push(name.clone());
            graph.write_message(11, vi);
        }
        let mut out_names = Vec::with_capacity(self.outputs.len());
        for (name, vi) in &self.outputs {
            out_names.push(name.clone());
            graph.write_message(12, vi);
        }

        let mut model = ProtoWriter::new();
        model.write_int64(1, ONNX_IR_VERSION);
        model.write_string(2, "OchreML");
        model.write_string(3, env!("CARGO_PKG_VERSION"));
        model.write_string(4, "ai.ochreml");
        model.write_int64(5, 1);
        model.write_message(7, &graph);
        model.write_message(8, &build_opset_import("", opset));
        if self.uses_ml_domain {
            model.write_message(8, &build_opset_import("ai.onnx.ml", 3));
        }

        OnnxExportReport {
            bytes: model.into_bytes(),
            opset,
            uses_ml_domain: self.uses_ml_domain,
            node_count: self.nodes.len(),
            inputs: in_names,
            outputs: out_names,
        }
    }
}

fn add_classifier_head(gb: &mut GraphBuilder, logits_name: &str, classes: &[f64], raw_out: usize) {
    let n_classes = classes.len();
    let cls_f32: Vec<f32> = classes.iter().map(|&c| c as f32).collect();
    gb.initializers
        .push(build_tensor_f32("classes", &[n_classes as i64], &cls_f32));

    if n_classes == 2 && raw_out == 1 {
        gb.nodes.push(build_node(
            "Sigmoid",
            "prob_pos_sigmoid",
            "",
            &[logits_name],
            &["prob_pos"],
            &[],
        ));
        gb.initializers
            .push(build_tensor_f32("one_const", &[], &[1.0]));
        gb.nodes.push(build_node(
            "Sub",
            "prob_neg_sub",
            "",
            &["one_const", "prob_pos"],
            &["prob_neg"],
            &[],
        ));
        let concat_attr = [attr_int("axis", 1)];
        gb.nodes.push(build_node(
            "Concat",
            "probs_concat",
            "",
            &["prob_neg", "prob_pos"],
            &["probabilities"],
            &concat_attr,
        ));
    } else {
        let sm_attr = [attr_int("axis", 1)];
        gb.nodes.push(build_node(
            "Softmax",
            "probs_softmax",
            "",
            &[logits_name],
            &["probabilities"],
            &sm_attr,
        ));
    }

    let argmax_attrs = [attr_int("axis", 1), attr_int("keepdims", 0)];
    gb.nodes.push(build_node(
        "ArgMax",
        "pred_argmax",
        "",
        &["probabilities"],
        &["pred_idx"],
        &argmax_attrs,
    ));
    let gather_attrs = [attr_int("axis", 0)];
    gb.nodes.push(build_node(
        "Gather",
        "pred_label_gather",
        "",
        &["classes", "pred_idx"],
        &["label"],
        &gather_attrs,
    ));
    gb.add_output("label", ONNX_TENSOR_FLOAT, &[None]);
    gb.add_output(
        "probabilities",
        ONNX_TENSOR_FLOAT,
        &[None, Some(n_classes as i64)],
    );
}

#[derive(Default)]
struct OnnxTreeArrays {
    treeids: Vec<i64>,
    nodeids: Vec<i64>,
    featureids: Vec<i64>,
    values: Vec<f32>,
    modes: Vec<&'static str>,
    truenodeids: Vec<i64>,
    falsenodeids: Vec<i64>,
    leaf_treeids: Vec<i64>,
    leaf_nodeids: Vec<i64>,
    leaf_ids: Vec<i64>,
    leaf_weights: Vec<f32>,
}

fn collect_dt_into_onnx(
    node: &TreeNode,
    tree_id: i64,
    classes: Option<&[f64]>,
    weight_scale: f32,
    arr: &mut OnnxTreeArrays,
    next_id: &mut i64,
) -> i64 {
    let my_id = *next_id;
    *next_id += 1;
    let slot = arr.nodeids.len();
    arr.treeids.push(tree_id);
    arr.nodeids.push(my_id);
    match node {
        TreeNode::Leaf {
            value,
            probabilities,
        } => {
            arr.featureids.push(0);
            arr.values.push(0.0);
            arr.modes.push("LEAF");
            arr.truenodeids.push(0);
            arr.falsenodeids.push(0);
            if let Some(cls_list) = classes {
                for (cid, &c) in cls_list.iter().enumerate() {
                    let p = probabilities
                        .iter()
                        .find(|&&(k, _)| (k - c).abs() < 1e-9)
                        .map(|&(_, pr)| pr as f32)
                        .unwrap_or(0.0);
                    arr.leaf_treeids.push(tree_id);
                    arr.leaf_nodeids.push(my_id);
                    arr.leaf_ids.push(cid as i64);
                    arr.leaf_weights.push(p * weight_scale);
                }
            } else {
                arr.leaf_treeids.push(tree_id);
                arr.leaf_nodeids.push(my_id);
                arr.leaf_ids.push(0);
                arr.leaf_weights.push((*value as f32) * weight_scale);
            }
        }
        TreeNode::Internal {
            feature_index,
            threshold,
            left,
            right,
        } => {
            arr.featureids.push(*feature_index as i64);
            arr.values.push(*threshold as f32);
            arr.modes.push("BRANCH_LEQ");
            arr.truenodeids.push(0);
            arr.falsenodeids.push(0);
            let l_id = collect_dt_into_onnx(left, tree_id, classes, weight_scale, arr, next_id);
            let r_id = collect_dt_into_onnx(right, tree_id, classes, weight_scale, arr, next_id);
            arr.truenodeids[slot] = l_id;
            arr.falsenodeids[slot] = r_id;
        }
    }
    my_id
}

fn collect_flat_clf_tree(
    flat: (&[crate::forest::FlatClfNode], &[f64]),
    node_idx: usize,
    tree_id: i64,
    n_classes: usize,
    weight_scale: f32,
    arr: &mut OnnxTreeArrays,
    next_id: &mut i64,
) -> i64 {
    let (flat_nodes, flat_probs) = flat;
    let my_id = *next_id;
    *next_id += 1;
    let slot = arr.nodeids.len();
    arr.treeids.push(tree_id);
    arr.nodeids.push(my_id);
    let n = flat_nodes[node_idx];
    if n.right == u32::MAX {
        arr.featureids.push(0);
        arr.values.push(0.0);
        arr.modes.push("LEAF");
        arr.truenodeids.push(0);
        arr.falsenodeids.push(0);
        let off = n.feature_or_offset as usize;
        for cid in 0..n_classes {
            arr.leaf_treeids.push(tree_id);
            arr.leaf_nodeids.push(my_id);
            arr.leaf_ids.push(cid as i64);
            arr.leaf_weights
                .push((flat_probs[off + cid] as f32) * weight_scale);
        }
    } else {
        arr.featureids.push(n.feature_or_offset as i64);
        arr.values.push(n.threshold as f32);
        arr.modes.push("BRANCH_LEQ");
        arr.truenodeids.push(0);
        arr.falsenodeids.push(0);
        let l_id = collect_flat_clf_tree(
            flat,
            n.left as usize,
            tree_id,
            n_classes,
            weight_scale,
            arr,
            next_id,
        );
        let r_id = collect_flat_clf_tree(
            flat,
            n.right as usize,
            tree_id,
            n_classes,
            weight_scale,
            arr,
            next_id,
        );
        arr.truenodeids[slot] = l_id;
        arr.falsenodeids[slot] = r_id;
    }
    my_id
}

fn collect_flat_reg_tree(
    flat_nodes: &[crate::forest::FlatRegNode],
    node_idx: usize,
    tree_id: i64,
    weight_scale: f32,
    arr: &mut OnnxTreeArrays,
    next_id: &mut i64,
) -> i64 {
    let my_id = *next_id;
    *next_id += 1;
    let slot = arr.nodeids.len();
    arr.treeids.push(tree_id);
    arr.nodeids.push(my_id);
    let n = flat_nodes[node_idx];
    if n.right == u32::MAX {
        arr.featureids.push(0);
        arr.values.push(0.0);
        arr.modes.push("LEAF");
        arr.truenodeids.push(0);
        arr.falsenodeids.push(0);
        arr.leaf_treeids.push(tree_id);
        arr.leaf_nodeids.push(my_id);
        arr.leaf_ids.push(0);
        arr.leaf_weights
            .push((n.value_or_threshold as f32) * weight_scale);
    } else {
        arr.featureids.push(n.feature as i64);
        arr.values.push(n.value_or_threshold as f32);
        arr.modes.push("BRANCH_LEQ");
        arr.truenodeids.push(0);
        arr.falsenodeids.push(0);
        let l_id = collect_flat_reg_tree(
            flat_nodes,
            n.left as usize,
            tree_id,
            weight_scale,
            arr,
            next_id,
        );
        let r_id = collect_flat_reg_tree(
            flat_nodes,
            n.right as usize,
            tree_id,
            weight_scale,
            arr,
            next_id,
        );
        arr.truenodeids[slot] = l_id;
        arr.falsenodeids[slot] = r_id;
    }
    my_id
}

fn emit_tree_classifier_graph(
    name: &str,
    n_features: usize,
    classes: &[f64],
    arr: &OnnxTreeArrays,
    opset: i64,
) -> OnnxExportReport {
    // Emit TreeEnsembleRegressor(n_targets = n_classes, SUM, NONE) -> ArgMax -> Gather
    // instead of deprecated TreeEnsembleClassifier so binary & multiclass probability
    // aggregation + label selection are 100% deterministic across all ONNX Runtime versions
    // (avoids ONNX Runtime 1.26 binary TreeEnsembleClassifier regression #28557).
    let mut gb = GraphBuilder::new(name);
    gb.uses_ml_domain = true;
    gb.add_input("X", ONNX_TENSOR_FLOAT, &[None, Some(n_features as i64)]);

    let class_i64: Vec<i64> = classes.iter().map(|&c| c.round() as i64).collect();
    gb.initializers.push(build_tensor_i64(
        "classes",
        &[class_i64.len() as i64],
        &class_i64,
    ));

    let attrs = [
        attr_int("n_targets", classes.len() as i64),
        attr_string("aggregate_function", "SUM"),
        attr_string("post_transform", "NONE"),
        attr_ints("nodes_treeids", &arr.treeids),
        attr_ints("nodes_nodeids", &arr.nodeids),
        attr_ints("nodes_featureids", &arr.featureids),
        attr_floats("nodes_values", &arr.values),
        attr_strings("nodes_modes", &arr.modes),
        attr_ints("nodes_truenodeids", &arr.truenodeids),
        attr_ints("nodes_falsenodeids", &arr.falsenodeids),
        attr_ints("target_treeids", &arr.leaf_treeids),
        attr_ints("target_nodeids", &arr.leaf_nodeids),
        attr_ints("target_ids", &arr.leaf_ids),
        attr_floats("target_weights", &arr.leaf_weights),
    ];
    gb.nodes.push(build_node(
        "TreeEnsembleRegressor",
        "tree_ensemble_probs",
        "ai.onnx.ml",
        &["X"],
        &["probabilities"],
        &attrs,
    ));
    let argmax_attrs = [attr_int("axis", 1), attr_int("keepdims", 0)];
    gb.nodes.push(build_node(
        "ArgMax",
        "pred_argmax",
        "",
        &["probabilities"],
        &["pred_idx"],
        &argmax_attrs,
    ));
    let gather_attrs = [attr_int("axis", 0)];
    gb.nodes.push(build_node(
        "Gather",
        "pred_label_gather",
        "",
        &["classes", "pred_idx"],
        &["label"],
        &gather_attrs,
    ));
    gb.add_output("label", ONNX_TENSOR_INT64, &[None]);
    gb.add_output(
        "probabilities",
        ONNX_TENSOR_FLOAT,
        &[None, Some(classes.len() as i64)],
    );
    gb.finish(opset)
}

fn emit_tree_regressor_graph(
    name: &str,
    n_features: usize,
    arr: &OnnxTreeArrays,
    opset: i64,
) -> OnnxExportReport {
    let mut gb = GraphBuilder::new(name);
    gb.uses_ml_domain = true;
    gb.add_input("X", ONNX_TENSOR_FLOAT, &[None, Some(n_features as i64)]);

    let attrs = [
        attr_int("n_targets", 1),
        attr_string("aggregate_function", "SUM"),
        attr_string("post_transform", "NONE"),
        attr_ints("nodes_treeids", &arr.treeids),
        attr_ints("nodes_nodeids", &arr.nodeids),
        attr_ints("nodes_featureids", &arr.featureids),
        attr_floats("nodes_values", &arr.values),
        attr_strings("nodes_modes", &arr.modes),
        attr_ints("nodes_truenodeids", &arr.truenodeids),
        attr_ints("nodes_falsenodeids", &arr.falsenodeids),
        attr_ints("target_treeids", &arr.leaf_treeids),
        attr_ints("target_nodeids", &arr.leaf_nodeids),
        attr_ints("target_ids", &arr.leaf_ids),
        attr_floats("target_weights", &arr.leaf_weights),
    ];
    gb.nodes.push(build_node(
        "TreeEnsembleRegressor",
        "tree_ensemble_reg",
        "ai.onnx.ml",
        &["X"],
        &["Y"],
        &attrs,
    ));
    gb.add_output("Y", ONNX_TENSOR_FLOAT, &[None, Some(1)]);
    gb.finish(opset)
}

/// Exports a fitted `LoadedModel` to a valid ONNX protobuf binary (opset >= 15) (*≧ω≦*).
pub fn export_onnx(model: &LoadedModel, opset: i64) -> OchreResult<OnnxExportReport> {
    if opset < 15 {
        return Err(OchreError::InvalidParameter(format!(
            "ONNX opset must be >= 15, got {opset} ( >_< )"
        )));
    }
    match model {
        LoadedModel::LinearRegression(m) => {
            let n_features = m.n_features_in_.ok_or(OchreError::NotFitted)?;
            let (out_dim, w_rm, b) = if m.is_multi_target_ {
                let cm = m.coef_multi_.as_ref().ok_or(OchreError::NotFitted)?;
                let im = m.intercept_multi_.as_ref().ok_or(OchreError::NotFitted)?;
                (
                    cm.rows,
                    cm.data.iter().map(|&v| v as f32).collect::<Vec<_>>(),
                    im.iter().map(|&v| v as f32).collect::<Vec<_>>(),
                )
            } else {
                let c = m.coef_.as_ref().ok_or(OchreError::NotFitted)?;
                (
                    1,
                    c.iter().map(|&v| v as f32).collect::<Vec<_>>(),
                    vec![m.intercept_.unwrap_or(0.0) as f32],
                )
            };
            let mut gb = GraphBuilder::new("ochreml_linear_regression");
            gb.add_input("X", ONNX_TENSOR_FLOAT, &[None, Some(n_features as i64)]);
            gb.add_gemm(0, "X", "Y", (out_dim, n_features), &w_rm, &b);
            gb.add_output("Y", ONNX_TENSOR_FLOAT, &[None, Some(out_dim as i64)]);
            Ok(gb.finish(opset))
        }
        LoadedModel::Ridge(m) => {
            let n_features = m.n_features_in_.ok_or(OchreError::NotFitted)?;
            let (out_dim, w_rm, b) = if m.is_multi_target_ {
                let cm = m.coef_multi_.as_ref().ok_or(OchreError::NotFitted)?;
                let im = m.intercept_multi_.as_ref().ok_or(OchreError::NotFitted)?;
                (
                    cm.rows,
                    cm.data.iter().map(|&v| v as f32).collect::<Vec<_>>(),
                    im.iter().map(|&v| v as f32).collect::<Vec<_>>(),
                )
            } else {
                let c = m.coef_.as_ref().ok_or(OchreError::NotFitted)?;
                (
                    1,
                    c.iter().map(|&v| v as f32).collect::<Vec<_>>(),
                    vec![m.intercept_.unwrap_or(0.0) as f32],
                )
            };
            let mut gb = GraphBuilder::new("ochreml_ridge");
            gb.add_input("X", ONNX_TENSOR_FLOAT, &[None, Some(n_features as i64)]);
            gb.add_gemm(0, "X", "Y", (out_dim, n_features), &w_rm, &b);
            gb.add_output("Y", ONNX_TENSOR_FLOAT, &[None, Some(out_dim as i64)]);
            Ok(gb.finish(opset))
        }
        LoadedModel::LogisticRegression(m) => {
            let n_features = m.n_features_in_.ok_or(OchreError::NotFitted)?;
            let cm = m.coef_multi_.as_ref().ok_or(OchreError::NotFitted)?;
            let im = m.intercept_multi_.as_ref().ok_or(OchreError::NotFitted)?;
            let w_rm: Vec<f32> = cm.data.iter().map(|&v| v as f32).collect();
            let b: Vec<f32> = im.iter().map(|&v| v as f32).collect();
            let mut gb = GraphBuilder::new("ochreml_logistic_regression");
            gb.add_input("X", ONNX_TENSOR_FLOAT, &[None, Some(n_features as i64)]);
            gb.add_gemm(0, "X", "logits", (cm.rows, n_features), &w_rm, &b);
            add_classifier_head(&mut gb, "logits", &m.classes_, cm.rows);
            Ok(gb.finish(opset))
        }
        LoadedModel::DecisionTreeClassifier(m) => {
            let n_features = m.n_features_in_.ok_or(OchreError::NotFitted)?;
            let root = m.root.as_ref().ok_or(OchreError::NotFitted)?;
            let mut arr = OnnxTreeArrays::default();
            let mut next_id = 0i64;
            collect_dt_into_onnx(root, 0, Some(&m.classes_), 1.0, &mut arr, &mut next_id);
            Ok(emit_tree_classifier_graph(
                "ochreml_decision_tree_classifier",
                n_features,
                &m.classes_,
                &arr,
                opset,
            ))
        }
        LoadedModel::DecisionTreeRegressor(m) => {
            let n_features = m.n_features_in_.ok_or(OchreError::NotFitted)?;
            let root = m.root.as_ref().ok_or(OchreError::NotFitted)?;
            let mut arr = OnnxTreeArrays::default();
            let mut next_id = 0i64;
            collect_dt_into_onnx(root, 0, None, 1.0, &mut arr, &mut next_id);
            Ok(emit_tree_regressor_graph(
                "ochreml_decision_tree_regressor",
                n_features,
                &arr,
                opset,
            ))
        }
        LoadedModel::RandomForestClassifier(m) => {
            let n_features = m.n_features_in().ok_or(OchreError::NotFitted)?;
            let (flat_nodes, flat_roots, flat_probs, classes) = m.export_flat_data();
            let scale = 1.0 / (flat_roots.len().max(1) as f32);
            let mut arr = OnnxTreeArrays::default();
            for (tid, &root_idx) in flat_roots.iter().enumerate() {
                let mut next_id = 0i64;
                collect_flat_clf_tree(
                    (flat_nodes, flat_probs),
                    root_idx,
                    tid as i64,
                    classes.len(),
                    scale,
                    &mut arr,
                    &mut next_id,
                );
            }
            Ok(emit_tree_classifier_graph(
                "ochreml_random_forest_classifier",
                n_features,
                classes,
                &arr,
                opset,
            ))
        }
        LoadedModel::RandomForestRegressor(m) => {
            let n_features = m.n_features_in().ok_or(OchreError::NotFitted)?;
            let (flat_nodes, flat_roots) = m.export_flat_data();
            let scale = 1.0 / (flat_roots.len().max(1) as f32);
            let mut arr = OnnxTreeArrays::default();
            for (tid, &root_idx) in flat_roots.iter().enumerate() {
                let mut next_id = 0i64;
                collect_flat_reg_tree(
                    flat_nodes,
                    root_idx,
                    tid as i64,
                    scale,
                    &mut arr,
                    &mut next_id,
                );
            }
            Ok(emit_tree_regressor_graph(
                "ochreml_random_forest_regressor",
                n_features,
                &arr,
                opset,
            ))
        }
        LoadedModel::MLPClassifier(m) => {
            let (coefs, intercepts) = m.coefs_and_intercepts().ok_or(OchreError::NotFitted)?;
            let classes = m.classes().ok_or(OchreError::NotFitted)?;
            let n_features = coefs[0].rows;
            let mut gb = GraphBuilder::new("ochreml_mlp_classifier");
            gb.add_input("X", ONNX_TENSOR_FLOAT, &[None, Some(n_features as i64)]);
            let mut cur = "X".to_string();
            for (idx, (w, b)) in coefs.iter().zip(intercepts.iter()).enumerate() {
                let in_d = w.rows;
                let out_d = w.cols;
                let mut w_rm = vec![0.0f32; out_d * in_d];
                for r in 0..in_d {
                    for c in 0..out_d {
                        w_rm[c * in_d + r] = w[(r, c)] as f32;
                    }
                }
                let b_f32: Vec<f32> = b.iter().map(|&v| v as f32).collect();
                let is_last = idx + 1 == coefs.len();
                let gemm_out = if is_last {
                    "logits".to_string()
                } else {
                    format!("h_{idx}_pre")
                };
                gb.add_gemm(idx, &cur, &gemm_out, (out_d, in_d), &w_rm, &b_f32);
                if !is_last {
                    let act_out = format!("h_{idx}_act");
                    gb.add_activation(idx, m.activation_name(), &gemm_out, &act_out)?;
                    cur = act_out;
                } else {
                    cur = gemm_out;
                }
            }
            let final_out_dim = coefs.last().map(|w| w.cols).unwrap_or(1);
            add_classifier_head(&mut gb, &cur, classes, final_out_dim);
            Ok(gb.finish(opset))
        }
        LoadedModel::MLPRegressor(m) => {
            let (coefs, intercepts) = m.coefs_and_intercepts().ok_or(OchreError::NotFitted)?;
            let n_features = coefs[0].rows;
            let out_dim = coefs.last().map(|w| w.cols).unwrap_or(1);
            let mut gb = GraphBuilder::new("ochreml_mlp_regressor");
            gb.add_input("X", ONNX_TENSOR_FLOAT, &[None, Some(n_features as i64)]);
            let mut cur = "X".to_string();
            for (idx, (w, b)) in coefs.iter().zip(intercepts.iter()).enumerate() {
                let in_d = w.rows;
                let out_d = w.cols;
                let mut w_rm = vec![0.0f32; out_d * in_d];
                for r in 0..in_d {
                    for c in 0..out_d {
                        w_rm[c * in_d + r] = w[(r, c)] as f32;
                    }
                }
                let b_f32: Vec<f32> = b.iter().map(|&v| v as f32).collect();
                let is_last = idx + 1 == coefs.len();
                let gemm_out = if is_last {
                    "Y".to_string()
                } else {
                    format!("h_{idx}_pre")
                };
                gb.add_gemm(idx, &cur, &gemm_out, (out_d, in_d), &w_rm, &b_f32);
                if !is_last {
                    let act_out = format!("h_{idx}_act");
                    gb.add_activation(idx, m.activation_name(), &gemm_out, &act_out)?;
                    cur = act_out;
                }
            }
            gb.add_output("Y", ONNX_TENSOR_FLOAT, &[None, Some(out_dim as i64)]);
            Ok(gb.finish(opset))
        }
        LoadedModel::Sequential(seq) => {
            let mut linear_idx = 0usize;
            let mut act_idx = 0usize;
            let mut first_in: Option<usize> = None;
            let mut last_out: usize = 1;
            let mut gb = GraphBuilder::new("ochreml_sequential");

            // Count active ops so the final node writes directly to "Y"
            let mut op_layers: Vec<&SequentialLayer> = Vec::new();
            for l in &seq.layers {
                match l {
                    SequentialLayer::Linear(lin) => {
                        if first_in.is_none() {
                            first_in = Some(lin.in_features);
                        }
                        last_out = lin.out_features;
                        op_layers.push(l);
                    }
                    SequentialLayer::ReLU
                    | SequentialLayer::Sigmoid
                    | SequentialLayer::Tanh
                    | SequentialLayer::GELU
                    | SequentialLayer::SiLU => op_layers.push(l),
                    SequentialLayer::Dropout(_) => {}
                    other => {
                        return Err(OchreError::InvalidParameter(format!(
                            "ONNX export supports Linear + Activation/Dropout Sequential models; unsupported layer {:?} ( >_< )",
                            other
                        )));
                    }
                }
            }
            let in_dim = first_in.ok_or_else(|| {
                OchreError::InvalidParameter(
                    "Sequential model has no Linear layers to export ( >_< )".to_string(),
                )
            })?;
            gb.add_input("X", ONNX_TENSOR_FLOAT, &[None, Some(in_dim as i64)]);

            let mut cur = "X".to_string();
            for (pos, l) in op_layers.iter().enumerate() {
                let is_last = pos + 1 == op_layers.len();
                let next_name = if is_last {
                    "Y".to_string()
                } else {
                    format!("t_{pos}")
                };
                match l {
                    SequentialLayer::Linear(lin) => {
                        let w = &lin.weight.data;
                        let b = match &lin.bias {
                            Some(bv) => bv.data.clone(),
                            None => vec![0.0f32; lin.out_features],
                        };
                        gb.add_gemm(
                            linear_idx,
                            &cur,
                            &next_name,
                            (lin.out_features, lin.in_features),
                            w,
                            &b,
                        );
                        linear_idx += 1;
                    }
                    SequentialLayer::ReLU
                    | SequentialLayer::Sigmoid
                    | SequentialLayer::Tanh
                    | SequentialLayer::GELU
                    | SequentialLayer::SiLU => {
                        let act_str = match l {
                            SequentialLayer::ReLU => "relu",
                            SequentialLayer::Sigmoid => "sigmoid",
                            SequentialLayer::Tanh => "tanh",
                            SequentialLayer::GELU => "gelu",
                            SequentialLayer::SiLU => "silu",
                            _ => "identity",
                        };
                        gb.add_activation(act_idx, act_str, &cur, &next_name)?;
                        act_idx += 1;
                    }
                    _ => {}
                }
                cur = next_name;
            }
            gb.add_output("Y", ONNX_TENSOR_FLOAT, &[None, Some(last_out as i64)]);
            Ok(gb.finish(opset))
        }
        other => Err(OchreError::InvalidParameter(format!(
            "Model '{}' is not supported by pure-Rust ONNX exporter ( >_< )",
            other.model_name()
        ))),
    }
}

/// Validates that an ONNX protobuf byte payload has a well-formed `ModelProto` structure (＾▽＾).
pub fn validate_onnx_bytes(bytes: &[u8]) -> OchreResult<(i64, String, Vec<String>)> {
    let top = parse_wire_fields(bytes).map_err(OchreError::InvalidParameter)?;
    let mut ir_version = 0i64;
    let mut producer = String::new();
    let mut graph_bytes: Option<&[u8]> = None;
    let mut has_opset = false;

    for (field, val) in top {
        match (field, val) {
            (1, WireValue::Varint(v)) => ir_version = v as i64,
            (2, WireValue::Bytes(b)) => {
                producer = String::from_utf8(b.to_vec())
                    .map_err(|_| OchreError::InvalidParameter("Invalid UTF-8 producer".into()))?;
            }
            (7, WireValue::Bytes(b)) => graph_bytes = Some(b),
            (8, WireValue::Bytes(b)) => {
                let _ = parse_wire_fields(b).map_err(OchreError::InvalidParameter)?;
                has_opset = true;
            }
            _ => {}
        }
    }
    if ir_version < 7 || !has_opset || graph_bytes.is_none() {
        return Err(OchreError::InvalidParameter(
            "Invalid ONNX ModelProto: missing ir_version, opset_import, or graph ( >_< )"
                .to_string(),
        ));
    }
    let g_fields = parse_wire_fields(graph_bytes.unwrap()).map_err(OchreError::InvalidParameter)?;
    let mut ops = Vec::new();
    for (f, v) in g_fields {
        if f == 1
            && let WireValue::Bytes(nb) = v
        {
            let nf = parse_wire_fields(nb).map_err(OchreError::InvalidParameter)?;
            for (nf_num, nv) in nf {
                if nf_num == 4
                    && let WireValue::Bytes(op_b) = nv
                    && let Ok(op_s) = std::str::from_utf8(op_b)
                {
                    ops.push(op_s.to_string());
                }
            }
        }
    }
    Ok((ir_version, producer, ops))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decision_tree::DecisionTreeRegressor;
    use crate::export::tinyml::{export_edge_c, export_edge_rust};
    use crate::linear_regression::LinearRegression;
    use crate::logistic_regression::LogisticRegression;
    use crate::matrix::Matrix;
    use crate::nn::sequential::{LayerSpec, Sequential};

    #[test]
    fn test_export_onnx_and_tinyml_for_core_models() {
        let x = Matrix::from_2d(&[
            vec![1.0, 2.0, 0.5],
            vec![2.0, -1.0, 1.5],
            vec![-1.0, 3.0, -0.5],
            vec![0.5, 0.5, 2.5],
            vec![3.0, -2.0, 1.0],
            vec![-2.0, 1.0, -1.5],
        ])
        .unwrap();
        let y_reg = vec![4.5, 2.0, 5.5, 3.5, 1.5, -1.0];
        let y_cls = vec![1.0, 0.0, 1.0, 1.0, 0.0, 0.0];

        let mut lr = LinearRegression::new(true, Some("cpu".to_string())).unwrap();
        lr.fit(&x, &y_reg).unwrap();
        let lm_lr = LoadedModel::LinearRegression(lr);
        let onnx_lr = export_onnx(&lm_lr, 15).unwrap();
        let (ir, prod, ops) = validate_onnx_bytes(&onnx_lr.bytes).unwrap();
        assert_eq!(ir, 8);
        assert_eq!(prod, "OchreML");
        assert_eq!(ops, vec!["Gemm"]);
        assert!(export_edge_c(&lm_lr, "lr").unwrap().contains("lr_predict"));
        assert!(export_edge_rust(&lm_lr).unwrap().contains("#![no_std]"));

        let mut log =
            LogisticRegression::new(1.0, true, 200, 1e-6, None, None, Some("cpu".to_string()))
                .unwrap();
        log.fit_weighted(&x, &y_cls, None).unwrap();
        let lm_log = LoadedModel::LogisticRegression(log);
        let onnx_log = export_onnx(&lm_log, 15).unwrap();
        let (_, _, ops_log) = validate_onnx_bytes(&onnx_log.bytes).unwrap();
        assert!(ops_log.contains(&"Gemm".to_string()));
        assert!(ops_log.contains(&"Sigmoid".to_string()));
        assert!(ops_log.contains(&"ArgMax".to_string()));

        let mut dt = DecisionTreeRegressor::new(
            Some("squared_error".to_string()),
            Some(3),
            Some(2),
            Some(1),
            Some("cpu".to_string()),
        )
        .unwrap();
        dt.fit(&x, &y_reg).unwrap();
        let lm_dt = LoadedModel::DecisionTreeRegressor(dt);
        let onnx_dt = export_onnx(&lm_dt, 15).unwrap();
        assert!(onnx_dt.uses_ml_domain);
        let (_, _, ops_dt) = validate_onnx_bytes(&onnx_dt.bytes).unwrap();
        assert_eq!(ops_dt, vec!["TreeEnsembleRegressor"]);

        let seq = Sequential::from_specs(
            &[
                LayerSpec::Linear {
                    in_features: 3,
                    out_features: 4,
                    bias: true,
                },
                LayerSpec::ReLU,
                LayerSpec::Linear {
                    in_features: 4,
                    out_features: 2,
                    bias: true,
                },
            ],
            crate::nn::dtype::DType::F32,
            crate::device::DeviceType::Cpu,
            42,
        )
        .unwrap();
        let lm_seq = LoadedModel::Sequential(seq);
        let onnx_seq = export_onnx(&lm_seq, 15).unwrap();
        let (_, _, ops_seq) = validate_onnx_bytes(&onnx_seq.bytes).unwrap();
        assert_eq!(ops_seq, vec!["Gemm", "Relu", "Gemm"]);
    }
}
