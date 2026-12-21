// OchreML Zero-GIL Sequential Trainer & Serialization Module (*≧ω≦*)
// Pre-allocated buffer training loop using fused N8/N9 kernels and DIT\x01 tag 100 persistence.

use crate::backend::{Backend, get_backend};
#[cfg(feature = "cuda-dynamic")]
use crate::backends::cuda_nn::{self, CudaDeviceBuf, CudaVramSession};
use crate::device::DeviceType;
use crate::dit_io::{
    ByteReader, check_magic_and_tag, write_bool, write_f32, write_f32_vec, write_header, write_u8,
    write_usize,
};
use crate::error::{OchreError, OchreResult};
use crate::nn::cnn::{
    AvgPool2d, BatchNorm2d, Conv2d, DepthwiseConv2d, Flatten, GlobalAvgPool2d, MaxPool2d,
    ResidualBlock,
};
use crate::nn::dtype::{DType, TensorStorage};
use crate::nn::gemm_f32::sgemm_bias_act;
use crate::nn::layers::{
    Activation, Dropout, Embedding, EmbeddingBag, EmbeddingBagMode, GroupedEmbeddingBag, Linear,
    RoutedLinear,
};
use crate::nn::losses::{MSELoss, Reduction};
use crate::nn::norm::{LayerNorm, RMSNorm};
use crate::nn::optim::{Adam, AdamW, SGD, clip_grad_norm_};
use crate::nn::simd_math::{
    EpilogueAct, simd_add_relu_into, simd_exp_sub_max_sum, simd_gelu_bwd_into, simd_gelu_fwd_into,
    simd_relu_bwd_inplace, simd_relu_bwd_into, simd_relu_inplace, simd_relu_into,
    simd_sigmoid_into, simd_silu_bwd_into, simd_silu_fwd_into, simd_tanh_into,
};
use crate::nn::tensor::{FastRng, Tensor};
use rayon::prelude::*;

/// Binary serialization tag for `Sequential` in `.dit` files.
pub const TAG_NN_SEQUENTIAL: u8 = 100;

const LAYER_TAG_LINEAR: u8 = 1;
const LAYER_TAG_RELU: u8 = 2;
const LAYER_TAG_SIGMOID: u8 = 3;
const LAYER_TAG_TANH: u8 = 4;
const LAYER_TAG_GELU: u8 = 5;
const LAYER_TAG_SILU: u8 = 6;
const LAYER_TAG_DROPOUT: u8 = 7;
const LAYER_TAG_EMBEDDING: u8 = 8;
const LAYER_TAG_LAYERNORM: u8 = 9;
const LAYER_TAG_RMSNORM: u8 = 10;
const LAYER_TAG_CONV2D: u8 = 11;
const LAYER_TAG_DEPTHWISE_CONV2D: u8 = 12;
const LAYER_TAG_MAXPOOL2D: u8 = 13;
const LAYER_TAG_AVGPOOL2D: u8 = 14;
const LAYER_TAG_GLOBAL_AVGPOOL2D: u8 = 15;
const LAYER_TAG_BATCHNORM2D: u8 = 16;
const LAYER_TAG_FLATTEN: u8 = 17;
const LAYER_TAG_RESIDUAL_BLOCK: u8 = 18;
const LAYER_TAG_CRELU: u8 = 19;
const LAYER_TAG_SCRELU: u8 = 20;
const LAYER_TAG_EMBEDDING_BAG: u8 = 21;
const LAYER_TAG_GROUPED_EMBEDDING_BAG: u8 = 22;
const LAYER_TAG_ROUTED_LINEAR: u8 = 23;

/// Learning-rate schedule for `Sequential::fit_nd_with_options`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum LrSchedule {
    None,
    Cosine { min_lr: f32 },
}

/// Persisted optimizer state (moments and step counter) across sharded `fit()` calls.
#[derive(Clone, Debug, Default)]
pub struct PersistentOptimState {
    pub optimizer: Option<OptimKind>,
    pub step_count: usize,
    pub m: Vec<Vec<f32>>,
    pub v: Vec<Vec<f32>>,
}

impl PersistentOptimState {
    pub fn clear(&mut self) {
        self.optimizer = None;
        self.step_count = 0;
        self.m.clear();
        self.v.clear();
    }

    fn matches(&self, optimizer: OptimKind, param_ranges: &[(usize, usize, usize)]) -> bool {
        if self.optimizer != Some(optimizer) || self.m.len() != param_ranges.len() {
            return false;
        }
        let needs_v = matches!(optimizer, OptimKind::Adam | OptimKind::AdamW);
        if needs_v && self.v.len() != param_ranges.len() {
            return false;
        }
        for (i, &(_, _, len)) in param_ranges.iter().enumerate() {
            if self.m[i].len() != len {
                return false;
            }
            if needs_v && self.v[i].len() != len {
                return false;
            }
        }
        true
    }
}

#[inline]
fn scheduled_lr(base_lr: f32, schedule: LrSchedule, step_idx: usize, total_steps: usize) -> f32 {
    match schedule {
        LrSchedule::None => base_lr,
        LrSchedule::Cosine { min_lr } => {
            if total_steps <= 1 {
                return base_lr;
            }
            let progress = (step_idx as f64 / (total_steps - 1) as f64).clamp(0.0, 1.0);
            let cosine = 0.5 * (1.0 + (std::f64::consts::PI * progress).cos());
            (min_lr as f64 + (base_lr as f64 - min_lr as f64) * cosine) as f32
        }
    }
}

/// Optimizer choice for `Sequential::fit`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OptimKind {
    SGD,
    Adam,
    AdamW,
}

/// Loss function choice for `Sequential::fit`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LossKind {
    CrossEntropy,
    MSE,
    BCEWithLogits,
}

/// Declarative layer specification for constructing a `Sequential` model.
#[derive(Clone, Debug)]
pub enum LayerSpec {
    Linear {
        in_features: usize,
        out_features: usize,
        bias: bool,
    },
    ReLU,
    Sigmoid,
    Tanh,
    GELU,
    SiLU,
    CReLU,
    SCReLU,
    Dropout {
        p: f32,
    },
    Embedding {
        num_embeddings: usize,
        embedding_dim: usize,
    },
    EmbeddingBag {
        num_embeddings: usize,
        embedding_dim: usize,
        mode: EmbeddingBagMode,
        padding_idx: Option<usize>,
        bias: bool,
    },
    GroupedEmbeddingBag {
        num_embeddings: usize,
        embedding_dim: usize,
        num_groups: usize,
        mode: EmbeddingBagMode,
        padding_idx: Option<usize>,
        bias: bool,
    },
    RoutedLinear {
        in_features: usize,
        out_features: usize,
        num_routes: usize,
        bias: bool,
    },
    LayerNorm {
        normalized_shape: usize,
        eps: f32,
        elementwise_affine: bool,
    },
    RMSNorm {
        normalized_shape: usize,
        eps: f32,
    },
    Conv2d {
        in_channels: usize,
        out_channels: usize,
        kernel_size: (usize, usize),
        stride: (usize, usize),
        padding: (usize, usize),
        dilation: (usize, usize),
        groups: usize,
        bias: bool,
    },
    DepthwiseConv2d {
        in_channels: usize,
        depth_multiplier: usize,
        kernel_size: (usize, usize),
        stride: (usize, usize),
        padding: (usize, usize),
        dilation: (usize, usize),
        bias: bool,
    },
    MaxPool2d {
        kernel_size: (usize, usize),
        stride: (usize, usize),
        padding: (usize, usize),
    },
    AvgPool2d {
        kernel_size: (usize, usize),
        stride: (usize, usize),
        padding: (usize, usize),
    },
    GlobalAvgPool2d {
        keep_dims: bool,
    },
    BatchNorm2d {
        num_features: usize,
        eps: f32,
        momentum: f32,
        affine: bool,
    },
    Flatten {
        start_dim: usize,
    },
    ResidualBlock {
        in_channels: usize,
        out_channels: usize,
        stride: (usize, usize),
    },
}

/// Concrete layer enum for `Sequential`, supporting MLP, CNN, and Normalization layers.
#[allow(clippy::large_enum_variant)]
#[derive(Clone, Debug)]
pub enum SequentialLayer {
    Linear(Linear),
    ReLU,
    Sigmoid,
    Tanh,
    GELU,
    SiLU,
    CReLU,
    SCReLU,
    Dropout(Dropout),
    Embedding(Embedding),
    EmbeddingBag(EmbeddingBag),
    GroupedEmbeddingBag(GroupedEmbeddingBag),
    RoutedLinear(RoutedLinear),
    LayerNorm(LayerNorm),
    RMSNorm(RMSNorm),
    Conv2d(Conv2d),
    DepthwiseConv2d(DepthwiseConv2d),
    MaxPool2d(MaxPool2d),
    AvgPool2d(AvgPool2d),
    GlobalAvgPool2d(GlobalAvgPool2d),
    BatchNorm2d(BatchNorm2d),
    Flatten(Flatten),
    ResidualBlock(ResidualBlock),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DimState {
    Flat(usize),
    Nchw { c: usize, h: usize, w: usize },
}

impl DimState {
    #[inline]
    fn elems(&self) -> usize {
        match *self {
            DimState::Flat(d) => d,
            DimState::Nchw { c, h, w } => c * h * w,
        }
    }

    fn require_nchw(&self, layer_name: &str) -> OchreResult<(usize, usize, usize)> {
        match *self {
            DimState::Nchw { c, h, w } => Ok((c, h, w)),
            DimState::Flat(d) => Err(OchreError::InvalidParameter(format!(
                "{layer_name} expects 4D NCHW spatial input [N, C, H, W], got flat dim {d} ( >_< )"
            ))),
        }
    }
}

impl SequentialLayer {
    fn output_state(&self, current: DimState) -> OchreResult<DimState> {
        match self {
            SequentialLayer::Linear(lin) => {
                let d = current.elems();
                if d != lin.in_features {
                    return Err(OchreError::InvalidParameter(format!(
                        "Layer dimension mismatch: input has {d}, Linear expects {} ( >_< )",
                        lin.in_features
                    )));
                }
                Ok(DimState::Flat(lin.out_features))
            }
            SequentialLayer::ReLU
            | SequentialLayer::Sigmoid
            | SequentialLayer::Tanh
            | SequentialLayer::GELU
            | SequentialLayer::SiLU
            | SequentialLayer::CReLU
            | SequentialLayer::SCReLU
            | SequentialLayer::Dropout(_) => Ok(current),
            SequentialLayer::Embedding(emb) => {
                if current != DimState::Flat(1) {
                    return Err(OchreError::InvalidParameter(format!(
                        "Embedding in Sequential expects scalar token index per sample (in_dim=1), got {current:?} ( >_< )"
                    )));
                }
                Ok(DimState::Flat(emb.embedding_dim))
            }
            SequentialLayer::EmbeddingBag(eb) => match current {
                DimState::Flat(bag_len) if bag_len > 0 => Ok(DimState::Flat(eb.embedding_dim)),
                _ => Err(OchreError::InvalidParameter(format!(
                    "EmbeddingBag in Sequential expects flat bag index vector [bag_len] per sample, got {current:?} ( >_< )"
                ))),
            },
            SequentialLayer::GroupedEmbeddingBag(geb) => match current {
                DimState::Flat(total_bag_len)
                    if total_bag_len > 0 && total_bag_len.is_multiple_of(geb.num_groups) =>
                {
                    Ok(DimState::Flat(geb.out_dim()))
                }
                _ => Err(OchreError::InvalidParameter(format!(
                    "GroupedEmbeddingBag(num_groups={}) expects flat bag index vector divisible by num_groups, got {current:?} ( >_< )",
                    geb.num_groups
                ))),
            },
            SequentialLayer::RoutedLinear(rl) => match current {
                DimState::Flat(d) if d == rl.in_features => Ok(DimState::Flat(rl.out_features)),
                _ => Err(OchreError::InvalidParameter(format!(
                    "RoutedLinear expected flat input dim {}, got {current:?} ( >_< )",
                    rl.in_features
                ))),
            },
            SequentialLayer::LayerNorm(ln) => {
                let last_dim = match current {
                    DimState::Flat(d) => d,
                    DimState::Nchw { w, .. } => w,
                };
                if last_dim != ln.normalized_shape {
                    return Err(OchreError::InvalidParameter(format!(
                        "LayerNorm expected last dim {}, got {last_dim} ( >_< )",
                        ln.normalized_shape
                    )));
                }
                Ok(current)
            }
            SequentialLayer::RMSNorm(rn) => {
                let last_dim = match current {
                    DimState::Flat(d) => d,
                    DimState::Nchw { w, .. } => w,
                };
                if last_dim != rn.normalized_shape {
                    return Err(OchreError::InvalidParameter(format!(
                        "RMSNorm expected last dim {}, got {last_dim} ( >_< )",
                        rn.normalized_shape
                    )));
                }
                Ok(current)
            }
            SequentialLayer::Conv2d(conv) => {
                let (c, h, w) = current.require_nchw("Conv2d")?;
                if c != conv.in_channels {
                    return Err(OchreError::InvalidParameter(format!(
                        "Conv2d expected {} input channels, got {c} ( >_< )",
                        conv.in_channels
                    )));
                }
                let (oh, ow) = conv.output_shape(h, w)?;
                Ok(DimState::Nchw {
                    c: conv.out_channels,
                    h: oh,
                    w: ow,
                })
            }
            SequentialLayer::DepthwiseConv2d(dw) => {
                let (c, h, w) = current.require_nchw("DepthwiseConv2d")?;
                if c != dw.in_channels {
                    return Err(OchreError::InvalidParameter(format!(
                        "DepthwiseConv2d expected {} input channels, got {c} ( >_< )",
                        dw.in_channels
                    )));
                }
                let (oh, ow) = dw.output_shape(h, w)?;
                Ok(DimState::Nchw {
                    c: dw.out_channels,
                    h: oh,
                    w: ow,
                })
            }
            SequentialLayer::MaxPool2d(pool) => {
                let (c, h, w) = current.require_nchw("MaxPool2d")?;
                let (oh, ow) = pool.output_shape(h, w)?;
                Ok(DimState::Nchw { c, h: oh, w: ow })
            }
            SequentialLayer::AvgPool2d(pool) => {
                let (c, h, w) = current.require_nchw("AvgPool2d")?;
                let (oh, ow) = pool.output_shape(h, w)?;
                Ok(DimState::Nchw { c, h: oh, w: ow })
            }
            SequentialLayer::GlobalAvgPool2d(gap) => {
                let (c, _, _) = current.require_nchw("GlobalAvgPool2d")?;
                if gap.keep_dims {
                    Ok(DimState::Nchw { c, h: 1, w: 1 })
                } else {
                    Ok(DimState::Flat(c))
                }
            }
            SequentialLayer::BatchNorm2d(bn) => {
                let (c, h, w) = current.require_nchw("BatchNorm2d")?;
                if c != bn.num_features {
                    return Err(OchreError::InvalidParameter(format!(
                        "BatchNorm2d expected {} channels, got {c} ( >_< )",
                        bn.num_features
                    )));
                }
                Ok(DimState::Nchw { c, h, w })
            }
            SequentialLayer::Flatten(fl) => {
                if fl.start_dim == 0 || fl.start_dim > 3 {
                    return Err(OchreError::InvalidParameter(format!(
                        "Flatten in Sequential requires start_dim in 1..=3, got {} ( >_< )",
                        fl.start_dim
                    )));
                }
                Ok(DimState::Flat(current.elems()))
            }
            SequentialLayer::ResidualBlock(rb) => {
                let (c, h, w) = current.require_nchw("ResidualBlock")?;
                if c != rb.in_channels {
                    return Err(OchreError::InvalidParameter(format!(
                        "ResidualBlock expected {} input channels, got {c} ( >_< )",
                        rb.in_channels
                    )));
                }
                let (oh, ow) = rb.conv1.output_shape(h, w)?;
                Ok(DimState::Nchw {
                    c: rb.out_channels,
                    h: oh,
                    w: ow,
                })
            }
        }
    }

    fn as_activation(&self) -> Option<Activation> {
        match self {
            SequentialLayer::ReLU => Some(Activation::ReLU),
            SequentialLayer::Sigmoid => Some(Activation::Sigmoid),
            SequentialLayer::Tanh => Some(Activation::Tanh),
            SequentialLayer::GELU => Some(Activation::GELU),
            SequentialLayer::SiLU => Some(Activation::SiLU),
            SequentialLayer::CReLU => Some(Activation::CReLU),
            SequentialLayer::SCReLU => Some(Activation::SCReLU),
            _ => None,
        }
    }

    fn parameters(&self) -> Vec<&Tensor> {
        match self {
            SequentialLayer::Linear(lin) => {
                let mut v = vec![&lin.weight];
                if let Some(ref b) = lin.bias {
                    v.push(b);
                }
                v
            }
            SequentialLayer::Embedding(emb) => vec![&emb.weight],
            SequentialLayer::EmbeddingBag(eb) => eb.parameters(),
            SequentialLayer::GroupedEmbeddingBag(geb) => geb.parameters(),
            SequentialLayer::RoutedLinear(rl) => rl.parameters(),
            SequentialLayer::LayerNorm(ln) => ln.parameters(),
            SequentialLayer::RMSNorm(rn) => rn.parameters(),
            SequentialLayer::Conv2d(c) => c.parameters(),
            SequentialLayer::DepthwiseConv2d(dw) => dw.parameters(),
            SequentialLayer::BatchNorm2d(bn) => bn.parameters(),
            SequentialLayer::ResidualBlock(rb) => rb.parameters(),
            _ => Vec::new(),
        }
    }

    fn parameters_mut(&mut self) -> Vec<&mut Tensor> {
        match self {
            SequentialLayer::Linear(lin) => {
                let mut v = vec![&mut lin.weight];
                if let Some(ref mut b) = lin.bias {
                    v.push(b);
                }
                v
            }
            SequentialLayer::Embedding(emb) => vec![&mut emb.weight],
            SequentialLayer::EmbeddingBag(eb) => eb.parameters_mut(),
            SequentialLayer::GroupedEmbeddingBag(geb) => geb.parameters_mut(),
            SequentialLayer::RoutedLinear(rl) => rl.parameters_mut(),
            SequentialLayer::LayerNorm(ln) => ln.parameters_mut(),
            SequentialLayer::RMSNorm(rn) => rn.parameters_mut(),
            SequentialLayer::Conv2d(c) => c.parameters_mut(),
            SequentialLayer::DepthwiseConv2d(dw) => dw.parameters_mut(),
            SequentialLayer::BatchNorm2d(bn) => bn.parameters_mut(),
            SequentialLayer::ResidualBlock(rb) => rb.parameters_mut(),
            _ => Vec::new(),
        }
    }
}

/// Sequential neural network container with zero-GIL Rust `fit` and `predict`.
#[derive(Clone, Debug)]
pub struct Sequential {
    pub layers: Vec<SequentialLayer>,
    pub device: DeviceType,
    pub dtype: DType,
    pub training: bool,
    pub optim_state: PersistentOptimState,
}

struct SequentialPlan {
    in_state: DimState,
    layer_out_states: Vec<DimState>,
    max_dim: usize,
    out_dim: usize,
    param_ranges: Vec<(usize, usize, usize)>, // (layer_idx, sub_param_idx, n_elems)
    dropout_indices: Vec<usize>,
}

#[derive(Default)]
struct LayerScratch {
    argmax: Vec<usize>,
    mean: Vec<f32>,
    inv_std: Vec<f32>,
    // ResidualBlock saved activations/stats
    c1_out: Vec<f32>,
    b1_out: Vec<f32>,
    b1_mean: Vec<f32>,
    b1_inv: Vec<f32>,
    r1_out: Vec<f32>,
    c2_out: Vec<f32>,
    b2_mean: Vec<f32>,
    b2_inv: Vec<f32>,
    ds_c_out: Vec<f32>,
    ds_b_mean: Vec<f32>,
    ds_b_inv: Vec<f32>,
    sum_out: Vec<f32>,
    d_sum: Vec<f32>,
    d_tmp1: Vec<f32>,
    d_tmp2: Vec<f32>,
    dx_skip: Vec<f32>,
}

enum OptimizerRunner {
    Sgd(SGD),
    Adam(Adam),
    AdamW(AdamW),
}

impl OptimizerRunner {
    fn new(kind: OptimKind, lr: f32, weight_decay: f32, device: DeviceType) -> OchreResult<Self> {
        match kind {
            OptimKind::SGD => Ok(Self::Sgd(SGD::new(lr, 0.9, false, weight_decay)?)),
            OptimKind::Adam => Ok(Self::Adam(Adam::with_lr(lr, weight_decay)?)),
            OptimKind::AdamW => Ok(Self::AdamW(AdamW::with_lr(lr, weight_decay, device)?)),
        }
    }

    fn step_slices(&mut self, params: &mut [&mut [f32]], grads: &[&[f32]]) -> OchreResult<()> {
        match self {
            Self::Sgd(opt) => opt.step_slices(params, grads),
            Self::Adam(opt) => opt.step_slices(params, grads),
            Self::AdamW(opt) => opt.step_slices(params, grads),
        }
    }

    fn set_lr(&mut self, lr: f32) {
        match self {
            Self::Sgd(opt) => opt.lr = lr,
            Self::Adam(opt) => opt.lr = lr,
            Self::AdamW(opt) => opt.lr = lr,
        }
    }

    fn restore_from(
        &mut self,
        state: &PersistentOptimState,
        optimizer: OptimKind,
        param_ranges: &[(usize, usize, usize)],
    ) {
        if !state.matches(optimizer, param_ranges) {
            return;
        }
        match self {
            Self::Sgd(opt) => opt.restore_state(&state.m),
            Self::Adam(opt) => opt.restore_state(state.step_count, &state.m, &state.v),
            Self::AdamW(opt) => opt.restore_state(state.step_count, &state.m, &state.v),
        }
    }

    fn save_to(&self, state: &mut PersistentOptimState, optimizer: OptimKind) {
        state.optimizer = Some(optimizer);
        match self {
            Self::Sgd(opt) => {
                state.step_count = 0;
                state.m = opt.export_state();
                state.v.clear();
            }
            Self::Adam(opt) => {
                let (step, m, v) = opt.export_state();
                state.step_count = step;
                state.m = m;
                state.v = v;
            }
            Self::AdamW(opt) => {
                let (step, m, v) = opt.export_state();
                state.step_count = step;
                state.m = m;
                state.v = v;
            }
        }
    }
}

impl Sequential {
    /// Wraps already-constructed layers into a `Sequential` model.
    pub fn new(layers: Vec<SequentialLayer>, dtype: DType, device: DeviceType) -> Self {
        Self {
            layers,
            device,
            dtype,
            training: true,
            optim_state: PersistentOptimState::default(),
        }
    }

    /// Clears persisted optimizer moments and step counter.
    pub fn reset_optimizer_state(&mut self) {
        self.optim_state.clear();
    }

    /// Builds a `Sequential` model from declarative `LayerSpec` descriptors.
    pub fn from_specs(
        specs: &[LayerSpec],
        dtype: DType,
        device: DeviceType,
        seed: u64,
    ) -> OchreResult<Self> {
        if specs.is_empty() {
            return Err(OchreError::InvalidParameter(
                "Sequential requires at least one layer ( >_< )".to_string(),
            ));
        }
        let mut layers = Vec::with_capacity(specs.len());
        let mut layer_seed = seed;
        for spec in specs {
            layer_seed = layer_seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let layer = match spec {
                LayerSpec::Linear {
                    in_features,
                    out_features,
                    bias,
                } => SequentialLayer::Linear(Linear::new(
                    *in_features,
                    *out_features,
                    *bias,
                    dtype,
                    device.clone(),
                    layer_seed,
                )?),
                LayerSpec::ReLU => SequentialLayer::ReLU,
                LayerSpec::Sigmoid => SequentialLayer::Sigmoid,
                LayerSpec::Tanh => SequentialLayer::Tanh,
                LayerSpec::GELU => SequentialLayer::GELU,
                LayerSpec::SiLU => SequentialLayer::SiLU,
                LayerSpec::CReLU => SequentialLayer::CReLU,
                LayerSpec::SCReLU => SequentialLayer::SCReLU,
                LayerSpec::Dropout { p } => SequentialLayer::Dropout(Dropout::new(*p, layer_seed)?),
                LayerSpec::Embedding {
                    num_embeddings,
                    embedding_dim,
                } => SequentialLayer::Embedding(Embedding::new(
                    *num_embeddings,
                    *embedding_dim,
                    dtype,
                    device.clone(),
                    layer_seed,
                )?),
                LayerSpec::EmbeddingBag {
                    num_embeddings,
                    embedding_dim,
                    mode,
                    padding_idx,
                    bias,
                } => SequentialLayer::EmbeddingBag(EmbeddingBag::new(
                    *num_embeddings,
                    *embedding_dim,
                    *mode,
                    *padding_idx,
                    *bias,
                    dtype,
                    device.clone(),
                    layer_seed,
                )?),
                LayerSpec::GroupedEmbeddingBag {
                    num_embeddings,
                    embedding_dim,
                    num_groups,
                    mode,
                    padding_idx,
                    bias,
                } => SequentialLayer::GroupedEmbeddingBag(GroupedEmbeddingBag::new(
                    *num_embeddings,
                    *embedding_dim,
                    *num_groups,
                    *mode,
                    *padding_idx,
                    *bias,
                    dtype,
                    device.clone(),
                    layer_seed,
                )?),
                LayerSpec::RoutedLinear {
                    in_features,
                    out_features,
                    num_routes,
                    bias,
                } => SequentialLayer::RoutedLinear(RoutedLinear::new(
                    *in_features,
                    *out_features,
                    *num_routes,
                    *bias,
                    dtype,
                    device.clone(),
                    layer_seed,
                )?),
                LayerSpec::LayerNorm {
                    normalized_shape,
                    eps,
                    elementwise_affine,
                } => SequentialLayer::LayerNorm(LayerNorm::new(
                    *normalized_shape,
                    *eps,
                    *elementwise_affine,
                    dtype,
                    device.clone(),
                )?),
                LayerSpec::RMSNorm {
                    normalized_shape,
                    eps,
                } => SequentialLayer::RMSNorm(RMSNorm::new(
                    *normalized_shape,
                    *eps,
                    dtype,
                    device.clone(),
                )?),
                LayerSpec::Conv2d {
                    in_channels,
                    out_channels,
                    kernel_size,
                    stride,
                    padding,
                    dilation,
                    groups,
                    bias,
                } => SequentialLayer::Conv2d(Conv2d::new(
                    *in_channels,
                    *out_channels,
                    *kernel_size,
                    *stride,
                    *padding,
                    *dilation,
                    *groups,
                    *bias,
                    dtype,
                    device.clone(),
                    layer_seed,
                )?),
                LayerSpec::DepthwiseConv2d {
                    in_channels,
                    depth_multiplier,
                    kernel_size,
                    stride,
                    padding,
                    dilation,
                    bias,
                } => SequentialLayer::DepthwiseConv2d(DepthwiseConv2d::new(
                    *in_channels,
                    *depth_multiplier,
                    *kernel_size,
                    *stride,
                    *padding,
                    *dilation,
                    *bias,
                    dtype,
                    device.clone(),
                    layer_seed,
                )?),
                LayerSpec::MaxPool2d {
                    kernel_size,
                    stride,
                    padding,
                } => SequentialLayer::MaxPool2d(MaxPool2d::new(*kernel_size, *stride, *padding)?),
                LayerSpec::AvgPool2d {
                    kernel_size,
                    stride,
                    padding,
                } => SequentialLayer::AvgPool2d(AvgPool2d::new(*kernel_size, *stride, *padding)?),
                LayerSpec::GlobalAvgPool2d { keep_dims } => {
                    SequentialLayer::GlobalAvgPool2d(GlobalAvgPool2d::with_keep_dims(*keep_dims))
                }
                LayerSpec::BatchNorm2d {
                    num_features,
                    eps,
                    momentum,
                    affine,
                } => SequentialLayer::BatchNorm2d(BatchNorm2d::new(
                    *num_features,
                    *eps,
                    *momentum,
                    *affine,
                    dtype,
                    device.clone(),
                )?),
                LayerSpec::Flatten { start_dim } => {
                    SequentialLayer::Flatten(Flatten::with_start_dim(*start_dim))
                }
                LayerSpec::ResidualBlock {
                    in_channels,
                    out_channels,
                    stride,
                } => SequentialLayer::ResidualBlock(ResidualBlock::new(
                    *in_channels,
                    *out_channels,
                    *stride,
                    dtype,
                    device.clone(),
                    layer_seed,
                )?),
            };
            layers.push(layer);
        }
        Ok(Self::new(layers, dtype, device))
    }

    /// Returns references to all trainable parameter tensors across layers.
    pub fn parameters(&self) -> Vec<&Tensor> {
        let mut params = Vec::new();
        for layer in &self.layers {
            params.extend(layer.parameters());
        }
        params
    }

    /// Returns mutable references to all trainable parameter tensors across layers.
    pub fn parameters_mut(&mut self) -> Vec<&mut Tensor> {
        let mut params = Vec::new();
        for layer in &mut self.layers {
            params.extend(layer.parameters_mut());
        }
        params
    }

    /// Total number of scalar trainable parameters across all layers.
    pub fn num_parameters(&self) -> usize {
        self.parameters().iter().map(|t| t.numel()).sum()
    }

    /// Sets training mode (`training = true`) across the model, Dropout, BatchNorm2d, and ResidualBlock layers.
    pub fn train(&mut self) {
        self.training = true;
        for layer in &mut self.layers {
            match layer {
                SequentialLayer::Dropout(d) => d.training = true,
                SequentialLayer::BatchNorm2d(bn) => bn.train(),
                SequentialLayer::ResidualBlock(rb) => rb.train(),
                _ => {}
            }
        }
    }

    /// Sets evaluation mode (`training = false`) across the model, Dropout, BatchNorm2d, and ResidualBlock layers.
    pub fn eval(&mut self) {
        self.training = false;
        for layer in &mut self.layers {
            match layer {
                SequentialLayer::Dropout(d) => d.training = false,
                SequentialLayer::BatchNorm2d(bn) => bn.eval(),
                SequentialLayer::ResidualBlock(rb) => rb.eval(),
                _ => {}
            }
        }
    }

    /// Autograd-compatible forward pass on a `Tensor`.
    pub fn forward(&mut self, x: &Tensor) -> OchreResult<Tensor> {
        self.forward_with_routes(x, None)
    }

    /// Autograd-compatible forward pass on a `Tensor` with optional per-sample `route_ids`.
    pub fn forward_with_routes(
        &mut self,
        x: &Tensor,
        route_ids: Option<&[usize]>,
    ) -> OchreResult<Tensor> {
        let mut cur = x.clone();
        for layer in &mut self.layers {
            cur = match layer {
                SequentialLayer::Linear(lin) => lin.forward(&cur)?,
                SequentialLayer::ReLU => cur.relu()?,
                SequentialLayer::Sigmoid => cur.sigmoid()?,
                SequentialLayer::Tanh => cur.tanh()?,
                SequentialLayer::GELU => cur.gelu()?,
                SequentialLayer::SiLU => cur.silu()?,
                SequentialLayer::CReLU => cur.crelu()?,
                SequentialLayer::SCReLU => cur.screlu()?,
                SequentialLayer::Dropout(d) => d.forward(&cur)?,
                SequentialLayer::Embedding(emb) => {
                    let indices: Vec<usize> =
                        cur.data.iter().map(|&v| v.max(0.0) as usize).collect();
                    emb.forward(&indices)?
                }
                SequentialLayer::EmbeddingBag(eb) => {
                    let (batch, bag_len) = match cur.shape.as_slice() {
                        [b, l] => (*b, *l),
                        [l] => (1, *l),
                        other => {
                            return Err(OchreError::InvalidParameter(format!(
                                "EmbeddingBag expects 1D [bag_len] or 2D [batch, bag_len] input, got {:?} ( >_< )",
                                other
                            )));
                        }
                    };
                    let indices: Vec<i64> = cur
                        .data
                        .iter()
                        .map(|&v| {
                            if !v.is_finite() || v < 0.0 {
                                -1
                            } else {
                                v.round() as i64
                            }
                        })
                        .collect();
                    eb.forward(&indices, batch, bag_len)?
                }
                SequentialLayer::GroupedEmbeddingBag(geb) => {
                    let (batch, bag_len) = match cur.shape.as_slice() {
                        [b, l] => (*b, *l),
                        [l] => (1, *l),
                        other => {
                            return Err(OchreError::InvalidParameter(format!(
                                "GroupedEmbeddingBag expects 1D [bag_len] or 2D [batch, bag_len] input, got {:?} ( >_< )",
                                other
                            )));
                        }
                    };
                    let indices: Vec<i64> = cur
                        .data
                        .iter()
                        .map(|&v| {
                            if !v.is_finite() || v < 0.0 {
                                -1
                            } else {
                                v.round() as i64
                            }
                        })
                        .collect();
                    geb.forward(&indices, batch, bag_len)?
                }
                SequentialLayer::RoutedLinear(rl) => {
                    let batch = match cur.shape.as_slice() {
                        [b, _] => *b,
                        [_] => 1,
                        other => {
                            return Err(OchreError::InvalidParameter(format!(
                                "RoutedLinear expects 1D or 2D input, got {:?} ( >_< )",
                                other
                            )));
                        }
                    };
                    match route_ids {
                        Some(r) => rl.forward(&cur, r)?,
                        None => {
                            let zeros = vec![0usize; batch];
                            rl.forward(&cur, &zeros)?
                        }
                    }
                }
                SequentialLayer::LayerNorm(ln) => ln.forward(&cur)?,
                SequentialLayer::RMSNorm(rn) => rn.forward(&cur)?,
                SequentialLayer::Conv2d(c) => c.forward(&cur)?,
                SequentialLayer::DepthwiseConv2d(dw) => dw.forward(&cur)?,
                SequentialLayer::MaxPool2d(p) => p.forward(&cur)?,
                SequentialLayer::AvgPool2d(p) => p.forward(&cur)?,
                SequentialLayer::GlobalAvgPool2d(gap) => gap.forward(&cur)?,
                SequentialLayer::BatchNorm2d(bn) => bn.forward(&cur)?,
                SequentialLayer::Flatten(fl) => fl.forward(&cur)?,
                SequentialLayer::ResidualBlock(rb) => rb.forward(&cur)?,
            };
        }
        Ok(cur)
    }

    /// Zero-GIL, zero-per-batch-allocation Rust training loop for flat `[n_samples, in_dim]` inputs.
    #[allow(clippy::too_many_arguments)]
    pub fn fit(
        &mut self,
        x: &[f32],
        n_samples: usize,
        in_dim: usize,
        y_class: Option<&[usize]>,
        y_reg: Option<&[f32]>,
        out_dim: usize,
        epochs: usize,
        batch_size: usize,
        lr: f32,
        optimizer: OptimKind,
        loss: LossKind,
        weight_decay: f32,
        grad_clip: Option<f32>,
        shuffle: bool,
        seed: u64,
    ) -> OchreResult<Vec<f32>> {
        self.fit_nd(
            x,
            n_samples,
            &[in_dim],
            y_class,
            y_reg,
            out_dim,
            epochs,
            batch_size,
            lr,
            optimizer,
            loss,
            weight_decay,
            grad_clip,
            shuffle,
            seed,
        )
    }

    /// Zero-GIL Rust training loop supporting both `[in_dim]` and `[C, H, W]` per-sample input shapes.
    #[allow(clippy::too_many_arguments)]
    pub fn fit_nd(
        &mut self,
        x: &[f32],
        n_samples: usize,
        sample_shape: &[usize],
        y_class: Option<&[usize]>,
        y_reg: Option<&[f32]>,
        out_dim: usize,
        epochs: usize,
        batch_size: usize,
        lr: f32,
        optimizer: OptimKind,
        loss: LossKind,
        weight_decay: f32,
        grad_clip: Option<f32>,
        shuffle: bool,
        seed: u64,
    ) -> OchreResult<Vec<f32>> {
        self.fit_nd_with_options(
            x,
            n_samples,
            sample_shape,
            y_class,
            y_reg,
            out_dim,
            epochs,
            batch_size,
            lr,
            optimizer,
            loss,
            weight_decay,
            grad_clip,
            shuffle,
            seed,
            LrSchedule::None,
            true,
        )
    }

    /// Zero-GIL Rust training loop with optional LR schedule and persistent optimizer state.
    #[allow(clippy::too_many_arguments)]
    pub fn fit_nd_with_options(
        &mut self,
        x: &[f32],
        n_samples: usize,
        sample_shape: &[usize],
        y_class: Option<&[usize]>,
        y_reg: Option<&[f32]>,
        out_dim: usize,
        epochs: usize,
        batch_size: usize,
        lr: f32,
        optimizer: OptimKind,
        loss: LossKind,
        weight_decay: f32,
        grad_clip: Option<f32>,
        shuffle: bool,
        seed: u64,
        lr_schedule: LrSchedule,
        reset_optimizer: bool,
    ) -> OchreResult<Vec<f32>> {
        self.fit_nd_with_routes(
            x,
            n_samples,
            sample_shape,
            y_class,
            y_reg,
            out_dim,
            epochs,
            batch_size,
            lr,
            optimizer,
            loss,
            weight_decay,
            grad_clip,
            shuffle,
            seed,
            lr_schedule,
            reset_optimizer,
            None,
        )
    }

    /// Zero-GIL Rust training loop with optional LR schedule, persistent optimizer state, and per-sample `route_ids`.
    #[allow(clippy::too_many_arguments)]
    pub fn fit_nd_with_routes(
        &mut self,
        x: &[f32],
        n_samples: usize,
        sample_shape: &[usize],
        y_class: Option<&[usize]>,
        y_reg: Option<&[f32]>,
        out_dim: usize,
        epochs: usize,
        batch_size: usize,
        lr: f32,
        optimizer: OptimKind,
        loss: LossKind,
        weight_decay: f32,
        grad_clip: Option<f32>,
        shuffle: bool,
        seed: u64,
        lr_schedule: LrSchedule,
        reset_optimizer: bool,
        route_ids: Option<&[usize]>,
    ) -> OchreResult<Vec<f32>> {
        if let LrSchedule::Cosine { min_lr } = lr_schedule
            && (!min_lr.is_finite() || min_lr < 0.0)
        {
            return Err(OchreError::InvalidParameter(format!(
                "Cosine schedule min_lr={min_lr} must be non-negative and finite ( >_< )"
            )));
        }
        let in_state = parse_sample_shape(sample_shape)?;
        let in_dim = in_state.elems();
        validate_fit_inputs(
            &self.layers,
            x,
            n_samples,
            in_dim,
            y_class,
            y_reg,
            out_dim,
            epochs,
            batch_size,
            loss,
        )?;
        validate_route_ids(&self.layers, route_ids, n_samples)?;

        let plan = build_plan(&self.layers, in_state)?;
        if plan.out_dim != out_dim {
            return Err(OchreError::InvalidParameter(format!(
                "Model output dimension {} does not match out_dim={out_dim} ( >_< )",
                plan.out_dim
            )));
        }

        if reset_optimizer {
            self.optim_state.clear();
        }
        self.train();

        #[cfg(feature = "cuda-dynamic")]
        if matches!(self.device, DeviceType::Gpu(_) | DeviceType::MultiGpu(_))
            && can_use_cuda_vram(&self.layers)
        {
            let gpu_id = match &self.device {
                DeviceType::Gpu(id) => *id,
                DeviceType::MultiGpu(ids) => ids.first().copied().unwrap_or(0),
                _ => 0,
            };
            if let Some(res) = self.fit_nd_cuda_vram(
                gpu_id,
                &plan,
                x,
                n_samples,
                in_dim,
                y_class,
                y_reg,
                out_dim,
                epochs,
                batch_size,
                lr,
                optimizer,
                loss,
                weight_decay,
                grad_clip,
                shuffle,
                seed,
                lr_schedule,
                reset_optimizer,
                route_ids,
            ) {
                return res;
            }
        }

        let max_bs = batch_size.min(n_samples);
        let backend = get_backend(&self.device);
        let is_cpu = matches!(self.device, DeviceType::Cpu);

        // Pre-allocate all batch/activation/gradient/optimizer buffers ONCE outside epoch loop.
        let mut acts: Vec<Vec<f32>> = Vec::with_capacity(self.layers.len() + 1);
        acts.push(vec![0.0f32; max_bs * in_dim]);
        for st in &plan.layer_out_states {
            acts.push(vec![0.0f32; max_bs * st.elems()]);
        }

        let mut grad_a = vec![0.0f32; max_bs * plan.max_dim];
        let mut grad_b = vec![0.0f32; max_bs * plan.max_dim];
        let mut batch_y_class = vec![0usize; max_bs];
        let mut batch_y_reg = vec![0.0f32; max_bs * out_dim];
        let mut batch_indices = vec![0usize; max_bs];
        let mut batch_routes = vec![0usize; max_bs];

        let mut dropout_masks: Vec<Vec<f32>> = self
            .layers
            .iter()
            .enumerate()
            .map(|(idx, l)| match l {
                SequentialLayer::Dropout(_) => {
                    let dim = if idx == 0 {
                        in_dim
                    } else {
                        plan.layer_out_states[idx - 1].elems()
                    };
                    vec![1.0f32; max_bs * dim]
                }
                _ => Vec::new(),
            })
            .collect();

        let mut scratches: Vec<LayerScratch> = (0..self.layers.len())
            .map(|_| LayerScratch::default())
            .collect();

        let mut param_grads: Vec<Vec<f32>> = plan
            .param_ranges
            .iter()
            .map(|&(_, _, len)| vec![0.0f32; len])
            .collect();
        let mut master_weights: Vec<Option<Vec<f32>>> = if self.dtype != DType::F32 {
            plan.param_ranges
                .iter()
                .map(|&(layer_idx, sub_idx, _)| {
                    Some(layer_param_slices(&self.layers[layer_idx])[sub_idx].to_vec())
                })
                .collect()
        } else {
            vec![None; plan.param_ranges.len()]
        };

        let mut opt_runner =
            OptimizerRunner::new(optimizer, lr, weight_decay, self.device.clone())?;
        if !reset_optimizer {
            opt_runner.restore_from(&self.optim_state, optimizer, &plan.param_ranges);
        }
        let mse = MSELoss::new(Reduction::Mean);
        let mut perm: Vec<usize> = (0..n_samples).collect();
        let mut rng = FastRng::new(seed);
        let mut loss_history = Vec::with_capacity(epochs);
        let batches_per_epoch = n_samples.div_ceil(max_bs);
        let total_steps = epochs.saturating_mul(batches_per_epoch);
        let mut local_step = 0usize;

        for _epoch in 0..epochs {
            if shuffle {
                rng.shuffle(&mut perm);
            }
            let mut epoch_loss = 0.0f64;

            for start in (0..n_samples).step_by(max_bs) {
                let end = (start + max_bs).min(n_samples);
                let bs = end - start;
                let batch_perm = &perm[start..end];

                gather_batch_x(
                    x,
                    in_dim,
                    batch_perm,
                    shuffle,
                    start,
                    &mut acts[0][..bs * in_dim],
                );
                if let Some(yc) = y_class {
                    gather_batch_class(yc, batch_perm, shuffle, start, &mut batch_y_class[..bs]);
                }
                if let Some(yr) = y_reg {
                    gather_batch_x(
                        yr,
                        out_dim,
                        batch_perm,
                        shuffle,
                        start,
                        &mut batch_y_reg[..bs * out_dim],
                    );
                }
                if let Some(r_all) = route_ids {
                    gather_batch_class(r_all, batch_perm, shuffle, start, &mut batch_routes[..bs]);
                } else {
                    batch_routes[..bs].fill(0);
                }

                let mut li = 0usize;
                while li < self.layers.len() {
                    // Fuse Linear + ANY Activation in a single loop step on CPU.
                    // ReLU/Sigmoid/Tanh compute their backward from post-activation y_act, so
                    // sgemm_bias_act writes directly to acts[li + 2].
                    // GELU/SiLU backward needs pre-activation z = Wx + b in acts[li + 1], so we
                    // fuse Linear+bias into acts[li + 1] via sgemm_bias_act(..., EpilogueAct::None)
                    // and immediately apply vectorized SIMD GELU/SiLU into acts[li + 2].
                    if is_cpu
                        && li + 1 < self.layers.len()
                        && let SequentialLayer::Linear(ref lin) = self.layers[li]
                        && let Some(act_kind) = self.layers[li + 1].as_activation()
                    {
                        let in_d = if li == 0 {
                            in_dim
                        } else {
                            plan.layer_out_states[li - 1].elems()
                        };
                        let out_d = plan.layer_out_states[li + 1].elems();
                        let (left, right) = acts.split_at_mut(li + 2);
                        let (l0, l1) = left.split_at_mut(li + 1);
                        let in_slice = &l0[li][..bs * in_d];
                        let out_slice = &mut right[0][..bs * out_d];
                        match act_kind {
                            Activation::ReLU | Activation::Sigmoid | Activation::Tanh => {
                                linear_fused_act_cpu(lin, act_kind, in_slice, bs, out_slice)?;
                            }
                            Activation::GELU
                            | Activation::SiLU
                            | Activation::CReLU
                            | Activation::SCReLU => {
                                let pre_act = &mut l1[0][..bs * out_d];
                                let bias = lin.bias.as_ref().map(|b| b.data.as_slice());
                                sgemm_bias_act(
                                    bs,
                                    lin.out_features,
                                    lin.in_features,
                                    in_slice,
                                    &lin.weight.data,
                                    bias,
                                    EpilogueAct::None,
                                    pre_act,
                                    false,
                                    true,
                                )?;
                                match act_kind {
                                    Activation::GELU => simd_gelu_fwd_into(pre_act, out_slice),
                                    Activation::SiLU => simd_silu_fwd_into(pre_act, out_slice),
                                    Activation::CReLU => Activation::CReLU.forward_raw(
                                        pre_act,
                                        out_slice,
                                        &DeviceType::Cpu,
                                    )?,
                                    Activation::SCReLU => Activation::SCReLU.forward_raw(
                                        pre_act,
                                        out_slice,
                                        &DeviceType::Cpu,
                                    )?,
                                    _ => unreachable!(),
                                }
                            }
                        }
                        li += 2;
                        continue;
                    }

                    let in_st = if li == 0 {
                        plan.in_state
                    } else {
                        plan.layer_out_states[li - 1]
                    };
                    let out_st = plan.layer_out_states[li];
                    let in_d = in_st.elems();
                    let out_d = out_st.elems();
                    let (left, right) = acts.split_at_mut(li + 1);
                    let in_slice = &left[li][..bs * in_d];
                    let out_slice = &mut right[0][..bs * out_d];

                    let mask_len = if dropout_masks[li].is_empty() {
                        0
                    } else {
                        bs * in_d
                    };
                    forward_layer_raw(
                        &mut self.layers[li],
                        in_st,
                        out_st,
                        in_slice,
                        out_slice,
                        &mut dropout_masks[li][..mask_len],
                        &mut batch_indices[..bs],
                        &batch_routes[..bs],
                        &mut scratches[li],
                        bs,
                        true,
                        &backend,
                    )?;
                    li += 1;
                }

                let logits = &acts[self.layers.len()][..bs * out_dim];
                let d_loss_slice = &mut grad_a[..bs * out_dim];
                let batch_loss = match loss {
                    LossKind::CrossEntropy => {
                        if is_cpu {
                            cpu_cross_entropy_grad_into(
                                logits,
                                &batch_y_class[..bs],
                                bs,
                                out_dim,
                                d_loss_slice,
                            )
                        } else {
                            let (l, dl) = backend.cross_entropy_grad_f32(
                                logits,
                                &batch_y_class[..bs],
                                bs,
                                out_dim,
                                0.0,
                                None,
                            )?;
                            d_loss_slice.copy_from_slice(&dl);
                            l
                        }
                    }
                    LossKind::MSE => {
                        mse.forward_into(logits, &batch_y_reg[..bs * out_dim], d_loss_slice)?
                    }
                    LossKind::BCEWithLogits => cpu_bce_with_logits_grad_into(
                        logits,
                        &batch_y_reg[..bs * out_dim],
                        bs,
                        out_dim,
                        d_loss_slice,
                    ),
                };
                epoch_loss += (batch_loss as f64) * (bs as f64);

                for g in &mut param_grads {
                    g.fill(0.0);
                }

                let mut cur_is_a = true;
                let mut param_cursor = plan.param_ranges.len();

                for li in (0..self.layers.len()).rev() {
                    let in_st = if li == 0 {
                        plan.in_state
                    } else {
                        plan.layer_out_states[li - 1]
                    };
                    let out_st = plan.layer_out_states[li];
                    let in_d = in_st.elems();
                    let out_d = out_st.elems();
                    let (dy_slice, dx_slice) = if cur_is_a {
                        (&grad_a[..bs * out_d], &mut grad_b[..bs * in_d])
                    } else {
                        (&grad_b[..bs * out_d], &mut grad_a[..bs * in_d])
                    };

                    let need_dx = li > 0;
                    let n_params = layer_param_count(&self.layers[li]);
                    param_cursor -= n_params;
                    let p_grads_slice = &mut param_grads[param_cursor..param_cursor + n_params];

                    backward_layer_raw(
                        &self.layers[li],
                        in_st,
                        out_st,
                        &acts[li][..bs * in_d],
                        &acts[li + 1][..bs * out_d],
                        dy_slice,
                        if need_dx { Some(dx_slice) } else { None },
                        p_grads_slice,
                        &dropout_masks[li][..if dropout_masks[li].is_empty() {
                            0
                        } else {
                            bs * in_d
                        }],
                        &batch_indices[..bs],
                        &batch_routes[..bs],
                        &mut scratches[li],
                        bs,
                        &self.device,
                    )?;
                    cur_is_a = !cur_is_a;
                }

                if let Some(max_norm) = grad_clip {
                    let mut grad_refs: Vec<&mut [f32]> =
                        param_grads.iter_mut().map(Vec::as_mut_slice).collect();
                    clip_grad_norm_(&mut grad_refs, max_norm);
                }

                let step_lr = scheduled_lr(lr, lr_schedule, local_step, total_steps);
                opt_runner.set_lr(step_lr);
                local_step = local_step.saturating_add(1);

                let grad_refs: Vec<&[f32]> = param_grads.iter().map(Vec::as_slice).collect();
                if self.dtype != DType::F32 {
                    let mut p_refs: Vec<&mut [f32]> = master_weights
                        .iter_mut()
                        .filter_map(|m| m.as_mut().map(Vec::as_mut_slice))
                        .collect();
                    opt_runner.step_slices(&mut p_refs, &grad_refs)?;
                    for (pi, &(layer_idx, sub_idx, _)) in plan.param_ranges.iter().enumerate() {
                        if let Some(ref master) = master_weights[pi] {
                            let q = TensorStorage::from_f32_slice(master, self.dtype).to_f32_vec();
                            let dst = layer_param_slices_mut(&mut self.layers[layer_idx])
                                .swap_remove(sub_idx);
                            dst.copy_from_slice(&q);
                        }
                    }
                } else {
                    let mut p_refs = collect_param_slices_mut(&mut self.layers);
                    opt_runner.step_slices(&mut p_refs, &grad_refs)?;
                }
            }

            loss_history.push((epoch_loss / n_samples as f64) as f32);
        }

        opt_runner.save_to(&mut self.optim_state, optimizer);
        let _ = plan.dropout_indices.len();
        Ok(loss_history)
    }

    /// Runs batched inference in eval mode (no dropout) for flat `[n_samples, in_dim]` inputs.
    pub fn predict(
        &self,
        x: &[f32],
        n_samples: usize,
        in_dim: usize,
        batch_size: usize,
    ) -> OchreResult<(Vec<f32>, usize)> {
        self.predict_nd(x, n_samples, &[in_dim], batch_size)
    }

    /// Runs batched inference in eval mode supporting `[in_dim]` and `[C, H, W]` per-sample shapes.
    pub fn predict_nd(
        &self,
        x: &[f32],
        n_samples: usize,
        sample_shape: &[usize],
        batch_size: usize,
    ) -> OchreResult<(Vec<f32>, usize)> {
        self.predict_nd_with_routes(x, n_samples, sample_shape, batch_size, None)
    }

    /// Runs batched inference in eval mode with optional per-sample `route_ids` for `RoutedLinear` layers.
    pub fn predict_nd_with_routes(
        &self,
        x: &[f32],
        n_samples: usize,
        sample_shape: &[usize],
        batch_size: usize,
        route_ids: Option<&[usize]>,
    ) -> OchreResult<(Vec<f32>, usize)> {
        let in_state = parse_sample_shape(sample_shape)?;
        let in_dim = in_state.elems();
        if n_samples == 0 || in_dim == 0 || batch_size == 0 {
            return Err(OchreError::EmptyData);
        }
        if x.len() != n_samples * in_dim {
            return Err(OchreError::DimensionMismatch {
                expected_rows: n_samples,
                expected_cols: in_dim,
                actual_rows: x.len(),
                actual_cols: 1,
            });
        }
        validate_route_ids(&self.layers, route_ids, n_samples)?;
        let plan = build_plan(&self.layers, in_state)?;
        let out_dim = plan.out_dim;

        #[cfg(feature = "cuda-dynamic")]
        if matches!(self.device, DeviceType::Gpu(_) | DeviceType::MultiGpu(_))
            && can_use_cuda_vram(&self.layers)
        {
            let gpu_id = match &self.device {
                DeviceType::Gpu(id) => *id,
                DeviceType::MultiGpu(ids) => ids.first().copied().unwrap_or(0),
                _ => 0,
            };
            if let Some(res) = self
                .predict_nd_cuda_vram(gpu_id, &plan, x, n_samples, in_dim, batch_size, route_ids)
            {
                return res;
            }
        }

        let is_cpu = matches!(self.device, DeviceType::Cpu);
        let max_bs = if is_cpu && matches!(in_state, DimState::Nchw { .. }) {
            batch_size.min(n_samples).min(64)
        } else {
            batch_size.min(n_samples)
        };
        let backend = get_backend(&self.device);

        let mut buf_a = vec![0.0f32; max_bs * plan.max_dim.max(in_dim)];
        let mut buf_b = vec![0.0f32; max_bs * plan.max_dim.max(in_dim)];
        let mut batch_indices = vec![0usize; max_bs];
        let mut batch_routes = vec![0usize; max_bs];
        let mut scratch = LayerScratch::default();
        let mut outputs = vec![0.0f32; n_samples * out_dim];

        for start in (0..n_samples).step_by(max_bs) {
            let end = (start + max_bs).min(n_samples);
            let bs = end - start;
            buf_a[..bs * in_dim].copy_from_slice(&x[start * in_dim..end * in_dim]);
            if let Some(r_all) = route_ids {
                batch_routes[..bs].copy_from_slice(&r_all[start..end]);
            } else {
                batch_routes[..bs].fill(0);
            }
            let mut cur_is_a = true;

            let mut li = 0usize;
            while li < self.layers.len() {
                if is_cpu
                    && li + 1 < self.layers.len()
                    && let SequentialLayer::Linear(ref lin) = self.layers[li]
                    && let Some(act_kind) = self.layers[li + 1].as_activation()
                {
                    let in_d = if li == 0 {
                        in_dim
                    } else {
                        plan.layer_out_states[li - 1].elems()
                    };
                    let out_d = plan.layer_out_states[li + 1].elems();
                    let (in_slice, out_slice) = if cur_is_a {
                        (&buf_a[..bs * in_d], &mut buf_b[..bs * out_d])
                    } else {
                        (&buf_b[..bs * in_d], &mut buf_a[..bs * out_d])
                    };
                    linear_fused_act_cpu(lin, act_kind, in_slice, bs, out_slice)?;
                    cur_is_a = !cur_is_a;
                    li += 2;
                    continue;
                }

                let in_st = if li == 0 {
                    plan.in_state
                } else {
                    plan.layer_out_states[li - 1]
                };
                let out_st = plan.layer_out_states[li];
                let in_d = in_st.elems();
                let out_d = out_st.elems();
                let (in_slice, out_slice) = if cur_is_a {
                    (&buf_a[..bs * in_d], &mut buf_b[..bs * out_d])
                } else {
                    (&buf_b[..bs * in_d], &mut buf_a[..bs * out_d])
                };
                forward_layer_eval_ref(
                    &self.layers[li],
                    in_st,
                    out_st,
                    in_slice,
                    out_slice,
                    &mut batch_indices[..bs],
                    &batch_routes[..bs],
                    &mut scratch,
                    bs,
                    &backend,
                )?;
                cur_is_a = !cur_is_a;
                li += 1;
            }

            let final_slice = if cur_is_a {
                &buf_a[..bs * out_dim]
            } else {
                &buf_b[..bs * out_dim]
            };
            outputs[start * out_dim..end * out_dim].copy_from_slice(final_slice);
        }

        Ok((outputs, out_dim))
    }

    /// Runs batched inference in eval mode and computes per-row `argmax` class predictions
    /// directly in Rust without computing `exp()` softmax.
    pub fn predict_classes(
        &self,
        x: &[f32],
        n_samples: usize,
        sample_shape: &[usize],
        batch_size: usize,
    ) -> OchreResult<Vec<usize>> {
        self.predict_classes_with_routes(x, n_samples, sample_shape, batch_size, None)
    }

    /// Runs batched inference with optional per-sample `route_ids` and returns per-row `argmax` classes.
    pub fn predict_classes_with_routes(
        &self,
        x: &[f32],
        n_samples: usize,
        sample_shape: &[usize],
        batch_size: usize,
        route_ids: Option<&[usize]>,
    ) -> OchreResult<Vec<usize>> {
        let (logits, out_dim) =
            self.predict_nd_with_routes(x, n_samples, sample_shape, batch_size, route_ids)?;
        if out_dim == 0 {
            return Err(OchreError::EmptyData);
        }
        let mut classes = Vec::with_capacity(n_samples);
        for row in logits.chunks_exact(out_dim) {
            let mut best_idx = 0usize;
            let mut best_val = row[0];
            for (c, &val) in row.iter().enumerate().skip(1) {
                if val > best_val {
                    best_val = val;
                    best_idx = c;
                }
            }
            classes.push(best_idx);
        }
        Ok(classes)
    }

    /// Serializes the `Sequential` model into `DIT\x01` format with `TAG_NN_SEQUENTIAL` (100).
    pub fn to_dit_bytes(&self) -> Vec<u8> {
        let mut buf = write_header(TAG_NN_SEQUENTIAL);
        write_u8(&mut buf, dtype_to_tag(self.dtype));
        write_bool(&mut buf, self.training);
        write_usize(&mut buf, self.layers.len());
        for layer in &self.layers {
            match layer {
                SequentialLayer::Linear(lin) => {
                    write_u8(&mut buf, LAYER_TAG_LINEAR);
                    write_usize(&mut buf, lin.in_features);
                    write_usize(&mut buf, lin.out_features);
                    write_f32_vec(&mut buf, &lin.weight.data);
                    write_opt_tensor_data(&mut buf, &lin.bias);
                }
                SequentialLayer::ReLU => write_u8(&mut buf, LAYER_TAG_RELU),
                SequentialLayer::Sigmoid => write_u8(&mut buf, LAYER_TAG_SIGMOID),
                SequentialLayer::Tanh => write_u8(&mut buf, LAYER_TAG_TANH),
                SequentialLayer::GELU => write_u8(&mut buf, LAYER_TAG_GELU),
                SequentialLayer::SiLU => write_u8(&mut buf, LAYER_TAG_SILU),
                SequentialLayer::CReLU => write_u8(&mut buf, LAYER_TAG_CRELU),
                SequentialLayer::SCReLU => write_u8(&mut buf, LAYER_TAG_SCRELU),
                SequentialLayer::Dropout(d) => {
                    write_u8(&mut buf, LAYER_TAG_DROPOUT);
                    write_f32(&mut buf, d.p);
                    write_bool(&mut buf, d.training);
                    buf.extend_from_slice(&d.seed.to_le_bytes());
                }
                SequentialLayer::Embedding(emb) => {
                    write_u8(&mut buf, LAYER_TAG_EMBEDDING);
                    write_usize(&mut buf, emb.num_embeddings);
                    write_usize(&mut buf, emb.embedding_dim);
                    write_f32_vec(&mut buf, &emb.weight.data);
                }
                SequentialLayer::EmbeddingBag(eb) => {
                    write_u8(&mut buf, LAYER_TAG_EMBEDDING_BAG);
                    write_usize(&mut buf, eb.num_embeddings);
                    write_usize(&mut buf, eb.embedding_dim);
                    write_u8(&mut buf, eb.mode as u8);
                    match eb.padding_idx {
                        Some(pad) => {
                            write_bool(&mut buf, true);
                            write_usize(&mut buf, pad);
                        }
                        None => write_bool(&mut buf, false),
                    }
                    write_f32_vec(&mut buf, &eb.weight.data);
                    write_opt_tensor_data(&mut buf, &eb.bias);
                }
                SequentialLayer::GroupedEmbeddingBag(geb) => {
                    write_u8(&mut buf, LAYER_TAG_GROUPED_EMBEDDING_BAG);
                    write_usize(&mut buf, geb.inner.num_embeddings);
                    write_usize(&mut buf, geb.inner.embedding_dim);
                    write_usize(&mut buf, geb.num_groups);
                    write_u8(&mut buf, geb.inner.mode as u8);
                    match geb.inner.padding_idx {
                        Some(pad) => {
                            write_bool(&mut buf, true);
                            write_usize(&mut buf, pad);
                        }
                        None => write_bool(&mut buf, false),
                    }
                    write_f32_vec(&mut buf, &geb.inner.weight.data);
                    write_opt_tensor_data(&mut buf, &geb.inner.bias);
                }
                SequentialLayer::RoutedLinear(rl) => {
                    write_u8(&mut buf, LAYER_TAG_ROUTED_LINEAR);
                    write_usize(&mut buf, rl.in_features);
                    write_usize(&mut buf, rl.out_features);
                    write_usize(&mut buf, rl.num_routes);
                    write_f32_vec(&mut buf, &rl.weight.data);
                    write_opt_tensor_data(&mut buf, &rl.bias);
                }
                SequentialLayer::LayerNorm(ln) => {
                    write_u8(&mut buf, LAYER_TAG_LAYERNORM);
                    write_usize(&mut buf, ln.normalized_shape);
                    write_f32(&mut buf, ln.eps);
                    write_opt_tensor_data(&mut buf, &ln.gamma);
                    write_opt_tensor_data(&mut buf, &ln.beta);
                }
                SequentialLayer::RMSNorm(rn) => {
                    write_u8(&mut buf, LAYER_TAG_RMSNORM);
                    write_usize(&mut buf, rn.normalized_shape);
                    write_f32(&mut buf, rn.eps);
                    write_f32_vec(&mut buf, &rn.gamma.data);
                }
                SequentialLayer::Conv2d(c) => {
                    write_u8(&mut buf, LAYER_TAG_CONV2D);
                    write_conv2d(&mut buf, c);
                }
                SequentialLayer::DepthwiseConv2d(dw) => {
                    write_u8(&mut buf, LAYER_TAG_DEPTHWISE_CONV2D);
                    write_usize(&mut buf, dw.in_channels);
                    write_usize(&mut buf, dw.depth_multiplier);
                    write_usize(&mut buf, dw.kernel_size.0);
                    write_usize(&mut buf, dw.kernel_size.1);
                    write_usize(&mut buf, dw.stride.0);
                    write_usize(&mut buf, dw.stride.1);
                    write_usize(&mut buf, dw.padding.0);
                    write_usize(&mut buf, dw.padding.1);
                    write_usize(&mut buf, dw.dilation.0);
                    write_usize(&mut buf, dw.dilation.1);
                    write_f32_vec(&mut buf, &dw.weight.data);
                    write_opt_tensor_data(&mut buf, &dw.bias);
                }
                SequentialLayer::MaxPool2d(p) => {
                    write_u8(&mut buf, LAYER_TAG_MAXPOOL2D);
                    write_usize(&mut buf, p.kernel_size.0);
                    write_usize(&mut buf, p.kernel_size.1);
                    write_usize(&mut buf, p.stride.0);
                    write_usize(&mut buf, p.stride.1);
                    write_usize(&mut buf, p.padding.0);
                    write_usize(&mut buf, p.padding.1);
                }
                SequentialLayer::AvgPool2d(p) => {
                    write_u8(&mut buf, LAYER_TAG_AVGPOOL2D);
                    write_usize(&mut buf, p.kernel_size.0);
                    write_usize(&mut buf, p.kernel_size.1);
                    write_usize(&mut buf, p.stride.0);
                    write_usize(&mut buf, p.stride.1);
                    write_usize(&mut buf, p.padding.0);
                    write_usize(&mut buf, p.padding.1);
                }
                SequentialLayer::GlobalAvgPool2d(gap) => {
                    write_u8(&mut buf, LAYER_TAG_GLOBAL_AVGPOOL2D);
                    write_bool(&mut buf, gap.keep_dims);
                }
                SequentialLayer::BatchNorm2d(bn) => {
                    write_u8(&mut buf, LAYER_TAG_BATCHNORM2D);
                    write_batchnorm2d(&mut buf, bn);
                }
                SequentialLayer::Flatten(fl) => {
                    write_u8(&mut buf, LAYER_TAG_FLATTEN);
                    write_usize(&mut buf, fl.start_dim);
                }
                SequentialLayer::ResidualBlock(rb) => {
                    write_u8(&mut buf, LAYER_TAG_RESIDUAL_BLOCK);
                    write_usize(&mut buf, rb.in_channels);
                    write_usize(&mut buf, rb.out_channels);
                    write_usize(&mut buf, rb.stride.0);
                    write_usize(&mut buf, rb.stride.1);
                    write_conv2d(&mut buf, &rb.conv1);
                    write_batchnorm2d(&mut buf, &rb.bn1);
                    write_conv2d(&mut buf, &rb.conv2);
                    write_batchnorm2d(&mut buf, &rb.bn2);
                    match &rb.downsample {
                        Some((ds_c, ds_bn)) => {
                            write_bool(&mut buf, true);
                            write_conv2d(&mut buf, ds_c);
                            write_batchnorm2d(&mut buf, ds_bn);
                        }
                        None => write_bool(&mut buf, false),
                    }
                }
            }
        }
        buf
    }

    /// Deserializes a `Sequential` model from `DIT\x01` bytes onto `device`.
    pub fn from_dit_bytes(bytes: &[u8], device: DeviceType) -> OchreResult<Self> {
        let mut r = ByteReader::new(bytes);
        check_magic_and_tag(&mut r, TAG_NN_SEQUENTIAL)?;
        let dtype = tag_to_dtype(r.read_u8()?)?;
        let training = r.read_bool()?;
        let num_layers = r.read_usize()?;
        let mut layers = Vec::with_capacity(num_layers);

        for _ in 0..num_layers {
            let ltag = r.read_u8()?;
            let layer = match ltag {
                LAYER_TAG_LINEAR => {
                    let in_features = r.read_usize()?;
                    let out_features = r.read_usize()?;
                    let w_data = r.read_f32_vec()?;
                    let weight = Tensor::parameter(
                        w_data,
                        vec![out_features, in_features],
                        dtype,
                        device.clone(),
                    )?;
                    let bias = read_opt_tensor(&mut r, vec![out_features], dtype, &device)?;
                    SequentialLayer::Linear(Linear::from_weights(weight, bias)?)
                }
                LAYER_TAG_RELU => SequentialLayer::ReLU,
                LAYER_TAG_SIGMOID => SequentialLayer::Sigmoid,
                LAYER_TAG_TANH => SequentialLayer::Tanh,
                LAYER_TAG_GELU => SequentialLayer::GELU,
                LAYER_TAG_SILU => SequentialLayer::SiLU,
                LAYER_TAG_CRELU => SequentialLayer::CReLU,
                LAYER_TAG_SCRELU => SequentialLayer::SCReLU,
                LAYER_TAG_DROPOUT => {
                    let p = r.read_f32()?;
                    let d_training = r.read_bool()?;
                    let seed_bytes = r.read_exact(8)?;
                    let mut arr = [0u8; 8];
                    arr.copy_from_slice(seed_bytes);
                    let seed = u64::from_le_bytes(arr);
                    let mut d = Dropout::new(p, seed)?;
                    d.training = d_training;
                    SequentialLayer::Dropout(d)
                }
                LAYER_TAG_EMBEDDING => {
                    let num_embeddings = r.read_usize()?;
                    let embedding_dim = r.read_usize()?;
                    let w_data = r.read_f32_vec()?;
                    let weight = Tensor::parameter(
                        w_data,
                        vec![num_embeddings, embedding_dim],
                        dtype,
                        device.clone(),
                    )?;
                    SequentialLayer::Embedding(Embedding::from_weight(weight)?)
                }
                LAYER_TAG_EMBEDDING_BAG => {
                    let num_embeddings = r.read_usize()?;
                    let embedding_dim = r.read_usize()?;
                    let mode = EmbeddingBagMode::from_u8(r.read_u8()?)?;
                    let padding_idx = if r.read_bool()? {
                        Some(r.read_usize()?)
                    } else {
                        None
                    };
                    let w_data = r.read_f32_vec()?;
                    let weight = Tensor::parameter(
                        w_data,
                        vec![num_embeddings, embedding_dim],
                        dtype,
                        device.clone(),
                    )?;
                    let bias = read_opt_tensor(&mut r, vec![embedding_dim], dtype, &device)?;
                    SequentialLayer::EmbeddingBag(EmbeddingBag::from_weights(
                        weight,
                        bias,
                        mode,
                        padding_idx,
                    )?)
                }
                LAYER_TAG_GROUPED_EMBEDDING_BAG => {
                    let num_embeddings = r.read_usize()?;
                    let embedding_dim = r.read_usize()?;
                    let num_groups = r.read_usize()?;
                    let mode = EmbeddingBagMode::from_u8(r.read_u8()?)?;
                    let padding_idx = if r.read_bool()? {
                        Some(r.read_usize()?)
                    } else {
                        None
                    };
                    let w_data = r.read_f32_vec()?;
                    let weight = Tensor::parameter(
                        w_data,
                        vec![num_embeddings, embedding_dim],
                        dtype,
                        device.clone(),
                    )?;
                    let bias = read_opt_tensor(&mut r, vec![embedding_dim], dtype, &device)?;
                    SequentialLayer::GroupedEmbeddingBag(GroupedEmbeddingBag::from_weights(
                        weight,
                        bias,
                        num_groups,
                        mode,
                        padding_idx,
                    )?)
                }
                LAYER_TAG_ROUTED_LINEAR => {
                    let in_features = r.read_usize()?;
                    let out_features = r.read_usize()?;
                    let num_routes = r.read_usize()?;
                    let w_data = r.read_f32_vec()?;
                    let weight = Tensor::parameter(
                        w_data,
                        vec![num_routes, out_features, in_features],
                        dtype,
                        device.clone(),
                    )?;
                    let bias =
                        read_opt_tensor(&mut r, vec![num_routes, out_features], dtype, &device)?;
                    SequentialLayer::RoutedLinear(RoutedLinear::from_weights(weight, bias)?)
                }
                LAYER_TAG_LAYERNORM => {
                    let normalized_shape = r.read_usize()?;
                    let eps = r.read_f32()?;
                    let gamma = read_opt_tensor(&mut r, vec![normalized_shape], dtype, &device)?;
                    let beta = read_opt_tensor(&mut r, vec![normalized_shape], dtype, &device)?;
                    SequentialLayer::LayerNorm(LayerNorm::from_weights(
                        normalized_shape,
                        eps,
                        gamma,
                        beta,
                        dtype,
                        device.clone(),
                    )?)
                }
                LAYER_TAG_RMSNORM => {
                    let normalized_shape = r.read_usize()?;
                    let eps = r.read_f32()?;
                    let g_data = r.read_f32_vec()?;
                    let gamma =
                        Tensor::parameter(g_data, vec![normalized_shape], dtype, device.clone())?;
                    SequentialLayer::RMSNorm(RMSNorm::from_weight(normalized_shape, eps, gamma)?)
                }
                LAYER_TAG_CONV2D => SequentialLayer::Conv2d(read_conv2d(&mut r, dtype, &device)?),
                LAYER_TAG_DEPTHWISE_CONV2D => {
                    let in_channels = r.read_usize()?;
                    let depth_multiplier = r.read_usize()?;
                    let kh = r.read_usize()?;
                    let kw = r.read_usize()?;
                    let sh = r.read_usize()?;
                    let sw = r.read_usize()?;
                    let ph = r.read_usize()?;
                    let pw = r.read_usize()?;
                    let dh = r.read_usize()?;
                    let dw_dil = r.read_usize()?;
                    let out_channels = in_channels
                        .checked_mul(depth_multiplier)
                        .ok_or(OchreError::CorruptedDitFile)?;
                    let w_data = r.read_f32_vec()?;
                    let weight = Tensor::parameter(
                        w_data,
                        vec![out_channels, 1, kh, kw],
                        dtype,
                        device.clone(),
                    )?;
                    let bias = read_opt_tensor(&mut r, vec![out_channels], dtype, &device)?;
                    if in_channels == 0
                        || depth_multiplier == 0
                        || kh == 0
                        || kw == 0
                        || sh == 0
                        || sw == 0
                        || dh == 0
                        || dw_dil == 0
                    {
                        return Err(OchreError::CorruptedDitFile);
                    }
                    SequentialLayer::DepthwiseConv2d(DepthwiseConv2d {
                        weight,
                        bias,
                        in_channels,
                        depth_multiplier,
                        out_channels,
                        kernel_size: (kh, kw),
                        stride: (sh, sw),
                        padding: (ph, pw),
                        dilation: (dh, dw_dil),
                        dtype,
                        device: device.clone(),
                    })
                }
                LAYER_TAG_MAXPOOL2D => {
                    let kh = r.read_usize()?;
                    let kw = r.read_usize()?;
                    let sh = r.read_usize()?;
                    let sw = r.read_usize()?;
                    let ph = r.read_usize()?;
                    let pw = r.read_usize()?;
                    SequentialLayer::MaxPool2d(MaxPool2d::new((kh, kw), (sh, sw), (ph, pw))?)
                }
                LAYER_TAG_AVGPOOL2D => {
                    let kh = r.read_usize()?;
                    let kw = r.read_usize()?;
                    let sh = r.read_usize()?;
                    let sw = r.read_usize()?;
                    let ph = r.read_usize()?;
                    let pw = r.read_usize()?;
                    SequentialLayer::AvgPool2d(AvgPool2d::new((kh, kw), (sh, sw), (ph, pw))?)
                }
                LAYER_TAG_GLOBAL_AVGPOOL2D => {
                    let keep_dims = r.read_bool()?;
                    SequentialLayer::GlobalAvgPool2d(GlobalAvgPool2d::with_keep_dims(keep_dims))
                }
                LAYER_TAG_BATCHNORM2D => {
                    SequentialLayer::BatchNorm2d(read_batchnorm2d(&mut r, dtype, &device)?)
                }
                LAYER_TAG_FLATTEN => {
                    let start_dim = r.read_usize()?;
                    SequentialLayer::Flatten(Flatten::with_start_dim(start_dim))
                }
                LAYER_TAG_RESIDUAL_BLOCK => {
                    let in_channels = r.read_usize()?;
                    let out_channels = r.read_usize()?;
                    let sh = r.read_usize()?;
                    let sw = r.read_usize()?;
                    let conv1 = read_conv2d(&mut r, dtype, &device)?;
                    let bn1 = read_batchnorm2d(&mut r, dtype, &device)?;
                    let conv2 = read_conv2d(&mut r, dtype, &device)?;
                    let bn2 = read_batchnorm2d(&mut r, dtype, &device)?;
                    let has_ds = r.read_bool()?;
                    let downsample = if has_ds {
                        let ds_c = read_conv2d(&mut r, dtype, &device)?;
                        let ds_bn = read_batchnorm2d(&mut r, dtype, &device)?;
                        Some((ds_c, ds_bn))
                    } else {
                        None
                    };
                    SequentialLayer::ResidualBlock(ResidualBlock {
                        conv1,
                        bn1,
                        conv2,
                        bn2,
                        downsample,
                        in_channels,
                        out_channels,
                        stride: (sh, sw),
                    })
                }
                _ => return Err(OchreError::CorruptedDitFile),
            };
            layers.push(layer);
        }

        Ok(Self {
            layers,
            device,
            dtype,
            training,
            optim_state: PersistentOptimState::default(),
        })
    }
}

fn parse_sample_shape(sample_shape: &[usize]) -> OchreResult<DimState> {
    match sample_shape {
        [d] if *d > 0 => Ok(DimState::Flat(*d)),
        [c, h, w] if *c > 0 && *h > 0 && *w > 0 => Ok(DimState::Nchw {
            c: *c,
            h: *h,
            w: *w,
        }),
        _ => Err(OchreError::InvalidParameter(format!(
            "Sequential expects per-sample input shape [D] or [C, H, W] with positive dims, got {:?} ( >_< )",
            sample_shape
        ))),
    }
}

#[allow(clippy::too_many_arguments)]
fn validate_fit_inputs(
    layers: &[SequentialLayer],
    x: &[f32],
    n_samples: usize,
    in_dim: usize,
    y_class: Option<&[usize]>,
    y_reg: Option<&[f32]>,
    out_dim: usize,
    epochs: usize,
    batch_size: usize,
    loss: LossKind,
) -> OchreResult<()> {
    if layers.is_empty() || n_samples == 0 || in_dim == 0 || out_dim == 0 {
        return Err(OchreError::EmptyData);
    }
    if epochs == 0 || batch_size == 0 {
        return Err(OchreError::InvalidParameter(
            "epochs and batch_size must be > 0 ( >_< )".to_string(),
        ));
    }
    if x.len() != n_samples * in_dim {
        return Err(OchreError::DimensionMismatch {
            expected_rows: n_samples,
            expected_cols: in_dim,
            actual_rows: x.len(),
            actual_cols: 1,
        });
    }
    match loss {
        LossKind::CrossEntropy => {
            let yc = y_class.ok_or_else(|| {
                OchreError::InvalidParameter(
                    "CrossEntropy loss requires y_class targets ( >_< )".to_string(),
                )
            })?;
            if yc.len() != n_samples {
                return Err(OchreError::LengthMismatch {
                    features: n_samples,
                    targets: yc.len(),
                });
            }
            for &cls in yc {
                if cls >= out_dim {
                    return Err(OchreError::InvalidParameter(format!(
                        "Class label {cls} exceeds out_dim={out_dim} ( >_< )"
                    )));
                }
            }
        }
        LossKind::MSE | LossKind::BCEWithLogits => {
            let yr = y_reg.ok_or_else(|| {
                OchreError::InvalidParameter(format!(
                    "{loss:?} loss requires y_reg targets ( >_< )"
                ))
            })?;
            if yr.len() != n_samples * out_dim {
                return Err(OchreError::DimensionMismatch {
                    expected_rows: n_samples,
                    expected_cols: out_dim,
                    actual_rows: yr.len(),
                    actual_cols: 1,
                });
            }
        }
    }
    Ok(())
}

fn build_plan(layers: &[SequentialLayer], in_state: DimState) -> OchreResult<SequentialPlan> {
    let mut cur = in_state;
    let mut max_dim = in_state.elems();
    let mut layer_out_states = Vec::with_capacity(layers.len());
    let mut param_ranges = Vec::new();
    let mut dropout_indices = Vec::new();

    for (idx, layer) in layers.iter().enumerate() {
        cur = layer.output_state(cur)?;
        max_dim = max_dim.max(cur.elems());
        layer_out_states.push(cur);
        for (sub_idx, p) in layer_param_slices(layer).into_iter().enumerate() {
            param_ranges.push((idx, sub_idx, p.len()));
        }
        if matches!(layer, SequentialLayer::Dropout(_)) {
            dropout_indices.push(idx);
        }
    }

    Ok(SequentialPlan {
        in_state,
        layer_out_states,
        max_dim,
        out_dim: cur.elems(),
        param_ranges,
        dropout_indices,
    })
}

fn validate_route_ids(
    layers: &[SequentialLayer],
    route_ids: Option<&[usize]>,
    n_samples: usize,
) -> OchreResult<()> {
    let Some(routes) = route_ids else {
        return Ok(());
    };
    if routes.len() != n_samples {
        return Err(OchreError::InvalidParameter(format!(
            "route_ids length {} does not match n_samples={n_samples} ( >_< )",
            routes.len()
        )));
    }
    for layer in layers {
        if let SequentialLayer::RoutedLinear(rl) = layer {
            for &r in routes {
                if r >= rl.num_routes {
                    return Err(OchreError::InvalidParameter(format!(
                        "route_id {r} out of range for RoutedLinear(num_routes={}) ( >_< )",
                        rl.num_routes
                    )));
                }
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn forward_layer_raw(
    layer: &mut SequentialLayer,
    in_st: DimState,
    out_st: DimState,
    in_slice: &[f32],
    out_slice: &mut [f32],
    mask_slice: &mut [f32],
    indices_buf: &mut [usize],
    batch_routes: &[usize],
    scratch: &mut LayerScratch,
    bs: usize,
    training: bool,
    backend: &Backend<'_>,
) -> OchreResult<()> {
    match layer {
        SequentialLayer::Linear(lin) => {
            if matches!(backend, Backend::Cpu) {
                let bias = lin.bias.as_ref().map(|b| b.data.as_slice());
                sgemm_bias_act(
                    bs,
                    lin.out_features,
                    lin.in_features,
                    in_slice,
                    &lin.weight.data,
                    bias,
                    EpilogueAct::None,
                    out_slice,
                    false,
                    true,
                )
            } else {
                lin.forward_raw(in_slice, bs, out_slice)
            }
        }
        SequentialLayer::Dropout(drop) => {
            drop.forward_raw(in_slice, out_slice, mask_slice, training)
        }
        SequentialLayer::Embedding(emb) => {
            for (dst, &val) in indices_buf.iter_mut().zip(in_slice.iter()) {
                *dst = val.max(0.0) as usize;
            }
            emb.forward_raw(indices_buf, out_slice)
        }
        SequentialLayer::EmbeddingBag(eb) => {
            let bag_len = in_st.elems();
            eb.forward_raw_f32(in_slice, bs, bag_len, out_slice)
        }
        SequentialLayer::GroupedEmbeddingBag(geb) => {
            let bag_len = in_st.elems();
            geb.forward_raw_f32(in_slice, bs, bag_len, out_slice)
        }
        SequentialLayer::RoutedLinear(rl) => rl.forward_raw(in_slice, batch_routes, bs, out_slice),
        SequentialLayer::ReLU => {
            if matches!(backend, Backend::Cpu) {
                out_slice.copy_from_slice(in_slice);
                simd_relu_inplace(out_slice);
                Ok(())
            } else {
                Activation::ReLU.forward_raw(in_slice, out_slice, &DeviceType::Cpu)
            }
        }
        SequentialLayer::Sigmoid => {
            if matches!(backend, Backend::Cpu) {
                simd_sigmoid_into(in_slice, out_slice);
                Ok(())
            } else {
                Activation::Sigmoid.forward_raw(in_slice, out_slice, &DeviceType::Cpu)
            }
        }
        SequentialLayer::Tanh => {
            if matches!(backend, Backend::Cpu) {
                simd_tanh_into(in_slice, out_slice);
                Ok(())
            } else {
                Activation::Tanh.forward_raw(in_slice, out_slice, &DeviceType::Cpu)
            }
        }
        SequentialLayer::GELU => {
            if matches!(backend, Backend::Cpu) {
                simd_gelu_fwd_into(in_slice, out_slice);
            } else {
                let res = backend.gelu_f32(in_slice);
                out_slice.copy_from_slice(&res);
            }
            Ok(())
        }
        SequentialLayer::SiLU => {
            if matches!(backend, Backend::Cpu) {
                simd_silu_fwd_into(in_slice, out_slice);
            } else {
                let res = backend.silu_f32(in_slice);
                out_slice.copy_from_slice(&res);
            }
            Ok(())
        }
        SequentialLayer::CReLU => {
            Activation::CReLU.forward_raw(in_slice, out_slice, &DeviceType::Cpu)
        }
        SequentialLayer::SCReLU => {
            Activation::SCReLU.forward_raw(in_slice, out_slice, &DeviceType::Cpu)
        }
        SequentialLayer::LayerNorm(ln) => {
            let rows = (bs * in_st.elems()) / ln.normalized_shape;
            let (out, mean, rstd) = ln.forward_raw(in_slice, rows)?;
            out_slice.copy_from_slice(&out);
            scratch.mean = mean;
            scratch.inv_std = rstd;
            Ok(())
        }
        SequentialLayer::RMSNorm(rn) => {
            let rows = (bs * in_st.elems()) / rn.normalized_shape;
            let (out, rstd) = rn.forward_raw(in_slice, rows)?;
            out_slice.copy_from_slice(&out);
            scratch.inv_std = rstd;
            Ok(())
        }
        SequentialLayer::Conv2d(conv) => {
            let (_, h, w) = in_st.require_nchw("Conv2d")?;
            conv.forward_raw(in_slice, bs, h, w, out_slice)
        }
        SequentialLayer::DepthwiseConv2d(dw) => {
            let (_, h, w) = in_st.require_nchw("DepthwiseConv2d")?;
            dw.forward_raw(in_slice, bs, h, w, out_slice)
        }
        SequentialLayer::MaxPool2d(pool) => {
            let (c, h, w) = in_st.require_nchw("MaxPool2d")?;
            let argmax =
                pool.forward_raw(in_slice, bs, c, h, w, out_slice, &backend_dev(backend))?;
            scratch.argmax = argmax;
            Ok(())
        }
        SequentialLayer::AvgPool2d(pool) => {
            let (c, h, w) = in_st.require_nchw("AvgPool2d")?;
            pool.forward_raw(in_slice, bs, c, h, w, out_slice, &backend_dev(backend))
        }
        SequentialLayer::GlobalAvgPool2d(gap) => {
            let (c, h, w) = in_st.require_nchw("GlobalAvgPool2d")?;
            gap.forward_raw(in_slice, bs, c, h, w, out_slice)
        }
        SequentialLayer::BatchNorm2d(bn) => {
            let (_, h, w) = in_st.require_nchw("BatchNorm2d")?;
            let (mean, inv_std) = bn.forward_raw(in_slice, bs, h, w, out_slice)?;
            scratch.mean = mean;
            scratch.inv_std = inv_std;
            Ok(())
        }
        SequentialLayer::Flatten(_) => {
            out_slice.copy_from_slice(in_slice);
            Ok(())
        }
        SequentialLayer::ResidualBlock(rb) => {
            let (_, in_h, in_w) = in_st.require_nchw("ResidualBlock")?;
            let (_, out_h, out_w) = out_st.require_nchw("ResidualBlock")?;
            let mid_len = bs * rb.out_channels * out_h * out_w;
            scratch.c1_out.resize(mid_len, 0.0);
            scratch.b1_out.resize(mid_len, 0.0);
            scratch.r1_out.resize(mid_len, 0.0);
            scratch.c2_out.resize(mid_len, 0.0);
            scratch.sum_out.resize(mid_len, 0.0);

            rb.conv1
                .forward_raw(in_slice, bs, in_h, in_w, &mut scratch.c1_out)?;
            let (m1, i1) =
                rb.bn1
                    .forward_raw(&scratch.c1_out, bs, out_h, out_w, &mut scratch.b1_out)?;
            scratch.b1_mean = m1;
            scratch.b1_inv = i1;
            simd_relu_into(&scratch.b1_out, &mut scratch.r1_out);
            rb.conv2
                .forward_raw(&scratch.r1_out, bs, out_h, out_w, &mut scratch.c2_out)?;
            let (m2, i2) =
                rb.bn2
                    .forward_raw(&scratch.c2_out, bs, out_h, out_w, &mut scratch.sum_out)?;
            scratch.b2_mean = m2;
            scratch.b2_inv = i2;

            if let Some((ref ds_c, ref mut ds_bn)) = rb.downsample {
                scratch.ds_c_out.resize(mid_len, 0.0);
                scratch.d_tmp1.resize(mid_len, 0.0);
                ds_c.forward_raw(in_slice, bs, in_h, in_w, &mut scratch.ds_c_out)?;
                let (md, id) =
                    ds_bn.forward_raw(&scratch.ds_c_out, bs, out_h, out_w, &mut scratch.d_tmp1)?;
                scratch.ds_b_mean = md;
                scratch.ds_b_inv = id;
                simd_add_relu_into(&mut scratch.sum_out, &scratch.d_tmp1, out_slice);
            } else {
                simd_add_relu_into(&mut scratch.sum_out, in_slice, out_slice);
            }
            Ok(())
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn backward_layer_raw(
    layer: &SequentialLayer,
    in_st: DimState,
    out_st: DimState,
    x_act: &[f32],
    y_act: &[f32],
    dy_slice: &[f32],
    mut dx_slice: Option<&mut [f32]>,
    param_grads: &mut [Vec<f32>],
    dropout_mask: &[f32],
    batch_indices: &[usize],
    batch_routes: &[usize],
    scratch: &mut LayerScratch,
    bs: usize,
    device: &DeviceType,
) -> OchreResult<()> {
    match layer {
        SequentialLayer::Linear(lin) => {
            let (dw, db) = if lin.bias.is_some() {
                let (w_part, b_part) = param_grads.split_at_mut(1);
                (&mut w_part[0][..], Some(&mut b_part[0][..]))
            } else {
                (&mut param_grads[0][..], None)
            };
            lin.backward_raw(x_act, dy_slice, bs, dx_slice, dw, db)
        }
        SequentialLayer::Embedding(emb) => {
            emb.backward_raw(batch_indices, dy_slice, &mut param_grads[0])
        }
        SequentialLayer::EmbeddingBag(eb) => {
            let bag_len = in_st.elems();
            let (dw, db) = if eb.bias.is_some() {
                let (w_part, b_part) = param_grads.split_at_mut(1);
                (&mut w_part[0][..], Some(&mut b_part[0][..]))
            } else {
                (&mut param_grads[0][..], None)
            };
            eb.backward_raw_f32(x_act, bs, bag_len, dy_slice, dw, db)?;
            if let Some(dx) = dx_slice {
                dx.fill(0.0);
            }
            Ok(())
        }
        SequentialLayer::GroupedEmbeddingBag(geb) => {
            let bag_len = in_st.elems();
            let (dw, db) = if geb.inner.bias.is_some() {
                let (w_part, b_part) = param_grads.split_at_mut(1);
                (&mut w_part[0][..], Some(&mut b_part[0][..]))
            } else {
                (&mut param_grads[0][..], None)
            };
            geb.backward_raw_f32(x_act, bs, bag_len, dy_slice, dw, db)?;
            if let Some(dx) = dx_slice {
                dx.fill(0.0);
            }
            Ok(())
        }
        SequentialLayer::RoutedLinear(rl) => {
            let (dw, db) = if rl.bias.is_some() {
                let (w_part, b_part) = param_grads.split_at_mut(1);
                (&mut w_part[0][..], Some(&mut b_part[0][..]))
            } else {
                (&mut param_grads[0][..], None)
            };
            rl.backward_raw(x_act, dy_slice, batch_routes, bs, dx_slice, dw, db)
        }
        SequentialLayer::Dropout(drop) => {
            if let Some(dx) = dx_slice {
                drop.backward_raw(dy_slice, dropout_mask, dx)?;
            }
            Ok(())
        }
        SequentialLayer::ReLU => {
            // Note: y_act > 0.0 <=> x_act > 0.0, so this works identically for both fused Linear+ReLU and unfused ReLU.
            if let Some(dx) = dx_slice {
                simd_relu_bwd_into(dy_slice, y_act, dx);
            }
            Ok(())
        }
        SequentialLayer::Sigmoid | SequentialLayer::Tanh => {
            if let Some(dx) = dx_slice
                && let Some(act) = layer.as_activation()
            {
                act.backward_raw(x_act, y_act, dy_slice, dx, device)?;
            }
            Ok(())
        }
        SequentialLayer::GELU => {
            if let Some(dx) = dx_slice {
                if matches!(device, DeviceType::Cpu) {
                    simd_gelu_bwd_into(dy_slice, x_act, dx);
                } else {
                    Activation::GELU.backward_raw(x_act, y_act, dy_slice, dx, device)?;
                }
            }
            Ok(())
        }
        SequentialLayer::SiLU => {
            if let Some(dx) = dx_slice {
                if matches!(device, DeviceType::Cpu) {
                    simd_silu_bwd_into(dy_slice, x_act, dx);
                } else {
                    Activation::SiLU.backward_raw(x_act, y_act, dy_slice, dx, device)?;
                }
            }
            Ok(())
        }
        SequentialLayer::CReLU => {
            if let Some(dx) = dx_slice {
                Activation::CReLU.backward_raw(x_act, y_act, dy_slice, dx, device)?;
            }
            Ok(())
        }
        SequentialLayer::SCReLU => {
            if let Some(dx) = dx_slice {
                Activation::SCReLU.backward_raw(x_act, y_act, dy_slice, dx, device)?;
            }
            Ok(())
        }
        SequentialLayer::LayerNorm(ln) => {
            let rows = (bs * in_st.elems()) / ln.normalized_shape;
            let (dx, dgamma, dbeta) =
                ln.backward_raw(dy_slice, x_act, &scratch.mean, &scratch.inv_std, rows)?;
            if let Some(dx_buf) = dx_slice {
                dx_buf.copy_from_slice(&dx);
            }
            let mut cursor = 0usize;
            if ln.gamma.is_some() {
                param_grads[cursor].copy_from_slice(&dgamma);
                cursor += 1;
            }
            if ln.beta.is_some() {
                param_grads[cursor].copy_from_slice(&dbeta);
            }
            Ok(())
        }
        SequentialLayer::RMSNorm(rn) => {
            let rows = (bs * in_st.elems()) / rn.normalized_shape;
            let (dx, dgamma) = rn.backward_raw(dy_slice, x_act, &scratch.inv_std, rows)?;
            if let Some(dx_buf) = dx_slice {
                dx_buf.copy_from_slice(&dx);
            }
            param_grads[0].copy_from_slice(&dgamma);
            Ok(())
        }
        SequentialLayer::Conv2d(conv) => {
            let (_, h, w) = in_st.require_nchw("Conv2d")?;
            let (dw, db) = if conv.bias.is_some() {
                let (w_part, b_part) = param_grads.split_at_mut(1);
                (&mut w_part[0][..], Some(&mut b_part[0][..]))
            } else {
                (&mut param_grads[0][..], None)
            };
            conv.backward_raw(x_act, dy_slice, bs, h, w, dx_slice, dw, db)
        }
        SequentialLayer::DepthwiseConv2d(dw_layer) => {
            let (_, h, w) = in_st.require_nchw("DepthwiseConv2d")?;
            let (dw, db) = if dw_layer.bias.is_some() {
                let (w_part, b_part) = param_grads.split_at_mut(1);
                (&mut w_part[0][..], Some(&mut b_part[0][..]))
            } else {
                (&mut param_grads[0][..], None)
            };
            dw_layer.backward_raw(x_act, dy_slice, bs, h, w, dx_slice, dw, db)
        }
        SequentialLayer::MaxPool2d(pool) => {
            if let Some(dx) = dx_slice {
                let (c, in_h, in_w) = in_st.require_nchw("MaxPool2d")?;
                let (_, out_h, out_w) = out_st.require_nchw("MaxPool2d")?;
                pool.backward_raw_nchw(
                    dy_slice,
                    &scratch.argmax,
                    bs * c,
                    in_h * in_w,
                    out_h * out_w,
                    dx,
                    device,
                )?;
            }
            Ok(())
        }
        SequentialLayer::AvgPool2d(pool) => {
            if let Some(dx) = dx_slice {
                let (c, in_h, in_w) = in_st.require_nchw("AvgPool2d")?;
                let (_, out_h, out_w) = out_st.require_nchw("AvgPool2d")?;
                pool.backward_raw(dy_slice, bs, c, in_h, in_w, out_h, out_w, dx, device)?;
            }
            Ok(())
        }
        SequentialLayer::GlobalAvgPool2d(gap) => {
            if let Some(dx) = dx_slice {
                let (c, in_h, in_w) = in_st.require_nchw("GlobalAvgPool2d")?;
                gap.backward_raw(dy_slice, bs, c, in_h, in_w, dx)?;
            }
            Ok(())
        }
        SequentialLayer::BatchNorm2d(bn) => {
            let (_, h, w) = in_st.require_nchw("BatchNorm2d")?;
            let (dg, db) = if bn.affine {
                let (w_part, b_part) = param_grads.split_at_mut(1);
                (Some(&mut w_part[0][..]), Some(&mut b_part[0][..]))
            } else {
                (None, None)
            };
            bn.backward_raw(
                x_act,
                dy_slice,
                &scratch.mean,
                &scratch.inv_std,
                bs,
                h,
                w,
                dx_slice,
                dg,
                db,
            )
        }
        SequentialLayer::Flatten(_) => {
            if let Some(dx) = dx_slice {
                dx.copy_from_slice(dy_slice);
            }
            Ok(())
        }
        SequentialLayer::ResidualBlock(rb) => {
            let (_, in_h, in_w) = in_st.require_nchw("ResidualBlock")?;
            let (_, out_h, out_w) = out_st.require_nchw("ResidualBlock")?;
            let mid_len = bs * rb.out_channels * out_h * out_w;
            let in_len = bs * rb.in_channels * in_h * in_w;
            scratch.d_sum.resize(mid_len, 0.0);
            scratch.d_tmp1.resize(mid_len, 0.0);
            scratch.d_tmp2.resize(mid_len, 0.0);

            simd_relu_bwd_into(dy_slice, &scratch.sum_out, &mut scratch.d_sum);

            // Parameter layout matches ResidualBlock::parameters_mut:
            // conv1(w[,b]), bn1([w,b]), conv2(w[,b]), bn2([w,b]), downsample?(ds_conv(w[,b]), ds_bn([w,b]))
            let mut p_idx = 0usize;
            let c1_w_idx = p_idx;
            p_idx += 1;
            let c1_b_idx = if rb.conv1.bias.is_some() {
                p_idx += 1;
                Some(p_idx - 1)
            } else {
                None
            };
            let bn1_w_idx = if rb.bn1.affine {
                p_idx += 2;
                Some((p_idx - 2, p_idx - 1))
            } else {
                None
            };
            let c2_w_idx = p_idx;
            p_idx += 1;
            let c2_b_idx = if rb.conv2.bias.is_some() {
                p_idx += 1;
                Some(p_idx - 1)
            } else {
                None
            };
            let bn2_w_idx = if rb.bn2.affine {
                p_idx += 2;
                Some((p_idx - 2, p_idx - 1))
            } else {
                None
            };

            // bn2 backward: d_sum -> d_tmp1
            {
                let (dg_opt, db_opt) = if let Some((gi, _)) = bn2_w_idx {
                    let (_, tail) = param_grads.split_at_mut(gi);
                    let (g_part, b_part) = tail.split_at_mut(1);
                    (Some(&mut g_part[0][..]), Some(&mut b_part[0][..]))
                } else {
                    (None, None)
                };
                rb.bn2.backward_raw(
                    &scratch.c2_out,
                    &scratch.d_sum,
                    &scratch.b2_mean,
                    &scratch.b2_inv,
                    bs,
                    out_h,
                    out_w,
                    Some(&mut scratch.d_tmp1),
                    dg_opt,
                    db_opt,
                )?;
            }

            // conv2 backward: d_tmp1 -> d_tmp2
            {
                let (_, tail) = param_grads.split_at_mut(c2_w_idx);
                let (dw_slice, db_opt) = if c2_b_idx.is_some() {
                    let (w_part, b_part) = tail.split_at_mut(1);
                    (&mut w_part[0][..], Some(&mut b_part[0][..]))
                } else {
                    (&mut tail[0][..], None)
                };
                rb.conv2.backward_raw(
                    &scratch.r1_out,
                    &scratch.d_tmp1,
                    bs,
                    out_h,
                    out_w,
                    Some(&mut scratch.d_tmp2),
                    dw_slice,
                    db_opt,
                )?;
            }

            // relu1 backward in-place into d_tmp2
            simd_relu_bwd_inplace(&mut scratch.d_tmp2, &scratch.b1_out);

            // bn1 backward: d_tmp2 -> d_tmp1
            {
                let (dg_opt, db_opt) = if let Some((gi, _)) = bn1_w_idx {
                    let (_, tail) = param_grads.split_at_mut(gi);
                    let (g_part, b_part) = tail.split_at_mut(1);
                    (Some(&mut g_part[0][..]), Some(&mut b_part[0][..]))
                } else {
                    (None, None)
                };
                rb.bn1.backward_raw(
                    &scratch.c1_out,
                    &scratch.d_tmp2,
                    &scratch.b1_mean,
                    &scratch.b1_inv,
                    bs,
                    out_h,
                    out_w,
                    Some(&mut scratch.d_tmp1),
                    dg_opt,
                    db_opt,
                )?;
            }

            // conv1 backward: d_tmp1 -> dx_main (dx_slice)
            {
                let (_, tail) = param_grads.split_at_mut(c1_w_idx);
                let (dw_slice, db_opt) = if c1_b_idx.is_some() {
                    let (w_part, b_part) = tail.split_at_mut(1);
                    (&mut w_part[0][..], Some(&mut b_part[0][..]))
                } else {
                    (&mut tail[0][..], None)
                };
                rb.conv1.backward_raw(
                    x_act,
                    &scratch.d_tmp1,
                    bs,
                    in_h,
                    in_w,
                    dx_slice.as_deref_mut(),
                    dw_slice,
                    db_opt,
                )?;
            }

            // shortcut branch
            if let Some((ref ds_c, ref ds_bn)) = rb.downsample {
                let dsc_w_idx = p_idx;
                p_idx += 1;
                let dsc_b_idx = if ds_c.bias.is_some() {
                    p_idx += 1;
                    Some(p_idx - 1)
                } else {
                    None
                };
                let dsbn_w_idx = if ds_bn.affine {
                    Some((p_idx, p_idx + 1))
                } else {
                    None
                };

                {
                    let (dg_opt, db_opt) = if let Some((gi, _)) = dsbn_w_idx {
                        let (_, tail) = param_grads.split_at_mut(gi);
                        let (g_part, b_part) = tail.split_at_mut(1);
                        (Some(&mut g_part[0][..]), Some(&mut b_part[0][..]))
                    } else {
                        (None, None)
                    };
                    ds_bn.backward_raw(
                        &scratch.ds_c_out,
                        &scratch.d_sum,
                        &scratch.ds_b_mean,
                        &scratch.ds_b_inv,
                        bs,
                        out_h,
                        out_w,
                        Some(&mut scratch.d_tmp1),
                        dg_opt,
                        db_opt,
                    )?;
                }

                if dx_slice.is_some() {
                    scratch.dx_skip.resize(in_len, 0.0);
                }
                {
                    let (_, tail) = param_grads.split_at_mut(dsc_w_idx);
                    let (dw_slice, db_opt) = if dsc_b_idx.is_some() {
                        let (w_part, b_part) = tail.split_at_mut(1);
                        (&mut w_part[0][..], Some(&mut b_part[0][..]))
                    } else {
                        (&mut tail[0][..], None)
                    };
                    ds_c.backward_raw(
                        x_act,
                        &scratch.d_tmp1,
                        bs,
                        in_h,
                        in_w,
                        if dx_slice.is_some() {
                            Some(&mut scratch.dx_skip[..in_len])
                        } else {
                            None
                        },
                        dw_slice,
                        db_opt,
                    )?;
                }
                if let Some(dx_buf) = dx_slice {
                    for (dst, &s) in dx_buf.iter_mut().zip(scratch.dx_skip[..in_len].iter()) {
                        *dst += s;
                    }
                }
            } else if let Some(dx_buf) = dx_slice {
                for (dst, &s) in dx_buf.iter_mut().zip(scratch.d_sum.iter()) {
                    *dst += s;
                }
            }
            Ok(())
        }
    }
}

fn backend_dev(backend: &Backend<'_>) -> DeviceType {
    match backend {
        Backend::Cpu => DeviceType::Cpu,
        Backend::CudaSingle(id) => DeviceType::Gpu(*id),
        Backend::CudaMulti(ids) => DeviceType::MultiGpu(ids.to_vec()),
        Backend::Wgpu => DeviceType::Wgpu,
        Backend::Tpu(id) => DeviceType::Tpu(*id),
    }
}

fn gather_batch_x(
    src: &[f32],
    cols: usize,
    perm: &[usize],
    shuffle: bool,
    start: usize,
    dst: &mut [f32],
) {
    if !shuffle {
        let len = perm.len() * cols;
        dst.copy_from_slice(&src[start * cols..start * cols + len]);
    } else {
        for (row_i, &idx) in perm.iter().enumerate() {
            let s = &src[idx * cols..(idx + 1) * cols];
            let d = &mut dst[row_i * cols..(row_i + 1) * cols];
            d.copy_from_slice(s);
        }
    }
}

fn gather_batch_class(
    src: &[usize],
    perm: &[usize],
    shuffle: bool,
    start: usize,
    dst: &mut [usize],
) {
    if !shuffle {
        dst.copy_from_slice(&src[start..start + perm.len()]);
    } else {
        for (i, &idx) in perm.iter().enumerate() {
            dst[i] = src[idx];
        }
    }
}

fn layer_param_count(layer: &SequentialLayer) -> usize {
    layer.parameters().len()
}

fn layer_param_slices(layer: &SequentialLayer) -> Vec<&[f32]> {
    layer
        .parameters()
        .into_iter()
        .map(|t| t.data.as_slice())
        .collect()
}

fn layer_param_slices_mut(layer: &mut SequentialLayer) -> Vec<&mut [f32]> {
    layer
        .parameters_mut()
        .into_iter()
        .map(|t| t.data.as_mut_slice())
        .collect()
}

fn collect_param_slices_mut(layers: &mut [SequentialLayer]) -> Vec<&mut [f32]> {
    let mut out = Vec::new();
    for layer in layers.iter_mut() {
        out.extend(layer_param_slices_mut(layer));
    }
    out
}

fn dtype_to_tag(dtype: DType) -> u8 {
    match dtype {
        DType::F32 => 0,
        DType::BF16 => 1,
        DType::F16 => 2,
    }
}

fn tag_to_dtype(tag: u8) -> OchreResult<DType> {
    match tag {
        0 => Ok(DType::F32),
        1 => Ok(DType::BF16),
        2 => Ok(DType::F16),
        _ => Err(OchreError::CorruptedDitFile),
    }
}

fn write_opt_tensor_data(buf: &mut Vec<u8>, t: &Option<Tensor>) {
    match t {
        Some(tensor) => {
            write_bool(buf, true);
            write_f32_vec(buf, &tensor.data);
        }
        None => write_bool(buf, false),
    }
}

fn read_opt_tensor(
    r: &mut ByteReader<'_>,
    shape: Vec<usize>,
    dtype: DType,
    device: &DeviceType,
) -> OchreResult<Option<Tensor>> {
    if r.read_bool()? {
        let data = r.read_f32_vec()?;
        Ok(Some(Tensor::parameter(data, shape, dtype, device.clone())?))
    } else {
        Ok(None)
    }
}

fn write_conv2d(buf: &mut Vec<u8>, c: &Conv2d) {
    write_usize(buf, c.in_channels);
    write_usize(buf, c.out_channels);
    write_usize(buf, c.kernel_size.0);
    write_usize(buf, c.kernel_size.1);
    write_usize(buf, c.stride.0);
    write_usize(buf, c.stride.1);
    write_usize(buf, c.padding.0);
    write_usize(buf, c.padding.1);
    write_usize(buf, c.dilation.0);
    write_usize(buf, c.dilation.1);
    write_usize(buf, c.groups);
    write_f32_vec(buf, &c.weight.data);
    write_opt_tensor_data(buf, &c.bias);
}

fn read_conv2d(r: &mut ByteReader<'_>, dtype: DType, device: &DeviceType) -> OchreResult<Conv2d> {
    let in_channels = r.read_usize()?;
    let out_channels = r.read_usize()?;
    let kh = r.read_usize()?;
    let kw = r.read_usize()?;
    let sh = r.read_usize()?;
    let sw = r.read_usize()?;
    let ph = r.read_usize()?;
    let pw = r.read_usize()?;
    let dh = r.read_usize()?;
    let dw = r.read_usize()?;
    let groups = r.read_usize()?;
    if groups == 0 || !in_channels.is_multiple_of(groups) {
        return Err(OchreError::CorruptedDitFile);
    }
    let in_per_g = in_channels / groups;
    let w_data = r.read_f32_vec()?;
    let weight = Tensor::parameter(
        w_data,
        vec![out_channels, in_per_g, kh, kw],
        dtype,
        device.clone(),
    )?;
    let bias = read_opt_tensor(r, vec![out_channels], dtype, device)?;
    Conv2d::from_weights(weight, bias, (sh, sw), (ph, pw), (dh, dw), groups)
}

fn write_batchnorm2d(buf: &mut Vec<u8>, bn: &BatchNorm2d) {
    write_usize(buf, bn.num_features);
    write_f32(buf, bn.eps);
    write_f32(buf, bn.momentum);
    write_bool(buf, bn.affine);
    write_bool(buf, bn.training);
    write_opt_tensor_data(buf, &bn.weight);
    write_opt_tensor_data(buf, &bn.bias);
    write_f32_vec(buf, &bn.running_mean);
    write_f32_vec(buf, &bn.running_var);
}

fn read_batchnorm2d(
    r: &mut ByteReader<'_>,
    dtype: DType,
    device: &DeviceType,
) -> OchreResult<BatchNorm2d> {
    let num_features = r.read_usize()?;
    let eps = r.read_f32()?;
    let momentum = r.read_f32()?;
    let affine = r.read_bool()?;
    let training = r.read_bool()?;
    let weight = read_opt_tensor(r, vec![num_features], dtype, device)?;
    let bias = read_opt_tensor(r, vec![num_features], dtype, device)?;
    let running_mean = r.read_f32_vec()?;
    let running_var = r.read_f32_vec()?;
    if num_features == 0
        || running_mean.len() != num_features
        || running_var.len() != num_features
        || !eps.is_finite()
        || eps < 0.0
        || !momentum.is_finite()
        || !(0.0..=1.0).contains(&momentum)
    {
        return Err(OchreError::CorruptedDitFile);
    }
    Ok(BatchNorm2d {
        num_features,
        eps,
        momentum,
        affine,
        training,
        weight,
        bias,
        running_mean,
        running_var,
        dtype,
        device: device.clone(),
    })
}

// ============================================================================
// CPU Hot-Path Fused & Zero-Allocation Helpers
// ============================================================================

/// Zero-allocation CPU CrossEntropy forward + backward writing gradients into `d_logits`
/// using vectorized `simd_exp_sub_max_sum` (single pass, no duplicate `exp()` calls).
fn cpu_cross_entropy_grad_into(
    logits: &[f32],
    targets: &[usize],
    rows: usize,
    cols: usize,
    d_logits: &mut [f32],
) -> f32 {
    let inv_rows = 1.0f64 / (rows as f64);
    let inv_rows_f32 = inv_rows as f32;
    let mut total_loss = 0.0f64;
    for r in 0..rows {
        let row = &logits[r * cols..(r + 1) * cols];
        let drow = &mut d_logits[r * cols..(r + 1) * cols];
        let tgt = targets[r];
        let (max_v, sum_exp) = simd_exp_sub_max_sum(row, drow);
        let sum_exp_d = sum_exp as f64;
        let log_z = (max_v as f64) + sum_exp_d.ln();
        total_loss += log_z - (row[tgt] as f64);
        let scale = (inv_rows / sum_exp_d) as f32;
        for dst in drow.iter_mut() {
            *dst *= scale;
        }
        drow[tgt] -= inv_rows_f32;
    }
    (total_loss * inv_rows) as f32
}

/// Numerically stable Binary Cross-Entropy with Logits for soft targets in `[0, 1]`.
/// Loss: `max(x, 0) - x * y + log(1 + exp(-|x|))`; Grad: `(sigmoid(x) - y) / N`.
fn cpu_bce_with_logits_grad_into(
    logits: &[f32],
    targets: &[f32],
    rows: usize,
    cols: usize,
    d_logits: &mut [f32],
) -> f32 {
    let n = rows * cols;
    let inv_n = 1.0f32 / (n.max(1) as f32);
    let mut total_loss = 0.0f64;
    for i in 0..n {
        let x = logits[i];
        let y = targets[i];
        let abs_x = x.abs();
        let loss_i = x.max(0.0) - x * y + (-abs_x).exp().ln_1p();
        total_loss += loss_i as f64;
        let sig = if x >= 0.0 {
            1.0 / (1.0 + (-x).exp())
        } else {
            let ex = x.exp();
            ex / (1.0 + ex)
        };
        d_logits[i] = (sig - y) * inv_n;
    }
    (total_loss / (rows.max(1) as f64)) as f32
}

/// Fuses `Linear` (`sgemm` + `add_bias`) + `Activation` inside the L1-hot GEMM epilogue on CPU.
fn linear_fused_act_cpu(
    lin: &Linear,
    act: Activation,
    x: &[f32],
    batch: usize,
    out: &mut [f32],
) -> OchreResult<()> {
    let epilogue_act = match act {
        Activation::ReLU => EpilogueAct::ReLU,
        Activation::Sigmoid => EpilogueAct::Sigmoid,
        Activation::Tanh => EpilogueAct::Tanh,
        Activation::GELU => EpilogueAct::GELU,
        Activation::SiLU => EpilogueAct::SiLU,
        Activation::CReLU => EpilogueAct::CReLU,
        Activation::SCReLU => EpilogueAct::SCReLU,
    };
    let bias = lin.bias.as_ref().map(|b| b.data.as_slice());
    sgemm_bias_act(
        batch,
        lin.out_features,
        lin.in_features,
        x,
        &lin.weight.data,
        bias,
        epilogue_act,
        out,
        false,
        true,
    )
}

/// Eval-mode BatchNorm2d forward without mutating or cloning `BatchNorm2d`.
fn bn2d_eval_into(bn: &BatchNorm2d, x: &[f32], batch: usize, h: usize, w: usize, out: &mut [f32]) {
    let c = bn.num_features;
    let plane = h * w;
    if batch == 0 || c == 0 || plane == 0 {
        return;
    }
    let eps_d = bn.eps as f64;
    let gamma = bn.weight.as_ref().map(|t| t.data.as_slice());
    let beta = bn.bias.as_ref().map(|t| t.data.as_slice());

    let mut scale_shift = vec![0.0f32; 2 * c];
    let (scale, shift) = scale_shift.split_at_mut(c);
    for ch in 0..c {
        let mu = bn.running_mean[ch] as f64;
        let var = bn.running_var[ch] as f64;
        let istd = 1.0 / (var + eps_d).sqrt();
        let g = gamma.map_or(1.0f64, |gd| gd[ch] as f64);
        let bt = beta.map_or(0.0f64, |bd| bd[ch] as f64);
        scale[ch] = (g * istd) as f32;
        shift[ch] = (bt - g * mu * istd) as f32;
    }

    let sample_stride = c * plane;
    let total_elems = batch * sample_stride;
    let apply_sample = |b: usize, dst_b: &mut [f32]| {
        let src_b = &x[b * sample_stride..(b + 1) * sample_stride];
        for ch in 0..c {
            let sc = scale[ch];
            let sh = shift[ch];
            let dst_c = &mut dst_b[ch * plane..(ch + 1) * plane];
            let src_c = &src_b[ch * plane..(ch + 1) * plane];
            for (d, &s) in dst_c.iter_mut().zip(src_c.iter()) {
                *d = s * sc + sh;
            }
        }
    };

    if total_elems >= 16_384 && batch >= 2 {
        out.par_chunks_mut(sample_stride)
            .enumerate()
            .for_each(|(b, dst_b)| apply_sample(b, dst_b));
    } else {
        for (b, dst_b) in out.chunks_mut(sample_stride).enumerate() {
            apply_sample(b, dst_b);
        }
    }
}

/// Zero-weight-clone eval forward pass over `&SequentialLayer`.
#[allow(clippy::too_many_arguments)]
fn forward_layer_eval_ref(
    layer: &SequentialLayer,
    in_st: DimState,
    out_st: DimState,
    in_slice: &[f32],
    out_slice: &mut [f32],
    indices_buf: &mut [usize],
    batch_routes: &[usize],
    scratch: &mut LayerScratch,
    bs: usize,
    backend: &Backend<'_>,
) -> OchreResult<()> {
    match layer {
        SequentialLayer::Linear(lin) => {
            if matches!(backend, Backend::Cpu) {
                let bias = lin.bias.as_ref().map(|b| b.data.as_slice());
                sgemm_bias_act(
                    bs,
                    lin.out_features,
                    lin.in_features,
                    in_slice,
                    &lin.weight.data,
                    bias,
                    EpilogueAct::None,
                    out_slice,
                    false,
                    true,
                )
            } else {
                lin.forward_raw(in_slice, bs, out_slice)
            }
        }
        SequentialLayer::Dropout(_) | SequentialLayer::Flatten(_) => {
            out_slice.copy_from_slice(in_slice);
            Ok(())
        }
        SequentialLayer::Embedding(emb) => {
            for (dst, &val) in indices_buf.iter_mut().zip(in_slice.iter()) {
                *dst = val.max(0.0) as usize;
            }
            emb.forward_raw(indices_buf, out_slice)
        }
        SequentialLayer::EmbeddingBag(eb) => {
            let bag_len = in_st.elems();
            eb.forward_raw_f32(in_slice, bs, bag_len, out_slice)
        }
        SequentialLayer::GroupedEmbeddingBag(geb) => {
            let bag_len = in_st.elems();
            geb.forward_raw_f32(in_slice, bs, bag_len, out_slice)
        }
        SequentialLayer::RoutedLinear(rl) => rl.forward_raw(in_slice, batch_routes, bs, out_slice),
        SequentialLayer::ReLU => {
            if matches!(backend, Backend::Cpu) {
                out_slice.copy_from_slice(in_slice);
                simd_relu_inplace(out_slice);
                Ok(())
            } else {
                Activation::ReLU.forward_raw(in_slice, out_slice, &DeviceType::Cpu)
            }
        }
        SequentialLayer::Sigmoid => {
            if matches!(backend, Backend::Cpu) {
                simd_sigmoid_into(in_slice, out_slice);
                Ok(())
            } else {
                Activation::Sigmoid.forward_raw(in_slice, out_slice, &DeviceType::Cpu)
            }
        }
        SequentialLayer::Tanh => {
            if matches!(backend, Backend::Cpu) {
                simd_tanh_into(in_slice, out_slice);
                Ok(())
            } else {
                Activation::Tanh.forward_raw(in_slice, out_slice, &DeviceType::Cpu)
            }
        }
        SequentialLayer::GELU => {
            if matches!(backend, Backend::Cpu) {
                simd_gelu_fwd_into(in_slice, out_slice);
            } else {
                let res = backend.gelu_f32(in_slice);
                out_slice.copy_from_slice(&res);
            }
            Ok(())
        }
        SequentialLayer::SiLU => {
            if matches!(backend, Backend::Cpu) {
                simd_silu_fwd_into(in_slice, out_slice);
            } else {
                let res = backend.silu_f32(in_slice);
                out_slice.copy_from_slice(&res);
            }
            Ok(())
        }
        SequentialLayer::CReLU => {
            Activation::CReLU.forward_raw(in_slice, out_slice, &DeviceType::Cpu)
        }
        SequentialLayer::SCReLU => {
            Activation::SCReLU.forward_raw(in_slice, out_slice, &DeviceType::Cpu)
        }
        SequentialLayer::LayerNorm(ln) => {
            let rows = (bs * in_st.elems()) / ln.normalized_shape;
            let (out, _, _) = ln.forward_raw(in_slice, rows)?;
            out_slice.copy_from_slice(&out);
            Ok(())
        }
        SequentialLayer::RMSNorm(rn) => {
            let rows = (bs * in_st.elems()) / rn.normalized_shape;
            let (out, _) = rn.forward_raw(in_slice, rows)?;
            out_slice.copy_from_slice(&out);
            Ok(())
        }
        SequentialLayer::Conv2d(conv) => {
            let (_, h, w) = in_st.require_nchw("Conv2d")?;
            conv.forward_raw(in_slice, bs, h, w, out_slice)
        }
        SequentialLayer::DepthwiseConv2d(dw) => {
            let (_, h, w) = in_st.require_nchw("DepthwiseConv2d")?;
            dw.forward_raw(in_slice, bs, h, w, out_slice)
        }
        SequentialLayer::MaxPool2d(pool) => {
            let (c, h, w) = in_st.require_nchw("MaxPool2d")?;
            let _ = pool.forward_raw(in_slice, bs, c, h, w, out_slice, &backend_dev(backend))?;
            Ok(())
        }
        SequentialLayer::AvgPool2d(pool) => {
            let (c, h, w) = in_st.require_nchw("AvgPool2d")?;
            pool.forward_raw(in_slice, bs, c, h, w, out_slice, &backend_dev(backend))
        }
        SequentialLayer::GlobalAvgPool2d(gap) => {
            let (c, h, w) = in_st.require_nchw("GlobalAvgPool2d")?;
            gap.forward_raw(in_slice, bs, c, h, w, out_slice)
        }
        SequentialLayer::BatchNorm2d(bn) => {
            let (_, h, w) = in_st.require_nchw("BatchNorm2d")?;
            bn2d_eval_into(bn, in_slice, bs, h, w, out_slice);
            Ok(())
        }
        SequentialLayer::ResidualBlock(rb) => {
            let (_, in_h, in_w) = in_st.require_nchw("ResidualBlock")?;
            let (_, out_h, out_w) = out_st.require_nchw("ResidualBlock")?;
            let mid_len = bs * rb.out_channels * out_h * out_w;
            scratch.c1_out.resize(mid_len, 0.0);
            scratch.r1_out.resize(mid_len, 0.0);
            scratch.c2_out.resize(mid_len, 0.0);

            rb.conv1
                .forward_raw(in_slice, bs, in_h, in_w, &mut scratch.c1_out)?;
            bn2d_eval_into(
                &rb.bn1,
                &scratch.c1_out,
                bs,
                out_h,
                out_w,
                &mut scratch.r1_out,
            );
            simd_relu_inplace(&mut scratch.r1_out);
            rb.conv2
                .forward_raw(&scratch.r1_out, bs, out_h, out_w, &mut scratch.c2_out)?;
            bn2d_eval_into(&rb.bn2, &scratch.c2_out, bs, out_h, out_w, out_slice);

            if let Some((ref ds_c, ref ds_bn)) = rb.downsample {
                scratch.ds_c_out.resize(mid_len, 0.0);
                scratch.d_tmp1.resize(mid_len, 0.0);
                ds_c.forward_raw(in_slice, bs, in_h, in_w, &mut scratch.ds_c_out)?;
                bn2d_eval_into(
                    ds_bn,
                    &scratch.ds_c_out,
                    bs,
                    out_h,
                    out_w,
                    &mut scratch.d_tmp1,
                );
                for (o, &idv) in out_slice.iter_mut().zip(scratch.d_tmp1.iter()) {
                    *o += idv;
                }
            } else {
                for (o, &idv) in out_slice.iter_mut().zip(in_slice.iter()) {
                    *o += idv;
                }
            }
            simd_relu_inplace(out_slice);
            Ok(())
        }
    }
}

// ============================================================================
// VRAM-Resident CUDA Sequential Training & Inference (Zero Per-Op Host Copies)
// ============================================================================

#[cfg(feature = "cuda-dynamic")]
fn can_use_cuda_vram(layers: &[SequentialLayer]) -> bool {
    layers.iter().all(|l| match l {
        SequentialLayer::Linear(_)
        | SequentialLayer::ReLU
        | SequentialLayer::Sigmoid
        | SequentialLayer::Tanh
        | SequentialLayer::GELU
        | SequentialLayer::SiLU
        | SequentialLayer::CReLU
        | SequentialLayer::SCReLU
        | SequentialLayer::EmbeddingBag(_)
        | SequentialLayer::GroupedEmbeddingBag(_)
        | SequentialLayer::RoutedLinear(_)
        | SequentialLayer::Dropout(_)
        | SequentialLayer::LayerNorm(_)
        | SequentialLayer::RMSNorm(_)
        | SequentialLayer::BatchNorm2d(_)
        | SequentialLayer::MaxPool2d(_)
        | SequentialLayer::GlobalAvgPool2d(_)
        | SequentialLayer::Flatten(_) => true,
        SequentialLayer::Conv2d(c) => c.groups == 1,
        SequentialLayer::ResidualBlock(rb) => {
            rb.conv1.groups == 1
                && rb.conv2.groups == 1
                && rb.downsample.as_ref().is_none_or(|(c, _)| c.groups == 1)
        }
        SequentialLayer::Embedding(_)
        | SequentialLayer::DepthwiseConv2d(_)
        | SequentialLayer::AvgPool2d(_) => false,
    })
}

#[cfg(feature = "cuda-dynamic")]
fn activation_kind_u32(layer: &SequentialLayer) -> Option<u32> {
    match layer {
        SequentialLayer::ReLU => Some(0),
        SequentialLayer::Sigmoid => Some(1),
        SequentialLayer::Tanh => Some(2),
        SequentialLayer::GELU => Some(3),
        SequentialLayer::SiLU => Some(4),
        SequentialLayer::CReLU => Some(5),
        SequentialLayer::SCReLU => Some(6),
        _ => None,
    }
}

#[cfg(feature = "cuda-dynamic")]
struct CudaBnState {
    rm: CudaDeviceBuf,
    rv: CudaDeviceBuf,
    smean: CudaDeviceBuf,
    sinv: CudaDeviceBuf,
}

#[cfg(feature = "cuda-dynamic")]
struct CudaRbState {
    bn1: CudaBnState,
    bn2: CudaBnState,
    ds_bn: Option<CudaBnState>,
    c1_out: CudaDeviceBuf,
    b1_out: CudaDeviceBuf,
    r1_out: CudaDeviceBuf,
    c2_out: CudaDeviceBuf,
    sum_out: CudaDeviceBuf,
    ds_c_out: Option<CudaDeviceBuf>,
    d_sum: CudaDeviceBuf,
    d_tmp1: CudaDeviceBuf,
    d_tmp2: CudaDeviceBuf,
    dx_skip: Option<CudaDeviceBuf>,
}

#[cfg(feature = "cuda-dynamic")]
enum CudaLayerAux {
    None,
    Dropout {
        mask: CudaDeviceBuf,
        seed: u64,
    },
    LayerNorm {
        mean: CudaDeviceBuf,
        rstd: CudaDeviceBuf,
    },
    RMSNorm {
        rstd: CudaDeviceBuf,
    },
    MaxPool2d {
        argmax: CudaDeviceBuf,
    },
    BatchNorm2d(CudaBnState),
    ResidualBlock(Box<CudaRbState>),
}

#[cfg(feature = "cuda-dynamic")]
fn max_conv_scratch_elems(
    layers: &[SequentialLayer],
    plan: &SequentialPlan,
    max_bs: usize,
) -> OchreResult<(usize, usize)> {
    let mut max_col = 1usize;
    let mut max_ymat = 1usize;
    let mut inspect_conv = |c: &Conv2d, in_h: usize, in_w: usize| -> OchreResult<()> {
        let (oh, ow) = c.output_shape(in_h, in_w)?;
        let rows = max_bs * oh * ow;
        let col_elems = rows * c.in_channels * c.kernel_size.0 * c.kernel_size.1;
        let ymat_elems = rows * c.out_channels;
        max_col = max_col.max(col_elems);
        max_ymat = max_ymat.max(ymat_elems);
        Ok(())
    };
    for (li, layer) in layers.iter().enumerate() {
        let in_st = if li == 0 {
            plan.in_state
        } else {
            plan.layer_out_states[li - 1]
        };
        match layer {
            SequentialLayer::Conv2d(c) => {
                let (_, h, w) = in_st.require_nchw("Conv2d")?;
                inspect_conv(c, h, w)?;
            }
            SequentialLayer::ResidualBlock(rb) => {
                let (_, in_h, in_w) = in_st.require_nchw("ResidualBlock")?;
                let (_, out_h, out_w) = plan.layer_out_states[li].require_nchw("ResidualBlock")?;
                inspect_conv(&rb.conv1, in_h, in_w)?;
                inspect_conv(&rb.conv2, out_h, out_w)?;
                if let Some((ref ds_c, _)) = rb.downsample {
                    inspect_conv(ds_c, in_h, in_w)?;
                }
            }
            _ => {}
        }
    }
    Ok((max_col, max_ymat))
}

#[cfg(feature = "cuda-dynamic")]
#[allow(clippy::too_many_arguments)]
fn cuda_conv2d_fwd_dev(
    sess: &mut CudaVramSession<'_>,
    c: &Conv2d,
    d_in: u64,
    d_w: u64,
    d_bias: Option<u64>,
    d_out: u64,
    d_col: u64,
    d_ymat: u64,
    bs: usize,
    in_h: usize,
    in_w: usize,
    dtype: DType,
) -> OchreResult<()> {
    let (oh, ow) = c.output_shape(in_h, in_w)?;
    let spatial = oh * ow;
    let total_rows = bs * spatial;
    let patch = c.in_channels * c.kernel_size.0 * c.kernel_size.1;
    sess.im2col_dev_f32(
        d_in,
        d_col,
        bs,
        c.in_channels,
        in_h,
        in_w,
        c.kernel_size.0,
        c.kernel_size.1,
        c.stride.0,
        c.stride.1,
        c.padding.0,
        c.padding.1,
        c.dilation.0,
        c.dilation.1,
        oh,
        ow,
    )?;
    sess.sgemm_dev(
        total_rows,
        c.out_channels,
        patch,
        d_col,
        d_w,
        d_ymat,
        false,
        true,
        1.0,
        0.0,
        dtype,
    )?;
    sess.nhwc_to_nchw_bias_dev_f32(
        d_ymat,
        d_bias.unwrap_or(0),
        d_out,
        bs,
        c.out_channels,
        spatial,
        d_bias.is_some(),
    )
}

#[cfg(feature = "cuda-dynamic")]
#[allow(clippy::too_many_arguments)]
fn cuda_conv2d_bwd_dev(
    sess: &mut CudaVramSession<'_>,
    c: &Conv2d,
    d_x: u64,
    d_dy: u64,
    d_w: u64,
    d_dx: Option<u64>,
    d_dw: u64,
    d_db: Option<u64>,
    d_col: u64,
    d_ymat: u64,
    bs: usize,
    in_h: usize,
    in_w: usize,
    dtype: DType,
) -> OchreResult<()> {
    let (oh, ow) = c.output_shape(in_h, in_w)?;
    let spatial = oh * ow;
    let total_rows = bs * spatial;
    let patch = c.in_channels * c.kernel_size.0 * c.kernel_size.1;

    sess.im2col_dev_f32(
        d_x,
        d_col,
        bs,
        c.in_channels,
        in_h,
        in_w,
        c.kernel_size.0,
        c.kernel_size.1,
        c.stride.0,
        c.stride.1,
        c.padding.0,
        c.padding.1,
        c.dilation.0,
        c.dilation.1,
        oh,
        ow,
    )?;
    sess.nchw_to_nhwc_dev_f32(d_dy, d_ymat, bs, c.out_channels, spatial)?;
    sess.sgemm_dev(
        c.out_channels,
        patch,
        total_rows,
        d_ymat,
        d_col,
        d_dw,
        true,
        false,
        1.0,
        0.0,
        dtype,
    )?;
    if let Some(db_ptr) = d_db {
        sess.sum_nchw_channel_dev_f32(d_dy, db_ptr, bs, c.out_channels, spatial)?;
    }
    if let Some(dx_ptr) = d_dx {
        sess.sgemm_dev(
            total_rows,
            patch,
            c.out_channels,
            d_ymat,
            d_w,
            d_col,
            false,
            false,
            1.0,
            0.0,
            dtype,
        )?;
        sess.col2im_dev_f32(
            d_col,
            dx_ptr,
            bs,
            c.in_channels,
            in_h,
            in_w,
            c.kernel_size.0,
            c.kernel_size.1,
            c.stride.0,
            c.stride.1,
            c.padding.0,
            c.padding.1,
            c.dilation.0,
            c.dilation.1,
            oh,
            ow,
        )?;
    }
    Ok(())
}

#[cfg(feature = "cuda-dynamic")]
impl Sequential {
    #[allow(clippy::too_many_arguments)]
    fn fit_nd_cuda_vram(
        &mut self,
        gpu_id: usize,
        plan: &SequentialPlan,
        x: &[f32],
        n_samples: usize,
        in_dim: usize,
        y_class: Option<&[usize]>,
        y_reg: Option<&[f32]>,
        out_dim: usize,
        epochs: usize,
        batch_size: usize,
        lr: f32,
        optimizer: OptimKind,
        loss: LossKind,
        weight_decay: f32,
        grad_clip: Option<f32>,
        shuffle: bool,
        seed: u64,
        lr_schedule: LrSchedule,
        reset_optimizer: bool,
        route_ids: Option<&[usize]>,
    ) -> Option<OchreResult<Vec<f32>>> {
        let max_bs = batch_size.min(n_samples);
        let dtype = self.dtype;
        let reuse_optim =
            !reset_optimizer && self.optim_state.matches(optimizer, &plan.param_ranges);
        let initial_opt_step = if reuse_optim {
            self.optim_state.step_count
        } else {
            0
        };

        cuda_nn::with_vram_session(gpu_id, |sess| {
            // 1. Upload full dataset to VRAM ONCE.
            let d_x_all = sess.upload_f32(x)?;
            let d_y_class_all = match y_class {
                Some(yc) => {
                    let u64s: Vec<u64> = yc.iter().map(|&v| v as u64).collect();
                    Some(sess.upload_u64(&u64s)?)
                }
                None => None,
            };
            let d_y_reg_all = match y_reg {
                Some(yr) => Some(sess.upload_f32(yr)?),
                None => None,
            };
            let d_routes_all = match route_ids {
                Some(r) => {
                    let u64s: Vec<u64> = r.iter().map(|&v| v as u64).collect();
                    Some(sess.upload_u64(&u64s)?)
                }
                None => None,
            };

            // 2. Upload all trainable parameters & allocate grads + optimizer state in VRAM ONCE.
            let n_params_total = plan.param_ranges.len();
            let mut d_params: Vec<CudaDeviceBuf> = Vec::with_capacity(n_params_total);
            let mut d_grads: Vec<CudaDeviceBuf> = Vec::with_capacity(n_params_total);
            let mut d_opt_m: Vec<CudaDeviceBuf> = Vec::with_capacity(n_params_total);
            let mut d_opt_v: Vec<CudaDeviceBuf> = Vec::with_capacity(n_params_total);
            let mut layer_param_offsets: Vec<usize> = Vec::with_capacity(self.layers.len());

            let mut p_cursor = 0usize;
            for layer in &self.layers {
                layer_param_offsets.push(p_cursor);
                for p_slice in layer_param_slices(layer) {
                    d_params.push(sess.upload_f32(p_slice)?);
                    d_grads.push(sess.alloc_zeros_f32(p_slice.len())?);
                    if reuse_optim {
                        d_opt_m.push(sess.upload_f32(&self.optim_state.m[p_cursor])?);
                        if matches!(optimizer, OptimKind::Adam | OptimKind::AdamW) {
                            d_opt_v.push(sess.upload_f32(&self.optim_state.v[p_cursor])?);
                        }
                    } else {
                        d_opt_m.push(sess.alloc_zeros_f32(p_slice.len())?);
                        if matches!(optimizer, OptimKind::Adam | OptimKind::AdamW) {
                            d_opt_v.push(sess.alloc_zeros_f32(p_slice.len())?);
                        }
                    }
                    p_cursor += 1;
                }
            }

            // 3. Pre-allocate activations, grad ping-pong, loss, and per-layer auxiliary buffers in VRAM ONCE.
            let mut d_acts: Vec<CudaDeviceBuf> = Vec::with_capacity(self.layers.len() + 1);
            d_acts.push(sess.alloc_f32(max_bs * in_dim)?);
            for st in &plan.layer_out_states {
                d_acts.push(sess.alloc_f32(max_bs * st.elems())?);
            }

            let mut d_grad_a = sess.alloc_f32(max_bs * plan.max_dim)?;
            let mut d_grad_b = sess.alloc_f32(max_bs * plan.max_dim)?;
            let d_batch_y_class = if y_class.is_some() {
                Some(sess.alloc_u64(max_bs)?)
            } else {
                None
            };
            let d_batch_y_reg = if y_reg.is_some() {
                Some(sess.alloc_f32(max_bs * out_dim)?)
            } else {
                None
            };
            let d_batch_routes = if route_ids.is_some() && shuffle {
                Some(sess.alloc_u64(max_bs)?)
            } else {
                None
            };
            let d_perm = if shuffle {
                Some(sess.alloc_u64(n_samples)?)
            } else {
                None
            };
            let loss_buf_len = match loss {
                LossKind::CrossEntropy => max_bs,
                LossKind::MSE | LossKind::BCEWithLogits => max_bs * out_dim,
            };
            let d_losses = sess.alloc_f32(loss_buf_len)?;
            let d_epoch_loss = sess.alloc_zeros_f32(1)?;
            let d_norm_sq = sess.alloc_zeros_f32(1)?;

            let (max_col, max_ymat) = max_conv_scratch_elems(&self.layers, plan, max_bs)?;
            let d_col = sess.alloc_f32(max_col)?;
            let d_ymat = sess.alloc_f32(max_ymat)?;

            let mut aux_states: Vec<CudaLayerAux> = Vec::with_capacity(self.layers.len());
            for (li, layer) in self.layers.iter().enumerate() {
                let in_st = if li == 0 {
                    plan.in_state
                } else {
                    plan.layer_out_states[li - 1]
                };
                let out_st = plan.layer_out_states[li];
                let aux = match layer {
                    SequentialLayer::Dropout(d) => CudaLayerAux::Dropout {
                        mask: sess.alloc_f32(max_bs * in_st.elems())?,
                        seed: d.seed,
                    },
                    SequentialLayer::LayerNorm(ln) => {
                        let max_rows = (max_bs * in_st.elems()) / ln.normalized_shape;
                        CudaLayerAux::LayerNorm {
                            mean: sess.alloc_f32(max_rows)?,
                            rstd: sess.alloc_f32(max_rows)?,
                        }
                    }
                    SequentialLayer::RMSNorm(rn) => {
                        let max_rows = (max_bs * in_st.elems()) / rn.normalized_shape;
                        CudaLayerAux::RMSNorm {
                            rstd: sess.alloc_f32(max_rows)?,
                        }
                    }
                    SequentialLayer::MaxPool2d(_) => CudaLayerAux::MaxPool2d {
                        argmax: sess.alloc_u64(max_bs * out_st.elems())?,
                    },
                    SequentialLayer::BatchNorm2d(bn) => CudaLayerAux::BatchNorm2d(CudaBnState {
                        rm: sess.upload_f32(&bn.running_mean)?,
                        rv: sess.upload_f32(&bn.running_var)?,
                        smean: sess.alloc_f32(bn.num_features)?,
                        sinv: sess.alloc_f32(bn.num_features)?,
                    }),
                    SequentialLayer::ResidualBlock(rb) => {
                        let mid_len = max_bs * out_st.elems();
                        let in_len = max_bs * in_st.elems();
                        let ds_bn = match &rb.downsample {
                            Some((_, bn)) => Some(CudaBnState {
                                rm: sess.upload_f32(&bn.running_mean)?,
                                rv: sess.upload_f32(&bn.running_var)?,
                                smean: sess.alloc_f32(bn.num_features)?,
                                sinv: sess.alloc_f32(bn.num_features)?,
                            }),
                            None => None,
                        };
                        let (ds_c_out, dx_skip) = if rb.downsample.is_some() {
                            (
                                Some(sess.alloc_f32(mid_len)?),
                                Some(sess.alloc_f32(in_len)?),
                            )
                        } else {
                            (None, None)
                        };
                        CudaLayerAux::ResidualBlock(Box::new(CudaRbState {
                            bn1: CudaBnState {
                                rm: sess.upload_f32(&rb.bn1.running_mean)?,
                                rv: sess.upload_f32(&rb.bn1.running_var)?,
                                smean: sess.alloc_f32(rb.bn1.num_features)?,
                                sinv: sess.alloc_f32(rb.bn1.num_features)?,
                            },
                            bn2: CudaBnState {
                                rm: sess.upload_f32(&rb.bn2.running_mean)?,
                                rv: sess.upload_f32(&rb.bn2.running_var)?,
                                smean: sess.alloc_f32(rb.bn2.num_features)?,
                                sinv: sess.alloc_f32(rb.bn2.num_features)?,
                            },
                            ds_bn,
                            c1_out: sess.alloc_f32(mid_len)?,
                            b1_out: sess.alloc_f32(mid_len)?,
                            r1_out: sess.alloc_f32(mid_len)?,
                            c2_out: sess.alloc_f32(mid_len)?,
                            sum_out: sess.alloc_f32(mid_len)?,
                            ds_c_out,
                            d_sum: sess.alloc_f32(mid_len)?,
                            d_tmp1: sess.alloc_f32(mid_len)?,
                            d_tmp2: sess.alloc_f32(mid_len)?,
                            dx_skip,
                        }))
                    }
                    _ => CudaLayerAux::None,
                };
                aux_states.push(aux);
            }

            let mut perm: Vec<usize> = (0..n_samples).collect();
            let mut perm_u64: Vec<u64> = vec![0; n_samples];
            let mut rng = FastRng::new(seed);
            let mut loss_history = Vec::with_capacity(epochs);
            let mut opt_step = initial_opt_step;
            let batches_per_epoch = n_samples.div_ceil(max_bs);
            let total_steps = epochs.saturating_mul(batches_per_epoch);
            let mut local_step = 0usize;
            let mut host_epoch_loss = [0.0f32; 1];

            // 4. Epoch & mini-batch loop (100% resident in VRAM, 1 scalar DtoH per epoch!)
            for _epoch in 0..epochs {
                sess.fill_f32(d_epoch_loss.ptr(), 0.0, 1)?;
                if shuffle {
                    rng.shuffle(&mut perm);
                    for (dst, &src) in perm_u64.iter_mut().zip(perm.iter()) {
                        *dst = src as u64;
                    }
                    if let Some(ref dp) = d_perm {
                        sess.htod_u64(dp, &perm_u64)?;
                    }
                }

                for start in (0..n_samples).step_by(max_bs) {
                    let end = (start + max_bs).min(n_samples);
                    let bs = end - start;

                    // Gather batch inputs & targets on GPU
                    if shuffle {
                        if let Some(ref dp) = d_perm {
                            let idx_ptr = dp.ptr_offset_u64(start);
                            sess.gather_rows_f32(
                                d_x_all.ptr(),
                                idx_ptr,
                                d_acts[0].ptr(),
                                bs,
                                in_dim,
                            )?;
                            if let (Some(yc_all), Some(yc_b)) = (&d_y_class_all, &d_batch_y_class) {
                                sess.gather_u64(yc_all.ptr(), idx_ptr, yc_b.ptr(), bs)?;
                            }
                            if let (Some(yr_all), Some(yr_b)) = (&d_y_reg_all, &d_batch_y_reg) {
                                sess.gather_rows_f32(
                                    yr_all.ptr(),
                                    idx_ptr,
                                    yr_b.ptr(),
                                    bs,
                                    out_dim,
                                )?;
                            }
                            if let (Some(r_all), Some(r_b)) = (&d_routes_all, &d_batch_routes) {
                                sess.gather_u64(r_all.ptr(), idx_ptr, r_b.ptr(), bs)?;
                            }
                        }
                    } else {
                        sess.copy_f32(
                            d_x_all.ptr_offset_f32(start * in_dim),
                            d_acts[0].ptr(),
                            bs * in_dim,
                        )?;
                    }
                    let d_routes_ptr = if shuffle {
                        d_batch_routes.as_ref().map_or(0, CudaDeviceBuf::ptr)
                    } else {
                        d_routes_all.as_ref().map_or(0, |b| b.ptr_offset_u64(start))
                    };

                    // Forward pass in VRAM
                    for (li, layer) in self.layers.iter().enumerate() {
                        let in_st = if li == 0 {
                            plan.in_state
                        } else {
                            plan.layer_out_states[li - 1]
                        };
                        let out_st = plan.layer_out_states[li];
                        let d_in = d_acts[li].ptr();
                        let d_out = d_acts[li + 1].ptr();
                        let po = layer_param_offsets[li];

                        match layer {
                            SequentialLayer::Linear(lin) => {
                                sess.sgemm_dev(
                                    bs,
                                    lin.out_features,
                                    lin.in_features,
                                    d_in,
                                    d_params[po].ptr(),
                                    d_out,
                                    false,
                                    true,
                                    1.0,
                                    0.0,
                                    dtype,
                                )?;
                                if lin.bias.is_some() {
                                    sess.add_bias_row_f32(
                                        d_out,
                                        d_params[po + 1].ptr(),
                                        bs,
                                        lin.out_features,
                                    )?;
                                }
                            }
                            SequentialLayer::ReLU
                            | SequentialLayer::Sigmoid
                            | SequentialLayer::Tanh
                            | SequentialLayer::GELU
                            | SequentialLayer::SiLU
                            | SequentialLayer::CReLU
                            | SequentialLayer::SCReLU => {
                                if let Some(kind) = activation_kind_u32(layer) {
                                    sess.act_fwd_f32(d_in, d_out, bs * in_st.elems(), kind)?;
                                }
                            }
                            SequentialLayer::EmbeddingBag(eb) => {
                                let bag_len = in_st.elems();
                                let d_bias = if eb.bias.is_some() {
                                    d_params[po + 1].ptr()
                                } else {
                                    0
                                };
                                let pad_idx = eb.padding_idx.map(|p| p as i64).unwrap_or(-1);
                                sess.embedding_bag_fwd_dev_f32(
                                    d_in,
                                    d_params[po].ptr(),
                                    d_bias,
                                    d_out,
                                    bs,
                                    bag_len,
                                    eb.embedding_dim,
                                    eb.num_embeddings,
                                    pad_idx,
                                    eb.mode as u32,
                                )?;
                            }
                            SequentialLayer::GroupedEmbeddingBag(geb) => {
                                let bag_len = in_st.elems() / geb.num_groups;
                                let d_bias = if geb.inner.bias.is_some() {
                                    d_params[po + 1].ptr()
                                } else {
                                    0
                                };
                                let pad_idx = geb.inner.padding_idx.map(|p| p as i64).unwrap_or(-1);
                                sess.embedding_bag_fwd_dev_f32(
                                    d_in,
                                    d_params[po].ptr(),
                                    d_bias,
                                    d_out,
                                    bs * geb.num_groups,
                                    bag_len,
                                    geb.inner.embedding_dim,
                                    geb.inner.num_embeddings,
                                    pad_idx,
                                    geb.inner.mode as u32,
                                )?;
                            }
                            SequentialLayer::RoutedLinear(rl) => {
                                let d_bias = if rl.bias.is_some() {
                                    d_params[po + 1].ptr()
                                } else {
                                    0
                                };
                                sess.routed_linear_fwd_dev_f32(
                                    d_in,
                                    d_params[po].ptr(),
                                    d_bias,
                                    d_routes_ptr,
                                    d_out,
                                    bs,
                                    rl.in_features,
                                    rl.out_features,
                                    rl.num_routes,
                                )?;
                            }
                            SequentialLayer::Dropout(drop) => {
                                let n = bs * in_st.elems();
                                if drop.p == 0.0 {
                                    sess.copy_f32(d_in, d_out, n)?;
                                } else if let CudaLayerAux::Dropout { mask, seed } =
                                    &mut aux_states[li]
                                {
                                    *seed = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
                                    sess.dropout_fwd_dev_f32(
                                        d_in,
                                        d_out,
                                        mask.ptr(),
                                        n,
                                        drop.p,
                                        *seed,
                                    )?;
                                }
                            }
                            SequentialLayer::LayerNorm(ln) => {
                                let rows = (bs * in_st.elems()) / ln.normalized_shape;
                                let (g_ptr, b_ptr) = match (ln.gamma.is_some(), ln.beta.is_some()) {
                                    (true, true) => (d_params[po].ptr(), d_params[po + 1].ptr()),
                                    (true, false) => (d_params[po].ptr(), 0),
                                    (false, true) => (0, d_params[po].ptr()),
                                    (false, false) => (0, 0),
                                };
                                if let CudaLayerAux::LayerNorm { mean, rstd } = &aux_states[li] {
                                    sess.layernorm_fwd_dev_f32(
                                        d_in,
                                        g_ptr,
                                        b_ptr,
                                        d_out,
                                        mean.ptr(),
                                        rstd.ptr(),
                                        rows,
                                        ln.normalized_shape,
                                        ln.gamma.is_some(),
                                        ln.beta.is_some(),
                                        ln.eps,
                                    )?;
                                }
                            }
                            SequentialLayer::RMSNorm(rn) => {
                                let rows = (bs * in_st.elems()) / rn.normalized_shape;
                                if let CudaLayerAux::RMSNorm { rstd } = &aux_states[li] {
                                    sess.rmsnorm_fwd_dev_f32(
                                        d_in,
                                        d_params[po].ptr(),
                                        d_out,
                                        rstd.ptr(),
                                        rows,
                                        rn.normalized_shape,
                                        rn.eps,
                                    )?;
                                }
                            }
                            SequentialLayer::Conv2d(c) => {
                                let (_, h, w) = in_st.require_nchw("Conv2d")?;
                                let bias_ptr = if c.bias.is_some() {
                                    Some(d_params[po + 1].ptr())
                                } else {
                                    None
                                };
                                cuda_conv2d_fwd_dev(
                                    sess,
                                    c,
                                    d_in,
                                    d_params[po].ptr(),
                                    bias_ptr,
                                    d_out,
                                    d_col.ptr(),
                                    d_ymat.ptr(),
                                    bs,
                                    h,
                                    w,
                                    dtype,
                                )?;
                            }
                            SequentialLayer::BatchNorm2d(bn) => {
                                let (_, h, w) = in_st.require_nchw("BatchNorm2d")?;
                                let (g_ptr, b_ptr) = if bn.affine {
                                    (d_params[po].ptr(), d_params[po + 1].ptr())
                                } else {
                                    (0, 0)
                                };
                                if let CudaLayerAux::BatchNorm2d(bns) = &aux_states[li] {
                                    sess.batchnorm2d_fwd_train_dev_f32(
                                        d_in,
                                        g_ptr,
                                        b_ptr,
                                        bns.rm.ptr(),
                                        bns.rv.ptr(),
                                        d_out,
                                        bns.smean.ptr(),
                                        bns.sinv.ptr(),
                                        bs,
                                        bn.num_features,
                                        h * w,
                                        bn.eps,
                                        bn.momentum,
                                        bn.affine,
                                    )?;
                                }
                            }
                            SequentialLayer::MaxPool2d(pool) => {
                                let (c, h, w) = in_st.require_nchw("MaxPool2d")?;
                                let (_, oh, ow) = out_st.require_nchw("MaxPool2d")?;
                                if let CudaLayerAux::MaxPool2d { argmax } = &aux_states[li] {
                                    sess.maxpool2d_fwd_dev_f32(
                                        d_in,
                                        d_out,
                                        argmax.ptr(),
                                        bs,
                                        c,
                                        h,
                                        w,
                                        pool.kernel_size.0,
                                        pool.kernel_size.1,
                                        pool.stride.0,
                                        pool.stride.1,
                                        pool.padding.0,
                                        pool.padding.1,
                                        oh,
                                        ow,
                                    )?;
                                }
                            }
                            SequentialLayer::GlobalAvgPool2d(_) => {
                                let (c, h, w) = in_st.require_nchw("GlobalAvgPool2d")?;
                                sess.global_avg_pool2d_fwd_dev_f32(d_in, d_out, bs * c, h * w)?;
                            }
                            SequentialLayer::Flatten(_) => {
                                sess.copy_f32(d_in, d_out, bs * in_st.elems())?;
                            }
                            SequentialLayer::ResidualBlock(rb) => {
                                let (_, in_h, in_w) = in_st.require_nchw("ResidualBlock")?;
                                let (_, out_h, out_w) = out_st.require_nchw("ResidualBlock")?;
                                let mid_len = bs * rb.out_channels * out_h * out_w;
                                let plane = out_h * out_w;
                                if let CudaLayerAux::ResidualBlock(rbs) = &aux_states[li] {
                                    let mut pi = po;
                                    let c1_w = d_params[pi].ptr();
                                    pi += 1;
                                    let c1_b = if rb.conv1.bias.is_some() {
                                        pi += 1;
                                        Some(d_params[pi - 1].ptr())
                                    } else {
                                        None
                                    };
                                    let (bn1_g, bn1_b) = if rb.bn1.affine {
                                        pi += 2;
                                        (d_params[pi - 2].ptr(), d_params[pi - 1].ptr())
                                    } else {
                                        (0, 0)
                                    };
                                    let c2_w = d_params[pi].ptr();
                                    pi += 1;
                                    let c2_b = if rb.conv2.bias.is_some() {
                                        pi += 1;
                                        Some(d_params[pi - 1].ptr())
                                    } else {
                                        None
                                    };
                                    let (bn2_g, bn2_b) = if rb.bn2.affine {
                                        pi += 2;
                                        (d_params[pi - 2].ptr(), d_params[pi - 1].ptr())
                                    } else {
                                        (0, 0)
                                    };

                                    cuda_conv2d_fwd_dev(
                                        sess,
                                        &rb.conv1,
                                        d_in,
                                        c1_w,
                                        c1_b,
                                        rbs.c1_out.ptr(),
                                        d_col.ptr(),
                                        d_ymat.ptr(),
                                        bs,
                                        in_h,
                                        in_w,
                                        dtype,
                                    )?;
                                    sess.batchnorm2d_fwd_train_dev_f32(
                                        rbs.c1_out.ptr(),
                                        bn1_g,
                                        bn1_b,
                                        rbs.bn1.rm.ptr(),
                                        rbs.bn1.rv.ptr(),
                                        rbs.b1_out.ptr(),
                                        rbs.bn1.smean.ptr(),
                                        rbs.bn1.sinv.ptr(),
                                        bs,
                                        rb.bn1.num_features,
                                        plane,
                                        rb.bn1.eps,
                                        rb.bn1.momentum,
                                        rb.bn1.affine,
                                    )?;
                                    sess.act_fwd_f32(
                                        rbs.b1_out.ptr(),
                                        rbs.r1_out.ptr(),
                                        mid_len,
                                        0,
                                    )?;
                                    cuda_conv2d_fwd_dev(
                                        sess,
                                        &rb.conv2,
                                        rbs.r1_out.ptr(),
                                        c2_w,
                                        c2_b,
                                        rbs.c2_out.ptr(),
                                        d_col.ptr(),
                                        d_ymat.ptr(),
                                        bs,
                                        out_h,
                                        out_w,
                                        dtype,
                                    )?;
                                    sess.batchnorm2d_fwd_train_dev_f32(
                                        rbs.c2_out.ptr(),
                                        bn2_g,
                                        bn2_b,
                                        rbs.bn2.rm.ptr(),
                                        rbs.bn2.rv.ptr(),
                                        rbs.sum_out.ptr(),
                                        rbs.bn2.smean.ptr(),
                                        rbs.bn2.sinv.ptr(),
                                        bs,
                                        rb.bn2.num_features,
                                        plane,
                                        rb.bn2.eps,
                                        rb.bn2.momentum,
                                        rb.bn2.affine,
                                    )?;

                                    if let (Some((ds_c, ds_bn)), Some(ds_bns), Some(ds_c_buf)) =
                                        (&rb.downsample, &rbs.ds_bn, &rbs.ds_c_out)
                                    {
                                        let dsc_w = d_params[pi].ptr();
                                        pi += 1;
                                        let dsc_b = if ds_c.bias.is_some() {
                                            pi += 1;
                                            Some(d_params[pi - 1].ptr())
                                        } else {
                                            None
                                        };
                                        let (dsbn_g, dsbn_b) = if ds_bn.affine {
                                            (d_params[pi].ptr(), d_params[pi + 1].ptr())
                                        } else {
                                            (0, 0)
                                        };
                                        cuda_conv2d_fwd_dev(
                                            sess,
                                            ds_c,
                                            d_in,
                                            dsc_w,
                                            dsc_b,
                                            ds_c_buf.ptr(),
                                            d_col.ptr(),
                                            d_ymat.ptr(),
                                            bs,
                                            in_h,
                                            in_w,
                                            dtype,
                                        )?;
                                        sess.batchnorm2d_fwd_train_dev_f32(
                                            ds_c_buf.ptr(),
                                            dsbn_g,
                                            dsbn_b,
                                            ds_bns.rm.ptr(),
                                            ds_bns.rv.ptr(),
                                            rbs.d_tmp1.ptr(),
                                            ds_bns.smean.ptr(),
                                            ds_bns.sinv.ptr(),
                                            bs,
                                            ds_bn.num_features,
                                            plane,
                                            ds_bn.eps,
                                            ds_bn.momentum,
                                            ds_bn.affine,
                                        )?;
                                        sess.add_inplace_dev_f32(
                                            rbs.sum_out.ptr(),
                                            rbs.d_tmp1.ptr(),
                                            mid_len,
                                        )?;
                                    } else {
                                        sess.add_inplace_dev_f32(rbs.sum_out.ptr(), d_in, mid_len)?;
                                    }
                                    sess.act_fwd_f32(rbs.sum_out.ptr(), d_out, mid_len, 0)?;
                                }
                            }
                            _ => {}
                        }
                    }

                    // Fused loss + grad + epoch_loss accumulation on GPU
                    let d_logits = d_acts[self.layers.len()].ptr();
                    match loss {
                        LossKind::CrossEntropy => {
                            let d_tgt = if shuffle {
                                d_batch_y_class.as_ref().map_or(0, CudaDeviceBuf::ptr)
                            } else {
                                d_y_class_all
                                    .as_ref()
                                    .map_or(0, |b| b.ptr_offset_u64(start))
                            };
                            sess.cross_entropy_grad_dev_f32(
                                d_logits,
                                d_tgt,
                                d_grad_a.ptr(),
                                d_losses.ptr(),
                                d_epoch_loss.ptr(),
                                bs,
                                out_dim,
                            )?;
                        }
                        LossKind::MSE => {
                            let d_tgt = if shuffle {
                                d_batch_y_reg.as_ref().map_or(0, CudaDeviceBuf::ptr)
                            } else {
                                d_y_reg_all
                                    .as_ref()
                                    .map_or(0, |b| b.ptr_offset_f32(start * out_dim))
                            };
                            sess.mse_grad_dev_f32(
                                d_logits,
                                d_tgt,
                                d_grad_a.ptr(),
                                d_losses.ptr(),
                                d_epoch_loss.ptr(),
                                bs,
                                out_dim,
                            )?;
                        }
                        LossKind::BCEWithLogits => {
                            let d_tgt = if shuffle {
                                d_batch_y_reg.as_ref().map_or(0, CudaDeviceBuf::ptr)
                            } else {
                                d_y_reg_all
                                    .as_ref()
                                    .map_or(0, |b| b.ptr_offset_f32(start * out_dim))
                            };
                            sess.bce_with_logits_grad_dev_f32(
                                d_logits,
                                d_tgt,
                                d_grad_a.ptr(),
                                d_losses.ptr(),
                                d_epoch_loss.ptr(),
                                bs,
                                out_dim,
                            )?;
                        }
                    }

                    // Backward pass in VRAM
                    let mut cur_is_a = true;
                    for li in (0..self.layers.len()).rev() {
                        let in_st = if li == 0 {
                            plan.in_state
                        } else {
                            plan.layer_out_states[li - 1]
                        };
                        let out_st = plan.layer_out_states[li];
                        let (d_dy, d_dx) = if cur_is_a {
                            (d_grad_a.ptr(), d_grad_b.ptr())
                        } else {
                            (d_grad_b.ptr(), d_grad_a.ptr())
                        };
                        let need_dx = li > 0;
                        let po = layer_param_offsets[li];
                        let d_x = d_acts[li].ptr();
                        let d_y = d_acts[li + 1].ptr();

                        match &self.layers[li] {
                            SequentialLayer::Linear(lin) => {
                                if need_dx {
                                    sess.sgemm_dev(
                                        bs,
                                        lin.in_features,
                                        lin.out_features,
                                        d_dy,
                                        d_params[po].ptr(),
                                        d_dx,
                                        false,
                                        false,
                                        1.0,
                                        0.0,
                                        dtype,
                                    )?;
                                }
                                sess.sgemm_dev(
                                    lin.out_features,
                                    lin.in_features,
                                    bs,
                                    d_dy,
                                    d_x,
                                    d_grads[po].ptr(),
                                    true,
                                    false,
                                    1.0,
                                    0.0,
                                    dtype,
                                )?;
                                if lin.bias.is_some() {
                                    sess.sum_rows_f32(
                                        d_dy,
                                        d_grads[po + 1].ptr(),
                                        bs,
                                        lin.out_features,
                                    )?;
                                }
                            }
                            SequentialLayer::ReLU
                            | SequentialLayer::Sigmoid
                            | SequentialLayer::Tanh
                            | SequentialLayer::GELU
                            | SequentialLayer::SiLU
                            | SequentialLayer::CReLU
                            | SequentialLayer::SCReLU => {
                                if need_dx && let Some(kind) = activation_kind_u32(&self.layers[li])
                                {
                                    sess.act_bwd_f32(
                                        d_x,
                                        d_y,
                                        d_dy,
                                        d_dx,
                                        bs * in_st.elems(),
                                        kind,
                                    )?;
                                }
                            }
                            SequentialLayer::EmbeddingBag(eb) => {
                                let bag_len = in_st.elems();
                                sess.fill_f32(d_grads[po].ptr(), 0.0, eb.weight.data.len())?;
                                let d_dbias = if eb.bias.is_some() {
                                    sess.fill_f32(d_grads[po + 1].ptr(), 0.0, eb.embedding_dim)?;
                                    d_grads[po + 1].ptr()
                                } else {
                                    0
                                };
                                let pad_idx = eb.padding_idx.map(|p| p as i64).unwrap_or(-1);
                                sess.embedding_bag_bwd_dev_f32(
                                    d_x,
                                    d_dy,
                                    d_grads[po].ptr(),
                                    d_dbias,
                                    bs,
                                    bag_len,
                                    eb.embedding_dim,
                                    eb.num_embeddings,
                                    pad_idx,
                                    eb.mode as u32,
                                )?;
                                if need_dx {
                                    sess.fill_f32(d_dx, 0.0, bs * bag_len)?;
                                }
                            }
                            SequentialLayer::GroupedEmbeddingBag(geb) => {
                                let total_bag_len = in_st.elems();
                                let bag_len = total_bag_len / geb.num_groups;
                                sess.fill_f32(d_grads[po].ptr(), 0.0, geb.inner.weight.data.len())?;
                                let d_dbias = if geb.inner.bias.is_some() {
                                    sess.fill_f32(
                                        d_grads[po + 1].ptr(),
                                        0.0,
                                        geb.inner.embedding_dim,
                                    )?;
                                    d_grads[po + 1].ptr()
                                } else {
                                    0
                                };
                                let pad_idx = geb.inner.padding_idx.map(|p| p as i64).unwrap_or(-1);
                                sess.embedding_bag_bwd_dev_f32(
                                    d_x,
                                    d_dy,
                                    d_grads[po].ptr(),
                                    d_dbias,
                                    bs * geb.num_groups,
                                    bag_len,
                                    geb.inner.embedding_dim,
                                    geb.inner.num_embeddings,
                                    pad_idx,
                                    geb.inner.mode as u32,
                                )?;
                                if need_dx {
                                    sess.fill_f32(d_dx, 0.0, bs * total_bag_len)?;
                                }
                            }
                            SequentialLayer::RoutedLinear(rl) => {
                                let d_dbias = if rl.bias.is_some() {
                                    d_grads[po + 1].ptr()
                                } else {
                                    0
                                };
                                sess.routed_linear_bwd_dev_f32(
                                    d_dy,
                                    d_x,
                                    d_params[po].ptr(),
                                    d_routes_ptr,
                                    d_dx,
                                    d_grads[po].ptr(),
                                    d_dbias,
                                    bs,
                                    rl.in_features,
                                    rl.out_features,
                                    rl.num_routes,
                                    need_dx,
                                )?;
                            }
                            SequentialLayer::Dropout(drop) => {
                                if need_dx {
                                    let n = bs * in_st.elems();
                                    if drop.p == 0.0 {
                                        sess.copy_f32(d_dy, d_dx, n)?;
                                    } else if let CudaLayerAux::Dropout { mask, .. } =
                                        &aux_states[li]
                                    {
                                        sess.mul_dev_f32(d_dy, mask.ptr(), d_dx, n)?;
                                    }
                                }
                            }
                            SequentialLayer::LayerNorm(ln) => {
                                let rows = (bs * in_st.elems()) / ln.normalized_shape;
                                let (g_ptr, dg_ptr, db_ptr) =
                                    match (ln.gamma.is_some(), ln.beta.is_some()) {
                                        (true, true) => (
                                            d_params[po].ptr(),
                                            d_grads[po].ptr(),
                                            d_grads[po + 1].ptr(),
                                        ),
                                        (true, false) => (d_params[po].ptr(), d_grads[po].ptr(), 0),
                                        (false, true) => (0, 0, d_grads[po].ptr()),
                                        (false, false) => (0, 0, 0),
                                    };
                                if let CudaLayerAux::LayerNorm { mean, rstd } = &aux_states[li] {
                                    sess.layernorm_bwd_dev_f32(
                                        d_dy,
                                        d_x,
                                        g_ptr,
                                        mean.ptr(),
                                        rstd.ptr(),
                                        d_dx,
                                        dg_ptr,
                                        db_ptr,
                                        rows,
                                        ln.normalized_shape,
                                        ln.gamma.is_some(),
                                        ln.beta.is_some(),
                                        need_dx,
                                    )?;
                                }
                            }
                            SequentialLayer::RMSNorm(rn) => {
                                let rows = (bs * in_st.elems()) / rn.normalized_shape;
                                if let CudaLayerAux::RMSNorm { rstd } = &aux_states[li] {
                                    sess.rmsnorm_bwd_dev_f32(
                                        d_dy,
                                        d_x,
                                        d_params[po].ptr(),
                                        rstd.ptr(),
                                        d_dx,
                                        d_grads[po].ptr(),
                                        rows,
                                        rn.normalized_shape,
                                        need_dx,
                                    )?;
                                }
                            }
                            SequentialLayer::Conv2d(c) => {
                                let (_, h, w) = in_st.require_nchw("Conv2d")?;
                                let db_ptr = if c.bias.is_some() {
                                    Some(d_grads[po + 1].ptr())
                                } else {
                                    None
                                };
                                cuda_conv2d_bwd_dev(
                                    sess,
                                    c,
                                    d_x,
                                    d_dy,
                                    d_params[po].ptr(),
                                    if need_dx { Some(d_dx) } else { None },
                                    d_grads[po].ptr(),
                                    db_ptr,
                                    d_col.ptr(),
                                    d_ymat.ptr(),
                                    bs,
                                    h,
                                    w,
                                    dtype,
                                )?;
                            }
                            SequentialLayer::BatchNorm2d(bn) => {
                                let (_, h, w) = in_st.require_nchw("BatchNorm2d")?;
                                let (g_ptr, dg_ptr, db_ptr) = if bn.affine {
                                    (d_params[po].ptr(), d_grads[po].ptr(), d_grads[po + 1].ptr())
                                } else {
                                    (0, 0, 0)
                                };
                                if let CudaLayerAux::BatchNorm2d(bns) = &aux_states[li] {
                                    sess.batchnorm2d_bwd_dev_f32(
                                        d_x,
                                        d_dy,
                                        g_ptr,
                                        bns.smean.ptr(),
                                        bns.sinv.ptr(),
                                        d_dx,
                                        dg_ptr,
                                        db_ptr,
                                        bs,
                                        bn.num_features,
                                        h * w,
                                        bn.affine,
                                        need_dx,
                                    )?;
                                }
                            }
                            SequentialLayer::MaxPool2d(_) => {
                                if need_dx
                                    && let CudaLayerAux::MaxPool2d { argmax } = &aux_states[li]
                                {
                                    sess.maxpool2d_bwd_dev_f32(
                                        d_dy,
                                        argmax.ptr(),
                                        d_dx,
                                        bs * in_st.elems(),
                                        bs * out_st.elems(),
                                    )?;
                                }
                            }
                            SequentialLayer::GlobalAvgPool2d(_) => {
                                if need_dx {
                                    let (c, h, w) = in_st.require_nchw("GlobalAvgPool2d")?;
                                    sess.global_avg_pool2d_bwd_dev_f32(
                                        d_dy,
                                        d_dx,
                                        bs * c * h * w,
                                        h * w,
                                    )?;
                                }
                            }
                            SequentialLayer::Flatten(_) => {
                                if need_dx {
                                    sess.copy_f32(d_dy, d_dx, bs * in_st.elems())?;
                                }
                            }
                            SequentialLayer::ResidualBlock(rb) => {
                                let (_, in_h, in_w) = in_st.require_nchw("ResidualBlock")?;
                                let (_, out_h, out_w) = out_st.require_nchw("ResidualBlock")?;
                                let mid_len = bs * rb.out_channels * out_h * out_w;
                                let in_len = bs * rb.in_channels * in_h * in_w;
                                let plane = out_h * out_w;
                                if let CudaLayerAux::ResidualBlock(rbs) = &aux_states[li] {
                                    let mut pi = po;
                                    let c1_w_i = pi;
                                    pi += 1;
                                    let c1_b_i = if rb.conv1.bias.is_some() {
                                        pi += 1;
                                        Some(pi - 1)
                                    } else {
                                        None
                                    };
                                    let bn1_i = if rb.bn1.affine {
                                        pi += 2;
                                        Some((pi - 2, pi - 1))
                                    } else {
                                        None
                                    };
                                    let c2_w_i = pi;
                                    pi += 1;
                                    let c2_b_i = if rb.conv2.bias.is_some() {
                                        pi += 1;
                                        Some(pi - 1)
                                    } else {
                                        None
                                    };
                                    let bn2_i = if rb.bn2.affine {
                                        pi += 2;
                                        Some((pi - 2, pi - 1))
                                    } else {
                                        None
                                    };

                                    // out ReLU bwd -> d_sum
                                    sess.act_bwd_f32(
                                        rbs.sum_out.ptr(),
                                        d_y,
                                        d_dy,
                                        rbs.d_sum.ptr(),
                                        mid_len,
                                        0,
                                    )?;
                                    // bn2 bwd: d_sum -> d_tmp1
                                    let (bn2_g, bn2_dg, bn2_db) =
                                        bn2_i.map_or((0, 0, 0), |(g, b)| {
                                            (d_params[g].ptr(), d_grads[g].ptr(), d_grads[b].ptr())
                                        });
                                    sess.batchnorm2d_bwd_dev_f32(
                                        rbs.c2_out.ptr(),
                                        rbs.d_sum.ptr(),
                                        bn2_g,
                                        rbs.bn2.smean.ptr(),
                                        rbs.bn2.sinv.ptr(),
                                        rbs.d_tmp1.ptr(),
                                        bn2_dg,
                                        bn2_db,
                                        bs,
                                        rb.bn2.num_features,
                                        plane,
                                        rb.bn2.affine,
                                        true,
                                    )?;
                                    // conv2 bwd: d_tmp1 -> d_tmp2
                                    cuda_conv2d_bwd_dev(
                                        sess,
                                        &rb.conv2,
                                        rbs.r1_out.ptr(),
                                        rbs.d_tmp1.ptr(),
                                        d_params[c2_w_i].ptr(),
                                        Some(rbs.d_tmp2.ptr()),
                                        d_grads[c2_w_i].ptr(),
                                        c2_b_i.map(|i| d_grads[i].ptr()),
                                        d_col.ptr(),
                                        d_ymat.ptr(),
                                        bs,
                                        out_h,
                                        out_w,
                                        dtype,
                                    )?;
                                    // relu1 bwd in-place into d_tmp2
                                    sess.act_bwd_f32(
                                        rbs.b1_out.ptr(),
                                        rbs.r1_out.ptr(),
                                        rbs.d_tmp2.ptr(),
                                        rbs.d_tmp2.ptr(),
                                        mid_len,
                                        0,
                                    )?;
                                    // bn1 bwd: d_tmp2 -> d_tmp1
                                    let (bn1_g, bn1_dg, bn1_db) =
                                        bn1_i.map_or((0, 0, 0), |(g, b)| {
                                            (d_params[g].ptr(), d_grads[g].ptr(), d_grads[b].ptr())
                                        });
                                    sess.batchnorm2d_bwd_dev_f32(
                                        rbs.c1_out.ptr(),
                                        rbs.d_tmp2.ptr(),
                                        bn1_g,
                                        rbs.bn1.smean.ptr(),
                                        rbs.bn1.sinv.ptr(),
                                        rbs.d_tmp1.ptr(),
                                        bn1_dg,
                                        bn1_db,
                                        bs,
                                        rb.bn1.num_features,
                                        plane,
                                        rb.bn1.affine,
                                        true,
                                    )?;
                                    // conv1 bwd: d_tmp1 -> d_dx
                                    cuda_conv2d_bwd_dev(
                                        sess,
                                        &rb.conv1,
                                        d_x,
                                        rbs.d_tmp1.ptr(),
                                        d_params[c1_w_i].ptr(),
                                        if need_dx { Some(d_dx) } else { None },
                                        d_grads[c1_w_i].ptr(),
                                        c1_b_i.map(|i| d_grads[i].ptr()),
                                        d_col.ptr(),
                                        d_ymat.ptr(),
                                        bs,
                                        in_h,
                                        in_w,
                                        dtype,
                                    )?;

                                    // shortcut branch
                                    if let (Some((ds_c, ds_bn)), Some(ds_bns), Some(ds_c_buf)) =
                                        (&rb.downsample, &rbs.ds_bn, &rbs.ds_c_out)
                                    {
                                        let dsc_w_i = pi;
                                        pi += 1;
                                        let dsc_b_i = if ds_c.bias.is_some() {
                                            pi += 1;
                                            Some(pi - 1)
                                        } else {
                                            None
                                        };
                                        let (dsbn_g, dsbn_dg, dsbn_db) = if ds_bn.affine {
                                            (
                                                d_params[pi].ptr(),
                                                d_grads[pi].ptr(),
                                                d_grads[pi + 1].ptr(),
                                            )
                                        } else {
                                            (0, 0, 0)
                                        };
                                        sess.batchnorm2d_bwd_dev_f32(
                                            ds_c_buf.ptr(),
                                            rbs.d_sum.ptr(),
                                            dsbn_g,
                                            ds_bns.smean.ptr(),
                                            ds_bns.sinv.ptr(),
                                            rbs.d_tmp1.ptr(),
                                            dsbn_dg,
                                            dsbn_db,
                                            bs,
                                            ds_bn.num_features,
                                            plane,
                                            ds_bn.affine,
                                            true,
                                        )?;
                                        let skip_ptr = if need_dx {
                                            rbs.dx_skip.as_ref().map(CudaDeviceBuf::ptr)
                                        } else {
                                            None
                                        };
                                        cuda_conv2d_bwd_dev(
                                            sess,
                                            ds_c,
                                            d_x,
                                            rbs.d_tmp1.ptr(),
                                            d_params[dsc_w_i].ptr(),
                                            skip_ptr,
                                            d_grads[dsc_w_i].ptr(),
                                            dsc_b_i.map(|i| d_grads[i].ptr()),
                                            d_col.ptr(),
                                            d_ymat.ptr(),
                                            bs,
                                            in_h,
                                            in_w,
                                            dtype,
                                        )?;
                                        if let Some(sp) = skip_ptr {
                                            sess.add_inplace_dev_f32(d_dx, sp, in_len)?;
                                        }
                                    } else if need_dx {
                                        sess.add_inplace_dev_f32(d_dx, rbs.d_sum.ptr(), in_len)?;
                                    }
                                }
                            }
                            _ => {}
                        }
                        cur_is_a = !cur_is_a;
                    }

                    // Global L2 grad clipping 100% in VRAM
                    if let Some(max_norm) = grad_clip
                        && max_norm > 0.0
                    {
                        sess.fill_f32(d_norm_sq.ptr(), 0.0, 1)?;
                        for (pi, &(_, _, len)) in plan.param_ranges.iter().enumerate() {
                            sess.reduce_sum_sq_add_f32(d_grads[pi].ptr(), d_norm_sq.ptr(), len)?;
                        }
                        for (pi, &(_, _, len)) in plan.param_ranges.iter().enumerate() {
                            sess.clip_scale_dev_f32(
                                d_grads[pi].ptr(),
                                d_norm_sq.ptr(),
                                max_norm,
                                len,
                            )?;
                        }
                    }

                    // Fused optimizer step 100% in VRAM
                    let step_lr = scheduled_lr(lr, lr_schedule, local_step, total_steps);
                    local_step = local_step.saturating_add(1);
                    opt_step = opt_step.saturating_add(1);
                    for (pi, &(_, _, len)) in plan.param_ranges.iter().enumerate() {
                        match optimizer {
                            OptimKind::AdamW => sess.adamw_step_dev_f32(
                                d_params[pi].ptr(),
                                d_grads[pi].ptr(),
                                d_opt_m[pi].ptr(),
                                d_opt_v[pi].ptr(),
                                len,
                                step_lr,
                                0.9,
                                0.999,
                                1e-8,
                                weight_decay,
                                opt_step,
                            )?,
                            OptimKind::Adam => sess.adam_step_dev_f32(
                                d_params[pi].ptr(),
                                d_grads[pi].ptr(),
                                d_opt_m[pi].ptr(),
                                d_opt_v[pi].ptr(),
                                len,
                                step_lr,
                                0.9,
                                0.999,
                                1e-8,
                                weight_decay,
                                opt_step,
                            )?,
                            OptimKind::SGD => sess.sgd_step_dev_f32(
                                d_params[pi].ptr(),
                                d_grads[pi].ptr(),
                                d_opt_m[pi].ptr(),
                                len,
                                step_lr,
                                0.9,
                                weight_decay,
                            )?,
                        }
                    }
                }

                // Single 4-byte scalar DtoH per epoch!
                sess.dtoh_f32(&mut host_epoch_loss, &d_epoch_loss)?;
                loss_history.push(host_epoch_loss[0] / (n_samples as f32));
            }

            // 5. Download updated weights/biases, optimizer moments & BN running stats ONCE after training finishes!
            let _ = (&mut d_grad_a, &mut d_grad_b);
            let mut host_opt_m: Vec<Vec<f32>> = Vec::with_capacity(n_params_total);
            let mut host_opt_v: Vec<Vec<f32>> =
                if matches!(optimizer, OptimKind::Adam | OptimKind::AdamW) {
                    Vec::with_capacity(n_params_total)
                } else {
                    Vec::new()
                };
            for (pi, &(layer_idx, sub_idx, len)) in plan.param_ranges.iter().enumerate() {
                let mut host_p = vec![0.0f32; len];
                sess.dtoh_f32(&mut host_p, &d_params[pi])?;
                let final_p = if dtype != DType::F32 {
                    TensorStorage::from_f32_slice(&host_p, dtype).to_f32_vec()
                } else {
                    host_p
                };
                let dst = layer_param_slices_mut(&mut self.layers[layer_idx]).swap_remove(sub_idx);
                dst.copy_from_slice(&final_p);

                let mut hm = vec![0.0f32; len];
                sess.dtoh_f32(&mut hm, &d_opt_m[pi])?;
                host_opt_m.push(hm);
                if matches!(optimizer, OptimKind::Adam | OptimKind::AdamW) {
                    let mut hv = vec![0.0f32; len];
                    sess.dtoh_f32(&mut hv, &d_opt_v[pi])?;
                    host_opt_v.push(hv);
                }
            }
            self.optim_state.optimizer = Some(optimizer);
            self.optim_state.step_count = opt_step;
            self.optim_state.m = host_opt_m;
            self.optim_state.v = host_opt_v;
            for (li, layer) in self.layers.iter_mut().enumerate() {
                match (layer, &aux_states[li]) {
                    (SequentialLayer::BatchNorm2d(bn), CudaLayerAux::BatchNorm2d(bns)) => {
                        sess.dtoh_f32(&mut bn.running_mean, &bns.rm)?;
                        sess.dtoh_f32(&mut bn.running_var, &bns.rv)?;
                    }
                    (SequentialLayer::ResidualBlock(rb), CudaLayerAux::ResidualBlock(rbs)) => {
                        sess.dtoh_f32(&mut rb.bn1.running_mean, &rbs.bn1.rm)?;
                        sess.dtoh_f32(&mut rb.bn1.running_var, &rbs.bn1.rv)?;
                        sess.dtoh_f32(&mut rb.bn2.running_mean, &rbs.bn2.rm)?;
                        sess.dtoh_f32(&mut rb.bn2.running_var, &rbs.bn2.rv)?;
                        if let (Some((_, ds_bn)), Some(ds_bns)) = (&mut rb.downsample, &rbs.ds_bn) {
                            sess.dtoh_f32(&mut ds_bn.running_mean, &ds_bns.rm)?;
                            sess.dtoh_f32(&mut ds_bn.running_var, &ds_bns.rv)?;
                        }
                    }
                    _ => {}
                }
            }

            Ok(loss_history)
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn predict_nd_cuda_vram(
        &self,
        gpu_id: usize,
        plan: &SequentialPlan,
        x: &[f32],
        n_samples: usize,
        in_dim: usize,
        batch_size: usize,
        route_ids: Option<&[usize]>,
    ) -> Option<OchreResult<(Vec<f32>, usize)>> {
        let out_dim = plan.out_dim;
        let max_bs = batch_size.min(n_samples);
        let dtype = self.dtype;

        cuda_nn::with_vram_session(gpu_id, |sess| {
            // Upload weights & BN running stats via content-addressed VRAM cache (zero re-upload on hits)
            let mut d_params: Vec<u64> = Vec::with_capacity(plan.param_ranges.len());
            let mut layer_param_offsets: Vec<usize> = Vec::with_capacity(self.layers.len());
            let mut p_cursor = 0usize;
            for layer in &self.layers {
                layer_param_offsets.push(p_cursor);
                for p_slice in layer_param_slices(layer) {
                    d_params.push(sess.upload_cached_f32(p_slice)?);
                    p_cursor += 1;
                }
            }

            struct CudaEvalRbState {
                bn1_rm: u64,
                bn1_rv: u64,
                bn2_rm: u64,
                bn2_rv: u64,
                ds_bn: Option<(u64, u64)>,
                c1_out: CudaDeviceBuf,
                b1_out: CudaDeviceBuf,
                r1_out: CudaDeviceBuf,
                c2_out: CudaDeviceBuf,
                sum_out: CudaDeviceBuf,
                ds_c_out: Option<CudaDeviceBuf>,
                d_tmp1: CudaDeviceBuf,
            }

            enum CudaEvalAux {
                None,
                LayerNorm {
                    mean: CudaDeviceBuf,
                    rstd: CudaDeviceBuf,
                },
                RMSNorm {
                    rstd: CudaDeviceBuf,
                },
                MaxPool2d {
                    argmax: CudaDeviceBuf,
                },
                BatchNorm2d {
                    rm: u64,
                    rv: u64,
                },
                ResidualBlock(Box<CudaEvalRbState>),
            }

            let mut aux_states: Vec<CudaEvalAux> = Vec::with_capacity(self.layers.len());
            for (li, layer) in self.layers.iter().enumerate() {
                let in_st = if li == 0 {
                    plan.in_state
                } else {
                    plan.layer_out_states[li - 1]
                };
                let out_st = plan.layer_out_states[li];
                let aux = match layer {
                    SequentialLayer::LayerNorm(ln) => {
                        let max_rows = (max_bs * in_st.elems()) / ln.normalized_shape;
                        CudaEvalAux::LayerNorm {
                            mean: sess.alloc_f32(max_rows)?,
                            rstd: sess.alloc_f32(max_rows)?,
                        }
                    }
                    SequentialLayer::RMSNorm(rn) => {
                        let max_rows = (max_bs * in_st.elems()) / rn.normalized_shape;
                        CudaEvalAux::RMSNorm {
                            rstd: sess.alloc_f32(max_rows)?,
                        }
                    }
                    SequentialLayer::MaxPool2d(_) => CudaEvalAux::MaxPool2d {
                        argmax: sess.alloc_u64(max_bs * out_st.elems())?,
                    },
                    SequentialLayer::BatchNorm2d(bn) => CudaEvalAux::BatchNorm2d {
                        rm: sess.upload_cached_f32(&bn.running_mean)?,
                        rv: sess.upload_cached_f32(&bn.running_var)?,
                    },
                    SequentialLayer::ResidualBlock(rb) => {
                        let mid_len = max_bs * out_st.elems();
                        let ds_bn = match &rb.downsample {
                            Some((_, bn)) => Some((
                                sess.upload_cached_f32(&bn.running_mean)?,
                                sess.upload_cached_f32(&bn.running_var)?,
                            )),
                            None => None,
                        };
                        let ds_c_out = if rb.downsample.is_some() {
                            Some(sess.alloc_f32(mid_len)?)
                        } else {
                            None
                        };
                        CudaEvalAux::ResidualBlock(Box::new(CudaEvalRbState {
                            bn1_rm: sess.upload_cached_f32(&rb.bn1.running_mean)?,
                            bn1_rv: sess.upload_cached_f32(&rb.bn1.running_var)?,
                            bn2_rm: sess.upload_cached_f32(&rb.bn2.running_mean)?,
                            bn2_rv: sess.upload_cached_f32(&rb.bn2.running_var)?,
                            ds_bn,
                            c1_out: sess.alloc_f32(mid_len)?,
                            b1_out: sess.alloc_f32(mid_len)?,
                            r1_out: sess.alloc_f32(mid_len)?,
                            c2_out: sess.alloc_f32(mid_len)?,
                            sum_out: sess.alloc_f32(mid_len)?,
                            ds_c_out,
                            d_tmp1: sess.alloc_f32(mid_len)?,
                        }))
                    }
                    _ => CudaEvalAux::None,
                };
                aux_states.push(aux);
            }

            // Upload full X ONCE, allocate ping-pong + full output buffer ONCE
            let d_x_all = sess.upload_f32(x)?;
            let d_routes_all = match route_ids {
                Some(r) => {
                    let u64s: Vec<u64> = r.iter().map(|&v| v as u64).collect();
                    Some(sess.upload_u64(&u64s)?)
                }
                None => None,
            };
            let d_buf_a = sess.alloc_f32(max_bs * plan.max_dim.max(in_dim))?;
            let d_buf_b = sess.alloc_f32(max_bs * plan.max_dim.max(in_dim))?;
            let d_out_all = sess.alloc_f32(n_samples * out_dim)?;
            let (max_col, max_ymat) = max_conv_scratch_elems(&self.layers, plan, max_bs)?;
            let d_col = sess.alloc_f32(max_col)?;
            let d_ymat = sess.alloc_f32(max_ymat)?;

            for start in (0..n_samples).step_by(max_bs) {
                let end = (start + max_bs).min(n_samples);
                let bs = end - start;
                sess.copy_f32(
                    d_x_all.ptr_offset_f32(start * in_dim),
                    d_buf_a.ptr(),
                    bs * in_dim,
                )?;
                let mut cur_is_a = true;

                for (li, layer) in self.layers.iter().enumerate() {
                    let in_st = if li == 0 {
                        plan.in_state
                    } else {
                        plan.layer_out_states[li - 1]
                    };
                    let out_st = plan.layer_out_states[li];
                    let (d_in, d_out) = if cur_is_a {
                        (d_buf_a.ptr(), d_buf_b.ptr())
                    } else {
                        (d_buf_b.ptr(), d_buf_a.ptr())
                    };
                    let po = layer_param_offsets[li];

                    match layer {
                        SequentialLayer::Linear(lin) => {
                            sess.sgemm_dev(
                                bs,
                                lin.out_features,
                                lin.in_features,
                                d_in,
                                d_params[po],
                                d_out,
                                false,
                                true,
                                1.0,
                                0.0,
                                dtype,
                            )?;
                            if lin.bias.is_some() {
                                sess.add_bias_row_f32(
                                    d_out,
                                    d_params[po + 1],
                                    bs,
                                    lin.out_features,
                                )?;
                            }
                        }
                        SequentialLayer::ReLU
                        | SequentialLayer::Sigmoid
                        | SequentialLayer::Tanh
                        | SequentialLayer::GELU
                        | SequentialLayer::SiLU
                        | SequentialLayer::CReLU
                        | SequentialLayer::SCReLU => {
                            if let Some(kind) = activation_kind_u32(layer) {
                                sess.act_fwd_f32(d_in, d_out, bs * in_st.elems(), kind)?;
                            }
                        }
                        SequentialLayer::EmbeddingBag(eb) => {
                            let bag_len = in_st.elems();
                            let d_bias = if eb.bias.is_some() {
                                d_params[po + 1]
                            } else {
                                0
                            };
                            let pad_idx = eb.padding_idx.map(|p| p as i64).unwrap_or(-1);
                            sess.embedding_bag_fwd_dev_f32(
                                d_in,
                                d_params[po],
                                d_bias,
                                d_out,
                                bs,
                                bag_len,
                                eb.embedding_dim,
                                eb.num_embeddings,
                                pad_idx,
                                eb.mode as u32,
                            )?;
                        }
                        SequentialLayer::GroupedEmbeddingBag(geb) => {
                            let bag_len = in_st.elems() / geb.num_groups;
                            let d_bias = if geb.inner.bias.is_some() {
                                d_params[po + 1]
                            } else {
                                0
                            };
                            let pad_idx = geb.inner.padding_idx.map(|p| p as i64).unwrap_or(-1);
                            sess.embedding_bag_fwd_dev_f32(
                                d_in,
                                d_params[po],
                                d_bias,
                                d_out,
                                bs * geb.num_groups,
                                bag_len,
                                geb.inner.embedding_dim,
                                geb.inner.num_embeddings,
                                pad_idx,
                                geb.inner.mode as u32,
                            )?;
                        }
                        SequentialLayer::RoutedLinear(rl) => {
                            let d_bias = if rl.bias.is_some() {
                                d_params[po + 1]
                            } else {
                                0
                            };
                            let d_routes_ptr =
                                d_routes_all.as_ref().map_or(0, |b| b.ptr_offset_u64(start));
                            sess.routed_linear_fwd_dev_f32(
                                d_in,
                                d_params[po],
                                d_bias,
                                d_routes_ptr,
                                d_out,
                                bs,
                                rl.in_features,
                                rl.out_features,
                                rl.num_routes,
                            )?;
                        }
                        SequentialLayer::Dropout(_) | SequentialLayer::Flatten(_) => {
                            sess.copy_f32(d_in, d_out, bs * in_st.elems())?;
                        }
                        SequentialLayer::LayerNorm(ln) => {
                            let rows = (bs * in_st.elems()) / ln.normalized_shape;
                            let (g_ptr, b_ptr) = match (ln.gamma.is_some(), ln.beta.is_some()) {
                                (true, true) => (d_params[po], d_params[po + 1]),
                                (true, false) => (d_params[po], 0),
                                (false, true) => (0, d_params[po]),
                                (false, false) => (0, 0),
                            };
                            if let CudaEvalAux::LayerNorm { mean, rstd } = &aux_states[li] {
                                sess.layernorm_fwd_dev_f32(
                                    d_in,
                                    g_ptr,
                                    b_ptr,
                                    d_out,
                                    mean.ptr(),
                                    rstd.ptr(),
                                    rows,
                                    ln.normalized_shape,
                                    ln.gamma.is_some(),
                                    ln.beta.is_some(),
                                    ln.eps,
                                )?;
                            }
                        }
                        SequentialLayer::RMSNorm(rn) => {
                            let rows = (bs * in_st.elems()) / rn.normalized_shape;
                            if let CudaEvalAux::RMSNorm { rstd } = &aux_states[li] {
                                sess.rmsnorm_fwd_dev_f32(
                                    d_in,
                                    d_params[po],
                                    d_out,
                                    rstd.ptr(),
                                    rows,
                                    rn.normalized_shape,
                                    rn.eps,
                                )?;
                            }
                        }
                        SequentialLayer::Conv2d(c) => {
                            let (_, h, w) = in_st.require_nchw("Conv2d")?;
                            let bias_ptr = if c.bias.is_some() {
                                Some(d_params[po + 1])
                            } else {
                                None
                            };
                            cuda_conv2d_fwd_dev(
                                sess,
                                c,
                                d_in,
                                d_params[po],
                                bias_ptr,
                                d_out,
                                d_col.ptr(),
                                d_ymat.ptr(),
                                bs,
                                h,
                                w,
                                dtype,
                            )?;
                        }
                        SequentialLayer::BatchNorm2d(bn) => {
                            let (_, h, w) = in_st.require_nchw("BatchNorm2d")?;
                            let (g_ptr, b_ptr) = if bn.affine {
                                (d_params[po], d_params[po + 1])
                            } else {
                                (0, 0)
                            };
                            if let CudaEvalAux::BatchNorm2d { rm, rv } = &aux_states[li] {
                                sess.batchnorm2d_fwd_eval_dev_f32(
                                    d_in,
                                    g_ptr,
                                    b_ptr,
                                    *rm,
                                    *rv,
                                    d_out,
                                    bs,
                                    bn.num_features,
                                    h * w,
                                    bn.eps,
                                    bn.affine,
                                )?;
                            }
                        }
                        SequentialLayer::MaxPool2d(pool) => {
                            let (c, h, w) = in_st.require_nchw("MaxPool2d")?;
                            let (_, oh, ow) = out_st.require_nchw("MaxPool2d")?;
                            if let CudaEvalAux::MaxPool2d { argmax } = &aux_states[li] {
                                sess.maxpool2d_fwd_dev_f32(
                                    d_in,
                                    d_out,
                                    argmax.ptr(),
                                    bs,
                                    c,
                                    h,
                                    w,
                                    pool.kernel_size.0,
                                    pool.kernel_size.1,
                                    pool.stride.0,
                                    pool.stride.1,
                                    pool.padding.0,
                                    pool.padding.1,
                                    oh,
                                    ow,
                                )?;
                            }
                        }
                        SequentialLayer::GlobalAvgPool2d(_) => {
                            let (c, h, w) = in_st.require_nchw("GlobalAvgPool2d")?;
                            sess.global_avg_pool2d_fwd_dev_f32(d_in, d_out, bs * c, h * w)?;
                        }
                        SequentialLayer::ResidualBlock(rb) => {
                            let (_, in_h, in_w) = in_st.require_nchw("ResidualBlock")?;
                            let (_, out_h, out_w) = out_st.require_nchw("ResidualBlock")?;
                            let mid_len = bs * rb.out_channels * out_h * out_w;
                            let plane = out_h * out_w;
                            if let CudaEvalAux::ResidualBlock(rbs) = &aux_states[li] {
                                let CudaEvalRbState {
                                    bn1_rm,
                                    bn1_rv,
                                    bn2_rm,
                                    bn2_rv,
                                    ds_bn,
                                    c1_out,
                                    b1_out,
                                    r1_out,
                                    c2_out,
                                    sum_out,
                                    ds_c_out,
                                    d_tmp1,
                                } = rbs.as_ref();
                                let mut pi = po;
                                let c1_w = d_params[pi];
                                pi += 1;
                                let c1_b = if rb.conv1.bias.is_some() {
                                    pi += 1;
                                    Some(d_params[pi - 1])
                                } else {
                                    None
                                };
                                let (bn1_g, bn1_b) = if rb.bn1.affine {
                                    pi += 2;
                                    (d_params[pi - 2], d_params[pi - 1])
                                } else {
                                    (0, 0)
                                };
                                let c2_w = d_params[pi];
                                pi += 1;
                                let c2_b = if rb.conv2.bias.is_some() {
                                    pi += 1;
                                    Some(d_params[pi - 1])
                                } else {
                                    None
                                };
                                let (bn2_g, bn2_b) = if rb.bn2.affine {
                                    pi += 2;
                                    (d_params[pi - 2], d_params[pi - 1])
                                } else {
                                    (0, 0)
                                };

                                cuda_conv2d_fwd_dev(
                                    sess,
                                    &rb.conv1,
                                    d_in,
                                    c1_w,
                                    c1_b,
                                    c1_out.ptr(),
                                    d_col.ptr(),
                                    d_ymat.ptr(),
                                    bs,
                                    in_h,
                                    in_w,
                                    dtype,
                                )?;
                                sess.batchnorm2d_fwd_eval_dev_f32(
                                    c1_out.ptr(),
                                    bn1_g,
                                    bn1_b,
                                    *bn1_rm,
                                    *bn1_rv,
                                    b1_out.ptr(),
                                    bs,
                                    rb.bn1.num_features,
                                    plane,
                                    rb.bn1.eps,
                                    rb.bn1.affine,
                                )?;
                                sess.act_fwd_f32(b1_out.ptr(), r1_out.ptr(), mid_len, 0)?;
                                cuda_conv2d_fwd_dev(
                                    sess,
                                    &rb.conv2,
                                    r1_out.ptr(),
                                    c2_w,
                                    c2_b,
                                    c2_out.ptr(),
                                    d_col.ptr(),
                                    d_ymat.ptr(),
                                    bs,
                                    out_h,
                                    out_w,
                                    dtype,
                                )?;
                                sess.batchnorm2d_fwd_eval_dev_f32(
                                    c2_out.ptr(),
                                    bn2_g,
                                    bn2_b,
                                    *bn2_rm,
                                    *bn2_rv,
                                    sum_out.ptr(),
                                    bs,
                                    rb.bn2.num_features,
                                    plane,
                                    rb.bn2.eps,
                                    rb.bn2.affine,
                                )?;
                                if let (
                                    Some((ds_c, ds_bn_layer)),
                                    Some((ds_rm, ds_rv)),
                                    Some(ds_c_buf),
                                ) = (&rb.downsample, ds_bn, ds_c_out)
                                {
                                    let dsc_w = d_params[pi];
                                    pi += 1;
                                    let dsc_b = if ds_c.bias.is_some() {
                                        pi += 1;
                                        Some(d_params[pi - 1])
                                    } else {
                                        None
                                    };
                                    let (dsbn_g, dsbn_b) = if ds_bn_layer.affine {
                                        (d_params[pi], d_params[pi + 1])
                                    } else {
                                        (0, 0)
                                    };
                                    cuda_conv2d_fwd_dev(
                                        sess,
                                        ds_c,
                                        d_in,
                                        dsc_w,
                                        dsc_b,
                                        ds_c_buf.ptr(),
                                        d_col.ptr(),
                                        d_ymat.ptr(),
                                        bs,
                                        in_h,
                                        in_w,
                                        dtype,
                                    )?;
                                    sess.batchnorm2d_fwd_eval_dev_f32(
                                        ds_c_buf.ptr(),
                                        dsbn_g,
                                        dsbn_b,
                                        *ds_rm,
                                        *ds_rv,
                                        d_tmp1.ptr(),
                                        bs,
                                        ds_bn_layer.num_features,
                                        plane,
                                        ds_bn_layer.eps,
                                        ds_bn_layer.affine,
                                    )?;
                                    sess.add_inplace_dev_f32(sum_out.ptr(), d_tmp1.ptr(), mid_len)?;
                                } else {
                                    sess.add_inplace_dev_f32(sum_out.ptr(), d_in, mid_len)?;
                                }
                                sess.act_fwd_f32(sum_out.ptr(), d_out, mid_len, 0)?;
                            }
                        }
                        _ => {}
                    }
                    cur_is_a = !cur_is_a;
                }

                let final_ptr = if cur_is_a {
                    d_buf_a.ptr()
                } else {
                    d_buf_b.ptr()
                };
                sess.copy_f32(
                    final_ptr,
                    d_out_all.ptr_offset_f32(start * out_dim),
                    bs * out_dim,
                )?;
            }

            // Download full output ONCE
            let mut outputs = vec![0.0f32; n_samples * out_dim];
            sess.dtoh_f32(&mut outputs, &d_out_all)?;
            Ok((outputs, out_dim))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sequential_xor_fit_predict_and_dit_roundtrip() {
        let specs = [
            LayerSpec::Linear {
                in_features: 2,
                out_features: 16,
                bias: true,
            },
            LayerSpec::GELU,
            LayerSpec::Linear {
                in_features: 16,
                out_features: 2,
                bias: true,
            },
        ];
        let mut model = Sequential::from_specs(&specs, DType::F32, DeviceType::Cpu, 42).unwrap();

        let x = [0.0f32, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0];
        let y_class = [0usize, 1, 1, 0];

        let history = model
            .fit(
                &x,
                4,
                2,
                Some(&y_class),
                None,
                2,
                250,
                4,
                0.05,
                OptimKind::AdamW,
                LossKind::CrossEntropy,
                0.0,
                Some(5.0),
                true,
                7,
            )
            .unwrap();
        assert_eq!(history.len(), 250);
        assert!(history.last().unwrap() < history.first().unwrap());
        assert!(*history.last().unwrap() < 0.2);

        let (preds, out_dim) = model.predict(&x, 4, 2, 2).unwrap();
        assert_eq!(out_dim, 2);
        for (i, &cls) in y_class.iter().enumerate() {
            let p0 = preds[i * 2];
            let p1 = preds[i * 2 + 1];
            let pred_cls = if p1 > p0 { 1 } else { 0 };
            assert_eq!(pred_cls, cls);
        }

        let bytes = model.to_dit_bytes();
        let loaded = Sequential::from_dit_bytes(&bytes, DeviceType::Cpu).unwrap();
        let (preds2, _) = loaded.predict(&x, 4, 2, 4).unwrap();
        for (&a, &b) in preds.iter().zip(preds2.iter()) {
            assert!((a - b).abs() < 1e-6);
        }
    }

    #[test]
    fn test_sequential_mse_regression_bf16() {
        let specs = [
            LayerSpec::Linear {
                in_features: 1,
                out_features: 8,
                bias: true,
            },
            LayerSpec::SiLU,
            LayerSpec::Linear {
                in_features: 8,
                out_features: 1,
                bias: true,
            },
        ];
        let mut model = Sequential::from_specs(&specs, DType::BF16, DeviceType::Cpu, 11).unwrap();
        let x = [-1.0f32, -0.5, 0.0, 0.5, 1.0];
        let y_reg: Vec<f32> = x.iter().map(|&v| 2.0 * v + 1.0).collect();

        let history = model
            .fit(
                &x,
                5,
                1,
                None,
                Some(&y_reg),
                1,
                120,
                5,
                0.05,
                OptimKind::AdamW,
                LossKind::MSE,
                0.0,
                None,
                false,
                1,
            )
            .unwrap();
        assert!(history.last().unwrap() < &0.1);
    }

    #[test]
    fn test_sequential_dropout_embedding_sgd_and_corrupted_dit() {
        let specs = [
            LayerSpec::Embedding {
                num_embeddings: 4,
                embedding_dim: 6,
            },
            LayerSpec::Dropout { p: 0.2 },
            LayerSpec::ReLU,
            LayerSpec::Linear {
                in_features: 6,
                out_features: 2,
                bias: false,
            },
        ];
        let mut model = Sequential::from_specs(&specs, DType::F32, DeviceType::Cpu, 9).unwrap();
        let x = [0.0f32, 1.0, 2.0, 3.0];
        let y = [0usize, 1, 0, 1];
        let hist = model
            .fit(
                &x,
                4,
                1,
                Some(&y),
                None,
                2,
                30,
                2,
                0.1,
                OptimKind::SGD,
                LossKind::CrossEntropy,
                0.0,
                None,
                true,
                3,
            )
            .unwrap();
        assert_eq!(hist.len(), 30);
        assert!(hist.iter().all(|v| v.is_finite()));

        assert!(Sequential::from_dit_bytes(b"BAD!", DeviceType::Cpu).is_err());
    }

    #[test]
    fn test_sequential_cnn_and_norm_fit_predict_dit_roundtrip() {
        let specs = [
            LayerSpec::Conv2d {
                in_channels: 1,
                out_channels: 4,
                kernel_size: (3, 3),
                stride: (1, 1),
                padding: (1, 1),
                dilation: (1, 1),
                groups: 1,
                bias: true,
            },
            LayerSpec::BatchNorm2d {
                num_features: 4,
                eps: 1e-5,
                momentum: 0.1,
                affine: true,
            },
            LayerSpec::ReLU,
            LayerSpec::MaxPool2d {
                kernel_size: (2, 2),
                stride: (2, 2),
                padding: (0, 0),
            },
            LayerSpec::ResidualBlock {
                in_channels: 4,
                out_channels: 6,
                stride: (1, 1),
            },
            LayerSpec::GlobalAvgPool2d { keep_dims: false },
            LayerSpec::LayerNorm {
                normalized_shape: 6,
                eps: 1e-5,
                elementwise_affine: true,
            },
            LayerSpec::Linear {
                in_features: 6,
                out_features: 2,
                bias: true,
            },
        ];
        let mut model = Sequential::from_specs(&specs, DType::F32, DeviceType::Cpu, 123).unwrap();
        // 4 images of [1, 4, 4]
        let mut x = Vec::with_capacity(4 * 16);
        let y_class = [0usize, 1, 0, 1];
        for &yc in &y_class {
            let base = if yc == 0 { -1.0f32 } else { 1.0f32 };
            for j in 0..16 {
                x.push(base + (j as f32) * 0.05);
            }
        }

        let hist = model
            .fit_nd(
                &x,
                4,
                &[1, 4, 4],
                Some(&y_class),
                None,
                2,
                25,
                2,
                0.05,
                OptimKind::AdamW,
                LossKind::CrossEntropy,
                0.0,
                Some(2.0),
                true,
                7,
            )
            .unwrap();
        assert_eq!(hist.len(), 25);
        assert!(hist.iter().all(|v| v.is_finite()));
        assert!(hist.last().unwrap() < hist.first().unwrap());

        let (preds, out_dim) = model.predict_nd(&x, 4, &[1, 4, 4], 2).unwrap();
        assert_eq!(out_dim, 2);

        let bytes = model.to_dit_bytes();
        let loaded = Sequential::from_dit_bytes(&bytes, DeviceType::Cpu).unwrap();
        let (preds2, _) = loaded.predict_nd(&x, 4, &[1, 4, 4], 4).unwrap();
        for (&a, &b) in preds.iter().zip(preds2.iter()) {
            assert!((a - b).abs() < 1e-5);
        }
    }

    #[test]
    fn test_sequential_fused_cpu_linear_relu_and_gpu_fallback() {
        let specs = [
            LayerSpec::Linear {
                in_features: 2,
                out_features: 12,
                bias: true,
            },
            LayerSpec::ReLU,
            LayerSpec::Linear {
                in_features: 12,
                out_features: 8,
                bias: true,
            },
            LayerSpec::Tanh,
            LayerSpec::Linear {
                in_features: 8,
                out_features: 2,
                bias: true,
            },
        ];
        let x = [0.0f32, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0];
        let y_class = [0usize, 1, 1, 0];

        // CPU fused Linear+ReLU / Linear+Tanh path
        let mut cpu_model =
            Sequential::from_specs(&specs, DType::F32, DeviceType::Cpu, 77).unwrap();
        let hist = cpu_model
            .fit(
                &x,
                4,
                2,
                Some(&y_class),
                None,
                2,
                200,
                4,
                0.05,
                OptimKind::AdamW,
                LossKind::CrossEntropy,
                0.0,
                None,
                false,
                1,
            )
            .unwrap();
        assert!(*hist.last().unwrap() < 0.25);

        let (preds_raw, _) = cpu_model.predict(&x, 4, 2, 2).unwrap();
        cpu_model.eval();
        let x_t = Tensor::new(x.to_vec(), vec![4, 2], DType::F32, DeviceType::Cpu, false).unwrap();
        let preds_ag = cpu_model.forward(&x_t).unwrap();
        for (&a, &b) in preds_raw.iter().zip(preds_ag.data.iter()) {
            assert!((a - b).abs() < 1e-5, "fused predict mismatch: {a} vs {b}");
        }

        // GPU device path (uses CUDA VRAM if GPU present, else falls back cleanly to CPU)
        let mut gpu_model =
            Sequential::from_specs(&specs, DType::F32, DeviceType::Gpu(0), 77).unwrap();
        #[cfg(feature = "cuda-dynamic")]
        assert!(can_use_cuda_vram(&gpu_model.layers));
        let gpu_hist = gpu_model
            .fit(
                &x,
                4,
                2,
                Some(&y_class),
                None,
                2,
                100,
                4,
                0.05,
                OptimKind::AdamW,
                LossKind::CrossEntropy,
                0.0,
                Some(2.0),
                true,
                5,
            )
            .unwrap();
        assert_eq!(gpu_hist.len(), 100);
        assert!(gpu_hist.iter().all(|v| v.is_finite()));
        let (gpu_preds, out_d) = gpu_model.predict(&x, 4, 2, 4).unwrap();
        assert_eq!(out_d, 2);
        assert_eq!(gpu_preds.len(), 8);
    }

    #[test]
    fn test_sequential_fused_gelu_silu_fit_parity_and_predict_classes() {
        use crate::nn::autograd::AutogradTape;
        use crate::nn::losses::CrossEntropyLoss;

        let specs = [
            LayerSpec::Linear {
                in_features: 6,
                out_features: 12,
                bias: true,
            },
            LayerSpec::GELU,
            LayerSpec::Linear {
                in_features: 12,
                out_features: 10,
                bias: true,
            },
            LayerSpec::SiLU,
            LayerSpec::Linear {
                in_features: 10,
                out_features: 4,
                bias: true,
            },
        ];

        let mut fast_model =
            Sequential::from_specs(&specs, DType::F32, DeviceType::Cpu, 101).unwrap();
        let mut ag_model = fast_model.clone();

        let n_samples = 8;
        let in_dim = 6;
        let out_dim = 4;
        let mut x = Vec::with_capacity(n_samples * in_dim);
        let mut y_class = Vec::with_capacity(n_samples);
        for i in 0..n_samples {
            y_class.push(i % out_dim);
            for j in 0..in_dim {
                x.push((((i * 7 + j * 3) % 13) as f32 - 6.0) * 0.2);
            }
        }

        let lr = 0.05;
        let wd = 0.01;
        let epochs = 15;
        let fast_losses = fast_model
            .fit_nd(
                &x,
                n_samples,
                &[in_dim],
                Some(&y_class),
                None,
                out_dim,
                epochs,
                n_samples,
                lr,
                OptimKind::AdamW,
                LossKind::CrossEntropy,
                wd,
                Some(2.0),
                false,
                1,
            )
            .unwrap();

        let ce = CrossEntropyLoss::default();
        let mut adamw = AdamW::with_lr(lr, wd, DeviceType::Cpu).unwrap();
        let x_t = Tensor::new(
            x.clone(),
            vec![n_samples, in_dim],
            DType::F32,
            DeviceType::Cpu,
            false,
        )
        .unwrap();
        let mut ag_losses = Vec::with_capacity(epochs);
        for _ in 0..epochs {
            AutogradTape::clear();
            let logits = ag_model.forward(&x_t).unwrap();
            let loss = ce.forward_tensor(&logits, &y_class).unwrap();
            ag_losses.push(loss.data[0]);
            let mut grads = loss.backward().unwrap();
            let mut params = ag_model.parameters_mut();
            let node_ids: Vec<usize> = params.iter().filter_map(|p| p.node_id).collect();
            crate::nn::optim::clip_grad_store_norm_(&mut grads, &node_ids, 2.0);
            adamw.step(&mut params, &grads).unwrap();
        }

        assert!(fast_losses.last().unwrap() < fast_losses.first().unwrap());
        for (step, (&fl, &al)) in fast_losses.iter().zip(ag_losses.iter()).enumerate() {
            assert!(
                (fl - al).abs() < 5e-4,
                "fused GELU/SiLU fit_nd loss mismatch at epoch {step}: {fl} vs {al}"
            );
        }

        let (logits, od) = fast_model.predict_nd(&x, n_samples, &[in_dim], 3).unwrap();
        assert_eq!(od, out_dim);
        let classes = fast_model
            .predict_classes(&x, n_samples, &[in_dim], 3)
            .unwrap();
        assert_eq!(classes.len(), n_samples);
        for (i, &cls) in classes.iter().enumerate() {
            let row = &logits[i * out_dim..(i + 1) * out_dim];
            let expected = row
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0;
            assert_eq!(cls, expected);
        }
    }

    #[test]
    fn test_sequential_embedding_bag_screlu_crelu_cosine_persistent_and_dit() {
        let specs = [
            LayerSpec::EmbeddingBag {
                num_embeddings: 32,
                embedding_dim: 12,
                mode: EmbeddingBagMode::Sum,
                padding_idx: Some(0),
                bias: true,
            },
            LayerSpec::SCReLU,
            LayerSpec::Linear {
                in_features: 12,
                out_features: 8,
                bias: true,
            },
            LayerSpec::CReLU,
            LayerSpec::Linear {
                in_features: 8,
                out_features: 1,
                bias: true,
            },
        ];

        // Synthetic sparse bag regression: sum of normalized token IDs in each bag
        let n_samples = 64usize;
        let bag_len = 5usize;
        let mut x = vec![0.0f32; n_samples * bag_len];
        let mut y = vec![0.0f32; n_samples];
        for i in 0..n_samples {
            let t1 = 1 + (i % 15);
            let t2 = 16 + ((i * 3) % 15);
            let t3 = 1 + ((i * 5) % 30);
            x[i * bag_len] = t1 as f32;
            x[i * bag_len + 1] = t2 as f32;
            x[i * bag_len + 2] = t3 as f32;
            x[i * bag_len + 3] = 0.0; // padding_idx
            x[i * bag_len + 4] = -1.0; // negative ignored index
            y[i] = ((t1 + t2 + t3) as f32 / 60.0) - 0.5;
        }

        let mut model = Sequential::from_specs(&specs, DType::F32, DeviceType::Cpu, 777).unwrap();
        let h1 = model
            .fit_nd_with_options(
                &x,
                n_samples,
                &[bag_len],
                None,
                Some(&y),
                1,
                20,
                16,
                0.02,
                OptimKind::AdamW,
                LossKind::MSE,
                1e-4,
                Some(2.0),
                true,
                11,
                LrSchedule::Cosine { min_lr: 0.002 },
                true,
            )
            .unwrap();
        assert_eq!(h1.len(), 20);
        assert!(h1.last().unwrap() < h1.first().unwrap());
        let step_after_first = model.optim_state.step_count;
        assert_eq!(step_after_first, 20 * 4);

        // Continue training without resetting optimizer moments
        let h2 = model
            .fit_nd_with_options(
                &x,
                n_samples,
                &[bag_len],
                None,
                Some(&y),
                1,
                5,
                16,
                0.005,
                OptimKind::AdamW,
                LossKind::MSE,
                1e-4,
                None,
                true,
                12,
                LrSchedule::None,
                false,
            )
            .unwrap();
        assert_eq!(h2.len(), 5);
        assert_eq!(model.optim_state.step_count, step_after_first + 5 * 4);

        // Reset optimizer state explicitly
        model.reset_optimizer_state();
        assert_eq!(model.optim_state.step_count, 0);

        // .dit roundtrip parity
        let (pred_before, out_dim) = model.predict_nd(&x, n_samples, &[bag_len], 16).unwrap();
        assert_eq!(out_dim, 1);
        let bytes = model.to_dit_bytes();
        let restored = Sequential::from_dit_bytes(&bytes, DeviceType::Cpu).unwrap();
        let (pred_after, out_dim2) = restored.predict_nd(&x, n_samples, &[bag_len], 16).unwrap();
        assert_eq!(out_dim2, 1);
        for (a, b) in pred_before.iter().zip(pred_after.iter()) {
            assert!((a - b).abs() < 1e-6, "dit roundtrip mismatch: {a} vs {b}");
        }
    }

    #[test]
    fn test_sequential_grouped_embedding_bag_routed_linear_and_dit() {
        let specs = [
            LayerSpec::GroupedEmbeddingBag {
                num_embeddings: 24,
                embedding_dim: 8,
                num_groups: 2,
                mode: EmbeddingBagMode::Sum,
                padding_idx: Some(0),
                bias: true,
            },
            LayerSpec::SCReLU,
            LayerSpec::RoutedLinear {
                in_features: 16,
                out_features: 1,
                num_routes: 3,
                bias: true,
            },
            LayerSpec::Sigmoid,
        ];

        // 2-group sparse bag regression with 3 regime routes (routes 0 and 1 active, route 2 unused)
        let n_samples = 64usize;
        let bag_len = 6usize; // 2 groups x 3 slots each
        let mut x = vec![0.0f32; n_samples * bag_len];
        let mut y = vec![0.0f32; n_samples];
        let mut routes = vec![0usize; n_samples];
        for i in 0..n_samples {
            let g0_a = 1 + (i % 10);
            let g0_b = 11 + ((i * 3) % 10);
            let g1_a = 1 + ((i * 5) % 10);
            let g1_b = 11 + ((i * 7) % 10);
            x[i * bag_len] = g0_a as f32;
            x[i * bag_len + 1] = g0_b as f32;
            x[i * bag_len + 2] = 0.0;
            x[i * bag_len + 3] = g1_a as f32;
            x[i * bag_len + 4] = g1_b as f32;
            x[i * bag_len + 5] = 0.0;
            let r = i % 2; // only routes 0 and 1 used during training
            routes[i] = r;
            let raw = if r == 0 {
                (g0_a as f32 - g1_a as f32) / 10.0
            } else {
                (g1_a as f32 - g0_a as f32) / 10.0
            };
            y[i] = 1.0 / (1.0 + (-raw).exp());
        }

        let mut model = Sequential::from_specs(&specs, DType::F32, DeviceType::Cpu, 909).unwrap();
        let route2_w_before = match &model.layers[2] {
            SequentialLayer::RoutedLinear(rl) => rl.weight.data[32..48].to_vec(),
            _ => unreachable!(),
        };

        let hist = model
            .fit_nd_with_routes(
                &x,
                n_samples,
                &[bag_len],
                None,
                Some(&y),
                1,
                25,
                16,
                0.03,
                OptimKind::AdamW,
                LossKind::MSE,
                0.0,
                Some(2.0),
                true,
                21,
                LrSchedule::Cosine { min_lr: 0.003 },
                true,
                Some(&routes),
            )
            .unwrap();
        assert_eq!(hist.len(), 25);
        assert!(hist.last().unwrap() < hist.first().unwrap());

        // Inactive route 2 weights must remain untouched when weight_decay = 0.0
        let route2_w_after = match &model.layers[2] {
            SequentialLayer::RoutedLinear(rl) => rl.weight.data[32..48].to_vec(),
            _ => unreachable!(),
        };
        assert_eq!(route2_w_before, route2_w_after);

        // .dit roundtrip parity with route_ids
        let (pred_before, out_dim) = model
            .predict_nd_with_routes(&x, n_samples, &[bag_len], 16, Some(&routes))
            .unwrap();
        assert_eq!(out_dim, 1);
        let bytes = model.to_dit_bytes();
        let restored = Sequential::from_dit_bytes(&bytes, DeviceType::Cpu).unwrap();
        let (pred_after, out_dim2) = restored
            .predict_nd_with_routes(&x, n_samples, &[bag_len], 16, Some(&routes))
            .unwrap();
        assert_eq!(out_dim2, 1);
        for (a, b) in pred_before.iter().zip(pred_after.iter()) {
            assert!((a - b).abs() < 1e-6, "dit roundtrip mismatch: {a} vs {b}");
        }

        // Different route IDs must produce distinct outputs
        let flipped_routes: Vec<usize> = routes.iter().map(|&r| 1 - r).collect();
        let (pred_flipped, _) = restored
            .predict_nd_with_routes(&x, n_samples, &[bag_len], 16, Some(&flipped_routes))
            .unwrap();
        let max_route_diff = pred_before
            .iter()
            .zip(pred_flipped.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_route_diff > 1e-3);
    }
}
