// OchreML Neural Network Layers Module (*≧ω≦*)
// Linear, Activation (ReLU, Sigmoid, Tanh, GELU, SiLU), Dropout, and Embedding layers.

use crate::backend::get_backend;
use crate::device::DeviceType;
use crate::error::{OchreError, OchreResult};
use crate::nn::autograd::{AutogradTape, CustomBackward, Op};
use crate::nn::dtype::DType;
use crate::nn::gemm_f32::sgemm;
use crate::nn::tensor::{FastRng, Tensor, compute_strides};
use std::sync::Arc;

/// Fully connected linear layer: `y = x @ W^T + b` with `weight` of shape `[out_features, in_features]`.
#[derive(Clone, Debug)]
pub struct Linear {
    pub weight: Tensor,
    pub bias: Option<Tensor>,
    pub in_features: usize,
    pub out_features: usize,
    pub dtype: DType,
    pub device: DeviceType,
}

impl Linear {
    /// Creates a `Linear` layer with PyTorch-style Kaiming uniform initialization (`bound = 1 / sqrt(in_features)`).
    pub fn new(
        in_features: usize,
        out_features: usize,
        use_bias: bool,
        dtype: DType,
        device: DeviceType,
        seed: u64,
    ) -> OchreResult<Self> {
        if in_features == 0 || out_features == 0 {
            return Err(OchreError::InvalidParameter(
                "Linear in_features and out_features must be > 0 ( >_< )".to_string(),
            ));
        }
        let bound = 1.0f32 / (in_features as f32).sqrt();
        let weight = Tensor::uniform(
            vec![out_features, in_features],
            -bound,
            bound,
            dtype,
            device.clone(),
            seed,
            true,
        );
        let bias = if use_bias {
            Some(Tensor::uniform(
                vec![out_features],
                -bound,
                bound,
                dtype,
                device.clone(),
                seed.wrapping_add(1),
                true,
            ))
        } else {
            None
        };
        Ok(Self {
            weight,
            bias,
            in_features,
            out_features,
            dtype,
            device,
        })
    }

    /// Creates a `Linear` layer with Kaiming He normal initialization (`std = sqrt(2 / in_features)`).
    pub fn new_kaiming(
        in_features: usize,
        out_features: usize,
        use_bias: bool,
        dtype: DType,
        device: DeviceType,
        seed: u64,
    ) -> OchreResult<Self> {
        if in_features == 0 || out_features == 0 {
            return Err(OchreError::InvalidParameter(
                "Linear in_features and out_features must be > 0 ( >_< )".to_string(),
            ));
        }
        let std = (2.0f32 / in_features as f32).sqrt();
        let weight = Tensor::randn_with(
            vec![out_features, in_features],
            0.0,
            std,
            dtype,
            device.clone(),
            seed,
            true,
        );
        let bias = if use_bias {
            Some(Tensor::zeros(vec![out_features], dtype, device.clone()).with_requires_grad(true))
        } else {
            None
        };
        Ok(Self {
            weight,
            bias,
            in_features,
            out_features,
            dtype,
            device,
        })
    }

    /// Creates a `Linear` layer with Xavier/Glorot uniform initialization.
    pub fn new_xavier(
        in_features: usize,
        out_features: usize,
        use_bias: bool,
        dtype: DType,
        device: DeviceType,
        seed: u64,
    ) -> OchreResult<Self> {
        if in_features == 0 || out_features == 0 {
            return Err(OchreError::InvalidParameter(
                "Linear in_features and out_features must be > 0 ( >_< )".to_string(),
            ));
        }
        let bound = (6.0f32 / (in_features + out_features) as f32).sqrt();
        let weight = Tensor::uniform(
            vec![out_features, in_features],
            -bound,
            bound,
            dtype,
            device.clone(),
            seed,
            true,
        );
        let bias = if use_bias {
            Some(Tensor::zeros(vec![out_features], dtype, device.clone()).with_requires_grad(true))
        } else {
            None
        };
        Ok(Self {
            weight,
            bias,
            in_features,
            out_features,
            dtype,
            device,
        })
    }

    /// Wraps pre-existing `weight` `[out_features, in_features]` and optional `bias` `[out_features]`.
    pub fn from_weights(weight: Tensor, bias: Option<Tensor>) -> OchreResult<Self> {
        if weight.shape.len() != 2 {
            return Err(OchreError::InvalidParameter(format!(
                "Linear weight must be 2D [out_features, in_features], got {:?} ( >_< )",
                weight.shape
            )));
        }
        let out_features = weight.shape[0];
        let in_features = weight.shape[1];
        if let Some(ref b) = bias
            && b.shape != [out_features]
        {
            return Err(OchreError::InvalidParameter(format!(
                "Linear bias must have shape [{out_features}], got {:?} ( >_< )",
                b.shape
            )));
        }
        let dtype = weight.dtype;
        let device = weight.device.clone();
        Ok(Self {
            weight,
            bias,
            in_features,
            out_features,
            dtype,
            device,
        })
    }

    /// Autograd-tracked forward pass on 2D `[batch, in_features]` or ND `[..., in_features]` tensors.
    pub fn forward(&self, x: &Tensor) -> OchreResult<Tensor> {
        let out = x.matmul_trans(&self.weight, false, true)?;
        match &self.bias {
            Some(b) => out.add(b),
            None => Ok(out),
        }
    }

    /// Zero-allocation forward pass writing `[batch, out_features]` into pre-allocated `out`.
    pub fn forward_raw(&self, x: &[f32], batch: usize, out: &mut [f32]) -> OchreResult<()> {
        let expected_x = batch * self.in_features;
        let expected_out = batch * self.out_features;
        if x.len() != expected_x || out.len() != expected_out {
            return Err(OchreError::DimensionMismatch {
                expected_rows: batch,
                expected_cols: self.out_features,
                actual_rows: x.len(),
                actual_cols: out.len(),
            });
        }
        if matches!(self.device, DeviceType::Cpu) {
            sgemm(
                batch,
                self.out_features,
                self.in_features,
                x,
                &self.weight.data,
                out,
                false,
                true,
                1.0,
                0.0,
            )?;
        } else {
            let res = get_backend(&self.device).batched_matmul_f32(
                1,
                batch,
                self.out_features,
                self.in_features,
                x,
                &self.weight.data,
                false,
                true,
            )?;
            out.copy_from_slice(&res);
        }
        if let Some(ref b) = self.bias {
            let bias = &b.data;
            for r in 0..batch {
                let row = &mut out[r * self.out_features..(r + 1) * self.out_features];
                for c in 0..self.out_features {
                    row[c] += bias[c];
                }
            }
        }
        Ok(())
    }

    /// Zero-allocation backward pass writing `dx` (optional), `dw`, and `db` (optional).
    pub fn backward_raw(
        &self,
        x: &[f32],
        dy: &[f32],
        batch: usize,
        dx: Option<&mut [f32]>,
        dw: &mut [f32],
        db: Option<&mut [f32]>,
    ) -> OchreResult<()> {
        if let Some(dx_buf) = dx {
            if matches!(self.device, DeviceType::Cpu) {
                sgemm(
                    batch,
                    self.in_features,
                    self.out_features,
                    dy,
                    &self.weight.data,
                    dx_buf,
                    false,
                    false,
                    1.0,
                    0.0,
                )?;
            } else {
                let res = get_backend(&self.device).batched_matmul_f32(
                    1,
                    batch,
                    self.in_features,
                    self.out_features,
                    dy,
                    &self.weight.data,
                    false,
                    false,
                )?;
                dx_buf.copy_from_slice(&res);
            }
        }

        if matches!(self.device, DeviceType::Cpu) {
            sgemm(
                self.out_features,
                self.in_features,
                batch,
                dy,
                x,
                dw,
                true,
                false,
                1.0,
                0.0,
            )?;
        } else {
            let res = get_backend(&self.device).batched_matmul_f32(
                1,
                self.out_features,
                self.in_features,
                batch,
                dy,
                x,
                true,
                false,
            )?;
            dw.copy_from_slice(&res);
        }

        if let (Some(db_buf), Some(_)) = (db, &self.bias) {
            db_buf.fill(0.0);
            for r in 0..batch {
                let row = &dy[r * self.out_features..(r + 1) * self.out_features];
                for c in 0..self.out_features {
                    db_buf[c] += row[c];
                }
            }
        }
        Ok(())
    }
}

/// Activation function enum supporting both autograd `Tensor` and zero-alloc raw slice passes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Activation {
    ReLU,
    Sigmoid,
    Tanh,
    GELU,
    SiLU,
    CReLU,
    SCReLU,
}

impl Activation {
    /// Autograd-compatible tensor forward pass.
    pub fn forward(&self, x: &Tensor) -> OchreResult<Tensor> {
        match self {
            Activation::ReLU => x.relu(),
            Activation::Sigmoid => x.sigmoid(),
            Activation::Tanh => x.tanh(),
            Activation::GELU => x.gelu(),
            Activation::SiLU => x.silu(),
            Activation::CReLU => x.crelu(),
            Activation::SCReLU => x.screlu(),
        }
    }

    /// Raw forward pass writing into pre-allocated `out` slice.
    pub fn forward_raw(&self, x: &[f32], out: &mut [f32], device: &DeviceType) -> OchreResult<()> {
        if x.len() != out.len() {
            return Err(OchreError::DimensionMismatch {
                expected_rows: 1,
                expected_cols: x.len(),
                actual_rows: 1,
                actual_cols: out.len(),
            });
        }
        match self {
            Activation::ReLU => {
                for (o, &v) in out.iter_mut().zip(x.iter()) {
                    *o = v.max(0.0);
                }
            }
            Activation::Sigmoid => {
                for (o, &v) in out.iter_mut().zip(x.iter()) {
                    *o = 1.0 / (1.0 + (-v).exp());
                }
            }
            Activation::Tanh => {
                for (o, &v) in out.iter_mut().zip(x.iter()) {
                    *o = v.tanh();
                }
            }
            Activation::GELU => {
                let res = get_backend(device).gelu_f32(x);
                out.copy_from_slice(&res);
            }
            Activation::SiLU => {
                let res = get_backend(device).silu_f32(x);
                out.copy_from_slice(&res);
            }
            Activation::CReLU => {
                for (o, &v) in out.iter_mut().zip(x.iter()) {
                    *o = v.clamp(0.0, 1.0);
                }
            }
            Activation::SCReLU => {
                for (o, &v) in out.iter_mut().zip(x.iter()) {
                    let c = v.clamp(0.0, 1.0);
                    *o = c * c;
                }
            }
        }
        Ok(())
    }

    /// Raw backward pass writing `dx` given `x`, `y` (layer output), and `dy`.
    pub fn backward_raw(
        &self,
        x: &[f32],
        y: &[f32],
        dy: &[f32],
        dx: &mut [f32],
        device: &DeviceType,
    ) -> OchreResult<()> {
        if x.len() != dy.len() || dx.len() != dy.len() || y.len() != dy.len() {
            return Err(OchreError::DimensionMismatch {
                expected_rows: 1,
                expected_cols: dy.len(),
                actual_rows: 1,
                actual_cols: dx.len(),
            });
        }
        match self {
            Activation::ReLU => {
                for ((dst, &g), &xv) in dx.iter_mut().zip(dy.iter()).zip(x.iter()) {
                    *dst = if xv > 0.0 { g } else { 0.0 };
                }
            }
            Activation::Sigmoid => {
                for ((dst, &g), &yv) in dx.iter_mut().zip(dy.iter()).zip(y.iter()) {
                    *dst = g * yv * (1.0 - yv);
                }
            }
            Activation::Tanh => {
                for ((dst, &g), &yv) in dx.iter_mut().zip(dy.iter()).zip(y.iter()) {
                    *dst = g * (1.0 - yv * yv);
                }
            }
            Activation::GELU => {
                let res = get_backend(device).gelu_bwd_f32(dy, x);
                dx.copy_from_slice(&res);
            }
            Activation::SiLU => {
                let res = get_backend(device).silu_bwd_f32(dy, x);
                dx.copy_from_slice(&res);
            }
            Activation::CReLU => {
                for ((dst, &g), &xv) in dx.iter_mut().zip(dy.iter()).zip(x.iter()) {
                    *dst = if xv > 0.0 && xv < 1.0 { g } else { 0.0 };
                }
            }
            Activation::SCReLU => {
                for ((dst, &g), &xv) in dx.iter_mut().zip(dy.iter()).zip(x.iter()) {
                    *dst = if xv > 0.0 && xv < 1.0 {
                        2.0 * xv * g
                    } else {
                        0.0
                    };
                }
            }
        }
        Ok(())
    }
}

/// Unit struct for ReLU activation.
#[derive(Clone, Copy, Debug, Default)]
pub struct ReLU;
impl ReLU {
    pub fn forward(&self, x: &Tensor) -> OchreResult<Tensor> {
        x.relu()
    }
}

/// Unit struct for Sigmoid activation.
#[derive(Clone, Copy, Debug, Default)]
pub struct Sigmoid;
impl Sigmoid {
    pub fn forward(&self, x: &Tensor) -> OchreResult<Tensor> {
        x.sigmoid()
    }
}

/// Unit struct for Tanh activation.
#[derive(Clone, Copy, Debug, Default)]
pub struct Tanh;
impl Tanh {
    pub fn forward(&self, x: &Tensor) -> OchreResult<Tensor> {
        x.tanh()
    }
}

/// Unit struct for GELU activation.
#[derive(Clone, Copy, Debug, Default)]
pub struct GELU;
impl GELU {
    pub fn forward(&self, x: &Tensor) -> OchreResult<Tensor> {
        x.gelu()
    }
}

/// Unit struct for SiLU activation.
#[derive(Clone, Copy, Debug, Default)]
pub struct SiLU;
impl SiLU {
    pub fn forward(&self, x: &Tensor) -> OchreResult<Tensor> {
        x.silu()
    }
}

/// Unit struct for Clipped ReLU activation: `clamp(x, 0, 1)`.
#[derive(Clone, Copy, Debug, Default)]
pub struct CReLU;
impl CReLU {
    pub fn forward(&self, x: &Tensor) -> OchreResult<Tensor> {
        x.crelu()
    }
}

/// Unit struct for Squared Clipped ReLU activation: `clamp(x, 0, 1)^2`.
#[derive(Clone, Copy, Debug, Default)]
pub struct SCReLU;
impl SCReLU {
    pub fn forward(&self, x: &Tensor) -> OchreResult<Tensor> {
        x.screlu()
    }
}

/// Inverted dropout layer (`scale = 1 / (1 - p)` during training).
#[derive(Clone, Debug)]
pub struct Dropout {
    pub p: f32,
    pub training: bool,
    pub seed: u64,
}

impl Dropout {
    /// Creates a `Dropout` layer with drop probability `p` in `[0.0, 1.0)`.
    pub fn new(p: f32, seed: u64) -> OchreResult<Self> {
        if !p.is_finite() || !(0.0..1.0).contains(&p) {
            return Err(OchreError::InvalidParameter(format!(
                "Dropout probability p={p} must be in [0.0, 1.0) ( >_< )"
            )));
        }
        Ok(Self {
            p,
            training: true,
            seed,
        })
    }

    /// Autograd-compatible inverted dropout forward pass.
    pub fn forward(&mut self, x: &Tensor) -> OchreResult<Tensor> {
        if !self.training || self.p == 0.0 {
            return Ok(x.clone());
        }
        let scale = 1.0f32 / (1.0f32 - self.p);
        let mut rng = FastRng::new(self.seed);
        self.seed = rng.next_u64();

        let mut mask = Vec::with_capacity(x.data.len());
        let mut out_data = Vec::with_capacity(x.data.len());
        for &v in &x.data {
            let m = if rng.next_f32() < self.p { 0.0 } else { scale };
            mask.push(m);
            out_data.push(v * m);
        }

        let grad_active = AutogradTape::is_grad_enabled() && x.requires_grad;
        let node_id = if grad_active {
            let in_id = x.node_id;
            let bwd = CustomBackward(Arc::new(move |d_out: &[f32]| {
                if let Some(id) = in_id {
                    let dx: Vec<f32> = d_out
                        .iter()
                        .zip(mask.iter())
                        .map(|(&g, &m)| g * m)
                        .collect();
                    Ok(vec![(id, dx)])
                } else {
                    Ok(Vec::new())
                }
            }));
            Some(AutogradTape::record(Op::Custom {
                inputs: vec![in_id],
                backward: bwd,
            }))
        } else {
            None
        };

        Ok(Tensor {
            shape: x.shape.clone(),
            strides: x.strides.clone(),
            data: out_data,
            dtype: x.dtype,
            device: x.device.clone(),
            requires_grad: grad_active,
            node_id,
        })
    }

    /// Zero-allocation raw forward pass writing outputs and scaled binary mask.
    pub fn forward_raw(
        &mut self,
        x: &[f32],
        out: &mut [f32],
        mask: &mut [f32],
        training: bool,
    ) -> OchreResult<()> {
        if x.len() != out.len() || x.len() != mask.len() {
            return Err(OchreError::DimensionMismatch {
                expected_rows: 1,
                expected_cols: x.len(),
                actual_rows: 1,
                actual_cols: out.len(),
            });
        }
        if !training || self.p == 0.0 {
            out.copy_from_slice(x);
            mask.fill(1.0);
            return Ok(());
        }
        let scale = 1.0f32 / (1.0f32 - self.p);
        let mut rng = FastRng::new(self.seed);
        self.seed = rng.next_u64();
        for ((dst, m_dst), &xv) in out.iter_mut().zip(mask.iter_mut()).zip(x.iter()) {
            let m = if rng.next_f32() < self.p { 0.0 } else { scale };
            *m_dst = m;
            *dst = xv * m;
        }
        Ok(())
    }

    /// Zero-allocation raw backward pass using saved scaled `mask`.
    pub fn backward_raw(&self, dy: &[f32], mask: &[f32], dx: &mut [f32]) -> OchreResult<()> {
        if dy.len() != mask.len() || dy.len() != dx.len() {
            return Err(OchreError::DimensionMismatch {
                expected_rows: 1,
                expected_cols: dy.len(),
                actual_rows: 1,
                actual_cols: dx.len(),
            });
        }
        for ((dst, &g), &m) in dx.iter_mut().zip(dy.iter()).zip(mask.iter()) {
            *dst = g * m;
        }
        Ok(())
    }
}

/// Token/categorical lookup table with gather forward and scatter-add backward.
#[derive(Clone, Debug)]
pub struct Embedding {
    pub weight: Tensor,
    pub num_embeddings: usize,
    pub embedding_dim: usize,
}

impl Embedding {
    /// Creates an `Embedding` table initialized with `N(0, 1)`.
    pub fn new(
        num_embeddings: usize,
        embedding_dim: usize,
        dtype: DType,
        device: DeviceType,
        seed: u64,
    ) -> OchreResult<Self> {
        if num_embeddings == 0 || embedding_dim == 0 {
            return Err(OchreError::InvalidParameter(
                "Embedding num_embeddings and embedding_dim must be > 0 ( >_< )".to_string(),
            ));
        }
        let weight = Tensor::randn_with(
            vec![num_embeddings, embedding_dim],
            0.0,
            1.0,
            dtype,
            device,
            seed,
            true,
        );
        Ok(Self {
            weight,
            num_embeddings,
            embedding_dim,
        })
    }

    /// Wraps an existing `[num_embeddings, embedding_dim]` parameter tensor.
    pub fn from_weight(weight: Tensor) -> OchreResult<Self> {
        if weight.shape.len() != 2 {
            return Err(OchreError::InvalidParameter(format!(
                "Embedding weight must be 2D [num_embeddings, embedding_dim], got {:?} ( >_< )",
                weight.shape
            )));
        }
        let num_embeddings = weight.shape[0];
        let embedding_dim = weight.shape[1];
        Ok(Self {
            weight,
            num_embeddings,
            embedding_dim,
        })
    }

    /// Gathers embeddings for `indices` into shape `[indices.len(), embedding_dim]`.
    pub fn forward(&self, indices: &[usize]) -> OchreResult<Tensor> {
        let mut out_data = vec![0.0f32; indices.len() * self.embedding_dim];
        self.forward_raw(indices, &mut out_data)?;
        let out_shape = vec![indices.len(), self.embedding_dim];
        let grad_active = AutogradTape::is_grad_enabled() && self.weight.requires_grad;
        let node_id = if grad_active {
            Some(AutogradTape::record(Op::Embedding {
                weight_id: self.weight.node_id,
                indices: indices.to_vec(),
                num_embeddings: self.num_embeddings,
                embedding_dim: self.embedding_dim,
            }))
        } else {
            None
        };
        Ok(Tensor {
            strides: compute_strides(&out_shape),
            shape: out_shape,
            data: out_data,
            dtype: self.weight.dtype,
            device: self.weight.device.clone(),
            requires_grad: grad_active,
            node_id,
        })
    }

    /// Gathers embeddings for `[batch, seq_len]` token indices into `[batch, seq_len, embedding_dim]`.
    pub fn forward_2d(
        &self,
        indices: &[usize],
        batch: usize,
        seq_len: usize,
    ) -> OchreResult<Tensor> {
        if indices.len() != batch * seq_len {
            return Err(OchreError::InvalidParameter(format!(
                "Embedding indices length {} does not match {batch}x{seq_len} ( >_< )",
                indices.len()
            )));
        }
        let flat = self.forward(indices)?;
        flat.reshape(vec![batch, seq_len, self.embedding_dim])
    }

    /// Zero-allocation gather forward into pre-allocated `out` (`[indices.len() * embedding_dim]`).
    pub fn forward_raw(&self, indices: &[usize], out: &mut [f32]) -> OchreResult<()> {
        let expected = indices.len() * self.embedding_dim;
        if out.len() != expected {
            return Err(OchreError::DimensionMismatch {
                expected_rows: indices.len(),
                expected_cols: self.embedding_dim,
                actual_rows: out.len(),
                actual_cols: 1,
            });
        }
        for (pos, &idx) in indices.iter().enumerate() {
            if idx >= self.num_embeddings {
                return Err(OchreError::InvalidParameter(format!(
                    "Embedding index {idx} out of bounds for num_embeddings={} ( >_< )",
                    self.num_embeddings
                )));
            }
            let src = &self.weight.data[idx * self.embedding_dim..(idx + 1) * self.embedding_dim];
            let dst = &mut out[pos * self.embedding_dim..(pos + 1) * self.embedding_dim];
            dst.copy_from_slice(src);
        }
        Ok(())
    }

    /// Zero-allocation scatter-add backward into `dw` (`[num_embeddings * embedding_dim]`).
    pub fn backward_raw(&self, indices: &[usize], dy: &[f32], dw: &mut [f32]) -> OchreResult<()> {
        if dy.len() != indices.len() * self.embedding_dim || dw.len() != self.weight.data.len() {
            return Err(OchreError::DimensionMismatch {
                expected_rows: indices.len(),
                expected_cols: self.embedding_dim,
                actual_rows: dy.len(),
                actual_cols: dw.len(),
            });
        }
        for (pos, &idx) in indices.iter().enumerate() {
            if idx >= self.num_embeddings {
                return Err(OchreError::InvalidParameter(format!(
                    "Embedding index {idx} out of bounds for num_embeddings={} ( >_< )",
                    self.num_embeddings
                )));
            }
            let src = &dy[pos * self.embedding_dim..(pos + 1) * self.embedding_dim];
            let dst = &mut dw[idx * self.embedding_dim..(idx + 1) * self.embedding_dim];
            for (d, &g) in dst.iter_mut().zip(src.iter()) {
                *d += g;
            }
        }
        Ok(())
    }
}

/// Reduction mode for [`EmbeddingBag`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EmbeddingBagMode {
    Sum = 0,
    Mean = 1,
}

impl EmbeddingBagMode {
    pub fn from_u8(tag: u8) -> OchreResult<Self> {
        match tag {
            0 => Ok(EmbeddingBagMode::Sum),
            1 => Ok(EmbeddingBagMode::Mean),
            other => Err(OchreError::InvalidParameter(format!(
                "Invalid EmbeddingBagMode tag {other} ( >_< )"
            ))),
        }
    }

    pub fn from_str_name(s: &str) -> OchreResult<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "sum" => Ok(EmbeddingBagMode::Sum),
            "mean" => Ok(EmbeddingBagMode::Mean),
            other => Err(OchreError::InvalidParameter(format!(
                "Unsupported EmbeddingBag mode '{other}'. Expected 'sum' or 'mean' ( >_< )"
            ))),
        }
    }
}

/// Pooled sparse embedding lookup (`sum` or `mean`) with optional `padding_idx` and `bias`.
///
/// Designed for variable-cardinality sparse categorical/token bags encoded as padded 2D
/// index tensors `[batch, bag_len]` without materializing dense one-hot matrices.
#[derive(Clone, Debug)]
pub struct EmbeddingBag {
    pub weight: Tensor,
    pub bias: Option<Tensor>,
    pub num_embeddings: usize,
    pub embedding_dim: usize,
    pub mode: EmbeddingBagMode,
    pub padding_idx: Option<usize>,
}

impl EmbeddingBag {
    /// Creates an `EmbeddingBag` initialized with uniform `[-1/sqrt(embedding_dim), +1/sqrt(embedding_dim)]`.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        num_embeddings: usize,
        embedding_dim: usize,
        mode: EmbeddingBagMode,
        padding_idx: Option<usize>,
        use_bias: bool,
        dtype: DType,
        device: DeviceType,
        seed: u64,
    ) -> OchreResult<Self> {
        if num_embeddings == 0 || embedding_dim == 0 {
            return Err(OchreError::InvalidParameter(
                "EmbeddingBag num_embeddings and embedding_dim must be > 0 ( >_< )".to_string(),
            ));
        }
        let bound = 1.0f32 / (embedding_dim as f32).sqrt();
        let mut weight = Tensor::uniform(
            vec![num_embeddings, embedding_dim],
            -bound,
            bound,
            dtype,
            device.clone(),
            seed,
            true,
        );
        if let Some(pad) = padding_idx
            && pad < num_embeddings
        {
            weight.data[pad * embedding_dim..(pad + 1) * embedding_dim].fill(0.0);
        }
        let bias = if use_bias {
            Some(Tensor::zeros(vec![embedding_dim], dtype, device).with_requires_grad(true))
        } else {
            None
        };
        Ok(Self {
            weight,
            bias,
            num_embeddings,
            embedding_dim,
            mode,
            padding_idx,
        })
    }

    /// Wraps existing `[num_embeddings, embedding_dim]` weight and optional `[embedding_dim]` bias.
    pub fn from_weights(
        weight: Tensor,
        bias: Option<Tensor>,
        mode: EmbeddingBagMode,
        padding_idx: Option<usize>,
    ) -> OchreResult<Self> {
        if weight.shape.len() != 2 || weight.shape[0] == 0 || weight.shape[1] == 0 {
            return Err(OchreError::InvalidParameter(format!(
                "EmbeddingBag weight must be non-empty 2D [num_embeddings, embedding_dim], got {:?} ( >_< )",
                weight.shape
            )));
        }
        let num_embeddings = weight.shape[0];
        let embedding_dim = weight.shape[1];
        if let Some(ref b) = bias
            && b.shape != [embedding_dim]
        {
            return Err(OchreError::InvalidParameter(format!(
                "EmbeddingBag bias shape {:?} does not match embedding_dim={embedding_dim} ( >_< )",
                b.shape
            )));
        }
        Ok(Self {
            weight,
            bias,
            num_embeddings,
            embedding_dim,
            mode,
            padding_idx,
        })
    }

    pub fn parameters(&self) -> Vec<&Tensor> {
        let mut v = vec![&self.weight];
        if let Some(ref b) = self.bias {
            v.push(b);
        }
        v
    }

    pub fn parameters_mut(&mut self) -> Vec<&mut Tensor> {
        let mut v = vec![&mut self.weight];
        if let Some(ref mut b) = self.bias {
            v.push(b);
        }
        v
    }

    /// Forward pass for `[batch, bag_len]` integer indices (negative indices or `padding_idx` are ignored).
    pub fn forward(&self, indices: &[i64], batch: usize, bag_len: usize) -> OchreResult<Tensor> {
        if indices.len() != batch * bag_len {
            return Err(OchreError::InvalidParameter(format!(
                "EmbeddingBag indices length {} does not match {batch}x{bag_len} ( >_< )",
                indices.len()
            )));
        }
        let dim = self.embedding_dim;
        let mut out_data = vec![0.0f32; batch * dim];
        let mean_mode = self.mode == EmbeddingBagMode::Mean;
        for b in 0..batch {
            let bag = &indices[b * bag_len..(b + 1) * bag_len];
            let dst = &mut out_data[b * dim..(b + 1) * dim];
            let mut count = 0usize;
            for &raw_idx in bag {
                if raw_idx < 0 {
                    continue;
                }
                let idx = raw_idx as usize;
                if Some(idx) == self.padding_idx || idx >= self.num_embeddings {
                    continue;
                }
                let src = &self.weight.data[idx * dim..(idx + 1) * dim];
                for d in 0..dim {
                    dst[d] += src[d];
                }
                count += 1;
            }
            if mean_mode && count > 0 {
                let inv = 1.0 / (count as f32);
                for v in dst.iter_mut() {
                    *v *= inv;
                }
            }
            if let Some(ref bias) = self.bias {
                for d in 0..dim {
                    dst[d] += bias.data[d];
                }
            }
        }
        let out_shape = vec![batch, dim];
        let grad_active = AutogradTape::is_grad_enabled()
            && (self.weight.requires_grad || self.bias.as_ref().is_some_and(|b| b.requires_grad));
        let node_id = if grad_active {
            Some(AutogradTape::record(Op::EmbeddingBag {
                weight_id: self.weight.node_id,
                bias_id: self.bias.as_ref().and_then(|b| b.node_id),
                indices: indices.to_vec(),
                batch,
                bag_len,
                num_embeddings: self.num_embeddings,
                embedding_dim: dim,
                mean_mode,
                padding_idx: self.padding_idx,
            }))
        } else {
            None
        };
        Ok(Tensor {
            strides: compute_strides(&out_shape),
            shape: out_shape,
            data: out_data,
            dtype: self.weight.dtype,
            device: self.weight.device.clone(),
            requires_grad: grad_active,
            node_id,
        })
    }

    /// Zero-allocation forward pass from `[batch, bag_len]` `f32`-encoded bag indices.
    pub fn forward_raw_f32(
        &self,
        indices_f32: &[f32],
        batch: usize,
        bag_len: usize,
        out: &mut [f32],
    ) -> OchreResult<()> {
        let dim = self.embedding_dim;
        if indices_f32.len() != batch * bag_len || out.len() != batch * dim {
            return Err(OchreError::DimensionMismatch {
                expected_rows: batch,
                expected_cols: dim,
                actual_rows: out.len(),
                actual_cols: 1,
            });
        }
        let mean_mode = self.mode == EmbeddingBagMode::Mean;
        let bias_slice = self.bias.as_ref().map(|b| b.data.as_slice());
        for b in 0..batch {
            let bag = &indices_f32[b * bag_len..(b + 1) * bag_len];
            let dst = &mut out[b * dim..(b + 1) * dim];
            dst.fill(0.0);
            let mut count = 0usize;
            for &raw_f in bag {
                if !raw_f.is_finite() || raw_f < 0.0 {
                    continue;
                }
                let idx = raw_f.round() as usize;
                if Some(idx) == self.padding_idx || idx >= self.num_embeddings {
                    continue;
                }
                let src = &self.weight.data[idx * dim..(idx + 1) * dim];
                for d in 0..dim {
                    dst[d] += src[d];
                }
                count += 1;
            }
            if mean_mode && count > 0 {
                let inv = 1.0 / (count as f32);
                for v in dst.iter_mut() {
                    *v *= inv;
                }
            }
            if let Some(bias) = bias_slice {
                for d in 0..dim {
                    dst[d] += bias[d];
                }
            }
        }
        Ok(())
    }

    /// Zero-allocation scatter-add backward from `[batch, bag_len]` `f32`-encoded bag indices.
    pub fn backward_raw_f32(
        &self,
        indices_f32: &[f32],
        batch: usize,
        bag_len: usize,
        dy: &[f32],
        dw: &mut [f32],
        db: Option<&mut [f32]>,
    ) -> OchreResult<()> {
        let dim = self.embedding_dim;
        if indices_f32.len() != batch * bag_len
            || dy.len() != batch * dim
            || dw.len() != self.weight.data.len()
        {
            return Err(OchreError::DimensionMismatch {
                expected_rows: batch,
                expected_cols: dim,
                actual_rows: dy.len(),
                actual_cols: 1,
            });
        }
        let mean_mode = self.mode == EmbeddingBagMode::Mean;
        if let Some(db_buf) = db {
            db_buf.fill(0.0);
            for b in 0..batch {
                let dy_row = &dy[b * dim..(b + 1) * dim];
                for d in 0..dim {
                    db_buf[d] += dy_row[d];
                }
            }
        }
        for b in 0..batch {
            let bag = &indices_f32[b * bag_len..(b + 1) * bag_len];
            let mut count = 0usize;
            if mean_mode {
                for &raw_f in bag {
                    if raw_f.is_finite() && raw_f >= 0.0 {
                        let idx = raw_f.round() as usize;
                        if Some(idx) != self.padding_idx && idx < self.num_embeddings {
                            count += 1;
                        }
                    }
                }
            }
            let scale = if mean_mode && count > 0 {
                1.0 / (count as f32)
            } else {
                1.0
            };
            let dy_row = &dy[b * dim..(b + 1) * dim];
            for &raw_f in bag {
                if !raw_f.is_finite() || raw_f < 0.0 {
                    continue;
                }
                let idx = raw_f.round() as usize;
                if Some(idx) == self.padding_idx || idx >= self.num_embeddings {
                    continue;
                }
                let dst = &mut dw[idx * dim..(idx + 1) * dim];
                for d in 0..dim {
                    dst[d] += dy_row[d] * scale;
                }
            }
        }
        Ok(())
    }
}

/// Multi-group shared-weight pooled sparse embedding lookup (`sum` or `mean`).
///
/// Splits each sample's `[num_groups * group_bag_len]` sparse index vector into `num_groups`
/// equal index bags, pools each group against the same shared `[num_embeddings, embedding_dim]`
/// table and optional `[embedding_dim]` bias, and concatenates the group outputs into
/// `[batch, num_groups * embedding_dim]`.
#[derive(Clone, Debug)]
pub struct GroupedEmbeddingBag {
    pub inner: EmbeddingBag,
    pub num_groups: usize,
}

impl GroupedEmbeddingBag {
    /// Creates a `GroupedEmbeddingBag` with `num_groups >= 1` sharing a single embedding table.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        num_embeddings: usize,
        embedding_dim: usize,
        num_groups: usize,
        mode: EmbeddingBagMode,
        padding_idx: Option<usize>,
        use_bias: bool,
        dtype: DType,
        device: DeviceType,
        seed: u64,
    ) -> OchreResult<Self> {
        if num_groups == 0 {
            return Err(OchreError::InvalidParameter(
                "GroupedEmbeddingBag num_groups must be >= 1 ( >_< )".to_string(),
            ));
        }
        let inner = EmbeddingBag::new(
            num_embeddings,
            embedding_dim,
            mode,
            padding_idx,
            use_bias,
            dtype,
            device,
            seed,
        )?;
        Ok(Self { inner, num_groups })
    }

    /// Wraps existing shared weights and optional bias for `num_groups >= 1`.
    pub fn from_weights(
        weight: Tensor,
        bias: Option<Tensor>,
        num_groups: usize,
        mode: EmbeddingBagMode,
        padding_idx: Option<usize>,
    ) -> OchreResult<Self> {
        if num_groups == 0 {
            return Err(OchreError::InvalidParameter(
                "GroupedEmbeddingBag num_groups must be >= 1 ( >_< )".to_string(),
            ));
        }
        let inner = EmbeddingBag::from_weights(weight, bias, mode, padding_idx)?;
        Ok(Self { inner, num_groups })
    }

    #[inline]
    pub fn out_dim(&self) -> usize {
        self.num_groups * self.inner.embedding_dim
    }

    pub fn parameters(&self) -> Vec<&Tensor> {
        self.inner.parameters()
    }

    pub fn parameters_mut(&mut self) -> Vec<&mut Tensor> {
        self.inner.parameters_mut()
    }

    /// Forward pass for `[batch, total_bag_len]` indices where `total_bag_len % num_groups == 0`.
    pub fn forward(
        &self,
        indices: &[i64],
        batch: usize,
        total_bag_len: usize,
    ) -> OchreResult<Tensor> {
        if total_bag_len == 0 || !total_bag_len.is_multiple_of(self.num_groups) {
            return Err(OchreError::InvalidParameter(format!(
                "GroupedEmbeddingBag total_bag_len={total_bag_len} must be a positive multiple of num_groups={} ( >_< )",
                self.num_groups
            )));
        }
        let eff_batch = batch * self.num_groups;
        let eff_bag_len = total_bag_len / self.num_groups;
        // Row-major [batch * num_groups, embedding_dim] has identical layout to [batch, num_groups * embedding_dim].
        let mut out = self.inner.forward(indices, eff_batch, eff_bag_len)?;
        let out_shape = vec![batch, self.out_dim()];
        out.strides = compute_strides(&out_shape);
        out.shape = out_shape;
        Ok(out)
    }

    /// Zero-allocation forward pass from `[batch, total_bag_len]` `f32`-encoded indices.
    pub fn forward_raw_f32(
        &self,
        indices_f32: &[f32],
        batch: usize,
        total_bag_len: usize,
        out: &mut [f32],
    ) -> OchreResult<()> {
        if total_bag_len == 0 || !total_bag_len.is_multiple_of(self.num_groups) {
            return Err(OchreError::InvalidParameter(format!(
                "GroupedEmbeddingBag total_bag_len={total_bag_len} must be a positive multiple of num_groups={} ( >_< )",
                self.num_groups
            )));
        }
        self.inner.forward_raw_f32(
            indices_f32,
            batch * self.num_groups,
            total_bag_len / self.num_groups,
            out,
        )
    }

    /// Zero-allocation scatter-add backward from `[batch, total_bag_len]` `f32`-encoded indices.
    pub fn backward_raw_f32(
        &self,
        indices_f32: &[f32],
        batch: usize,
        total_bag_len: usize,
        dy: &[f32],
        dw: &mut [f32],
        db: Option<&mut [f32]>,
    ) -> OchreResult<()> {
        if total_bag_len == 0 || !total_bag_len.is_multiple_of(self.num_groups) {
            return Err(OchreError::InvalidParameter(format!(
                "GroupedEmbeddingBag total_bag_len={total_bag_len} must be a positive multiple of num_groups={} ( >_< )",
                self.num_groups
            )));
        }
        self.inner.backward_raw_f32(
            indices_f32,
            batch * self.num_groups,
            total_bag_len / self.num_groups,
            dy,
            dw,
            db,
        )
    }
}

/// Regime-routed / indexed linear projection (`y[b] = x[b] @ W[route[b]]^T + b[route[b]]`).
///
/// Stores `num_routes` independent `[out_features, in_features]` weight matrices and optional
/// `[out_features]` bias vectors in contiguous tensors `[num_routes, out_features, in_features]`
/// and `[num_routes, out_features]`, selecting one route per sample without evaluating inactive routes.
#[derive(Clone, Debug)]
pub struct RoutedLinear {
    pub weight: Tensor,
    pub bias: Option<Tensor>,
    pub in_features: usize,
    pub out_features: usize,
    pub num_routes: usize,
}

impl RoutedLinear {
    /// Creates a `RoutedLinear` layer initialized with uniform `[-1/sqrt(in_features), +1/sqrt(in_features)]`.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        in_features: usize,
        out_features: usize,
        num_routes: usize,
        use_bias: bool,
        dtype: DType,
        device: DeviceType,
        seed: u64,
    ) -> OchreResult<Self> {
        if in_features == 0 || out_features == 0 || num_routes == 0 {
            return Err(OchreError::InvalidParameter(
                "RoutedLinear in_features, out_features, and num_routes must be > 0 ( >_< )"
                    .to_string(),
            ));
        }
        let bound = 1.0f32 / (in_features as f32).sqrt();
        let weight = Tensor::uniform(
            vec![num_routes, out_features, in_features],
            -bound,
            bound,
            dtype,
            device.clone(),
            seed,
            true,
        );
        let bias = if use_bias {
            Some(
                Tensor::zeros(vec![num_routes, out_features], dtype, device)
                    .with_requires_grad(true),
            )
        } else {
            None
        };
        Ok(Self {
            weight,
            bias,
            in_features,
            out_features,
            num_routes,
        })
    }

    /// Wraps existing `[num_routes, out_features, in_features]` weight and optional `[num_routes, out_features]` bias.
    pub fn from_weights(weight: Tensor, bias: Option<Tensor>) -> OchreResult<Self> {
        if weight.shape.len() != 3
            || weight.shape[0] == 0
            || weight.shape[1] == 0
            || weight.shape[2] == 0
        {
            return Err(OchreError::InvalidParameter(format!(
                "RoutedLinear weight must be non-empty 3D [num_routes, out_features, in_features], got {:?} ( >_< )",
                weight.shape
            )));
        }
        let num_routes = weight.shape[0];
        let out_features = weight.shape[1];
        let in_features = weight.shape[2];
        if let Some(ref b) = bias
            && b.shape != [num_routes, out_features]
        {
            return Err(OchreError::InvalidParameter(format!(
                "RoutedLinear bias shape {:?} does not match [{num_routes}, {out_features}] ( >_< )",
                b.shape
            )));
        }
        Ok(Self {
            weight,
            bias,
            in_features,
            out_features,
            num_routes,
        })
    }

    pub fn parameters(&self) -> Vec<&Tensor> {
        let mut v = vec![&self.weight];
        if let Some(ref b) = self.bias {
            v.push(b);
        }
        v
    }

    pub fn parameters_mut(&mut self) -> Vec<&mut Tensor> {
        let mut v = vec![&mut self.weight];
        if let Some(ref mut b) = self.bias {
            v.push(b);
        }
        v
    }

    /// Forward pass with autograd for `[batch, in_features]` input and `[batch]` route IDs.
    pub fn forward(&self, x: &Tensor, route_ids: &[usize]) -> OchreResult<Tensor> {
        let (batch, cols) = match x.shape.as_slice() {
            [b, c] => (*b, *c),
            [c] => (1, *c),
            other => {
                return Err(OchreError::InvalidParameter(format!(
                    "RoutedLinear expects 1D or 2D input, got shape {:?} ( >_< )",
                    other
                )));
            }
        };
        if cols != self.in_features {
            return Err(OchreError::DimensionMismatch {
                expected_rows: batch,
                expected_cols: self.in_features,
                actual_rows: batch,
                actual_cols: cols,
            });
        }
        if route_ids.len() != batch {
            return Err(OchreError::InvalidParameter(format!(
                "RoutedLinear route_ids length {} does not match batch={batch} ( >_< )",
                route_ids.len()
            )));
        }
        for &r in route_ids {
            if r >= self.num_routes {
                return Err(OchreError::InvalidParameter(format!(
                    "RoutedLinear route_id {r} out of range for num_routes={} ( >_< )",
                    self.num_routes
                )));
            }
        }
        let mut out_data = vec![0.0f32; batch * self.out_features];
        self.forward_raw(&x.data, route_ids, batch, &mut out_data)?;
        let out_shape = if x.shape.len() == 1 {
            vec![self.out_features]
        } else {
            vec![batch, self.out_features]
        };
        let grad_active = AutogradTape::is_grad_enabled()
            && (x.requires_grad
                || self.weight.requires_grad
                || self.bias.as_ref().is_some_and(|b| b.requires_grad));
        let node_id = if grad_active {
            Some(AutogradTape::record(Op::RoutedLinear {
                input_id: x.node_id,
                weight_id: self.weight.node_id,
                bias_id: self.bias.as_ref().and_then(|b| b.node_id),
                input_data: x.data.clone(),
                weight_data: self.weight.data.clone(),
                route_ids: route_ids.to_vec(),
                batch,
                in_features: self.in_features,
                out_features: self.out_features,
                num_routes: self.num_routes,
            }))
        } else {
            None
        };
        Ok(Tensor {
            strides: compute_strides(&out_shape),
            shape: out_shape,
            data: out_data,
            dtype: self.weight.dtype,
            device: self.weight.device.clone(),
            requires_grad: grad_active,
            node_id,
        })
    }

    /// Zero-allocation CPU forward pass for `[batch, in_features]` input and `[batch]` route IDs.
    pub fn forward_raw(
        &self,
        x: &[f32],
        route_ids: &[usize],
        batch: usize,
        out: &mut [f32],
    ) -> OchreResult<()> {
        let in_f = self.in_features;
        let out_f = self.out_features;
        let route_stride = out_f * in_f;
        if x.len() != batch * in_f || route_ids.len() != batch || out.len() != batch * out_f {
            return Err(OchreError::DimensionMismatch {
                expected_rows: batch,
                expected_cols: out_f,
                actual_rows: out.len(),
                actual_cols: 1,
            });
        }
        let bias_slice = self.bias.as_ref().map(|b| b.data.as_slice());
        for b in 0..batch {
            let r = route_ids[b];
            if r >= self.num_routes {
                return Err(OchreError::InvalidParameter(format!(
                    "RoutedLinear route_id {r} out of range for num_routes={} ( >_< )",
                    self.num_routes
                )));
            }
            let x_row = &x[b * in_f..(b + 1) * in_f];
            let w_route = &self.weight.data[r * route_stride..(r + 1) * route_stride];
            let dst = &mut out[b * out_f..(b + 1) * out_f];
            for oc in 0..out_f {
                let w_row = &w_route[oc * in_f..(oc + 1) * in_f];
                let mut acc = bias_slice.map_or(0.0f32, |bs| bs[r * out_f + oc]);
                for k in 0..in_f {
                    acc += x_row[k] * w_row[k];
                }
                dst[oc] = acc;
            }
        }
        Ok(())
    }

    /// Zero-allocation CPU backward pass for `[batch, out_features]` upstream gradient.
    #[allow(clippy::too_many_arguments)]
    pub fn backward_raw(
        &self,
        x: &[f32],
        dy: &[f32],
        route_ids: &[usize],
        batch: usize,
        dx: Option<&mut [f32]>,
        dw: &mut [f32],
        db: Option<&mut [f32]>,
    ) -> OchreResult<()> {
        let in_f = self.in_features;
        let out_f = self.out_features;
        let route_stride = out_f * in_f;
        if x.len() != batch * in_f
            || dy.len() != batch * out_f
            || route_ids.len() != batch
            || dw.len() != self.weight.data.len()
        {
            return Err(OchreError::DimensionMismatch {
                expected_rows: batch,
                expected_cols: out_f,
                actual_rows: dy.len(),
                actual_cols: 1,
            });
        }
        dw.fill(0.0);
        if let Some(db_buf) = db {
            db_buf.fill(0.0);
            for b in 0..batch {
                let r = route_ids[b].min(self.num_routes - 1);
                let dy_row = &dy[b * out_f..(b + 1) * out_f];
                let db_route = &mut db_buf[r * out_f..(r + 1) * out_f];
                for oc in 0..out_f {
                    db_route[oc] += dy_row[oc];
                }
            }
        }
        if let Some(dx_buf) = dx {
            dx_buf.fill(0.0);
            for b in 0..batch {
                let r = route_ids[b].min(self.num_routes - 1);
                let dy_row = &dy[b * out_f..(b + 1) * out_f];
                let w_route = &self.weight.data[r * route_stride..(r + 1) * route_stride];
                let dx_row = &mut dx_buf[b * in_f..(b + 1) * in_f];
                for oc in 0..out_f {
                    let g = dy_row[oc];
                    let w_row = &w_route[oc * in_f..(oc + 1) * in_f];
                    for k in 0..in_f {
                        dx_row[k] += g * w_row[k];
                    }
                }
            }
        }
        for b in 0..batch {
            let r = route_ids[b].min(self.num_routes - 1);
            let x_row = &x[b * in_f..(b + 1) * in_f];
            let dy_row = &dy[b * out_f..(b + 1) * out_f];
            let dw_route = &mut dw[r * route_stride..(r + 1) * route_stride];
            for oc in 0..out_f {
                let g = dy_row[oc];
                let dw_row = &mut dw_route[oc * in_f..(oc + 1) * in_f];
                for k in 0..in_f {
                    dw_row[k] += g * x_row[k];
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_linear_forward_and_backward() {
        AutogradTape::clear();
        let lin = Linear::new(3, 2, true, DType::F32, DeviceType::Cpu, 7).unwrap();
        let x = Tensor::new(
            vec![1.0, 2.0, 3.0, -1.0, 0.5, 2.0],
            vec![2, 3],
            DType::F32,
            DeviceType::Cpu,
            true,
        )
        .unwrap();
        let y = lin.forward(&x).unwrap();
        assert_eq!(y.shape, vec![2, 2]);

        let mut raw_y = vec![0.0f32; 4];
        lin.forward_raw(&x.data, 2, &mut raw_y).unwrap();
        for (&a, &b) in y.data.iter().zip(raw_y.iter()) {
            assert!((a - b).abs() < 1e-5);
        }

        let loss = y.sum(None).unwrap();
        let grads = loss.backward().unwrap();
        let dw = grads.get(lin.weight.node_id.unwrap()).unwrap();
        let db = grads
            .get(lin.bias.as_ref().unwrap().node_id.unwrap())
            .unwrap();
        assert_eq!(dw.len(), 6);
        assert_eq!(db, &[2.0, 2.0]);
    }

    #[test]
    fn test_dropout_inverted_scale_and_eval() {
        AutogradTape::clear();
        let mut drop = Dropout::new(0.5, 123).unwrap();
        let x = Tensor::ones(vec![100], DType::F32, DeviceType::Cpu).with_requires_grad(true);
        let y = drop.forward(&x).unwrap();
        let nonzero = y.data.iter().filter(|&&v| v > 0.0).count();
        assert!(nonzero > 20 && nonzero < 80);
        for &v in &y.data {
            assert!(v == 0.0 || (v - 2.0).abs() < 1e-6);
        }
        let grads = y.sum(None).unwrap().backward().unwrap();
        assert_eq!(grads.get(x.node_id.unwrap()).unwrap(), y.data.as_slice());

        drop.training = false;
        let eval_y = drop.forward(&x).unwrap();
        assert_eq!(eval_y.data, x.data);
    }

    #[test]
    fn test_embedding_gather_and_scatter_add_backward() {
        AutogradTape::clear();
        let emb = Embedding::new(5, 3, DType::F32, DeviceType::Cpu, 99).unwrap();
        let out = emb.forward(&[1, 3, 1]).unwrap();
        assert_eq!(out.shape, vec![3, 3]);
        assert_eq!(&out.data[0..3], &out.data[6..9]);

        let grads = out.sum(None).unwrap().backward().unwrap();
        let dw = grads.get(emb.weight.node_id.unwrap()).unwrap();
        assert_eq!(&dw[0..3], &[0.0, 0.0, 0.0]);
        assert_eq!(&dw[3..6], &[2.0, 2.0, 2.0]);
        assert_eq!(&dw[9..12], &[1.0, 1.0, 1.0]);
    }

    #[test]
    fn test_clamp_crelu_screlu_autograd_finite_diff() {
        let vals = vec![-0.75f32, -0.1, 0.25, 0.6, 0.85, 1.4];
        let upstream = vec![0.4f32, -0.5, 1.2, -0.8, 0.7, 0.9];
        let eps = 1e-3f32;

        // CReLU forward & gradient check
        AutogradTape::clear();
        let x = Tensor::new(vals.clone(), vec![6], DType::F32, DeviceType::Cpu, true).unwrap();
        let y = CReLU.forward(&x).unwrap();
        let w = Tensor::new(
            upstream.clone(),
            vec![6],
            DType::F32,
            DeviceType::Cpu,
            false,
        )
        .unwrap();
        let grads = y.mul(&w).unwrap().sum(None).unwrap().backward().unwrap();
        let dx = grads.get(x.node_id.unwrap()).unwrap();
        for i in 0..vals.len() {
            let expected_y = vals[i].clamp(0.0, 1.0);
            assert!((y.data[i] - expected_y).abs() < 1e-6);
            let f_plus = (vals[i] + eps).clamp(0.0, 1.0) * upstream[i];
            let f_minus = (vals[i] - eps).clamp(0.0, 1.0) * upstream[i];
            let num = (f_plus - f_minus) / (2.0 * eps);
            assert!(
                (dx[i] - num).abs() < 1e-3,
                "crelu grad[{i}]: {} vs {num}",
                dx[i]
            );
        }

        // SCReLU forward & gradient check
        AutogradTape::clear();
        let x = Tensor::new(vals.clone(), vec![6], DType::F32, DeviceType::Cpu, true).unwrap();
        let y = SCReLU.forward(&x).unwrap();
        let w = Tensor::new(
            upstream.clone(),
            vec![6],
            DType::F32,
            DeviceType::Cpu,
            false,
        )
        .unwrap();
        let grads = y.mul(&w).unwrap().sum(None).unwrap().backward().unwrap();
        let dx = grads.get(x.node_id.unwrap()).unwrap();
        for i in 0..vals.len() {
            let c = vals[i].clamp(0.0, 1.0);
            assert!((y.data[i] - c * c).abs() < 1e-6);
            let c_p = (vals[i] + eps).clamp(0.0, 1.0);
            let c_m = (vals[i] - eps).clamp(0.0, 1.0);
            let num = ((c_p * c_p - c_m * c_m) * upstream[i]) / (2.0 * eps);
            assert!(
                (dx[i] - num).abs() < 1e-3,
                "screlu grad[{i}]: {} vs {num}",
                dx[i]
            );
        }

        // Generic Tensor::clamp(-0.5, 0.75) check
        AutogradTape::clear();
        let x = Tensor::new(vals.clone(), vec![6], DType::F32, DeviceType::Cpu, true).unwrap();
        let y = x.clamp(-0.5, 0.75).unwrap();
        let w = Tensor::new(
            upstream.clone(),
            vec![6],
            DType::F32,
            DeviceType::Cpu,
            false,
        )
        .unwrap();
        let grads = y.mul(&w).unwrap().sum(None).unwrap().backward().unwrap();
        let dx = grads.get(x.node_id.unwrap()).unwrap();
        for i in 0..vals.len() {
            let f_plus = (vals[i] + eps).clamp(-0.5, 0.75) * upstream[i];
            let f_minus = (vals[i] - eps).clamp(-0.5, 0.75) * upstream[i];
            let num = (f_plus - f_minus) / (2.0 * eps);
            assert!(
                (dx[i] - num).abs() < 1e-3,
                "clamp grad[{i}]: {} vs {num}",
                dx[i]
            );
        }
    }

    #[test]
    fn test_embedding_bag_sum_mean_padding_and_bias_backward() {
        AutogradTape::clear();
        let eb_sum = EmbeddingBag::new(
            6,
            4,
            EmbeddingBagMode::Sum,
            Some(0),
            true,
            DType::F32,
            DeviceType::Cpu,
            31,
        )
        .unwrap();
        // Bag 0: [1, 3, 0(pad), -1(ignore)] -> sum of rows 1 + 3 + bias
        // Bag 1: [3, 3, 2, 0(pad)] -> 2*row3 + row2 + bias
        let indices = vec![1i64, 3, 0, -1, 3, 3, 2, 0];
        let out = eb_sum.forward(&indices, 2, 4).unwrap();
        assert_eq!(out.shape, vec![2, 4]);
        let grads = out.sum(None).unwrap().backward().unwrap();
        let dw = grads.get(eb_sum.weight.node_id.unwrap()).unwrap();
        let db = grads
            .get(eb_sum.bias.as_ref().unwrap().node_id.unwrap())
            .unwrap();
        assert_eq!(&dw[0..4], &[0.0; 4]); // padding_idx=0 receives 0 grad
        assert_eq!(&dw[4..8], &[1.0; 4]); // idx 1 appears once
        assert_eq!(&dw[8..12], &[1.0; 4]); // idx 2 appears once
        assert_eq!(&dw[12..16], &[3.0; 4]); // idx 3 appears 3 times
        assert_eq!(db, &[2.0; 4]);

        // Mean mode check
        AutogradTape::clear();
        let eb_mean = EmbeddingBag::new(
            6,
            4,
            EmbeddingBagMode::Mean,
            Some(0),
            false,
            DType::F32,
            DeviceType::Cpu,
            32,
        )
        .unwrap();
        let out_m = eb_mean.forward(&indices, 2, 4).unwrap();
        let grads_m = out_m.sum(None).unwrap().backward().unwrap();
        let dw_m = grads_m.get(eb_mean.weight.node_id.unwrap()).unwrap();
        assert_eq!(&dw_m[0..4], &[0.0; 4]);
        // Bag 0 has 2 valid items -> weight 0.5 for idx 1 and idx 3
        // Bag 1 has 3 valid items -> weight 1/3 for idx 2 and 2/3 for idx 3
        for d in 0..4 {
            assert!((dw_m[4 + d] - 0.5).abs() < 1e-6);
            assert!((dw_m[8 + d] - (1.0 / 3.0)).abs() < 1e-6);
            assert!((dw_m[12 + d] - (0.5 + 2.0 / 3.0)).abs() < 1e-6);
        }
    }
}
