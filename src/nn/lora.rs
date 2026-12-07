// OchreML LoRA (Low-Rank Adaptation) Module (＾▽＾)
// Implements frozen-base LoRALinear with weight merging/unmerging and DIT\x01 tag 102 adapter state persistence.

use crate::device::DeviceType;
use crate::dit_io::{
    ByteReader, check_magic_and_tag, write_header, write_str, write_u8, write_usize,
};
use crate::error::{OchreError, OchreResult};
use crate::nn::dtype::{DType, TensorStorage};
use crate::nn::gemm_f32::sgemm;
use crate::nn::layers::Linear;
use crate::nn::tensor::{FastRng, Tensor};

/// Binary serialization tag for `LoRAAdapterState` / state dicts in `.dit` files.
pub const TAG_NN_STATE_DICT: u8 = 102;

/// Low-Rank Adaptation wrapper around a frozen `Linear` layer:
/// `y = x @ W^T (+ b) + (alpha / rank) * (x @ A^T) @ B^T`.
#[derive(Clone, Debug)]
pub struct LoRALinear {
    pub base: Linear,
    pub lora_a: Tensor,
    pub lora_b: Tensor,
    pub rank: usize,
    pub alpha: f32,
    pub merged: bool,
}

impl LoRALinear {
    /// Wraps `base` in a `LoRALinear` adapter, freezing `base` parameters and initializing
    /// `lora_a` `[rank, in_features]` (Kaiming normal) and `lora_b` `[out_features, rank]` (zeros).
    pub fn new(base: Linear, rank: usize, alpha: f32, seed: u64) -> OchreResult<Self> {
        if rank == 0 {
            return Err(OchreError::InvalidParameter(
                "LoRALinear rank must be > 0 ( >_< )".to_string(),
            ));
        }
        if !alpha.is_finite() || alpha <= 0.0 {
            return Err(OchreError::InvalidParameter(format!(
                "LoRALinear alpha={alpha} must be finite and > 0 ( >_< )"
            )));
        }

        let mut frozen_base = base;
        frozen_base.weight = frozen_base.weight.with_requires_grad(false);
        if let Some(b) = frozen_base.bias.take() {
            frozen_base.bias = Some(b.with_requires_grad(false));
        }

        let std = (2.0f32 / (frozen_base.in_features as f32)).sqrt();
        let lora_a = Tensor::randn_with(
            vec![rank, frozen_base.in_features],
            0.0,
            std,
            frozen_base.dtype,
            frozen_base.device.clone(),
            seed,
            true,
        );
        let lora_b = Tensor::zeros(
            vec![frozen_base.out_features, rank],
            frozen_base.dtype,
            frozen_base.device.clone(),
        )
        .with_requires_grad(true);

        Ok(Self {
            base: frozen_base,
            lora_a,
            lora_b,
            rank,
            alpha,
            merged: false,
        })
    }

    /// Constructs a `LoRALinear` from an existing `base` and pre-initialized `lora_a` / `lora_b` tensors.
    pub fn from_parts(
        base: Linear,
        lora_a: Tensor,
        lora_b: Tensor,
        rank: usize,
        alpha: f32,
    ) -> OchreResult<Self> {
        if rank == 0 {
            return Err(OchreError::InvalidParameter(
                "LoRALinear rank must be > 0 ( >_< )".to_string(),
            ));
        }
        if !alpha.is_finite() || alpha <= 0.0 {
            return Err(OchreError::InvalidParameter(format!(
                "LoRALinear alpha={alpha} must be finite and > 0 ( >_< )"
            )));
        }
        if lora_a.shape != [rank, base.in_features] {
            return Err(OchreError::InvalidParameter(format!(
                "LoRALinear lora_a shape {:?} != expected [{rank}, {}] ( >_< )",
                lora_a.shape, base.in_features
            )));
        }
        if lora_b.shape != [base.out_features, rank] {
            return Err(OchreError::InvalidParameter(format!(
                "LoRALinear lora_b shape {:?} != expected [{}, {rank}] ( >_< )",
                lora_b.shape, base.out_features
            )));
        }
        let mut frozen_base = base;
        frozen_base.weight = frozen_base.weight.with_requires_grad(false);
        if let Some(b) = frozen_base.bias.take() {
            frozen_base.bias = Some(b.with_requires_grad(false));
        }
        Ok(Self {
            base: frozen_base,
            lora_a: lora_a.with_requires_grad(true),
            lora_b: lora_b.with_requires_grad(true),
            rank,
            alpha,
            merged: false,
        })
    }

    /// Adapter scaling factor `alpha / rank`.
    #[inline]
    pub fn scaling(&self) -> f32 {
        self.alpha / (self.rank as f32)
    }

    /// Autograd-tracked forward pass. Uses `base.forward(x)` directly when merged,
    /// or `x @ W^T (+ b) + (alpha / r) * (x @ A^T) @ B^T` when unmerged.
    pub fn forward(&self, x: &Tensor) -> OchreResult<Tensor> {
        let base_out = self.base.forward(x)?;
        if self.merged {
            return Ok(base_out);
        }
        let xa = x.matmul_trans(&self.lora_a, false, true)?;
        let xab = xa.matmul_trans(&self.lora_b, false, true)?;
        let scaled = xab.scale(self.scaling())?;
        base_out.add(&scaled)
    }

    /// Folds `(alpha / rank) * (B @ A)` into `base.weight` for zero-overhead inference.
    pub fn merge_weights(&mut self) -> OchreResult<()> {
        if self.merged {
            return Ok(());
        }
        let scale = self.scaling();
        sgemm(
            self.base.out_features,
            self.base.in_features,
            self.rank,
            &self.lora_b.data,
            &self.lora_a.data,
            &mut self.base.weight.data,
            false,
            false,
            scale,
            1.0,
        )?;
        if self.base.dtype != DType::F32 {
            self.base.weight.data =
                TensorStorage::from_f32_slice(&self.base.weight.data, self.base.dtype).to_f32_vec();
        }
        self.merged = true;
        Ok(())
    }

    /// Subtracts `(alpha / rank) * (B @ A)` from `base.weight` to restore unmerged training state.
    pub fn unmerge_weights(&mut self) -> OchreResult<()> {
        if !self.merged {
            return Ok(());
        }
        let scale = self.scaling();
        sgemm(
            self.base.out_features,
            self.base.in_features,
            self.rank,
            &self.lora_b.data,
            &self.lora_a.data,
            &mut self.base.weight.data,
            false,
            false,
            -scale,
            1.0,
        )?;
        if self.base.dtype != DType::F32 {
            self.base.weight.data =
                TensorStorage::from_f32_slice(&self.base.weight.data, self.base.dtype).to_f32_vec();
        }
        self.merged = false;
        Ok(())
    }

    /// Returns references to the trainable LoRA adapter parameters (`lora_a`, `lora_b`).
    pub fn parameters(&self) -> Vec<&Tensor> {
        vec![&self.lora_a, &self.lora_b]
    }

    /// Returns mutable references to the trainable LoRA adapter parameters (`lora_a`, `lora_b`).
    pub fn parameters_mut(&mut self) -> Vec<&mut Tensor> {
        vec![&mut self.lora_a, &mut self.lora_b]
    }
}

/// Named LoRA adapter entry storing `(name, rank, alpha, lora_a, lora_b)`.
#[derive(Clone, Debug)]
pub struct LoRAAdapterEntry {
    pub name: String,
    pub rank: usize,
    pub alpha: f32,
    pub lora_a: Tensor,
    pub lora_b: Tensor,
}

/// Serializable collection of named LoRA adapter `A`/`B` tensors (`TAG_NN_STATE_DICT = 102`).
#[derive(Clone, Debug, Default)]
pub struct LoRAAdapterState {
    pub adapters: Vec<LoRAAdapterEntry>,
}

impl LoRAAdapterState {
    /// Creates an empty `LoRAAdapterState`.
    pub fn new() -> Self {
        Self {
            adapters: Vec::new(),
        }
    }

    /// Inserts or replaces a named `LoRALinear` adapter in the state dictionary.
    pub fn insert(&mut self, name: impl Into<String>, layer: &LoRALinear) -> OchreResult<()> {
        let name = name.into();
        if name.is_empty() {
            return Err(OchreError::InvalidParameter(
                "LoRAAdapterState adapter name cannot be empty ( >_< )".to_string(),
            ));
        }
        let entry = LoRAAdapterEntry {
            name: name.clone(),
            rank: layer.rank,
            alpha: layer.alpha,
            lora_a: layer.lora_a.detach(),
            lora_b: layer.lora_b.detach(),
        };
        if let Some(existing) = self.adapters.iter_mut().find(|a| a.name == name) {
            *existing = entry;
        } else {
            self.adapters.push(entry);
        }
        Ok(())
    }

    /// Builds a `LoRAAdapterState` from a slice of `(name, &LoRALinear)` pairs.
    pub fn from_named_layers(layers: &[(&str, &LoRALinear)]) -> OchreResult<Self> {
        let mut state = Self::new();
        for &(name, layer) in layers {
            state.insert(name, layer)?;
        }
        Ok(state)
    }

    /// Looks up a named adapter entry.
    pub fn get(&self, name: &str) -> Option<&LoRAAdapterEntry> {
        self.adapters.iter().find(|a| a.name == name)
    }

    /// Loads the named adapter weights into `target`, validating shape, rank, and merged state.
    pub fn apply_to(&self, name: &str, target: &mut LoRALinear) -> OchreResult<()> {
        let entry = self.get(name).ok_or_else(|| {
            OchreError::InvalidParameter(format!(
                "Adapter '{name}' not found in LoRAAdapterState ( >_< )"
            ))
        })?;
        if entry.lora_a.shape != target.lora_a.shape || entry.lora_b.shape != target.lora_b.shape {
            return Err(OchreError::InvalidParameter(format!(
                "Adapter '{name}' shapes ({:?}, {:?}) do not match target ({:?}, {:?}) ( >_< )",
                entry.lora_a.shape, entry.lora_b.shape, target.lora_a.shape, target.lora_b.shape
            )));
        }
        if target.merged {
            target.unmerge_weights()?;
        }
        target.rank = entry.rank;
        target.alpha = entry.alpha;
        target.lora_a.data.copy_from_slice(&entry.lora_a.data);
        target.lora_b.data.copy_from_slice(&entry.lora_b.data);
        Ok(())
    }

    /// Serializes all named LoRA adapters into `DIT\x01` format with `TAG_NN_STATE_DICT` (`102`).
    pub fn to_dit_bytes(&self) -> Vec<u8> {
        let mut buf = write_header(TAG_NN_STATE_DICT);
        write_usize(&mut buf, self.adapters.len());
        for entry in &self.adapters {
            write_str(&mut buf, &entry.name);
            write_usize(&mut buf, entry.rank);
            write_f32(&mut buf, entry.alpha);
            write_u8(&mut buf, dtype_to_tag(entry.lora_a.dtype));
            write_usize(&mut buf, entry.lora_a.shape[0]);
            write_usize(&mut buf, entry.lora_a.shape[1]);
            write_f32_vec(&mut buf, &entry.lora_a.data);
            write_usize(&mut buf, entry.lora_b.shape[0]);
            write_usize(&mut buf, entry.lora_b.shape[1]);
            write_f32_vec(&mut buf, &entry.lora_b.data);
        }
        buf
    }

    /// Deserializes `LoRAAdapterState` from `DIT\x01` bytes onto `device`.
    pub fn from_dit_bytes(bytes: &[u8], device: DeviceType) -> OchreResult<Self> {
        let mut r = ByteReader::new(bytes);
        check_magic_and_tag(&mut r, TAG_NN_STATE_DICT)?;
        let count = r.read_usize()?;
        let mut adapters = Vec::with_capacity(count);
        for _ in 0..count {
            let name = r.read_str()?;
            let rank = r.read_usize()?;
            let alpha = read_f32(&mut r)?;
            if rank == 0 || !alpha.is_finite() || alpha <= 0.0 {
                return Err(OchreError::CorruptedDitFile);
            }
            let dtype = tag_to_dtype(r.read_u8()?)?;
            let a_rows = r.read_usize()?;
            let a_cols = r.read_usize()?;
            let a_data = read_f32_vec(&mut r)?;
            let lora_a = Tensor::parameter(a_data, vec![a_rows, a_cols], dtype, device.clone())?;

            let b_rows = r.read_usize()?;
            let b_cols = r.read_usize()?;
            let b_data = read_f32_vec(&mut r)?;
            let lora_b = Tensor::parameter(b_data, vec![b_rows, b_cols], dtype, device.clone())?;

            adapters.push(LoRAAdapterEntry {
                name,
                rank,
                alpha,
                lora_a,
                lora_b,
            });
        }
        Ok(Self { adapters })
    }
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

fn write_f32(buf: &mut Vec<u8>, v: f32) {
    buf.extend_from_slice(&v.to_le_bytes());
}

fn write_f32_vec(buf: &mut Vec<u8>, v: &[f32]) {
    write_usize(buf, v.len());
    for &x in v {
        write_f32(buf, x);
    }
}

fn read_f32(r: &mut ByteReader<'_>) -> OchreResult<f32> {
    let b = r.read_exact(4)?;
    let mut arr = [0u8; 4];
    arr.copy_from_slice(b);
    Ok(f32::from_le_bytes(arr))
}

fn read_f32_vec(r: &mut ByteReader<'_>) -> OchreResult<Vec<f32>> {
    let len = r.read_usize()?;
    let mut vec = Vec::with_capacity(len);
    for _ in 0..len {
        vec.push(read_f32(r)?);
    }
    Ok(vec)
}

/// Raw-slice LoRA adapter pair `(A, B)` for zero-overhead QLoRA forward/backward passes (＾ω＾).
/// `a` has row-major shape `[rank, in_features]` (Kaiming normal init);
/// `b` has row-major shape `[out_features, rank]` (zero init).
#[derive(Clone, Debug)]
pub struct LoRAAdapterMatrix {
    pub a: Vec<f32>,
    pub b: Vec<f32>,
    pub in_features: usize,
    pub out_features: usize,
    pub rank: usize,
    pub alpha: f32,
}

impl LoRAAdapterMatrix {
    /// Creates a new `LoRAAdapterMatrix` with Kaiming-normal `a` and zero-initialized `b`.
    pub fn new(
        in_features: usize,
        out_features: usize,
        rank: usize,
        alpha: f32,
        seed: u64,
    ) -> OchreResult<Self> {
        if in_features == 0 || out_features == 0 {
            return Err(OchreError::InvalidParameter(format!(
                "LoRAAdapterMatrix dimensions ({in_features} -> {out_features}) must be > 0 ( >_< )"
            )));
        }
        if rank == 0 {
            return Err(OchreError::InvalidParameter(
                "LoRAAdapterMatrix rank must be > 0 ( >_< )".to_string(),
            ));
        }
        if !alpha.is_finite() || alpha <= 0.0 {
            return Err(OchreError::InvalidParameter(format!(
                "LoRAAdapterMatrix alpha={alpha} must be finite and > 0 ( >_< )"
            )));
        }

        let a_len = rank.checked_mul(in_features).ok_or_else(|| {
            OchreError::InvalidParameter("LoRAAdapterMatrix A dimensions overflow ( >_< )".into())
        })?;
        let b_len = out_features.checked_mul(rank).ok_or_else(|| {
            OchreError::InvalidParameter("LoRAAdapterMatrix B dimensions overflow ( >_< )".into())
        })?;

        let std = (2.0f32 / (in_features as f32)).sqrt();
        let mut rng = FastRng::new(seed);
        let mut a = Vec::with_capacity(a_len);
        while a.len() < a_len {
            let (z0, z1) = rng.next_normal_pair();
            a.push(std * z0);
            if a.len() < a_len {
                a.push(std * z1);
            }
        }
        let b = vec![0.0f32; b_len];

        Ok(Self {
            a,
            b,
            in_features,
            out_features,
            rank,
            alpha,
        })
    }

    /// Adapter scaling factor `alpha / rank`.
    #[inline]
    pub fn scaling(&self) -> f32 {
        self.alpha / (self.rank as f32)
    }

    /// Total number of trainable scalar parameters (`a.len() + b.len()`).
    #[inline]
    pub fn num_parameters(&self) -> usize {
        self.a.len() + self.b.len()
    }

    /// Accumulates `(alpha / rank) * (x @ A^T) @ B^T` into `out` (`[rows, out_features]`).
    pub fn forward_add(&self, x: &[f32], rows: usize, out: &mut [f32]) -> OchreResult<()> {
        let expected_x = rows.checked_mul(self.in_features).ok_or_else(|| {
            OchreError::InvalidParameter("LoRAAdapterMatrix forward_add x overflow ( >_< )".into())
        })?;
        let expected_out = rows.checked_mul(self.out_features).ok_or_else(|| {
            OchreError::InvalidParameter(
                "LoRAAdapterMatrix forward_add out overflow ( >_< )".into(),
            )
        })?;
        if x.len() != expected_x {
            return Err(OchreError::DimensionMismatch {
                expected_rows: rows,
                expected_cols: self.in_features,
                actual_rows: rows,
                actual_cols: x.len().checked_div(rows).unwrap_or(x.len()),
            });
        }
        if out.len() != expected_out {
            return Err(OchreError::DimensionMismatch {
                expected_rows: rows,
                expected_cols: self.out_features,
                actual_rows: rows,
                actual_cols: out.len().checked_div(rows).unwrap_or(out.len()),
            });
        }
        if rows == 0 {
            return Ok(());
        }

        let mut h = vec![0.0f32; rows * self.rank];
        sgemm(
            rows,
            self.rank,
            self.in_features,
            x,
            &self.a,
            &mut h,
            false,
            true,
            1.0,
            0.0,
        )?;
        sgemm(
            rows,
            self.out_features,
            self.rank,
            &h,
            &self.b,
            out,
            false,
            true,
            self.scaling(),
            1.0,
        )
    }

    /// Accumulates gradients into `dx_out` (`[rows, in_features]`), `da_accum` (`[rank, in_features]`),
    /// and `db_accum` (`[out_features, rank]`) given `x` (`[rows, in_features]`) and `dy` (`[rows, out_features]`).
    pub fn backward_accum(
        &self,
        x: &[f32],
        dy: &[f32],
        rows: usize,
        dx_out: &mut [f32],
        da_accum: &mut [f32],
        db_accum: &mut [f32],
    ) -> OchreResult<()> {
        if x.len() != rows * self.in_features || dx_out.len() != rows * self.in_features {
            return Err(OchreError::InvalidParameter(format!(
                "LoRAAdapterMatrix backward_accum x/dx len mismatch for [{rows}, {}] ( >_< )",
                self.in_features
            )));
        }
        if dy.len() != rows * self.out_features {
            return Err(OchreError::InvalidParameter(format!(
                "LoRAAdapterMatrix backward_accum dy len {} != {} ( >_< )",
                dy.len(),
                rows * self.out_features
            )));
        }
        if da_accum.len() != self.a.len() || db_accum.len() != self.b.len() {
            return Err(OchreError::InvalidParameter(format!(
                "LoRAAdapterMatrix backward_accum da/db len mismatch (got {}, {} vs expected {}, {}) ( >_< )",
                da_accum.len(),
                db_accum.len(),
                self.a.len(),
                self.b.len()
            )));
        }
        if rows == 0 {
            return Ok(());
        }

        let s = self.scaling();
        // Recompute low-rank activation H = x @ A^T [rows, rank] to avoid storing per-layer intermediates.
        let mut h = vec![0.0f32; rows * self.rank];
        sgemm(
            rows,
            self.rank,
            self.in_features,
            x,
            &self.a,
            &mut h,
            false,
            true,
            1.0,
            0.0,
        )?;
        // dB += s * dy^T @ H
        sgemm(
            self.out_features,
            self.rank,
            rows,
            dy,
            &h,
            db_accum,
            true,
            false,
            s,
            1.0,
        )?;
        // dH = s * dy @ B
        let mut dh = vec![0.0f32; rows * self.rank];
        sgemm(
            rows,
            self.rank,
            self.out_features,
            dy,
            &self.b,
            &mut dh,
            false,
            false,
            s,
            0.0,
        )?;
        // dA += dH^T @ x
        sgemm(
            self.rank,
            self.in_features,
            rows,
            &dh,
            x,
            da_accum,
            true,
            false,
            1.0,
            1.0,
        )?;
        // dx += dH @ A
        sgemm(
            rows,
            self.in_features,
            self.rank,
            &dh,
            &self.a,
            dx_out,
            false,
            false,
            1.0,
            1.0,
        )
    }
}

/// Per-transformer-layer LoRA adapter collection covering attention and MLP projections (*≧ω≦*).
#[derive(Clone, Debug, Default)]
pub struct LayerLoRAAdapters {
    pub q_proj: Option<LoRAAdapterMatrix>,
    pub k_proj: Option<LoRAAdapterMatrix>,
    pub v_proj: Option<LoRAAdapterMatrix>,
    pub o_proj: Option<LoRAAdapterMatrix>,
    pub gate_proj: Option<LoRAAdapterMatrix>,
    pub up_proj: Option<LoRAAdapterMatrix>,
    pub down_proj: Option<LoRAAdapterMatrix>,
}

impl LayerLoRAAdapters {
    fn named_slots(&self) -> [(&'static str, Option<&LoRAAdapterMatrix>); 7] {
        [
            ("self_attn.q_proj", self.q_proj.as_ref()),
            ("self_attn.k_proj", self.k_proj.as_ref()),
            ("self_attn.v_proj", self.v_proj.as_ref()),
            ("self_attn.o_proj", self.o_proj.as_ref()),
            ("mlp.gate_proj", self.gate_proj.as_ref()),
            ("mlp.up_proj", self.up_proj.as_ref()),
            ("mlp.down_proj", self.down_proj.as_ref()),
        ]
    }

    fn named_slots_mut(&mut self) -> [(&'static str, &mut Option<LoRAAdapterMatrix>); 7] {
        [
            ("self_attn.q_proj", &mut self.q_proj),
            ("self_attn.k_proj", &mut self.k_proj),
            ("self_attn.v_proj", &mut self.v_proj),
            ("self_attn.o_proj", &mut self.o_proj),
            ("mlp.gate_proj", &mut self.gate_proj),
            ("mlp.up_proj", &mut self.up_proj),
            ("mlp.down_proj", &mut self.down_proj),
        ]
    }
}

const VALID_TARGET_MODULES: [&str; 7] = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
];

/// Full-model QLoRA adapter collection across transformer decoder layers with canonical
/// `DIT\x01` (`TAG_NN_STATE_DICT = 102`) persistence (＾▽＾).
#[derive(Clone, Debug)]
pub struct CausalLMLoRA {
    pub rank: usize,
    pub alpha: f32,
    pub target_modules: Vec<String>,
    pub layers: Vec<LayerLoRAAdapters>,
}

impl CausalLMLoRA {
    /// Creates a `CausalLMLoRA` adapter set for `num_layers` transformer blocks.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        num_layers: usize,
        d_model: usize,
        q_dim: usize,
        kv_dim: usize,
        ffn_hidden_dim: usize,
        rank: usize,
        alpha: f32,
        target_modules: &[String],
        seed: u64,
    ) -> OchreResult<Self> {
        if rank == 0 {
            return Err(OchreError::InvalidParameter(
                "CausalLMLoRA rank must be > 0 ( >_< )".to_string(),
            ));
        }
        if !alpha.is_finite() || alpha <= 0.0 {
            return Err(OchreError::InvalidParameter(format!(
                "CausalLMLoRA alpha={alpha} must be finite and > 0 ( >_< )"
            )));
        }
        if target_modules.is_empty() {
            return Err(OchreError::InvalidParameter(
                "CausalLMLoRA target_modules cannot be empty ( >_< )".to_string(),
            ));
        }

        let mut canonical_targets = Vec::new();
        for name in target_modules {
            if !VALID_TARGET_MODULES.contains(&name.as_str()) {
                return Err(OchreError::InvalidParameter(format!(
                    "Unknown LoRA target module '{name}'; expected one of {VALID_TARGET_MODULES:?} ( >_< )"
                )));
            }
            if !canonical_targets.contains(name) {
                canonical_targets.push(name.clone());
            }
        }

        let has = |m: &str| canonical_targets.iter().any(|t| t == m);
        let mut layers = Vec::with_capacity(num_layers);
        for l in 0..num_layers {
            let base_seed = seed.wrapping_add((l as u64).wrapping_mul(100));
            let maybe = |enabled: bool,
                         inf: usize,
                         outf: usize,
                         slot: u64|
             -> OchreResult<Option<LoRAAdapterMatrix>> {
                if enabled {
                    Ok(Some(LoRAAdapterMatrix::new(
                        inf,
                        outf,
                        rank,
                        alpha,
                        base_seed.wrapping_add(slot),
                    )?))
                } else {
                    Ok(None)
                }
            };
            layers.push(LayerLoRAAdapters {
                q_proj: maybe(has("q_proj"), d_model, q_dim, 1)?,
                k_proj: maybe(has("k_proj"), d_model, kv_dim, 2)?,
                v_proj: maybe(has("v_proj"), d_model, kv_dim, 3)?,
                o_proj: maybe(has("o_proj"), q_dim, d_model, 4)?,
                gate_proj: maybe(has("gate_proj"), d_model, ffn_hidden_dim, 5)?,
                up_proj: maybe(has("up_proj"), d_model, ffn_hidden_dim, 6)?,
                down_proj: maybe(has("down_proj"), ffn_hidden_dim, d_model, 7)?,
            });
        }

        Ok(Self {
            rank,
            alpha,
            target_modules: canonical_targets,
            layers,
        })
    }

    /// Exports all active adapters into a `LoRAAdapterState` (`TAG_NN_STATE_DICT = 102`)
    /// using canonical deterministic keys `"layers.{i}.self_attn.{...}"` and `"layers.{i}.mlp.{...}"`.
    pub fn to_adapter_state(&self) -> OchreResult<LoRAAdapterState> {
        let mut state = LoRAAdapterState::new();
        for (i, layer) in self.layers.iter().enumerate() {
            for (subpath, opt) in layer.named_slots() {
                let Some(adapter) = opt else {
                    continue;
                };
                let lora_a = Tensor::new(
                    adapter.a.clone(),
                    vec![adapter.rank, adapter.in_features],
                    DType::F32,
                    DeviceType::Cpu,
                    false,
                )?;
                let lora_b = Tensor::new(
                    adapter.b.clone(),
                    vec![adapter.out_features, adapter.rank],
                    DType::F32,
                    DeviceType::Cpu,
                    false,
                )?;
                state.adapters.push(LoRAAdapterEntry {
                    name: format!("layers.{i}.{subpath}"),
                    rank: adapter.rank,
                    alpha: adapter.alpha,
                    lora_a,
                    lora_b,
                });
            }
        }
        Ok(state)
    }

    /// Loads adapter weights from `state` into `self`, strictly validating adapter keys,
    /// `rank`, `alpha`, and `(in_features, out_features)` shapes before mutating any weights.
    pub fn load_from_adapter_state(&mut self, state: &LoRAAdapterState) -> OchreResult<()> {
        let active_count: usize = self
            .layers
            .iter()
            .flat_map(|l| l.named_slots().into_iter().filter_map(|(_, o)| o))
            .count();
        if state.adapters.len() != active_count {
            return Err(OchreError::InvalidParameter(format!(
                "LoRAAdapterState adapter count ({}) does not match model active adapters ({active_count}) ( >_< )",
                state.adapters.len()
            )));
        }

        // Validate all entries before mutating `self`.
        for (i, layer) in self.layers.iter().enumerate() {
            for (subpath, opt) in layer.named_slots() {
                let Some(adapter) = opt else {
                    continue;
                };
                let key = format!("layers.{i}.{subpath}");
                let entry = state.get(&key).ok_or_else(|| {
                    OchreError::InvalidParameter(format!(
                        "Missing LoRA adapter '{key}' in LoRAAdapterState ( >_< )"
                    ))
                })?;
                if entry.rank != adapter.rank || entry.rank != self.rank {
                    return Err(OchreError::InvalidParameter(format!(
                        "Adapter '{key}' rank {} != expected {} ( >_< )",
                        entry.rank, adapter.rank
                    )));
                }
                if (entry.alpha - adapter.alpha).abs() > 1e-6
                    || (entry.alpha - self.alpha).abs() > 1e-6
                {
                    return Err(OchreError::InvalidParameter(format!(
                        "Adapter '{key}' alpha {} != expected {} ( >_< )",
                        entry.alpha, adapter.alpha
                    )));
                }
                let expected_a = [adapter.rank, adapter.in_features];
                let expected_b = [adapter.out_features, adapter.rank];
                if entry.lora_a.shape != expected_a || entry.lora_b.shape != expected_b {
                    return Err(OchreError::InvalidParameter(format!(
                        "Adapter '{key}' shapes ({:?}, {:?}) != expected ({expected_a:?}, {expected_b:?}) ( >_< )",
                        entry.lora_a.shape, entry.lora_b.shape
                    )));
                }
                if entry.lora_a.data.len() != adapter.a.len()
                    || entry.lora_b.data.len() != adapter.b.len()
                {
                    return Err(OchreError::CorruptedDitFile);
                }
            }
        }

        for (i, layer) in self.layers.iter_mut().enumerate() {
            for (subpath, opt) in layer.named_slots_mut() {
                let Some(adapter) = opt.as_mut() else {
                    continue;
                };
                let key = format!("layers.{i}.{subpath}");
                if let Some(entry) = state.get(&key) {
                    adapter.a.copy_from_slice(&entry.lora_a.data);
                    adapter.b.copy_from_slice(&entry.lora_b.data);
                }
            }
        }
        Ok(())
    }

    /// Total number of trainable scalar parameters across all active LoRA adapters.
    pub fn num_parameters(&self) -> usize {
        self.layers
            .iter()
            .flat_map(|l| l.named_slots().into_iter().filter_map(|(_, o)| o))
            .map(|m| m.num_parameters())
            .sum()
    }

    /// Returns mutable slices and 2D `[rows, cols]` shapes for all active `(A, B)` matrices
    /// in canonical layer/module order for optimizer updates (`AdamW8bit`, `Muon`, etc.).
    pub fn flat_params_mut_and_shapes(&mut self) -> (Vec<&mut [f32]>, Vec<[usize; 2]>) {
        let mut params = Vec::new();
        let mut shapes = Vec::new();
        for layer in &mut self.layers {
            for (_, opt) in layer.named_slots_mut() {
                if let Some(adapter) = opt.as_mut() {
                    let rank = adapter.rank;
                    let inf = adapter.in_features;
                    let outf = adapter.out_features;
                    params.push(adapter.a.as_mut_slice());
                    shapes.push([rank, inf]);
                    params.push(adapter.b.as_mut_slice());
                    shapes.push([outf, rank]);
                }
            }
        }
        (params, shapes)
    }

    /// Collects all active `(A, B)` parameters into a single contiguous `Vec<f32>` in canonical order.
    pub fn to_flat_params(&self) -> Vec<f32> {
        let mut out = Vec::with_capacity(self.num_parameters());
        for layer in &self.layers {
            for (_, opt) in layer.named_slots() {
                if let Some(adapter) = opt {
                    out.extend_from_slice(&adapter.a);
                    out.extend_from_slice(&adapter.b);
                }
            }
        }
        out
    }

    /// Copies a contiguous flat parameter buffer back into all active `(A, B)` matrices in canonical order.
    pub fn apply_flat_params(&mut self, flat: &[f32]) -> OchreResult<()> {
        let expected = self.num_parameters();
        if flat.len() != expected {
            return Err(OchreError::DimensionMismatch {
                expected_rows: 1,
                expected_cols: expected,
                actual_rows: 1,
                actual_cols: flat.len(),
            });
        }
        let mut offset = 0usize;
        for layer in &mut self.layers {
            for (_, opt) in layer.named_slots_mut() {
                if let Some(adapter) = opt.as_mut() {
                    let a_len = adapter.a.len();
                    adapter.a.copy_from_slice(&flat[offset..offset + a_len]);
                    offset += a_len;
                    let b_len = adapter.b.len();
                    adapter.b.copy_from_slice(&flat[offset..offset + b_len]);
                    offset += b_len;
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nn::autograd::{AutogradTape, with_no_grad};

    #[test]
    fn test_lora_merge_unmerge_parity_and_roundtrip() {
        let base = Linear::new(6, 4, true, DType::F32, DeviceType::Cpu, 17).unwrap();
        let orig_w = base.weight.data.clone();
        let mut lora = LoRALinear::new(base, 2, 4.0, 99).unwrap();
        // Set non-zero lora_b so adapter contribution is significant
        lora.lora_b = Tensor::parameter(
            vec![0.2, -0.3, 0.5, 0.1, -0.4, 0.6, 0.25, -0.15],
            vec![4, 2],
            DType::F32,
            DeviceType::Cpu,
        )
        .unwrap();

        let x = Tensor::randn(vec![3, 6], DType::F32, DeviceType::Cpu, 55);
        let unmerged_y = with_no_grad(|| lora.forward(&x).unwrap());

        lora.merge_weights().unwrap();
        assert!(lora.merged);
        let merged_y = with_no_grad(|| lora.forward(&x).unwrap());

        let max_err = unmerged_y
            .data
            .iter()
            .zip(merged_y.data.iter())
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_err < 1e-5,
            "LoRALinear merge_weights parity max_err={max_err}"
        );

        lora.unmerge_weights().unwrap();
        assert!(!lora.merged);
        let roundtrip_w_err = orig_w
            .iter()
            .zip(lora.base.weight.data.iter())
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            roundtrip_w_err < 1e-5,
            "LoRALinear unmerge_weights weight roundtrip max_err={roundtrip_w_err}"
        );

        let unmerged_y2 = with_no_grad(|| lora.forward(&x).unwrap());
        let roundtrip_y_err = unmerged_y
            .data
            .iter()
            .zip(unmerged_y2.data.iter())
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(roundtrip_y_err < 1e-5);
    }

    #[test]
    fn test_lora_finite_diff_grad_check_and_frozen_base() {
        AutogradTape::clear();
        let base = Linear::new(4, 3, true, DType::F32, DeviceType::Cpu, 101).unwrap();
        let mut lora = LoRALinear::new(base, 2, 3.0, 202).unwrap();
        lora.lora_b = Tensor::parameter(
            vec![0.1, -0.2, 0.3, -0.4, 0.5, -0.1],
            vec![3, 2],
            DType::F32,
            DeviceType::Cpu,
        )
        .unwrap();

        assert!(!lora.base.weight.requires_grad);
        assert!(!lora.base.bias.as_ref().unwrap().requires_grad);
        assert!(lora.lora_a.requires_grad);
        assert!(lora.lora_b.requires_grad);

        let x = Tensor::parameter(
            vec![0.5, -0.3, 0.8, 0.2, -0.6, 0.4, 0.1, -0.9],
            vec![2, 4],
            DType::F32,
            DeviceType::Cpu,
        )
        .unwrap();
        let w = Tensor::new(
            vec![0.7, -0.2, 0.5, -0.4, 0.9, 0.3],
            vec![2, 3],
            DType::F32,
            DeviceType::Cpu,
            false,
        )
        .unwrap();

        let y = lora.forward(&x).unwrap();
        let grads = y.mul(&w).unwrap().sum(None).unwrap().backward().unwrap();
        let dx = grads.get(x.node_id.unwrap()).unwrap();
        let da = grads.get(lora.lora_a.node_id.unwrap()).unwrap();
        let db = grads.get(lora.lora_b.node_id.unwrap()).unwrap();

        let eps = 1e-3f32;
        for i in 0..x.numel() {
            let mut xp = x.data.clone();
            let mut xm = x.data.clone();
            xp[i] += eps;
            xm[i] -= eps;
            let num = with_no_grad(|| {
                let tp = Tensor::new(xp, vec![2, 4], DType::F32, DeviceType::Cpu, false).unwrap();
                let tm = Tensor::new(xm, vec![2, 4], DType::F32, DeviceType::Cpu, false).unwrap();
                let lp = lora
                    .forward(&tp)
                    .unwrap()
                    .mul(&w)
                    .unwrap()
                    .sum(None)
                    .unwrap();
                let lm = lora
                    .forward(&tm)
                    .unwrap()
                    .mul(&w)
                    .unwrap()
                    .sum(None)
                    .unwrap();
                (lp.data[0] - lm.data[0]) / (2.0 * eps)
            });
            assert!((dx[i] - num).abs() < 5e-3, "LoRA dx[{i}]");
        }

        for i in 0..lora.lora_a.numel() {
            let mut ap = lora.lora_a.data.clone();
            let mut am = lora.lora_a.data.clone();
            ap[i] += eps;
            am[i] -= eps;
            let num = with_no_grad(|| {
                let mut lp_layer = lora.clone();
                lp_layer.lora_a.data = ap;
                let mut lm_layer = lora.clone();
                lm_layer.lora_a.data = am;
                let lp = lp_layer
                    .forward(&x)
                    .unwrap()
                    .mul(&w)
                    .unwrap()
                    .sum(None)
                    .unwrap();
                let lm = lm_layer
                    .forward(&x)
                    .unwrap()
                    .mul(&w)
                    .unwrap()
                    .sum(None)
                    .unwrap();
                (lp.data[0] - lm.data[0]) / (2.0 * eps)
            });
            assert!((da[i] - num).abs() < 5e-3, "LoRA dA[{i}]");
        }

        for i in 0..lora.lora_b.numel() {
            let mut bp = lora.lora_b.data.clone();
            let mut bm = lora.lora_b.data.clone();
            bp[i] += eps;
            bm[i] -= eps;
            let num = with_no_grad(|| {
                let mut lp_layer = lora.clone();
                lp_layer.lora_b.data = bp;
                let mut lm_layer = lora.clone();
                lm_layer.lora_b.data = bm;
                let lp = lp_layer
                    .forward(&x)
                    .unwrap()
                    .mul(&w)
                    .unwrap()
                    .sum(None)
                    .unwrap();
                let lm = lm_layer
                    .forward(&x)
                    .unwrap()
                    .mul(&w)
                    .unwrap()
                    .sum(None)
                    .unwrap();
                (lp.data[0] - lm.data[0]) / (2.0 * eps)
            });
            assert!((db[i] - num).abs() < 5e-3, "LoRA dB[{i}]");
        }
    }

    #[test]
    fn test_lora_adapter_state_dit_roundtrip() {
        let base1 = Linear::new(4, 4, false, DType::F32, DeviceType::Cpu, 1).unwrap();
        let base2 = Linear::new(4, 2, true, DType::F32, DeviceType::Cpu, 2).unwrap();
        let mut l1 = LoRALinear::new(base1.clone(), 2, 8.0, 10).unwrap();
        l1.lora_b.data.fill(0.25);
        let mut l2 = LoRALinear::new(base2.clone(), 1, 2.0, 20).unwrap();
        l2.lora_b.data.fill(-0.5);

        let state =
            LoRAAdapterState::from_named_layers(&[("q_proj", &l1), ("v_proj", &l2)]).unwrap();
        let bytes = state.to_dit_bytes();
        assert_eq!(&bytes[0..4], b"DIT\x01");
        assert_eq!(bytes[4], TAG_NN_STATE_DICT);

        let loaded = LoRAAdapterState::from_dit_bytes(&bytes, DeviceType::Cpu).unwrap();
        assert_eq!(loaded.adapters.len(), 2);

        let mut target1 = LoRALinear::new(base1, 2, 1.0, 999).unwrap();
        loaded.apply_to("q_proj", &mut target1).unwrap();
        assert_eq!(target1.rank, 2);
        assert!((target1.alpha - 8.0).abs() < 1e-6);
        assert_eq!(target1.lora_a.data, l1.lora_a.data);
        assert_eq!(target1.lora_b.data, l1.lora_b.data);

        assert!(LoRAAdapterState::from_dit_bytes(b"NOPE!", DeviceType::Cpu).is_err());
    }

    #[test]
    fn test_raw_lora_adapter_matrix_forward_and_backward_parity() {
        AutogradTape::clear();
        let rows = 3usize;
        let in_f = 5usize;
        let out_f = 4usize;
        let rank = 2usize;
        let alpha = 4.0f32;

        let mut base = Linear::new(in_f, out_f, false, DType::F32, DeviceType::Cpu, 11).unwrap();
        base.weight.data.fill(0.0);
        let mut lora_t = LoRALinear::new(base, rank, alpha, 77).unwrap();
        lora_t.lora_b = Tensor::parameter(
            vec![0.15, -0.25, 0.3, -0.1, 0.2, 0.4, -0.35, 0.05],
            vec![out_f, rank],
            DType::F32,
            DeviceType::Cpu,
        )
        .unwrap();

        let mut raw = LoRAAdapterMatrix::new(in_f, out_f, rank, alpha, 77).unwrap();
        raw.a.copy_from_slice(&lora_t.lora_a.data);
        raw.b.copy_from_slice(&lora_t.lora_b.data);

        let x_vec: Vec<f32> = (0..rows * in_f).map(|i| (i as f32 - 7.0) * 0.1).collect();
        let dy_vec: Vec<f32> = (0..rows * out_f).map(|i| (i as f32 - 5.0) * 0.12).collect();

        let x_t = Tensor::parameter(x_vec.clone(), vec![rows, in_f], DType::F32, DeviceType::Cpu)
            .unwrap();
        let dy_t = Tensor::new(
            dy_vec.clone(),
            vec![rows, out_f],
            DType::F32,
            DeviceType::Cpu,
            false,
        )
        .unwrap();
        let y_t = with_no_grad(|| lora_t.forward(&x_t).unwrap());

        let mut out_raw = vec![1.25f32; rows * out_f];
        raw.forward_add(&x_vec, rows, &mut out_raw).unwrap();
        for (a, b) in out_raw.iter().zip(y_t.data.iter()) {
            assert!(((a - 1.25) - b).abs() < 1e-5, "forward_add parity mismatch");
        }

        let y_grad_graph = lora_t.forward(&x_t).unwrap();
        let grads = y_grad_graph
            .mul(&dy_t)
            .unwrap()
            .sum(None)
            .unwrap()
            .backward()
            .unwrap();
        let dx_ref = grads.get(x_t.node_id.unwrap()).unwrap();
        let da_ref = grads.get(lora_t.lora_a.node_id.unwrap()).unwrap();
        let db_ref = grads.get(lora_t.lora_b.node_id.unwrap()).unwrap();

        let mut dx_raw = vec![0.5f32; rows * in_f];
        let mut da_raw = vec![-0.25f32; rank * in_f];
        let mut db_raw = vec![0.75f32; out_f * rank];
        raw.backward_accum(&x_vec, &dy_vec, rows, &mut dx_raw, &mut da_raw, &mut db_raw)
            .unwrap();

        for (got, ref_v) in dx_raw.iter().zip(dx_ref.iter()) {
            assert!(((got - 0.5) - ref_v).abs() < 1e-5, "dx mismatch");
        }
        for (got, ref_v) in da_raw.iter().zip(da_ref.iter()) {
            assert!(((got + 0.25) - ref_v).abs() < 1e-5, "da mismatch");
        }
        for (got, ref_v) in db_raw.iter().zip(db_ref.iter()) {
            assert!(((got - 0.75) - ref_v).abs() < 1e-5, "db mismatch");
        }
    }

    #[test]
    fn test_causal_lm_lora_tag102_roundtrip_and_strict_validation() {
        let targets = vec![
            "q_proj".to_string(),
            "v_proj".to_string(),
            "gate_proj".to_string(),
        ];
        let mut lora = CausalLMLoRA::new(2, 16, 16, 8, 32, 4, 8.0, &targets, 123).unwrap();
        // q_proj: 4*16 + 16*4 = 128; v_proj: 4*16 + 8*4 = 96; gate_proj: 4*16 + 32*4 = 192 -> 416/layer -> 832 total.
        assert_eq!(lora.num_parameters(), 832);

        // Mutate flat params and verify apply_flat_params roundtrip.
        let mut flat = lora.to_flat_params();
        assert_eq!(flat.len(), 832);
        flat[0] = 3.25;
        flat[831] = -2.5;
        lora.apply_flat_params(&flat).unwrap();
        assert!((lora.layers[0].q_proj.as_ref().unwrap().a[0] - 3.25).abs() < 1e-6);
        assert!((lora.layers[1].gate_proj.as_ref().unwrap().b.last().unwrap() + 2.5).abs() < 1e-6);

        let (mut mut_slices, shapes) = lora.flat_params_mut_and_shapes();
        assert_eq!(mut_slices.len(), 12);
        assert_eq!(shapes[0], [4, 16]);
        assert_eq!(shapes[1], [16, 4]);
        mut_slices[1][0] = 0.75;

        let state = lora.to_adapter_state().unwrap();
        let keys: Vec<&str> = state.adapters.iter().map(|a| a.name.as_str()).collect();
        assert_eq!(
            keys,
            vec![
                "layers.0.self_attn.q_proj",
                "layers.0.self_attn.v_proj",
                "layers.0.mlp.gate_proj",
                "layers.1.self_attn.q_proj",
                "layers.1.self_attn.v_proj",
                "layers.1.mlp.gate_proj",
            ]
        );

        let bytes = state.to_dit_bytes();
        let loaded_state = LoRAAdapterState::from_dit_bytes(&bytes, DeviceType::Cpu).unwrap();

        let mut dst = CausalLMLoRA::new(2, 16, 16, 8, 32, 4, 8.0, &targets, 999).unwrap();
        dst.load_from_adapter_state(&loaded_state).unwrap();
        assert_eq!(dst.to_flat_params(), lora.to_flat_params());

        // Strict validation: rank mismatch leaves `dst` unchanged.
        let before = dst.to_flat_params();
        let mut bad_rank = loaded_state.clone();
        bad_rank.adapters[0].rank = 8;
        assert!(dst.load_from_adapter_state(&bad_rank).is_err());
        assert_eq!(dst.to_flat_params(), before);

        // Alpha mismatch.
        let mut bad_alpha = loaded_state.clone();
        bad_alpha.adapters[0].alpha = 16.0;
        assert!(dst.load_from_adapter_state(&bad_alpha).is_err());

        // Shape mismatch.
        let mut bad_shape = loaded_state.clone();
        bad_shape.adapters[0].lora_a.shape = vec![4, 8];
        assert!(dst.load_from_adapter_state(&bad_shape).is_err());

        // Missing/extra adapter mismatch.
        let mut bad_count = loaded_state;
        bad_count.adapters.pop();
        assert!(dst.load_from_adapter_state(&bad_count).is_err());
    }
}
