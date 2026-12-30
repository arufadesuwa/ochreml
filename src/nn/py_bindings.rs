// OchreML PyO3 Bindings for Deep Learning Engine (_ochreml.nn) (*≧ω≦*)
// Exposes Tensor, Autograd, MLP/CNN/RNN/Norm/Attention/Transformer/CausalLM/LoRA, Optimizers & Sequential.

use crate::device::{DeviceType, parse_device};
use crate::dit_io::validate_dit_path;
use crate::error::{OchreError, OchreResult};
use crate::nn::attention::{
    KVCache, KVCacheDType, MultiHeadAttention, PositionalEncoding, RoPE, ScaledDotProductAttention,
};
use crate::nn::autograd::{AutogradTape, GradStore, is_grad_enabled, no_grad_enter, no_grad_exit};
use crate::nn::cnn::{
    AvgPool2d, BatchNorm2d, Conv2d, DepthwiseConv2d, Flatten, GlobalAvgPool2d, MaxPool2d,
    ResidualBlock,
};
use crate::nn::dataset::{TokenBinDType, TokenDataset};
use crate::nn::dtype::DType;
use crate::nn::gguf::{GgufFile, load_causal_lm_from_gguf};
use crate::nn::layers::{
    Dropout, Embedding, EmbeddingBag, EmbeddingBagMode, GroupedEmbeddingBag, Linear, RoutedLinear,
};
use crate::nn::lora::{LoRAAdapterState, LoRALinear};
use crate::nn::losses::{CrossEntropyLoss, MSELoss, Reduction};
use crate::nn::norm::{LayerNorm, RMSNorm};
use crate::nn::optim::{
    Adam, AdamW, AdamW8bit, CosineAnnealingLR, Muon, SGD, StepLR, WarmupCosineLR,
    clip_grad_store_norm_,
};
use crate::nn::qlora_train::{LoRAOptimizerKind, LoRATrainOptions};
use crate::nn::quant::QuantType;
use crate::nn::rnn::{GRU, LSTM, RNN, RnnNonlinearity};
use crate::nn::safetensors::load_causal_lm_from_safetensors;
use crate::nn::sequential::{LossKind, LrSchedule, OptimKind, Sequential, SequentialLayer};
use crate::nn::tensor::Tensor;
use crate::nn::tokenizer::{BpeTokenizer, StreamDecoder};
use crate::nn::transformer::{
    CausalLM, CausalLMConfig, DecodeSession, FeedForward, SwiGLU, TrainStepsOptions,
    TransformerDecoder, TransformerDecoderLayer, TransformerEncoder, TransformerEncoderLayer,
};
use pyo3::buffer::PyBuffer;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyAny, PyBytes, PyDict, PyList, PyTuple};
use std::cell::RefCell;
use std::fs;
use std::path::Path;
use std::sync::{Arc, RwLock};

thread_local! {
    static THREAD_GRADS: RefCell<GradStore> = RefCell::new(GradStore::new());
}

fn accumulate_thread_grads(store: &GradStore) -> OchreResult<()> {
    THREAD_GRADS.with(|cell| {
        let mut dst = cell.borrow_mut();
        for (id, g) in store.iter() {
            dst.accumulate(id, g)?;
        }
        Ok(())
    })
}

fn parse_dtype(s: &str) -> OchreResult<DType> {
    match s.trim().to_ascii_lowercase().as_str() {
        "f32" | "float32" | "fp32" => Ok(DType::F32),
        "bf16" | "bfloat16" => Ok(DType::BF16),
        "f16" | "float16" | "fp16" => Ok(DType::F16),
        other => Err(OchreError::InvalidParameter(format!(
            "Unsupported dtype '{other}'. Expected 'f32', 'bf16', or 'f16' ( >_< )"
        ))),
    }
}

fn dtype_str(dtype: DType) -> &'static str {
    match dtype {
        DType::F32 => "f32",
        DType::BF16 => "bf16",
        DType::F16 => "f16",
    }
}

fn parse_kv_dtype(s: &str) -> OchreResult<KVCacheDType> {
    match s.trim().to_ascii_lowercase().as_str() {
        "f32" | "float32" | "fp32" => Ok(KVCacheDType::F32),
        "f16" | "float16" | "fp16" => Ok(KVCacheDType::F16),
        "q8_0" => Ok(KVCacheDType::Q8_0),
        other => Err(OchreError::InvalidParameter(format!(
            "Unsupported kv_dtype '{other}'. Expected 'f32', 'f16', or 'q8_0' ( >_< )"
        ))),
    }
}

fn kv_dtype_str(dt: KVCacheDType) -> &'static str {
    match dt {
        KVCacheDType::F32 => "f32",
        KVCacheDType::F16 => "f16",
        KVCacheDType::Q8_0 => "q8_0",
    }
}

fn parse_reduction(s: &str) -> OchreResult<Reduction> {
    match s.trim().to_ascii_lowercase().as_str() {
        "mean" => Ok(Reduction::Mean),
        "sum" => Ok(Reduction::Sum),
        "none" => Ok(Reduction::None),
        other => Err(OchreError::InvalidParameter(format!(
            "Unsupported reduction '{other}'. Expected 'mean', 'sum', or 'none' ( >_< )"
        ))),
    }
}

fn parse_optim_kind(s: &str) -> OchreResult<OptimKind> {
    match s.trim().to_ascii_lowercase().as_str() {
        "sgd" => Ok(OptimKind::SGD),
        "adam" => Ok(OptimKind::Adam),
        "adamw" => Ok(OptimKind::AdamW),
        other => Err(OchreError::InvalidParameter(format!(
            "Unsupported optimizer '{other}'. Expected 'sgd', 'adam', or 'adamw' ( >_< )"
        ))),
    }
}

fn parse_loss_kind(s: &str) -> OchreResult<LossKind> {
    match s.trim().to_ascii_lowercase().as_str() {
        "cross_entropy" | "crossentropy" | "ce" => Ok(LossKind::CrossEntropy),
        "mse" | "mse_loss" => Ok(LossKind::MSE),
        "bce_with_logits" | "bce" | "soft_bce" => Ok(LossKind::BCEWithLogits),
        other => Err(OchreError::InvalidParameter(format!(
            "Unsupported loss '{other}'. Expected 'cross_entropy', 'mse', or 'bce_with_logits' ( >_< )"
        ))),
    }
}

fn parse_lr_schedule(s: &str, min_lr: f32) -> OchreResult<LrSchedule> {
    match s.trim().to_ascii_lowercase().as_str() {
        "none" | "constant" | "" => Ok(LrSchedule::None),
        "cosine" | "cosine_annealing" => Ok(LrSchedule::Cosine { min_lr }),
        other => Err(OchreError::InvalidParameter(format!(
            "Unsupported lr_schedule '{other}'. Expected 'none' or 'cosine' ( >_< )"
        ))),
    }
}

fn parse_nonlinearity(s: &str) -> OchreResult<RnnNonlinearity> {
    match s.trim().to_ascii_lowercase().as_str() {
        "tanh" => Ok(RnnNonlinearity::Tanh),
        "relu" => Ok(RnnNonlinearity::Relu),
        other => Err(OchreError::InvalidParameter(format!(
            "Unsupported RNN nonlinearity '{other}'. Expected 'tanh' or 'relu' ( >_< )"
        ))),
    }
}

fn parse_token_bin_dtype(s: &str) -> OchreResult<TokenBinDType> {
    match s.trim().to_ascii_lowercase().as_str() {
        "u16" | "uint16" => Ok(TokenBinDType::U16),
        "u32" | "uint32" => Ok(TokenBinDType::U32),
        other => Err(OchreError::InvalidParameter(format!(
            "Unsupported binary token dtype '{other}'. Expected 'u16' or 'u32' ( >_< )"
        ))),
    }
}

fn parse_lora_optimizer(s: &str) -> OchreResult<LoRAOptimizerKind> {
    match s.trim().to_ascii_lowercase().as_str() {
        "adamw8bit" | "adamw_8bit" | "8bit" => Ok(LoRAOptimizerKind::AdamW8bit),
        "adamw" => Ok(LoRAOptimizerKind::AdamW),
        "muon" => Ok(LoRAOptimizerKind::Muon),
        other => Err(OchreError::InvalidParameter(format!(
            "Unsupported LoRA optimizer '{other}'. Expected 'adamw8bit', 'adamw', or 'muon' ( >_< )"
        ))),
    }
}

fn f32_slice_to_pybytes<'py>(py: Python<'py>, data: &[f32]) -> PyResult<Bound<'py, PyBytes>> {
    let n_bytes = std::mem::size_of_val(data);
    PyBytes::new_with(py, n_bytes, |buf| {
        let (chunks, _) = buf.as_chunks_mut::<4>();
        for (dst, &val) in chunks.iter_mut().zip(data.iter()) {
            *dst = val.to_le_bytes();
        }
        Ok(())
    })
}

fn ingest_f32_data(
    py: Python<'_>,
    obj: &Bound<'_, PyAny>,
    explicit_shape: Option<Vec<usize>>,
) -> PyResult<(Vec<f32>, Vec<usize>)> {
    if let Ok(buf) = PyBuffer::<f32>::get(obj) {
        let shape = explicit_shape.unwrap_or_else(|| buf.shape().to_vec());
        let data = buf.to_vec(py).map_err(|e| {
            PyValueError::new_err(format!("Failed to read float32 buffer: {e} ( >_< )"))
        })?;
        return Ok((data, shape));
    }
    if let Ok(buf) = PyBuffer::<f64>::get(obj) {
        let shape = explicit_shape.unwrap_or_else(|| buf.shape().to_vec());
        let raw = buf.to_vec(py).map_err(|e| {
            PyValueError::new_err(format!("Failed to read float64 buffer: {e} ( >_< )"))
        })?;
        let data: Vec<f32> = raw.into_iter().map(|v| v as f32).collect();
        return Ok((data, shape));
    }
    if let Ok(buf) = PyBuffer::<i64>::get(obj) {
        let shape = explicit_shape.unwrap_or_else(|| buf.shape().to_vec());
        let raw = buf.to_vec(py).map_err(|e| {
            PyValueError::new_err(format!("Failed to read int64 buffer: {e} ( >_< )"))
        })?;
        let data: Vec<f32> = raw.into_iter().map(|v| v as f32).collect();
        return Ok((data, shape));
    }
    if let Ok(buf) = PyBuffer::<i32>::get(obj) {
        let shape = explicit_shape.unwrap_or_else(|| buf.shape().to_vec());
        let raw = buf.to_vec(py).map_err(|e| {
            PyValueError::new_err(format!("Failed to read int32 buffer: {e} ( >_< )"))
        })?;
        let data: Vec<f32> = raw.into_iter().map(|v| v as f32).collect();
        return Ok((data, shape));
    }
    if let Ok(buf) = PyBuffer::<u8>::get(obj) {
        let shape = explicit_shape.unwrap_or_else(|| buf.shape().to_vec());
        let raw = buf.to_vec(py).map_err(|e| {
            PyValueError::new_err(format!("Failed to read uint8 buffer: {e} ( >_< )"))
        })?;
        let data: Vec<f32> = raw.into_iter().map(f32::from).collect();
        return Ok((data, shape));
    }
    if let Ok(buf) = pyo3::buffer::PyUntypedBuffer::get(obj)
        && buf.format().to_bytes() == b"?"
    {
        let u8_obj = obj
            .call_method1("view", ("uint8",))
            .or_else(|_| obj.call_method1("astype", ("uint8",)));
        if let Ok(u8_any) = u8_obj
            && let Ok(u8_buf) = PyBuffer::<u8>::get(&u8_any)
        {
            let shape = explicit_shape.unwrap_or_else(|| buf.shape().to_vec());
            let raw = u8_buf.to_vec(py).map_err(|e| {
                PyValueError::new_err(format!("Failed to read bool buffer: {e} ( >_< )"))
            })?;
            let data: Vec<f32> = raw
                .into_iter()
                .map(|v| if v != 0 { 1.0f32 } else { 0.0f32 })
                .collect();
            return Ok((data, shape));
        }
    }
    if let Ok(buf) = PyBuffer::<u16>::get(obj) {
        let shape = explicit_shape.unwrap_or_else(|| buf.shape().to_vec());
        let raw = buf.to_vec(py).map_err(|e| {
            PyValueError::new_err(format!("Failed to read uint16 buffer: {e} ( >_< )"))
        })?;
        let data: Vec<f32> = raw.into_iter().map(f32::from).collect();
        return Ok((data, shape));
    }
    if let Ok(buf) = PyBuffer::<i16>::get(obj) {
        let shape = explicit_shape.unwrap_or_else(|| buf.shape().to_vec());
        let raw = buf.to_vec(py).map_err(|e| {
            PyValueError::new_err(format!("Failed to read int16 buffer: {e} ( >_< )"))
        })?;
        let data: Vec<f32> = raw.into_iter().map(f32::from).collect();
        return Ok((data, shape));
    }
    if let Ok(buf) = PyBuffer::<u32>::get(obj) {
        let shape = explicit_shape.unwrap_or_else(|| buf.shape().to_vec());
        let raw = buf.to_vec(py).map_err(|e| {
            PyValueError::new_err(format!("Failed to read uint32 buffer: {e} ( >_< )"))
        })?;
        let data: Vec<f32> = raw.into_iter().map(|v| v as f32).collect();
        return Ok((data, shape));
    }
    if let Ok(buf) = PyBuffer::<u64>::get(obj) {
        let shape = explicit_shape.unwrap_or_else(|| buf.shape().to_vec());
        let raw = buf.to_vec(py).map_err(|e| {
            PyValueError::new_err(format!("Failed to read uint64 buffer: {e} ( >_< )"))
        })?;
        let data: Vec<f32> = raw.into_iter().map(|v| v as f32).collect();
        return Ok((data, shape));
    }

    if let Ok(scalar) = obj.extract::<f32>() {
        let shape = explicit_shape.unwrap_or_else(|| vec![1]);
        return Ok((vec![scalar], shape));
    }

    let mut data = Vec::new();
    let inferred = flatten_py_sequence(obj, &mut data)?;
    let shape = explicit_shape.unwrap_or(inferred);
    Ok((data, shape))
}

fn flatten_py_sequence(obj: &Bound<'_, PyAny>, out: &mut Vec<f32>) -> PyResult<Vec<usize>> {
    if let Ok(v) = obj.extract::<f32>() {
        out.push(v);
        return Ok(Vec::new());
    }
    if let Ok(seq) = obj.cast::<PyList>() {
        let len = seq.len();
        if len == 0 {
            return Err(PyValueError::new_err(
                "Cannot create Tensor from empty list ( >_< )",
            ));
        }
        let mut sub_shape: Option<Vec<usize>> = None;
        for item in seq.iter() {
            let s = flatten_py_sequence(&item, out)?;
            match &sub_shape {
                None => sub_shape = Some(s),
                Some(prev) if prev != &s => {
                    return Err(PyValueError::new_err(
                        "Ragged nested sequences cannot form a Tensor ( >_< )",
                    ));
                }
                _ => {}
            }
        }
        let mut shape = vec![len];
        if let Some(sub) = sub_shape {
            shape.extend(sub);
        }
        return Ok(shape);
    }
    if let Ok(seq) = obj.cast::<PyTuple>() {
        let len = seq.len();
        if len == 0 {
            return Err(PyValueError::new_err(
                "Cannot create Tensor from empty tuple ( >_< )",
            ));
        }
        let mut sub_shape: Option<Vec<usize>> = None;
        for item in seq.iter() {
            let s = flatten_py_sequence(&item, out)?;
            match &sub_shape {
                None => sub_shape = Some(s),
                Some(prev) if prev != &s => {
                    return Err(PyValueError::new_err(
                        "Ragged nested tuples cannot form a Tensor ( >_< )",
                    ));
                }
                _ => {}
            }
        }
        let mut shape = vec![len];
        if let Some(sub) = sub_shape {
            shape.extend(sub);
        }
        return Ok(shape);
    }
    Err(PyValueError::new_err(
        "Expected buffer, nested list/tuple, or float scalar for Tensor data ( >_< )",
    ))
}

fn ingest_usize_vec(py: Python<'_>, obj: &Bound<'_, PyAny>) -> PyResult<Vec<usize>> {
    if let Ok(buf) = PyBuffer::<i64>::get(obj) {
        let raw = buf.to_vec(py)?;
        return raw
            .into_iter()
            .map(|v| {
                usize::try_from(v)
                    .map_err(|_| PyValueError::new_err("Target index cannot be negative ( >_< )"))
            })
            .collect();
    }
    if let Ok(buf) = PyBuffer::<i32>::get(obj) {
        let raw = buf.to_vec(py)?;
        return raw
            .into_iter()
            .map(|v| {
                usize::try_from(v)
                    .map_err(|_| PyValueError::new_err("Target index cannot be negative ( >_< )"))
            })
            .collect();
    }
    if let Ok(buf) = PyBuffer::<u64>::get(obj) {
        let raw = buf.to_vec(py)?;
        return Ok(raw.into_iter().map(|v| v as usize).collect());
    }
    if let Ok(buf) = PyBuffer::<u8>::get(obj) {
        let raw = buf.to_vec(py)?;
        return Ok(raw.into_iter().map(usize::from).collect());
    }
    if let Ok(buf) = PyBuffer::<u16>::get(obj) {
        let raw = buf.to_vec(py)?;
        return Ok(raw.into_iter().map(usize::from).collect());
    }
    if let Ok(buf) = PyBuffer::<u32>::get(obj) {
        let raw = buf.to_vec(py)?;
        return Ok(raw.into_iter().map(|v| v as usize).collect());
    }
    if let Ok(buf) = PyBuffer::<i16>::get(obj) {
        let raw = buf.to_vec(py)?;
        return raw
            .into_iter()
            .map(|v| {
                usize::try_from(v)
                    .map_err(|_| PyValueError::new_err("Target index cannot be negative ( >_< )"))
            })
            .collect();
    }
    if let Ok(v) = obj.extract::<Vec<usize>>() {
        return Ok(v);
    }
    if let Ok(v) = obj.extract::<Vec<Vec<usize>>>() {
        return Ok(v.into_iter().flatten().collect());
    }
    Err(PyValueError::new_err(
        "Expected integer sequence or buffer for indices/targets ( >_< )",
    ))
}

fn buffer_shape_2d_or_1d<T: pyo3::buffer::Element>(buf: &PyBuffer<T>) -> PyResult<(usize, usize)> {
    let shape = buf.shape();
    match shape.len() {
        2 => Ok((shape[0], shape[1])),
        1 => Ok((1, shape[0])),
        _ => Err(PyValueError::new_err(format!(
            "Expected 1D or 2D token IDs, got shape {:?} ( >_< )",
            shape
        ))),
    }
}

fn ingest_token_ids_with_shape(
    py: Python<'_>,
    obj: &Bound<'_, PyAny>,
    batch: Option<usize>,
    seq_len: Option<usize>,
) -> PyResult<(Vec<usize>, usize, usize)> {
    if let (Some(b), Some(s)) = (batch, seq_len) {
        return Ok((ingest_usize_vec(py, obj)?, b, s));
    }
    if batch.is_some() || seq_len.is_some() {
        return Err(PyValueError::new_err(
            "Specify both batch and seq_len, or neither ( >_< )",
        ));
    }
    if let Ok(buf) = PyBuffer::<i64>::get(obj) {
        let (b, s) = buffer_shape_2d_or_1d(&buf)?;
        let ids = buf
            .to_vec(py)?
            .into_iter()
            .map(|v| {
                usize::try_from(v)
                    .map_err(|_| PyValueError::new_err("Token ID cannot be negative ( >_< )"))
            })
            .collect::<PyResult<Vec<usize>>>()?;
        return Ok((ids, b, s));
    }
    if let Ok(buf) = PyBuffer::<i32>::get(obj) {
        let (b, s) = buffer_shape_2d_or_1d(&buf)?;
        let ids = buf
            .to_vec(py)?
            .into_iter()
            .map(|v| {
                usize::try_from(v)
                    .map_err(|_| PyValueError::new_err("Token ID cannot be negative ( >_< )"))
            })
            .collect::<PyResult<Vec<usize>>>()?;
        return Ok((ids, b, s));
    }
    if let Ok(buf) = PyBuffer::<u64>::get(obj) {
        let (b, s) = buffer_shape_2d_or_1d(&buf)?;
        let ids = buf.to_vec(py)?.into_iter().map(|v| v as usize).collect();
        return Ok((ids, b, s));
    }
    if let Ok(rows) = obj.extract::<Vec<Vec<usize>>>() {
        let b = rows.len();
        let s = rows.first().map_or(0, Vec::len);
        if rows.iter().any(|r| r.len() != s) {
            return Err(PyValueError::new_err(
                "Ragged token ID rows are not supported ( >_< )",
            ));
        }
        return Ok((rows.into_iter().flatten().collect(), b, s));
    }
    let flat = ingest_usize_vec(py, obj)?;
    let s = flat.len();
    Ok((flat, 1, s))
}

/// Trait enabling in-place optimizer steps on `PyTensor` views backed by stateful Rust layers.
pub trait ParamOwner: Send + Sync {
    fn update_param(&self, idx: usize, data: &[f32]) -> OchreResult<()>;
}

macro_rules! impl_param_owner {
    ($ty:ty) => {
        impl ParamOwner for RwLock<$ty> {
            fn update_param(&self, idx: usize, data: &[f32]) -> OchreResult<()> {
                let mut guard = self
                    .write()
                    .map_err(|_| OchreError::General("Parameter lock poisoned ( >_< )".into()))?;
                let mut params = guard.parameters_mut();
                if let Some(p) = params.get_mut(idx) {
                    if p.data.len() != data.len() {
                        return Err(OchreError::DimensionMismatch {
                            expected_rows: 1,
                            expected_cols: p.data.len(),
                            actual_rows: 1,
                            actual_cols: data.len(),
                        });
                    }
                    p.data.copy_from_slice(data);
                }
                Ok(())
            }
        }
    };
}

impl_param_owner!(CausalLM);
impl_param_owner!(LoRALinear);
impl_param_owner!(RNN);
impl_param_owner!(GRU);
impl_param_owner!(LSTM);
impl_param_owner!(MultiHeadAttention);
impl_param_owner!(SwiGLU);
impl_param_owner!(FeedForward);
impl_param_owner!(TransformerEncoderLayer);
impl_param_owner!(TransformerEncoder);
impl_param_owner!(TransformerDecoderLayer);
impl_param_owner!(TransformerDecoder);
impl_param_owner!(ResidualBlock);

#[derive(Clone)]
struct ParamLink {
    owner: Arc<dyn ParamOwner>,
    index: usize,
}

fn read_tensor(t: &Arc<RwLock<Tensor>>) -> PyResult<Tensor> {
    t.read()
        .map(|g| g.clone())
        .map_err(|_| PyValueError::new_err("Tensor lock poisoned ( >_< )"))
}

fn export_owned_params(owner: Arc<dyn ParamOwner>, params: Vec<&Tensor>) -> Vec<PyTensor> {
    params
        .into_iter()
        .enumerate()
        .map(|(index, t)| PyTensor {
            inner: Arc::new(RwLock::new(t.clone())),
            link: Some(ParamLink {
                owner: Arc::clone(&owner),
                index,
            }),
            #[cfg(feature = "cuda-dynamic")]
            vram: None,
        })
        .collect()
}

/// Autograd gradient store wrapper returned by `Tensor.backward()`.
#[pyclass(
    name = "GradStore",
    module = "ochreml._ochreml.nn",
    skip_from_py_object
)]
#[derive(Clone)]
pub struct PyGradStore {
    inner: GradStore,
}

#[pymethods]
impl PyGradStore {
    pub fn get(&self, node_id: usize) -> Option<Vec<f32>> {
        self.inner.get(node_id).map(|s| s.to_vec())
    }

    pub fn node_ids(&self) -> Vec<usize> {
        self.inner.iter().map(|(id, _)| id).collect()
    }

    pub fn len(&self) -> usize {
        self.inner.len()
    }

    pub fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }

    pub fn clip_grad_norm_(&mut self, node_ids: Vec<usize>, max_norm: f32) -> f32 {
        clip_grad_store_norm_(&mut self.inner, &node_ids, max_norm)
    }
}

#[cfg(feature = "cuda-dynamic")]
struct CudaVramShadow {
    gpu_id: usize,
    buf: crate::backends::cuda_nn::CudaDeviceBuf,
    numel: usize,
}

/// Core OchreML Tensor exposed to Python (`ochreml._ochreml.nn.Tensor`).
#[pyclass(name = "Tensor", module = "ochreml._ochreml.nn", skip_from_py_object)]
#[derive(Clone)]
pub struct PyTensor {
    inner: Arc<RwLock<Tensor>>,
    link: Option<ParamLink>,
    #[cfg(feature = "cuda-dynamic")]
    vram: Option<Arc<CudaVramShadow>>,
}

impl PyTensor {
    fn from_tensor(t: Tensor) -> Self {
        Self {
            inner: Arc::new(RwLock::new(t)),
            link: None,
            #[cfg(feature = "cuda-dynamic")]
            vram: None,
        }
    }

    #[cfg(feature = "cuda-dynamic")]
    fn from_cuda_vram(
        shape: Vec<usize>,
        dtype: DType,
        device: DeviceType,
        gpu_id: usize,
        buf: crate::backends::cuda_nn::CudaDeviceBuf,
    ) -> Self {
        let numel: usize = shape.iter().copied().product();
        let strides = crate::nn::tensor::compute_strides(&shape);
        let t = Tensor {
            shape,
            strides,
            data: Vec::new(),
            dtype,
            device,
            requires_grad: false,
            node_id: None,
        };
        Self {
            inner: Arc::new(RwLock::new(t)),
            link: None,
            vram: Some(Arc::new(CudaVramShadow { gpu_id, buf, numel })),
        }
    }

    #[cfg(feature = "cuda-dynamic")]
    fn ensure_host_synced(&self) -> PyResult<()> {
        if let Some(ref shadow) = self.vram {
            let needs_sync = {
                let g = self
                    .inner
                    .read()
                    .map_err(|_| PyValueError::new_err("Tensor lock poisoned ( >_< )"))?;
                g.data.is_empty() && shadow.numel > 0
            };
            if needs_sync {
                let host = crate::backends::cuda_nn::cuda_download_buf_f32(
                    shadow.gpu_id,
                    &shadow.buf,
                    shadow.numel,
                )?;
                let mut g = self
                    .inner
                    .write()
                    .map_err(|_| PyValueError::new_err("Tensor lock poisoned ( >_< )"))?;
                if g.data.is_empty() {
                    g.data = host;
                }
            }
        }
        Ok(())
    }

    fn tensor(&self) -> PyResult<Tensor> {
        #[cfg(feature = "cuda-dynamic")]
        self.ensure_host_synced()?;
        read_tensor(&self.inner)
    }

    fn read_guard(&self) -> PyResult<std::sync::RwLockReadGuard<'_, Tensor>> {
        #[cfg(feature = "cuda-dynamic")]
        self.ensure_host_synced()?;
        self.inner
            .read()
            .map_err(|_| PyValueError::new_err("Tensor lock poisoned ( >_< )"))
    }

    fn write_guard(&self) -> PyResult<std::sync::RwLockWriteGuard<'_, Tensor>> {
        #[cfg(feature = "cuda-dynamic")]
        self.ensure_host_synced()?;
        self.inner
            .write()
            .map_err(|_| PyValueError::new_err("Tensor lock poisoned ( >_< )"))
    }
}

fn with_two_tensors<R>(
    a: &PyTensor,
    b: &PyTensor,
    f: impl FnOnce(&Tensor, &Tensor) -> PyResult<R>,
) -> PyResult<R> {
    let ga = a.read_guard()?;
    if Arc::ptr_eq(&a.inner, &b.inner) {
        f(&ga, &ga)
    } else {
        let gb = b.read_guard()?;
        f(&ga, &gb)
    }
}

fn with_three_tensors<R>(
    a: &PyTensor,
    b: &PyTensor,
    c: &PyTensor,
    f: impl FnOnce(&Tensor, &Tensor, &Tensor) -> PyResult<R>,
) -> PyResult<R> {
    let ga = a.read_guard()?;
    if Arc::ptr_eq(&a.inner, &b.inner) {
        if Arc::ptr_eq(&a.inner, &c.inner) {
            return f(&ga, &ga, &ga);
        }
        let gc = c.read_guard()?;
        return f(&ga, &ga, &gc);
    }
    let gb = b.read_guard()?;
    if Arc::ptr_eq(&a.inner, &c.inner) {
        return f(&ga, &gb, &ga);
    }
    if Arc::ptr_eq(&b.inner, &c.inner) {
        return f(&ga, &gb, &gb);
    }
    let gc = c.read_guard()?;
    f(&ga, &gb, &gc)
}

fn with_tensor_and_opt<R>(
    a: &PyTensor,
    opt_b: Option<&PyTensor>,
    f: impl FnOnce(&Tensor, Option<&Tensor>) -> PyResult<R>,
) -> PyResult<R> {
    let ga = a.read_guard()?;
    match opt_b {
        Some(b) if Arc::ptr_eq(&a.inner, &b.inner) => f(&ga, Some(&ga)),
        Some(b) => {
            let gb = b.read_guard()?;
            f(&ga, Some(&gb))
        }
        None => f(&ga, None),
    }
}

#[pymethods]
impl PyTensor {
    #[new]
    #[pyo3(signature = (data, shape = None, dtype = "f32".to_string(), device = "auto".to_string(), requires_grad = false))]
    pub fn new(
        py: Python<'_>,
        data: &Bound<'_, PyAny>,
        shape: Option<Vec<usize>>,
        dtype: String,
        device: String,
        requires_grad: bool,
    ) -> PyResult<Self> {
        let (flat, inferred_shape) = ingest_f32_data(py, data, shape)?;
        let dt = parse_dtype(&dtype)?;
        let dev = parse_device(Some(&device))?;
        #[cfg(feature = "cuda-dynamic")]
        let vram = match &dev {
            DeviceType::Gpu(gid) if !flat.is_empty() => {
                crate::backends::cuda_nn::cuda_upload_buf_f32(*gid, &flat)
                    .and_then(|r| r.ok())
                    .map(|buf| {
                        Arc::new(CudaVramShadow {
                            gpu_id: *gid,
                            buf,
                            numel: flat.len(),
                        })
                    })
            }
            DeviceType::MultiGpu(ids) if !ids.is_empty() && !flat.is_empty() => {
                crate::backends::cuda_nn::cuda_upload_buf_f32(ids[0], &flat)
                    .and_then(|r| r.ok())
                    .map(|buf| {
                        Arc::new(CudaVramShadow {
                            gpu_id: ids[0],
                            buf,
                            numel: flat.len(),
                        })
                    })
            }
            _ => None,
        };
        let t = Tensor::new(flat, inferred_shape, dt, dev, requires_grad)?;
        Ok(Self {
            inner: Arc::new(RwLock::new(t)),
            link: None,
            #[cfg(feature = "cuda-dynamic")]
            vram,
        })
    }

    #[staticmethod]
    #[pyo3(signature = (shape, dtype = "f32".to_string(), device = "auto".to_string(), requires_grad = false))]
    pub fn zeros(
        shape: Vec<usize>,
        dtype: String,
        device: String,
        requires_grad: bool,
    ) -> PyResult<Self> {
        let dt = parse_dtype(&dtype)?;
        let dev = parse_device(Some(&device))?;
        let mut t = Tensor::zeros(shape, dt, dev);
        if requires_grad {
            t = t.with_requires_grad(true);
        }
        Ok(Self::from_tensor(t))
    }

    #[staticmethod]
    #[pyo3(signature = (shape, dtype = "f32".to_string(), device = "auto".to_string(), requires_grad = false))]
    pub fn ones(
        shape: Vec<usize>,
        dtype: String,
        device: String,
        requires_grad: bool,
    ) -> PyResult<Self> {
        let dt = parse_dtype(&dtype)?;
        let dev = parse_device(Some(&device))?;
        let mut t = Tensor::ones(shape, dt, dev);
        if requires_grad {
            t = t.with_requires_grad(true);
        }
        Ok(Self::from_tensor(t))
    }

    #[staticmethod]
    #[pyo3(signature = (shape, mean = 0.0, std = 1.0, dtype = "f32".to_string(), device = "auto".to_string(), seed = 42, requires_grad = false))]
    pub fn randn(
        shape: Vec<usize>,
        mean: f32,
        std: f32,
        dtype: String,
        device: String,
        seed: u64,
        requires_grad: bool,
    ) -> PyResult<Self> {
        let dt = parse_dtype(&dtype)?;
        let dev = parse_device(Some(&device))?;
        let t = Tensor::randn_with(shape, mean, std, dt, dev, seed, requires_grad);
        Ok(Self::from_tensor(t))
    }

    #[staticmethod]
    #[pyo3(signature = (shape, low = -1.0, high = 1.0, dtype = "f32".to_string(), device = "auto".to_string(), seed = 42, requires_grad = false))]
    pub fn uniform(
        shape: Vec<usize>,
        low: f32,
        high: f32,
        dtype: String,
        device: String,
        seed: u64,
        requires_grad: bool,
    ) -> PyResult<Self> {
        let dt = parse_dtype(&dtype)?;
        let dev = parse_device(Some(&device))?;
        let t = Tensor::uniform(shape, low, high, dt, dev, seed, requires_grad);
        Ok(Self::from_tensor(t))
    }

    #[getter]
    pub fn shape(&self) -> PyResult<Vec<usize>> {
        Ok(self.read_guard()?.shape.clone())
    }

    #[getter]
    pub fn ndim(&self) -> PyResult<usize> {
        Ok(self.read_guard()?.ndim())
    }

    #[getter]
    pub fn numel(&self) -> PyResult<usize> {
        Ok(self.read_guard()?.numel())
    }

    #[getter]
    pub fn dtype(&self) -> PyResult<String> {
        Ok(dtype_str(self.read_guard()?.dtype).to_string())
    }

    #[getter]
    pub fn device(&self) -> PyResult<String> {
        Ok(self.read_guard()?.device.to_string())
    }

    #[getter]
    pub fn requires_grad(&self) -> PyResult<bool> {
        Ok(self.read_guard()?.requires_grad)
    }

    #[setter]
    pub fn set_requires_grad(&mut self, val: bool) -> PyResult<()> {
        let mut guard = self.write_guard()?;
        guard.requires_grad = val;
        if val && guard.node_id.is_none() {
            guard.node_id = Some(AutogradTape::alloc_leaf());
        } else if !val {
            guard.node_id = None;
        }
        Ok(())
    }

    #[getter]
    pub fn node_id(&self) -> PyResult<Option<usize>> {
        Ok(self.read_guard()?.node_id)
    }

    #[getter]
    pub fn grad(&self) -> PyResult<Option<PyTensor>> {
        let t = self.read_guard()?;
        let Some(nid) = t.node_id else {
            return Ok(None);
        };
        let maybe_vec = THREAD_GRADS.with(|cell| cell.borrow().get(nid).map(|s| s.to_vec()));
        match maybe_vec {
            Some(g_data) => {
                let gt = Tensor::new(g_data, t.shape.clone(), t.dtype, t.device.clone(), false)?;
                Ok(Some(PyTensor::from_tensor(gt)))
            }
            None => Ok(None),
        }
    }

    pub fn zero_grad(&self) -> PyResult<()> {
        let t = self.read_guard()?;
        if let Some(nid) = t.node_id {
            THREAD_GRADS.with(|cell| {
                cell.borrow_mut().remove(nid);
            });
        }
        Ok(())
    }

    pub fn to_bytes<'py>(&self, py: Python<'py>) -> PyResult<(Vec<usize>, Bound<'py, PyBytes>)> {
        let t = self.read_guard()?;
        let bytes = f32_slice_to_pybytes(py, &t.data)?;
        Ok((t.shape.clone(), bytes))
    }

    pub fn numpy<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let t = self.read_guard()?;
        let bytes = f32_slice_to_pybytes(py, &t.data)?;
        let np = py.import("numpy")?;
        let arr = np
            .getattr("frombuffer")?
            .call1((bytes, "float32"))?
            .call_method1("reshape", (t.shape.clone(),))?
            .call_method0("copy")?;
        Ok(arr)
    }

    pub fn tolist(&self) -> PyResult<Vec<f32>> {
        Ok(self.read_guard()?.data.clone())
    }

    pub fn to_dtype(&self, dtype: String) -> PyResult<Self> {
        let dt = parse_dtype(&dtype)?;
        Ok(Self::from_tensor(self.read_guard()?.to_dtype(dt)))
    }

    pub fn to_device(&self, device: String) -> PyResult<Self> {
        let dev = parse_device(Some(&device))?;
        Ok(Self::from_tensor(self.read_guard()?.to_device(dev)))
    }

    pub fn detach(&self) -> PyResult<Self> {
        Ok(Self::from_tensor(self.read_guard()?.detach()))
    }

    pub fn copy_from_(&self, other: &PyTensor) -> PyResult<()> {
        if Arc::ptr_eq(&self.inner, &other.inner) {
            return Ok(());
        }
        let src = other.read_guard()?;
        {
            let mut dst = self.write_guard()?;
            if dst.shape != src.shape {
                return Err(PyValueError::new_err(format!(
                    "Shape mismatch in copy_from_: {:?} vs {:?} ( >_< )",
                    dst.shape, src.shape
                )));
            }
            dst.data.copy_from_slice(&src.data);
        }
        if let Some(ref link) = self.link {
            link.owner.update_param(link.index, &src.data)?;
        }
        Ok(())
    }

    pub fn reshape(&self, shape: Vec<usize>) -> PyResult<Self> {
        Ok(Self::from_tensor(self.read_guard()?.reshape(shape)?))
    }

    pub fn transpose_last2(&self) -> PyResult<Self> {
        Ok(Self::from_tensor(self.read_guard()?.transpose_last2()?))
    }

    pub fn matmul(&self, other: &PyTensor) -> PyResult<Self> {
        with_two_tensors(self, other, |a, b| Ok(Self::from_tensor(a.matmul(b)?)))
    }

    pub fn relu(&self) -> PyResult<Self> {
        Ok(Self::from_tensor(self.read_guard()?.relu()?))
    }

    pub fn sigmoid(&self) -> PyResult<Self> {
        Ok(Self::from_tensor(self.read_guard()?.sigmoid()?))
    }

    pub fn tanh(&self) -> PyResult<Self> {
        Ok(Self::from_tensor(self.read_guard()?.tanh()?))
    }

    pub fn gelu(&self) -> PyResult<Self> {
        Ok(Self::from_tensor(self.read_guard()?.gelu()?))
    }

    pub fn silu(&self) -> PyResult<Self> {
        Ok(Self::from_tensor(self.read_guard()?.silu()?))
    }

    pub fn clamp(&self, min_val: f32, max_val: f32) -> PyResult<Self> {
        Ok(Self::from_tensor(
            self.read_guard()?.clamp(min_val, max_val)?,
        ))
    }

    pub fn crelu(&self) -> PyResult<Self> {
        Ok(Self::from_tensor(self.read_guard()?.crelu()?))
    }

    pub fn screlu(&self) -> PyResult<Self> {
        Ok(Self::from_tensor(self.read_guard()?.screlu()?))
    }

    #[pyo3(signature = (axis = None))]
    pub fn sum(&self, axis: Option<usize>) -> PyResult<Self> {
        Ok(Self::from_tensor(self.read_guard()?.sum(axis)?))
    }

    #[pyo3(signature = (axis = None))]
    pub fn mean(&self, axis: Option<usize>) -> PyResult<Self> {
        Ok(Self::from_tensor(self.read_guard()?.mean(axis)?))
    }

    pub fn backward(&self) -> PyResult<PyGradStore> {
        let gs = self.read_guard()?.backward()?;
        accumulate_thread_grads(&gs)?;
        Ok(PyGradStore { inner: gs })
    }

    pub fn item(&self) -> PyResult<f32> {
        let t = self.read_guard()?;
        if t.data.len() != 1 {
            return Err(PyValueError::new_err(format!(
                "item() only works on 1-element tensors, got {} elements ( >_< )",
                t.data.len()
            )));
        }
        Ok(t.data[0])
    }

    pub fn __add__(&self, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        if let Ok(b_py) = other.extract::<PyRef<'_, PyTensor>>() {
            return with_two_tensors(self, &b_py, |a, b| Ok(Self::from_tensor(a.add(b)?)));
        }
        if let Ok(scalar) = other.extract::<f32>() {
            let a = self.read_guard()?;
            let b = Tensor::new(vec![scalar], vec![1], a.dtype, a.device.clone(), false)?;
            return Ok(Self::from_tensor(a.add(&b)?));
        }
        Err(PyValueError::new_err(
            "Tensor addition requires a Tensor or float scalar ( >_< )",
        ))
    }

    pub fn __radd__(&self, other: f32) -> PyResult<Self> {
        let a = self.read_guard()?;
        let b = Tensor::new(vec![other], vec![1], a.dtype, a.device.clone(), false)?;
        Ok(Self::from_tensor(b.add(&a)?))
    }

    pub fn __sub__(&self, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        if let Ok(b_py) = other.extract::<PyRef<'_, PyTensor>>() {
            return with_two_tensors(self, &b_py, |a, b| Ok(Self::from_tensor(a.sub(b)?)));
        }
        if let Ok(scalar) = other.extract::<f32>() {
            let a = self.read_guard()?;
            let b = Tensor::new(vec![scalar], vec![1], a.dtype, a.device.clone(), false)?;
            return Ok(Self::from_tensor(a.sub(&b)?));
        }
        Err(PyValueError::new_err(
            "Tensor subtraction requires a Tensor or float scalar ( >_< )",
        ))
    }

    pub fn __rsub__(&self, other: f32) -> PyResult<Self> {
        let a = self.read_guard()?;
        let b = Tensor::new(vec![other], vec![1], a.dtype, a.device.clone(), false)?;
        Ok(Self::from_tensor(b.sub(&a)?))
    }

    pub fn __neg__(&self) -> PyResult<Self> {
        Ok(Self::from_tensor(self.read_guard()?.scale(-1.0)?))
    }

    pub fn __mul__(&self, other: &Bound<'_, PyAny>) -> PyResult<Self> {
        if let Ok(b_py) = other.extract::<PyRef<'_, PyTensor>>() {
            return with_two_tensors(self, &b_py, |a, b| Ok(Self::from_tensor(a.mul(b)?)));
        }
        if let Ok(scalar) = other.extract::<f32>() {
            return Ok(Self::from_tensor(self.read_guard()?.scale(scalar)?));
        }
        Err(PyValueError::new_err(
            "Tensor multiplication requires a Tensor or float scalar ( >_< )",
        ))
    }

    pub fn __rmul__(&self, other: f32) -> PyResult<Self> {
        Ok(Self::from_tensor(self.read_guard()?.scale(other)?))
    }

    pub fn __matmul__(&self, other: &PyTensor) -> PyResult<Self> {
        self.matmul(other)
    }

    pub fn __repr__(&self) -> PyResult<String> {
        let t = self.read_guard()?;
        Ok(format!(
            "Tensor(shape={:?}, dtype='{}', device='{}', requires_grad={})",
            t.shape,
            dtype_str(t.dtype),
            t.device,
            t.requires_grad
        ))
    }
}

// =========================================================================
// AUTOGRAD NO_GRAD CONTROLS
// =========================================================================

#[pyfunction]
pub fn enter_no_grad() {
    no_grad_enter();
}

#[pyfunction]
pub fn exit_no_grad() {
    no_grad_exit();
}

#[pyfunction]
#[pyo3(name = "is_grad_enabled")]
pub fn py_is_grad_enabled() -> bool {
    is_grad_enabled()
}

#[pyfunction]
pub fn clear_autograd_tape() {
    AutogradTape::clear();
}

#[pyfunction]
pub fn clear_grad_store() {
    THREAD_GRADS.with(|cell| {
        *cell.borrow_mut() = GradStore::new();
    });
}

// =========================================================================
// FUNCTIONAL LAYER & LOSS BINDINGS (100% RUST MATH & AUTOGRAD)
// =========================================================================

#[pyfunction]
#[pyo3(signature = (in_features, out_features, bias = true, dtype = "f32".to_string(), device = "auto".to_string(), seed = 42))]
pub fn init_linear_params(
    in_features: usize,
    out_features: usize,
    bias: bool,
    dtype: String,
    device: String,
    seed: u64,
) -> PyResult<(PyTensor, Option<PyTensor>)> {
    let lin = Linear::new(
        in_features,
        out_features,
        bias,
        parse_dtype(&dtype)?,
        parse_device(Some(&device))?,
        seed,
    )?;
    Ok((
        PyTensor::from_tensor(lin.weight),
        lin.bias.map(PyTensor::from_tensor),
    ))
}

fn linear_forward_borrowed(
    x: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
) -> PyResult<PyTensor> {
    if weight.shape.len() != 2 {
        return Err(OchreError::InvalidParameter(format!(
            "Linear weight must be 2D [out_features, in_features], got {:?} ( >_< )",
            weight.shape
        ))
        .into());
    }
    let out_features = weight.shape[0];
    if let Some(b) = bias
        && b.shape != [out_features]
    {
        return Err(OchreError::InvalidParameter(format!(
            "Linear bias must have shape [{out_features}], got {:?} ( >_< )",
            b.shape
        ))
        .into());
    }
    let out = x.matmul_trans(weight, false, true)?;
    let out = match bias {
        Some(b) => out.add(b)?,
        None => out,
    };
    Ok(PyTensor::from_tensor(out))
}

#[pyfunction]
#[pyo3(signature = (x, weight, bias = None))]
pub fn linear_forward(
    x: &PyTensor,
    weight: &PyTensor,
    bias: Option<&PyTensor>,
) -> PyResult<PyTensor> {
    match bias {
        Some(b) => with_three_tensors(x, weight, b, |xt, wt, bt| {
            linear_forward_borrowed(xt, wt, Some(bt))
        }),
        None => with_two_tensors(x, weight, |xt, wt| linear_forward_borrowed(xt, wt, None)),
    }
}

#[pyfunction]
#[pyo3(signature = (in_channels, out_channels, kernel_size, stride = (1, 1), padding = (0, 0), dilation = (1, 1), groups = 1, bias = true, dtype = "f32".to_string(), device = "auto".to_string(), seed = 42))]
#[allow(clippy::too_many_arguments)]
pub fn init_conv2d_params(
    in_channels: usize,
    out_channels: usize,
    kernel_size: (usize, usize),
    stride: (usize, usize),
    padding: (usize, usize),
    dilation: (usize, usize),
    groups: usize,
    bias: bool,
    dtype: String,
    device: String,
    seed: u64,
) -> PyResult<(PyTensor, Option<PyTensor>)> {
    let conv = Conv2d::new(
        in_channels,
        out_channels,
        kernel_size,
        stride,
        padding,
        dilation,
        groups,
        bias,
        parse_dtype(&dtype)?,
        parse_device(Some(&device))?,
        seed,
    )?;
    Ok((
        PyTensor::from_tensor(conv.weight),
        conv.bias.map(PyTensor::from_tensor),
    ))
}

#[pyfunction]
#[pyo3(signature = (x, weight, bias = None, stride = (1, 1), padding = (0, 0), dilation = (1, 1), groups = 1))]
#[allow(clippy::too_many_arguments)]
pub fn conv2d_forward(
    x: &PyTensor,
    weight: &PyTensor,
    bias: Option<&PyTensor>,
    stride: (usize, usize),
    padding: (usize, usize),
    dilation: (usize, usize),
    groups: usize,
) -> PyResult<PyTensor> {
    let w = weight.tensor()?;
    let b = bias.map(PyTensor::tensor).transpose()?;
    let conv = Conv2d::from_weights(w, b, stride, padding, dilation, groups)?;
    let xt = x.read_guard()?;
    Ok(PyTensor::from_tensor(conv.forward(&xt)?))
}

#[pyfunction]
#[pyo3(signature = (in_channels, depth_multiplier, kernel_size, stride = (1, 1), padding = (0, 0), dilation = (1, 1), bias = true, dtype = "f32".to_string(), device = "auto".to_string(), seed = 42))]
#[allow(clippy::too_many_arguments)]
pub fn init_depthwise_conv2d_params(
    in_channels: usize,
    depth_multiplier: usize,
    kernel_size: (usize, usize),
    stride: (usize, usize),
    padding: (usize, usize),
    dilation: (usize, usize),
    bias: bool,
    dtype: String,
    device: String,
    seed: u64,
) -> PyResult<(PyTensor, Option<PyTensor>)> {
    let dw = DepthwiseConv2d::new(
        in_channels,
        depth_multiplier,
        kernel_size,
        stride,
        padding,
        dilation,
        bias,
        parse_dtype(&dtype)?,
        parse_device(Some(&device))?,
        seed,
    )?;
    Ok((
        PyTensor::from_tensor(dw.weight),
        dw.bias.map(PyTensor::from_tensor),
    ))
}

#[pyfunction]
#[pyo3(signature = (x, weight, bias = None, depth_multiplier = 1, stride = (1, 1), padding = (0, 0), dilation = (1, 1)))]
#[allow(clippy::too_many_arguments)]
pub fn depthwise_conv2d_forward(
    x: &PyTensor,
    weight: &PyTensor,
    bias: Option<&PyTensor>,
    depth_multiplier: usize,
    stride: (usize, usize),
    padding: (usize, usize),
    dilation: (usize, usize),
) -> PyResult<PyTensor> {
    let w = weight.tensor()?;
    let b = bias.map(PyTensor::tensor).transpose()?;
    if w.shape.len() != 4
        || w.shape[1] != 1
        || depth_multiplier == 0
        || !w.shape[0].is_multiple_of(depth_multiplier)
    {
        return Err(PyValueError::new_err(
            "Invalid DepthwiseConv2d weight shape or depth_multiplier ( >_< )",
        ));
    }
    let out_channels = w.shape[0];
    let in_channels = out_channels / depth_multiplier;
    let dw = DepthwiseConv2d {
        dtype: w.dtype,
        device: w.device.clone(),
        kernel_size: (w.shape[2], w.shape[3]),
        weight: w,
        bias: b,
        in_channels,
        depth_multiplier,
        out_channels,
        stride,
        padding,
        dilation,
    };
    let xt = x.read_guard()?;
    Ok(PyTensor::from_tensor(dw.forward(&xt)?))
}

#[pyfunction]
#[pyo3(signature = (x, kernel_size, stride = None, padding = (0, 0)))]
pub fn max_pool2d_forward(
    x: &PyTensor,
    kernel_size: (usize, usize),
    stride: Option<(usize, usize)>,
    padding: (usize, usize),
) -> PyResult<PyTensor> {
    let st = stride.unwrap_or(kernel_size);
    let pool = MaxPool2d::new(kernel_size, st, padding)?;
    let xt = x.read_guard()?;
    Ok(PyTensor::from_tensor(pool.forward(&xt)?))
}

#[pyfunction]
#[pyo3(signature = (x, kernel_size, stride = None, padding = (0, 0)))]
pub fn avg_pool2d_forward(
    x: &PyTensor,
    kernel_size: (usize, usize),
    stride: Option<(usize, usize)>,
    padding: (usize, usize),
) -> PyResult<PyTensor> {
    let st = stride.unwrap_or(kernel_size);
    let pool = AvgPool2d::new(kernel_size, st, padding)?;
    let xt = x.read_guard()?;
    Ok(PyTensor::from_tensor(pool.forward(&xt)?))
}

#[pyfunction]
#[pyo3(signature = (x, keep_dims = true))]
pub fn global_avg_pool2d_forward(x: &PyTensor, keep_dims: bool) -> PyResult<PyTensor> {
    let gap = GlobalAvgPool2d::with_keep_dims(keep_dims);
    let xt = x.read_guard()?;
    Ok(PyTensor::from_tensor(gap.forward(&xt)?))
}

#[pyfunction]
#[pyo3(signature = (x, num_features, weight, bias, running_mean, running_var, training = true, eps = 1e-5, momentum = 0.1))]
#[allow(clippy::too_many_arguments)]
pub fn batch_norm2d_forward(
    x: &PyTensor,
    num_features: usize,
    weight: Option<&PyTensor>,
    bias: Option<&PyTensor>,
    running_mean: Vec<f32>,
    running_var: Vec<f32>,
    training: bool,
    eps: f32,
    momentum: f32,
) -> PyResult<(PyTensor, Vec<f32>, Vec<f32>)> {
    let w = weight.map(PyTensor::tensor).transpose()?;
    let b = bias.map(PyTensor::tensor).transpose()?;
    let xt = x.read_guard()?;
    let mut bn = BatchNorm2d::new(
        num_features,
        eps,
        momentum,
        w.is_some() || b.is_some(),
        xt.dtype,
        xt.device.clone(),
    )?;
    bn.weight = w;
    bn.bias = b;
    bn.training = training;
    if running_mean.len() == num_features && running_var.len() == num_features {
        bn.running_mean = running_mean;
        bn.running_var = running_var;
    }
    let out = bn.forward(&xt)?;
    Ok((PyTensor::from_tensor(out), bn.running_mean, bn.running_var))
}

#[pyfunction]
#[pyo3(signature = (x, start_dim = 1))]
pub fn flatten_forward(x: &PyTensor, start_dim: usize) -> PyResult<PyTensor> {
    let fl = Flatten::with_start_dim(start_dim);
    let xt = x.read_guard()?;
    Ok(PyTensor::from_tensor(fl.forward(&xt)?))
}

#[pyfunction]
#[pyo3(signature = (x, normalized_shape, eps = 1e-5, gamma = None, beta = None))]
pub fn layer_norm_forward(
    x: &PyTensor,
    normalized_shape: usize,
    eps: f32,
    gamma: Option<&PyTensor>,
    beta: Option<&PyTensor>,
) -> PyResult<PyTensor> {
    let g = gamma.map(PyTensor::tensor).transpose()?;
    let b = beta.map(PyTensor::tensor).transpose()?;
    let xt = x.read_guard()?;
    let ln = LayerNorm::from_weights(normalized_shape, eps, g, b, xt.dtype, xt.device.clone())?;
    Ok(PyTensor::from_tensor(ln.forward(&xt)?))
}

#[pyfunction]
#[pyo3(signature = (x, normalized_shape, eps, gamma))]
pub fn rms_norm_forward(
    x: &PyTensor,
    normalized_shape: usize,
    eps: f32,
    gamma: &PyTensor,
) -> PyResult<PyTensor> {
    let rn = RMSNorm::from_weight(normalized_shape, eps, gamma.tensor()?)?;
    let xt = x.read_guard()?;
    Ok(PyTensor::from_tensor(rn.forward(&xt)?))
}

#[pyfunction]
#[pyo3(signature = (num_embeddings, embedding_dim, dtype = "f32".to_string(), device = "auto".to_string(), seed = 42))]
pub fn init_embedding_params(
    num_embeddings: usize,
    embedding_dim: usize,
    dtype: String,
    device: String,
    seed: u64,
) -> PyResult<PyTensor> {
    let emb = Embedding::new(
        num_embeddings,
        embedding_dim,
        parse_dtype(&dtype)?,
        parse_device(Some(&device))?,
        seed,
    )?;
    Ok(PyTensor::from_tensor(emb.weight))
}

#[pyfunction]
#[pyo3(signature = (indices, weight, batch = None, seq_len = None))]
pub fn embedding_forward(
    py: Python<'_>,
    indices: &Bound<'_, PyAny>,
    weight: &PyTensor,
    batch: Option<usize>,
    seq_len: Option<usize>,
) -> PyResult<PyTensor> {
    let idx = ingest_usize_vec(py, indices)?;
    let emb = Embedding::from_weight(weight.tensor()?)?;
    let out = match (batch, seq_len) {
        (Some(b), Some(s)) => emb.forward_2d(&idx, b, s)?,
        _ => emb.forward(&idx)?,
    };
    Ok(PyTensor::from_tensor(out))
}

#[pyfunction]
#[pyo3(signature = (num_embeddings, embedding_dim, mode = "sum".to_string(), padding_idx = None, bias = false, dtype = "f32".to_string(), device = "auto".to_string(), seed = 42))]
#[allow(clippy::too_many_arguments)]
pub fn init_embedding_bag_params(
    num_embeddings: usize,
    embedding_dim: usize,
    mode: String,
    padding_idx: Option<usize>,
    bias: bool,
    dtype: String,
    device: String,
    seed: u64,
) -> PyResult<(PyTensor, Option<PyTensor>)> {
    let eb = EmbeddingBag::new(
        num_embeddings,
        embedding_dim,
        EmbeddingBagMode::from_str_name(&mode)?,
        padding_idx,
        bias,
        parse_dtype(&dtype)?,
        parse_device(Some(&device))?,
        seed,
    )?;
    Ok((
        PyTensor::from_tensor(eb.weight),
        eb.bias.map(PyTensor::from_tensor),
    ))
}

#[pyfunction]
#[pyo3(signature = (indices, weight, bias = None, mode = "sum".to_string(), padding_idx = None))]
pub fn embedding_bag_forward(
    py: Python<'_>,
    indices: &Bound<'_, PyAny>,
    weight: &PyTensor,
    bias: Option<&PyTensor>,
    mode: String,
    padding_idx: Option<usize>,
) -> PyResult<PyTensor> {
    let (raw_f32, shape) = ingest_f32_data(py, indices, None)?;
    let (batch, bag_len) = match shape.as_slice() {
        [b, l] if *b > 0 && *l > 0 => (*b, *l),
        [l] if *l > 0 => (1, *l),
        other => {
            return Err(PyValueError::new_err(format!(
                "EmbeddingBag expects non-empty 1D [bag_len] or 2D [batch, bag_len] indices, got shape {:?} ( >_< )",
                other
            )));
        }
    };
    let idx_i64: Vec<i64> = raw_f32
        .into_iter()
        .map(|v| {
            if !v.is_finite() || v < 0.0 {
                -1
            } else {
                v.round() as i64
            }
        })
        .collect();
    let w = weight.tensor()?;
    let b = bias.map(PyTensor::tensor).transpose()?;
    let eb =
        EmbeddingBag::from_weights(w, b, EmbeddingBagMode::from_str_name(&mode)?, padding_idx)?;
    Ok(PyTensor::from_tensor(eb.forward(&idx_i64, batch, bag_len)?))
}

#[pyfunction]
#[pyo3(signature = (num_embeddings, embedding_dim, num_groups = 2, mode = "sum".to_string(), padding_idx = None, bias = false, dtype = "f32".to_string(), device = "auto".to_string(), seed = 42))]
#[allow(clippy::too_many_arguments)]
pub fn init_grouped_embedding_bag_params(
    num_embeddings: usize,
    embedding_dim: usize,
    num_groups: usize,
    mode: String,
    padding_idx: Option<usize>,
    bias: bool,
    dtype: String,
    device: String,
    seed: u64,
) -> PyResult<(PyTensor, Option<PyTensor>)> {
    let geb = GroupedEmbeddingBag::new(
        num_embeddings,
        embedding_dim,
        num_groups,
        EmbeddingBagMode::from_str_name(&mode)?,
        padding_idx,
        bias,
        parse_dtype(&dtype)?,
        parse_device(Some(&device))?,
        seed,
    )?;
    Ok((
        PyTensor::from_tensor(geb.inner.weight),
        geb.inner.bias.map(PyTensor::from_tensor),
    ))
}

#[pyfunction]
#[pyo3(signature = (indices, weight, bias = None, num_groups = 2, mode = "sum".to_string(), padding_idx = None))]
pub fn grouped_embedding_bag_forward(
    py: Python<'_>,
    indices: &Bound<'_, PyAny>,
    weight: &PyTensor,
    bias: Option<&PyTensor>,
    num_groups: usize,
    mode: String,
    padding_idx: Option<usize>,
) -> PyResult<PyTensor> {
    let (raw_f32, shape) = ingest_f32_data(py, indices, None)?;
    let (batch, bag_len) = match shape.as_slice() {
        [b, l] if *b > 0 && *l > 0 => (*b, *l),
        [l] if *l > 0 => (1, *l),
        other => {
            return Err(PyValueError::new_err(format!(
                "GroupedEmbeddingBag expects non-empty 1D [bag_len] or 2D [batch, bag_len] indices, got shape {:?} ( >_< )",
                other
            )));
        }
    };
    let idx_i64: Vec<i64> = raw_f32
        .into_iter()
        .map(|v| {
            if !v.is_finite() || v < 0.0 {
                -1
            } else {
                v.round() as i64
            }
        })
        .collect();
    let w = weight.tensor()?;
    let b = bias.map(PyTensor::tensor).transpose()?;
    let geb = GroupedEmbeddingBag::from_weights(
        w,
        b,
        num_groups,
        EmbeddingBagMode::from_str_name(&mode)?,
        padding_idx,
    )?;
    Ok(PyTensor::from_tensor(
        geb.forward(&idx_i64, batch, bag_len)?,
    ))
}

#[pyfunction]
#[pyo3(signature = (in_features, out_features, num_routes, bias = true, dtype = "f32".to_string(), device = "auto".to_string(), seed = 42))]
pub fn init_routed_linear_params(
    in_features: usize,
    out_features: usize,
    num_routes: usize,
    bias: bool,
    dtype: String,
    device: String,
    seed: u64,
) -> PyResult<(PyTensor, Option<PyTensor>)> {
    let rl = RoutedLinear::new(
        in_features,
        out_features,
        num_routes,
        bias,
        parse_dtype(&dtype)?,
        parse_device(Some(&device))?,
        seed,
    )?;
    Ok((
        PyTensor::from_tensor(rl.weight),
        rl.bias.map(PyTensor::from_tensor),
    ))
}

#[pyfunction]
#[pyo3(signature = (x, weight, route_ids = None, bias = None))]
pub fn routed_linear_forward(
    py: Python<'_>,
    x: &PyTensor,
    weight: &PyTensor,
    route_ids: Option<&Bound<'_, PyAny>>,
    bias: Option<&PyTensor>,
) -> PyResult<PyTensor> {
    let xt = x.read_guard()?;
    let batch = match xt.shape.as_slice() {
        [b, _] => *b,
        [_] => 1,
        other => {
            return Err(PyValueError::new_err(format!(
                "RoutedLinear expects 1D or 2D input, got shape {:?} ( >_< )",
                other
            )));
        }
    };
    let routes = match route_ids {
        Some(obj) => ingest_usize_vec(py, obj)?,
        None => vec![0usize; batch],
    };
    let w = weight.tensor()?;
    let b = bias.map(PyTensor::tensor).transpose()?;
    let rl = RoutedLinear::from_weights(w, b)?;
    Ok(PyTensor::from_tensor(rl.forward(&xt, &routes)?))
}

#[pyfunction]
#[pyo3(signature = (x, p = 0.5, training = true, seed = 42))]
pub fn dropout_forward(
    x: &PyTensor,
    p: f32,
    training: bool,
    seed: u64,
) -> PyResult<(PyTensor, u64)> {
    let mut drop = Dropout::new(p, seed)?;
    drop.training = training;
    let xt = x.read_guard()?;
    let out = drop.forward(&xt)?;
    Ok((PyTensor::from_tensor(out), drop.seed))
}

#[pyfunction]
#[pyo3(signature = (x, max_len, d_model, offset = 0))]
pub fn positional_encoding_forward(
    x: &PyTensor,
    max_len: usize,
    d_model: usize,
    offset: usize,
) -> PyResult<PyTensor> {
    let pe = PositionalEncoding::new(max_len, d_model)?;
    let xt = x.read_guard()?;
    Ok(PyTensor::from_tensor(pe.forward(&xt, offset)?))
}

#[pyfunction]
#[pyo3(signature = (x, head_dim, max_seq_len, theta = 10000.0, offset = 0))]
pub fn rope_forward(
    x: &PyTensor,
    head_dim: usize,
    max_seq_len: usize,
    theta: f32,
    offset: usize,
) -> PyResult<PyTensor> {
    let rope = RoPE::new(head_dim, max_seq_len, theta)?;
    let xt = x.read_guard()?;
    Ok(PyTensor::from_tensor(rope.forward(&xt, offset)?))
}

#[pyfunction]
#[pyo3(signature = (q, k, v, causal = false, kv_offset = 0))]
pub fn sdpa_forward(
    py: Python<'_>,
    q: &PyTensor,
    k: &PyTensor,
    v: &PyTensor,
    causal: bool,
    kv_offset: usize,
) -> PyResult<PyTensor> {
    let out = py.detach(|| -> PyResult<Tensor> {
        let sdpa = ScaledDotProductAttention::new();
        with_three_tensors(q, k, v, |qt, kt, vt| {
            Ok(sdpa.forward(qt, kt, vt, causal, kv_offset)?)
        })
    })?;
    Ok(PyTensor::from_tensor(out))
}

#[pyfunction]
#[pyo3(signature = (pred, target, reduction = "mean".to_string()))]
pub fn mse_loss(pred: &PyTensor, target: &PyTensor, reduction: String) -> PyResult<PyTensor> {
    let loss_fn = MSELoss::new(parse_reduction(&reduction)?);
    with_two_tensors(pred, target, |pt, tt| {
        Ok(PyTensor::from_tensor(loss_fn.forward_tensor(pt, tt)?))
    })
}

#[pyfunction]
#[pyo3(signature = (logits, targets, label_smoothing = 0.0, ignore_index = None))]
pub fn cross_entropy_loss(
    py: Python<'_>,
    logits: &PyTensor,
    targets: &Bound<'_, PyAny>,
    label_smoothing: f32,
    ignore_index: Option<usize>,
) -> PyResult<PyTensor> {
    let tgt = ingest_usize_vec(py, targets)?;
    let loss_fn = CrossEntropyLoss::new(label_smoothing, ignore_index)?;
    let lt = logits.read_guard()?;
    Ok(PyTensor::from_tensor(loss_fn.forward_tensor(&lt, &tgt)?))
}

// =========================================================================
// STATEFUL LAYER & SEQUENCE BINDINGS
// =========================================================================

#[pyclass(
    name = "ResidualBlock",
    module = "ochreml._ochreml.nn",
    skip_from_py_object
)]
#[derive(Clone)]
pub struct PyResidualBlock {
    inner: Arc<RwLock<ResidualBlock>>,
}

#[pymethods]
impl PyResidualBlock {
    #[new]
    #[pyo3(signature = (in_channels, out_channels, stride = (1, 1), dtype = "f32".to_string(), device = "auto".to_string(), seed = 42))]
    pub fn new(
        in_channels: usize,
        out_channels: usize,
        stride: (usize, usize),
        dtype: String,
        device: String,
        seed: u64,
    ) -> PyResult<Self> {
        let rb = ResidualBlock::new(
            in_channels,
            out_channels,
            stride,
            parse_dtype(&dtype)?,
            parse_device(Some(&device))?,
            seed,
        )?;
        Ok(Self {
            inner: Arc::new(RwLock::new(rb)),
        })
    }

    pub fn forward(&self, x: &PyTensor) -> PyResult<PyTensor> {
        let mut guard = self
            .inner
            .write()
            .map_err(|_| PyValueError::new_err("ResidualBlock lock poisoned ( >_< )"))?;
        let xt = x.read_guard()?;
        Ok(PyTensor::from_tensor(guard.forward(&xt)?))
    }

    pub fn train(&self) -> PyResult<()> {
        self.inner
            .write()
            .map_err(|_| PyValueError::new_err("ResidualBlock lock poisoned ( >_< )"))?
            .train();
        Ok(())
    }

    pub fn eval(&self) -> PyResult<()> {
        self.inner
            .write()
            .map_err(|_| PyValueError::new_err("ResidualBlock lock poisoned ( >_< )"))?
            .eval();
        Ok(())
    }

    pub fn parameters(&self) -> PyResult<Vec<PyTensor>> {
        let guard = self
            .inner
            .read()
            .map_err(|_| PyValueError::new_err("ResidualBlock lock poisoned ( >_< )"))?;
        let owner: Arc<dyn ParamOwner> = Arc::clone(&self.inner) as Arc<dyn ParamOwner>;
        Ok(export_owned_params(owner, guard.parameters()))
    }
}

fn ingest_f32_3d(
    py: Python<'_>,
    obj: &Bound<'_, PyAny>,
    name: &str,
) -> PyResult<(Vec<f32>, usize, usize, usize)> {
    let (data, shape) = if let Ok(pt) = obj.extract::<PyRef<'_, PyTensor>>() {
        let g = pt.read_guard()?;
        (g.data.clone(), g.shape.clone())
    } else {
        ingest_f32_data(py, obj, None)?
    };
    if shape.len() != 3 {
        return Err(PyValueError::new_err(format!(
            "{name} expects a 3D [batch, seq_len, features] tensor or array, got shape {:?} ( >_< )",
            shape
        )));
    }
    Ok((data, shape[0], shape[1], shape[2]))
}

#[allow(clippy::too_many_arguments)]
fn run_seq_train_steps<T: Send + Sync>(
    py: Python<'_>,
    inner: &Arc<RwLock<T>>,
    x: &Bound<'_, PyAny>,
    target: &Bound<'_, PyAny>,
    steps: usize,
    lr: f32,
    weight_decay: f32,
    grad_clip: Option<f32>,
    name: &str,
    train_fn: impl FnOnce(
        &mut T,
        &[f32],
        &[f32],
        usize,
        usize,
        usize,
        f32,
        f32,
        Option<f32>,
    ) -> OchreResult<Vec<f32>>
    + Send,
) -> PyResult<Vec<f32>> {
    let (x_data, b, s, _) = ingest_f32_3d(py, x, &format!("{name}.train_steps x"))?;
    let (t_data, tb, ts, _) = ingest_f32_3d(py, target, &format!("{name}.train_steps target"))?;
    if tb != b || ts != s {
        return Err(PyValueError::new_err(format!(
            "{name}.train_steps batch/seq_len mismatch: x=({b}, {s}) vs target=({tb}, {ts}) ( >_< )"
        )));
    }
    let losses = py.detach(|| -> OchreResult<Vec<f32>> {
        let mut guard = inner
            .write()
            .map_err(|_| OchreError::General(format!("{name} lock poisoned ( >_< )")))?;
        train_fn(
            &mut guard,
            &x_data,
            &t_data,
            b,
            s,
            steps,
            lr,
            weight_decay,
            grad_clip,
        )
    })?;
    Ok(losses)
}

#[pyclass(name = "RNN", module = "ochreml._ochreml.nn", skip_from_py_object)]
#[derive(Clone)]
pub struct PyRNN {
    inner: Arc<RwLock<RNN>>,
}

#[pymethods]
impl PyRNN {
    #[new]
    #[pyo3(signature = (input_size, hidden_size, num_layers = 1, nonlinearity = "tanh".to_string(), bias = true, bidirectional = false, dtype = "f32".to_string(), device = "auto".to_string(), seed = 42))]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        input_size: usize,
        hidden_size: usize,
        num_layers: usize,
        nonlinearity: String,
        bias: bool,
        bidirectional: bool,
        dtype: String,
        device: String,
        seed: u64,
    ) -> PyResult<Self> {
        let rnn = RNN::new(
            input_size,
            hidden_size,
            num_layers,
            parse_nonlinearity(&nonlinearity)?,
            bias,
            bidirectional,
            parse_dtype(&dtype)?,
            parse_device(Some(&device))?,
            seed,
        )?;
        Ok(Self {
            inner: Arc::new(RwLock::new(rnn)),
        })
    }

    #[pyo3(signature = (input, h0 = None))]
    pub fn forward(
        &self,
        py: Python<'_>,
        input: &PyTensor,
        h0: Option<&PyTensor>,
    ) -> PyResult<(PyTensor, PyTensor)> {
        #[cfg(feature = "cuda-dynamic")]
        if !is_grad_enabled() && h0.is_none() {
            let vram_res = py.detach(|| -> PyResult<Option<(PyTensor, PyTensor)>> {
                let guard = self
                    .inner
                    .read()
                    .map_err(|_| PyValueError::new_err("RNN lock poisoned ( >_< )"))?;
                let inp_g = input
                    .inner
                    .read()
                    .map_err(|_| PyValueError::new_err("Tensor lock poisoned ( >_< )"))?;
                let x_vram = input.vram.as_ref().map(|s| &s.buf);
                if let Some(res) = guard.forward_cuda_vram(&inp_g.data, &inp_g.shape, x_vram) {
                    let (gpu_id, out_shape, hn_shape, d_out, d_hn) = res?;
                    let dt = guard.dtype;
                    let dev = guard.device.clone();
                    return Ok(Some((
                        PyTensor::from_cuda_vram(out_shape, dt, dev.clone(), gpu_id, d_out),
                        PyTensor::from_cuda_vram(hn_shape, dt, dev, gpu_id, d_hn),
                    )));
                }
                Ok(None)
            })?;
            if let Some(pair) = vram_res {
                return Ok(pair);
            }
        }
        let (out, hn) = py.detach(|| -> PyResult<(Tensor, Tensor)> {
            let guard = self
                .inner
                .read()
                .map_err(|_| PyValueError::new_err("RNN lock poisoned ( >_< )"))?;
            with_tensor_and_opt(input, h0, |inp, h0_ref| {
                let (out, hn) = guard.forward(inp, h0_ref)?;
                Ok((out, hn))
            })
        })?;
        Ok((PyTensor::from_tensor(out), PyTensor::from_tensor(hn)))
    }

    #[pyo3(signature = (x, target, steps = 1, lr = 1e-3, weight_decay = 0.0, grad_clip = None))]
    #[allow(clippy::too_many_arguments)]
    pub fn train_steps(
        &mut self,
        py: Python<'_>,
        x: &Bound<'_, PyAny>,
        target: &Bound<'_, PyAny>,
        steps: usize,
        lr: f32,
        weight_decay: f32,
        grad_clip: Option<f32>,
    ) -> PyResult<Vec<f32>> {
        run_seq_train_steps(
            py,
            &self.inner,
            x,
            target,
            steps,
            lr,
            weight_decay,
            grad_clip,
            "RNN",
            |m, xd, td, b, s, st, l, wd, gc| m.train_steps(xd, td, b, s, st, l, wd, gc),
        )
    }

    pub fn parameters(&self) -> PyResult<Vec<PyTensor>> {
        let guard = self
            .inner
            .read()
            .map_err(|_| PyValueError::new_err("RNN lock poisoned ( >_< )"))?;
        let owner: Arc<dyn ParamOwner> = Arc::clone(&self.inner) as Arc<dyn ParamOwner>;
        Ok(export_owned_params(owner, guard.parameters()))
    }
}

#[pyclass(name = "GRU", module = "ochreml._ochreml.nn", skip_from_py_object)]
#[derive(Clone)]
pub struct PyGRU {
    inner: Arc<RwLock<GRU>>,
}

#[pymethods]
impl PyGRU {
    #[new]
    #[pyo3(signature = (input_size, hidden_size, num_layers = 1, bias = true, bidirectional = false, dtype = "f32".to_string(), device = "auto".to_string(), seed = 42))]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        input_size: usize,
        hidden_size: usize,
        num_layers: usize,
        bias: bool,
        bidirectional: bool,
        dtype: String,
        device: String,
        seed: u64,
    ) -> PyResult<Self> {
        let gru = GRU::new(
            input_size,
            hidden_size,
            num_layers,
            bias,
            bidirectional,
            parse_dtype(&dtype)?,
            parse_device(Some(&device))?,
            seed,
        )?;
        Ok(Self {
            inner: Arc::new(RwLock::new(gru)),
        })
    }

    #[pyo3(signature = (input, h0 = None))]
    pub fn forward(
        &self,
        py: Python<'_>,
        input: &PyTensor,
        h0: Option<&PyTensor>,
    ) -> PyResult<(PyTensor, PyTensor)> {
        #[cfg(feature = "cuda-dynamic")]
        if !is_grad_enabled() && h0.is_none() {
            let vram_res = py.detach(|| -> PyResult<Option<(PyTensor, PyTensor)>> {
                let guard = self
                    .inner
                    .read()
                    .map_err(|_| PyValueError::new_err("GRU lock poisoned ( >_< )"))?;
                let inp_g = input
                    .inner
                    .read()
                    .map_err(|_| PyValueError::new_err("Tensor lock poisoned ( >_< )"))?;
                let x_vram = input.vram.as_ref().map(|s| &s.buf);
                if let Some(res) = guard.forward_cuda_vram(&inp_g.data, &inp_g.shape, x_vram) {
                    let (gpu_id, out_shape, hn_shape, d_out, d_hn) = res?;
                    let dt = guard.dtype;
                    let dev = guard.device.clone();
                    return Ok(Some((
                        PyTensor::from_cuda_vram(out_shape, dt, dev.clone(), gpu_id, d_out),
                        PyTensor::from_cuda_vram(hn_shape, dt, dev, gpu_id, d_hn),
                    )));
                }
                Ok(None)
            })?;
            if let Some(pair) = vram_res {
                return Ok(pair);
            }
        }
        let (out, hn) = py.detach(|| -> PyResult<(Tensor, Tensor)> {
            let guard = self
                .inner
                .read()
                .map_err(|_| PyValueError::new_err("GRU lock poisoned ( >_< )"))?;
            with_tensor_and_opt(input, h0, |inp, h0_ref| {
                let (out, hn) = guard.forward(inp, h0_ref)?;
                Ok((out, hn))
            })
        })?;
        Ok((PyTensor::from_tensor(out), PyTensor::from_tensor(hn)))
    }

    #[pyo3(signature = (x, target, steps = 1, lr = 1e-3, weight_decay = 0.0, grad_clip = None))]
    #[allow(clippy::too_many_arguments)]
    pub fn train_steps(
        &mut self,
        py: Python<'_>,
        x: &Bound<'_, PyAny>,
        target: &Bound<'_, PyAny>,
        steps: usize,
        lr: f32,
        weight_decay: f32,
        grad_clip: Option<f32>,
    ) -> PyResult<Vec<f32>> {
        run_seq_train_steps(
            py,
            &self.inner,
            x,
            target,
            steps,
            lr,
            weight_decay,
            grad_clip,
            "GRU",
            |m, xd, td, b, s, st, l, wd, gc| m.train_steps(xd, td, b, s, st, l, wd, gc),
        )
    }

    pub fn parameters(&self) -> PyResult<Vec<PyTensor>> {
        let guard = self
            .inner
            .read()
            .map_err(|_| PyValueError::new_err("GRU lock poisoned ( >_< )"))?;
        let owner: Arc<dyn ParamOwner> = Arc::clone(&self.inner) as Arc<dyn ParamOwner>;
        Ok(export_owned_params(owner, guard.parameters()))
    }
}

#[pyclass(name = "LSTM", module = "ochreml._ochreml.nn", skip_from_py_object)]
#[derive(Clone)]
pub struct PyLSTM {
    inner: Arc<RwLock<LSTM>>,
}

#[pymethods]
impl PyLSTM {
    #[new]
    #[pyo3(signature = (input_size, hidden_size, num_layers = 1, bias = true, bidirectional = false, dtype = "f32".to_string(), device = "auto".to_string(), seed = 42))]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        input_size: usize,
        hidden_size: usize,
        num_layers: usize,
        bias: bool,
        bidirectional: bool,
        dtype: String,
        device: String,
        seed: u64,
    ) -> PyResult<Self> {
        let lstm = LSTM::new(
            input_size,
            hidden_size,
            num_layers,
            bias,
            bidirectional,
            parse_dtype(&dtype)?,
            parse_device(Some(&device))?,
            seed,
        )?;
        Ok(Self {
            inner: Arc::new(RwLock::new(lstm)),
        })
    }

    #[pyo3(signature = (input, h0 = None, c0 = None))]
    pub fn forward(
        &self,
        py: Python<'_>,
        input: &PyTensor,
        h0: Option<&PyTensor>,
        c0: Option<&PyTensor>,
    ) -> PyResult<(PyTensor, (PyTensor, PyTensor))> {
        #[cfg(feature = "cuda-dynamic")]
        if !is_grad_enabled() && h0.is_none() && c0.is_none() {
            let vram_res =
                py.detach(|| -> PyResult<Option<(PyTensor, (PyTensor, PyTensor))>> {
                    let guard = self
                        .inner
                        .read()
                        .map_err(|_| PyValueError::new_err("LSTM lock poisoned ( >_< )"))?;
                    let inp_g = input
                        .inner
                        .read()
                        .map_err(|_| PyValueError::new_err("Tensor lock poisoned ( >_< )"))?;
                    let x_vram = input.vram.as_ref().map(|s| &s.buf);
                    if let Some(res) = guard.forward_cuda_vram(&inp_g.data, &inp_g.shape, x_vram) {
                        let (gpu_id, out_shape, state_shape, d_out, d_hn, d_cn) = res?;
                        let dt = guard.dtype;
                        let dev = guard.device.clone();
                        return Ok(Some((
                            PyTensor::from_cuda_vram(out_shape, dt, dev.clone(), gpu_id, d_out),
                            (
                                PyTensor::from_cuda_vram(
                                    state_shape.clone(),
                                    dt,
                                    dev.clone(),
                                    gpu_id,
                                    d_hn,
                                ),
                                PyTensor::from_cuda_vram(state_shape, dt, dev, gpu_id, d_cn),
                            ),
                        )));
                    }
                    Ok(None)
                })?;
            if let Some(res_tuple) = vram_res {
                return Ok(res_tuple);
            }
        }
        #[cfg(feature = "cuda-dynamic")]
        if !is_grad_enabled() && h0.is_none() && c0.is_none() {
            let vram_res =
                py.detach(|| -> PyResult<Option<(PyTensor, (PyTensor, PyTensor))>> {
                    let guard = self
                        .inner
                        .read()
                        .map_err(|_| PyValueError::new_err("LSTM lock poisoned ( >_< )"))?;
                    let inp_g = input
                        .inner
                        .read()
                        .map_err(|_| PyValueError::new_err("Tensor lock poisoned ( >_< )"))?;
                    let x_vram = input.vram.as_ref().map(|s| &s.buf);
                    if let Some(res) = guard.forward_cuda_vram(&inp_g.data, &inp_g.shape, x_vram) {
                        let (gpu_id, out_shape, state_shape, d_out, d_hn, d_cn) = res?;
                        let dt = guard.dtype;
                        let dev = guard.device.clone();
                        return Ok(Some((
                            PyTensor::from_cuda_vram(out_shape, dt, dev.clone(), gpu_id, d_out),
                            (
                                PyTensor::from_cuda_vram(
                                    state_shape.clone(),
                                    dt,
                                    dev.clone(),
                                    gpu_id,
                                    d_hn,
                                ),
                                PyTensor::from_cuda_vram(state_shape, dt, dev, gpu_id, d_cn),
                            ),
                        )));
                    }
                    Ok(None)
                })?;
            if let Some(res_tuple) = vram_res {
                return Ok(res_tuple);
            }
        }
        let (out, (hn, cn)) = py.detach(|| -> PyResult<(Tensor, (Tensor, Tensor))> {
            let guard = self
                .inner
                .read()
                .map_err(|_| PyValueError::new_err("LSTM lock poisoned ( >_< )"))?;
            match (h0, c0) {
                (Some(h), Some(c)) => with_three_tensors(input, h, c, |inp, ht, ct| {
                    let (out, (hn, cn)) = guard.forward(inp, Some((ht, ct)))?;
                    Ok((out, (hn, cn)))
                }),
                (None, None) => {
                    let inp = input.read_guard()?;
                    let (out, (hn, cn)) = guard.forward(&inp, None)?;
                    Ok((out, (hn, cn)))
                }
                _ => Err(PyValueError::new_err(
                    "LSTM forward requires both h0 and c0 when state is provided ( >_< )",
                )),
            }
        })?;
        Ok((
            PyTensor::from_tensor(out),
            (PyTensor::from_tensor(hn), PyTensor::from_tensor(cn)),
        ))
    }

    #[pyo3(signature = (x, target, steps = 1, lr = 1e-3, weight_decay = 0.0, grad_clip = None))]
    #[allow(clippy::too_many_arguments)]
    pub fn train_steps(
        &mut self,
        py: Python<'_>,
        x: &Bound<'_, PyAny>,
        target: &Bound<'_, PyAny>,
        steps: usize,
        lr: f32,
        weight_decay: f32,
        grad_clip: Option<f32>,
    ) -> PyResult<Vec<f32>> {
        run_seq_train_steps(
            py,
            &self.inner,
            x,
            target,
            steps,
            lr,
            weight_decay,
            grad_clip,
            "LSTM",
            |m, xd, td, b, s, st, l, wd, gc| m.train_steps(xd, td, b, s, st, l, wd, gc),
        )
    }

    pub fn parameters(&self) -> PyResult<Vec<PyTensor>> {
        let guard = self
            .inner
            .read()
            .map_err(|_| PyValueError::new_err("LSTM lock poisoned ( >_< )"))?;
        let owner: Arc<dyn ParamOwner> = Arc::clone(&self.inner) as Arc<dyn ParamOwner>;
        Ok(export_owned_params(owner, guard.parameters()))
    }
}

#[pyclass(name = "KVCache", module = "ochreml._ochreml.nn", skip_from_py_object)]
#[derive(Clone)]
pub struct PyKVCache {
    inner: KVCache,
}

#[pymethods]
impl PyKVCache {
    #[new]
    #[pyo3(signature = (batch, num_kv_heads, max_seq_len, head_dim, dtype = "f32".to_string()))]
    pub fn new(
        batch: usize,
        num_kv_heads: usize,
        max_seq_len: usize,
        head_dim: usize,
        dtype: String,
    ) -> PyResult<Self> {
        let kv_dt = parse_kv_dtype(&dtype)?;
        Ok(Self {
            inner: KVCache::new_with_dtype(batch, num_kv_heads, max_seq_len, head_dim, kv_dt)?,
        })
    }

    pub fn reset(&mut self) {
        self.inner.reset();
    }

    pub fn cur_len(&self) -> usize {
        self.inner.cur_len
    }

    pub fn byte_len(&self) -> usize {
        self.inner.byte_len()
    }

    #[getter]
    pub fn dtype(&self) -> &'static str {
        kv_dtype_str(self.inner.kv_dtype)
    }

    #[getter]
    pub fn batch(&self) -> usize {
        self.inner.batch
    }

    #[getter]
    pub fn num_kv_heads(&self) -> usize {
        self.inner.num_kv_heads
    }

    #[getter]
    pub fn max_seq_len(&self) -> usize {
        self.inner.max_seq_len
    }

    #[getter]
    pub fn head_dim(&self) -> usize {
        self.inner.head_dim
    }
}

#[pyclass(
    name = "MultiHeadAttention",
    module = "ochreml._ochreml.nn",
    skip_from_py_object
)]
#[derive(Clone)]
pub struct PyMultiHeadAttention {
    inner: Arc<RwLock<MultiHeadAttention>>,
}

#[pymethods]
impl PyMultiHeadAttention {
    #[new]
    #[pyo3(signature = (d_model, num_heads, num_kv_heads = None, bias = true, causal = false, use_rope = false, max_seq_len = 2048, rope_theta = 10000.0, dtype = "f32".to_string(), device = "auto".to_string(), seed = 42))]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        d_model: usize,
        num_heads: usize,
        num_kv_heads: Option<usize>,
        bias: bool,
        causal: bool,
        use_rope: bool,
        max_seq_len: usize,
        rope_theta: f32,
        dtype: String,
        device: String,
        seed: u64,
    ) -> PyResult<Self> {
        if num_heads == 0 || !d_model.is_multiple_of(num_heads) {
            return Err(PyValueError::new_err(
                "d_model must be divisible by num_heads > 0 ( >_< )",
            ));
        }
        let rope = if use_rope {
            Some(RoPE::new(d_model / num_heads, max_seq_len, rope_theta)?)
        } else {
            None
        };
        let mha = MultiHeadAttention::new(
            d_model,
            num_heads,
            num_kv_heads.unwrap_or(num_heads),
            bias,
            causal,
            rope,
            parse_dtype(&dtype)?,
            parse_device(Some(&device))?,
            seed,
        )?;
        Ok(Self {
            inner: Arc::new(RwLock::new(mha)),
        })
    }

    #[pyo3(signature = (q, k, v, kv_cache = None))]
    pub fn forward(
        &self,
        q: &PyTensor,
        k: &PyTensor,
        v: &PyTensor,
        mut kv_cache: Option<PyRefMut<'_, PyKVCache>>,
    ) -> PyResult<PyTensor> {
        let guard = self
            .inner
            .read()
            .map_err(|_| PyValueError::new_err("MultiHeadAttention lock poisoned ( >_< )"))?;
        let cache_ref = kv_cache.as_deref_mut().map(|c| &mut c.inner);
        with_three_tensors(q, k, v, |qt, kt, vt| {
            Ok(PyTensor::from_tensor(guard.forward(qt, kt, vt, cache_ref)?))
        })
    }

    pub fn parameters(&self) -> PyResult<Vec<PyTensor>> {
        let guard = self
            .inner
            .read()
            .map_err(|_| PyValueError::new_err("MultiHeadAttention lock poisoned ( >_< )"))?;
        let owner: Arc<dyn ParamOwner> = Arc::clone(&self.inner) as Arc<dyn ParamOwner>;
        Ok(export_owned_params(owner, guard.parameters()))
    }
}

#[pyclass(name = "SwiGLU", module = "ochreml._ochreml.nn", skip_from_py_object)]
#[derive(Clone)]
pub struct PySwiGLU {
    inner: Arc<RwLock<SwiGLU>>,
}

#[pymethods]
impl PySwiGLU {
    #[new]
    #[pyo3(signature = (d_model, hidden_dim, bias = false, dtype = "f32".to_string(), device = "auto".to_string(), seed = 42))]
    pub fn new(
        d_model: usize,
        hidden_dim: usize,
        bias: bool,
        dtype: String,
        device: String,
        seed: u64,
    ) -> PyResult<Self> {
        let sg = SwiGLU::new(
            d_model,
            hidden_dim,
            bias,
            parse_dtype(&dtype)?,
            parse_device(Some(&device))?,
            seed,
        )?;
        Ok(Self {
            inner: Arc::new(RwLock::new(sg)),
        })
    }

    pub fn forward(&self, x: &PyTensor) -> PyResult<PyTensor> {
        let guard = self
            .inner
            .read()
            .map_err(|_| PyValueError::new_err("SwiGLU lock poisoned ( >_< )"))?;
        let xt = x.read_guard()?;
        Ok(PyTensor::from_tensor(guard.forward(&xt)?))
    }

    pub fn parameters(&self) -> PyResult<Vec<PyTensor>> {
        let guard = self
            .inner
            .read()
            .map_err(|_| PyValueError::new_err("SwiGLU lock poisoned ( >_< )"))?;
        let owner: Arc<dyn ParamOwner> = Arc::clone(&self.inner) as Arc<dyn ParamOwner>;
        Ok(export_owned_params(owner, guard.parameters()))
    }
}

#[pyclass(
    name = "FeedForward",
    module = "ochreml._ochreml.nn",
    skip_from_py_object
)]
#[derive(Clone)]
pub struct PyFeedForward {
    inner: Arc<RwLock<FeedForward>>,
}

#[pymethods]
impl PyFeedForward {
    #[new]
    #[pyo3(signature = (d_model, d_ff, bias = true, dtype = "f32".to_string(), device = "auto".to_string(), seed = 42))]
    pub fn new(
        d_model: usize,
        d_ff: usize,
        bias: bool,
        dtype: String,
        device: String,
        seed: u64,
    ) -> PyResult<Self> {
        let ff = FeedForward::new(
            d_model,
            d_ff,
            bias,
            parse_dtype(&dtype)?,
            parse_device(Some(&device))?,
            seed,
        )?;
        Ok(Self {
            inner: Arc::new(RwLock::new(ff)),
        })
    }

    pub fn forward(&self, x: &PyTensor) -> PyResult<PyTensor> {
        let guard = self
            .inner
            .read()
            .map_err(|_| PyValueError::new_err("FeedForward lock poisoned ( >_< )"))?;
        let xt = x.read_guard()?;
        Ok(PyTensor::from_tensor(guard.forward(&xt)?))
    }

    pub fn parameters(&self) -> PyResult<Vec<PyTensor>> {
        let guard = self
            .inner
            .read()
            .map_err(|_| PyValueError::new_err("FeedForward lock poisoned ( >_< )"))?;
        let owner: Arc<dyn ParamOwner> = Arc::clone(&self.inner) as Arc<dyn ParamOwner>;
        Ok(export_owned_params(owner, guard.parameters()))
    }
}

#[pyclass(
    name = "TransformerEncoderLayer",
    module = "ochreml._ochreml.nn",
    skip_from_py_object
)]
#[derive(Clone)]
pub struct PyTransformerEncoderLayer {
    inner: Arc<RwLock<TransformerEncoderLayer>>,
}

#[pymethods]
impl PyTransformerEncoderLayer {
    #[new]
    #[pyo3(signature = (d_model, num_heads, d_ff, eps = 1e-5, pre_norm = true, bias = true, dtype = "f32".to_string(), device = "auto".to_string(), seed = 42))]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        d_model: usize,
        num_heads: usize,
        d_ff: usize,
        eps: f32,
        pre_norm: bool,
        bias: bool,
        dtype: String,
        device: String,
        seed: u64,
    ) -> PyResult<Self> {
        let layer = TransformerEncoderLayer::new(
            d_model,
            num_heads,
            d_ff,
            eps,
            pre_norm,
            bias,
            parse_dtype(&dtype)?,
            parse_device(Some(&device))?,
            seed,
        )?;
        Ok(Self {
            inner: Arc::new(RwLock::new(layer)),
        })
    }

    pub fn forward(&self, x: &PyTensor) -> PyResult<PyTensor> {
        let guard = self
            .inner
            .read()
            .map_err(|_| PyValueError::new_err("TransformerEncoderLayer lock poisoned ( >_< )"))?;
        let xt = x.read_guard()?;
        Ok(PyTensor::from_tensor(guard.forward(&xt)?))
    }

    pub fn parameters(&self) -> PyResult<Vec<PyTensor>> {
        let guard = self
            .inner
            .read()
            .map_err(|_| PyValueError::new_err("TransformerEncoderLayer lock poisoned ( >_< )"))?;
        let owner: Arc<dyn ParamOwner> = Arc::clone(&self.inner) as Arc<dyn ParamOwner>;
        Ok(export_owned_params(owner, guard.parameters()))
    }
}

#[pyclass(
    name = "TransformerEncoder",
    module = "ochreml._ochreml.nn",
    skip_from_py_object
)]
#[derive(Clone)]
pub struct PyTransformerEncoder {
    inner: Arc<RwLock<TransformerEncoder>>,
}

#[pymethods]
impl PyTransformerEncoder {
    #[new]
    #[pyo3(signature = (num_layers, d_model, num_heads, d_ff, eps = 1e-5, pre_norm = true, bias = true, dtype = "f32".to_string(), device = "auto".to_string(), seed = 42))]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        num_layers: usize,
        d_model: usize,
        num_heads: usize,
        d_ff: usize,
        eps: f32,
        pre_norm: bool,
        bias: bool,
        dtype: String,
        device: String,
        seed: u64,
    ) -> PyResult<Self> {
        let enc = TransformerEncoder::new(
            num_layers,
            d_model,
            num_heads,
            d_ff,
            eps,
            pre_norm,
            bias,
            parse_dtype(&dtype)?,
            parse_device(Some(&device))?,
            seed,
        )?;
        Ok(Self {
            inner: Arc::new(RwLock::new(enc)),
        })
    }

    pub fn forward(&self, x: &PyTensor) -> PyResult<PyTensor> {
        let guard = self
            .inner
            .read()
            .map_err(|_| PyValueError::new_err("TransformerEncoder lock poisoned ( >_< )"))?;
        let xt = x.read_guard()?;
        Ok(PyTensor::from_tensor(guard.forward(&xt)?))
    }

    pub fn parameters(&self) -> PyResult<Vec<PyTensor>> {
        let guard = self
            .inner
            .read()
            .map_err(|_| PyValueError::new_err("TransformerEncoder lock poisoned ( >_< )"))?;
        let owner: Arc<dyn ParamOwner> = Arc::clone(&self.inner) as Arc<dyn ParamOwner>;
        Ok(export_owned_params(owner, guard.parameters()))
    }
}

#[pyclass(
    name = "TransformerDecoderLayer",
    module = "ochreml._ochreml.nn",
    skip_from_py_object
)]
#[derive(Clone)]
pub struct PyTransformerDecoderLayer {
    inner: Arc<RwLock<TransformerDecoderLayer>>,
}

#[pymethods]
impl PyTransformerDecoderLayer {
    #[new]
    #[pyo3(signature = (d_model, num_heads, d_ff, eps = 1e-5, with_cross_attn = true, use_swiglu = false, pre_norm = true, bias = true, dtype = "f32".to_string(), device = "auto".to_string(), seed = 42))]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        d_model: usize,
        num_heads: usize,
        d_ff: usize,
        eps: f32,
        with_cross_attn: bool,
        use_swiglu: bool,
        pre_norm: bool,
        bias: bool,
        dtype: String,
        device: String,
        seed: u64,
    ) -> PyResult<Self> {
        let layer = TransformerDecoderLayer::new(
            d_model,
            num_heads,
            d_ff,
            eps,
            with_cross_attn,
            use_swiglu,
            pre_norm,
            bias,
            parse_dtype(&dtype)?,
            parse_device(Some(&device))?,
            seed,
        )?;
        Ok(Self {
            inner: Arc::new(RwLock::new(layer)),
        })
    }

    #[pyo3(signature = (x, memory = None, kv_cache = None))]
    pub fn forward(
        &self,
        x: &PyTensor,
        memory: Option<&PyTensor>,
        mut kv_cache: Option<PyRefMut<'_, PyKVCache>>,
    ) -> PyResult<PyTensor> {
        let guard = self
            .inner
            .read()
            .map_err(|_| PyValueError::new_err("TransformerDecoderLayer lock poisoned ( >_< )"))?;
        let cache_ref = kv_cache.as_deref_mut().map(|c| &mut c.inner);
        with_tensor_and_opt(x, memory, |xt, mem_ref| {
            Ok(PyTensor::from_tensor(
                guard.forward(xt, mem_ref, cache_ref)?,
            ))
        })
    }

    pub fn parameters(&self) -> PyResult<Vec<PyTensor>> {
        let guard = self
            .inner
            .read()
            .map_err(|_| PyValueError::new_err("TransformerDecoderLayer lock poisoned ( >_< )"))?;
        let owner: Arc<dyn ParamOwner> = Arc::clone(&self.inner) as Arc<dyn ParamOwner>;
        Ok(export_owned_params(owner, guard.parameters()))
    }
}

#[pyclass(
    name = "TransformerDecoder",
    module = "ochreml._ochreml.nn",
    skip_from_py_object
)]
#[derive(Clone)]
pub struct PyTransformerDecoder {
    inner: Arc<RwLock<TransformerDecoder>>,
}

#[pymethods]
impl PyTransformerDecoder {
    #[new]
    #[pyo3(signature = (num_layers, d_model, num_heads, d_ff, eps = 1e-5, with_cross_attn = true, use_swiglu = false, pre_norm = true, bias = true, dtype = "f32".to_string(), device = "auto".to_string(), seed = 42))]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        num_layers: usize,
        d_model: usize,
        num_heads: usize,
        d_ff: usize,
        eps: f32,
        with_cross_attn: bool,
        use_swiglu: bool,
        pre_norm: bool,
        bias: bool,
        dtype: String,
        device: String,
        seed: u64,
    ) -> PyResult<Self> {
        let dec = TransformerDecoder::new(
            num_layers,
            d_model,
            num_heads,
            d_ff,
            eps,
            with_cross_attn,
            use_swiglu,
            pre_norm,
            bias,
            parse_dtype(&dtype)?,
            parse_device(Some(&device))?,
            seed,
        )?;
        Ok(Self {
            inner: Arc::new(RwLock::new(dec)),
        })
    }

    #[pyo3(signature = (x, memory = None, kv_caches = None))]
    pub fn forward(
        &self,
        x: &PyTensor,
        memory: Option<&PyTensor>,
        kv_caches: Option<Vec<PyRefMut<'_, PyKVCache>>>,
    ) -> PyResult<PyTensor> {
        let guard = self
            .inner
            .read()
            .map_err(|_| PyValueError::new_err("TransformerDecoder lock poisoned ( >_< )"))?;
        with_tensor_and_opt(x, memory, |xt, mem_ref| {
            let out = match kv_caches {
                Some(mut caches) => {
                    let mut raw_caches: Vec<KVCache> =
                        caches.iter().map(|c| c.inner.clone()).collect();
                    let res = guard.forward(xt, mem_ref, Some(&mut raw_caches))?;
                    for (py_c, updated) in caches.iter_mut().zip(raw_caches) {
                        py_c.inner = updated;
                    }
                    res
                }
                None => guard.forward(xt, mem_ref, None)?,
            };
            Ok(PyTensor::from_tensor(out))
        })
    }

    pub fn parameters(&self) -> PyResult<Vec<PyTensor>> {
        let guard = self
            .inner
            .read()
            .map_err(|_| PyValueError::new_err("TransformerDecoder lock poisoned ( >_< )"))?;
        let owner: Arc<dyn ParamOwner> = Arc::clone(&self.inner) as Arc<dyn ParamOwner>;
        Ok(export_owned_params(owner, guard.parameters()))
    }
}

// =========================================================================
// SEQUENTIAL TRAINER & PERSISTENCE (TAG 100)
// =========================================================================

#[pyclass(
    name = "Sequential",
    module = "ochreml._ochreml.nn",
    skip_from_py_object
)]
#[derive(Clone)]
pub struct PySequential {
    inner: Sequential,
}

#[pymethods]
impl PySequential {
    #[new]
    #[pyo3(signature = (dtype = "f32".to_string(), device = "auto".to_string()))]
    pub fn new(dtype: String, device: String) -> PyResult<Self> {
        let dt = parse_dtype(&dtype)?;
        let dev = parse_device(Some(&device))?;
        Ok(Self {
            inner: Sequential::new(Vec::new(), dt, dev),
        })
    }

    #[pyo3(signature = (in_features, out_features, bias = true, seed = None))]
    pub fn add_linear(
        &mut self,
        in_features: usize,
        out_features: usize,
        bias: bool,
        seed: Option<u64>,
    ) -> PyResult<()> {
        let s = seed.unwrap_or(42 + self.inner.layers.len() as u64);
        let lin = Linear::new(
            in_features,
            out_features,
            bias,
            self.inner.dtype,
            self.inner.device.clone(),
            s,
        )?;
        self.inner.layers.push(SequentialLayer::Linear(lin));
        Ok(())
    }

    pub fn add_relu(&mut self) {
        self.inner.layers.push(SequentialLayer::ReLU);
    }

    pub fn add_sigmoid(&mut self) {
        self.inner.layers.push(SequentialLayer::Sigmoid);
    }

    pub fn add_tanh(&mut self) {
        self.inner.layers.push(SequentialLayer::Tanh);
    }

    pub fn add_gelu(&mut self) {
        self.inner.layers.push(SequentialLayer::GELU);
    }

    pub fn add_silu(&mut self) {
        self.inner.layers.push(SequentialLayer::SiLU);
    }

    pub fn add_crelu(&mut self) {
        self.inner.layers.push(SequentialLayer::CReLU);
    }

    pub fn add_screlu(&mut self) {
        self.inner.layers.push(SequentialLayer::SCReLU);
    }

    #[pyo3(signature = (num_embeddings, embedding_dim, mode = "sum".to_string(), padding_idx = None, bias = false, seed = None))]
    pub fn add_embedding_bag(
        &mut self,
        num_embeddings: usize,
        embedding_dim: usize,
        mode: String,
        padding_idx: Option<usize>,
        bias: bool,
        seed: Option<u64>,
    ) -> PyResult<()> {
        let s = seed.unwrap_or(252 + self.inner.layers.len() as u64);
        let eb = EmbeddingBag::new(
            num_embeddings,
            embedding_dim,
            EmbeddingBagMode::from_str_name(&mode)?,
            padding_idx,
            bias,
            self.inner.dtype,
            self.inner.device.clone(),
            s,
        )?;
        self.inner.layers.push(SequentialLayer::EmbeddingBag(eb));
        Ok(())
    }

    #[pyo3(signature = (num_embeddings, embedding_dim, num_groups = 2, mode = "sum".to_string(), padding_idx = None, bias = false, seed = None))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_grouped_embedding_bag(
        &mut self,
        num_embeddings: usize,
        embedding_dim: usize,
        num_groups: usize,
        mode: String,
        padding_idx: Option<usize>,
        bias: bool,
        seed: Option<u64>,
    ) -> PyResult<()> {
        let s = seed.unwrap_or(262 + self.inner.layers.len() as u64);
        let geb = GroupedEmbeddingBag::new(
            num_embeddings,
            embedding_dim,
            num_groups,
            EmbeddingBagMode::from_str_name(&mode)?,
            padding_idx,
            bias,
            self.inner.dtype,
            self.inner.device.clone(),
            s,
        )?;
        self.inner
            .layers
            .push(SequentialLayer::GroupedEmbeddingBag(geb));
        Ok(())
    }

    #[pyo3(signature = (in_features, out_features, num_routes, bias = true, seed = None))]
    pub fn add_routed_linear(
        &mut self,
        in_features: usize,
        out_features: usize,
        num_routes: usize,
        bias: bool,
        seed: Option<u64>,
    ) -> PyResult<()> {
        let s = seed.unwrap_or(272 + self.inner.layers.len() as u64);
        let rl = RoutedLinear::new(
            in_features,
            out_features,
            num_routes,
            bias,
            self.inner.dtype,
            self.inner.device.clone(),
            s,
        )?;
        self.inner.layers.push(SequentialLayer::RoutedLinear(rl));
        Ok(())
    }

    pub fn reset_optimizer_state(&mut self) {
        self.inner.reset_optimizer_state();
    }

    #[pyo3(signature = (p = 0.5, seed = None))]
    pub fn add_dropout(&mut self, p: f32, seed: Option<u64>) -> PyResult<()> {
        let s = seed.unwrap_or(101 + self.inner.layers.len() as u64);
        self.inner
            .layers
            .push(SequentialLayer::Dropout(Dropout::new(p, s)?));
        Ok(())
    }

    #[pyo3(signature = (num_embeddings, embedding_dim, seed = None))]
    pub fn add_embedding(
        &mut self,
        num_embeddings: usize,
        embedding_dim: usize,
        seed: Option<u64>,
    ) -> PyResult<()> {
        let s = seed.unwrap_or(202 + self.inner.layers.len() as u64);
        let emb = Embedding::new(
            num_embeddings,
            embedding_dim,
            self.inner.dtype,
            self.inner.device.clone(),
            s,
        )?;
        self.inner.layers.push(SequentialLayer::Embedding(emb));
        Ok(())
    }

    #[pyo3(signature = (normalized_shape, eps = 1e-5, elementwise_affine = true))]
    pub fn add_layernorm(
        &mut self,
        normalized_shape: usize,
        eps: f32,
        elementwise_affine: bool,
    ) -> PyResult<()> {
        let ln = LayerNorm::new(
            normalized_shape,
            eps,
            elementwise_affine,
            self.inner.dtype,
            self.inner.device.clone(),
        )?;
        self.inner.layers.push(SequentialLayer::LayerNorm(ln));
        Ok(())
    }

    #[pyo3(signature = (normalized_shape, eps = 1e-5))]
    pub fn add_rmsnorm(&mut self, normalized_shape: usize, eps: f32) -> PyResult<()> {
        let rn = RMSNorm::new(
            normalized_shape,
            eps,
            self.inner.dtype,
            self.inner.device.clone(),
        )?;
        self.inner.layers.push(SequentialLayer::RMSNorm(rn));
        Ok(())
    }

    #[pyo3(signature = (in_channels, out_channels, kernel_size, stride = (1, 1), padding = (0, 0), dilation = (1, 1), groups = 1, bias = true, seed = None))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_conv2d(
        &mut self,
        in_channels: usize,
        out_channels: usize,
        kernel_size: (usize, usize),
        stride: (usize, usize),
        padding: (usize, usize),
        dilation: (usize, usize),
        groups: usize,
        bias: bool,
        seed: Option<u64>,
    ) -> PyResult<()> {
        let s = seed.unwrap_or(303 + self.inner.layers.len() as u64);
        let conv = Conv2d::new(
            in_channels,
            out_channels,
            kernel_size,
            stride,
            padding,
            dilation,
            groups,
            bias,
            self.inner.dtype,
            self.inner.device.clone(),
            s,
        )?;
        self.inner.layers.push(SequentialLayer::Conv2d(conv));
        Ok(())
    }

    #[pyo3(signature = (in_channels, depth_multiplier, kernel_size, stride = (1, 1), padding = (0, 0), dilation = (1, 1), bias = true, seed = None))]
    #[allow(clippy::too_many_arguments)]
    pub fn add_depthwise_conv2d(
        &mut self,
        in_channels: usize,
        depth_multiplier: usize,
        kernel_size: (usize, usize),
        stride: (usize, usize),
        padding: (usize, usize),
        dilation: (usize, usize),
        bias: bool,
        seed: Option<u64>,
    ) -> PyResult<()> {
        let s = seed.unwrap_or(404 + self.inner.layers.len() as u64);
        let dw = DepthwiseConv2d::new(
            in_channels,
            depth_multiplier,
            kernel_size,
            stride,
            padding,
            dilation,
            bias,
            self.inner.dtype,
            self.inner.device.clone(),
            s,
        )?;
        self.inner.layers.push(SequentialLayer::DepthwiseConv2d(dw));
        Ok(())
    }

    #[pyo3(signature = (kernel_size, stride = None, padding = (0, 0)))]
    pub fn add_max_pool2d(
        &mut self,
        kernel_size: (usize, usize),
        stride: Option<(usize, usize)>,
        padding: (usize, usize),
    ) -> PyResult<()> {
        let pool = MaxPool2d::new(kernel_size, stride.unwrap_or(kernel_size), padding)?;
        self.inner.layers.push(SequentialLayer::MaxPool2d(pool));
        Ok(())
    }

    #[pyo3(signature = (kernel_size, stride = None, padding = (0, 0)))]
    pub fn add_avg_pool2d(
        &mut self,
        kernel_size: (usize, usize),
        stride: Option<(usize, usize)>,
        padding: (usize, usize),
    ) -> PyResult<()> {
        let pool = AvgPool2d::new(kernel_size, stride.unwrap_or(kernel_size), padding)?;
        self.inner.layers.push(SequentialLayer::AvgPool2d(pool));
        Ok(())
    }

    #[pyo3(signature = (keep_dims = true))]
    pub fn add_global_avg_pool2d(&mut self, keep_dims: bool) {
        self.inner.layers.push(SequentialLayer::GlobalAvgPool2d(
            GlobalAvgPool2d::with_keep_dims(keep_dims),
        ));
    }

    #[pyo3(signature = (num_features, eps = 1e-5, momentum = 0.1, affine = true))]
    pub fn add_batch_norm2d(
        &mut self,
        num_features: usize,
        eps: f32,
        momentum: f32,
        affine: bool,
    ) -> PyResult<()> {
        let bn = BatchNorm2d::new(
            num_features,
            eps,
            momentum,
            affine,
            self.inner.dtype,
            self.inner.device.clone(),
        )?;
        self.inner.layers.push(SequentialLayer::BatchNorm2d(bn));
        Ok(())
    }

    #[pyo3(signature = (start_dim = 1))]
    pub fn add_flatten(&mut self, start_dim: usize) {
        self.inner
            .layers
            .push(SequentialLayer::Flatten(Flatten::with_start_dim(start_dim)));
    }

    #[pyo3(signature = (in_channels, out_channels, stride = (1, 1), seed = None))]
    pub fn add_residual_block(
        &mut self,
        in_channels: usize,
        out_channels: usize,
        stride: (usize, usize),
        seed: Option<u64>,
    ) -> PyResult<()> {
        let s = seed.unwrap_or(505 + self.inner.layers.len() as u64);
        let rb = ResidualBlock::new(
            in_channels,
            out_channels,
            stride,
            self.inner.dtype,
            self.inner.device.clone(),
            s,
        )?;
        self.inner.layers.push(SequentialLayer::ResidualBlock(rb));
        Ok(())
    }

    pub fn add_spec(&mut self, spec_kind: &str, args: &Bound<'_, PyAny>) -> PyResult<()> {
        let _ = (spec_kind, args);
        Err(PyValueError::new_err(
            "Use typed add_* methods on _ochreml.nn.Sequential ( >_< )",
        ))
    }

    #[pyo3(signature = (x, route_ids = None))]
    pub fn forward(
        &mut self,
        py: Python<'_>,
        x: &PyTensor,
        route_ids: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PyTensor> {
        let routes = match route_ids {
            Some(obj) => Some(ingest_usize_vec(py, obj)?),
            None => None,
        };
        let xt = x.read_guard()?;
        Ok(PyTensor::from_tensor(
            self.inner.forward_with_routes(&xt, routes.as_deref())?,
        ))
    }

    #[pyo3(signature = (x, y, out_dim = None, epochs = 10, batch_size = 32, lr = 1e-3, optimizer = "adamw".to_string(), loss = "cross_entropy".to_string(), weight_decay = 0.0, grad_clip = None, shuffle = true, seed = 42, lr_schedule = "none".to_string(), min_lr = 0.0, reset_optimizer = true, route_ids = None))]
    #[allow(clippy::too_many_arguments)]
    pub fn fit(
        &mut self,
        py: Python<'_>,
        x: &Bound<'_, PyAny>,
        y: &Bound<'_, PyAny>,
        out_dim: Option<usize>,
        epochs: usize,
        batch_size: usize,
        lr: f32,
        optimizer: String,
        loss: String,
        weight_decay: f32,
        grad_clip: Option<f32>,
        shuffle: bool,
        seed: u64,
        lr_schedule: String,
        min_lr: f32,
        reset_optimizer: bool,
        route_ids: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Vec<f32>> {
        let (x_data, x_shape) = ingest_f32_data(py, x, None)?;
        if x_shape.len() < 2 {
            return Err(PyValueError::new_err(format!(
                "Sequential.fit expects at least 2D input [N, ...], got shape {:?} ( >_< )",
                x_shape
            )));
        }
        let n_samples = x_shape[0];
        let sample_shape = x_shape[1..].to_vec();
        let opt_kind = parse_optim_kind(&optimizer)?;
        let loss_kind = parse_loss_kind(&loss)?;
        let schedule = parse_lr_schedule(&lr_schedule, min_lr)?;
        let routes = match route_ids {
            Some(obj) => Some(ingest_usize_vec(py, obj)?),
            None => None,
        };

        let (y_class, y_reg, resolved_out_dim) = match loss_kind {
            LossKind::CrossEntropy => {
                let classes = ingest_usize_vec(py, y)?;
                let inferred_out = classes.iter().copied().max().map_or(1, |m| m + 1);
                let od = out_dim
                    .unwrap_or_else(|| infer_last_linear_out(&self.inner).unwrap_or(inferred_out));
                (Some(classes), None, od)
            }
            LossKind::MSE | LossKind::BCEWithLogits => {
                let (yr, y_shape) = ingest_f32_data(py, y, None)?;
                let od = out_dim.unwrap_or_else(|| {
                    if y_shape.len() >= 2 {
                        y_shape[1..].iter().copied().product()
                    } else {
                        1
                    }
                });
                (None, Some(yr), od)
            }
        };

        let model = &mut self.inner;
        let history = py.detach(|| {
            model.fit_nd_with_routes(
                &x_data,
                n_samples,
                &sample_shape,
                y_class.as_deref(),
                y_reg.as_deref(),
                resolved_out_dim,
                epochs,
                batch_size,
                lr,
                opt_kind,
                loss_kind,
                weight_decay,
                grad_clip,
                shuffle,
                seed,
                schedule,
                reset_optimizer,
                routes.as_deref(),
            )
        })?;
        Ok(history)
    }

    #[pyo3(signature = (x, batch_size = 8192, route_ids = None))]
    pub fn predict<'py>(
        &self,
        py: Python<'py>,
        x: &Bound<'_, PyAny>,
        batch_size: usize,
        route_ids: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<(Vec<usize>, Bound<'py, PyBytes>)> {
        let (x_data, n_samples, sample_shape) =
            ingest_sequential_inputs(py, x, "Sequential.predict")?;
        let routes = match route_ids {
            Some(obj) => Some(ingest_usize_vec(py, obj)?),
            None => None,
        };
        let (preds, out_dim) = py.detach(|| {
            self.inner.predict_nd_with_routes(
                &x_data,
                n_samples,
                &sample_shape,
                batch_size,
                routes.as_deref(),
            )
        })?;
        let bytes = f32_slice_to_pybytes(py, &preds)?;
        Ok((vec![n_samples, out_dim], bytes))
    }

    #[pyo3(signature = (x, batch_size = 8192, route_ids = None))]
    pub fn predict_proba<'py>(
        &self,
        py: Python<'py>,
        x: &Bound<'_, PyAny>,
        batch_size: usize,
        route_ids: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<(Vec<usize>, Bound<'py, PyBytes>)> {
        let (x_data, n_samples, sample_shape) =
            ingest_sequential_inputs(py, x, "Sequential.predict_proba")?;
        let routes = match route_ids {
            Some(obj) => Some(ingest_usize_vec(py, obj)?),
            None => None,
        };
        let (logits, out_dim) = py.detach(|| {
            let (mut out, out_dim) = self.inner.predict_nd_with_routes(
                &x_data,
                n_samples,
                &sample_shape,
                batch_size,
                routes.as_deref(),
            )?;
            crate::nn::simd_math::simd_softmax_rows_inplace(&mut out, n_samples, out_dim);
            OchreResult::Ok((out, out_dim))
        })?;
        let bytes = f32_slice_to_pybytes(py, &logits)?;
        Ok((vec![n_samples, out_dim], bytes))
    }

    #[pyo3(signature = (x, batch_size = 8192, route_ids = None))]
    pub fn predict_classes(
        &self,
        py: Python<'_>,
        x: &Bound<'_, PyAny>,
        batch_size: usize,
        route_ids: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Vec<usize>> {
        let (x_data, n_samples, sample_shape) =
            ingest_sequential_inputs(py, x, "Sequential.predict_classes")?;
        let routes = match route_ids {
            Some(obj) => Some(ingest_usize_vec(py, obj)?),
            None => None,
        };
        let classes = py.detach(|| {
            self.inner.predict_classes_with_routes(
                &x_data,
                n_samples,
                &sample_shape,
                batch_size,
                routes.as_deref(),
            )
        })?;
        Ok(classes)
    }

    pub fn train(&mut self) {
        self.inner.train();
    }

    pub fn eval(&mut self) {
        self.inner.eval();
    }

    pub fn num_parameters(&self) -> usize {
        self.inner.num_parameters()
    }

    pub fn to_dit_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.inner.to_dit_bytes())
    }

    #[staticmethod]
    #[pyo3(signature = (bytes, device = "auto".to_string()))]
    pub fn from_dit_bytes(bytes: &[u8], device: String) -> PyResult<Self> {
        let dev = parse_device(Some(&device))?;
        Ok(Self {
            inner: Sequential::from_dit_bytes(bytes, dev)?,
        })
    }

    pub fn save(&self, path: &str) -> PyResult<()> {
        validate_dit_path(path)?;
        fs::write(path, self.inner.to_dit_bytes())
            .map_err(|e| PyValueError::new_err(format!("Failed to write .dit file: {e} (´；ω；`)")))
    }

    #[staticmethod]
    #[pyo3(signature = (path, device = "auto".to_string()))]
    pub fn load(path: &str, device: String) -> PyResult<Self> {
        validate_dit_path(path)?;
        let bytes = fs::read(path).map_err(|e| {
            PyValueError::new_err(format!("Failed to read .dit file: {e} (´；ω；`)"))
        })?;
        Self::from_dit_bytes(&bytes, device)
    }

    #[getter]
    pub fn dtype(&self) -> &'static str {
        dtype_str(self.inner.dtype)
    }

    #[getter]
    pub fn device(&self) -> String {
        self.inner.device.to_string()
    }

    #[getter]
    pub fn training(&self) -> bool {
        self.inner.training
    }

    pub fn __len__(&self) -> usize {
        self.inner.layers.len()
    }
}

fn ingest_sequential_inputs(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    method_name: &str,
) -> PyResult<(Vec<f32>, usize, Vec<usize>)> {
    let (x_data, x_shape) = ingest_f32_data(py, x, None)?;
    if x_shape.len() < 2 {
        return Err(PyValueError::new_err(format!(
            "{method_name} expects at least 2D input [N, ...], got shape {:?} ( >_< )",
            x_shape
        )));
    }
    let n_samples = x_shape[0];
    let sample_shape = x_shape[1..].to_vec();
    Ok((x_data, n_samples, sample_shape))
}

fn infer_last_linear_out(seq: &Sequential) -> Option<usize> {
    for layer in seq.layers.iter().rev() {
        match layer {
            SequentialLayer::Linear(lin) => return Some(lin.out_features),
            SequentialLayer::RoutedLinear(rl) => return Some(rl.out_features),
            SequentialLayer::EmbeddingBag(eb) => return Some(eb.embedding_dim),
            SequentialLayer::GroupedEmbeddingBag(geb) => return Some(geb.out_dim()),
            _ => {}
        }
    }
    None
}

// =========================================================================
// TOKENIZER, STREAM DECODER, DECODE SESSION & CAUSAL LM (TAGS 101, 102, 103)
// =========================================================================

#[pyclass(
    name = "BpeTokenizer",
    module = "ochreml._ochreml.nn",
    skip_from_py_object
)]
#[derive(Clone)]
pub struct PyBpeTokenizer {
    inner: BpeTokenizer,
}

fn parse_chat_messages(messages: &Bound<'_, PyAny>) -> PyResult<Vec<(String, String)>> {
    let mut parsed = Vec::new();
    for item_res in messages.try_iter()? {
        let item = item_res?;
        if let Ok(dict) = item.cast::<PyDict>() {
            let role = dict
                .get_item("role")?
                .ok_or_else(|| PyValueError::new_err("Message dict missing 'role' key ( >_< )"))?
                .extract::<String>()?;
            let content = dict
                .get_item("content")?
                .ok_or_else(|| PyValueError::new_err("Message dict missing 'content' key ( >_< )"))?
                .extract::<String>()?;
            parsed.push((role, content));
        } else {
            let (role, content) = item.extract::<(String, String)>().map_err(|_| {
                PyValueError::new_err(
                    "Each chat message must be {'role': str, 'content': str} or (role, content) ( >_< )",
                )
            })?;
            parsed.push((role, content));
        }
    }
    Ok(parsed)
}

#[pymethods]
impl PyBpeTokenizer {
    #[staticmethod]
    pub fn from_file(path: &str) -> PyResult<Self> {
        Ok(Self {
            inner: BpeTokenizer::from_file(Path::new(path))?,
        })
    }

    #[staticmethod]
    pub fn from_json(json: &str) -> PyResult<Self> {
        Ok(Self {
            inner: BpeTokenizer::from_json_str(json)?,
        })
    }

    #[staticmethod]
    pub fn from_gguf(path: &str) -> PyResult<Self> {
        let gguf = GgufFile::open(Path::new(path))?;
        let tok = gguf.extract_tokenizer()?.ok_or_else(|| {
            PyValueError::new_err(format!(
                "GGUF file '{path}' does not contain embedded tokenizer metadata ( >_< )"
            ))
        })?;
        Ok(Self { inner: tok })
    }

    #[pyo3(signature = (text, add_special_tokens = true))]
    pub fn encode(&self, text: &str, add_special_tokens: bool) -> Vec<usize> {
        self.inner.encode(text, add_special_tokens)
    }

    #[pyo3(signature = (ids, skip_special_tokens = true))]
    pub fn decode(&self, ids: Vec<usize>, skip_special_tokens: bool) -> String {
        self.inner.decode(&ids, skip_special_tokens)
    }

    #[pyo3(signature = (messages, add_generation_prompt = true))]
    pub fn apply_chat_template(
        &self,
        messages: &Bound<'_, PyAny>,
        add_generation_prompt: bool,
    ) -> PyResult<String> {
        let msgs = parse_chat_messages(messages)?;
        Ok(self.inner.apply_chat_template(&msgs, add_generation_prompt))
    }

    #[getter]
    pub fn vocab_size(&self) -> usize {
        self.inner.vocab_size()
    }

    #[getter]
    pub fn eos_token_id(&self) -> Option<usize> {
        self.inner.eos_token_id
    }

    #[getter]
    pub fn bos_token_id(&self) -> Option<usize> {
        self.inner.bos_token_id
    }

    #[getter]
    pub fn stop_token_ids(&self) -> Vec<usize> {
        self.inner.stop_token_ids.clone()
    }
}

#[pyclass(
    name = "StreamDecoder",
    module = "ochreml._ochreml.nn",
    skip_from_py_object
)]
#[derive(Clone)]
pub struct PyStreamDecoder {
    tokenizer: BpeTokenizer,
    skip_special_tokens: bool,
    inner: StreamDecoder,
}

#[pymethods]
impl PyStreamDecoder {
    #[new]
    #[pyo3(signature = (tokenizer, skip_special_tokens = true))]
    pub fn new(tokenizer: &PyBpeTokenizer, skip_special_tokens: bool) -> Self {
        Self {
            inner: StreamDecoder::for_tokenizer(&tokenizer.inner),
            tokenizer: tokenizer.inner.clone(),
            skip_special_tokens,
        }
    }

    pub fn push(&mut self, token_id: usize) -> String {
        self.inner
            .push_token(&self.tokenizer, token_id, self.skip_special_tokens)
    }

    pub fn flush(&mut self) -> String {
        self.inner.flush()
    }

    pub fn reset(&mut self) {
        self.inner.reset();
    }
}

#[pyclass(
    name = "DecodeSession",
    module = "ochreml._ochreml.nn",
    skip_from_py_object
)]
pub struct PyDecodeSession {
    inner: DecodeSession,
}

#[pymethods]
impl PyDecodeSession {
    pub fn next_token(&mut self, py: Python<'_>) -> PyResult<Option<usize>> {
        let inner = &mut self.inner;
        Ok(py.detach(|| inner.next_token())?)
    }

    #[getter]
    pub fn generated_count(&self) -> usize {
        self.inner.generated_count
    }

    pub fn reset(&mut self) {
        self.inner.reset();
    }
}

type PyTokenBatchTuple = (Vec<usize>, Vec<usize>, usize, usize);

/// Streaming token dataset loader for `.bin` (`u16`/`u32`), `.jsonl`, and `.txt` corpora (＾▽＾).
#[pyclass(
    name = "TokenDataset",
    module = "ochreml._ochreml.nn",
    skip_from_py_object
)]
pub struct PyTokenDataset {
    inner: TokenDataset,
}

#[pymethods]
impl PyTokenDataset {
    #[staticmethod]
    #[pyo3(signature = (path, dtype = "u16".to_string(), seq_len = 512, batch_size = 4, shuffle = true, seed = 42))]
    pub fn from_bin(
        path: &str,
        dtype: String,
        seq_len: usize,
        batch_size: usize,
        shuffle: bool,
        seed: u64,
    ) -> PyResult<Self> {
        let dt = parse_token_bin_dtype(&dtype)?;
        Ok(Self {
            inner: TokenDataset::from_bin(Path::new(path), dt, seq_len, batch_size, shuffle, seed)?,
        })
    }

    #[staticmethod]
    #[pyo3(signature = (path, tokenizer, seq_len = 512, batch_size = 4, text_field = None, shuffle = true, seed = 42))]
    #[allow(clippy::too_many_arguments)]
    pub fn from_jsonl(
        py: Python<'_>,
        path: &str,
        tokenizer: &PyBpeTokenizer,
        seq_len: usize,
        batch_size: usize,
        text_field: Option<String>,
        shuffle: bool,
        seed: u64,
    ) -> PyResult<Self> {
        let tok = tokenizer.inner.clone();
        let ds = py.detach(|| {
            TokenDataset::from_jsonl(
                Path::new(path),
                tok,
                seq_len,
                batch_size,
                text_field.as_deref(),
                shuffle,
                seed,
            )
        })?;
        Ok(Self { inner: ds })
    }

    #[staticmethod]
    #[pyo3(signature = (path, tokenizer, seq_len = 512, batch_size = 4, shuffle = true, seed = 42))]
    pub fn from_text(
        py: Python<'_>,
        path: &str,
        tokenizer: &PyBpeTokenizer,
        seq_len: usize,
        batch_size: usize,
        shuffle: bool,
        seed: u64,
    ) -> PyResult<Self> {
        let tok = tokenizer.inner.clone();
        let ds = py.detach(|| {
            TokenDataset::from_text(Path::new(path), tok, seq_len, batch_size, shuffle, seed)
        })?;
        Ok(Self { inner: ds })
    }

    pub fn next_batch(&mut self, py: Python<'_>) -> PyResult<Option<PyTokenBatchTuple>> {
        let inner = &mut self.inner;
        let maybe = py.detach(|| inner.next_batch())?;
        Ok(maybe.map(|b| (b.input_ids, b.targets, b.batch, b.seq_len)))
    }

    pub fn checkpoint_offset(&self) -> usize {
        self.inner.checkpoint_offset()
    }

    pub fn seek(&mut self, step: usize) {
        self.inner.seek(step);
    }

    pub fn reset(&mut self) {
        self.inner.reset();
    }

    pub fn __len__(&self) -> usize {
        self.inner.len()
    }

    pub fn num_batches(&self) -> usize {
        self.inner.num_batches()
    }
}

#[pyclass(name = "CausalLM", module = "ochreml._ochreml.nn", skip_from_py_object)]
#[derive(Clone)]
pub struct PyCausalLM {
    inner: Arc<RwLock<CausalLM>>,
}

#[pymethods]
impl PyCausalLM {
    #[new]
    #[pyo3(signature = (vocab_size, d_model, num_layers, num_heads, num_kv_heads = None, ffn_hidden_dim = None, max_seq_len = 2048, rope_theta = 10000.0, norm_eps = 1e-5, dtype = "f32".to_string(), device = "auto".to_string(), seed = 42))]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        vocab_size: usize,
        d_model: usize,
        num_layers: usize,
        num_heads: usize,
        num_kv_heads: Option<usize>,
        ffn_hidden_dim: Option<usize>,
        max_seq_len: usize,
        rope_theta: f32,
        norm_eps: f32,
        dtype: String,
        device: String,
        seed: u64,
    ) -> PyResult<Self> {
        let cfg = CausalLMConfig {
            vocab_size,
            d_model,
            num_layers,
            num_heads,
            num_kv_heads: num_kv_heads.unwrap_or(num_heads),
            ffn_hidden_dim: ffn_hidden_dim.unwrap_or(4 * d_model),
            max_seq_len,
            rope_theta,
            norm_eps,
            dtype: parse_dtype(&dtype)?,
            ..Default::default()
        };
        let lm = CausalLM::new(cfg, parse_device(Some(&device))?, seed)?;
        Ok(Self {
            inner: Arc::new(RwLock::new(lm)),
        })
    }

    #[staticmethod]
    #[pyo3(signature = (path, config_path = None, device = "auto".to_string(), dtype = "bf16".to_string(), quant = None, max_seq_len = None, kv_dtype = "f16".to_string()))]
    #[allow(clippy::too_many_arguments)]
    pub fn from_safetensors(
        py: Python<'_>,
        path: &str,
        config_path: Option<String>,
        device: String,
        dtype: String,
        quant: Option<String>,
        max_seq_len: Option<usize>,
        kv_dtype: String,
    ) -> PyResult<Self> {
        let dev = parse_device(Some(&device))?;
        let dt = parse_dtype(&dtype)?;
        let quant_opt = quant.as_deref().map(QuantType::from_str_name).transpose()?;
        let kvd = parse_kv_dtype(&kv_dtype)?;
        let lm = py.detach(|| {
            load_causal_lm_from_safetensors(
                Path::new(path),
                config_path.as_deref().map(Path::new),
                dev,
                dt,
                quant_opt,
                max_seq_len,
                kvd,
            )
        })?;
        Ok(Self {
            inner: Arc::new(RwLock::new(lm)),
        })
    }

    #[staticmethod]
    #[pyo3(signature = (path, device = "auto".to_string(), max_seq_len = None, kv_dtype = "f16".to_string()))]
    pub fn from_gguf(
        py: Python<'_>,
        path: &str,
        device: String,
        max_seq_len: Option<usize>,
        kv_dtype: String,
    ) -> PyResult<(Self, Option<PyBpeTokenizer>)> {
        let dev = parse_device(Some(&device))?;
        let kvd = parse_kv_dtype(&kv_dtype)?;
        let (lm, tok_opt) =
            py.detach(|| load_causal_lm_from_gguf(Path::new(path), dev, max_seq_len, kvd))?;
        Ok((
            Self {
                inner: Arc::new(RwLock::new(lm)),
            },
            tok_opt.map(|inner| PyBpeTokenizer { inner }),
        ))
    }

    pub fn new_kv_caches(&self, batch: usize) -> PyResult<Vec<PyKVCache>> {
        let guard = self
            .inner
            .read()
            .map_err(|_| PyValueError::new_err("CausalLM lock poisoned ( >_< )"))?;
        let caches = guard.new_kv_caches(batch)?;
        Ok(caches.into_iter().map(|c| PyKVCache { inner: c }).collect())
    }

    #[pyo3(signature = (input_ids, batch = None, seq_len = None, kv_caches = None))]
    pub fn forward(
        &self,
        py: Python<'_>,
        input_ids: &Bound<'_, PyAny>,
        batch: Option<usize>,
        seq_len: Option<usize>,
        kv_caches: Option<Vec<PyRefMut<'_, PyKVCache>>>,
    ) -> PyResult<PyTensor> {
        let (ids, b, s) = ingest_token_ids_with_shape(py, input_ids, batch, seq_len)?;

        let guard = self
            .inner
            .read()
            .map_err(|_| PyValueError::new_err("CausalLM lock poisoned ( >_< )"))?;
        let out = match kv_caches {
            Some(mut caches) => {
                let mut raw_caches: Vec<KVCache> = caches.iter().map(|c| c.inner.clone()).collect();
                let res = guard.forward_ids(&ids, b, s, Some(&mut raw_caches))?;
                for (py_c, updated) in caches.iter_mut().zip(raw_caches) {
                    py_c.inner = updated;
                }
                res
            }
            None => guard.forward_ids(&ids, b, s, None)?,
        };
        Ok(PyTensor::from_tensor(out))
    }

    #[pyo3(signature = (input_ids, targets, batch = None, seq_len = None, steps = 1, lr = 1e-3, weight_decay = 0.0, grad_clip = None, checkpoint = false, grad_accum_steps = 1, warmup_steps = 0, min_lr = None, chunk_tokens = 64, use_loss_scaler = false, optimizer_8bit = false, use_muon = false, muon_lr = 0.02, muon_momentum = 0.95, muon_ns_steps = 5, zero_stage = 0))]
    #[allow(clippy::too_many_arguments)]
    pub fn train_steps(
        &self,
        py: Python<'_>,
        input_ids: &Bound<'_, PyAny>,
        targets: &Bound<'_, PyAny>,
        batch: Option<usize>,
        seq_len: Option<usize>,
        steps: usize,
        lr: f32,
        weight_decay: f32,
        grad_clip: Option<f32>,
        checkpoint: bool,
        grad_accum_steps: usize,
        warmup_steps: usize,
        min_lr: Option<f32>,
        chunk_tokens: usize,
        use_loss_scaler: bool,
        optimizer_8bit: bool,
        use_muon: bool,
        muon_lr: f32,
        muon_momentum: f32,
        muon_ns_steps: usize,
        zero_stage: u8,
    ) -> PyResult<Vec<f32>> {
        let (ids, b, s) = ingest_token_ids_with_shape(py, input_ids, batch, seq_len)?;
        let tgt = ingest_usize_vec(py, targets)?;
        let opts = TrainStepsOptions {
            steps,
            lr,
            min_lr,
            warmup_steps,
            weight_decay,
            grad_clip,
            checkpoint,
            grad_accum_steps,
            chunk_tokens,
            use_loss_scaler,
            optimizer_8bit,
            use_muon,
            muon_lr,
            muon_momentum,
            muon_ns_steps,
            zero_stage,
        };
        let inner = &self.inner;
        let losses = py.detach(|| -> OchreResult<Vec<f32>> {
            let mut guard = inner
                .write()
                .map_err(|_| OchreError::General("CausalLM lock poisoned ( >_< )".into()))?;
            guard.train_steps_with_options(&ids, &tgt, b, s, &opts)
        })?;
        Ok(losses)
    }

    #[pyo3(signature = (dataset, steps = 1, lr = 1e-3, weight_decay = 0.0, grad_clip = None, checkpoint = false, grad_accum_steps = 1, warmup_steps = 0, min_lr = None, chunk_tokens = 64, use_loss_scaler = false, optimizer_8bit = false, use_muon = false, muon_lr = 0.02, muon_momentum = 0.95, muon_ns_steps = 5, zero_stage = 0))]
    #[allow(clippy::too_many_arguments)]
    pub fn train_dataset(
        &self,
        py: Python<'_>,
        dataset: &mut PyTokenDataset,
        steps: usize,
        lr: f32,
        weight_decay: f32,
        grad_clip: Option<f32>,
        checkpoint: bool,
        grad_accum_steps: usize,
        warmup_steps: usize,
        min_lr: Option<f32>,
        chunk_tokens: usize,
        use_loss_scaler: bool,
        optimizer_8bit: bool,
        use_muon: bool,
        muon_lr: f32,
        muon_momentum: f32,
        muon_ns_steps: usize,
        zero_stage: u8,
    ) -> PyResult<Vec<f32>> {
        let opts = TrainStepsOptions {
            steps,
            lr,
            min_lr,
            warmup_steps,
            weight_decay,
            grad_clip,
            checkpoint,
            grad_accum_steps,
            chunk_tokens,
            use_loss_scaler,
            optimizer_8bit,
            use_muon,
            muon_lr,
            muon_momentum,
            muon_ns_steps,
            zero_stage,
        };
        let inner = &self.inner;
        let ds_inner = &mut dataset.inner;
        let losses = py.detach(|| -> OchreResult<Vec<f32>> {
            let mut guard = inner
                .write()
                .map_err(|_| OchreError::General("CausalLM lock poisoned ( >_< )".into()))?;
            guard.train_dataset(ds_inner, &opts)
        })?;
        Ok(losses)
    }

    #[pyo3(signature = (rank = 8, alpha = 16.0, target_modules = None, seed = 42))]
    pub fn attach_lora(
        &self,
        rank: usize,
        alpha: f32,
        target_modules: Option<Vec<String>>,
        seed: u64,
    ) -> PyResult<()> {
        let mut guard = self
            .inner
            .write()
            .map_err(|_| PyValueError::new_err("CausalLM lock poisoned ( >_< )"))?;
        guard.attach_lora(rank, alpha, target_modules.as_deref(), seed)?;
        Ok(())
    }

    #[pyo3(signature = (input_ids, targets, batch = None, seq_len = None, steps = 1, lr = 2e-4, min_lr = None, warmup_steps = 0, weight_decay = 0.01, grad_clip = Some(1.0), checkpoint = true, grad_accum_steps = 1, chunk_tokens = 64, optimizer = "adamw8bit".to_string(), use_loss_scaler = false))]
    #[allow(clippy::too_many_arguments)]
    pub fn train_lora_steps(
        &self,
        py: Python<'_>,
        input_ids: &Bound<'_, PyAny>,
        targets: &Bound<'_, PyAny>,
        batch: Option<usize>,
        seq_len: Option<usize>,
        steps: usize,
        lr: f32,
        min_lr: Option<f32>,
        warmup_steps: usize,
        weight_decay: f32,
        grad_clip: Option<f32>,
        checkpoint: bool,
        grad_accum_steps: usize,
        chunk_tokens: usize,
        optimizer: String,
        use_loss_scaler: bool,
    ) -> PyResult<Vec<f32>> {
        let (ids, b, s) = ingest_token_ids_with_shape(py, input_ids, batch, seq_len)?;
        let tgt = ingest_usize_vec(py, targets)?;
        let opt_kind = parse_lora_optimizer(&optimizer)?;
        let opts = LoRATrainOptions {
            steps,
            lr,
            min_lr,
            warmup_steps,
            weight_decay,
            grad_clip,
            checkpoint,
            grad_accum_steps,
            chunk_tokens,
            optimizer: opt_kind,
            use_loss_scaler,
        };
        let inner = &self.inner;
        let losses = py.detach(|| -> OchreResult<Vec<f32>> {
            let mut guard = inner
                .write()
                .map_err(|_| OchreError::General("CausalLM lock poisoned ( >_< )".into()))?;
            guard.train_lora_steps(&ids, &tgt, b, s, &opts)
        })?;
        Ok(losses)
    }

    #[pyo3(signature = (dataset, steps = 1, lr = 2e-4, min_lr = None, warmup_steps = 0, weight_decay = 0.01, grad_clip = Some(1.0), checkpoint = true, grad_accum_steps = 1, chunk_tokens = 64, optimizer = "adamw8bit".to_string(), use_loss_scaler = false))]
    #[allow(clippy::too_many_arguments)]
    pub fn train_lora_dataset(
        &self,
        py: Python<'_>,
        dataset: &mut PyTokenDataset,
        steps: usize,
        lr: f32,
        min_lr: Option<f32>,
        warmup_steps: usize,
        weight_decay: f32,
        grad_clip: Option<f32>,
        checkpoint: bool,
        grad_accum_steps: usize,
        chunk_tokens: usize,
        optimizer: String,
        use_loss_scaler: bool,
    ) -> PyResult<Vec<f32>> {
        let opt_kind = parse_lora_optimizer(&optimizer)?;
        let opts = LoRATrainOptions {
            steps,
            lr,
            min_lr,
            warmup_steps,
            weight_decay,
            grad_clip,
            checkpoint,
            grad_accum_steps,
            chunk_tokens,
            optimizer: opt_kind,
            use_loss_scaler,
        };
        let inner = &self.inner;
        let ds_inner = &mut dataset.inner;
        let losses = py.detach(|| -> OchreResult<Vec<f32>> {
            let mut guard = inner
                .write()
                .map_err(|_| OchreError::General("CausalLM lock poisoned ( >_< )".into()))?;
            guard.train_lora_dataset(ds_inner, &opts)
        })?;
        Ok(losses)
    }

    pub fn save_lora(&self, py: Python<'_>, path: &str) -> PyResult<()> {
        validate_dit_path(path)?;
        let guard = self
            .inner
            .read()
            .map_err(|_| PyValueError::new_err("CausalLM lock poisoned ( >_< )"))?;
        py.detach(|| guard.save_lora(path))?;
        Ok(())
    }

    pub fn load_lora(&self, py: Python<'_>, path: &str) -> PyResult<()> {
        validate_dit_path(path)?;
        let inner = &self.inner;
        py.detach(|| -> OchreResult<()> {
            let mut guard = inner
                .write()
                .map_err(|_| OchreError::General("CausalLM lock poisoned ( >_< )".into()))?;
            guard.load_lora(path)
        })?;
        Ok(())
    }

    #[pyo3(signature = (path, lora_only = false))]
    pub fn save_safetensors(&self, py: Python<'_>, path: &str, lora_only: bool) -> PyResult<()> {
        let guard = self
            .inner
            .read()
            .map_err(|_| PyValueError::new_err("CausalLM lock poisoned ( >_< )"))?;
        py.detach(|| guard.export_safetensors(path, lora_only))?;
        Ok(())
    }

    #[getter]
    pub fn has_lora(&self) -> PyResult<bool> {
        Ok(self
            .inner
            .read()
            .map_err(|_| PyValueError::new_err("CausalLM lock poisoned ( >_< )"))?
            .has_lora())
    }

    #[getter]
    pub fn lora_num_parameters(&self) -> PyResult<usize> {
        Ok(self
            .inner
            .read()
            .map_err(|_| PyValueError::new_err("CausalLM lock poisoned ( >_< )"))?
            .lora_num_parameters())
    }

    #[pyo3(signature = (prompt_ids, max_new_tokens = 32, temperature = 1.0, top_k = 0, top_p = 1.0, stop_token_ids = None, kv_dtype = None, seed = 42))]
    #[allow(clippy::too_many_arguments)]
    pub fn begin_decode(
        &self,
        prompt_ids: Vec<usize>,
        max_new_tokens: usize,
        temperature: f32,
        top_k: usize,
        top_p: f32,
        stop_token_ids: Option<Vec<usize>>,
        kv_dtype: Option<String>,
        seed: u64,
    ) -> PyResult<PyDecodeSession> {
        let kvd = kv_dtype.as_deref().map(parse_kv_dtype).transpose()?;
        let stops = stop_token_ids.unwrap_or_default();
        let guard = self
            .inner
            .read()
            .map_err(|_| PyValueError::new_err("CausalLM lock poisoned ( >_< )"))?;
        let session = guard.begin_decode(
            &prompt_ids,
            max_new_tokens,
            temperature,
            top_k,
            top_p,
            &stops,
            kvd,
            seed,
        )?;
        Ok(PyDecodeSession { inner: session })
    }

    #[pyo3(signature = (prompt_ids, max_new_tokens = 32, temperature = 1.0, top_k = 0, top_p = 1.0, stop_token_ids = None, kv_dtype = None, seed = 42))]
    #[allow(clippy::too_many_arguments)]
    pub fn generate(
        &self,
        py: Python<'_>,
        prompt_ids: Vec<usize>,
        max_new_tokens: usize,
        temperature: f32,
        top_k: usize,
        top_p: f32,
        stop_token_ids: Option<Vec<usize>>,
        kv_dtype: Option<String>,
        seed: u64,
    ) -> PyResult<Vec<usize>> {
        let kvd = kv_dtype.as_deref().map(parse_kv_dtype).transpose()?;
        let stops = stop_token_ids.unwrap_or_default();
        let guard = self
            .inner
            .read()
            .map_err(|_| PyValueError::new_err("CausalLM lock poisoned ( >_< )"))?;
        let out = py.detach(|| {
            guard.generate_with_options(
                &prompt_ids,
                max_new_tokens,
                temperature,
                top_k,
                top_p,
                &stops,
                kvd,
                seed,
            )
        })?;
        Ok(out)
    }

    pub fn tokenizer(&self) -> PyResult<Option<PyBpeTokenizer>> {
        let guard = self
            .inner
            .read()
            .map_err(|_| PyValueError::new_err("CausalLM lock poisoned ( >_< )"))?;
        Ok(guard
            .embedded_tokenizer
            .clone()
            .map(|inner| PyBpeTokenizer { inner }))
    }

    pub fn weight_bytes(&self) -> PyResult<usize> {
        let guard = self
            .inner
            .read()
            .map_err(|_| PyValueError::new_err("CausalLM lock poisoned ( >_< )"))?;
        Ok(guard.weight_bytes())
    }

    pub fn optimizer_step(&self) -> PyResult<usize> {
        let guard = self
            .inner
            .read()
            .map_err(|_| PyValueError::new_err("CausalLM lock poisoned ( >_< )"))?;
        Ok(guard.optimizer_step())
    }

    pub fn reset_optimizer_state(&self) -> PyResult<()> {
        let guard = self
            .inner
            .read()
            .map_err(|_| PyValueError::new_err("CausalLM lock poisoned ( >_< )"))?;
        guard.reset_optimizer_state();
        Ok(())
    }

    pub fn quant_summary(&self) -> PyResult<String> {
        let guard = self
            .inner
            .read()
            .map_err(|_| PyValueError::new_err("CausalLM lock poisoned ( >_< )"))?;
        Ok(guard.quant_summary())
    }

    pub fn parameters(&self) -> PyResult<Vec<PyTensor>> {
        let guard = self
            .inner
            .read()
            .map_err(|_| PyValueError::new_err("CausalLM lock poisoned ( >_< )"))?;
        let owner: Arc<dyn ParamOwner> = Arc::clone(&self.inner) as Arc<dyn ParamOwner>;
        Ok(export_owned_params(owner, guard.parameters()))
    }

    pub fn num_parameters(&self) -> PyResult<usize> {
        let guard = self
            .inner
            .read()
            .map_err(|_| PyValueError::new_err("CausalLM lock poisoned ( >_< )"))?;
        Ok(guard.parameters().iter().map(|t| t.numel()).sum())
    }

    pub fn to_dit_bytes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        let guard = self
            .inner
            .read()
            .map_err(|_| PyValueError::new_err("CausalLM lock poisoned ( >_< )"))?;
        Ok(PyBytes::new(py, &guard.to_dit_bytes()))
    }

    #[staticmethod]
    #[pyo3(signature = (bytes, device = "auto".to_string()))]
    pub fn from_dit_bytes(bytes: &[u8], device: String) -> PyResult<Self> {
        let dev = parse_device(Some(&device))?;
        Ok(Self {
            inner: Arc::new(RwLock::new(CausalLM::from_dit_bytes(bytes, dev)?)),
        })
    }

    pub fn save(&self, py: Python<'_>, path: &str) -> PyResult<()> {
        validate_dit_path(path)?;
        let guard = self
            .inner
            .read()
            .map_err(|_| PyValueError::new_err("CausalLM lock poisoned ( >_< )"))?;
        py.detach(|| guard.save_to_path(path))?;
        Ok(())
    }

    #[staticmethod]
    #[pyo3(signature = (path, device = "auto".to_string()))]
    pub fn load(py: Python<'_>, path: &str, device: String) -> PyResult<Self> {
        validate_dit_path(path)?;
        let dev = parse_device(Some(&device))?;
        let lm = py.detach(|| CausalLM::load_from_path(path, dev))?;
        Ok(Self {
            inner: Arc::new(RwLock::new(lm)),
        })
    }

    #[getter]
    pub fn tie_word_embeddings(&self) -> PyResult<bool> {
        Ok(self
            .inner
            .read()
            .map_err(|_| PyValueError::new_err("CausalLM lock poisoned ( >_< )"))?
            .config
            .tie_word_embeddings)
    }

    #[getter]
    pub fn head_dim(&self) -> PyResult<usize> {
        Ok(self
            .inner
            .read()
            .map_err(|_| PyValueError::new_err("CausalLM lock poisoned ( >_< )"))?
            .config
            .effective_head_dim())
    }

    #[getter]
    pub fn vocab_size(&self) -> PyResult<usize> {
        Ok(self
            .inner
            .read()
            .map_err(|_| PyValueError::new_err("CausalLM lock poisoned ( >_< )"))?
            .config
            .vocab_size)
    }

    #[getter]
    pub fn d_model(&self) -> PyResult<usize> {
        Ok(self
            .inner
            .read()
            .map_err(|_| PyValueError::new_err("CausalLM lock poisoned ( >_< )"))?
            .config
            .d_model)
    }

    #[getter]
    pub fn num_layers(&self) -> PyResult<usize> {
        Ok(self
            .inner
            .read()
            .map_err(|_| PyValueError::new_err("CausalLM lock poisoned ( >_< )"))?
            .config
            .num_layers)
    }

    #[getter]
    pub fn num_heads(&self) -> PyResult<usize> {
        Ok(self
            .inner
            .read()
            .map_err(|_| PyValueError::new_err("CausalLM lock poisoned ( >_< )"))?
            .config
            .num_heads)
    }

    #[getter]
    pub fn num_kv_heads(&self) -> PyResult<usize> {
        Ok(self
            .inner
            .read()
            .map_err(|_| PyValueError::new_err("CausalLM lock poisoned ( >_< )"))?
            .config
            .num_kv_heads)
    }

    #[getter]
    pub fn ffn_hidden_dim(&self) -> PyResult<usize> {
        Ok(self
            .inner
            .read()
            .map_err(|_| PyValueError::new_err("CausalLM lock poisoned ( >_< )"))?
            .config
            .ffn_hidden_dim)
    }

    #[getter]
    pub fn max_seq_len(&self) -> PyResult<usize> {
        Ok(self
            .inner
            .read()
            .map_err(|_| PyValueError::new_err("CausalLM lock poisoned ( >_< )"))?
            .config
            .max_seq_len)
    }

    #[getter]
    pub fn rope_theta(&self) -> PyResult<f32> {
        Ok(self
            .inner
            .read()
            .map_err(|_| PyValueError::new_err("CausalLM lock poisoned ( >_< )"))?
            .config
            .rope_theta)
    }

    #[getter]
    pub fn norm_eps(&self) -> PyResult<f32> {
        Ok(self
            .inner
            .read()
            .map_err(|_| PyValueError::new_err("CausalLM lock poisoned ( >_< )"))?
            .config
            .norm_eps)
    }

    #[getter]
    pub fn dtype(&self) -> PyResult<&'static str> {
        Ok(dtype_str(
            self.inner
                .read()
                .map_err(|_| PyValueError::new_err("CausalLM lock poisoned ( >_< )"))?
                .config
                .dtype,
        ))
    }

    #[getter]
    pub fn device(&self) -> PyResult<String> {
        Ok(self
            .inner
            .read()
            .map_err(|_| PyValueError::new_err("CausalLM lock poisoned ( >_< )"))?
            .device
            .to_string())
    }
}

#[pyclass(
    name = "LoRALinear",
    module = "ochreml._ochreml.nn",
    skip_from_py_object
)]
#[derive(Clone)]
pub struct PyLoRALinear {
    inner: Arc<RwLock<LoRALinear>>,
}

#[pymethods]
impl PyLoRALinear {
    #[new]
    #[pyo3(signature = (in_features, out_features, rank = 4, alpha = 8.0, bias = true, dtype = "f32".to_string(), device = "auto".to_string(), seed = 42))]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        in_features: usize,
        out_features: usize,
        rank: usize,
        alpha: f32,
        bias: bool,
        dtype: String,
        device: String,
        seed: u64,
    ) -> PyResult<Self> {
        let base = Linear::new(
            in_features,
            out_features,
            bias,
            parse_dtype(&dtype)?,
            parse_device(Some(&device))?,
            seed,
        )?;
        let lora = LoRALinear::new(base, rank, alpha, seed.wrapping_add(1009))?;
        Ok(Self {
            inner: Arc::new(RwLock::new(lora)),
        })
    }

    #[staticmethod]
    #[pyo3(signature = (weight, bias = None, rank = 4, alpha = 8.0, seed = 42))]
    pub fn from_linear(
        weight: &PyTensor,
        bias: Option<&PyTensor>,
        rank: usize,
        alpha: f32,
        seed: u64,
    ) -> PyResult<Self> {
        let w = weight.tensor()?;
        let b = bias.map(PyTensor::tensor).transpose()?;
        let base = Linear::from_weights(w, b)?;
        let lora = LoRALinear::new(base, rank, alpha, seed)?;
        Ok(Self {
            inner: Arc::new(RwLock::new(lora)),
        })
    }

    pub fn forward(&self, x: &PyTensor) -> PyResult<PyTensor> {
        let guard = self
            .inner
            .read()
            .map_err(|_| PyValueError::new_err("LoRALinear lock poisoned ( >_< )"))?;
        let xt = x.read_guard()?;
        Ok(PyTensor::from_tensor(guard.forward(&xt)?))
    }

    pub fn merge_weights(&self) -> PyResult<()> {
        let mut guard = self
            .inner
            .write()
            .map_err(|_| PyValueError::new_err("LoRALinear lock poisoned ( >_< )"))?;
        Ok(guard.merge_weights()?)
    }

    pub fn unmerge_weights(&self) -> PyResult<()> {
        let mut guard = self
            .inner
            .write()
            .map_err(|_| PyValueError::new_err("LoRALinear lock poisoned ( >_< )"))?;
        Ok(guard.unmerge_weights()?)
    }

    #[pyo3(signature = (name = "default".to_string()))]
    pub fn save_adapter_bytes<'py>(
        &self,
        py: Python<'py>,
        name: String,
    ) -> PyResult<Bound<'py, PyBytes>> {
        let guard = self
            .inner
            .read()
            .map_err(|_| PyValueError::new_err("LoRALinear lock poisoned ( >_< )"))?;
        let mut state = LoRAAdapterState::new();
        state.insert(name, &guard)?;
        Ok(PyBytes::new(py, &state.to_dit_bytes()))
    }

    #[pyo3(signature = (bytes, name = "default".to_string()))]
    pub fn load_adapter_bytes(&self, bytes: &[u8], name: String) -> PyResult<()> {
        let mut guard = self
            .inner
            .write()
            .map_err(|_| PyValueError::new_err("LoRALinear lock poisoned ( >_< )"))?;
        let dev = guard.base.device.clone();
        let state = LoRAAdapterState::from_dit_bytes(bytes, dev)?;
        state.apply_to(&name, &mut guard)?;
        Ok(())
    }

    pub fn parameters(&self) -> PyResult<Vec<PyTensor>> {
        let guard = self
            .inner
            .read()
            .map_err(|_| PyValueError::new_err("LoRALinear lock poisoned ( >_< )"))?;
        let owner: Arc<dyn ParamOwner> = Arc::clone(&self.inner) as Arc<dyn ParamOwner>;
        Ok(export_owned_params(owner, guard.parameters()))
    }

    #[getter]
    pub fn lora_a(&self) -> PyResult<PyTensor> {
        let params = self.parameters()?;
        Ok(params[0].clone())
    }

    #[getter]
    pub fn lora_b(&self) -> PyResult<PyTensor> {
        let params = self.parameters()?;
        Ok(params[1].clone())
    }

    #[getter]
    pub fn base_weight(&self) -> PyResult<PyTensor> {
        let guard = self
            .inner
            .read()
            .map_err(|_| PyValueError::new_err("LoRALinear lock poisoned ( >_< )"))?;
        Ok(PyTensor::from_tensor(guard.base.weight.clone()))
    }

    #[getter]
    pub fn base_bias(&self) -> PyResult<Option<PyTensor>> {
        let guard = self
            .inner
            .read()
            .map_err(|_| PyValueError::new_err("LoRALinear lock poisoned ( >_< )"))?;
        Ok(guard.base.bias.clone().map(PyTensor::from_tensor))
    }

    #[getter]
    pub fn merged(&self) -> PyResult<bool> {
        Ok(self
            .inner
            .read()
            .map_err(|_| PyValueError::new_err("LoRALinear lock poisoned ( >_< )"))?
            .merged)
    }

    #[getter]
    pub fn rank(&self) -> PyResult<usize> {
        Ok(self
            .inner
            .read()
            .map_err(|_| PyValueError::new_err("LoRALinear lock poisoned ( >_< )"))?
            .rank)
    }

    #[getter]
    pub fn alpha(&self) -> PyResult<f32> {
        Ok(self
            .inner
            .read()
            .map_err(|_| PyValueError::new_err("LoRALinear lock poisoned ( >_< )"))?
            .alpha)
    }
}

#[pyclass(
    name = "LoRAAdapterState",
    module = "ochreml._ochreml.nn",
    skip_from_py_object
)]
#[derive(Clone)]
pub struct PyLoRAAdapterState {
    inner: LoRAAdapterState,
}

#[pymethods]
impl PyLoRAAdapterState {
    #[new]
    pub fn new() -> Self {
        Self {
            inner: LoRAAdapterState::new(),
        }
    }

    pub fn insert(&mut self, name: String, layer: &PyLoRALinear) -> PyResult<()> {
        let guard = layer
            .inner
            .read()
            .map_err(|_| PyValueError::new_err("LoRALinear lock poisoned ( >_< )"))?;
        self.inner.insert(name, &guard)?;
        Ok(())
    }

    pub fn apply_to(&self, name: &str, target: &PyLoRALinear) -> PyResult<()> {
        let mut guard = target
            .inner
            .write()
            .map_err(|_| PyValueError::new_err("LoRALinear lock poisoned ( >_< )"))?;
        self.inner.apply_to(name, &mut guard)?;
        Ok(())
    }

    pub fn names(&self) -> Vec<String> {
        self.inner.adapters.iter().map(|a| a.name.clone()).collect()
    }

    pub fn to_dit_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.inner.to_dit_bytes())
    }

    #[staticmethod]
    #[pyo3(signature = (bytes, device = "auto".to_string()))]
    pub fn from_dit_bytes(bytes: &[u8], device: String) -> PyResult<Self> {
        let dev = parse_device(Some(&device))?;
        Ok(Self {
            inner: LoRAAdapterState::from_dit_bytes(bytes, dev)?,
        })
    }

    pub fn save(&self, path: &str) -> PyResult<()> {
        validate_dit_path(path)?;
        fs::write(path, self.inner.to_dit_bytes())
            .map_err(|e| PyValueError::new_err(format!("Failed to write .dit file: {e} (´；ω；`)")))
    }

    #[staticmethod]
    #[pyo3(signature = (path, device = "auto".to_string()))]
    pub fn load(path: &str, device: String) -> PyResult<Self> {
        validate_dit_path(path)?;
        let bytes = fs::read(path).map_err(|e| {
            PyValueError::new_err(format!("Failed to read .dit file: {e} (´；ω；`)"))
        })?;
        Self::from_dit_bytes(&bytes, device)
    }
}

impl Default for PyLoRAAdapterState {
    fn default() -> Self {
        Self::new()
    }
}

// =========================================================================
// OPTIMIZERS, GRAD CLIPPING & LR SCHEDULERS
// =========================================================================

fn optimizer_step_params(
    params: &[PyRef<'_, PyTensor>],
    grads: Option<&PyGradStore>,
    step_fn: impl FnOnce(&mut [&mut Tensor], &GradStore) -> OchreResult<()>,
) -> PyResult<()> {
    let mut owned: Vec<Tensor> = Vec::with_capacity(params.len());
    for p in params {
        owned.push(p.tensor()?);
    }
    let mut refs: Vec<&mut Tensor> = owned.iter_mut().collect();
    match grads {
        Some(gs) => step_fn(&mut refs, &gs.inner)?,
        None => THREAD_GRADS.with(|cell| {
            let store = cell.borrow();
            step_fn(&mut refs, &store)
        })?,
    }
    for (p, updated) in params.iter().zip(owned) {
        if let Some(ref link) = p.link {
            link.owner.update_param(link.index, &updated.data)?;
        }
        if let Ok(mut guard) = p.inner.write() {
            *guard = updated;
        }
    }
    Ok(())
}

fn zero_grad_params(params: &[PyRef<'_, PyTensor>]) -> PyResult<()> {
    for p in params {
        p.zero_grad()?;
    }
    Ok(())
}

#[pyclass(name = "SGD", module = "ochreml._ochreml.nn", skip_from_py_object)]
#[derive(Clone)]
pub struct PySGD {
    inner: SGD,
}

#[pymethods]
impl PySGD {
    #[new]
    #[pyo3(signature = (lr = 1e-2, momentum = 0.0, nesterov = false, weight_decay = 0.0))]
    pub fn new(lr: f32, momentum: f32, nesterov: bool, weight_decay: f32) -> PyResult<Self> {
        Ok(Self {
            inner: SGD::new(lr, momentum, nesterov, weight_decay)?,
        })
    }

    #[pyo3(signature = (params, grads = None))]
    pub fn step(
        &mut self,
        params: Vec<PyRef<'_, PyTensor>>,
        grads: Option<&PyGradStore>,
    ) -> PyResult<()> {
        optimizer_step_params(&params, grads, |p, g| self.inner.step(p, g))
    }

    pub fn zero_grad(&self, params: Vec<PyRef<'_, PyTensor>>) -> PyResult<()> {
        zero_grad_params(&params)
    }

    #[getter]
    pub fn lr(&self) -> f32 {
        self.inner.lr
    }

    #[setter]
    pub fn set_lr(&mut self, lr: f32) {
        self.inner.lr = lr;
    }
}

#[pyclass(name = "Adam", module = "ochreml._ochreml.nn", skip_from_py_object)]
#[derive(Clone)]
pub struct PyAdam {
    inner: Adam,
}

#[pymethods]
impl PyAdam {
    #[new]
    #[pyo3(signature = (lr = 1e-3, beta1 = 0.9, beta2 = 0.999, eps = 1e-8, weight_decay = 0.0))]
    pub fn new(lr: f32, beta1: f32, beta2: f32, eps: f32, weight_decay: f32) -> PyResult<Self> {
        Ok(Self {
            inner: Adam::new(lr, beta1, beta2, eps, weight_decay)?,
        })
    }

    #[pyo3(signature = (params, grads = None))]
    pub fn step(
        &mut self,
        params: Vec<PyRef<'_, PyTensor>>,
        grads: Option<&PyGradStore>,
    ) -> PyResult<()> {
        optimizer_step_params(&params, grads, |p, g| self.inner.step(p, g))
    }

    pub fn zero_grad(&self, params: Vec<PyRef<'_, PyTensor>>) -> PyResult<()> {
        zero_grad_params(&params)
    }

    #[getter]
    pub fn lr(&self) -> f32 {
        self.inner.lr
    }

    #[setter]
    pub fn set_lr(&mut self, lr: f32) {
        self.inner.lr = lr;
    }
}

#[pyclass(name = "AdamW", module = "ochreml._ochreml.nn", skip_from_py_object)]
#[derive(Clone)]
pub struct PyAdamW {
    inner: AdamW,
}

#[pymethods]
impl PyAdamW {
    #[new]
    #[pyo3(signature = (lr = 1e-3, beta1 = 0.9, beta2 = 0.999, eps = 1e-8, weight_decay = 0.01, device = "auto".to_string()))]
    pub fn new(
        lr: f32,
        beta1: f32,
        beta2: f32,
        eps: f32,
        weight_decay: f32,
        device: String,
    ) -> PyResult<Self> {
        let dev = parse_device(Some(&device))?;
        Ok(Self {
            inner: AdamW::new(lr, beta1, beta2, eps, weight_decay, dev)?,
        })
    }

    #[pyo3(signature = (params, grads = None))]
    pub fn step(
        &mut self,
        params: Vec<PyRef<'_, PyTensor>>,
        grads: Option<&PyGradStore>,
    ) -> PyResult<()> {
        optimizer_step_params(&params, grads, |p, g| self.inner.step(p, g))
    }

    pub fn zero_grad(&self, params: Vec<PyRef<'_, PyTensor>>) -> PyResult<()> {
        zero_grad_params(&params)
    }

    #[getter]
    pub fn lr(&self) -> f32 {
        self.inner.lr
    }

    #[setter]
    pub fn set_lr(&mut self, lr: f32) {
        self.inner.lr = lr;
    }
}

#[pyclass(
    name = "AdamW8bit",
    module = "ochreml._ochreml.nn",
    skip_from_py_object
)]
#[derive(Clone)]
pub struct PyAdamW8bit {
    inner: AdamW8bit,
}

#[pymethods]
impl PyAdamW8bit {
    #[new]
    #[pyo3(signature = (lr = 1e-3, beta1 = 0.9, beta2 = 0.999, eps = 1e-8, weight_decay = 0.01))]
    pub fn new(lr: f32, beta1: f32, beta2: f32, eps: f32, weight_decay: f32) -> PyResult<Self> {
        Ok(Self {
            inner: AdamW8bit::new(lr, beta1, beta2, eps, weight_decay)?,
        })
    }

    #[pyo3(signature = (params, grads = None))]
    pub fn step(
        &mut self,
        params: Vec<PyRef<'_, PyTensor>>,
        grads: Option<&PyGradStore>,
    ) -> PyResult<()> {
        optimizer_step_params(&params, grads, |p, g| self.inner.step(p, g))
    }

    pub fn zero_grad(&self, params: Vec<PyRef<'_, PyTensor>>) -> PyResult<()> {
        zero_grad_params(&params)
    }

    pub fn state_bytes(&self) -> usize {
        self.inner.state_bytes()
    }

    #[getter]
    pub fn lr(&self) -> f32 {
        self.inner.lr
    }

    #[setter]
    pub fn set_lr(&mut self, lr: f32) {
        self.inner.lr = lr;
    }
}

#[pyclass(name = "Muon", module = "ochreml._ochreml.nn", skip_from_py_object)]
#[derive(Clone)]
pub struct PyMuon {
    inner: Muon,
}

#[pymethods]
impl PyMuon {
    #[new]
    #[pyo3(signature = (lr = 0.02, momentum = 0.95, nesterov = true, ns_steps = 5, weight_decay = 0.01, adamw_lr = 1e-3, beta1 = 0.9, beta2 = 0.999, eps = 1e-8))]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        lr: f32,
        momentum: f32,
        nesterov: bool,
        ns_steps: usize,
        weight_decay: f32,
        adamw_lr: f32,
        beta1: f32,
        beta2: f32,
        eps: f32,
    ) -> PyResult<Self> {
        Ok(Self {
            inner: Muon::new(
                lr,
                momentum,
                nesterov,
                ns_steps,
                weight_decay,
                adamw_lr,
                beta1,
                beta2,
                eps,
            )?,
        })
    }

    #[pyo3(signature = (params, grads = None))]
    pub fn step(
        &mut self,
        params: Vec<PyRef<'_, PyTensor>>,
        grads: Option<&PyGradStore>,
    ) -> PyResult<()> {
        optimizer_step_params(&params, grads, |p, g| self.inner.step(p, g))
    }

    pub fn zero_grad(&self, params: Vec<PyRef<'_, PyTensor>>) -> PyResult<()> {
        zero_grad_params(&params)
    }

    #[getter]
    pub fn lr(&self) -> f32 {
        self.inner.lr
    }

    #[setter]
    pub fn set_lr(&mut self, lr: f32) {
        self.inner.lr = lr;
    }
}

#[pyfunction]
#[pyo3(signature = (params, max_norm, grads = None))]
pub fn clip_grad_norm_(
    params: Vec<PyRef<'_, PyTensor>>,
    max_norm: f32,
    mut grads: Option<PyRefMut<'_, PyGradStore>>,
) -> PyResult<f32> {
    let mut ids = Vec::with_capacity(params.len());
    for p in &params {
        if let Some(nid) = p.read_guard()?.node_id {
            ids.push(nid);
        }
    }
    if let Some(ref mut gs) = grads {
        return Ok(clip_grad_store_norm_(&mut gs.inner, &ids, max_norm));
    }
    Ok(THREAD_GRADS.with(|cell| {
        let mut store = cell.borrow_mut();
        clip_grad_store_norm_(&mut store, &ids, max_norm)
    }))
}

#[pyclass(name = "StepLR", module = "ochreml._ochreml.nn", skip_from_py_object)]
#[derive(Clone)]
pub struct PyStepLR {
    inner: StepLR,
}

#[pymethods]
impl PyStepLR {
    #[new]
    #[pyo3(signature = (base_lr, step_size, gamma = 0.1))]
    pub fn new(base_lr: f32, step_size: usize, gamma: f32) -> PyResult<Self> {
        Ok(Self {
            inner: StepLR::new(base_lr, step_size, gamma)?,
        })
    }

    pub fn get_lr(&self) -> f32 {
        self.inner.get_lr()
    }

    pub fn step(&mut self) -> f32 {
        self.inner.step()
    }

    #[getter]
    pub fn current_epoch(&self) -> usize {
        self.inner.current_epoch
    }
}

#[pyclass(
    name = "CosineAnnealingLR",
    module = "ochreml._ochreml.nn",
    skip_from_py_object
)]
#[derive(Clone)]
pub struct PyCosineAnnealingLR {
    inner: CosineAnnealingLR,
}

#[pymethods]
impl PyCosineAnnealingLR {
    #[new]
    #[pyo3(signature = (base_lr, t_max, eta_min = 0.0))]
    pub fn new(base_lr: f32, t_max: usize, eta_min: f32) -> PyResult<Self> {
        Ok(Self {
            inner: CosineAnnealingLR::new(base_lr, t_max, eta_min)?,
        })
    }

    pub fn get_lr(&self) -> f32 {
        self.inner.get_lr()
    }

    pub fn step(&mut self) -> f32 {
        self.inner.step()
    }

    #[getter]
    pub fn current_epoch(&self) -> usize {
        self.inner.current_epoch
    }
}

#[pyclass(
    name = "WarmupCosineLR",
    module = "ochreml._ochreml.nn",
    skip_from_py_object
)]
#[derive(Clone)]
pub struct PyWarmupCosineLR {
    inner: WarmupCosineLR,
}

#[pymethods]
impl PyWarmupCosineLR {
    #[new]
    #[pyo3(signature = (base_lr, warmup_steps, total_steps, min_lr = 0.0))]
    pub fn new(
        base_lr: f32,
        warmup_steps: usize,
        total_steps: usize,
        min_lr: f32,
    ) -> PyResult<Self> {
        Ok(Self {
            inner: WarmupCosineLR::new(base_lr, warmup_steps, total_steps, min_lr)?,
        })
    }

    pub fn get_lr(&self) -> f32 {
        self.inner.get_lr()
    }

    pub fn step(&mut self) -> f32 {
        self.inner.step()
    }

    #[getter]
    pub fn current_step(&self) -> usize {
        self.inner.current_step
    }
}

/// Registers all `_ochreml.nn` classes and functions on the `nn` PyModule.
pub fn register_nn_submodule(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyTensor>()?;
    m.add_class::<PyGradStore>()?;
    m.add_class::<PySequential>()?;
    m.add_class::<PyBpeTokenizer>()?;
    m.add_class::<PyStreamDecoder>()?;
    m.add_class::<PyDecodeSession>()?;
    m.add_class::<PyTokenDataset>()?;
    m.add_class::<PyCausalLM>()?;
    m.add_class::<PyLoRALinear>()?;
    m.add_class::<PyLoRAAdapterState>()?;
    m.add_class::<PyKVCache>()?;
    m.add_class::<PyResidualBlock>()?;
    m.add_class::<PyRNN>()?;
    m.add_class::<PyGRU>()?;
    m.add_class::<PyLSTM>()?;
    m.add_class::<PyMultiHeadAttention>()?;
    m.add_class::<PySwiGLU>()?;
    m.add_class::<PyFeedForward>()?;
    m.add_class::<PyTransformerEncoderLayer>()?;
    m.add_class::<PyTransformerEncoder>()?;
    m.add_class::<PyTransformerDecoderLayer>()?;
    m.add_class::<PyTransformerDecoder>()?;
    m.add_class::<PySGD>()?;
    m.add_class::<PyAdam>()?;
    m.add_class::<PyAdamW>()?;
    m.add_class::<PyAdamW8bit>()?;
    m.add_class::<PyMuon>()?;
    m.add_class::<PyStepLR>()?;
    m.add_class::<PyCosineAnnealingLR>()?;
    m.add_class::<PyWarmupCosineLR>()?;

    m.add_function(wrap_pyfunction!(enter_no_grad, m)?)?;
    m.add_function(wrap_pyfunction!(exit_no_grad, m)?)?;
    m.add_function(wrap_pyfunction!(py_is_grad_enabled, m)?)?;
    m.add_function(wrap_pyfunction!(clear_autograd_tape, m)?)?;
    m.add_function(wrap_pyfunction!(clear_grad_store, m)?)?;
    m.add_function(wrap_pyfunction!(init_linear_params, m)?)?;
    m.add_function(wrap_pyfunction!(linear_forward, m)?)?;
    m.add_function(wrap_pyfunction!(init_conv2d_params, m)?)?;
    m.add_function(wrap_pyfunction!(conv2d_forward, m)?)?;
    m.add_function(wrap_pyfunction!(init_depthwise_conv2d_params, m)?)?;
    m.add_function(wrap_pyfunction!(depthwise_conv2d_forward, m)?)?;
    m.add_function(wrap_pyfunction!(max_pool2d_forward, m)?)?;
    m.add_function(wrap_pyfunction!(avg_pool2d_forward, m)?)?;
    m.add_function(wrap_pyfunction!(global_avg_pool2d_forward, m)?)?;
    m.add_function(wrap_pyfunction!(batch_norm2d_forward, m)?)?;
    m.add_function(wrap_pyfunction!(flatten_forward, m)?)?;
    m.add_function(wrap_pyfunction!(layer_norm_forward, m)?)?;
    m.add_function(wrap_pyfunction!(rms_norm_forward, m)?)?;
    m.add_function(wrap_pyfunction!(init_embedding_params, m)?)?;
    m.add_function(wrap_pyfunction!(embedding_forward, m)?)?;
    m.add_function(wrap_pyfunction!(init_embedding_bag_params, m)?)?;
    m.add_function(wrap_pyfunction!(embedding_bag_forward, m)?)?;
    m.add_function(wrap_pyfunction!(init_grouped_embedding_bag_params, m)?)?;
    m.add_function(wrap_pyfunction!(grouped_embedding_bag_forward, m)?)?;
    m.add_function(wrap_pyfunction!(init_routed_linear_params, m)?)?;
    m.add_function(wrap_pyfunction!(routed_linear_forward, m)?)?;
    m.add_function(wrap_pyfunction!(dropout_forward, m)?)?;
    m.add_function(wrap_pyfunction!(positional_encoding_forward, m)?)?;
    m.add_function(wrap_pyfunction!(rope_forward, m)?)?;
    m.add_function(wrap_pyfunction!(sdpa_forward, m)?)?;
    m.add_function(wrap_pyfunction!(mse_loss, m)?)?;
    m.add_function(wrap_pyfunction!(cross_entropy_loss, m)?)?;
    m.add_function(wrap_pyfunction!(clip_grad_norm_, m)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        TAG_NN_CAUSAL_LM_COMPACT, TAG_NN_SEQUENTIAL, TAG_NN_STATE_DICT, TAG_NN_TRANSFORMER_LM,
    };

    #[test]
    fn test_nn_py_binding_parsers_and_dit_tags() {
        assert_eq!(TAG_NN_SEQUENTIAL, 100);
        assert_eq!(TAG_NN_TRANSFORMER_LM, 101);
        assert_eq!(TAG_NN_STATE_DICT, 102);
        assert_eq!(TAG_NN_CAUSAL_LM_COMPACT, 103);
        assert_eq!(parse_kv_dtype("f32").unwrap(), KVCacheDType::F32);
        assert_eq!(parse_kv_dtype("f16").unwrap(), KVCacheDType::F16);
        assert_eq!(parse_kv_dtype("q8_0").unwrap(), KVCacheDType::Q8_0);
        assert!(parse_kv_dtype("q4_0").is_err());

        assert_eq!(parse_dtype("float32").unwrap(), DType::F32);
        assert_eq!(parse_dtype("f32").unwrap(), DType::F32);
        assert_eq!(parse_dtype("bfloat16").unwrap(), DType::BF16);
        assert_eq!(parse_dtype("bf16").unwrap(), DType::BF16);
        assert_eq!(parse_dtype("float16").unwrap(), DType::F16);
        assert_eq!(parse_dtype("f16").unwrap(), DType::F16);
        assert!(parse_dtype("int8").is_err());

        assert_eq!(parse_optim_kind("adamw").unwrap(), OptimKind::AdamW);
        assert_eq!(parse_optim_kind("Adam").unwrap(), OptimKind::Adam);
        assert_eq!(parse_optim_kind("SGD").unwrap(), OptimKind::SGD);
        assert!(parse_optim_kind("rmsprop").is_err());

        assert_eq!(
            parse_loss_kind("cross_entropy").unwrap(),
            LossKind::CrossEntropy
        );
        assert_eq!(parse_loss_kind("mse").unwrap(), LossKind::MSE);
        assert_eq!(parse_reduction("mean").unwrap(), Reduction::Mean);
        assert_eq!(parse_reduction("sum").unwrap(), Reduction::Sum);
        assert_eq!(parse_reduction("none").unwrap(), Reduction::None);
        assert_eq!(parse_nonlinearity("tanh").unwrap(), RnnNonlinearity::Tanh);
        assert_eq!(parse_nonlinearity("relu").unwrap(), RnnNonlinearity::Relu);
    }
}
