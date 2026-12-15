// OchreML GGML-Compatible Quantized Tensor Storage & Fused Dequant-GEMV (*≧ω≦*)
// Supports F32, BF16, F16, Q8_0, Q4_0, Q5_0, Q4_K, Q5_K, Q6_K, and QLoRA NF4 block layouts,
// runtime-dispatched x86_64 AVX2+FMA / aarch64 NEON / portable scalar dot kernels,
// and Rayon row-parallel matvec / tiled matmul_nt / tiled backward matmul_nn execution.

use crate::device::DeviceType;
use crate::error::{OchreError, OchreResult};
use crate::nn::dtype::{bf16_to_f32, f16_to_f32, f32_to_bf16, f32_to_f16};
use crate::nn::gemm_f32::sgemm_serial;
use rayon::prelude::*;
use std::cell::RefCell;
use std::sync::atomic::{AtomicU64, Ordering};

static NEXT_WGPU_QUANT_ID: AtomicU64 = AtomicU64::new(1);

#[inline]
fn next_wgpu_quant_id() -> u64 {
    NEXT_WGPU_QUANT_ID.fetch_add(1, Ordering::Relaxed)
}

thread_local! {
    static QUANT_PREFILL_TILE: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
    static QUANT_OUT_T: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
}

/// Minimum matrix element count (`rows * cols`) before enabling Rayon row parallelism.
const QUANT_RAYON_THRESHOLD: usize = 16_384;

/// Exact 16-level QLoRA NormalFloat codebook (`NF4`) (＾ω＾).
#[allow(clippy::excessive_precision)]
pub const NF4_CODEBOOK: [f32; 16] = [
    -1.0,
    -0.6961928009986877,
    -0.5250730514526367,
    -0.39491748809814453,
    -0.28444138169288635,
    -0.18477343022823334,
    -0.09105003625154495,
    0.0,
    0.07958029955625534,
    0.16093020141124725,
    0.24611230194568634,
    0.33791524171829224,
    0.44070982933044434,
    0.5626170039176941,
    0.7229568362236023,
    1.0,
];

/// GGML-compatible and QLoRA weight quantization formats supported by OchreML (＾▽＾).
#[allow(non_camel_case_types)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QuantType {
    F32,
    BF16,
    F16,
    Q8_0,
    Q4_0,
    Q4_K,
    Q6_K,
    Q5_0,
    Q5_K,
    NF4,
}

impl QuantType {
    /// Returns the compact binary `.dit` tag for this quantization format.
    #[inline]
    pub const fn to_tag(self) -> u8 {
        match self {
            QuantType::F32 => 0,
            QuantType::BF16 => 1,
            QuantType::F16 => 2,
            QuantType::Q8_0 => 3,
            QuantType::Q4_0 => 4,
            QuantType::Q4_K => 5,
            QuantType::Q6_K => 6,
            QuantType::Q5_0 => 7,
            QuantType::Q5_K => 8,
            QuantType::NF4 => 9,
        }
    }

    /// Reconstructs a `QuantType` from its `.dit` binary tag.
    pub fn from_tag(tag: u8) -> OchreResult<Self> {
        match tag {
            0 => Ok(QuantType::F32),
            1 => Ok(QuantType::BF16),
            2 => Ok(QuantType::F16),
            3 => Ok(QuantType::Q8_0),
            4 => Ok(QuantType::Q4_0),
            5 => Ok(QuantType::Q4_K),
            6 => Ok(QuantType::Q6_K),
            7 => Ok(QuantType::Q5_0),
            8 => Ok(QuantType::Q5_K),
            9 => Ok(QuantType::NF4),
            _ => Err(OchreError::InvalidParameter(format!(
                "Unknown QuantType tag {tag}; expected 0..=9 ( >_< )"
            ))),
        }
    }

    /// Parses a user-facing quantization name (e.g., `"q4_k_m"`, `"q8_0"`, `"nf4"`, `"bf16"`).
    pub fn from_str_name(s: &str) -> OchreResult<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "f32" | "float32" => Ok(QuantType::F32),
            "bf16" | "bfloat16" => Ok(QuantType::BF16),
            "f16" | "float16" => Ok(QuantType::F16),
            "q8_0" => Ok(QuantType::Q8_0),
            "q4_0" => Ok(QuantType::Q4_0),
            "q4_k" | "q4_k_m" => Ok(QuantType::Q4_K),
            "q6_k" => Ok(QuantType::Q6_K),
            "q5_0" => Ok(QuantType::Q5_0),
            "q5_k" | "q5_k_m" => Ok(QuantType::Q5_K),
            "nf4" => Ok(QuantType::NF4),
            other => Err(OchreError::InvalidParameter(format!(
                "Unsupported quantization type '{other}'. Supported: f32, bf16, f16, q8_0, q4_0, q5_0, q4_k, q4_k_m, q5_k, q5_k_m, q6_k, nf4 ( >_< )"
            ))),
        }
    }

    /// Number of scalar elements per quantization block.
    #[inline]
    pub const fn block_size(self) -> usize {
        match self {
            QuantType::F32 | QuantType::BF16 | QuantType::F16 => 1,
            QuantType::Q8_0 | QuantType::Q4_0 | QuantType::Q5_0 => 32,
            QuantType::NF4 => 64,
            QuantType::Q4_K | QuantType::Q5_K | QuantType::Q6_K => 256,
        }
    }

    /// Byte size of a single quantization block.
    #[inline]
    pub const fn block_bytes(self) -> usize {
        match self {
            QuantType::F32 => 4,
            QuantType::BF16 | QuantType::F16 => 2,
            QuantType::Q8_0 => 34,
            QuantType::Q4_0 => 18,
            QuantType::Q5_0 => 22,
            QuantType::NF4 => 34,
            QuantType::Q4_K => 144,
            QuantType::Q5_K => 176,
            QuantType::Q6_K => 210,
        }
    }

    /// Validates `cols > 0` and block-size alignment, returning the byte stride per row.
    pub fn row_bytes(self, cols: usize) -> OchreResult<usize> {
        let bs = self.block_size();
        if cols == 0 || !cols.is_multiple_of(bs) {
            return Err(OchreError::InvalidParameter(format!(
                "Column count {cols} must be > 0 and divisible by block size {bs} for QuantType::{self}"
            )));
        }
        (cols / bs)
            .checked_mul(self.block_bytes())
            .ok_or_else(|| OchreError::InvalidParameter("Row byte size overflow".to_string()))
    }
}

impl std::fmt::Display for QuantType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let name = match self {
            QuantType::F32 => "f32",
            QuantType::BF16 => "bf16",
            QuantType::F16 => "f16",
            QuantType::Q8_0 => "q8_0",
            QuantType::Q4_0 => "q4_0",
            QuantType::Q4_K => "q4_k",
            QuantType::Q6_K => "q6_k",
            QuantType::Q5_0 => "q5_0",
            QuantType::Q5_K => "q5_k",
            QuantType::NF4 => "nf4",
        };
        write!(f, "{name}")
    }
}

/// Resolves a compatible `QuantType` when `cols` does not align to the requested block size (＾ω＾).
pub fn resolve_tensor_quant(requested: QuantType, cols: usize) -> QuantType {
    match requested {
        QuantType::Q4_K | QuantType::Q5_K | QuantType::Q6_K => {
            if cols.is_multiple_of(256) {
                requested
            } else if cols.is_multiple_of(32) {
                QuantType::Q8_0
            } else {
                QuantType::F16
            }
        }
        QuantType::NF4 => {
            if cols.is_multiple_of(64) {
                QuantType::NF4
            } else if cols.is_multiple_of(32) {
                QuantType::Q8_0
            } else {
                QuantType::F16
            }
        }
        QuantType::Q8_0 | QuantType::Q4_0 | QuantType::Q5_0 => {
            if cols.is_multiple_of(32) {
                requested
            } else {
                QuantType::F16
            }
        }
        QuantType::F32 | QuantType::BF16 | QuantType::F16 => requested,
    }
}

/// Row-major quantized weight matrix `[rows, cols]` with GGML block layout (＾▽＾).
/// Uses a manual `Clone` allocating a fresh `wgpu_id` and `Drop` eviction so cloned instances
/// never evict the original instance's cached `wgpu` GPU buffer.
#[derive(Debug)]
pub struct QuantizedMatrix {
    pub rows: usize,
    pub cols: usize,
    pub qtype: QuantType,
    pub data: Vec<u8>,
    wgpu_id: u64,
}

impl Clone for QuantizedMatrix {
    fn clone(&self) -> Self {
        Self {
            rows: self.rows,
            cols: self.cols,
            qtype: self.qtype,
            data: self.data.clone(),
            wgpu_id: next_wgpu_quant_id(),
        }
    }
}

impl PartialEq for QuantizedMatrix {
    fn eq(&self, other: &Self) -> bool {
        self.rows == other.rows
            && self.cols == other.cols
            && self.qtype == other.qtype
            && self.data == other.data
    }
}

impl Drop for QuantizedMatrix {
    fn drop(&mut self) {
        #[cfg(feature = "wgpu-backend")]
        crate::backends::wgpu_gpu::evict_wgpu_quant_buffer(self.wgpu_id);
    }
}

impl QuantizedMatrix {
    /// Returns the monotonic cache ID used by the `wgpu` quantized buffer cache.
    #[inline]
    pub fn wgpu_cache_id(&self) -> u64 {
        self.wgpu_id
    }

    /// Wraps pre-packed quantized bytes after validating alignment and exact byte length.
    pub fn from_raw(
        rows: usize,
        cols: usize,
        qtype: QuantType,
        data: Vec<u8>,
    ) -> OchreResult<Self> {
        let row_bytes = qtype.row_bytes(cols)?;
        let expected = rows.checked_mul(row_bytes).ok_or_else(|| {
            OchreError::InvalidParameter("QuantizedMatrix byte length overflow".to_string())
        })?;
        if data.len() != expected {
            return Err(OchreError::InvalidParameter(format!(
                "QuantizedMatrix byte length mismatch for {rows}x{cols} ({qtype}): expected {expected} bytes, got {}",
                data.len()
            )));
        }
        Ok(Self {
            rows,
            cols,
            qtype,
            data,
            wgpu_id: next_wgpu_quant_id(),
        })
    }

    /// Quantizes a contiguous row-major `[rows, cols]` `f32` matrix into `qtype`.
    pub fn quantize_from_f32(
        data: &[f32],
        rows: usize,
        cols: usize,
        qtype: QuantType,
    ) -> OchreResult<Self> {
        let row_bytes = qtype.row_bytes(cols)?;
        let expected_elems = rows.checked_mul(cols).ok_or_else(|| {
            OchreError::InvalidParameter("QuantizedMatrix element count overflow".to_string())
        })?;
        if data.len() != expected_elems {
            return Err(OchreError::InvalidParameter(format!(
                "Source f32 length mismatch for {rows}x{cols}: expected {expected_elems}, got {}",
                data.len()
            )));
        }
        let total_bytes = rows.checked_mul(row_bytes).ok_or_else(|| {
            OchreError::InvalidParameter("QuantizedMatrix byte length overflow".to_string())
        })?;
        let mut packed = vec![0u8; total_bytes];

        if rows > 0 {
            if expected_elems >= QUANT_RAYON_THRESHOLD && rows > 1 {
                packed
                    .par_chunks_mut(row_bytes)
                    .zip(data.par_chunks(cols))
                    .for_each(|(dst_row, src_row)| {
                        quantize_row(src_row, dst_row, qtype);
                    });
            } else {
                for (dst_row, src_row) in packed.chunks_mut(row_bytes).zip(data.chunks_exact(cols))
                {
                    quantize_row(src_row, dst_row, qtype);
                }
            }
        }

        Ok(Self {
            rows,
            cols,
            qtype,
            data: packed,
            wgpu_id: next_wgpu_quant_id(),
        })
    }

    /// Total byte size of the quantized payload.
    #[inline]
    pub fn byte_len(&self) -> usize {
        self.data.len()
    }

    /// Dequantizes a single row `row` into `out[..self.cols]` (useful for embedding lookups).
    pub fn gather_row_f32(&self, row: usize, out: &mut [f32]) -> OchreResult<()> {
        if row >= self.rows {
            return Err(OchreError::InvalidParameter(format!(
                "Row index {row} out of bounds for QuantizedMatrix with {} rows",
                self.rows
            )));
        }
        if out.len() != self.cols {
            return Err(OchreError::InvalidParameter(format!(
                "Output slice length {} must equal matrix cols {}",
                out.len(),
                self.cols
            )));
        }
        let row_bytes = self.qtype.row_bytes(self.cols)?;
        let start = row * row_bytes;
        dequantize_row(&self.data[start..start + row_bytes], out, self.qtype);
        Ok(())
    }

    /// Dequantizes a contiguous slice of rows `[row_start..row_start + row_count]` into `out` (＾ω＾).
    pub fn dequantize_row_slice(
        &self,
        row_start: usize,
        row_count: usize,
        out: &mut [f32],
    ) -> OchreResult<()> {
        let row_end = row_start.checked_add(row_count).ok_or_else(|| {
            OchreError::InvalidParameter("Row slice range overflow ( >_< )".to_string())
        })?;
        if row_end > self.rows {
            return Err(OchreError::InvalidParameter(format!(
                "Row slice [{row_start}..{row_end}) out of bounds for QuantizedMatrix with {} rows ( >_< )",
                self.rows
            )));
        }
        let expected_elems = row_count.checked_mul(self.cols).ok_or_else(|| {
            OchreError::InvalidParameter(
                "Dequantized slice element count overflow ( >_< )".to_string(),
            )
        })?;
        if out.len() != expected_elems {
            return Err(OchreError::InvalidParameter(format!(
                "Output slice length {} must equal row_count ({row_count}) * cols ({}) ( >_< )",
                out.len(),
                self.cols
            )));
        }
        if row_count == 0 {
            return Ok(());
        }
        let row_bytes = self.qtype.row_bytes(self.cols)?;
        let src = &self.data[row_start * row_bytes..row_end * row_bytes];
        if expected_elems >= QUANT_RAYON_THRESHOLD && row_count > 1 {
            let cols = self.cols;
            let qtype = self.qtype;
            out.par_chunks_mut(cols)
                .zip(src.par_chunks(row_bytes))
                .for_each(|(dst_row, src_row)| {
                    dequantize_row(src_row, dst_row, qtype);
                });
        } else {
            for (dst_row, src_row) in out
                .chunks_exact_mut(self.cols)
                .zip(src.chunks_exact(row_bytes))
            {
                dequantize_row(src_row, dst_row, self.qtype);
            }
        }
        Ok(())
    }

    /// Computes fused dequantized matrix-vector product `out = W * x`.
    pub fn matvec_f32(&self, x: &[f32], out: &mut [f32], device: &DeviceType) -> OchreResult<()> {
        if x.len() != self.cols {
            return Err(OchreError::MatvecDimensionMismatch {
                cols: self.cols,
                len: x.len(),
            });
        }
        if out.len() != self.rows {
            return Err(OchreError::DimensionMismatch {
                expected_rows: self.rows,
                expected_cols: 1,
                actual_rows: out.len(),
                actual_cols: 1,
            });
        }
        if self.rows == 0 {
            return Ok(());
        }

        #[cfg(feature = "cuda-dynamic")]
        if matches!(device, DeviceType::Gpu(_) | DeviceType::MultiGpu(_)) {
            let gpu_id = match device {
                DeviceType::Gpu(id) => *id,
                DeviceType::MultiGpu(ids) => ids.first().copied().unwrap_or(0),
                _ => 0,
            };
            if let Some(res) = crate::backends::cuda_nn::cuda_quant_matvec_f32(
                gpu_id, &self.data, self.rows, self.cols, self.qtype, x, out,
            ) {
                return res;
            }
        }
        #[cfg(feature = "wgpu-backend")]
        if matches!(device, DeviceType::Wgpu)
            && let Some(res) = crate::backends::wgpu_gpu::wgpu_quant_matvec_f32(
                self.wgpu_id,
                &self.data,
                self.rows,
                self.cols,
                self.qtype,
                x,
                out,
            )
        {
            return res;
        }
        let _ = device;

        let row_bytes = self.qtype.row_bytes(self.cols)?;
        let isa = detect_quant_isa();
        let elems = self.rows.saturating_mul(self.cols);

        if elems >= QUANT_RAYON_THRESHOLD && self.rows > 1 {
            // Cap thread fan-out on high-core CPUs (e.g., 224 vCPU TPU hosts) for small/medium matrices
            // to prevent Rayon barrier contention while keeping full throughput on large projections.
            let max_threads = if elems < 2_000_000 { 16 } else { usize::MAX };
            let eff_threads = rayon::current_num_threads().min(max_threads).max(1);
            let chunk_rows = (self.rows / (eff_threads * 2))
                .clamp(4, 32)
                .next_multiple_of(2);
            out.par_chunks_mut(chunk_rows)
                .zip(self.data.par_chunks(chunk_rows * row_bytes))
                .for_each(|(out_chunk, data_chunk)| {
                    matvec_rows_chunk(data_chunk, row_bytes, x, out_chunk, self.qtype, isa);
                });
        } else {
            matvec_rows_chunk(&self.data, row_bytes, x, out, self.qtype, isa);
        }
        Ok(())
    }

    /// Computes two matrix-vector products (`out0 = w0 * x`, `out1 = w1 * x`) sharing `x` in one parallel dispatch (＾▽＾).
    pub fn matvec_2_f32(
        w0: &Self,
        w1: &Self,
        x: &[f32],
        out0: &mut [f32],
        out1: &mut [f32],
        device: &DeviceType,
    ) -> OchreResult<()> {
        if *device != DeviceType::Cpu {
            w0.matvec_f32(x, out0, device)?;
            return w1.matvec_f32(x, out1, device);
        }
        if x.len() != w0.cols || x.len() != w1.cols {
            return Err(OchreError::MatvecDimensionMismatch {
                cols: w0.cols,
                len: x.len(),
            });
        }
        if out0.len() != w0.rows || out1.len() != w1.rows {
            return Err(OchreError::DimensionMismatch {
                expected_rows: w0.rows,
                expected_cols: 1,
                actual_rows: out0.len(),
                actual_cols: 1,
            });
        }
        let total_elems = w0
            .rows
            .saturating_mul(w0.cols)
            .saturating_add(w1.rows.saturating_mul(w1.cols));
        if total_elems < QUANT_RAYON_THRESHOLD {
            w0.matvec_f32(x, out0, device)?;
            return w1.matvec_f32(x, out1, device);
        }
        let (r0, r1) = rayon::join(
            || w0.matvec_f32(x, out0, device),
            || w1.matvec_f32(x, out1, device),
        );
        r0?;
        r1
    }

    /// Computes three matrix-vector products (`Q, K, V`) sharing `x` in one parallel dispatch (*≧ω≦*).
    #[allow(clippy::too_many_arguments)]
    pub fn matvec_3_f32(
        w0: &Self,
        w1: &Self,
        w2: &Self,
        x: &[f32],
        out0: &mut [f32],
        out1: &mut [f32],
        out2: &mut [f32],
        device: &DeviceType,
    ) -> OchreResult<()> {
        if *device != DeviceType::Cpu {
            w0.matvec_f32(x, out0, device)?;
            w1.matvec_f32(x, out1, device)?;
            return w2.matvec_f32(x, out2, device);
        }
        let total_elems = w0
            .rows
            .saturating_mul(w0.cols)
            .saturating_add(w1.rows.saturating_mul(w1.cols))
            .saturating_add(w2.rows.saturating_mul(w2.cols));
        if total_elems < QUANT_RAYON_THRESHOLD {
            w0.matvec_f32(x, out0, device)?;
            w1.matvec_f32(x, out1, device)?;
            return w2.matvec_f32(x, out2, device);
        }
        let (r0, (r1, r2)) = rayon::join(
            || w0.matvec_f32(x, out0, device),
            || {
                rayon::join(
                    || w1.matvec_f32(x, out1, device),
                    || w2.matvec_f32(x, out2, device),
                )
            },
        );
        r0?;
        r1?;
        r2
    }

    /// Computes fused dequantized matrix-matrix product `out = x * W^T` for `x: [seq_len, cols]`.
    pub fn matmul_nt_f32(
        &self,
        x: &[f32],
        seq_len: usize,
        out: &mut [f32],
        device: &DeviceType,
    ) -> OchreResult<()> {
        let expected_x = seq_len.checked_mul(self.cols).ok_or_else(|| {
            OchreError::InvalidParameter("Input activation size overflow".to_string())
        })?;
        let expected_out = seq_len.checked_mul(self.rows).ok_or_else(|| {
            OchreError::InvalidParameter("Output activation size overflow".to_string())
        })?;
        if x.len() != expected_x {
            return Err(OchreError::InvalidParameter(format!(
                "Input x length {} must equal seq_len ({seq_len}) * cols ({})",
                x.len(),
                self.cols
            )));
        }
        if out.len() != expected_out {
            return Err(OchreError::InvalidParameter(format!(
                "Output length {} must equal seq_len ({seq_len}) * rows ({})",
                out.len(),
                self.rows
            )));
        }
        if seq_len == 0 || self.rows == 0 {
            return Ok(());
        }
        if seq_len == 1 {
            return self.matvec_f32(x, out, device);
        }

        let row_bytes = self.qtype.row_bytes(self.cols)?;
        // Tiled single-pass dequantization + AVX2/FMA `sgemm_serial` (`W_tile[br, K] @ X[S, K]^T`)
        // avoids re-reading and re-dequantizing weights `seq_len` times during prompt prefill.
        const TILE_ROWS: usize = 32;
        const MAX_OUT_T_BYTES: usize = 16_777_216;
        let cols = self.cols;
        let rows = self.rows;
        let qtype = self.qtype;
        let total_work = seq_len.saturating_mul(rows).saturating_mul(cols);

        if seq_len.saturating_mul(rows).saturating_mul(4) <= MAX_OUT_T_BYTES {
            let need_out_t = rows * seq_len;
            return QUANT_OUT_T.with(|out_cell| {
                let mut out_t_vec = out_cell.borrow_mut();
                if out_t_vec.len() < need_out_t {
                    out_t_vec.resize(need_out_t, 0.0);
                }
                let out_t = &mut out_t_vec[..need_out_t];

                let run_tile = |tile_out: &mut [f32], data_tile: &[u8]| -> OchreResult<()> {
                    let br = tile_out.len() / seq_len;
                    QUANT_PREFILL_TILE.with(|cell| {
                        let mut w_buf = cell.borrow_mut();
                        let need = br * cols;
                        if w_buf.len() < need {
                            w_buf.resize(need, 0.0);
                        }
                        let w_tile = &mut w_buf[..need];
                        for (dst_row, src_row) in w_tile
                            .chunks_exact_mut(cols)
                            .zip(data_tile.chunks_exact(row_bytes))
                        {
                            dequantize_row(src_row, dst_row, qtype);
                        }
                        sgemm_serial(
                            br, seq_len, cols, w_tile, x, tile_out, false, true, 1.0, 0.0,
                        )
                    })
                };

                if total_work >= QUANT_RAYON_THRESHOLD && rows > TILE_ROWS {
                    out_t
                        .par_chunks_mut(TILE_ROWS * seq_len)
                        .zip(self.data.par_chunks(TILE_ROWS * row_bytes))
                        .try_for_each(|(tile_out, data_tile)| run_tile(tile_out, data_tile))?;
                } else {
                    for (tile_out, data_tile) in out_t
                        .chunks_mut(TILE_ROWS * seq_len)
                        .zip(self.data.chunks(TILE_ROWS * row_bytes))
                    {
                        run_tile(tile_out, data_tile)?;
                    }
                }

                // Transpose `[rows, seq_len]` -> `[seq_len, rows]`
                for r in 0..rows {
                    let src_row = &out_t[r * seq_len..(r + 1) * seq_len];
                    for (t, &val) in src_row.iter().enumerate() {
                        out[t * rows + r] = val;
                    }
                }
                Ok(())
            });
        }

        // Large output path (> 16 MB): stream TILE_ROWS=32 tiles per disjoint token slice
        // directly into `out[seq_len, rows]` with zero unsafe and bounded per-thread RAM.
        let chunk_t = seq_len
            .div_ceil(rayon::current_num_threads().max(1))
            .clamp(16, 64);
        let data = &self.data;
        out.par_chunks_mut(chunk_t * rows)
            .zip(x.par_chunks(chunk_t * cols))
            .try_for_each(|(out_chunk, x_chunk)| -> OchreResult<()> {
                let c = out_chunk.len() / rows;
                QUANT_PREFILL_TILE.with(|cell| {
                    let mut buf = cell.borrow_mut();
                    for (tile_idx, data_tile) in data.chunks(TILE_ROWS * row_bytes).enumerate() {
                        let r_start = tile_idx * TILE_ROWS;
                        let br = data_tile.len() / row_bytes;
                        let need_w = br * cols;
                        let need_out = c * br;
                        if buf.len() < need_w + need_out {
                            buf.resize(need_w + need_out, 0.0);
                        }
                        let (w_tile, rest) = buf.split_at_mut(need_w);
                        let tile_out = &mut rest[..need_out];
                        for (dst_row, src_row) in w_tile
                            .chunks_exact_mut(cols)
                            .zip(data_tile.chunks_exact(row_bytes))
                        {
                            dequantize_row(src_row, dst_row, qtype);
                        }
                        sgemm_serial(
                            c, br, cols, x_chunk, w_tile, tile_out, false, true, 1.0, 0.0,
                        )?;
                        for t in 0..c {
                            out_chunk[t * rows + r_start..t * rows + r_start + br]
                                .copy_from_slice(&tile_out[t * br..(t + 1) * br]);
                        }
                    }
                    Ok(())
                })
            })
    }

    /// Computes fused dequantized backward matrix-matrix product `dX = beta * dX + dY * W`
    /// where `dy: [seq_len, rows]`, `W: [rows, cols]`, and `dx_out: [seq_len, cols]` (＾▽＾).
    ///
    /// Streams `TILE_ROWS` (up to 32) dequantized rows of `W` per disjoint token slice
    /// without ever dequantizing the full weight matrix.
    pub fn matmul_nn_f32(
        &self,
        dy: &[f32],
        seq_len: usize,
        dx_out: &mut [f32],
        beta: f32,
        device: &DeviceType,
    ) -> OchreResult<()> {
        let expected_dy = seq_len.checked_mul(self.rows).ok_or_else(|| {
            OchreError::InvalidParameter("matmul_nn_f32 dy size overflow ( >_< )".to_string())
        })?;
        let expected_dx = seq_len.checked_mul(self.cols).ok_or_else(|| {
            OchreError::InvalidParameter("matmul_nn_f32 dx_out size overflow ( >_< )".to_string())
        })?;
        if dy.len() != expected_dy {
            return Err(OchreError::InvalidParameter(format!(
                "Input dy length {} must equal seq_len ({seq_len}) * rows ({}) ( >_< )",
                dy.len(),
                self.rows
            )));
        }
        if dx_out.len() != expected_dx {
            return Err(OchreError::InvalidParameter(format!(
                "Output dx_out length {} must equal seq_len ({seq_len}) * cols ({}) ( >_< )",
                dx_out.len(),
                self.cols
            )));
        }
        if seq_len == 0 || self.cols == 0 {
            return Ok(());
        }
        if self.rows == 0 {
            if beta == 0.0 {
                dx_out.fill(0.0);
            } else if beta != 1.0 {
                for v in dx_out.iter_mut() {
                    *v *= beta;
                }
            }
            return Ok(());
        }
        let _ = device;

        let row_bytes = self.qtype.row_bytes(self.cols)?;
        let cols = self.cols;
        let rows = self.rows;
        let qtype = self.qtype;
        let data = &self.data;
        const TILE_ROWS: usize = 32;
        // Keep thread-local QUANT_PREFILL_TILE bounded under 256 KB per thread.
        let tile_rows = (65_536 / cols).clamp(1, TILE_ROWS);

        let run_token_chunk = |dy_chunk: &[f32], dx_chunk: &mut [f32]| -> OchreResult<()> {
            let c = dx_chunk.len() / cols;
            QUANT_PREFILL_TILE.with(|cell| {
                let mut buf = cell.borrow_mut();
                for (tile_idx, data_tile) in data.chunks(tile_rows * row_bytes).enumerate() {
                    let r_start = tile_idx * tile_rows;
                    let br = data_tile.len() / row_bytes;
                    let need_w = br * cols;
                    let need_dy = if br == rows { 0 } else { c * br };
                    if buf.len() < need_w + need_dy {
                        buf.resize(need_w + need_dy, 0.0);
                    }
                    let (w_tile, rest) = buf.split_at_mut(need_w);
                    for (dst_row, src_row) in w_tile
                        .chunks_exact_mut(cols)
                        .zip(data_tile.chunks_exact(row_bytes))
                    {
                        dequantize_row(src_row, dst_row, qtype);
                    }
                    let dy_tile: &[f32] = if br == rows {
                        dy_chunk
                    } else {
                        let dy_pack = &mut rest[..need_dy];
                        for t in 0..c {
                            dy_pack[t * br..(t + 1) * br].copy_from_slice(
                                &dy_chunk[t * rows + r_start..t * rows + r_start + br],
                            );
                        }
                        dy_pack
                    };
                    let tile_beta = if tile_idx == 0 { beta } else { 1.0 };
                    sgemm_serial(
                        c, cols, br, dy_tile, w_tile, dx_chunk, false, false, 1.0, tile_beta,
                    )?;
                }
                Ok(())
            })
        };

        let total_work = seq_len.saturating_mul(rows).saturating_mul(cols);
        if total_work >= QUANT_RAYON_THRESHOLD && seq_len > 1 {
            let chunk_t = seq_len
                .div_ceil(rayon::current_num_threads().max(1))
                .clamp(1, 32);
            dx_out
                .par_chunks_mut(chunk_t * cols)
                .zip(dy.par_chunks(chunk_t * rows))
                .try_for_each(|(dx_c, dy_c)| run_token_chunk(dy_c, dx_c))?;
        } else {
            run_token_chunk(dy, dx_out)?;
        }
        Ok(())
    }
}

// ============================================================================
// Runtime ISA Detection
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[allow(dead_code)]
enum QuantIsa {
    Scalar,
    Avx2Fma,
    Avx2FmaF16c,
    Neon,
}

#[inline]
fn detect_quant_isa() -> QuantIsa {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            if std::arch::is_x86_feature_detected!("f16c") {
                return QuantIsa::Avx2FmaF16c;
            }
            return QuantIsa::Avx2Fma;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            return QuantIsa::Neon;
        }
    }
    QuantIsa::Scalar
}

// ============================================================================
// GGML Block Helpers (Q4_K scale/min unpacking, Quantize & Dequantize)
// ============================================================================

#[inline]
fn get_scale_min_k4(j: usize, scales: &[u8; 12]) -> (u8, u8) {
    if j < 4 {
        (scales[j] & 0x3F, scales[j + 4] & 0x3F)
    } else {
        let d = (scales[j + 4] & 0x0F) | ((scales[j - 4] >> 6) << 4);
        let m = (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4);
        (d, m)
    }
}

#[inline]
fn pack_scale_min_k4(sc: &[u8; 8], mn: &[u8; 8]) -> [u8; 12] {
    let mut scales = [0u8; 12];
    for j in 0..4 {
        scales[j] = sc[j] & 0x3F;
        scales[j + 4] = mn[j] & 0x3F;
    }
    for j in 4..8 {
        scales[j + 4] = (sc[j] & 0x0F) | ((mn[j] & 0x0F) << 4);
        scales[j - 4] |= ((sc[j] >> 4) & 0x03) << 6;
        scales[j] |= ((mn[j] >> 4) & 0x03) << 6;
    }
    scales
}

#[inline]
fn read_f16_le(bytes: &[u8]) -> f32 {
    f16_to_f32(u16::from_le_bytes([bytes[0], bytes[1]]))
}

fn quantize_row(src: &[f32], dst: &mut [u8], qtype: QuantType) {
    match qtype {
        QuantType::F32 => {
            for (chunk, &val) in dst.as_chunks_mut::<4>().0.iter_mut().zip(src.iter()) {
                chunk.copy_from_slice(&val.to_le_bytes());
            }
        }
        QuantType::BF16 => {
            for (chunk, &val) in dst.as_chunks_mut::<2>().0.iter_mut().zip(src.iter()) {
                chunk.copy_from_slice(&f32_to_bf16(val).to_le_bytes());
            }
        }
        QuantType::F16 => {
            for (chunk, &val) in dst.as_chunks_mut::<2>().0.iter_mut().zip(src.iter()) {
                chunk.copy_from_slice(&f32_to_f16(val).to_le_bytes());
            }
        }
        QuantType::Q8_0 => {
            for (blk, x_blk) in dst
                .as_chunks_mut::<34>()
                .0
                .iter_mut()
                .zip(src.as_chunks::<32>().0.iter())
            {
                quantize_block_q8_0(x_blk, blk);
            }
        }
        QuantType::Q4_0 => {
            for (blk, x_blk) in dst
                .as_chunks_mut::<18>()
                .0
                .iter_mut()
                .zip(src.as_chunks::<32>().0.iter())
            {
                quantize_block_q4_0(x_blk, blk);
            }
        }
        QuantType::Q4_K => {
            for (blk, x_blk) in dst
                .as_chunks_mut::<144>()
                .0
                .iter_mut()
                .zip(src.as_chunks::<256>().0.iter())
            {
                quantize_block_q4_k(x_blk, blk);
            }
        }
        QuantType::Q6_K => {
            for (blk, x_blk) in dst
                .as_chunks_mut::<210>()
                .0
                .iter_mut()
                .zip(src.as_chunks::<256>().0.iter())
            {
                quantize_block_q6_k(x_blk, blk);
            }
        }
        QuantType::Q5_0 => {
            for (blk, x_blk) in dst
                .as_chunks_mut::<22>()
                .0
                .iter_mut()
                .zip(src.as_chunks::<32>().0.iter())
            {
                quantize_block_q5_0(x_blk, blk);
            }
        }
        QuantType::Q5_K => {
            for (blk, x_blk) in dst
                .as_chunks_mut::<176>()
                .0
                .iter_mut()
                .zip(src.as_chunks::<256>().0.iter())
            {
                quantize_block_q5_k(x_blk, blk);
            }
        }
        QuantType::NF4 => {
            for (blk, x_blk) in dst
                .as_chunks_mut::<34>()
                .0
                .iter_mut()
                .zip(src.as_chunks::<64>().0.iter())
            {
                quantize_block_nf4(x_blk, blk);
            }
        }
    }
}

#[inline]
fn nf4_quantize_val(norm: f32) -> u8 {
    let mut best_idx = 7u8;
    let mut best_dist = (norm - NF4_CODEBOOK[7]).abs();
    for (idx, &cb) in NF4_CODEBOOK.iter().enumerate() {
        let dist = (norm - cb).abs();
        if dist < best_dist {
            best_dist = dist;
            best_idx = idx as u8;
        }
    }
    best_idx
}

fn quantize_block_nf4(src: &[f32], blk: &mut [u8]) {
    let mut amax = 0.0f32;
    for &v in src {
        let av = v.abs();
        if av > amax {
            amax = av;
        }
    }
    let d_u16 = f32_to_f16(amax);
    blk[0..2].copy_from_slice(&d_u16.to_le_bytes());
    let d_eff = f16_to_f32(d_u16);
    let inv_d = if d_eff != 0.0 { 1.0 / d_eff } else { 0.0 };
    for j in 0..32 {
        let q0 = nf4_quantize_val((src[j] * inv_d).clamp(-1.0, 1.0));
        let q1 = nf4_quantize_val((src[j + 32] * inv_d).clamp(-1.0, 1.0));
        blk[2 + j] = q0 | (q1 << 4);
    }
}

fn quantize_block_q5_0(src: &[f32], blk: &mut [u8]) {
    let mut amax = 0.0f32;
    let mut max_v = 0.0f32;
    for &v in src {
        if v.abs() > amax {
            amax = v.abs();
            max_v = v;
        }
    }
    let d = max_v / -16.0;
    let inv_d = if d != 0.0 { 1.0 / d } else { 0.0 };
    blk[0..2].copy_from_slice(&f32_to_f16(d).to_le_bytes());
    let mut qh = 0u32;
    for j in 0..16 {
        let q0 = ((src[j] * inv_d + 16.5).floor() as i32).clamp(0, 31) as u32;
        let q1 = ((src[j + 16] * inv_d + 16.5).floor() as i32).clamp(0, 31) as u32;
        blk[6 + j] = ((q0 & 0x0F) | ((q1 & 0x0F) << 4)) as u8;
        qh |= ((q0 >> 4) & 1) << j;
        qh |= ((q1 >> 4) & 1) << (j + 16);
    }
    blk[2..6].copy_from_slice(&qh.to_le_bytes());
}

fn quantize_block_q5_k(src: &[f32], blk: &mut [u8]) {
    let mut sub_scales = [0.0f32; 8];
    let mut sub_mins = [0.0f32; 8];
    let mut max_scale = 0.0f32;
    let mut max_min = 0.0f32;

    for sb in 0..8 {
        let slice = &src[sb * 32..(sb + 1) * 32];
        let mut lo = f32::INFINITY;
        let mut hi = f32::NEG_INFINITY;
        for &v in slice {
            lo = lo.min(v);
            hi = hi.max(v);
        }
        let min_pos = (-lo).max(0.0);
        let span = (hi + min_pos).max(0.0);
        let sc = span / 31.0;
        sub_scales[sb] = sc;
        sub_mins[sb] = min_pos;
        max_scale = max_scale.max(sc);
        max_min = max_min.max(min_pos);
    }

    let d = max_scale / 63.0;
    let dmin = max_min / 63.0;
    let inv_d = if d > 0.0 { 1.0 / d } else { 0.0 };
    let inv_dmin = if dmin > 0.0 { 1.0 / dmin } else { 0.0 };

    let mut q_sc = [0u8; 8];
    let mut q_mn = [0u8; 8];
    for sb in 0..8 {
        q_sc[sb] = (sub_scales[sb] * inv_d).round().clamp(0.0, 63.0) as u8;
        q_mn[sb] = (sub_mins[sb] * inv_dmin).round().clamp(0.0, 63.0) as u8;
    }

    let d_h = f32_to_f16(d);
    let dmin_h = f32_to_f16(dmin);
    let d_eff = f16_to_f32(d_h);
    let dmin_eff = f16_to_f32(dmin_h);

    blk[0..2].copy_from_slice(&d_h.to_le_bytes());
    blk[2..4].copy_from_slice(&dmin_h.to_le_bytes());
    blk[4..16].copy_from_slice(&pack_scale_min_k4(&q_sc, &q_mn));
    blk[16..48].fill(0);

    let mut u1 = 1u8;
    let mut u2 = 2u8;
    for chunk in 0..4 {
        let sb0 = chunk * 2;
        let sb1 = chunk * 2 + 1;
        let sc0 = d_eff * (q_sc[sb0] as f32);
        let mn0 = dmin_eff * (q_mn[sb0] as f32);
        let sc1 = d_eff * (q_sc[sb1] as f32);
        let mn1 = dmin_eff * (q_mn[sb1] as f32);
        let inv0 = if sc0 > 0.0 { 1.0 / sc0 } else { 0.0 };
        let inv1 = if sc1 > 0.0 { 1.0 / sc1 } else { 0.0 };

        let x0 = &src[chunk * 64..chunk * 64 + 32];
        let x1 = &src[chunk * 64 + 32..chunk * 64 + 64];
        for l in 0..32 {
            let q0 = ((x0[l] + mn0) * inv0).round().clamp(0.0, 31.0) as u8;
            let q1 = ((x1[l] + mn1) * inv1).round().clamp(0.0, 31.0) as u8;
            blk[48 + chunk * 32 + l] = (q0 & 0x0F) | ((q1 & 0x0F) << 4);
            if (q0 & 0x10) != 0 {
                blk[16 + l] |= u1;
            }
            if (q1 & 0x10) != 0 {
                blk[16 + l] |= u2;
            }
        }
        u1 <<= 2;
        u2 <<= 2;
    }
}

fn quantize_block_q8_0(src: &[f32], blk: &mut [u8]) {
    let mut amax = 0.0f32;
    for &v in src {
        let av = v.abs();
        if av > amax {
            amax = av;
        }
    }
    let d = amax / 127.0;
    let d_u16 = f32_to_f16(d);
    blk[0..2].copy_from_slice(&d_u16.to_le_bytes());
    let d_eff = f16_to_f32(d_u16);
    let inv_d = if d_eff != 0.0 { 1.0 / d_eff } else { 0.0 };
    for (dst_byte, &v) in blk[2..34].iter_mut().zip(src.iter()) {
        let q = (v * inv_d).round().clamp(-127.0, 127.0) as i8;
        *dst_byte = q as u8;
    }
}

fn quantize_block_q4_0(src: &[f32], blk: &mut [u8]) {
    let mut amax = 0.0f32;
    let mut max_signed = 0.0f32;
    for &v in src {
        let av = v.abs();
        if av > amax {
            amax = av;
            max_signed = v;
        }
    }
    // GGML Q4_0 stores unsigned 4-bit nibbles offset by -8 (range -8..=+7).
    let d = max_signed / -8.0;
    let d_u16 = f32_to_f16(d);
    blk[0..2].copy_from_slice(&d_u16.to_le_bytes());
    let d_eff = f16_to_f32(d_u16);
    let inv_d = if d_eff != 0.0 { 1.0 / d_eff } else { 0.0 };
    for j in 0..16 {
        let x0 = (src[j] * inv_d + 8.0).round().clamp(0.0, 15.0) as u8;
        let x1 = (src[j + 16] * inv_d + 8.0).round().clamp(0.0, 15.0) as u8;
        blk[2 + j] = x0 | (x1 << 4);
    }
}

fn quantize_block_q4_k(src: &[f32], blk: &mut [u8]) {
    let mut sub_scales = [0.0f32; 8];
    let mut sub_mins = [0.0f32; 8];
    let mut max_scale = 0.0f32;
    let mut max_min = 0.0f32;

    for (b, sub) in src.as_chunks::<32>().0.iter().enumerate() {
        let mut min_v = 0.0f32;
        let mut max_v = sub[0];
        for &v in sub {
            if v < min_v {
                min_v = v;
            }
            if v > max_v {
                max_v = v;
            }
        }
        let m = (-min_v).max(0.0);
        let sc = ((max_v + m) / 15.0).max(0.0);
        sub_scales[b] = sc;
        sub_mins[b] = m;
        if sc > max_scale {
            max_scale = sc;
        }
        if m > max_min {
            max_min = m;
        }
    }

    let d_u16 = f32_to_f16(max_scale / 63.0);
    let dmin_u16 = f32_to_f16(max_min / 63.0);
    blk[0..2].copy_from_slice(&d_u16.to_le_bytes());
    blk[2..4].copy_from_slice(&dmin_u16.to_le_bytes());

    let d_eff = f16_to_f32(d_u16);
    let dmin_eff = f16_to_f32(dmin_u16);
    let inv_d = if d_eff > 0.0 { 1.0 / d_eff } else { 0.0 };
    let inv_dmin = if dmin_eff > 0.0 { 1.0 / dmin_eff } else { 0.0 };

    let mut sc_q = [0u8; 8];
    let mut mn_q = [0u8; 8];
    for b in 0..8 {
        sc_q[b] = (sub_scales[b] * inv_d).round().clamp(0.0, 63.0) as u8;
        mn_q[b] = (sub_mins[b] * inv_dmin).round().clamp(0.0, 63.0) as u8;
    }

    let packed_scales = pack_scale_min_k4(&sc_q, &mn_q);
    blk[4..16].copy_from_slice(&packed_scales);

    let qs = &mut blk[16..144];
    for chunk in 0..4 {
        let is0 = chunk * 2;
        let is1 = is0 + 1;
        let d1 = d_eff * (sc_q[is0] as f32);
        let m1 = dmin_eff * (mn_q[is0] as f32);
        let d2 = d_eff * (sc_q[is1] as f32);
        let m2 = dmin_eff * (mn_q[is1] as f32);
        let inv_d1 = if d1 > 0.0 { 1.0 / d1 } else { 0.0 };
        let inv_d2 = if d2 > 0.0 { 1.0 / d2 } else { 0.0 };

        let x_lo = &src[chunk * 64..chunk * 64 + 32];
        let x_hi = &src[chunk * 64 + 32..chunk * 64 + 64];
        let q_dst = &mut qs[chunk * 32..chunk * 32 + 32];
        for l in 0..32 {
            let q0 = ((x_lo[l] + m1) * inv_d1).round().clamp(0.0, 15.0) as u8;
            let q1 = ((x_hi[l] + m2) * inv_d2).round().clamp(0.0, 15.0) as u8;
            q_dst[l] = q0 | (q1 << 4);
        }
    }
}

fn quantize_block_q6_k(src: &[f32], blk: &mut [u8]) {
    let mut sub_scales = [0.0f32; 16];
    let mut max_sub = 0.0f32;
    for (ib, sub) in src.as_chunks::<16>().0.iter().enumerate() {
        let mut amax = 0.0f32;
        for &v in sub {
            let av = v.abs();
            if av > amax {
                amax = av;
            }
        }
        let sc = amax / 31.0;
        sub_scales[ib] = sc;
        if sc > max_sub {
            max_sub = sc;
        }
    }

    let d_u16 = f32_to_f16(max_sub / 127.0);
    blk[208..210].copy_from_slice(&d_u16.to_le_bytes());
    let d_eff = f16_to_f32(d_u16);
    let inv_d = if d_eff != 0.0 { 1.0 / d_eff } else { 0.0 };

    let mut q_u6 = [32u8; 256];
    for (ib, sub) in src.as_chunks::<16>().0.iter().enumerate() {
        let sc_i8 = (sub_scales[ib] * inv_d).round().clamp(-127.0, 127.0) as i8;
        blk[192 + ib] = sc_i8 as u8;
        let eff = d_eff * (sc_i8 as f32);
        let inv_eff = if eff != 0.0 { 1.0 / eff } else { 0.0 };
        for (j, &v) in sub.iter().enumerate() {
            let q_signed = (v * inv_eff).round().clamp(-32.0, 31.0) as i32;
            q_u6[ib * 16 + j] = (q_signed + 32) as u8;
        }
    }

    let (ql_all, rest) = blk.split_at_mut(128);
    let qh_all = &mut rest[..64];
    for h in 0..2 {
        let q_base = &q_u6[h * 128..(h + 1) * 128];
        let ql = &mut ql_all[h * 64..(h + 1) * 64];
        let qh = &mut qh_all[h * 32..(h + 1) * 32];
        for l in 0..32 {
            let u1 = q_base[l];
            let u2 = q_base[l + 32];
            let u3 = q_base[l + 64];
            let u4 = q_base[l + 96];
            ql[l] = (u1 & 0x0F) | ((u3 & 0x0F) << 4);
            ql[l + 32] = (u2 & 0x0F) | ((u4 & 0x0F) << 4);
            qh[l] = ((u1 >> 4) & 0x03)
                | (((u2 >> 4) & 0x03) << 2)
                | (((u3 >> 4) & 0x03) << 4)
                | (((u4 >> 4) & 0x03) << 6);
        }
    }
}

fn dequantize_row(src: &[u8], out: &mut [f32], qtype: QuantType) {
    match qtype {
        QuantType::F32 => {
            for (dst, chunk) in out.iter_mut().zip(src.as_chunks::<4>().0.iter()) {
                *dst = f32::from_le_bytes(*chunk);
            }
        }
        QuantType::BF16 => {
            for (dst, chunk) in out.iter_mut().zip(src.as_chunks::<2>().0.iter()) {
                *dst = bf16_to_f32(u16::from_le_bytes(*chunk));
            }
        }
        QuantType::F16 => {
            for (dst, chunk) in out.iter_mut().zip(src.as_chunks::<2>().0.iter()) {
                *dst = read_f16_le(chunk);
            }
        }
        QuantType::Q8_0 => {
            for (blk, dst) in src
                .as_chunks::<34>()
                .0
                .iter()
                .zip(out.as_chunks_mut::<32>().0.iter_mut())
            {
                let d = read_f16_le(&blk[0..2]);
                for (o, &qb) in dst.iter_mut().zip(blk[2..34].iter()) {
                    *o = d * ((qb as i8) as f32);
                }
            }
        }
        QuantType::Q4_0 => {
            for (blk, dst) in src
                .as_chunks::<18>()
                .0
                .iter()
                .zip(out.as_chunks_mut::<32>().0.iter_mut())
            {
                let d = read_f16_le(&blk[0..2]);
                for (j, &packed) in blk[2..18].iter().enumerate() {
                    let x0 = ((packed & 0x0F) as i32 - 8) as f32;
                    let x1 = ((packed >> 4) as i32 - 8) as f32;
                    dst[j] = d * x0;
                    dst[j + 16] = d * x1;
                }
            }
        }
        QuantType::Q4_K => {
            for (blk, dst) in src
                .as_chunks::<144>()
                .0
                .iter()
                .zip(out.as_chunks_mut::<256>().0.iter_mut())
            {
                let d = read_f16_le(&blk[0..2]);
                let dmin = read_f16_le(&blk[2..4]);
                let mut scales = [0u8; 12];
                scales.copy_from_slice(&blk[4..16]);
                let qs = &blk[16..144];
                for chunk in 0..4 {
                    let (sc0, mn0) = get_scale_min_k4(chunk * 2, &scales);
                    let (sc1, mn1) = get_scale_min_k4(chunk * 2 + 1, &scales);
                    let d1 = d * (sc0 as f32);
                    let m1 = dmin * (mn0 as f32);
                    let d2 = d * (sc1 as f32);
                    let m2 = dmin * (mn1 as f32);
                    let q_slice = &qs[chunk * 32..chunk * 32 + 32];
                    let y_lo = &mut dst[chunk * 64..chunk * 64 + 32];
                    for (o, &qb) in y_lo.iter_mut().zip(q_slice.iter()) {
                        *o = d1 * ((qb & 0x0F) as f32) - m1;
                    }
                    let y_hi = &mut dst[chunk * 64 + 32..chunk * 64 + 64];
                    for (o, &qb) in y_hi.iter_mut().zip(q_slice.iter()) {
                        *o = d2 * ((qb >> 4) as f32) - m2;
                    }
                }
            }
        }
        QuantType::Q6_K => {
            for (blk, dst) in src
                .as_chunks::<210>()
                .0
                .iter()
                .zip(out.as_chunks_mut::<256>().0.iter_mut())
            {
                let ql_all = &blk[0..128];
                let qh_all = &blk[128..192];
                let sc_all = &blk[192..208];
                let d = read_f16_le(&blk[208..210]);
                for h in 0..2 {
                    let ql = &ql_all[h * 64..(h + 1) * 64];
                    let qh = &qh_all[h * 32..(h + 1) * 32];
                    let sc = &sc_all[h * 8..(h + 1) * 8];
                    let y = &mut dst[h * 128..(h + 1) * 128];
                    for l in 0..32 {
                        let is = l / 16;
                        let q1 = ((ql[l] & 0x0F) | ((qh[l] & 3) << 4)) as i32 - 32;
                        let q2 = ((ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4)) as i32 - 32;
                        let q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i32 - 32;
                        let q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i32 - 32;
                        y[l] = d * ((sc[is] as i8) as f32) * (q1 as f32);
                        y[l + 32] = d * ((sc[is + 2] as i8) as f32) * (q2 as f32);
                        y[l + 64] = d * ((sc[is + 4] as i8) as f32) * (q3 as f32);
                        y[l + 96] = d * ((sc[is + 6] as i8) as f32) * (q4 as f32);
                    }
                }
            }
        }
        QuantType::Q5_0 => {
            for (blk, dst) in src
                .as_chunks::<22>()
                .0
                .iter()
                .zip(out.as_chunks_mut::<32>().0.iter_mut())
            {
                let d = read_f16_le(&blk[0..2]);
                let qh = u32::from_le_bytes([blk[2], blk[3], blk[4], blk[5]]);
                for (j, &packed) in blk[6..22].iter().enumerate() {
                    let xh0 = ((qh >> j) & 1) << 4;
                    let xh1 = ((qh >> (j + 16)) & 1) << 4;
                    let x0 = (((packed & 0x0F) as i32) | (xh0 as i32)) - 16;
                    let x1 = (((packed >> 4) as i32) | (xh1 as i32)) - 16;
                    dst[j] = d * (x0 as f32);
                    dst[j + 16] = d * (x1 as f32);
                }
            }
        }
        QuantType::Q5_K => {
            for (blk, dst) in src
                .as_chunks::<176>()
                .0
                .iter()
                .zip(out.as_chunks_mut::<256>().0.iter_mut())
            {
                let d = read_f16_le(&blk[0..2]);
                let dmin = read_f16_le(&blk[2..4]);
                let mut scales = [0u8; 12];
                scales.copy_from_slice(&blk[4..16]);
                let qh = &blk[16..48];
                let qs = &blk[48..176];
                let mut u1 = 1u8;
                let mut u2 = 2u8;
                for chunk in 0..4 {
                    let (sc0, mn0) = get_scale_min_k4(chunk * 2, &scales);
                    let (sc1, mn1) = get_scale_min_k4(chunk * 2 + 1, &scales);
                    let d1 = d * (sc0 as f32);
                    let m1 = dmin * (mn0 as f32);
                    let d2 = d * (sc1 as f32);
                    let m2 = dmin * (mn1 as f32);
                    let q_slice = &qs[chunk * 32..chunk * 32 + 32];
                    for l in 0..32 {
                        let hi0 = if (qh[l] & u1) != 0 { 16u8 } else { 0u8 };
                        let hi1 = if (qh[l] & u2) != 0 { 16u8 } else { 0u8 };
                        dst[chunk * 64 + l] = d1 * (((q_slice[l] & 0x0F) + hi0) as f32) - m1;
                        dst[chunk * 64 + 32 + l] = d2 * (((q_slice[l] >> 4) + hi1) as f32) - m2;
                    }
                    u1 <<= 2;
                    u2 <<= 2;
                }
            }
        }
        QuantType::NF4 => {
            for (blk, dst) in src
                .as_chunks::<34>()
                .0
                .iter()
                .zip(out.as_chunks_mut::<64>().0.iter_mut())
            {
                let d = read_f16_le(&blk[0..2]);
                for (j, &packed) in blk[2..34].iter().enumerate() {
                    dst[j] = d * NF4_CODEBOOK[(packed & 0x0F) as usize];
                    dst[j + 32] = d * NF4_CODEBOOK[(packed >> 4) as usize];
                }
            }
        }
    }
}

/// Evaluates a chunk of rows for `matvec_f32`, using 2-row fused AVX2 blocking when available.
#[inline]
fn matvec_rows_chunk(
    data_chunk: &[u8],
    row_bytes: usize,
    x: &[f32],
    out_chunk: &mut [f32],
    qtype: QuantType,
    isa: QuantIsa,
) {
    #[cfg(target_arch = "x86_64")]
    if matches!(isa, QuantIsa::Avx2Fma | QuantIsa::Avx2FmaF16c)
        && matches!(
            qtype,
            QuantType::BF16 | QuantType::Q8_0 | QuantType::Q4_0 | QuantType::Q4_K
        )
    {
        let mut r = 0usize;
        let nrows = out_chunk.len();
        while r + 2 <= nrows {
            let w0 = &data_chunk[r * row_bytes..(r + 1) * row_bytes];
            let w1 = &data_chunk[(r + 1) * row_bytes..(r + 2) * row_bytes];
            // SAFETY: `detect_quant_isa()` verified AVX2+FMA support and slice bounds are checked.
            let (v0, v1) = unsafe { avx2::dot_2rows(w0, w1, x, qtype) };
            out_chunk[r] = v0;
            out_chunk[r + 1] = v1;
            r += 2;
        }
        if r < nrows {
            let w0 = &data_chunk[r * row_bytes..(r + 1) * row_bytes];
            out_chunk[r] = dot_row_dispatch(w0, x, qtype, isa);
        }
        return;
    }

    for (dst, w_row) in out_chunk.iter_mut().zip(data_chunk.chunks_exact(row_bytes)) {
        *dst = dot_row_dispatch(w_row, x, qtype, isa);
    }
}

// ============================================================================
// Portable Scalar Fused Dot Kernels
// ============================================================================

#[inline]
fn dot_row_dispatch(w_row: &[u8], x: &[f32], qtype: QuantType, isa: QuantIsa) -> f32 {
    #[cfg(target_arch = "x86_64")]
    match isa {
        QuantIsa::Avx2FmaF16c => {
            // SAFETY: `detect_quant_isa()` verified runtime AVX2, FMA, and F16C support.
            return unsafe { avx2::dot_row(w_row, x, qtype, true) };
        }
        QuantIsa::Avx2Fma => {
            // SAFETY: `detect_quant_isa()` verified runtime AVX2 and FMA support.
            return unsafe { avx2::dot_row(w_row, x, qtype, false) };
        }
        QuantIsa::Neon | QuantIsa::Scalar => {}
    }
    #[cfg(target_arch = "aarch64")]
    if isa == QuantIsa::Neon {
        // SAFETY: `detect_quant_isa()` verified runtime NEON support.
        return unsafe { neon::dot_row(w_row, x, qtype) };
    }
    let _ = isa;
    dot_row_scalar(w_row, x, qtype)
}

fn dot_row_scalar(w_row: &[u8], x: &[f32], qtype: QuantType) -> f32 {
    match qtype {
        QuantType::F32 => dot_f32_scalar(w_row, x),
        QuantType::BF16 => dot_bf16_scalar(w_row, x),
        QuantType::F16 => dot_f16_scalar(w_row, x),
        QuantType::Q8_0 => dot_q8_0_scalar(w_row, x),
        QuantType::Q4_0 => dot_q4_0_scalar(w_row, x),
        QuantType::Q4_K => dot_q4_k_scalar(w_row, x),
        QuantType::Q6_K => dot_q6_k_scalar(w_row, x),
        QuantType::Q5_0 => dot_q5_0_scalar(w_row, x),
        QuantType::Q5_K => dot_q5_k_scalar(w_row, x),
        QuantType::NF4 => dot_nf4_scalar(w_row, x),
    }
}

#[inline]
fn dot_nf4_scalar(w_row: &[u8], x: &[f32]) -> f32 {
    let mut total = 0.0f32;
    for (blk, x_blk) in w_row
        .as_chunks::<34>()
        .0
        .iter()
        .zip(x.as_chunks::<64>().0.iter())
    {
        let d = read_f16_le(&blk[0..2]);
        let mut sum = 0.0f32;
        for (j, &packed) in blk[2..34].iter().enumerate() {
            let w0 = NF4_CODEBOOK[(packed & 0x0F) as usize];
            let w1 = NF4_CODEBOOK[(packed >> 4) as usize];
            sum += w0 * x_blk[j] + w1 * x_blk[j + 32];
        }
        total += d * sum;
    }
    total
}

#[inline]
fn dot_f32_scalar(w_row: &[u8], x: &[f32]) -> f32 {
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    let mut i = 0;
    let n = x.len();
    while i + 4 <= n {
        let off = i * 4;
        let w0 = f32::from_le_bytes([w_row[off], w_row[off + 1], w_row[off + 2], w_row[off + 3]]);
        let w1 = f32::from_le_bytes([
            w_row[off + 4],
            w_row[off + 5],
            w_row[off + 6],
            w_row[off + 7],
        ]);
        let w2 = f32::from_le_bytes([
            w_row[off + 8],
            w_row[off + 9],
            w_row[off + 10],
            w_row[off + 11],
        ]);
        let w3 = f32::from_le_bytes([
            w_row[off + 12],
            w_row[off + 13],
            w_row[off + 14],
            w_row[off + 15],
        ]);
        s0 += w0 * x[i];
        s1 += w1 * x[i + 1];
        s2 += w2 * x[i + 2];
        s3 += w3 * x[i + 3];
        i += 4;
    }
    let mut sum = (s0 + s1) + (s2 + s3);
    while i < n {
        let off = i * 4;
        let w = f32::from_le_bytes([w_row[off], w_row[off + 1], w_row[off + 2], w_row[off + 3]]);
        sum += w * x[i];
        i += 1;
    }
    sum
}

#[inline]
fn dot_bf16_scalar(w_row: &[u8], x: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    for (chunk, &xv) in w_row.as_chunks::<2>().0.iter().zip(x.iter()) {
        sum += bf16_to_f32(u16::from_le_bytes(*chunk)) * xv;
    }
    sum
}

#[inline]
fn dot_f16_scalar(w_row: &[u8], x: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    for (chunk, &xv) in w_row.as_chunks::<2>().0.iter().zip(x.iter()) {
        sum += read_f16_le(chunk) * xv;
    }
    sum
}

#[inline]
fn dot_q8_0_scalar(w_row: &[u8], x: &[f32]) -> f32 {
    let mut total = 0.0f32;
    for (blk, x_blk) in w_row
        .as_chunks::<34>()
        .0
        .iter()
        .zip(x.as_chunks::<32>().0.iter())
    {
        let d = read_f16_le(&blk[0..2]);
        let mut sum = 0.0f32;
        for (&qb, &xv) in blk[2..34].iter().zip(x_blk.iter()) {
            sum += ((qb as i8) as f32) * xv;
        }
        total += d * sum;
    }
    total
}

#[inline]
fn dot_q4_0_scalar(w_row: &[u8], x: &[f32]) -> f32 {
    let mut total = 0.0f32;
    for (blk, x_blk) in w_row
        .as_chunks::<18>()
        .0
        .iter()
        .zip(x.as_chunks::<32>().0.iter())
    {
        let d = read_f16_le(&blk[0..2]);
        let mut sum = 0.0f32;
        for (j, &packed) in blk[2..18].iter().enumerate() {
            let x0 = ((packed & 0x0F) as i32 - 8) as f32;
            let x1 = ((packed >> 4) as i32 - 8) as f32;
            sum += x0 * x_blk[j] + x1 * x_blk[j + 16];
        }
        total += d * sum;
    }
    total
}

#[inline]
fn dot_q4_k_scalar(w_row: &[u8], x: &[f32]) -> f32 {
    let mut total = 0.0f32;
    for (blk, x_blk) in w_row
        .as_chunks::<144>()
        .0
        .iter()
        .zip(x.as_chunks::<256>().0.iter())
    {
        let d = read_f16_le(&blk[0..2]);
        let dmin = read_f16_le(&blk[2..4]);
        let mut scales = [0u8; 12];
        scales.copy_from_slice(&blk[4..16]);
        let qs = &blk[16..144];
        for chunk in 0..4 {
            let (sc0, mn0) = get_scale_min_k4(chunk * 2, &scales);
            let (sc1, mn1) = get_scale_min_k4(chunk * 2 + 1, &scales);
            let d1 = d * (sc0 as f32);
            let m1 = dmin * (mn0 as f32);
            let d2 = d * (sc1 as f32);
            let m2 = dmin * (mn1 as f32);
            let q_slice = &qs[chunk * 32..chunk * 32 + 32];
            let xp0 = &x_blk[chunk * 64..chunk * 64 + 32];
            let xp1 = &x_blk[chunk * 64 + 32..chunk * 64 + 64];
            let mut sum_lo = 0.0f32;
            let mut sum_hi = 0.0f32;
            for l in 0..32 {
                let qb = q_slice[l];
                sum_lo += (d1 * ((qb & 0x0F) as f32) - m1) * xp0[l];
                sum_hi += (d2 * ((qb >> 4) as f32) - m2) * xp1[l];
            }
            total += sum_lo + sum_hi;
        }
    }
    total
}

#[inline]
fn dot_q6_k_scalar(w_row: &[u8], x: &[f32]) -> f32 {
    let mut total = 0.0f32;
    for (blk, x_blk) in w_row
        .as_chunks::<210>()
        .0
        .iter()
        .zip(x.as_chunks::<256>().0.iter())
    {
        let ql_all = &blk[0..128];
        let qh_all = &blk[128..192];
        let sc_all = &blk[192..208];
        let d = read_f16_le(&blk[208..210]);
        let mut blk_sum = 0.0f32;
        for h in 0..2 {
            let ql = &ql_all[h * 64..(h + 1) * 64];
            let qh = &qh_all[h * 32..(h + 1) * 32];
            let sc = &sc_all[h * 8..(h + 1) * 8];
            let xp = &x_blk[h * 128..(h + 1) * 128];
            for l in 0..32 {
                let is = l / 16;
                let q1 = ((ql[l] & 0x0F) | ((qh[l] & 3) << 4)) as i32 - 32;
                let q2 = ((ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4)) as i32 - 32;
                let q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i32 - 32;
                let q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i32 - 32;
                blk_sum += ((sc[is] as i8) as f32) * (q1 as f32) * xp[l]
                    + ((sc[is + 2] as i8) as f32) * (q2 as f32) * xp[l + 32]
                    + ((sc[is + 4] as i8) as f32) * (q3 as f32) * xp[l + 64]
                    + ((sc[is + 6] as i8) as f32) * (q4 as f32) * xp[l + 96];
            }
        }
        total += d * blk_sum;
    }
    total
}

#[inline]
fn dot_q5_0_scalar(w_row: &[u8], x: &[f32]) -> f32 {
    let mut total = 0.0f32;
    for (blk, x_blk) in w_row
        .as_chunks::<22>()
        .0
        .iter()
        .zip(x.as_chunks::<32>().0.iter())
    {
        let d = read_f16_le(&blk[0..2]);
        let qh = u32::from_le_bytes([blk[2], blk[3], blk[4], blk[5]]);
        let mut sum = 0.0f32;
        for (j, &packed) in blk[6..22].iter().enumerate() {
            let xh0 = ((qh >> j) & 1) << 4;
            let xh1 = ((qh >> (j + 16)) & 1) << 4;
            let x0 = ((((packed & 0x0F) as i32) | (xh0 as i32)) - 16) as f32;
            let x1 = ((((packed >> 4) as i32) | (xh1 as i32)) - 16) as f32;
            sum += x0 * x_blk[j] + x1 * x_blk[j + 16];
        }
        total += d * sum;
    }
    total
}

#[inline]
fn dot_q5_k_scalar(w_row: &[u8], x: &[f32]) -> f32 {
    let mut total = 0.0f32;
    for (blk, x_blk) in w_row
        .as_chunks::<176>()
        .0
        .iter()
        .zip(x.as_chunks::<256>().0.iter())
    {
        let d = read_f16_le(&blk[0..2]);
        let dmin = read_f16_le(&blk[2..4]);
        let mut scales = [0u8; 12];
        scales.copy_from_slice(&blk[4..16]);
        let qh = &blk[16..48];
        let qs = &blk[48..176];
        let mut u1 = 1u8;
        let mut u2 = 2u8;
        for chunk in 0..4 {
            let (sc0, mn0) = get_scale_min_k4(chunk * 2, &scales);
            let (sc1, mn1) = get_scale_min_k4(chunk * 2 + 1, &scales);
            let d1 = d * (sc0 as f32);
            let m1 = dmin * (mn0 as f32);
            let d2 = d * (sc1 as f32);
            let m2 = dmin * (mn1 as f32);
            let q_slice = &qs[chunk * 32..chunk * 32 + 32];
            let xp0 = &x_blk[chunk * 64..chunk * 64 + 32];
            let xp1 = &x_blk[chunk * 64 + 32..chunk * 64 + 64];
            let mut dot_lo = 0.0f32;
            let mut sum_lo = 0.0f32;
            let mut dot_hi = 0.0f32;
            let mut sum_hi = 0.0f32;
            for l in 0..32 {
                let hi0 = if (qh[l] & u1) != 0 { 16u8 } else { 0u8 };
                let hi1 = if (qh[l] & u2) != 0 { 16u8 } else { 0u8 };
                dot_lo += (((q_slice[l] & 0x0F) + hi0) as f32) * xp0[l];
                sum_lo += xp0[l];
                dot_hi += (((q_slice[l] >> 4) + hi1) as f32) * xp1[l];
                sum_hi += xp1[l];
            }
            total += d1 * dot_lo - m1 * sum_lo + d2 * dot_hi - m2 * sum_hi;
            u1 <<= 2;
            u2 <<= 2;
        }
    }
    total
}

// ============================================================================
// x86_64 AVX2 + FMA (+ optional F16C) Kernels
// ============================================================================

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::*;
    use std::arch::x86_64::*;

    /// Horizontal sum of 8 `f32` lanes.
    ///
    /// # Safety
    /// Caller must ensure CPU supports `avx2`.
    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn hsum_ps(v: __m256) -> f32 {
        let hi = _mm256_extractf128_ps::<1>(v);
        let lo = _mm256_castps256_ps128(v);
        let s128 = _mm_add_ps(lo, hi);
        let shuf = _mm_movehl_ps(s128, s128);
        let s64 = _mm_add_ps(s128, shuf);
        let shuf2 = _mm_shuffle_ps::<0x55>(s64, s64);
        let s32 = _mm_add_ss(s64, shuf2);
        _mm_cvtss_f32(s32)
    }

    /// Multiply-accumulate 16 signed 8-bit weights against 16 `f32` inputs.
    ///
    /// # Safety
    /// Caller must ensure `xp` is valid for 16 `f32` reads and CPU supports `avx2` + `fma`.
    #[target_feature(enable = "avx2", enable = "fma")]
    #[inline]
    unsafe fn fma_i8x16(q16: __m128i, xp: *const f32, acc: __m256) -> __m256 {
        // SAFETY: Caller guarantees `xp` is valid for 16 `f32` reads and AVX2+FMA are active.
        unsafe {
            let q_lo8 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q16));
            let q_hi8 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(q16)));
            let x_lo8 = _mm256_loadu_ps(xp);
            let x_hi8 = _mm256_loadu_ps(xp.add(8));
            let acc = _mm256_fmadd_ps(q_lo8, x_lo8, acc);
            _mm256_fmadd_ps(q_hi8, x_hi8, acc)
        }
    }

    /// Dispatches AVX2+FMA fused dequant-dot across all supported `QuantType`s.
    ///
    /// # Safety
    /// Caller must ensure CPU supports `avx2` and `fma` (and `f16c` if `has_f16c` is true).
    #[target_feature(enable = "avx2", enable = "fma")]
    pub(super) unsafe fn dot_row(w_row: &[u8], x: &[f32], qtype: QuantType, has_f16c: bool) -> f32 {
        // SAFETY: CPU feature flags checked by `detect_quant_isa()`; slice lengths are verified by callers.
        unsafe {
            match qtype {
                QuantType::F32 => dot_f32(w_row, x),
                QuantType::BF16 => dot_bf16(w_row, x),
                QuantType::F16 => {
                    if has_f16c {
                        dot_f16_f16c(w_row, x)
                    } else {
                        dot_f16_scalar(w_row, x)
                    }
                }
                QuantType::Q8_0 => dot_q8_0(w_row, x),
                QuantType::Q4_0 => dot_q4_0(w_row, x),
                QuantType::Q4_K => dot_q4_k(w_row, x),
                QuantType::Q6_K => dot_q6_k(w_row, x),
                QuantType::Q5_0 => dot_q5_0(w_row, x),
                QuantType::Q5_K => dot_q5_k(w_row, x),
                QuantType::NF4 => dot_nf4(w_row, x),
            }
        }
    }

    /// Evaluates two rows simultaneously while sharing `x` loads in AVX2 registers.
    ///
    /// # Safety
    /// Caller must ensure CPU supports `avx2` + `fma` and row lengths match `x.len()`.
    #[target_feature(enable = "avx2", enable = "fma")]
    pub(super) unsafe fn dot_2rows(
        w0: &[u8],
        w1: &[u8],
        x: &[f32],
        qtype: QuantType,
    ) -> (f32, f32) {
        // SAFETY: AVX2+FMA verified by caller; slice bounds verified by QuantizedMatrix.
        unsafe {
            match qtype {
                QuantType::BF16 => dot_bf16_2rows(w0, w1, x),
                QuantType::Q8_0 => dot_q8_0_2rows(w0, w1, x),
                QuantType::Q4_0 => dot_q4_0_2rows(w0, w1, x),
                QuantType::Q4_K => dot_q4_k_2rows(w0, w1, x),
                _ => (dot_row(w0, x, qtype, false), dot_row(w1, x, qtype, false)),
            }
        }
    }

    /// Two-row fused AVX2+FMA `BF16` dot product sharing `x` loads.
    ///
    /// # Safety
    /// Caller must ensure `w0.len() == w1.len() == x.len() * 2` and CPU supports `avx2` + `fma`.
    #[target_feature(enable = "avx2", enable = "fma")]
    unsafe fn dot_bf16_2rows(w0: &[u8], w1: &[u8], x: &[f32]) -> (f32, f32) {
        let n = x.len();
        let p0 = w0.as_ptr();
        let p1 = w1.as_ptr();
        let xp = x.as_ptr();
        let mut a0_0 = _mm256_setzero_ps();
        let mut a0_1 = _mm256_setzero_ps();
        let mut a1_0 = _mm256_setzero_ps();
        let mut a1_1 = _mm256_setzero_ps();
        let mut i = 0;
        // SAFETY: `i + 16 <= n` guarantees 32 bytes in `w0`/`w1` and 16 floats in `x`.
        unsafe {
            while i + 16 <= n {
                let x0 = _mm256_loadu_ps(xp.add(i));
                let x1 = _mm256_loadu_ps(xp.add(i + 8));

                let b00 = _mm_loadu_si128(p0.add(i * 2) as *const __m128i);
                let b01 = _mm_loadu_si128(p0.add((i + 8) * 2) as *const __m128i);
                let f00 = _mm256_castsi256_ps(_mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(b00)));
                let f01 = _mm256_castsi256_ps(_mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(b01)));
                a0_0 = _mm256_fmadd_ps(f00, x0, a0_0);
                a0_1 = _mm256_fmadd_ps(f01, x1, a0_1);

                let b10 = _mm_loadu_si128(p1.add(i * 2) as *const __m128i);
                let b11 = _mm_loadu_si128(p1.add((i + 8) * 2) as *const __m128i);
                let f10 = _mm256_castsi256_ps(_mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(b10)));
                let f11 = _mm256_castsi256_ps(_mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(b11)));
                a1_0 = _mm256_fmadd_ps(f10, x0, a1_0);
                a1_1 = _mm256_fmadd_ps(f11, x1, a1_1);
                i += 16;
            }
            while i + 8 <= n {
                let x0 = _mm256_loadu_ps(xp.add(i));
                let b00 = _mm_loadu_si128(p0.add(i * 2) as *const __m128i);
                let b10 = _mm_loadu_si128(p1.add(i * 2) as *const __m128i);
                let f00 = _mm256_castsi256_ps(_mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(b00)));
                let f10 = _mm256_castsi256_ps(_mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(b10)));
                a0_0 = _mm256_fmadd_ps(f00, x0, a0_0);
                a1_0 = _mm256_fmadd_ps(f10, x0, a1_0);
                i += 8;
            }
        }
        // SAFETY: AVX2 is active.
        let mut s0 = unsafe { hsum_ps(_mm256_add_ps(a0_0, a0_1)) };
        // SAFETY: AVX2 is active.
        let mut s1 = unsafe { hsum_ps(_mm256_add_ps(a1_0, a1_1)) };
        while i < n {
            let off = i * 2;
            let xv = x[i];
            s0 += bf16_to_f32(u16::from_le_bytes([w0[off], w0[off + 1]])) * xv;
            s1 += bf16_to_f32(u16::from_le_bytes([w1[off], w1[off + 1]])) * xv;
            i += 1;
        }
        (s0, s1)
    }

    /// Two-row fused AVX2+FMA `Q8_0` dot product sharing `x` loads.
    ///
    /// # Safety
    /// Caller must ensure `w0`/`w1` and `x` are aligned to 32-element `Q8_0` blocks and CPU supports `avx2` + `fma`.
    #[target_feature(enable = "avx2", enable = "fma")]
    unsafe fn dot_q8_0_2rows(w0: &[u8], w1: &[u8], x: &[f32]) -> (f32, f32) {
        let mut t0 = _mm256_setzero_ps();
        let mut t1 = _mm256_setzero_ps();
        for ((b0, b1), x_blk) in w0
            .as_chunks::<34>()
            .0
            .iter()
            .zip(w1.as_chunks::<34>().0.iter())
            .zip(x.as_chunks::<32>().0.iter())
        {
            let d0 = _mm256_set1_ps(read_f16_le(&b0[0..2]));
            let d1 = _mm256_set1_ps(read_f16_le(&b1[0..2]));
            let q0p = b0[2..34].as_ptr();
            let q1p = b1[2..34].as_ptr();
            let xp = x_blk.as_ptr();
            // SAFETY: `b0[2..34]`, `b1[2..34]` have 32 bytes and `x_blk` has 32 floats.
            unsafe {
                let x0 = _mm256_loadu_ps(xp);
                let x1 = _mm256_loadu_ps(xp.add(8));
                let x2 = _mm256_loadu_ps(xp.add(16));
                let x3 = _mm256_loadu_ps(xp.add(24));

                let r0_a = _mm_loadu_si128(q0p as *const __m128i);
                let r0_b = _mm_loadu_si128(q0p.add(16) as *const __m128i);
                let mut acc0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(r0_a)), x0);
                acc0 = _mm256_fmadd_ps(
                    _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(r0_a))),
                    x1,
                    acc0,
                );
                acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(r0_b)), x2, acc0);
                acc0 = _mm256_fmadd_ps(
                    _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(r0_b))),
                    x3,
                    acc0,
                );
                t0 = _mm256_fmadd_ps(acc0, d0, t0);

                let r1_a = _mm_loadu_si128(q1p as *const __m128i);
                let r1_b = _mm_loadu_si128(q1p.add(16) as *const __m128i);
                let mut acc1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(r1_a)), x0);
                acc1 = _mm256_fmadd_ps(
                    _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(r1_a))),
                    x1,
                    acc1,
                );
                acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(r1_b)), x2, acc1);
                acc1 = _mm256_fmadd_ps(
                    _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(r1_b))),
                    x3,
                    acc1,
                );
                t1 = _mm256_fmadd_ps(acc1, d1, t1);
            }
        }
        // SAFETY: AVX2 is active.
        unsafe { (hsum_ps(t0), hsum_ps(t1)) }
    }

    /// Two-row fused AVX2+FMA `Q4_0` dot product sharing `x` loads.
    ///
    /// # Safety
    /// Caller must ensure `w0`/`w1` and `x` are aligned to 32-element `Q4_0` blocks and CPU supports `avx2` + `fma`.
    #[target_feature(enable = "avx2", enable = "fma")]
    unsafe fn dot_q4_0_2rows(w0: &[u8], w1: &[u8], x: &[f32]) -> (f32, f32) {
        let mask_0f = _mm_set1_epi8(0x0F);
        let bias_8 = _mm_set1_epi8(8);
        let mut t0 = _mm256_setzero_ps();
        let mut t1 = _mm256_setzero_ps();
        for ((b0, b1), x_blk) in w0
            .as_chunks::<18>()
            .0
            .iter()
            .zip(w1.as_chunks::<18>().0.iter())
            .zip(x.as_chunks::<32>().0.iter())
        {
            let d0 = _mm256_set1_ps(read_f16_le(&b0[0..2]));
            let d1 = _mm256_set1_ps(read_f16_le(&b1[0..2]));
            let q0p = b0[2..18].as_ptr();
            let q1p = b1[2..18].as_ptr();
            let xp = x_blk.as_ptr();
            // SAFETY: `b0[2..18]`, `b1[2..18]` have 16 bytes and `x_blk` has 32 floats.
            unsafe {
                let x0 = _mm256_loadu_ps(xp);
                let x1 = _mm256_loadu_ps(xp.add(8));
                let x2 = _mm256_loadu_ps(xp.add(16));
                let x3 = _mm256_loadu_ps(xp.add(24));

                let raw0 = _mm_loadu_si128(q0p as *const __m128i);
                let lo0 = _mm_sub_epi8(_mm_and_si128(raw0, mask_0f), bias_8);
                let hi0 = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16::<4>(raw0), mask_0f), bias_8);
                let mut acc0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo0)), x0);
                acc0 = _mm256_fmadd_ps(
                    _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(lo0))),
                    x1,
                    acc0,
                );
                acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi0)), x2, acc0);
                acc0 = _mm256_fmadd_ps(
                    _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(hi0))),
                    x3,
                    acc0,
                );
                t0 = _mm256_fmadd_ps(acc0, d0, t0);

                let raw1 = _mm_loadu_si128(q1p as *const __m128i);
                let lo1 = _mm_sub_epi8(_mm_and_si128(raw1, mask_0f), bias_8);
                let hi1 = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16::<4>(raw1), mask_0f), bias_8);
                let mut acc1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo1)), x0);
                acc1 = _mm256_fmadd_ps(
                    _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(lo1))),
                    x1,
                    acc1,
                );
                acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi1)), x2, acc1);
                acc1 = _mm256_fmadd_ps(
                    _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(hi1))),
                    x3,
                    acc1,
                );
                t1 = _mm256_fmadd_ps(acc1, d1, t1);
            }
        }
        // SAFETY: AVX2 is active.
        unsafe { (hsum_ps(t0), hsum_ps(t1)) }
    }

    /// AVX2+FMA `Q5_0` fused dequant-dot kernel.
    ///
    /// # Safety
    /// Caller must ensure `w_row` and `x` are aligned to 32-element `Q5_0` blocks and CPU supports `avx2` + `fma`.
    #[target_feature(enable = "avx2", enable = "fma")]
    unsafe fn dot_q5_0(w_row: &[u8], x: &[f32]) -> f32 {
        let mut total = _mm256_setzero_ps();
        let mut tmp = [0i8; 32];
        for (blk, x_blk) in w_row
            .as_chunks::<22>()
            .0
            .iter()
            .zip(x.as_chunks::<32>().0.iter())
        {
            let d = _mm256_set1_ps(read_f16_le(&blk[0..2]));
            let qh = u32::from_le_bytes([blk[2], blk[3], blk[4], blk[5]]);
            for (j, &packed) in blk[6..22].iter().enumerate() {
                let xh0 = ((qh >> j) & 1) << 4;
                let xh1 = ((qh >> (j + 16)) & 1) << 4;
                tmp[j] = ((((packed & 0x0F) as i32) | (xh0 as i32)) - 16) as i8;
                tmp[j + 16] = ((((packed >> 4) as i32) | (xh1 as i32)) - 16) as i8;
            }
            let xp = x_blk.as_ptr();
            // SAFETY: `tmp` has 32 bytes and `x_blk` has 32 floats.
            unsafe {
                let q0 = _mm_loadu_si128(tmp.as_ptr() as *const __m128i);
                let q1 = _mm_loadu_si128(tmp.as_ptr().add(16) as *const __m128i);
                let mut blk_acc = fma_i8x16(q0, xp, _mm256_setzero_ps());
                blk_acc = fma_i8x16(q1, xp.add(16), blk_acc);
                total = _mm256_fmadd_ps(blk_acc, d, total);
            }
        }
        // SAFETY: AVX2 is active.
        unsafe { hsum_ps(total) }
    }

    /// AVX2+FMA `Q5_K` fused dequant-dot kernel.
    ///
    /// # Safety
    /// Caller must ensure `w_row` and `x` are aligned to 256-element `Q5_K` blocks and CPU supports `avx2` + `fma`.
    #[target_feature(enable = "avx2", enable = "fma")]
    unsafe fn dot_q5_k(w_row: &[u8], x: &[f32]) -> f32 {
        let mut total = _mm256_setzero_ps();
        let mut lo_buf = [0i8; 32];
        let mut hi_buf = [0i8; 32];

        for (blk, x_blk) in w_row
            .as_chunks::<176>()
            .0
            .iter()
            .zip(x.as_chunks::<256>().0.iter())
        {
            let d = read_f16_le(&blk[0..2]);
            let dmin = read_f16_le(&blk[2..4]);
            let mut scales = [0u8; 12];
            scales.copy_from_slice(&blk[4..16]);
            let qh = &blk[16..48];
            let qs = &blk[48..176];
            let mut u1 = 1u8;
            let mut u2 = 2u8;

            for chunk in 0..4 {
                let (sc0, mn0) = get_scale_min_k4(chunk * 2, &scales);
                let (sc1, mn1) = get_scale_min_k4(chunk * 2 + 1, &scales);
                let d1 = _mm256_set1_ps(d * (sc0 as f32));
                let m1 = _mm256_set1_ps(dmin * (mn0 as f32));
                let d2 = _mm256_set1_ps(d * (sc1 as f32));
                let m2 = _mm256_set1_ps(dmin * (mn1 as f32));

                let q_slice = &qs[chunk * 32..chunk * 32 + 32];
                for l in 0..32 {
                    let h0 = if (qh[l] & u1) != 0 { 16u8 } else { 0u8 };
                    let h1 = if (qh[l] & u2) != 0 { 16u8 } else { 0u8 };
                    lo_buf[l] = ((q_slice[l] & 0x0F) + h0) as i8;
                    hi_buf[l] = ((q_slice[l] >> 4) + h1) as i8;
                }
                let xp_lo = x_blk[chunk * 64..chunk * 64 + 32].as_ptr();
                let xp_hi = x_blk[chunk * 64 + 32..chunk * 64 + 64].as_ptr();

                // SAFETY: `lo_buf`/`hi_buf` have 32 bytes; `xp_lo`/`xp_hi` have 32 floats.
                unsafe {
                    let ql0 = _mm_loadu_si128(lo_buf.as_ptr() as *const __m128i);
                    let ql1 = _mm_loadu_si128(lo_buf.as_ptr().add(16) as *const __m128i);
                    let mut dot_lo = fma_i8x16(ql0, xp_lo, _mm256_setzero_ps());
                    dot_lo = fma_i8x16(ql1, xp_lo.add(16), dot_lo);
                    let sum_lo = _mm256_add_ps(
                        _mm256_add_ps(_mm256_loadu_ps(xp_lo), _mm256_loadu_ps(xp_lo.add(8))),
                        _mm256_add_ps(
                            _mm256_loadu_ps(xp_lo.add(16)),
                            _mm256_loadu_ps(xp_lo.add(24)),
                        ),
                    );

                    let qh0 = _mm_loadu_si128(hi_buf.as_ptr() as *const __m128i);
                    let qh1 = _mm_loadu_si128(hi_buf.as_ptr().add(16) as *const __m128i);
                    let mut dot_hi = fma_i8x16(qh0, xp_hi, _mm256_setzero_ps());
                    dot_hi = fma_i8x16(qh1, xp_hi.add(16), dot_hi);
                    let sum_hi = _mm256_add_ps(
                        _mm256_add_ps(_mm256_loadu_ps(xp_hi), _mm256_loadu_ps(xp_hi.add(8))),
                        _mm256_add_ps(
                            _mm256_loadu_ps(xp_hi.add(16)),
                            _mm256_loadu_ps(xp_hi.add(24)),
                        ),
                    );

                    total = _mm256_fmadd_ps(dot_lo, d1, total);
                    total = _mm256_fnmadd_ps(sum_lo, m1, total);
                    total = _mm256_fmadd_ps(dot_hi, d2, total);
                    total = _mm256_fnmadd_ps(sum_hi, m2, total);
                }
                u1 <<= 2;
                u2 <<= 2;
            }
        }
        // SAFETY: AVX2 is active.
        unsafe { hsum_ps(total) }
    }

    /// AVX2+FMA `F32` dot product kernel.
    ///
    /// # Safety
    /// Caller must ensure `w_row.len() == x.len() * 4` and CPU supports `avx2` + `fma`.
    #[target_feature(enable = "avx2", enable = "fma")]
    unsafe fn dot_f32(w_row: &[u8], x: &[f32]) -> f32 {
        let n = x.len();
        let wp = w_row.as_ptr();
        let xp = x.as_ptr();
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut i = 0;
        // SAFETY: `i + 16 <= n` ensures `wp` has 64 bytes and `xp` has 16 floats available.
        unsafe {
            while i + 16 <= n {
                let w0 = _mm256_castsi256_ps(_mm256_loadu_si256(wp.add(i * 4) as *const __m256i));
                let w1 =
                    _mm256_castsi256_ps(_mm256_loadu_si256(wp.add((i + 8) * 4) as *const __m256i));
                acc0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xp.add(i)), acc0);
                acc1 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xp.add(i + 8)), acc1);
                i += 16;
            }
            while i + 8 <= n {
                let w0 = _mm256_castsi256_ps(_mm256_loadu_si256(wp.add(i * 4) as *const __m256i));
                acc0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xp.add(i)), acc0);
                i += 8;
            }
        }
        // SAFETY: AVX2 is active, verified by caller.
        let mut sum = unsafe { hsum_ps(_mm256_add_ps(acc0, acc1)) };
        while i < n {
            let off = i * 4;
            let w =
                f32::from_le_bytes([w_row[off], w_row[off + 1], w_row[off + 2], w_row[off + 3]]);
            sum += w * x[i];
            i += 1;
        }
        sum
    }

    /// AVX2+FMA `BF16` dot product kernel.
    ///
    /// # Safety
    /// Caller must ensure `w_row.len() == x.len() * 2` and CPU supports `avx2` + `fma`.
    #[target_feature(enable = "avx2", enable = "fma")]
    unsafe fn dot_bf16(w_row: &[u8], x: &[f32]) -> f32 {
        let n = x.len();
        let wp = w_row.as_ptr();
        let xp = x.as_ptr();
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut i = 0;
        // SAFETY: `i + 16 <= n` guarantees 32 bytes in `w_row` and 16 floats in `x`.
        unsafe {
            while i + 16 <= n {
                let b0 = _mm_loadu_si128(wp.add(i * 2) as *const __m128i);
                let b1 = _mm_loadu_si128(wp.add((i + 8) * 2) as *const __m128i);
                let w0 = _mm256_castsi256_ps(_mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(b0)));
                let w1 = _mm256_castsi256_ps(_mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(b1)));
                acc0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xp.add(i)), acc0);
                acc1 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xp.add(i + 8)), acc1);
                i += 16;
            }
            while i + 8 <= n {
                let b0 = _mm_loadu_si128(wp.add(i * 2) as *const __m128i);
                let w0 = _mm256_castsi256_ps(_mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(b0)));
                acc0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xp.add(i)), acc0);
                i += 8;
            }
        }
        // SAFETY: AVX2 is active, verified by caller.
        let mut sum = unsafe { hsum_ps(_mm256_add_ps(acc0, acc1)) };
        while i < n {
            let off = i * 2;
            sum += bf16_to_f32(u16::from_le_bytes([w_row[off], w_row[off + 1]])) * x[i];
            i += 1;
        }
        sum
    }

    /// AVX2+FMA+F16C `F16` dot product kernel.
    ///
    /// # Safety
    /// Caller must ensure `w_row.len() == x.len() * 2` and CPU supports `avx2` + `fma` + `f16c`.
    #[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
    unsafe fn dot_f16_f16c(w_row: &[u8], x: &[f32]) -> f32 {
        let n = x.len();
        let wp = w_row.as_ptr();
        let xp = x.as_ptr();
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut i = 0;
        // SAFETY: `i + 16 <= n` guarantees 32 bytes in `w_row` and 16 floats in `x`, and `f16c` is checked.
        unsafe {
            while i + 16 <= n {
                let h0 = _mm_loadu_si128(wp.add(i * 2) as *const __m128i);
                let h1 = _mm_loadu_si128(wp.add((i + 8) * 2) as *const __m128i);
                let w0 = _mm256_cvtph_ps(h0);
                let w1 = _mm256_cvtph_ps(h1);
                acc0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xp.add(i)), acc0);
                acc1 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xp.add(i + 8)), acc1);
                i += 16;
            }
            while i + 8 <= n {
                let h0 = _mm_loadu_si128(wp.add(i * 2) as *const __m128i);
                let w0 = _mm256_cvtph_ps(h0);
                acc0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xp.add(i)), acc0);
                i += 8;
            }
        }
        // SAFETY: AVX2 is active, verified by caller.
        let mut sum = unsafe { hsum_ps(_mm256_add_ps(acc0, acc1)) };
        while i < n {
            sum += read_f16_le(&w_row[i * 2..i * 2 + 2]) * x[i];
            i += 1;
        }
        sum
    }

    /// AVX2+FMA `Q8_0` fused dequant-dot kernel.
    ///
    /// # Safety
    /// Caller must ensure `w_row` and `x` are aligned to 32-element `Q8_0` blocks and CPU supports `avx2` + `fma`.
    #[target_feature(enable = "avx2", enable = "fma")]
    unsafe fn dot_q8_0(w_row: &[u8], x: &[f32]) -> f32 {
        let mut total = _mm256_setzero_ps();
        for (blk, x_blk) in w_row
            .as_chunks::<34>()
            .0
            .iter()
            .zip(x.as_chunks::<32>().0.iter())
        {
            let d = _mm256_set1_ps(read_f16_le(&blk[0..2]));
            let qp = blk[2..34].as_ptr();
            let xp = x_blk.as_ptr();
            // SAFETY: `blk[2..34]` has 32 bytes and `x_blk` has 32 floats.
            unsafe {
                let q0 = _mm_loadu_si128(qp as *const __m128i);
                let q1 = _mm_loadu_si128(qp.add(16) as *const __m128i);
                let mut blk_acc = fma_i8x16(q0, xp, _mm256_setzero_ps());
                blk_acc = fma_i8x16(q1, xp.add(16), blk_acc);
                total = _mm256_fmadd_ps(blk_acc, d, total);
            }
        }
        // SAFETY: AVX2 is active.
        unsafe { hsum_ps(total) }
    }

    /// AVX2+FMA `Q4_0` fused dequant-dot kernel.
    ///
    /// # Safety
    /// Caller must ensure `w_row` and `x` are aligned to 32-element `Q4_0` blocks and CPU supports `avx2` + `fma`.
    #[target_feature(enable = "avx2", enable = "fma")]
    unsafe fn dot_q4_0(w_row: &[u8], x: &[f32]) -> f32 {
        let mask_0f = _mm_set1_epi8(0x0F);
        let bias_8 = _mm_set1_epi8(8);
        let mut total = _mm256_setzero_ps();

        for (blk, x_blk) in w_row
            .as_chunks::<18>()
            .0
            .iter()
            .zip(x.as_chunks::<32>().0.iter())
        {
            let d = _mm256_set1_ps(read_f16_le(&blk[0..2]));
            let qp = blk[2..18].as_ptr();
            let xp = x_blk.as_ptr();
            // SAFETY: `blk[2..18]` has 16 bytes and `x_blk` has 32 floats.
            unsafe {
                let raw = _mm_loadu_si128(qp as *const __m128i);
                let lo = _mm_sub_epi8(_mm_and_si128(raw, mask_0f), bias_8);
                let hi = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16::<4>(raw), mask_0f), bias_8);
                let mut blk_acc = fma_i8x16(lo, xp, _mm256_setzero_ps());
                blk_acc = fma_i8x16(hi, xp.add(16), blk_acc);
                total = _mm256_fmadd_ps(blk_acc, d, total);
            }
        }
        // SAFETY: AVX2 is active.
        unsafe { hsum_ps(total) }
    }

    /// AVX2+FMA `Q4_K` fused dequant-dot kernel.
    ///
    /// # Safety
    /// Caller must ensure `w_row` and `x` are aligned to 256-element `Q4_K` blocks and CPU supports `avx2` + `fma`.
    #[target_feature(enable = "avx2", enable = "fma")]
    unsafe fn dot_q4_k(w_row: &[u8], x: &[f32]) -> f32 {
        let mask_0f = _mm_set1_epi8(0x0F);
        let mut total = _mm256_setzero_ps();

        for (blk, x_blk) in w_row
            .as_chunks::<144>()
            .0
            .iter()
            .zip(x.as_chunks::<256>().0.iter())
        {
            let d = read_f16_le(&blk[0..2]);
            let dmin = read_f16_le(&blk[2..4]);
            let mut scales = [0u8; 12];
            scales.copy_from_slice(&blk[4..16]);
            let qs = &blk[16..144];

            for chunk in 0..4 {
                let (sc0, mn0) = get_scale_min_k4(chunk * 2, &scales);
                let (sc1, mn1) = get_scale_min_k4(chunk * 2 + 1, &scales);
                let d1 = _mm256_set1_ps(d * (sc0 as f32));
                let m1 = _mm256_set1_ps(dmin * (mn0 as f32));
                let d2 = _mm256_set1_ps(d * (sc1 as f32));
                let m2 = _mm256_set1_ps(dmin * (mn1 as f32));

                let qp = qs[chunk * 32..chunk * 32 + 32].as_ptr();
                let xp_lo = x_blk[chunk * 64..chunk * 64 + 32].as_ptr();
                let xp_hi = x_blk[chunk * 64 + 32..chunk * 64 + 64].as_ptr();

                // SAFETY: `qp` has 32 bytes; `xp_lo` and `xp_hi` each have 32 floats.
                unsafe {
                    let mut dot_lo = _mm256_setzero_ps();
                    let mut sum_lo = _mm256_setzero_ps();
                    let mut dot_hi = _mm256_setzero_ps();
                    let mut sum_hi = _mm256_setzero_ps();

                    for half_q in 0..2 {
                        let raw = _mm_loadu_si128(qp.add(half_q * 16) as *const __m128i);
                        let q_lo_u8 = _mm_and_si128(raw, mask_0f);
                        let q_hi_u8 = _mm_and_si128(_mm_srli_epi16::<4>(raw), mask_0f);

                        let x_off = half_q * 16;
                        let xl0 = _mm256_loadu_ps(xp_lo.add(x_off));
                        let xl1 = _mm256_loadu_ps(xp_lo.add(x_off + 8));
                        let ql0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(q_lo_u8));
                        let ql1 =
                            _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128::<8>(q_lo_u8)));
                        dot_lo = _mm256_fmadd_ps(ql0, xl0, dot_lo);
                        dot_lo = _mm256_fmadd_ps(ql1, xl1, dot_lo);
                        sum_lo = _mm256_add_ps(sum_lo, xl0);
                        sum_lo = _mm256_add_ps(sum_lo, xl1);

                        let xh0 = _mm256_loadu_ps(xp_hi.add(x_off));
                        let xh1 = _mm256_loadu_ps(xp_hi.add(x_off + 8));
                        let qh0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(q_hi_u8));
                        let qh1 =
                            _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128::<8>(q_hi_u8)));
                        dot_hi = _mm256_fmadd_ps(qh0, xh0, dot_hi);
                        dot_hi = _mm256_fmadd_ps(qh1, xh1, dot_hi);
                        sum_hi = _mm256_add_ps(sum_hi, xh0);
                        sum_hi = _mm256_add_ps(sum_hi, xh1);
                    }

                    total = _mm256_fmadd_ps(dot_lo, d1, total);
                    total = _mm256_fnmadd_ps(sum_lo, m1, total);
                    total = _mm256_fmadd_ps(dot_hi, d2, total);
                    total = _mm256_fnmadd_ps(sum_hi, m2, total);
                }
            }
        }
        // SAFETY: AVX2 is active.
        unsafe { hsum_ps(total) }
    }

    /// Two-row fused AVX2+FMA `Q4_K` dot product sharing `x` loads and `sum_lo`/`sum_hi` reductions.
    ///
    /// # Safety
    /// Caller must ensure `w0`, `w1`, and `x` are aligned to 256-element `Q4_K` blocks and CPU supports `avx2` + `fma`.
    #[target_feature(enable = "avx2", enable = "fma")]
    unsafe fn dot_q4_k_2rows(w0: &[u8], w1: &[u8], x: &[f32]) -> (f32, f32) {
        let mask_0f = _mm_set1_epi8(0x0F);
        let mut t0 = _mm256_setzero_ps();
        let mut t1 = _mm256_setzero_ps();

        for ((b0, b1), x_blk) in w0
            .as_chunks::<144>()
            .0
            .iter()
            .zip(w1.as_chunks::<144>().0.iter())
            .zip(x.as_chunks::<256>().0.iter())
        {
            let d_a = read_f16_le(&b0[0..2]);
            let dmin_a = read_f16_le(&b0[2..4]);
            let mut scales_a = [0u8; 12];
            scales_a.copy_from_slice(&b0[4..16]);
            let qs_a = &b0[16..144];

            let d_b = read_f16_le(&b1[0..2]);
            let dmin_b = read_f16_le(&b1[2..4]);
            let mut scales_b = [0u8; 12];
            scales_b.copy_from_slice(&b1[4..16]);
            let qs_b = &b1[16..144];

            for chunk in 0..4 {
                let (sc0a, mn0a) = get_scale_min_k4(chunk * 2, &scales_a);
                let (sc1a, mn1a) = get_scale_min_k4(chunk * 2 + 1, &scales_a);
                let (sc0b, mn0b) = get_scale_min_k4(chunk * 2, &scales_b);
                let (sc1b, mn1b) = get_scale_min_k4(chunk * 2 + 1, &scales_b);

                let qp_a = qs_a[chunk * 32..chunk * 32 + 32].as_ptr();
                let qp_b = qs_b[chunk * 32..chunk * 32 + 32].as_ptr();
                let xp_lo = x_blk[chunk * 64..chunk * 64 + 32].as_ptr();
                let xp_hi = x_blk[chunk * 64 + 32..chunk * 64 + 64].as_ptr();

                // SAFETY: `qp_a`/`qp_b` have 32 bytes; `xp_lo`/`xp_hi` have 32 floats.
                unsafe {
                    let mut sum_lo = _mm256_setzero_ps();
                    let mut sum_hi = _mm256_setzero_ps();
                    let mut dot_lo_a = _mm256_setzero_ps();
                    let mut dot_hi_a = _mm256_setzero_ps();
                    let mut dot_lo_b = _mm256_setzero_ps();
                    let mut dot_hi_b = _mm256_setzero_ps();

                    for half_q in 0..2 {
                        let x_off = half_q * 16;
                        let xl0 = _mm256_loadu_ps(xp_lo.add(x_off));
                        let xl1 = _mm256_loadu_ps(xp_lo.add(x_off + 8));
                        let xh0 = _mm256_loadu_ps(xp_hi.add(x_off));
                        let xh1 = _mm256_loadu_ps(xp_hi.add(x_off + 8));
                        sum_lo = _mm256_add_ps(sum_lo, xl0);
                        sum_lo = _mm256_add_ps(sum_lo, xl1);
                        sum_hi = _mm256_add_ps(sum_hi, xh0);
                        sum_hi = _mm256_add_ps(sum_hi, xh1);

                        let raw_a = _mm_loadu_si128(qp_a.add(half_q * 16) as *const __m128i);
                        let qla = _mm_and_si128(raw_a, mask_0f);
                        let qha = _mm_and_si128(_mm_srli_epi16::<4>(raw_a), mask_0f);
                        dot_lo_a = _mm256_fmadd_ps(
                            _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(qla)),
                            xl0,
                            dot_lo_a,
                        );
                        dot_lo_a = _mm256_fmadd_ps(
                            _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128::<8>(qla))),
                            xl1,
                            dot_lo_a,
                        );
                        dot_hi_a = _mm256_fmadd_ps(
                            _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(qha)),
                            xh0,
                            dot_hi_a,
                        );
                        dot_hi_a = _mm256_fmadd_ps(
                            _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128::<8>(qha))),
                            xh1,
                            dot_hi_a,
                        );

                        let raw_b = _mm_loadu_si128(qp_b.add(half_q * 16) as *const __m128i);
                        let qlb = _mm_and_si128(raw_b, mask_0f);
                        let qhb = _mm_and_si128(_mm_srli_epi16::<4>(raw_b), mask_0f);
                        dot_lo_b = _mm256_fmadd_ps(
                            _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(qlb)),
                            xl0,
                            dot_lo_b,
                        );
                        dot_lo_b = _mm256_fmadd_ps(
                            _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128::<8>(qlb))),
                            xl1,
                            dot_lo_b,
                        );
                        dot_hi_b = _mm256_fmadd_ps(
                            _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(qhb)),
                            xh0,
                            dot_hi_b,
                        );
                        dot_hi_b = _mm256_fmadd_ps(
                            _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128::<8>(qhb))),
                            xh1,
                            dot_hi_b,
                        );
                    }

                    t0 = _mm256_fmadd_ps(dot_lo_a, _mm256_set1_ps(d_a * (sc0a as f32)), t0);
                    t0 = _mm256_fnmadd_ps(sum_lo, _mm256_set1_ps(dmin_a * (mn0a as f32)), t0);
                    t0 = _mm256_fmadd_ps(dot_hi_a, _mm256_set1_ps(d_a * (sc1a as f32)), t0);
                    t0 = _mm256_fnmadd_ps(sum_hi, _mm256_set1_ps(dmin_a * (mn1a as f32)), t0);

                    t1 = _mm256_fmadd_ps(dot_lo_b, _mm256_set1_ps(d_b * (sc0b as f32)), t1);
                    t1 = _mm256_fnmadd_ps(sum_lo, _mm256_set1_ps(dmin_b * (mn0b as f32)), t1);
                    t1 = _mm256_fmadd_ps(dot_hi_b, _mm256_set1_ps(d_b * (sc1b as f32)), t1);
                    t1 = _mm256_fnmadd_ps(sum_hi, _mm256_set1_ps(dmin_b * (mn1b as f32)), t1);
                }
            }
        }
        // SAFETY: AVX2 is active.
        unsafe { (hsum_ps(t0), hsum_ps(t1)) }
    }

    /// AVX2+FMA `Q6_K` fused dequant-dot kernel.
    ///
    /// # Safety
    /// Caller must ensure `w_row` and `x` are aligned to 256-element `Q6_K` blocks and CPU supports `avx2` + `fma`.
    #[target_feature(enable = "avx2", enable = "fma")]
    unsafe fn dot_q6_k(w_row: &[u8], x: &[f32]) -> f32 {
        let mask_0f = _mm_set1_epi8(0x0F);
        let mask_03 = _mm_set1_epi8(0x03);
        let mask_0c = _mm_set1_epi8(0x0C);
        let mask_30 = _mm_set1_epi8(0x30);
        let bias_32 = _mm_set1_epi8(32);
        let mut total = _mm256_setzero_ps();

        for (blk, x_blk) in w_row
            .as_chunks::<210>()
            .0
            .iter()
            .zip(x.as_chunks::<256>().0.iter())
        {
            let ql_all = &blk[0..128];
            let qh_all = &blk[128..192];
            let sc_all = &blk[192..208];
            let d = _mm256_set1_ps(read_f16_le(&blk[208..210]));
            let mut blk_acc = _mm256_setzero_ps();

            for h in 0..2 {
                let ql = ql_all[h * 64..(h + 1) * 64].as_ptr();
                let qh = qh_all[h * 32..(h + 1) * 32].as_ptr();
                let sc = &sc_all[h * 8..(h + 1) * 8];
                let xp = x_blk[h * 128..(h + 1) * 128].as_ptr();

                for is in 0..2 {
                    let off = is * 16;
                    // SAFETY: `ql` has 64 bytes (`off + 32 + 16 <= 64`), `qh` has 32 bytes, `xp` has 128 floats.
                    unsafe {
                        let ql0 = _mm_loadu_si128(ql.add(off) as *const __m128i);
                        let ql1 = _mm_loadu_si128(ql.add(32 + off) as *const __m128i);
                        let qhv = _mm_loadu_si128(qh.add(off) as *const __m128i);

                        let q1 = _mm_sub_epi8(
                            _mm_or_si128(
                                _mm_and_si128(ql0, mask_0f),
                                _mm_slli_epi16::<4>(_mm_and_si128(qhv, mask_03)),
                            ),
                            bias_32,
                        );
                        let q2 = _mm_sub_epi8(
                            _mm_or_si128(
                                _mm_and_si128(ql1, mask_0f),
                                _mm_slli_epi16::<2>(_mm_and_si128(qhv, mask_0c)),
                            ),
                            bias_32,
                        );
                        let q3 = _mm_sub_epi8(
                            _mm_or_si128(
                                _mm_and_si128(_mm_srli_epi16::<4>(ql0), mask_0f),
                                _mm_and_si128(qhv, mask_30),
                            ),
                            bias_32,
                        );
                        let q4 = _mm_sub_epi8(
                            _mm_or_si128(
                                _mm_and_si128(_mm_srli_epi16::<4>(ql1), mask_0f),
                                _mm_and_si128(_mm_srli_epi16::<2>(qhv), mask_30),
                            ),
                            bias_32,
                        );

                        let s1 = _mm256_set1_ps((sc[is] as i8) as f32);
                        let s2 = _mm256_set1_ps((sc[is + 2] as i8) as f32);
                        let s3 = _mm256_set1_ps((sc[is + 4] as i8) as f32);
                        let s4 = _mm256_set1_ps((sc[is + 6] as i8) as f32);

                        let p1 = fma_i8x16(q1, xp.add(off), _mm256_setzero_ps());
                        let p2 = fma_i8x16(q2, xp.add(32 + off), _mm256_setzero_ps());
                        let p3 = fma_i8x16(q3, xp.add(64 + off), _mm256_setzero_ps());
                        let p4 = fma_i8x16(q4, xp.add(96 + off), _mm256_setzero_ps());

                        blk_acc = _mm256_fmadd_ps(p1, s1, blk_acc);
                        blk_acc = _mm256_fmadd_ps(p2, s2, blk_acc);
                        blk_acc = _mm256_fmadd_ps(p3, s3, blk_acc);
                        blk_acc = _mm256_fmadd_ps(p4, s4, blk_acc);
                    }
                }
            }
            total = _mm256_fmadd_ps(blk_acc, d, total);
        }
        // SAFETY: AVX2 is active.
        unsafe { hsum_ps(total) }
    }

    /// Looks up 8 NF4 codebook weights from 8 4-bit indices in `idx` using two register permutes.
    ///
    /// # Safety
    /// Caller must ensure CPU supports `avx2` and every lane in `idx` is in `0..16`.
    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn lookup_nf4_x8(idx: __m256i, cb_lo: __m256, cb_hi: __m256) -> __m256 {
        let v_lo = _mm256_permutevar8x32_ps(cb_lo, idx);
        let v_hi = _mm256_permutevar8x32_ps(cb_hi, idx);
        let bit3 = _mm256_castsi256_ps(_mm256_slli_epi32::<28>(idx));
        _mm256_blendv_ps(v_lo, v_hi, bit3)
    }

    /// AVX2+FMA `NF4` fused dequant-dot kernel.
    ///
    /// # Safety
    /// Caller must ensure `w_row` and `x` are aligned to 64-element `NF4` blocks and CPU supports `avx2` + `fma`.
    #[target_feature(enable = "avx2", enable = "fma")]
    unsafe fn dot_nf4(w_row: &[u8], x: &[f32]) -> f32 {
        let mask_0f = _mm_set1_epi8(0x0F);
        // SAFETY: `NF4_CODEBOOK` has 16 `f32` elements (8 in `cb_lo`, 8 in `cb_hi`).
        let (cb_lo, cb_hi) = unsafe {
            (
                _mm256_loadu_ps(NF4_CODEBOOK.as_ptr()),
                _mm256_loadu_ps(NF4_CODEBOOK.as_ptr().add(8)),
            )
        };
        let mut total = _mm256_setzero_ps();

        for (blk, x_blk) in w_row
            .as_chunks::<34>()
            .0
            .iter()
            .zip(x.as_chunks::<64>().0.iter())
        {
            let d = _mm256_set1_ps(read_f16_le(&blk[0..2]));
            let qp = blk[2..34].as_ptr();
            let xp = x_blk.as_ptr();
            let mut blk_acc = _mm256_setzero_ps();

            // SAFETY: `blk[2..34]` has 32 bytes (`2 * 16`) and `x_blk` has 64 floats (`4 * 16`).
            unsafe {
                for half in 0..2 {
                    let raw = _mm_loadu_si128(qp.add(half * 16) as *const __m128i);
                    let lo = _mm_and_si128(raw, mask_0f);
                    let hi = _mm_and_si128(_mm_srli_epi16::<4>(raw), mask_0f);

                    let w_lo0 = lookup_nf4_x8(_mm256_cvtepu8_epi32(lo), cb_lo, cb_hi);
                    let w_lo1 =
                        lookup_nf4_x8(_mm256_cvtepu8_epi32(_mm_srli_si128::<8>(lo)), cb_lo, cb_hi);
                    let off_lo = half * 16;
                    blk_acc = _mm256_fmadd_ps(w_lo0, _mm256_loadu_ps(xp.add(off_lo)), blk_acc);
                    blk_acc = _mm256_fmadd_ps(w_lo1, _mm256_loadu_ps(xp.add(off_lo + 8)), blk_acc);

                    let w_hi0 = lookup_nf4_x8(_mm256_cvtepu8_epi32(hi), cb_lo, cb_hi);
                    let w_hi1 =
                        lookup_nf4_x8(_mm256_cvtepu8_epi32(_mm_srli_si128::<8>(hi)), cb_lo, cb_hi);
                    let off_hi = 32 + half * 16;
                    blk_acc = _mm256_fmadd_ps(w_hi0, _mm256_loadu_ps(xp.add(off_hi)), blk_acc);
                    blk_acc = _mm256_fmadd_ps(w_hi1, _mm256_loadu_ps(xp.add(off_hi + 8)), blk_acc);
                }
            }
            total = _mm256_fmadd_ps(blk_acc, d, total);
        }
        // SAFETY: AVX2 is active.
        unsafe { hsum_ps(total) }
    }
}

// ============================================================================
// aarch64 NEON Kernels
// ============================================================================

#[cfg(target_arch = "aarch64")]
mod neon {
    use super::*;
    use std::arch::aarch64::*;

    /// Multiply-accumulate 16 signed 8-bit weights against 16 `f32` inputs on NEON.
    ///
    /// # Safety
    /// Caller must ensure `xp` is valid for 16 `f32` reads and CPU supports `neon`.
    #[target_feature(enable = "neon")]
    #[inline]
    unsafe fn fma_i8x16(q: int8x16_t, xp: *const f32, acc: float32x4_t) -> float32x4_t {
        // SAFETY: Caller guarantees `xp` is valid for 16 `f32` reads and NEON is active.
        unsafe {
            let lo16 = vmovl_s8(vget_low_s8(q));
            let hi16 = vmovl_s8(vget_high_s8(q));
            let q0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo16)));
            let q1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo16)));
            let q2 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi16)));
            let q3 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi16)));
            let acc = vfmaq_f32(acc, q0, vld1q_f32(xp));
            let acc = vfmaq_f32(acc, q1, vld1q_f32(xp.add(4)));
            let acc = vfmaq_f32(acc, q2, vld1q_f32(xp.add(8)));
            vfmaq_f32(acc, q3, vld1q_f32(xp.add(12)))
        }
    }

    /// Dispatches aarch64 NEON fused dequant-dot across supported `QuantType`s.
    ///
    /// # Safety
    /// Caller must ensure CPU supports `neon`.
    #[target_feature(enable = "neon")]
    pub(super) unsafe fn dot_row(w_row: &[u8], x: &[f32], qtype: QuantType) -> f32 {
        // SAFETY: NEON support verified by `detect_quant_isa()`; slice lengths are verified by callers.
        unsafe {
            match qtype {
                QuantType::F32 => dot_f32(w_row, x),
                QuantType::BF16 => dot_bf16(w_row, x),
                QuantType::F16 => dot_f16_scalar(w_row, x),
                QuantType::Q8_0 => dot_q8_0(w_row, x),
                QuantType::Q4_0 => dot_q4_0(w_row, x),
                QuantType::Q4_K => dot_q4_k(w_row, x),
                QuantType::Q6_K => dot_q6_k(w_row, x),
                QuantType::Q5_0 => dot_q5_0_scalar(w_row, x),
                QuantType::Q5_K => dot_q5_k_scalar(w_row, x),
                QuantType::NF4 => dot_nf4(w_row, x),
            }
        }
    }

    /// NEON `F32` dot product kernel.
    ///
    /// # Safety
    /// Caller must ensure `w_row.len() == x.len() * 4` and CPU supports `neon`.
    #[target_feature(enable = "neon")]
    unsafe fn dot_f32(w_row: &[u8], x: &[f32]) -> f32 {
        let n = x.len();
        let wp = w_row.as_ptr();
        let xp = x.as_ptr();
        let mut acc0 = vdupq_n_f32(0.0);
        let mut acc1 = vdupq_n_f32(0.0);
        let mut i = 0;
        // SAFETY: `i + 8 <= n` ensures 32 bytes in `w_row` and 8 floats in `x`.
        unsafe {
            while i + 8 <= n {
                let w0 = vreinterpretq_f32_u8(vld1q_u8(wp.add(i * 4)));
                let w1 = vreinterpretq_f32_u8(vld1q_u8(wp.add((i + 4) * 4)));
                acc0 = vfmaq_f32(acc0, w0, vld1q_f32(xp.add(i)));
                acc1 = vfmaq_f32(acc1, w1, vld1q_f32(xp.add(i + 4)));
                i += 8;
            }
            while i + 4 <= n {
                let w0 = vreinterpretq_f32_u8(vld1q_u8(wp.add(i * 4)));
                acc0 = vfmaq_f32(acc0, w0, vld1q_f32(xp.add(i)));
                i += 4;
            }
        }
        let mut sum = vaddvq_f32(vaddq_f32(acc0, acc1));
        while i < n {
            let off = i * 4;
            let w =
                f32::from_le_bytes([w_row[off], w_row[off + 1], w_row[off + 2], w_row[off + 3]]);
            sum += w * x[i];
            i += 1;
        }
        sum
    }

    /// NEON `BF16` dot product kernel.
    ///
    /// # Safety
    /// Caller must ensure `w_row.len() == x.len() * 2` and CPU supports `neon`.
    #[target_feature(enable = "neon")]
    unsafe fn dot_bf16(w_row: &[u8], x: &[f32]) -> f32 {
        let n = x.len();
        let wp = w_row.as_ptr();
        let xp = x.as_ptr();
        let mut acc0 = vdupq_n_f32(0.0);
        let mut acc1 = vdupq_n_f32(0.0);
        let mut i = 0;
        // SAFETY: `i + 8 <= n` ensures 16 bytes in `w_row` and 8 floats in `x`.
        unsafe {
            while i + 8 <= n {
                let raw = vreinterpretq_u16_u8(vld1q_u8(wp.add(i * 2)));
                let w0 = vreinterpretq_f32_u32(vshlq_n_u32::<16>(vmovl_u16(vget_low_u16(raw))));
                let w1 = vreinterpretq_f32_u32(vshlq_n_u32::<16>(vmovl_u16(vget_high_u16(raw))));
                acc0 = vfmaq_f32(acc0, w0, vld1q_f32(xp.add(i)));
                acc1 = vfmaq_f32(acc1, w1, vld1q_f32(xp.add(i + 4)));
                i += 8;
            }
        }
        let mut sum = vaddvq_f32(vaddq_f32(acc0, acc1));
        while i < n {
            let off = i * 2;
            sum += bf16_to_f32(u16::from_le_bytes([w_row[off], w_row[off + 1]])) * x[i];
            i += 1;
        }
        sum
    }

    /// NEON `Q8_0` fused dequant-dot kernel.
    ///
    /// # Safety
    /// Caller must ensure `w_row` and `x` are aligned to 32-element `Q8_0` blocks and CPU supports `neon`.
    #[target_feature(enable = "neon")]
    unsafe fn dot_q8_0(w_row: &[u8], x: &[f32]) -> f32 {
        let mut total = vdupq_n_f32(0.0);
        for (blk, x_blk) in w_row
            .as_chunks::<34>()
            .0
            .iter()
            .zip(x.as_chunks::<32>().0.iter())
        {
            let d = vdupq_n_f32(read_f16_le(&blk[0..2]));
            let qp = blk[2..34].as_ptr();
            let xp = x_blk.as_ptr();
            // SAFETY: `blk[2..34]` has 32 bytes and `x_blk` has 32 floats.
            unsafe {
                let q0 = vreinterpretq_s8_u8(vld1q_u8(qp));
                let q1 = vreinterpretq_s8_u8(vld1q_u8(qp.add(16)));
                let mut blk_acc = fma_i8x16(q0, xp, vdupq_n_f32(0.0));
                blk_acc = fma_i8x16(q1, xp.add(16), blk_acc);
                total = vfmaq_f32(total, blk_acc, d);
            }
        }
        vaddvq_f32(total)
    }

    /// NEON `Q4_0` fused dequant-dot kernel.
    ///
    /// # Safety
    /// Caller must ensure `w_row` and `x` are aligned to 32-element `Q4_0` blocks and CPU supports `neon`.
    #[target_feature(enable = "neon")]
    unsafe fn dot_q4_0(w_row: &[u8], x: &[f32]) -> f32 {
        let mask_0f = vdupq_n_u8(0x0F);
        let bias_8 = vdupq_n_s8(8);
        let mut total = vdupq_n_f32(0.0);
        for (blk, x_blk) in w_row
            .as_chunks::<18>()
            .0
            .iter()
            .zip(x.as_chunks::<32>().0.iter())
        {
            let d = vdupq_n_f32(read_f16_le(&blk[0..2]));
            let qp = blk[2..18].as_ptr();
            let xp = x_blk.as_ptr();
            // SAFETY: `blk[2..18]` has 16 bytes and `x_blk` has 32 floats.
            unsafe {
                let raw = vld1q_u8(qp);
                let lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(raw, mask_0f)), bias_8);
                let hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8::<4>(raw)), bias_8);
                let mut blk_acc = fma_i8x16(lo, xp, vdupq_n_f32(0.0));
                blk_acc = fma_i8x16(hi, xp.add(16), blk_acc);
                total = vfmaq_f32(total, blk_acc, d);
            }
        }
        vaddvq_f32(total)
    }

    /// NEON `Q4_K` fused dequant-dot kernel.
    ///
    /// # Safety
    /// Caller must ensure `w_row` and `x` are aligned to 256-element `Q4_K` blocks and CPU supports `neon`.
    #[target_feature(enable = "neon")]
    unsafe fn dot_q4_k(w_row: &[u8], x: &[f32]) -> f32 {
        let mask_0f = vdupq_n_u8(0x0F);
        let mut total = vdupq_n_f32(0.0);

        for (blk, x_blk) in w_row
            .as_chunks::<144>()
            .0
            .iter()
            .zip(x.as_chunks::<256>().0.iter())
        {
            let d = read_f16_le(&blk[0..2]);
            let dmin = read_f16_le(&blk[2..4]);
            let mut scales = [0u8; 12];
            scales.copy_from_slice(&blk[4..16]);
            let qs = &blk[16..144];

            for chunk in 0..4 {
                let (sc0, mn0) = get_scale_min_k4(chunk * 2, &scales);
                let (sc1, mn1) = get_scale_min_k4(chunk * 2 + 1, &scales);
                let d1 = vdupq_n_f32(d * (sc0 as f32));
                let m1 = vdupq_n_f32(dmin * (mn0 as f32));
                let d2 = vdupq_n_f32(d * (sc1 as f32));
                let m2 = vdupq_n_f32(dmin * (mn1 as f32));

                let qp = qs[chunk * 32..chunk * 32 + 32].as_ptr();
                let xp_lo = x_blk[chunk * 64..chunk * 64 + 32].as_ptr();
                let xp_hi = x_blk[chunk * 64 + 32..chunk * 64 + 64].as_ptr();

                // SAFETY: `qp` has 32 bytes; `xp_lo` and `xp_hi` each have 32 floats.
                unsafe {
                    let mut dot_lo = vdupq_n_f32(0.0);
                    let mut sum_lo = vdupq_n_f32(0.0);
                    let mut dot_hi = vdupq_n_f32(0.0);
                    let mut sum_hi = vdupq_n_f32(0.0);

                    for half_q in 0..2 {
                        let raw = vld1q_u8(qp.add(half_q * 16));
                        let q_lo = vandq_u8(raw, mask_0f);
                        let q_hi = vshrq_n_u8::<4>(raw);
                        let x_off = half_q * 16;

                        let lo16_a = vmovl_u8(vget_low_u8(q_lo));
                        let lo16_b = vmovl_u8(vget_high_u8(q_lo));
                        let xl0 = vld1q_f32(xp_lo.add(x_off));
                        let xl1 = vld1q_f32(xp_lo.add(x_off + 4));
                        let xl2 = vld1q_f32(xp_lo.add(x_off + 8));
                        let xl3 = vld1q_f32(xp_lo.add(x_off + 12));
                        dot_lo =
                            vfmaq_f32(dot_lo, vcvtq_f32_u32(vmovl_u16(vget_low_u16(lo16_a))), xl0);
                        dot_lo =
                            vfmaq_f32(dot_lo, vcvtq_f32_u32(vmovl_u16(vget_high_u16(lo16_a))), xl1);
                        dot_lo =
                            vfmaq_f32(dot_lo, vcvtq_f32_u32(vmovl_u16(vget_low_u16(lo16_b))), xl2);
                        dot_lo =
                            vfmaq_f32(dot_lo, vcvtq_f32_u32(vmovl_u16(vget_high_u16(lo16_b))), xl3);
                        sum_lo =
                            vaddq_f32(sum_lo, vaddq_f32(vaddq_f32(xl0, xl1), vaddq_f32(xl2, xl3)));

                        let hi16_a = vmovl_u8(vget_low_u8(q_hi));
                        let hi16_b = vmovl_u8(vget_high_u8(q_hi));
                        let xh0 = vld1q_f32(xp_hi.add(x_off));
                        let xh1 = vld1q_f32(xp_hi.add(x_off + 4));
                        let xh2 = vld1q_f32(xp_hi.add(x_off + 8));
                        let xh3 = vld1q_f32(xp_hi.add(x_off + 12));
                        dot_hi =
                            vfmaq_f32(dot_hi, vcvtq_f32_u32(vmovl_u16(vget_low_u16(hi16_a))), xh0);
                        dot_hi =
                            vfmaq_f32(dot_hi, vcvtq_f32_u32(vmovl_u16(vget_high_u16(hi16_a))), xh1);
                        dot_hi =
                            vfmaq_f32(dot_hi, vcvtq_f32_u32(vmovl_u16(vget_low_u16(hi16_b))), xh2);
                        dot_hi =
                            vfmaq_f32(dot_hi, vcvtq_f32_u32(vmovl_u16(vget_high_u16(hi16_b))), xh3);
                        sum_hi =
                            vaddq_f32(sum_hi, vaddq_f32(vaddq_f32(xh0, xh1), vaddq_f32(xh2, xh3)));
                    }

                    total = vaddq_f32(
                        total,
                        vsubq_f32(vmulq_f32(dot_lo, d1), vmulq_f32(sum_lo, m1)),
                    );
                    total = vaddq_f32(
                        total,
                        vsubq_f32(vmulq_f32(dot_hi, d2), vmulq_f32(sum_hi, m2)),
                    );
                }
            }
        }
        vaddvq_f32(total)
    }

    /// NEON `Q6_K` fused dequant-dot kernel.
    ///
    /// # Safety
    /// Caller must ensure `w_row` and `x` are aligned to 256-element `Q6_K` blocks and CPU supports `neon`.
    #[target_feature(enable = "neon")]
    unsafe fn dot_q6_k(w_row: &[u8], x: &[f32]) -> f32 {
        let mask_0f = vdupq_n_u8(0x0F);
        let mask_03 = vdupq_n_u8(0x03);
        let mask_0c = vdupq_n_u8(0x0C);
        let mask_30 = vdupq_n_u8(0x30);
        let bias_32 = vdupq_n_s8(32);
        let mut total = vdupq_n_f32(0.0);

        for (blk, x_blk) in w_row
            .as_chunks::<210>()
            .0
            .iter()
            .zip(x.as_chunks::<256>().0.iter())
        {
            let ql_all = &blk[0..128];
            let qh_all = &blk[128..192];
            let sc_all = &blk[192..208];
            let d = vdupq_n_f32(read_f16_le(&blk[208..210]));
            let mut blk_acc = vdupq_n_f32(0.0);

            for h in 0..2 {
                let ql = ql_all[h * 64..(h + 1) * 64].as_ptr();
                let qh = qh_all[h * 32..(h + 1) * 32].as_ptr();
                let sc = &sc_all[h * 8..(h + 1) * 8];
                let xp = x_blk[h * 128..(h + 1) * 128].as_ptr();

                for is in 0..2 {
                    let off = is * 16;
                    // SAFETY: `ql` has 64 bytes, `qh` has 32 bytes, `xp` has 128 floats.
                    unsafe {
                        let ql0 = vld1q_u8(ql.add(off));
                        let ql1 = vld1q_u8(ql.add(32 + off));
                        let qhv = vld1q_u8(qh.add(off));

                        let q1 = vsubq_s8(
                            vreinterpretq_s8_u8(vorrq_u8(
                                vandq_u8(ql0, mask_0f),
                                vshlq_n_u8::<4>(vandq_u8(qhv, mask_03)),
                            )),
                            bias_32,
                        );
                        let q2 = vsubq_s8(
                            vreinterpretq_s8_u8(vorrq_u8(
                                vandq_u8(ql1, mask_0f),
                                vshlq_n_u8::<2>(vandq_u8(qhv, mask_0c)),
                            )),
                            bias_32,
                        );
                        let q3 = vsubq_s8(
                            vreinterpretq_s8_u8(vorrq_u8(
                                vshrq_n_u8::<4>(ql0),
                                vandq_u8(qhv, mask_30),
                            )),
                            bias_32,
                        );
                        let q4 = vsubq_s8(
                            vreinterpretq_s8_u8(vorrq_u8(
                                vshrq_n_u8::<4>(ql1),
                                vandq_u8(vshrq_n_u8::<2>(qhv), mask_30),
                            )),
                            bias_32,
                        );

                        let s1 = vdupq_n_f32((sc[is] as i8) as f32);
                        let s2 = vdupq_n_f32((sc[is + 2] as i8) as f32);
                        let s3 = vdupq_n_f32((sc[is + 4] as i8) as f32);
                        let s4 = vdupq_n_f32((sc[is + 6] as i8) as f32);

                        let p1 = fma_i8x16(q1, xp.add(off), vdupq_n_f32(0.0));
                        let p2 = fma_i8x16(q2, xp.add(32 + off), vdupq_n_f32(0.0));
                        let p3 = fma_i8x16(q3, xp.add(64 + off), vdupq_n_f32(0.0));
                        let p4 = fma_i8x16(q4, xp.add(96 + off), vdupq_n_f32(0.0));

                        blk_acc = vfmaq_f32(blk_acc, p1, s1);
                        blk_acc = vfmaq_f32(blk_acc, p2, s2);
                        blk_acc = vfmaq_f32(blk_acc, p3, s3);
                        blk_acc = vfmaq_f32(blk_acc, p4, s4);
                    }
                }
            }
            total = vfmaq_f32(total, blk_acc, d);
        }
        vaddvq_f32(total)
    }

    /// NEON `NF4` fused dequant-dot kernel.
    ///
    /// # Safety
    /// Caller must ensure `w_row` and `x` are aligned to 64-element `NF4` blocks and CPU supports `neon`.
    #[target_feature(enable = "neon")]
    unsafe fn dot_nf4(w_row: &[u8], x: &[f32]) -> f32 {
        let mut total = vdupq_n_f32(0.0);
        for (blk, x_blk) in w_row
            .as_chunks::<34>()
            .0
            .iter()
            .zip(x.as_chunks::<64>().0.iter())
        {
            let d = vdupq_n_f32(read_f16_le(&blk[0..2]));
            let mut blk_acc = vdupq_n_f32(0.0);
            let qs = &blk[2..34];
            let xp = x_blk.as_ptr();
            for chunk in 0..8 {
                let base = chunk * 4;
                let b0 = qs[base];
                let b1 = qs[base + 1];
                let b2 = qs[base + 2];
                let b3 = qs[base + 3];
                let w_lo = [
                    NF4_CODEBOOK[(b0 & 0x0F) as usize],
                    NF4_CODEBOOK[(b1 & 0x0F) as usize],
                    NF4_CODEBOOK[(b2 & 0x0F) as usize],
                    NF4_CODEBOOK[(b3 & 0x0F) as usize],
                ];
                let w_hi = [
                    NF4_CODEBOOK[(b0 >> 4) as usize],
                    NF4_CODEBOOK[(b1 >> 4) as usize],
                    NF4_CODEBOOK[(b2 >> 4) as usize],
                    NF4_CODEBOOK[(b3 >> 4) as usize],
                ];
                // SAFETY: `base + 3 < 32` and `x_blk` has 64 floats, so `xp.add(base)` and
                // `xp.add(32 + base)` are each valid for 4 `f32` reads, and NEON is active.
                unsafe {
                    let x_lo = vld1q_f32(xp.add(base));
                    let x_hi = vld1q_f32(xp.add(32 + base));
                    blk_acc = vfmaq_f32(blk_acc, vld1q_f32(w_lo.as_ptr()), x_lo);
                    blk_acc = vfmaq_f32(blk_acc, vld1q_f32(w_hi.as_ptr()), x_hi);
                }
            }
            total = vfmaq_f32(total, blk_acc, d);
        }
        vaddvq_f32(total)
    }
}

// ============================================================================
// Unit Tests (＾ω＾)
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn deterministic_data(len: usize, scale: f32) -> Vec<f32> {
        (0..len)
            .map(|i| ((i as f32) * 0.37).sin() * scale + ((i as f32) * 0.13).cos() * (scale * 0.5))
            .collect()
    }

    #[test]
    fn test_quant_type_tags_names_and_alignment() {
        let all = [
            QuantType::F32,
            QuantType::BF16,
            QuantType::F16,
            QuantType::Q8_0,
            QuantType::Q4_0,
            QuantType::Q4_K,
            QuantType::Q6_K,
            QuantType::Q5_0,
            QuantType::Q5_K,
            QuantType::NF4,
        ];
        for (idx, &qt) in all.iter().enumerate() {
            assert_eq!(qt.to_tag(), idx as u8);
            assert_eq!(QuantType::from_tag(idx as u8).unwrap(), qt);
        }
        assert!(QuantType::from_tag(10).is_err());

        assert_eq!(QuantType::from_str_name("f32").unwrap(), QuantType::F32);
        assert_eq!(QuantType::from_str_name("FLOAT32").unwrap(), QuantType::F32);
        assert_eq!(QuantType::from_str_name("bf16").unwrap(), QuantType::BF16);
        assert_eq!(
            QuantType::from_str_name("bfloat16").unwrap(),
            QuantType::BF16
        );
        assert_eq!(QuantType::from_str_name("f16").unwrap(), QuantType::F16);
        assert_eq!(QuantType::from_str_name("float16").unwrap(), QuantType::F16);
        assert_eq!(QuantType::from_str_name("q8_0").unwrap(), QuantType::Q8_0);
        assert_eq!(QuantType::from_str_name("q4_0").unwrap(), QuantType::Q4_0);
        assert_eq!(QuantType::from_str_name("q4_k").unwrap(), QuantType::Q4_K);
        assert_eq!(QuantType::from_str_name("q4_k_m").unwrap(), QuantType::Q4_K);
        assert_eq!(QuantType::from_str_name("q6_k").unwrap(), QuantType::Q6_K);
        assert_eq!(QuantType::from_str_name("nf4").unwrap(), QuantType::NF4);
        assert_eq!(QuantType::NF4.to_string(), "nf4");
        assert_eq!(QuantType::NF4.block_size(), 64);
        assert_eq!(QuantType::NF4.block_bytes(), 34);
        assert!(QuantType::from_str_name("q2_k").is_err());

        assert_eq!(QuantType::F32.row_bytes(3).unwrap(), 12);
        assert_eq!(QuantType::BF16.row_bytes(3).unwrap(), 6);
        assert_eq!(QuantType::F16.row_bytes(3).unwrap(), 6);
        assert_eq!(QuantType::Q8_0.row_bytes(64).unwrap(), 68);
        assert_eq!(QuantType::Q4_0.row_bytes(64).unwrap(), 36);
        assert_eq!(QuantType::NF4.row_bytes(128).unwrap(), 68);
        assert_eq!(QuantType::Q4_K.row_bytes(512).unwrap(), 288);
        assert_eq!(QuantType::Q6_K.row_bytes(512).unwrap(), 420);

        for &qt in &all {
            assert!(matches!(
                qt.row_bytes(0),
                Err(OchreError::InvalidParameter(_))
            ));
        }
        assert!(matches!(
            QuantType::Q8_0.row_bytes(48),
            Err(OchreError::InvalidParameter(_))
        ));
        assert!(matches!(
            QuantType::Q4_0.row_bytes(31),
            Err(OchreError::InvalidParameter(_))
        ));
        assert!(matches!(
            QuantType::NF4.row_bytes(96),
            Err(OchreError::InvalidParameter(_))
        ));
        assert!(matches!(
            QuantType::Q4_K.row_bytes(128),
            Err(OchreError::InvalidParameter(_))
        ));
        assert!(matches!(
            QuantType::Q6_K.row_bytes(320),
            Err(OchreError::InvalidParameter(_))
        ));

        assert!(matches!(
            QuantizedMatrix::from_raw(2, 32, QuantType::Q8_0, vec![0u8; 34]),
            Err(OchreError::InvalidParameter(_))
        ));
        assert!(matches!(
            QuantizedMatrix::from_raw(1, 30, QuantType::Q8_0, vec![0u8; 34]),
            Err(OchreError::InvalidParameter(_))
        ));
    }

    #[test]
    fn test_resolve_tensor_quant() {
        assert_eq!(resolve_tensor_quant(QuantType::Q4_K, 256), QuantType::Q4_K);
        assert_eq!(resolve_tensor_quant(QuantType::Q6_K, 512), QuantType::Q6_K);
        assert_eq!(resolve_tensor_quant(QuantType::Q4_K, 320), QuantType::Q8_0);
        assert_eq!(resolve_tensor_quant(QuantType::Q6_K, 64), QuantType::Q8_0);
        assert_eq!(resolve_tensor_quant(QuantType::Q4_K, 100), QuantType::F16);
        assert_eq!(resolve_tensor_quant(QuantType::Q6_K, 100), QuantType::F16);
        assert_eq!(resolve_tensor_quant(QuantType::Q8_0, 64), QuantType::Q8_0);
        assert_eq!(resolve_tensor_quant(QuantType::Q8_0, 50), QuantType::F16);
        assert_eq!(resolve_tensor_quant(QuantType::Q4_0, 50), QuantType::F16);
        assert_eq!(resolve_tensor_quant(QuantType::NF4, 64), QuantType::NF4);
        assert_eq!(resolve_tensor_quant(QuantType::NF4, 128), QuantType::NF4);
        assert_eq!(resolve_tensor_quant(QuantType::NF4, 96), QuantType::Q8_0);
        assert_eq!(resolve_tensor_quant(QuantType::NF4, 50), QuantType::F16);
        assert_eq!(resolve_tensor_quant(QuantType::BF16, 17), QuantType::BF16);
    }

    #[test]
    fn test_ggml_hand_constructed_q4_0_and_q8_0_layouts() {
        // Q8_0: d = 0.5, qs = [0, 1, -2, ...]
        let mut q8_bytes = vec![0u8; 34];
        q8_bytes[0..2].copy_from_slice(&f32_to_f16(0.5).to_le_bytes());
        for j in 0..32 {
            q8_bytes[2 + j] = ((j as i8) - 16) as u8;
        }
        let q8 = QuantizedMatrix::from_raw(1, 32, QuantType::Q8_0, q8_bytes).unwrap();
        let mut out8 = vec![0.0f32; 32];
        q8.gather_row_f32(0, &mut out8).unwrap();
        for (j, &val) in out8.iter().enumerate() {
            assert!((val - 0.5 * ((j as f32) - 16.0)).abs() < 1e-6);
        }

        // Q4_0: d = 2.0, byte j = lo | (hi << 4); lo maps to elem j, hi maps to elem j + 16
        let mut q4_bytes = vec![0u8; 18];
        q4_bytes[0..2].copy_from_slice(&f32_to_f16(2.0).to_le_bytes());
        for j in 0..16 {
            let lo = (j as u8) & 0x0F;
            let hi = (15 - j as u8) & 0x0F;
            q4_bytes[2 + j] = lo | (hi << 4);
        }
        let q4 = QuantizedMatrix::from_raw(1, 32, QuantType::Q4_0, q4_bytes).unwrap();
        let mut out4 = vec![0.0f32; 32];
        q4.gather_row_f32(0, &mut out4).unwrap();
        for j in 0..16 {
            assert!((out4[j] - 2.0 * ((j as f32) - 8.0)).abs() < 1e-6);
            assert!((out4[j + 16] - 2.0 * (((15 - j) as f32) - 8.0)).abs() < 1e-6);
        }
    }

    #[test]
    fn test_ggml_hand_constructed_q4_k_and_q6_k_layouts() {
        // Q4_K: 8 sub-blocks with arbitrary 6-bit scales/mins (testing both j < 4 and j >= 4 bit packing)
        let mut q4k_bytes = vec![0u8; 144];
        q4k_bytes[0..2].copy_from_slice(&f32_to_f16(0.25).to_le_bytes());
        q4k_bytes[2..4].copy_from_slice(&f32_to_f16(0.5).to_le_bytes());
        let sc: [u8; 8] = [3, 19, 42, 61, 7, 35, 51, 63];
        let mn: [u8; 8] = [1, 14, 29, 55, 11, 22, 47, 60];
        let packed_sc = pack_scale_min_k4(&sc, &mn);
        for j in 0..8 {
            assert_eq!(get_scale_min_k4(j, &packed_sc), (sc[j], mn[j]));
        }
        q4k_bytes[4..16].copy_from_slice(&packed_sc);
        for chunk in 0..4 {
            for l in 0..32 {
                let lo = ((chunk + l) % 16) as u8;
                let hi = ((chunk * 3 + l) % 16) as u8;
                q4k_bytes[16 + chunk * 32 + l] = lo | (hi << 4);
            }
        }
        let q4k = QuantizedMatrix::from_raw(1, 256, QuantType::Q4_K, q4k_bytes).unwrap();
        let mut out_q4k = vec![0.0f32; 256];
        q4k.gather_row_f32(0, &mut out_q4k).unwrap();
        for chunk in 0..4 {
            let d1 = 0.25 * (sc[chunk * 2] as f32);
            let m1 = 0.5 * (mn[chunk * 2] as f32);
            let d2 = 0.25 * (sc[chunk * 2 + 1] as f32);
            let m2 = 0.5 * (mn[chunk * 2 + 1] as f32);
            for l in 0..32 {
                let lo = ((chunk + l) % 16) as f32;
                let hi = ((chunk * 3 + l) % 16) as f32;
                assert!((out_q4k[chunk * 64 + l] - (d1 * lo - m1)).abs() < 1e-5);
                assert!((out_q4k[chunk * 64 + 32 + l] - (d2 * hi - m2)).abs() < 1e-5);
            }
        }

        // Q6_K: verify negative & positive i8 sub-block scales + 6-bit ql/qh reconstruction
        let mut q6k_bytes = vec![0u8; 210];
        let mut expected_vals = vec![0.0f32; 256];
        let d_val = 0.125f32;
        q6k_bytes[208..210].copy_from_slice(&f32_to_f16(d_val).to_le_bytes());
        let sc_i8: [i8; 16] = [-12, 5, -3, 17, 8, -9, 1, -15, 4, -6, 11, -2, 7, -8, 13, -1];
        for (ib, &s) in sc_i8.iter().enumerate() {
            q6k_bytes[192 + ib] = s as u8;
        }
        let mut u6 = [0u8; 256];
        for i in 0..256 {
            u6[i] = ((i * 7 + 3) % 64) as u8;
            let q_signed = (u6[i] as i32) - 32;
            expected_vals[i] = d_val * (sc_i8[i / 16] as f32) * (q_signed as f32);
        }
        for h in 0..2 {
            for l in 0..32 {
                let u1 = u6[h * 128 + l];
                let u2 = u6[h * 128 + l + 32];
                let u3 = u6[h * 128 + l + 64];
                let u4 = u6[h * 128 + l + 96];
                q6k_bytes[h * 64 + l] = (u1 & 0x0F) | ((u3 & 0x0F) << 4);
                q6k_bytes[h * 64 + l + 32] = (u2 & 0x0F) | ((u4 & 0x0F) << 4);
                q6k_bytes[128 + h * 32 + l] = ((u1 >> 4) & 0x03)
                    | (((u2 >> 4) & 0x03) << 2)
                    | (((u3 >> 4) & 0x03) << 4)
                    | (((u4 >> 4) & 0x03) << 6);
            }
        }
        let q6k = QuantizedMatrix::from_raw(1, 256, QuantType::Q6_K, q6k_bytes).unwrap();
        let mut out_q6k = vec![0.0f32; 256];
        q6k.gather_row_f32(0, &mut out_q6k).unwrap();
        for i in 0..256 {
            assert!((out_q6k[i] - expected_vals[i]).abs() < 1e-5);
        }
    }

    #[test]
    fn test_quantize_dequantize_roundtrip_all_types() {
        let rows = 4;
        let cols = 256;
        let weights = deterministic_data(rows * cols, 2.5);

        let tolerances = [
            (QuantType::F32, 1e-6),
            (QuantType::BF16, 0.03),
            (QuantType::F16, 0.005),
            (QuantType::Q8_0, 0.04),
            (QuantType::Q6_K, 0.12),
            (QuantType::Q5_K, 0.20),
            (QuantType::Q5_0, 0.25),
            (QuantType::Q4_K, 0.35),
            (QuantType::Q4_0, 0.45),
            (QuantType::NF4, 0.60),
        ];

        for &(qtype, tol) in &tolerances {
            let qm = QuantizedMatrix::quantize_from_f32(&weights, rows, cols, qtype).unwrap();
            assert_eq!(qm.byte_len(), rows * qtype.row_bytes(cols).unwrap());
            let mut row_buf = vec![0.0f32; cols];
            for r in 0..rows {
                qm.gather_row_f32(r, &mut row_buf).unwrap();
                for c in 0..cols {
                    let err = (row_buf[c] - weights[r * cols + c]).abs();
                    assert!(
                        err <= tol,
                        "Roundtrip error {err} exceeded tol {tol} for {qtype} at ({r}, {c})"
                    );
                }
            }
        }
    }

    fn deterministic_x(len: usize, scale: f32) -> Vec<f32> {
        (0..len)
            .map(|i| {
                ((i as f32) * 0.53 + 0.7).cos() * scale
                    - ((i as f32) * 0.19 + 0.3).sin() * (scale * 0.4)
            })
            .collect()
    }

    #[test]
    fn test_simd_vs_scalar_parity_and_matvec_matmul_nt() {
        let cases = [
            (QuantType::F32, 72, 275), // exercises scalar tail after AVX2 16/8-wide loop
            (QuantType::BF16, 72, 275),
            (QuantType::F16, 72, 275),
            (QuantType::Q8_0, 64, 288), // > 16_384 elems to exercise Rayon par_chunks_mut
            (QuantType::Q4_0, 64, 288),
            (QuantType::Q5_0, 64, 288),
            (QuantType::Q4_K, 64, 512),
            (QuantType::Q5_K, 64, 512),
            (QuantType::Q6_K, 64, 512),
            (QuantType::NF4, 64, 320),
        ];
        let isa = detect_quant_isa();

        for &(qtype, rows, cols) in &cases {
            let weights = deterministic_data(rows * cols, 1.5);
            let qm = QuantizedMatrix::quantize_from_f32(&weights, rows, cols, qtype).unwrap();
            let row_bytes = qtype.row_bytes(cols).unwrap();

            // Single-vector matvec parity: SIMD dispatch vs scalar reference
            let x = deterministic_x(cols, 1.2);
            let mut out_simd = vec![0.0f32; rows];
            qm.matvec_f32(&x, &mut out_simd, &DeviceType::Cpu).unwrap();

            // Also test Wgpu device path (real WGSL GPU kernel for Q4_0/Q4_K/NF4, CPU fallback otherwise)
            let mut out_wgpu = vec![0.0f32; rows];
            qm.matvec_f32(&x, &mut out_wgpu, &DeviceType::Wgpu).unwrap();
            for (r, (&cpu_v, &gpu_v)) in out_simd.iter().zip(out_wgpu.iter()).enumerate() {
                let tol = 1e-3 * cpu_v.abs().max(1.0);
                assert!(
                    (cpu_v - gpu_v).abs() < tol,
                    "Wgpu vs CPU SIMD mismatch for {qtype} row {r}: cpu={cpu_v}, wgpu={gpu_v}"
                );
            }

            for (r, w_row) in qm.data.chunks_exact(row_bytes).enumerate() {
                let ref_scalar = dot_row_scalar(w_row, &x, qtype);
                let direct_simd = dot_row_dispatch(w_row, &x, qtype, isa);
                assert!(
                    (out_simd[r] - ref_scalar).abs() < 1e-4,
                    "SIMD vs scalar mismatch for {qtype} row {r}: simd={}, scalar={}",
                    out_simd[r],
                    ref_scalar
                );
                assert!((out_simd[r] - direct_simd).abs() < 1e-6);
            }

            // Batched matmul_nt_f32 parity against dequantized f32 matmul
            let seq_len = 5;
            let x_batch = deterministic_x(seq_len * cols, 1.0);
            let mut out_batch = vec![0.0f32; seq_len * rows];
            qm.matmul_nt_f32(&x_batch, seq_len, &mut out_batch, &DeviceType::Cpu)
                .unwrap();

            let mut deq_row = vec![0.0f32; cols];
            for r in 0..rows {
                qm.gather_row_f32(r, &mut deq_row).unwrap();
                for t in 0..seq_len {
                    let mut ref_dot = 0.0f32;
                    for c in 0..cols {
                        ref_dot += deq_row[c] * x_batch[t * cols + c];
                    }
                    let got = out_batch[t * rows + r];
                    assert!(
                        (got - ref_dot).abs() < 5e-4,
                        "matmul_nt mismatch for {qtype} at (t={t}, r={r}): got={got}, ref={ref_dot}"
                    );
                }
            }
        }
    }

    #[test]
    fn test_nf4_hand_constructed_layout_and_dequantize_row_slice() {
        let mut nf4_bytes = vec![0u8; 68]; // 2 rows x 64 cols
        // Row 0: scale = 2.0, j in 0..32 -> lo = j % 16, hi = (15 - (j % 16))
        nf4_bytes[0..2].copy_from_slice(&f32_to_f16(2.0).to_le_bytes());
        for j in 0..32 {
            let lo = (j % 16) as u8;
            let hi = (15 - (j % 16)) as u8;
            nf4_bytes[2 + j] = lo | (hi << 4);
        }
        // Row 1: scale = 0.5, lo = 15 (1.0), hi = 0 (-1.0)
        nf4_bytes[34..36].copy_from_slice(&f32_to_f16(0.5).to_le_bytes());
        for j in 0..32 {
            nf4_bytes[36 + j] = 15u8;
        }

        let qm = QuantizedMatrix::from_raw(2, 64, QuantType::NF4, nf4_bytes).unwrap();
        let mut slice_out = vec![0.0f32; 128];
        qm.dequantize_row_slice(0, 2, &mut slice_out).unwrap();

        for j in 0..32 {
            let exp_lo = 2.0 * NF4_CODEBOOK[j % 16];
            let exp_hi = 2.0 * NF4_CODEBOOK[15 - (j % 16)];
            assert!((slice_out[j] - exp_lo).abs() < 1e-6);
            assert!((slice_out[j + 32] - exp_hi).abs() < 1e-6);
            assert!((slice_out[64 + j] - 0.5).abs() < 1e-6);
            assert!((slice_out[64 + j + 32] + 0.5).abs() < 1e-6);
        }

        let mut single_row = vec![0.0f32; 64];
        qm.dequantize_row_slice(1, 1, &mut single_row).unwrap();
        assert_eq!(single_row, slice_out[64..128]);
    }

    #[test]
    fn test_matmul_nn_f32_and_large_matmul_nt_f32_parity() {
        for qtype in [
            QuantType::NF4,
            QuantType::Q8_0,
            QuantType::BF16,
            QuantType::F16,
            QuantType::Q4_K,
        ] {
            let rows = 72; // > TILE_ROWS=32 to exercise multi-tile accumulation
            let cols = 256;
            let seq_len = 9;
            let weights = deterministic_data(rows * cols, 1.2);
            let qm = QuantizedMatrix::quantize_from_f32(&weights, rows, cols, qtype).unwrap();
            let mut w_deq = vec![0.0f32; rows * cols];
            qm.dequantize_row_slice(0, rows, &mut w_deq).unwrap();

            let dy = deterministic_x(seq_len * rows, 0.8);
            let dx_init = deterministic_data(seq_len * cols, 0.5);

            for beta in [0.0f32, 0.75f32] {
                let mut dx_got = dx_init.clone();
                qm.matmul_nn_f32(&dy, seq_len, &mut dx_got, beta, &DeviceType::Cpu)
                    .unwrap();

                for t in 0..seq_len {
                    for c in 0..cols {
                        let mut acc = 0.0f32;
                        for r in 0..rows {
                            acc += dy[t * rows + r] * w_deq[r * cols + c];
                        }
                        let ref_val = beta * dx_init[t * cols + c] + acc;
                        let err = (dx_got[t * cols + c] - ref_val).abs();
                        assert!(
                            err < 1e-4,
                            "matmul_nn_f32 mismatch for {qtype} (beta={beta}) at ({t},{c}): got={}, ref={ref_val}",
                            dx_got[t * cols + c]
                        );
                    }
                }
            }
        }

        // Exercise large-output streaming path in matmul_nt_f32 (> 16_777_216 bytes: 256 * 16400 * 4 = 16.79 MB)
        let rows = 16_400;
        let cols = 64;
        let seq_len = 256;
        let weights = deterministic_data(rows * cols, 0.9);
        let qm = QuantizedMatrix::quantize_from_f32(&weights, rows, cols, QuantType::NF4).unwrap();
        let x = deterministic_x(seq_len * cols, 0.7);
        let mut out = vec![0.0f32; seq_len * rows];
        qm.matmul_nt_f32(&x, seq_len, &mut out, &DeviceType::Cpu)
            .unwrap();

        let mut row_buf = vec![0.0f32; cols];
        for &r in &[0usize, 31, 32, 8199, rows - 1] {
            qm.gather_row_f32(r, &mut row_buf).unwrap();
            for &t in &[0usize, 63, 128, seq_len - 1] {
                let mut ref_dot = 0.0f32;
                for c in 0..cols {
                    ref_dot += row_buf[c] * x[t * cols + c];
                }
                let got = out[t * rows + r];
                assert!(
                    (got - ref_dot).abs() < 1e-4,
                    "large matmul_nt_f32 mismatch at (t={t}, r={r}): got={got}, ref={ref_dot}"
                );
            }
        }
    }

    #[test]
    fn test_quantized_matrix_clone_fresh_wgpu_id_and_wgpu_parity() {
        let rows = 128;
        let cols = 256;
        let weights = deterministic_data(rows * cols, 0.8);
        let x = deterministic_x(cols, 0.6);

        for qtype in [QuantType::Q4_0, QuantType::NF4, QuantType::Q4_K] {
            let orig = QuantizedMatrix::quantize_from_f32(&weights, rows, cols, qtype).unwrap();
            let cloned = orig.clone();
            assert_eq!(orig, cloned);
            assert_ne!(
                orig.wgpu_cache_id(),
                cloned.wgpu_cache_id(),
                "Clone must allocate a distinct wgpu_id so dropping clone never evicts original"
            );

            let mut out_cpu = vec![0.0f32; rows];
            let mut out_wgpu = vec![0.0f32; rows];
            orig.matvec_f32(&x, &mut out_cpu, &DeviceType::Cpu).unwrap();
            drop(cloned);
            orig.matvec_f32(&x, &mut out_wgpu, &DeviceType::Wgpu)
                .unwrap();

            for r in 0..rows {
                assert!(
                    (out_cpu[r] - out_wgpu[r]).abs() < 1e-3,
                    "wgpu/cpu mismatch for {qtype} row {r}: cpu={} vs wgpu={}",
                    out_cpu[r],
                    out_wgpu[r]
                );
            }
        }
    }
}
