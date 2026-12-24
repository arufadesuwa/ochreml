// OchreML EntroSketch Engine (＾▽＾)
// Experimental Linear-Time Multi-Order Byte/Entropy Context-Sketch Learner (v1.0.1a5 only).
// Features fixed-memory 2-Hash Count-Min Multi-Order PPM, exact document-level LOO,
// unbiased class-vs-other Shannon MDL pure-noise guard, Dual-Grid Multi-Resolution Quantile
// Byte Codec, Delta-Bytes 1D signal codec, pure-Rust LLR calibration, and global+local
// surprise-window unsupervised anomaly detection (*≧ω≦*).

use crate::device::{DeviceType, parse_device, resolve_loaded_device};
use crate::dit_io::{
    ByteReader, check_magic_and_tag, write_bool, write_bytes, write_f64, write_f64_vec,
    write_header, write_opt_str, write_usize,
};
use crate::error::{OchreError, OchreResult};
use crate::experimental::{
    AtomRecord, AtomValue, SplitMix64, TAG_ENTROSKETCH_ANOMALY, TAG_ENTROSKETCH_CLASSIFIER,
    interp_clamped, read_u32_vec, write_u32_vec,
};
use crate::logistic_regression::{
    LogisticRegression, extract_sorted_classes, map_labels_to_indices,
};
use crate::matrix::Matrix;
use rayon::prelude::*;
use std::collections::HashMap;

const M1: u64 = 0x9E37_79B9_7F4A_7C15;
const M2: u64 = 0xBF58_476D_1CE4_E5B9;
const M3: u64 = 0x94D0_49BB_1331_11EB;
const ROLLING_BASE: u64 = 263;
const K_SEED_MULT: u64 = 0x517C_C1B7_2722_0A95;
const BASE_ALPHAS: [f64; 8] = [1.0, 4.0, 3.0, 2.5, 2.0, 1.5, 1.2, 1.0];

#[inline(always)]
fn sketch_mix64(x: u64, seed: u64) -> u64 {
    let mut z = (x ^ seed).wrapping_mul(M1);
    z = (z ^ (z >> 30)).wrapping_mul(M2);
    z = (z ^ (z >> 27)).wrapping_mul(M3);
    z ^ (z >> 31)
}

fn median_f64(vals: &[f64]) -> f64 {
    let mut finite: Vec<f64> = vals.iter().copied().filter(|v| v.is_finite()).collect();
    if finite.is_empty() {
        return 0.0;
    }
    finite.sort_by(|a, b| a.total_cmp(b));
    let mid = finite.len() / 2;
    if finite.len() % 2 == 1 {
        finite[mid]
    } else {
        0.5 * (finite[mid - 1] + finite[mid])
    }
}

// ============================================================================
// Dual-Grid Multi-Resolution Quantile Byte Codec & Delta-Bytes 1D Signal Codec
// ============================================================================

/// Maps continuous numbers into a 9-byte Dual-Grid hierarchical byte stream:
/// Grid A (coarse 6, medium 18, fine 64) + half-bin shifted Grid B (coarse 6, medium 18) (＾▽＾).
#[derive(Debug, Clone)]
pub struct NumericQuantileByteCodec {
    pub xs: Vec<f64>,
    pub ps: Vec<f64>,
}

impl NumericQuantileByteCodec {
    /// Fit a 64-knot empirical CDF codec on finite numeric values.
    pub fn fit(values: &[f64], n_knots: usize) -> Self {
        let mut finite: Vec<f64> = values.iter().copied().filter(|v| v.is_finite()).collect();
        if finite.len() < 4 {
            return Self {
                xs: vec![0.0, 1.0],
                ps: vec![0.5, 0.5],
            };
        }
        finite.sort_by(|a, b| a.total_cmp(b));
        let n = finite.len();
        let knots = n_knots.max(4);
        let mut uniq_x: Vec<f64> = Vec::with_capacity(knots);
        for i in 0..knots {
            let q = 0.002 + (0.996 * (i as f64)) / ((knots - 1) as f64);
            let pos = q * ((n - 1) as f64);
            let lo = (pos.floor() as usize).min(n - 1);
            let hi = (lo + 1).min(n - 1);
            let x = finite[lo] + (pos - lo as f64) * (finite[hi] - finite[lo]);
            if uniq_x
                .last()
                .map(|&prev| (x - prev).abs() > 1e-15)
                .unwrap_or(true)
            {
                uniq_x.push(x);
            }
        }
        if uniq_x.len() < 2 {
            let v0 = uniq_x.first().copied().unwrap_or(0.0);
            return Self {
                xs: vec![v0, v0 + 1.0],
                ps: vec![0.5, 0.5],
            };
        }
        let inv_n = 1.0 / (n as f64);
        let ps: Vec<f64> = uniq_x
            .iter()
            .map(|&xk| {
                let p_l = finite.partition_point(|&v| v < xk) as f64;
                let p_r = finite.partition_point(|&v| v <= xk) as f64;
                (0.5 * (p_l + p_r) * inv_n).clamp(0.0, 0.999_999)
            })
            .collect();
        Self { xs: uniq_x, ps }
    }

    /// Encode one scalar value with a feature `key_tag` into 9 Dual-Grid bytes.
    #[inline]
    pub fn encode_scalar(&self, val: f64, key_tag: usize) -> [u8; 9] {
        let u = if val.is_finite() {
            interp_clamped(val, &self.xs, &self.ps).clamp(0.0, 0.999_999)
        } else {
            0.5
        };
        let c_a = ((u * 6.0).floor() as usize).min(5) as u8;
        let m_a = ((u * 18.0).floor() as usize).min(17) as u8;
        let f_a = ((u * 64.0).floor() as usize).min(63) as u8;
        let c_b = ((u * 6.0 + 0.5).floor() as usize).min(6) as u8;
        let m_b = ((u * 18.0 + 0.5).floor() as usize).min(18) as u8;
        let t1 = 0x20u8 + (key_tag % 96) as u8;
        let t2 = 0x20u8 + ((key_tag.wrapping_mul(7).wrapping_add(13)) % 96) as u8;
        [
            0x1E,
            t1,
            0x80 + c_a,
            0x90 + m_a,
            0xB0 + f_a,
            0x1F,
            t2,
            0x88 + c_b,
            0xA4 + m_b,
        ]
    }

    pub fn write_to(&self, buf: &mut Vec<u8>) {
        write_f64_vec(buf, &self.xs);
        write_f64_vec(buf, &self.ps);
    }

    pub fn read_from(reader: &mut ByteReader<'_>) -> OchreResult<Self> {
        let xs = reader.read_f64_vec()?;
        let ps = reader.read_f64_vec()?;
        Ok(Self { xs, ps })
    }
}

/// Encode a 1D continuous waveform/time-series into interleaved delta-quantized bytes
/// capturing amplitude, 1st derivative (velocity), and 2nd derivative (curvature) (o´∀｀o).
pub fn encode_signal_to_bytes(sig: &[f64]) -> Vec<u8> {
    let n = sig.len();
    if n < 3 {
        return vec![0u8];
    }
    let m = median_f64(sig);
    let abs_dev: Vec<f64> = sig.iter().map(|&v| (v - m).abs()).collect();
    let sd = 1.4826 * median_f64(&abs_dev) + 1e-6;
    let z: Vec<f64> = sig
        .iter()
        .map(|&v| {
            if v.is_finite() {
                ((v - m) / sd).clamp(-3.0, 3.0)
            } else {
                0.0
            }
        })
        .collect();

    let mut d1 = Vec::with_capacity(n);
    d1.push(0.0);
    for i in 1..n {
        d1.push(z[i] - z[i - 1]);
    }
    let d1_abs: Vec<f64> = d1.iter().map(|&v| v.abs()).collect();
    let d1_sd = 1.4826 * median_f64(&d1_abs) + 1e-6;
    let z1: Vec<f64> = d1.iter().map(|&v| (v / d1_sd).clamp(-3.0, 3.0)).collect();

    let mut d2 = Vec::with_capacity(n);
    d2.push(0.0);
    for i in 1..n {
        d2.push(z1[i] - z1[i - 1]);
    }
    let d2_abs: Vec<f64> = d2.iter().map(|&v| v.abs()).collect();
    let d2_sd = 1.4826 * median_f64(&d2_abs) + 1e-6;
    let z2: Vec<f64> = d2.iter().map(|&v| (v / d2_sd).clamp(-3.0, 3.0)).collect();

    let mut out = Vec::with_capacity(n * 3);
    for i in 0..n {
        let b0 = (((z[i] + 3.0) / 6.0 * 16.0).floor() as i32).clamp(0, 15) as u8 + 0x20;
        let b1 = (((z1[i] + 3.0) / 6.0 * 16.0).floor() as i32).clamp(0, 15) as u8 + 0x40;
        let b2 = (((z2[i] + 3.0) / 6.0 * 16.0).floor() as i32).clamp(0, 15) as u8 + 0x60;
        out.push(b0);
        out.push(b1);
        out.push(b2);
    }
    out
}

fn encode_tabular_matrix(
    x: &Matrix,
    codecs: &[NumericQuantileByteCodec],
    numeric_aware: bool,
    max_bytes: usize,
) -> Vec<Vec<u8>> {
    let n = x.rows;
    let p = x.cols;
    (0..n)
        .into_par_iter()
        .map(|i| {
            let row = &x.data[i * p..(i + 1) * p];
            if numeric_aware && codecs.len() == p {
                let mut bytes = Vec::with_capacity((p * 9).min(max_bytes));
                for j in 0..p {
                    let chunk = codecs[j].encode_scalar(row[j], j);
                    let rem = max_bytes.saturating_sub(bytes.len());
                    if rem == 0 {
                        break;
                    }
                    bytes.extend_from_slice(&chunk[..rem.min(9)]);
                }
                bytes
            } else {
                let mut s = String::new();
                for (j, &v) in row.iter().enumerate() {
                    if j > 0 {
                        s.push(' ');
                    }
                    s.push_str(&format!("f{j}={v:.4}"));
                    if s.len() >= max_bytes {
                        break;
                    }
                }
                let mut b = s.into_bytes();
                b.truncate(max_bytes);
                b
            }
        })
        .collect()
}

fn fit_atom_codecs(
    records: &[AtomRecord],
) -> (
    HashMap<String, NumericQuantileByteCodec>,
    HashMap<String, usize>,
) {
    let mut num_vals: HashMap<String, Vec<f64>> = HashMap::new();
    for atoms in records {
        for (k, v) in atoms {
            if let AtomValue::Num(fv) = v
                && fv.is_finite()
            {
                num_vals.entry(k.clone()).or_default().push(*fv);
            }
        }
    }
    let mut keys: Vec<String> = num_vals.keys().cloned().collect();
    keys.sort();
    let key_ids: HashMap<String, usize> = keys
        .iter()
        .enumerate()
        .map(|(i, k)| (k.clone(), i))
        .collect();
    let codecs: HashMap<String, NumericQuantileByteCodec> = num_vals
        .into_par_iter()
        .map(|(k, vals)| (k, NumericQuantileByteCodec::fit(&vals, 64)))
        .collect();
    (codecs, key_ids)
}

fn encode_atom_records(
    records: &[AtomRecord],
    codecs: &HashMap<String, NumericQuantileByteCodec>,
    key_ids: &HashMap<String, usize>,
    numeric_aware: bool,
    max_bytes: usize,
) -> Vec<Vec<u8>> {
    records
        .par_iter()
        .map(|atoms| {
            let mut out = Vec::with_capacity(256.min(max_bytes));
            for (k, v) in atoms {
                if out.len() >= max_bytes {
                    break;
                }
                match v {
                    AtomValue::Num(fv) if fv.is_finite() => {
                        if numeric_aware && let Some(codec) = codecs.get(k) {
                            let kid = key_ids.get(k).copied().unwrap_or(0);
                            let chunk = codec.encode_scalar(*fv, kid);
                            let rem = max_bytes.saturating_sub(out.len());
                            out.extend_from_slice(&chunk[..rem.min(9)]);
                        } else {
                            let s = format!("\x1c{k}={fv:.4}");
                            let b = s.as_bytes();
                            let rem = max_bytes.saturating_sub(out.len());
                            out.extend_from_slice(&b[..rem.min(b.len())]);
                        }
                    }
                    AtomValue::Num(_) => {}
                    AtomValue::Sym(sym) => {
                        let s = format!("\x1c{k}={sym}");
                        let b = s.as_bytes();
                        let rem = max_bytes.saturating_sub(out.len());
                        out.extend_from_slice(&b[..rem.min(b.len())]);
                    }
                }
            }
            out
        })
        .collect()
}

fn write_atom_codecs(
    buf: &mut Vec<u8>,
    codecs: &HashMap<String, NumericQuantileByteCodec>,
    key_ids: &HashMap<String, usize>,
) {
    let mut keys: Vec<&String> = codecs.keys().collect();
    keys.sort();
    write_usize(buf, keys.len());
    for k in keys {
        crate::dit_io::write_str(buf, k);
        write_usize(buf, key_ids.get(k).copied().unwrap_or(0));
        codecs[k].write_to(buf);
    }
}

fn read_atom_codecs(
    reader: &mut ByteReader<'_>,
) -> OchreResult<(
    HashMap<String, NumericQuantileByteCodec>,
    HashMap<String, usize>,
)> {
    let len = reader.read_usize()?;
    let mut codecs = HashMap::with_capacity(len);
    let mut key_ids = HashMap::with_capacity(len);
    for _ in 0..len {
        let k = reader.read_str()?;
        let kid = reader.read_usize()?;
        let codec = NumericQuantileByteCodec::read_from(reader)?;
        key_ids.insert(k.clone(), kid);
        codecs.insert(k, codec);
    }
    Ok((codecs, key_ids))
}

// ============================================================================
// Streaming 2-Hash Count-Min Multi-Order PPM Byte Context Sketch
// ============================================================================

/// Fixed-memory `O(1)`-RAM streaming multi-order byte language model (orders `0..=max_order`).
/// Exact histogram at order 0 + 2-Hash Count-Min Sketches at orders `1..=K` (*≧ω≦*).
#[derive(Debug, Clone)]
pub struct ByteContextSketch {
    pub max_order: usize,
    pub sketch_bits: usize,
    mask: u64,
    c0: Vec<u32>,
    total_bytes: u64,
    ctx_t1: Vec<Vec<u32>>,
    ctx_t2: Vec<Vec<u32>>,
    pair_t1: Vec<Vec<u32>>,
    pair_t2: Vec<Vec<u32>>,
    alphas: Vec<f64>,
}

impl ByteContextSketch {
    pub fn new(max_order: usize, sketch_bits: usize) -> OchreResult<Self> {
        if max_order == 0 || max_order > 12 {
            return Err(OchreError::InvalidParameter(format!(
                "max_order ({max_order}) must be in 1..=12"
            )));
        }
        if !(8..=24).contains(&sketch_bits) {
            return Err(OchreError::InvalidParameter(format!(
                "sketch_bits ({sketch_bits}) must be in 8..=24"
            )));
        }
        let table_size = 1usize << sketch_bits;
        let alphas: Vec<f64> = (0..=max_order)
            .map(|k| BASE_ALPHAS[k.min(BASE_ALPHAS.len() - 1)])
            .collect();
        Ok(Self {
            max_order,
            sketch_bits,
            mask: (table_size - 1) as u64,
            c0: vec![0u32; 256],
            total_bytes: 0,
            ctx_t1: (0..max_order).map(|_| vec![0u32; table_size]).collect(),
            ctx_t2: (0..max_order).map(|_| vec![0u32; table_size]).collect(),
            pair_t1: (0..max_order).map(|_| vec![0u32; table_size]).collect(),
            pair_t2: (0..max_order).map(|_| vec![0u32; table_size]).collect(),
            alphas,
        })
    }

    /// Single-pass `O(total bytes)` streaming update across a batch of byte documents.
    pub fn update(&mut self, docs: &[Vec<u8>]) {
        let k_max = self.max_order;
        let mask = self.mask;

        for doc in docs {
            let len = doc.len();
            if len == 0 {
                continue;
            }
            self.total_bytes = self.total_bytes.saturating_add(len as u64);
            for &b in doc {
                self.c0[b as usize] = self.c0[b as usize].saturating_add(1);
            }

            for pos in 1..len {
                let target = u64::from(doc[pos]);
                let max_k = k_max.min(pos);
                let mut ctx_h = u64::from(doc[pos - 1]);
                for k in 1..=max_k {
                    if k > 1 {
                        // Compute k-byte context hash matching rolling polynomial order:
                        // ctx_h = sum_{j=0}^{k-1} doc[pos - k + j] * BASE^(k - 1 - j)
                        let mut h = 0u64;
                        for &cb in &doc[pos - k..pos] {
                            h = h.wrapping_mul(ROLLING_BASE).wrapping_add(u64::from(cb));
                        }
                        ctx_h = h;
                    }
                    let pair_h = ctx_h.wrapping_mul(ROLLING_BASE).wrapping_add(target);
                    let idx = k - 1;
                    let k_seed = (k as u64).wrapping_mul(K_SEED_MULT);

                    let h1_c = (sketch_mix64(ctx_h, k_seed ^ M1) & mask) as usize;
                    let h2_c = (sketch_mix64(ctx_h, k_seed ^ M2) & mask) as usize;
                    let h1_p = (sketch_mix64(pair_h, k_seed ^ M3) & mask) as usize;
                    let h2_p = (sketch_mix64(pair_h, k_seed ^ (M1 ^ M3)) & mask) as usize;

                    self.ctx_t1[idx][h1_c] = self.ctx_t1[idx][h1_c].saturating_add(1);
                    self.ctx_t2[idx][h2_c] = self.ctx_t2[idx][h2_c].saturating_add(1);
                    self.pair_t1[idx][h1_p] = self.pair_t1[idx][h1_p].saturating_add(1);
                    self.pair_t2[idx][h2_p] = self.pair_t2[idx][h2_p].saturating_add(1);
                }
            }
        }
    }

    /// Score a single document across all orders `0..=max_order`, returning `(bpb[K+1], local_surprise)`.
    /// When `leave_one_out` is true, subtracts this document's own exact hashed counts!
    fn score_one_doc(
        &self,
        doc: &[u8],
        leave_one_out: bool,
        return_local_max: bool,
        window_size: usize,
    ) -> (Vec<f64>, f64) {
        let k_max = self.max_order;
        let len = doc.len();
        if len == 0 {
            return (vec![8.0; k_max + 1], 8.0);
        }
        let mask = self.mask;

        // Order 0 exact probability per byte position
        let mut local_c0 = [0u32; 256];
        if leave_one_out {
            for &b in doc {
                local_c0[b as usize] = local_c0[b as usize].saturating_add(1);
            }
        }
        let c0_ctx = if leave_one_out {
            self.total_bytes.saturating_sub(len as u64) as f64
        } else {
            self.total_bytes as f64
        };
        let a0 = self.alphas[0];
        let mut p_curr = vec![1.0 / 256.0; len];
        let mut sum_bits0 = 0.0f64;
        for (i, &b) in doc.iter().enumerate() {
            let mut cp = f64::from(self.c0[b as usize]);
            if leave_one_out {
                cp = (cp - f64::from(local_c0[b as usize])).max(0.0);
            }
            cp = cp.min(c0_ctx);
            let p = (cp + a0 * (1.0 / 256.0)) / (c0_ctx + a0);
            p_curr[i] = p;
            sum_bits0 += -p.clamp(1e-12, 1.0).log2();
        }
        let mut bpb = vec![8.0; k_max + 1];
        bpb[0] = sum_bits0 / (len as f64);

        // Precompute rolling context hashes iteratively from order 1..=k_max
        let mut ctx_hashes: Vec<u64> = if len > 1 {
            doc[..len - 1].iter().map(|&b| u64::from(b)).collect()
        } else {
            Vec::new()
        };

        for k in 1..=k_max {
            if len <= k {
                bpb[k] = bpb[k - 1];
                continue;
            }
            let idx = k - 1;
            let n_pos = len - k;
            let k_seed = (k as u64).wrapping_mul(K_SEED_MULT);
            let ak = self.alphas[k];

            let mut pair_hashes = Vec::with_capacity(n_pos);
            let mut h1_cs = Vec::with_capacity(n_pos);
            let mut h2_cs = Vec::with_capacity(n_pos);
            let mut h1_ps = Vec::with_capacity(n_pos);
            let mut h2_ps = Vec::with_capacity(n_pos);

            let mut local_c_counts: HashMap<usize, u32> = HashMap::new();
            let mut local_p_counts: HashMap<usize, u32> = HashMap::new();

            for pos in 0..n_pos {
                let ch = ctx_hashes[pos];
                let ph = ch
                    .wrapping_mul(ROLLING_BASE)
                    .wrapping_add(u64::from(doc[pos + k]));
                let h1_c = (sketch_mix64(ch, k_seed ^ M1) & mask) as usize;
                let h2_c = (sketch_mix64(ch, k_seed ^ M2) & mask) as usize;
                let h1_p = (sketch_mix64(ph, k_seed ^ M3) & mask) as usize;
                let h2_p = (sketch_mix64(ph, k_seed ^ (M1 ^ M3)) & mask) as usize;
                if leave_one_out {
                    *local_c_counts.entry(h1_c).or_insert(0) += 1;
                    *local_p_counts.entry(h1_p).or_insert(0) += 1;
                }
                pair_hashes.push(ph);
                h1_cs.push(h1_c);
                h2_cs.push(h2_c);
                h1_ps.push(h1_p);
                h2_ps.push(h2_p);
            }

            let mut sum_bits_k = 0.0f64;
            for pos in 0..n_pos {
                let h1_c = h1_cs[pos];
                let h2_c = h2_cs[pos];
                let h1_p = h1_ps[pos];
                let h2_p = h2_ps[pos];

                let mut c_ctx = f64::from(self.ctx_t1[idx][h1_c].min(self.ctx_t2[idx][h2_c]));
                let mut c_pair = f64::from(self.pair_t1[idx][h1_p].min(self.pair_t2[idx][h2_p]));
                if leave_one_out {
                    c_ctx = (c_ctx - f64::from(local_c_counts[&h1_c])).max(0.0);
                    c_pair = (c_pair - f64::from(local_p_counts[&h1_p])).max(0.0);
                }
                c_pair = c_pair.min(c_ctx);

                let t_pos = pos + k;
                let p_new = (c_pair + ak * p_curr[t_pos]) / (c_ctx + ak);
                p_curr[t_pos] = p_new;
                sum_bits_k += -p_new.clamp(1e-12, 1.0).log2();
            }
            bpb[k] = sum_bits_k / (n_pos as f64);

            // Advance rolling hashes: order k+1 context at pos is order k pair at pos
            if k < k_max && n_pos > 1 {
                pair_hashes.pop();
                ctx_hashes = pair_hashes;
            }
        }

        let local_score = if return_local_max {
            let bits: Vec<f64> = p_curr
                .iter()
                .map(|&p| -p.clamp(1e-12, 1.0).log2())
                .collect();
            let global_mean = bits.iter().sum::<f64>() / (len as f64);
            let w = window_size.max(4);
            if len <= w {
                global_mean
            } else {
                let mut win_sum: f64 = bits[..w].iter().sum();
                let mut max_win = win_sum / (w as f64);
                for i in w..len {
                    win_sum += bits[i] - bits[i - w];
                    let wm = win_sum / (w as f64);
                    if wm > max_win {
                        max_win = wm;
                    }
                }
                0.5 * global_mean + 0.5 * max_win
            }
        } else {
            0.0
        };

        (bpb, local_score)
    }

    /// Parallel multi-order Bits-Per-Byte scoring across all documents (`N x (K + 1)`).
    pub fn score_docs_bpb(
        &self,
        docs: &[Vec<u8>],
        leave_one_out: bool,
        return_local_max: bool,
        window_size: usize,
    ) -> (Vec<Vec<f64>>, Vec<f64>) {
        let scored: Vec<(Vec<f64>, f64)> = docs
            .par_iter()
            .map(|doc| self.score_one_doc(doc, leave_one_out, return_local_max, window_size))
            .collect();
        let mut bpbs = Vec::with_capacity(docs.len());
        let mut locals = Vec::with_capacity(if return_local_max { docs.len() } else { 0 });
        for (b, l) in scored {
            bpbs.push(b);
            if return_local_max {
                locals.push(l);
            }
        }
        (bpbs, locals)
    }

    pub fn write_to(&self, buf: &mut Vec<u8>) {
        write_usize(buf, self.max_order);
        write_usize(buf, self.sketch_bits);
        buf.extend_from_slice(&self.total_bytes.to_le_bytes());
        write_u32_vec(buf, &self.c0);
        for k in 0..self.max_order {
            write_u32_vec(buf, &self.ctx_t1[k]);
            write_u32_vec(buf, &self.ctx_t2[k]);
            write_u32_vec(buf, &self.pair_t1[k]);
            write_u32_vec(buf, &self.pair_t2[k]);
        }
    }

    pub fn read_from(reader: &mut ByteReader<'_>) -> OchreResult<Self> {
        let max_order = reader.read_usize()?;
        let sketch_bits = reader.read_usize()?;
        let tb_bytes = reader.read_exact(8)?;
        let mut arr = [0u8; 8];
        arr.copy_from_slice(tb_bytes);
        let total_bytes = u64::from_le_bytes(arr);
        let c0 = read_u32_vec(reader)?;
        let mut ctx_t1 = Vec::with_capacity(max_order);
        let mut ctx_t2 = Vec::with_capacity(max_order);
        let mut pair_t1 = Vec::with_capacity(max_order);
        let mut pair_t2 = Vec::with_capacity(max_order);
        for _ in 0..max_order {
            ctx_t1.push(read_u32_vec(reader)?);
            ctx_t2.push(read_u32_vec(reader)?);
            pair_t1.push(read_u32_vec(reader)?);
            pair_t2.push(read_u32_vec(reader)?);
        }
        let table_size = 1usize << sketch_bits;
        let alphas: Vec<f64> = (0..=max_order)
            .map(|k| BASE_ALPHAS[k.min(BASE_ALPHAS.len() - 1)])
            .collect();
        Ok(Self {
            max_order,
            sketch_bits,
            mask: (table_size - 1) as u64,
            c0,
            total_bytes,
            ctx_t1,
            ctx_t2,
            pair_t1,
            pair_t2,
            alphas,
        })
    }
}

// ============================================================================
// EntroSketchClassifier (O(N) MDL + Background LLR + Pure-Noise Guard)
// ============================================================================

/// Experimental Linear-Time Multi-Order Byte/Entropy Context-Sketch Classifier (v1.0.1a5 only) (＾▽＾).
#[derive(Debug, Clone)]
pub struct EntroSketchClassifier {
    pub max_order: usize,
    pub sketch_bits: usize,
    pub numeric_aware: bool,
    pub max_bytes: usize,
    pub calibrate: bool,
    pub mdl_z_threshold: f64,
    device: DeviceType,
    pub device_: Option<String>,
    pub classes_: Vec<f64>,
    priors_: Vec<f64>,
    bg_sketch_: Option<ByteContextSketch>,
    class_sketches_: Vec<ByteContextSketch>,
    tabular_codecs_: Vec<NumericQuantileByteCodec>,
    atom_codecs_: HashMap<String, NumericQuantileByteCodec>,
    atom_key_ids_: HashMap<String, usize>,
    calibrator_: Option<LogisticRegression>,
    pub signal_detected_: bool,
    pub mdl_bit_gain_: f64,
    pub mdl_z_score_: f64,
    pub mean_bg_bpb_: f64,
    pub n_features_in_: Option<usize>,
    fitted: bool,
}

impl EntroSketchClassifier {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        max_order: usize,
        sketch_bits: usize,
        numeric_aware: bool,
        max_bytes: usize,
        calibrate: bool,
        mdl_z_threshold: f64,
        device: Option<String>,
    ) -> OchreResult<Self> {
        let _ = ByteContextSketch::new(max_order, sketch_bits)?;
        if max_bytes == 0 {
            return Err(OchreError::InvalidParameter(
                "max_bytes must be >= 1".to_string(),
            ));
        }
        let dev = parse_device(device.as_deref())?;
        Ok(Self {
            max_order,
            sketch_bits,
            numeric_aware,
            max_bytes,
            calibrate,
            mdl_z_threshold,
            device: dev,
            device_: None,
            classes_: Vec::new(),
            priors_: Vec::new(),
            bg_sketch_: None,
            class_sketches_: Vec::new(),
            tabular_codecs_: Vec::new(),
            atom_codecs_: HashMap::new(),
            atom_key_ids_: HashMap::new(),
            calibrator_: None,
            signal_detected_: false,
            mdl_bit_gain_: 0.0,
            mdl_z_score_: 0.0,
            mean_bg_bpb_: 8.0,
            n_features_in_: None,
            fitted: false,
        })
    }

    pub fn set_device(&mut self, device: Option<&str>) -> OchreResult<()> {
        self.device = parse_device(device)?;
        self.device_ = Some(self.device.to_string());
        Ok(())
    }

    /// Fit directly on raw byte documents (`Vec<Vec<u8>>`).
    pub fn fit_bytes(&mut self, docs: &[Vec<u8>], y: &[f64]) -> OchreResult<()> {
        if docs.is_empty() {
            return Err(OchreError::EmptyData);
        }
        if docs.len() != y.len() {
            return Err(OchreError::LengthMismatch {
                features: docs.len(),
                targets: y.len(),
            });
        }
        self.n_features_in_ = None;
        self.tabular_codecs_.clear();
        let clipped: Vec<Vec<u8>> = docs
            .iter()
            .map(|d| d[..d.len().min(self.max_bytes)].to_vec())
            .collect();
        self.fit_prepared_docs(&clipped, y)
    }

    /// Fit on a 2D numeric `Matrix` using Dual-Grid Multi-Resolution Quantile Byte Coding.
    pub fn fit_tabular(&mut self, x: &Matrix, y: &[f64]) -> OchreResult<()> {
        if x.rows == 0 || x.cols == 0 {
            return Err(OchreError::EmptyData);
        }
        if x.rows != y.len() {
            return Err(OchreError::LengthMismatch {
                features: x.rows,
                targets: y.len(),
            });
        }
        self.n_features_in_ = Some(x.cols);
        self.tabular_codecs_ = if self.numeric_aware {
            (0..x.cols)
                .into_par_iter()
                .map(|j| {
                    let col: Vec<f64> = (0..x.rows).map(|i| x.data[i * x.cols + j]).collect();
                    NumericQuantileByteCodec::fit(&col, 64)
                })
                .collect()
        } else {
            Vec::new()
        };
        let docs =
            encode_tabular_matrix(x, &self.tabular_codecs_, self.numeric_aware, self.max_bytes);
        self.fit_prepared_docs(&docs, y)
    }

    /// Fit on schema-free atom records (dicts/JSON) with Dual-Grid Quantile Byte Coding.
    pub fn fit_atoms(&mut self, records: &[AtomRecord], y: &[f64]) -> OchreResult<()> {
        if records.is_empty() {
            return Err(OchreError::EmptyData);
        }
        if records.len() != y.len() {
            return Err(OchreError::LengthMismatch {
                features: records.len(),
                targets: y.len(),
            });
        }
        self.n_features_in_ = None;
        self.tabular_codecs_.clear();
        if self.numeric_aware {
            let (codecs, key_ids) = fit_atom_codecs(records);
            self.atom_codecs_ = codecs;
            self.atom_key_ids_ = key_ids;
        } else {
            self.atom_codecs_.clear();
            self.atom_key_ids_.clear();
        }
        let docs = encode_atom_records(
            records,
            &self.atom_codecs_,
            &self.atom_key_ids_,
            self.numeric_aware,
            self.max_bytes,
        );
        self.fit_prepared_docs(&docs, y)
    }

    #[allow(clippy::type_complexity)]
    fn extract_llr_features(
        &self,
        docs: &[Vec<u8>],
        y_idx_loo: Option<&[usize]>,
    ) -> OchreResult<(Matrix, Vec<Vec<f64>>, Vec<Vec<Vec<f64>>>)> {
        let bg = self.bg_sketch_.as_ref().ok_or(OchreError::NotFitted)?;
        let n = docs.len();
        let c = self.classes_.len();
        let k1 = self.max_order + 1;
        let is_loo = y_idx_loo.is_some();

        let (bpb_bg, _) = bg.score_docs_bpb(docs, is_loo, false, 16);
        let mut bpb_cls = vec![vec![vec![8.0; k1]; c]; n];

        for (cls, sketch_c) in self.class_sketches_.iter().enumerate().take(c) {
            if let Some(y_idx) = y_idx_loo {
                let scored: Vec<Vec<f64>> = docs
                    .par_iter()
                    .enumerate()
                    .map(|(i, doc)| sketch_c.score_one_doc(doc, y_idx[i] == cls, false, 16).0)
                    .collect();
                for (i, row) in scored.into_iter().enumerate() {
                    bpb_cls[i][cls] = row;
                }
            } else {
                let (scored, _) = sketch_c.score_docs_bpb(docs, false, false, 16);
                for (i, row) in scored.into_iter().enumerate() {
                    bpb_cls[i][cls] = row;
                }
            }
        }

        let mut llr_flat = Vec::with_capacity(n * c * k1);
        for (bg_row, cls_rows) in bpb_bg.iter().zip(bpb_cls.iter()) {
            for cls_bpb in cls_rows.iter() {
                for (&bg_k, &c_k) in bg_row.iter().zip(cls_bpb.iter()) {
                    llr_flat.push(bg_k - c_k);
                }
            }
        }
        let llr_mat = Matrix::from_vec(n, c * k1, llr_flat)?;
        Ok((llr_mat, bpb_bg, bpb_cls))
    }

    fn fit_prepared_docs(&mut self, docs: &[Vec<u8>], y: &[f64]) -> OchreResult<()> {
        let classes = extract_sorted_classes(y);
        if classes.len() < 2 {
            return Err(OchreError::InsufficientClasses(classes.len()));
        }
        let y_idx = map_labels_to_indices(y, &classes)?;
        let n = docs.len();
        let c = classes.len();
        self.device_ = Some(self.device.to_string());

        let mut priors = vec![0.0f64; c];
        for &yi in &y_idx {
            priors[yi] += 1.0;
        }
        for p in &mut priors {
            *p /= n as f64;
        }

        let mut bg_sketch = ByteContextSketch::new(self.max_order, self.sketch_bits)?;
        bg_sketch.update(docs);

        let mut class_sketches = Vec::with_capacity(c);
        for cls in 0..c {
            let mut sk = ByteContextSketch::new(self.max_order, self.sketch_bits)?;
            let docs_c: Vec<Vec<u8>> = docs
                .iter()
                .enumerate()
                .filter(|(i, _)| y_idx[*i] == cls)
                .map(|(_, d)| d.clone())
                .collect();
            sk.update(&docs_c);
            class_sketches.push(sk);
        }

        self.classes_ = classes;
        self.priors_ = priors;
        self.bg_sketch_ = Some(bg_sketch);
        self.class_sketches_ = class_sketches;

        // Subsample up to 4000 docs for fast LOO MDL guard & calibration
        let (cal_docs, cal_y_idx): (Vec<Vec<u8>>, Vec<usize>) = if n > 4000 {
            let mut rng = SplitMix64::new(42);
            let mut all: Vec<usize> = (0..n).collect();
            for i in 0..4000 {
                let j = i + (rng.next_u64() as usize % (n - i));
                all.swap(i, j);
            }
            all.truncate(4000);
            (
                all.iter().map(|&i| docs[i].clone()).collect(),
                all.iter().map(|&i| y_idx[i]).collect(),
            )
        } else {
            (docs.to_vec(), y_idx)
        };

        let (x_llr, bpb_bg, bpb_cls) = self.extract_llr_features(&cal_docs, Some(&cal_y_idx))?;

        // Unbiased class-vs-other LOO Shannon MDL bit-gain!
        let n_cal = cal_y_idx.len();
        let k1 = self.max_order + 1;
        let denom_other = (c - 1).max(1) as f64;
        let mut max_mean = f64::NEG_INFINITY;
        let mut max_z = f64::NEG_INFINITY;

        for k in 0..k1 {
            let mut sum = 0.0f64;
            let mut sum_sq = 0.0f64;
            for (cls_rows, &yi) in bpb_cls.iter().zip(cal_y_idx.iter()) {
                let true_bpb = cls_rows[yi][k];
                let sum_all: f64 = cls_rows.iter().map(|row| row[k]).sum();
                let other_mean = (sum_all - true_bpb) / denom_other;
                let gain = other_mean - true_bpb;
                sum += gain;
                sum_sq += gain * gain;
            }
            let mean = sum / (n_cal as f64);
            let var = (sum_sq / (n_cal as f64) - mean * mean).max(0.0);
            let se = (var / (n_cal as f64)).sqrt() + 1e-12;
            let z = mean / se;
            if mean > max_mean {
                max_mean = mean;
            }
            if z > max_z {
                max_z = z;
            }
        }

        self.mdl_bit_gain_ = max_mean;
        self.mdl_z_score_ = max_z;
        self.mean_bg_bpb_ =
            bpb_bg.iter().map(|row| row[k1 - 1]).sum::<f64>() / (n_cal.max(1) as f64);
        self.signal_detected_ =
            self.mdl_bit_gain_ > 1e-4 && self.mdl_z_score_ > self.mdl_z_threshold;

        self.calibrator_ = None;
        if self.calibrate && self.signal_detected_ {
            let cal_y_f64: Vec<f64> = cal_y_idx.iter().map(|&idx| idx as f64).collect();
            let mut lr =
                LogisticRegression::new(1.0, true, 500, 1e-4, None, None, Some("cpu".to_string()))?;
            lr.fit_weighted(&x_llr, &cal_y_f64, None)?;
            self.calibrator_ = Some(lr);
        }

        self.fitted = true;
        Ok(())
    }

    /// True `O(bytes)` online streaming update on raw byte documents.
    pub fn partial_fit_bytes(&mut self, docs: &[Vec<u8>], y: &[f64]) -> OchreResult<()> {
        if !self.fitted {
            return self.fit_bytes(docs, y);
        }
        if docs.len() != y.len() {
            return Err(OchreError::LengthMismatch {
                features: docs.len(),
                targets: y.len(),
            });
        }
        let clipped: Vec<Vec<u8>> = docs
            .iter()
            .map(|d| d[..d.len().min(self.max_bytes)].to_vec())
            .collect();
        self.partial_fit_prepared(&clipped, y)
    }

    /// True `O(bytes)` online streaming update on tabular numeric data.
    pub fn partial_fit_tabular(&mut self, x: &Matrix, y: &[f64]) -> OchreResult<()> {
        if !self.fitted {
            return self.fit_tabular(x, y);
        }
        let docs =
            encode_tabular_matrix(x, &self.tabular_codecs_, self.numeric_aware, self.max_bytes);
        self.partial_fit_prepared(&docs, y)
    }

    /// True `O(bytes)` online streaming update on schema-free atom records.
    pub fn partial_fit_atoms(&mut self, records: &[AtomRecord], y: &[f64]) -> OchreResult<()> {
        if !self.fitted {
            return self.fit_atoms(records, y);
        }
        let docs = encode_atom_records(
            records,
            &self.atom_codecs_,
            &self.atom_key_ids_,
            self.numeric_aware,
            self.max_bytes,
        );
        self.partial_fit_prepared(&docs, y)
    }

    fn partial_fit_prepared(&mut self, docs: &[Vec<u8>], y: &[f64]) -> OchreResult<()> {
        let y_idx = map_labels_to_indices(y, &self.classes_)?;
        if let Some(ref mut bg) = self.bg_sketch_ {
            bg.update(docs);
        }
        for cls in 0..self.classes_.len() {
            let docs_c: Vec<Vec<u8>> = docs
                .iter()
                .enumerate()
                .filter(|(i, _)| y_idx[*i] == cls)
                .map(|(_, d)| d.clone())
                .collect();
            if !docs_c.is_empty() {
                self.class_sketches_[cls].update(&docs_c);
            }
        }
        Ok(())
    }

    /// Predict class probabilities `(N, C)` on raw byte documents.
    pub fn predict_proba_bytes(&self, docs: &[Vec<u8>]) -> OchreResult<Matrix> {
        if !self.fitted {
            return Err(OchreError::NotFitted);
        }
        let clipped: Vec<Vec<u8>> = docs
            .iter()
            .map(|d| d[..d.len().min(self.max_bytes)].to_vec())
            .collect();
        self.predict_proba_prepared(&clipped)
    }

    /// Predict class probabilities `(N, C)` on tabular numeric `Matrix`.
    pub fn predict_proba_tabular(&self, x: &Matrix) -> OchreResult<Matrix> {
        if !self.fitted {
            return Err(OchreError::NotFitted);
        }
        if let Some(expected) = self.n_features_in_
            && x.cols != expected
        {
            return Err(OchreError::FeatureCountMismatch {
                features: x.cols,
                expected,
            });
        }
        let docs =
            encode_tabular_matrix(x, &self.tabular_codecs_, self.numeric_aware, self.max_bytes);
        self.predict_proba_prepared(&docs)
    }

    /// Predict class probabilities `(N, C)` on schema-free atom records.
    pub fn predict_proba_atoms(&self, records: &[AtomRecord]) -> OchreResult<Matrix> {
        if !self.fitted {
            return Err(OchreError::NotFitted);
        }
        let docs = encode_atom_records(
            records,
            &self.atom_codecs_,
            &self.atom_key_ids_,
            self.numeric_aware,
            self.max_bytes,
        );
        self.predict_proba_prepared(&docs)
    }

    fn predict_proba_prepared(&self, docs: &[Vec<u8>]) -> OchreResult<Matrix> {
        let n = docs.len();
        let c = self.classes_.len();
        if n == 0 {
            return Matrix::from_vec(0, c, Vec::new());
        }
        if !self.signal_detected_ {
            let mut out = vec![0.0f64; n * c];
            for i in 0..n {
                out[i * c..(i + 1) * c].copy_from_slice(&self.priors_);
            }
            return Matrix::from_vec(n, c, out);
        }

        let (x_llr, _, bpb_cls) = self.extract_llr_features(docs, None)?;
        if let Some(ref cal) = self.calibrator_ {
            return cal.predict_proba(&x_llr);
        }

        // Uncalibrated MDL softmax over highest-order bits
        let k_last = self.max_order;
        let mut out = vec![0.0f64; n * c];
        for i in 0..n {
            let mut max_s = f64::NEG_INFINITY;
            let mut scores = vec![0.0f64; c];
            for cls in 0..c {
                let s = -bpb_cls[i][cls][k_last] + self.priors_[cls].clamp(1e-9, 1.0).log2();
                scores[cls] = s;
                if s > max_s {
                    max_s = s;
                }
            }
            let mut sum = 0.0f64;
            for cls in 0..c {
                let e = ((scores[cls] - max_s) * 2.0).clamp(-40.0, 40.0).exp();
                out[i * c + cls] = e;
                sum += e;
            }
            let inv = 1.0 / sum.max(1e-30);
            for cls in 0..c {
                out[i * c + cls] *= inv;
            }
        }
        Matrix::from_vec(n, c, out)
    }

    pub fn predict_bytes(&self, docs: &[Vec<u8>]) -> OchreResult<Vec<f64>> {
        let proba = self.predict_proba_bytes(docs)?;
        Ok(self.argmax_classes(&proba))
    }

    pub fn predict_tabular(&self, x: &Matrix) -> OchreResult<Vec<f64>> {
        let proba = self.predict_proba_tabular(x)?;
        Ok(self.argmax_classes(&proba))
    }

    pub fn predict_atoms(&self, records: &[AtomRecord]) -> OchreResult<Vec<f64>> {
        let proba = self.predict_proba_atoms(records)?;
        Ok(self.argmax_classes(&proba))
    }

    fn argmax_classes(&self, proba: &Matrix) -> Vec<f64> {
        let c = self.classes_.len();
        let mut out = Vec::with_capacity(proba.rows);
        for i in 0..proba.rows {
            let row = &proba.data[i * c..(i + 1) * c];
            let mut best_j = 0usize;
            let mut best_p = f64::NEG_INFINITY;
            for (j, &p) in row.iter().enumerate() {
                if p > best_p {
                    best_p = p;
                    best_j = j;
                }
            }
            out.push(self.classes_[best_j]);
        }
        out
    }

    /// Unsupervised global + localized surprise-window anomaly score on raw bytes.
    pub fn anomaly_score_bytes(
        &self,
        docs: &[Vec<u8>],
        window_size: usize,
    ) -> OchreResult<Vec<f64>> {
        let bg = self.bg_sketch_.as_ref().ok_or(OchreError::NotFitted)?;
        let clipped: Vec<Vec<u8>> = docs
            .iter()
            .map(|d| d[..d.len().min(self.max_bytes)].to_vec())
            .collect();
        let (_, scores) = bg.score_docs_bpb(&clipped, false, true, window_size);
        Ok(scores)
    }

    /// Unsupervised global + localized surprise-window anomaly score on tabular `Matrix`.
    pub fn anomaly_score_tabular(&self, x: &Matrix, window_size: usize) -> OchreResult<Vec<f64>> {
        let bg = self.bg_sketch_.as_ref().ok_or(OchreError::NotFitted)?;
        let docs =
            encode_tabular_matrix(x, &self.tabular_codecs_, self.numeric_aware, self.max_bytes);
        let (_, scores) = bg.score_docs_bpb(&docs, false, true, window_size);
        Ok(scores)
    }

    /// Unsupervised global + localized surprise-window anomaly score on atom records.
    pub fn anomaly_score_atoms(
        &self,
        records: &[AtomRecord],
        window_size: usize,
    ) -> OchreResult<Vec<f64>> {
        let bg = self.bg_sketch_.as_ref().ok_or(OchreError::NotFitted)?;
        let docs = encode_atom_records(
            records,
            &self.atom_codecs_,
            &self.atom_key_ids_,
            self.numeric_aware,
            self.max_bytes,
        );
        let (_, scores) = bg.score_docs_bpb(&docs, false, true, window_size);
        Ok(scores)
    }

    /// Serialize fitted `EntroSketchClassifier` to `.dit` bytes (`TAG_ENTROSKETCH_CLASSIFIER = 132`).
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut buf = write_header(TAG_ENTROSKETCH_CLASSIFIER);
        write_usize(&mut buf, self.max_order);
        write_usize(&mut buf, self.sketch_bits);
        write_bool(&mut buf, self.numeric_aware);
        write_usize(&mut buf, self.max_bytes);
        write_bool(&mut buf, self.calibrate);
        write_f64(&mut buf, self.mdl_z_threshold);
        write_opt_str(&mut buf, &self.device_);
        write_bool(&mut buf, self.fitted);
        write_bool(&mut buf, self.signal_detected_);
        write_f64(&mut buf, self.mdl_bit_gain_);
        write_f64(&mut buf, self.mdl_z_score_);
        write_f64(&mut buf, self.mean_bg_bpb_);
        crate::dit_io::write_opt_usize(&mut buf, self.n_features_in_);
        write_f64_vec(&mut buf, &self.classes_);
        write_f64_vec(&mut buf, &self.priors_);
        write_usize(&mut buf, self.tabular_codecs_.len());
        for codec in &self.tabular_codecs_ {
            codec.write_to(&mut buf);
        }
        write_atom_codecs(&mut buf, &self.atom_codecs_, &self.atom_key_ids_);
        match &self.bg_sketch_ {
            Some(bg) => {
                write_bool(&mut buf, true);
                bg.write_to(&mut buf);
            }
            None => write_bool(&mut buf, false),
        }
        write_usize(&mut buf, self.class_sketches_.len());
        for sk in &self.class_sketches_ {
            sk.write_to(&mut buf);
        }
        match &self.calibrator_ {
            Some(lr) => {
                write_bool(&mut buf, true);
                write_bytes(&mut buf, &lr.to_bytes());
            }
            None => write_bool(&mut buf, false),
        }
        buf
    }

    /// Deserialize `EntroSketchClassifier` from `.dit` bytes.
    pub fn from_bytes(bytes: &[u8], device: Option<&str>) -> OchreResult<Self> {
        let mut reader = ByteReader::new(bytes);
        check_magic_and_tag(&mut reader, TAG_ENTROSKETCH_CLASSIFIER)?;
        let max_order = reader.read_usize()?;
        let sketch_bits = reader.read_usize()?;
        let numeric_aware = reader.read_bool()?;
        let max_bytes = reader.read_usize()?;
        let calibrate = reader.read_bool()?;
        let mdl_z_threshold = reader.read_f64()?;
        let saved_dev = reader.read_opt_str()?;
        let fitted = reader.read_bool()?;
        let signal_detected_ = reader.read_bool()?;
        let mdl_bit_gain_ = reader.read_f64()?;
        let mdl_z_score_ = reader.read_f64()?;
        let mean_bg_bpb_ = reader.read_f64()?;
        let n_features_in_ = reader.read_opt_usize()?;
        let classes_ = reader.read_f64_vec()?;
        let priors_ = reader.read_f64_vec()?;
        let n_codecs = reader.read_usize()?;
        let mut tabular_codecs_ = Vec::with_capacity(n_codecs);
        for _ in 0..n_codecs {
            tabular_codecs_.push(NumericQuantileByteCodec::read_from(&mut reader)?);
        }
        let (atom_codecs_, atom_key_ids_) = read_atom_codecs(&mut reader)?;
        let bg_sketch_ = if reader.read_bool()? {
            Some(ByteContextSketch::read_from(&mut reader)?)
        } else {
            None
        };
        let n_sk = reader.read_usize()?;
        let mut class_sketches_ = Vec::with_capacity(n_sk);
        for _ in 0..n_sk {
            class_sketches_.push(ByteContextSketch::read_from(&mut reader)?);
        }
        let calibrator_ = if reader.read_bool()? {
            let lr_bytes = reader.read_bytes()?;
            Some(LogisticRegression::from_bytes(&lr_bytes, Some("cpu"))?)
        } else {
            None
        };
        let (dev, device_) = resolve_loaded_device(saved_dev, fitted, device)?;
        Ok(Self {
            max_order,
            sketch_bits,
            numeric_aware,
            max_bytes,
            calibrate,
            mdl_z_threshold,
            device_,
            device: dev,
            classes_,
            priors_,
            bg_sketch_,
            class_sketches_,
            tabular_codecs_,
            atom_codecs_,
            atom_key_ids_,
            calibrator_,
            signal_detected_,
            mdl_bit_gain_,
            mdl_z_score_,
            mean_bg_bpb_,
            n_features_in_,
            fitted,
        })
    }
}

// ============================================================================
// EntroSketchAnomalyDetector (Unsupervised Global + Local Surprise Window)
// ============================================================================

/// Experimental Unsupervised `O(N)` Byte/Entropy Anomaly Detector (v1.0.1a5 only) (＾▽＾).
#[derive(Debug, Clone)]
pub struct EntroSketchAnomalyDetector {
    pub max_order: usize,
    pub sketch_bits: usize,
    pub numeric_aware: bool,
    pub max_bytes: usize,
    pub window_size: usize,
    sketch_: Option<ByteContextSketch>,
    tabular_codecs_: Vec<NumericQuantileByteCodec>,
    atom_codecs_: HashMap<String, NumericQuantileByteCodec>,
    atom_key_ids_: HashMap<String, usize>,
    pub normal_mean_bpb_: f64,
    pub normal_std_bpb_: f64,
    pub n_features_in_: Option<usize>,
    fitted: bool,
}

impl EntroSketchAnomalyDetector {
    pub fn new(
        max_order: usize,
        sketch_bits: usize,
        numeric_aware: bool,
        max_bytes: usize,
        window_size: usize,
    ) -> OchreResult<Self> {
        let _ = ByteContextSketch::new(max_order, sketch_bits)?;
        if max_bytes == 0 {
            return Err(OchreError::InvalidParameter(
                "max_bytes must be >= 1".to_string(),
            ));
        }
        Ok(Self {
            max_order,
            sketch_bits,
            numeric_aware,
            max_bytes,
            window_size: window_size.max(4),
            sketch_: None,
            tabular_codecs_: Vec::new(),
            atom_codecs_: HashMap::new(),
            atom_key_ids_: HashMap::new(),
            normal_mean_bpb_: 8.0,
            normal_std_bpb_: 1.0,
            n_features_in_: None,
            fitted: false,
        })
    }

    pub fn fit_bytes(&mut self, docs: &[Vec<u8>]) -> OchreResult<()> {
        if docs.is_empty() {
            return Err(OchreError::EmptyData);
        }
        self.n_features_in_ = None;
        self.tabular_codecs_.clear();
        let clipped: Vec<Vec<u8>> = docs
            .iter()
            .map(|d| d[..d.len().min(self.max_bytes)].to_vec())
            .collect();
        self.fit_prepared(&clipped)
    }

    pub fn fit_tabular(&mut self, x: &Matrix) -> OchreResult<()> {
        if x.rows == 0 || x.cols == 0 {
            return Err(OchreError::EmptyData);
        }
        self.n_features_in_ = Some(x.cols);
        self.tabular_codecs_ = if self.numeric_aware {
            (0..x.cols)
                .into_par_iter()
                .map(|j| {
                    let col: Vec<f64> = (0..x.rows).map(|i| x.data[i * x.cols + j]).collect();
                    NumericQuantileByteCodec::fit(&col, 64)
                })
                .collect()
        } else {
            Vec::new()
        };
        let docs =
            encode_tabular_matrix(x, &self.tabular_codecs_, self.numeric_aware, self.max_bytes);
        self.fit_prepared(&docs)
    }

    pub fn fit_atoms(&mut self, records: &[AtomRecord]) -> OchreResult<()> {
        if records.is_empty() {
            return Err(OchreError::EmptyData);
        }
        self.n_features_in_ = None;
        self.tabular_codecs_.clear();
        if self.numeric_aware {
            let (codecs, key_ids) = fit_atom_codecs(records);
            self.atom_codecs_ = codecs;
            self.atom_key_ids_ = key_ids;
        } else {
            self.atom_codecs_.clear();
            self.atom_key_ids_.clear();
        }
        let docs = encode_atom_records(
            records,
            &self.atom_codecs_,
            &self.atom_key_ids_,
            self.numeric_aware,
            self.max_bytes,
        );
        self.fit_prepared(&docs)
    }

    fn fit_prepared(&mut self, docs: &[Vec<u8>]) -> OchreResult<()> {
        let mut sk = ByteContextSketch::new(self.max_order, self.sketch_bits)?;
        sk.update(docs);
        let sub_n = docs.len().min(2000);
        let (_, scores_loo) = sk.score_docs_bpb(&docs[..sub_n], true, true, self.window_size);
        let mean = scores_loo.iter().sum::<f64>() / (sub_n.max(1) as f64);
        let var =
            scores_loo.iter().map(|&s| (s - mean).powi(2)).sum::<f64>() / (sub_n.max(1) as f64);
        self.normal_mean_bpb_ = mean;
        self.normal_std_bpb_ = var.sqrt() + 1e-6;
        self.sketch_ = Some(sk);
        self.fitted = true;
        Ok(())
    }

    /// Higher score = MORE anomalous (higher combined global + local surprise Bits-Per-Byte).
    pub fn score_samples_bytes(&self, docs: &[Vec<u8>]) -> OchreResult<Vec<f64>> {
        let sk = self.sketch_.as_ref().ok_or(OchreError::NotFitted)?;
        let clipped: Vec<Vec<u8>> = docs
            .iter()
            .map(|d| d[..d.len().min(self.max_bytes)].to_vec())
            .collect();
        let (_, scores) = sk.score_docs_bpb(&clipped, false, true, self.window_size);
        Ok(scores)
    }

    pub fn score_samples_tabular(&self, x: &Matrix) -> OchreResult<Vec<f64>> {
        let sk = self.sketch_.as_ref().ok_or(OchreError::NotFitted)?;
        if let Some(expected) = self.n_features_in_
            && x.cols != expected
        {
            return Err(OchreError::FeatureCountMismatch {
                features: x.cols,
                expected,
            });
        }
        let docs =
            encode_tabular_matrix(x, &self.tabular_codecs_, self.numeric_aware, self.max_bytes);
        let (_, scores) = sk.score_docs_bpb(&docs, false, true, self.window_size);
        Ok(scores)
    }

    pub fn score_samples_atoms(&self, records: &[AtomRecord]) -> OchreResult<Vec<f64>> {
        let sk = self.sketch_.as_ref().ok_or(OchreError::NotFitted)?;
        let docs = encode_atom_records(
            records,
            &self.atom_codecs_,
            &self.atom_key_ids_,
            self.numeric_aware,
            self.max_bytes,
        );
        let (_, scores) = sk.score_docs_bpb(&docs, false, true, self.window_size);
        Ok(scores)
    }

    /// Serialize fitted `EntroSketchAnomalyDetector` to `.dit` bytes (`TAG_ENTROSKETCH_ANOMALY = 133`).
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut buf = write_header(TAG_ENTROSKETCH_ANOMALY);
        write_usize(&mut buf, self.max_order);
        write_usize(&mut buf, self.sketch_bits);
        write_bool(&mut buf, self.numeric_aware);
        write_usize(&mut buf, self.max_bytes);
        write_usize(&mut buf, self.window_size);
        write_bool(&mut buf, self.fitted);
        write_f64(&mut buf, self.normal_mean_bpb_);
        write_f64(&mut buf, self.normal_std_bpb_);
        crate::dit_io::write_opt_usize(&mut buf, self.n_features_in_);
        write_usize(&mut buf, self.tabular_codecs_.len());
        for codec in &self.tabular_codecs_ {
            codec.write_to(&mut buf);
        }
        write_atom_codecs(&mut buf, &self.atom_codecs_, &self.atom_key_ids_);
        match &self.sketch_ {
            Some(sk) => {
                write_bool(&mut buf, true);
                sk.write_to(&mut buf);
            }
            None => write_bool(&mut buf, false),
        }
        buf
    }

    /// Deserialize `EntroSketchAnomalyDetector` from `.dit` bytes.
    pub fn from_bytes(bytes: &[u8]) -> OchreResult<Self> {
        let mut reader = ByteReader::new(bytes);
        check_magic_and_tag(&mut reader, TAG_ENTROSKETCH_ANOMALY)?;
        let max_order = reader.read_usize()?;
        let sketch_bits = reader.read_usize()?;
        let numeric_aware = reader.read_bool()?;
        let max_bytes = reader.read_usize()?;
        let window_size = reader.read_usize()?;
        let fitted = reader.read_bool()?;
        let normal_mean_bpb_ = reader.read_f64()?;
        let normal_std_bpb_ = reader.read_f64()?;
        let n_features_in_ = reader.read_opt_usize()?;
        let n_codecs = reader.read_usize()?;
        let mut tabular_codecs_ = Vec::with_capacity(n_codecs);
        for _ in 0..n_codecs {
            tabular_codecs_.push(NumericQuantileByteCodec::read_from(&mut reader)?);
        }
        let (atom_codecs_, atom_key_ids_) = read_atom_codecs(&mut reader)?;
        let sketch_ = if reader.read_bool()? {
            Some(ByteContextSketch::read_from(&mut reader)?)
        } else {
            None
        };
        Ok(Self {
            max_order,
            sketch_bits,
            numeric_aware,
            max_bytes,
            window_size,
            sketch_,
            tabular_codecs_,
            atom_codecs_,
            atom_key_ids_,
            normal_mean_bpb_,
            normal_std_bpb_,
            n_features_in_,
            fitted,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_entrosketch_raw_binary_protocol_and_dit_roundtrip() {
        let mut rng = SplitMix64::new(42);
        let mut docs = Vec::new();
        let mut y = Vec::new();
        for i in 0..240 {
            let cls = i % 2;
            let mut pkt = Vec::with_capacity(64);
            if cls == 0 {
                pkt.extend_from_slice(b"\xAA\x55PROTO_A\x00");
            } else {
                pkt.extend_from_slice(b"\xDE\xADPROTO_B\xFF");
            }
            for _ in 0..48 {
                let b = if cls == 0 {
                    b'a' + (rng.next_u64() % 6) as u8
                } else {
                    b'm' + (rng.next_u64() % 6) as u8
                };
                pkt.push(b);
            }
            docs.push(pkt);
            y.push(cls as f64);
        }

        let mut clf = EntroSketchClassifier::new(4, 14, true, 1024, true, 2.5, None).unwrap();
        clf.fit_bytes(&docs[..180], &y[..180]).unwrap();
        assert!(clf.signal_detected_);
        assert!(clf.mdl_z_score_ > 2.5);

        let preds = clf.predict_bytes(&docs[180..]).unwrap();
        let acc = preds
            .iter()
            .zip(y[180..].iter())
            .filter(|(a, b)| (*a - *b).abs() < 1e-9)
            .count() as f64
            / 60.0;
        assert!(acc > 0.98, "Binary protocol accuracy too low: {acc}");

        // .dit binary roundtrip
        let raw = clf.to_bytes();
        let loaded = EntroSketchClassifier::from_bytes(&raw, None).unwrap();
        assert_eq!(preds, loaded.predict_bytes(&docs[180..]).unwrap());
    }

    #[test]
    fn test_entrosketch_pure_noise_mdl_guard() {
        let mut rng = SplitMix64::new(99);
        let mut docs = Vec::new();
        let mut y = Vec::new();
        for i in 0..200 {
            let mut pkt = Vec::with_capacity(48);
            for _ in 0..48 {
                pkt.push((rng.next_u64() & 0xFF) as u8);
            }
            docs.push(pkt);
            y.push((i % 2) as f64);
        }
        let mut clf = EntroSketchClassifier::new(4, 14, true, 1024, true, 2.5, None).unwrap();
        clf.fit_bytes(&docs, &y).unwrap();
        assert!(
            !clf.signal_detected_,
            "Pure random bytes falsely triggered MDL guard! z={}",
            clf.mdl_z_score_
        );
    }

    #[test]
    fn test_entrosketch_localized_anomaly_detector_and_dit() {
        let mut normal = Vec::new();
        for i in 0..120 {
            normal.push(
                format!(
                    "2026-12-24 INFO service=auth status=200 latency=12ms user=u{:03}",
                    i % 20
                )
                .into_bytes(),
            );
        }
        let mut det = EntroSketchAnomalyDetector::new(4, 14, true, 1024, 16).unwrap();
        det.fit_bytes(&normal).unwrap();

        let test_docs = vec![
            b"2026-12-24 INFO service=auth status=200 latency=12ms user=u005".to_vec(),
            b"2026-12-24 INFO service=auth status=200 \xFF\xFE\x00DROP TABLE;;\xDE\xAD user=u005"
                .to_vec(),
        ];
        let scores = det.score_samples_bytes(&test_docs).unwrap();
        assert!(
            scores[1] > scores[0] + 1.0,
            "Anomalous injection should have much higher surprise BPB: {:?}",
            scores
        );

        let raw = det.to_bytes();
        let loaded = EntroSketchAnomalyDetector::from_bytes(&raw).unwrap();
        assert_eq!(scores, loaded.score_samples_bytes(&test_docs).unwrap());
    }
}
