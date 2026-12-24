// OchreML ResoHD v3.2 Core Engine (＾▽＾)
// Shared hypervector encoders, exact LOO-HIR probing (1st/2nd/3rd order), FWHT nonlinear mixing,
// multi-order gated stage holograms, spectral ridge preparation, and .dit stage serialization.

use crate::backend::Backend;
use crate::dit_io::{
    ByteReader, write_bool, write_f32_vec, write_f64, write_matrix, write_str_vec, write_usize,
};
use crate::error::{OchreError, OchreResult};
use crate::experimental::{
    AtomRecord, AtomValue, QuantileNormal1D, SplitMix64, read_str_f64_map, stable_hash64,
    write_str_f64_map,
};
use crate::matrix::Matrix;
use crate::primitives::cpu_small_sym_eig_svd;
use rayon::prelude::*;
use std::collections::{HashMap, HashSet};
use std::f64::consts::TAU;

/// Hybrid numeric encoder parameters (soft-linear + monotonic tanh + 4-scale RFF).
#[derive(Debug, Clone)]
pub(crate) struct NumParams {
    pub slopes: Vec<f32>,
    pub shifts: Vec<f32>,
    pub d_lin: usize,
    pub d_mono_end: usize,
}

/// Parsed dataset representation (either dense tabular quantile-normal columns or schema-free atoms).
pub(crate) enum ParsedDataset {
    Tabular {
        /// Row-major `(N, P)` quantile-normal transformed matrix.
        xq: Vec<f32>,
        n_rows: usize,
        n_cols: usize,
    },
    Unstructured(Vec<AtomRecord>),
}

impl ParsedDataset {
    pub fn n_rows(&self) -> usize {
        match self {
            ParsedDataset::Tabular { n_rows, .. } => *n_rows,
            ParsedDataset::Unstructured(recs) => recs.len(),
        }
    }
}

/// Fitted preprocessing statistics shared across `ResoHDClassifier` and `ResoHDRegressor`.
#[derive(Debug, Clone, Default)]
pub(crate) struct ResoHDPreproc {
    pub is_tabular: bool,
    pub tabular_keys: Vec<String>,
    pub tab_qnorm: Vec<QuantileNormal1D>,
    pub num_qnorm: HashMap<String, QuantileNormal1D>,
    pub key_idf: HashMap<String, f64>,
    pub key_df: HashMap<String, usize>,
}

impl ResoHDPreproc {
    pub fn fit_transform_tabular(&mut self, x: &Matrix) -> ParsedDataset {
        let n = x.rows;
        let p = x.cols;
        self.is_tabular = true;
        self.tabular_keys = (0..p).map(|j| format!("f{j}")).collect();
        self.tab_qnorm = (0..p)
            .into_par_iter()
            .map(|j| {
                let col: Vec<f64> = (0..n).map(|i| x.data[i * p + j]).collect();
                QuantileNormal1D::fit(&col, 64)
            })
            .collect();
        self.transform_tabular(x)
    }

    pub fn transform_tabular(&self, x: &Matrix) -> ParsedDataset {
        let n = x.rows;
        let p = x.cols;
        let mut xq = vec![0.0f32; n * p];
        xq.par_chunks_mut(p).enumerate().for_each(|(i, row_out)| {
            let row_in = &x.data[i * p..(i + 1) * p];
            for j in 0..p {
                if let Some(qn) = self.tab_qnorm.get(j) {
                    row_out[j] = qn.transform_scalar(row_in[j]) as f32;
                }
            }
        });
        ParsedDataset::Tabular {
            xq,
            n_rows: n,
            n_cols: p,
        }
    }

    pub fn fit_transform_atoms(&mut self, records: &[AtomRecord]) -> ParsedDataset {
        self.is_tabular = false;
        let n = records.len();
        let mut num_vals: HashMap<String, Vec<f64>> = HashMap::new();
        let mut doc_freq: HashMap<String, usize> = HashMap::new();
        let mut seen = HashSet::new();

        for atoms in records {
            seen.clear();
            for (k, v) in atoms {
                if let AtomValue::Num(fv) = v
                    && fv.is_finite()
                {
                    num_vals.entry(k.clone()).or_default().push(*fv);
                }
                if seen.insert(k.as_str()) {
                    *doc_freq.entry(k.clone()).or_insert(0) += 1;
                }
            }
        }

        self.num_qnorm = num_vals
            .into_par_iter()
            .map(|(k, vals)| (k, QuantileNormal1D::fit(&vals, 64)))
            .collect();
        self.key_idf = doc_freq
            .iter()
            .map(|(k, &df)| {
                let idf = (((n as f64) + 1.0) / ((df as f64) + 1.0)).ln() + 0.5;
                (k.clone(), idf)
            })
            .collect();
        self.key_df = doc_freq;
        self.transform_atoms(records)
    }

    pub fn transform_atoms(&self, records: &[AtomRecord]) -> ParsedDataset {
        let transformed: Vec<AtomRecord> = records
            .par_iter()
            .map(|atoms| {
                let mut out = Vec::with_capacity(atoms.len());
                for (k, v) in atoms {
                    match v {
                        AtomValue::Num(fv) => {
                            let z = self
                                .num_qnorm
                                .get(k)
                                .map(|qn| qn.transform_scalar(*fv))
                                .unwrap_or(0.0);
                            out.push((k.clone(), AtomValue::Num(z)));
                        }
                        AtomValue::Sym(s) => out.push((k.clone(), AtomValue::Sym(s.clone()))),
                    }
                }
                out
            })
            .collect();
        ParsedDataset::Unstructured(transformed)
    }

    pub fn write_to(&self, buf: &mut Vec<u8>) {
        write_bool(buf, self.is_tabular);
        write_str_vec(buf, &self.tabular_keys);
        write_usize(buf, self.tab_qnorm.len());
        for qn in &self.tab_qnorm {
            qn.write_to(buf);
        }
        let mut qn_pairs: Vec<(&String, &QuantileNormal1D)> = self.num_qnorm.iter().collect();
        qn_pairs.sort_by(|a, b| a.0.cmp(b.0));
        write_usize(buf, qn_pairs.len());
        for (k, qn) in qn_pairs {
            crate::dit_io::write_str(buf, k);
            qn.write_to(buf);
        }
        write_str_f64_map(buf, &self.key_idf);
        let mut df_pairs: Vec<(&String, &usize)> = self.key_df.iter().collect();
        df_pairs.sort_by(|a, b| a.0.cmp(b.0));
        write_usize(buf, df_pairs.len());
        for (k, &df) in df_pairs {
            crate::dit_io::write_str(buf, k);
            write_usize(buf, df);
        }
    }

    pub fn read_from(reader: &mut ByteReader<'_>) -> OchreResult<Self> {
        let is_tabular = reader.read_bool()?;
        let tabular_keys = reader.read_str_vec()?;
        let tab_len = reader.read_usize()?;
        let mut tab_qnorm = Vec::with_capacity(tab_len);
        for _ in 0..tab_len {
            tab_qnorm.push(QuantileNormal1D::read_from(reader)?);
        }
        let nq_len = reader.read_usize()?;
        let mut num_qnorm = HashMap::with_capacity(nq_len);
        for _ in 0..nq_len {
            let k = reader.read_str()?;
            let qn = QuantileNormal1D::read_from(reader)?;
            num_qnorm.insert(k, qn);
        }
        let key_idf = read_str_f64_map(reader)?;
        let df_len = reader.read_usize()?;
        let mut key_df = HashMap::with_capacity(df_len);
        for _ in 0..df_len {
            let k = reader.read_str()?;
            let df = reader.read_usize()?;
            key_df.insert(k, df);
        }
        Ok(Self {
            is_tabular,
            tabular_keys,
            tab_qnorm,
            num_qnorm,
            key_idf,
            key_df,
        })
    }
}

/// Fitted ResoHD boosting stage (compact & fully `.dit`-serializable, including `HtH`/`Htr` for online `partial_fit`).
#[derive(Debug, Clone)]
pub(crate) struct ResoHDStage {
    pub seed_offset: u64,
    pub w1: HashMap<String, f64>,
    pub w2: HashMap<String, f64>,
    pub w3: HashMap<String, f64>,
    pub skip_keys: Vec<String>,
    pub mix_s1: Vec<f32>,
    pub mix_s2: Vec<f32>,
    pub mix_phase: Vec<f32>,
    pub mix_gamma: f32,
    pub u1_mean: Vec<f32>,
    pub u2_mean: Vec<f32>,
    pub u3_mean: Option<Vec<f32>>,
    pub weights: Matrix,
    pub eta: f64,
    pub lam: f64,
    pub hth: Matrix,
    pub htr: Matrix,
}

impl ResoHDStage {
    pub fn write_to(&self, buf: &mut Vec<u8>) {
        buf.extend_from_slice(&self.seed_offset.to_le_bytes());
        write_str_f64_map(buf, &self.w1);
        write_str_f64_map(buf, &self.w2);
        write_str_f64_map(buf, &self.w3);
        write_str_vec(buf, &self.skip_keys);
        write_f32_vec(buf, &self.mix_s1);
        write_f32_vec(buf, &self.mix_s2);
        write_f32_vec(buf, &self.mix_phase);
        write_f64(buf, f64::from(self.mix_gamma));
        write_f32_vec(buf, &self.u1_mean);
        write_f32_vec(buf, &self.u2_mean);
        match &self.u3_mean {
            Some(v) => {
                write_bool(buf, true);
                write_f32_vec(buf, v);
            }
            None => write_bool(buf, false),
        }
        write_matrix(buf, &self.weights);
        write_f64(buf, self.eta);
        write_f64(buf, self.lam);
        write_matrix(buf, &self.hth);
        write_matrix(buf, &self.htr);
    }

    pub fn read_from(reader: &mut ByteReader<'_>) -> OchreResult<Self> {
        let seed_bytes = reader.read_exact(8)?;
        let mut sarr = [0u8; 8];
        sarr.copy_from_slice(seed_bytes);
        let seed_offset = u64::from_le_bytes(sarr);
        let w1 = read_str_f64_map(reader)?;
        let w2 = read_str_f64_map(reader)?;
        let w3 = read_str_f64_map(reader)?;
        let skip_keys = reader.read_str_vec()?;
        let mix_s1 = reader.read_f32_vec()?;
        let mix_s2 = reader.read_f32_vec()?;
        let mix_phase = reader.read_f32_vec()?;
        let mix_gamma = reader.read_f64()? as f32;
        let u1_mean = reader.read_f32_vec()?;
        let u2_mean = reader.read_f32_vec()?;
        let u3_mean = if reader.read_bool()? {
            Some(reader.read_f32_vec()?)
        } else {
            None
        };
        let weights = reader.read_matrix()?;
        let eta = reader.read_f64()?;
        let lam = reader.read_f64()?;
        let hth = reader.read_matrix()?;
        let htr = reader.read_matrix()?;
        Ok(Self {
            seed_offset,
            w1,
            w2,
            w3,
            skip_keys,
            mix_s1,
            mix_s2,
            mix_phase,
            mix_gamma,
            u1_mean,
            u2_mean,
            u3_mean,
            weights,
            eta,
            lam,
            hth,
            htr,
        })
    }
}

/// Shared ResoHD hyperparameters.
#[derive(Debug, Clone)]
pub(crate) struct ResoHDConfig {
    pub n_stages: usize,
    pub probe_dim: usize,
    pub probe_dim_3rd: usize,
    pub stage_dim: usize,
    pub z_threshold: f64,
    pub bonferroni_scale: f64,
    pub enable_3rd_order: bool,
    pub top_k_keys: Option<usize>,
    pub use_nonlinear_mix: bool,
    pub use_linear_skip: bool,
    pub max_skip_keys: usize,
    pub max_probe_samples: usize,
    pub max_loo_samples: usize,
    pub chunk_size: usize,
    pub seed: u64,
}

impl ResoHDConfig {
    pub fn validate(&self) -> OchreResult<()> {
        if self.n_stages == 0 {
            return Err(OchreError::InvalidParameter(
                "n_stages must be >= 1".to_string(),
            ));
        }
        if !self.stage_dim.is_power_of_two() || self.stage_dim < 16 {
            return Err(OchreError::InvalidParameter(format!(
                "stage_dim ({}) must be a power of 2 >= 16",
                self.stage_dim
            )));
        }
        if self.probe_dim < 16 || self.probe_dim_3rd < 16 {
            return Err(OchreError::InvalidParameter(
                "probe_dim and probe_dim_3rd must be >= 16".to_string(),
            ));
        }
        if self.chunk_size == 0 {
            return Err(OchreError::InvalidParameter(
                "chunk_size must be >= 1".to_string(),
            ));
        }
        Ok(())
    }

    pub fn write_to(&self, buf: &mut Vec<u8>) {
        write_usize(buf, self.n_stages);
        write_usize(buf, self.probe_dim);
        write_usize(buf, self.probe_dim_3rd);
        write_usize(buf, self.stage_dim);
        write_f64(buf, self.z_threshold);
        write_f64(buf, self.bonferroni_scale);
        write_bool(buf, self.enable_3rd_order);
        crate::dit_io::write_opt_usize(buf, self.top_k_keys);
        write_bool(buf, self.use_nonlinear_mix);
        write_bool(buf, self.use_linear_skip);
        write_usize(buf, self.max_skip_keys);
        write_usize(buf, self.max_probe_samples);
        write_usize(buf, self.max_loo_samples);
        write_usize(buf, self.chunk_size);
        buf.extend_from_slice(&self.seed.to_le_bytes());
    }

    pub fn read_from(reader: &mut ByteReader<'_>) -> OchreResult<Self> {
        let n_stages = reader.read_usize()?;
        let probe_dim = reader.read_usize()?;
        let probe_dim_3rd = reader.read_usize()?;
        let stage_dim = reader.read_usize()?;
        let z_threshold = reader.read_f64()?;
        let bonferroni_scale = reader.read_f64()?;
        let enable_3rd_order = reader.read_bool()?;
        let top_k_keys = reader.read_opt_usize()?;
        let use_nonlinear_mix = reader.read_bool()?;
        let use_linear_skip = reader.read_bool()?;
        let max_skip_keys = reader.read_usize()?;
        let max_probe_samples = reader.read_usize()?;
        let max_loo_samples = reader.read_usize()?;
        let chunk_size = reader.read_usize()?;
        let sb = reader.read_exact(8)?;
        let mut sarr = [0u8; 8];
        sarr.copy_from_slice(sb);
        let seed = u64::from_le_bytes(sarr);
        Ok(Self {
            n_stages,
            probe_dim,
            probe_dim_3rd,
            stage_dim,
            z_threshold,
            bonferroni_scale,
            enable_3rd_order,
            top_k_keys,
            use_nonlinear_mix,
            use_linear_skip,
            max_skip_keys,
            max_probe_samples,
            max_loo_samples,
            chunk_size,
            seed,
        })
    }
}

// ---------------------------------------------------------------------------
// Deterministic Key / Symbol / Hybrid Numeric Encoders
// ---------------------------------------------------------------------------

pub(crate) fn make_key_vec(key: &str, dim: usize, seed_offset: u64) -> Vec<f32> {
    let h = stable_hash64(key) ^ seed_offset.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    let mut rng = SplitMix64::new(h);
    (0..dim).map(|_| rng.next_sign_f32()).collect()
}

pub(crate) fn make_sym_vec(key: &str, sym: &str, dim: usize, seed_offset: u64) -> Vec<f32> {
    let mut combined = String::with_capacity(key.len() + sym.len() + 1);
    combined.push_str(key);
    combined.push('\0');
    combined.push_str(sym);
    let h = stable_hash64(&combined) ^ seed_offset.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    let mut rng = SplitMix64::new(h);
    (0..dim).map(|_| rng.next_sign_f32()).collect()
}

pub(crate) fn make_num_params(
    key: &str,
    dim: usize,
    seed_offset: u64,
    odd_focus: bool,
) -> NumParams {
    let tag = format!("num31:{key}:{}", usize::from(odd_focus));
    let h = stable_hash64(&tag) ^ seed_offset.wrapping_mul(0x94D0_49BB_1331_11EB);
    let mut rng = SplitMix64::new(h);

    let (d_lin, d_tanh) = if odd_focus {
        (dim / 4, dim / 2)
    } else {
        (dim / 8, dim / 8)
    };
    let d_rff = dim - d_lin - d_tanh;

    let mut slopes = Vec::with_capacity(dim);
    let mut shifts = Vec::with_capacity(dim);

    for _ in 0..d_lin {
        slopes.push(rng.next_sign_f32());
        shifts.push(0.0);
    }

    const TANH_SCALES: [f32; 4] = [0.6, 1.5, 3.0, 6.0];
    for idx in 0..d_tanh {
        let scale = TANH_SCALES[(rng.next_u64() as usize) & 3] * rng.next_sign_f32();
        let shift = if idx < d_tanh / 2 {
            0.0
        } else {
            (rng.next_normal_f64() * 0.5) as f32
        };
        slopes.push(scale);
        shifts.push(shift);
    }

    // 4-scale RFF frequencies including sharp local sigma=4.5
    let d1 = d_rff / 4;
    let d2 = d_rff / 4;
    let d3 = d_rff / 4;
    let d4 = d_rff - d1 - d2 - d3;
    for &(cnt, sigma) in &[(d1, 0.35), (d2, 1.0), (d3, 2.2), (d4, 4.5)] {
        for _ in 0..cnt {
            slopes.push((rng.next_normal_f64() * sigma) as f32);
            shifts.push((rng.next_f64_open() * TAU) as f32);
        }
    }

    NumParams {
        slopes,
        shifts,
        d_lin,
        d_mono_end: d_lin + d_tanh,
    }
}

#[inline]
pub(crate) fn eval_num_scalar_into(val: f32, params: &NumParams, kv: &[f32], out: &mut [f32]) {
    let soft_v = val / (1.0 + 0.04 * val * val).sqrt();
    let sqrt2 = std::f32::consts::SQRT_2;
    let d_lin = params.d_lin;
    let d_me = params.d_mono_end;
    let d = params.slopes.len();

    for j in 0..d_lin {
        out[j] = soft_v * params.slopes[j] * kv[j];
    }
    for j in d_lin..d_me {
        out[j] = (val * params.slopes[j] + params.shifts[j]).tanh() * 1.35 * kv[j];
    }
    for j in d_me..d {
        out[j] = (val * params.slopes[j] + params.shifts[j]).cos() * sqrt2 * kv[j];
    }
}

/// In-place normalized Fast Walsh-Hadamard Transform across each row of length `d` (power of 2).
pub(crate) fn fwht_rows_inplace(buf: &mut [f32], d: usize) {
    let inv_sqrt_d = 1.0 / (d as f32).sqrt();
    buf.par_chunks_mut(d).for_each(|row| {
        let mut h = 1usize;
        while h < d {
            let step = h * 2;
            let mut i = 0;
            while i < d {
                for j in i..(i + h) {
                    let x = row[j];
                    let y = row[j + h];
                    row[j] = x + y;
                    row[j + h] = x - y;
                }
                i += step;
            }
            h = step;
        }
        for v in row.iter_mut() {
            *v *= inv_sqrt_d;
        }
    });
}

// ---------------------------------------------------------------------------
// Exact LOO-HIR Probing (1st, 2nd, Adaptive 3rd Order)
// ---------------------------------------------------------------------------

pub(crate) struct HirProbeResult {
    pub z1: HashMap<String, f64>,
    pub z2: HashMap<String, f64>,
    pub z3: HashMap<String, f64>,
    pub w1: HashMap<String, f64>,
    pub w2: HashMap<String, f64>,
    pub w3: HashMap<String, f64>,
}

fn scores_to_gate(
    scores: &HashMap<String, f64>,
    cfg: &ResoHDConfig,
    extra_strict: f64,
) -> HashMap<String, f64> {
    if scores.is_empty() {
        return HashMap::new();
    }
    let n_keys = scores.len().max(2) as f64;
    let eff_th = cfg
        .z_threshold
        .max(cfg.bonferroni_scale * extra_strict * (2.0 * n_keys.ln()).sqrt());
    let mut raw: Vec<(String, f64)> = scores
        .iter()
        .filter(|&(_, &z)| z > eff_th)
        .map(|(k, &z)| (k.clone(), (z - eff_th).ln_1p() + 0.35))
        .collect();
    if raw.is_empty() {
        return HashMap::new();
    }
    if let Some(top_k) = cfg.top_k_keys
        && raw.len() > top_k
    {
        raw.sort_by(|a, b| b.1.total_cmp(&a.1));
        raw.truncate(top_k);
    }
    let max_w = raw
        .iter()
        .map(|(_, w)| *w)
        .fold(0.0f64, f64::max)
        .max(1e-12);
    raw.into_iter().map(|(k, w)| (k, w / max_w)).collect()
}

/// Normalize residuals `R` (`N x C`): zero-mean per column and unit RMS energy.
fn normalize_residuals_f32(res: &[f64], n: usize, c: usize) -> (Vec<f32>, Vec<f32>) {
    let mut col_means = vec![0.0f64; c];
    for i in 0..n {
        for j in 0..c {
            col_means[j] += res[i * c + j];
        }
    }
    for m in &mut col_means {
        *m /= n.max(1) as f64;
    }
    let mut sum_sq = 0.0f64;
    let mut r_f64 = vec![0.0f64; n * c];
    for i in 0..n {
        for j in 0..c {
            let v = res[i * c + j] - col_means[j];
            r_f64[i * c + j] = v;
            sum_sq += v * v;
        }
    }
    let inv_rms = 1.0 / ((sum_sq / (n * c).max(1) as f64) + 1e-12).sqrt();
    let mut r_f32 = vec![0.0f32; n * c];
    let mut r_norm2 = vec![0.0f32; n];
    for i in 0..n {
        let mut rn = 0.0f32;
        for j in 0..c {
            let val = (r_f64[i * c + j] * inv_rms) as f32;
            r_f32[i * c + j] = val;
            rn += val * val;
        }
        r_norm2[i] = rn;
    }
    (r_f32, r_norm2)
}

/// Compute exact LOO probe matrices `P1`, `Q2`, and optional `Q3` from centered hologram `U` (`N x D`).
#[allow(clippy::too_many_arguments)]
fn compute_loo_probes(
    u: &[f32],
    r: &[f32],
    r_norm2: &[f32],
    n: usize,
    c: usize,
    d: usize,
    include_3rd: bool,
    center_probes: bool,
) -> (Vec<f32>, Vec<f32>, Option<Vec<f32>>) {
    let inv_n = 1.0 / (n as f32);

    // M1 = (R^T @ U) / N  (C x D), M2 = (R^T @ U2) / N  (C x D), optional M3 = (R^T @ U3) / N
    let (m1, m2, m3_opt) = (0..n)
        .into_par_iter()
        .fold(
            || {
                (
                    vec![0.0f32; c * d],
                    vec![0.0f32; c * d],
                    if include_3rd {
                        vec![0.0f32; c * d]
                    } else {
                        Vec::new()
                    },
                )
            },
            |(mut acc1, mut acc2, mut acc3), i| {
                let ui = &u[i * d..(i + 1) * d];
                let ri = &r[i * c..(i + 1) * c];
                for j in 0..d {
                    let uj = ui[j];
                    let ur1 = ui[(j + d - 1) % d];
                    let u2j = uj * ur1;
                    let u3j = if include_3rd {
                        u2j * ui[(j + d - 3) % d]
                    } else {
                        0.0
                    };
                    for (cls, &rv) in ri.iter().enumerate() {
                        let off = cls * d + j;
                        acc1[off] += rv * uj;
                        acc2[off] += rv * u2j;
                        if include_3rd {
                            acc3[off] += rv * u3j;
                        }
                    }
                }
                (acc1, acc2, acc3)
            },
        )
        .reduce(
            || {
                (
                    vec![0.0f32; c * d],
                    vec![0.0f32; c * d],
                    if include_3rd {
                        vec![0.0f32; c * d]
                    } else {
                        Vec::new()
                    },
                )
            },
            |(mut a1, mut a2, mut a3), (b1, b2, b3)| {
                for idx in 0..a1.len() {
                    a1[idx] += b1[idx];
                    a2[idx] += b2[idx];
                }
                for idx in 0..a3.len() {
                    a3[idx] += b3[idx];
                }
                (a1, a2, a3)
            },
        );
    let m1: Vec<f32> = m1.into_iter().map(|v| v * inv_n).collect();
    let m2: Vec<f32> = m2.into_iter().map(|v| v * inv_n).collect();
    let m3: Vec<f32> = m3_opt.into_iter().map(|v| v * inv_n).collect();

    let mut p1 = vec![0.0f32; n * d];
    let mut q2 = vec![0.0f32; n * d];
    let mut q3 = if include_3rd {
        vec![0.0f32; n * d]
    } else {
        Vec::new()
    };

    p1.par_chunks_mut(d)
        .zip(q2.par_chunks_mut(d))
        .enumerate()
        .for_each(|(i, (p1_i, q2_i))| {
            let ui = &u[i * d..(i + 1) * d];
            let ri = &r[i * c..(i + 1) * c];
            let rn = r_norm2[i] * inv_n;

            let mut q2_base = vec![0.0f32; d];
            for j in 0..d {
                let mut dot1 = 0.0f32;
                let mut dot2 = 0.0f32;
                for cls in 0..c {
                    let rv = ri[cls];
                    dot1 += rv * m1[cls * d + j];
                    dot2 += rv * m2[cls * d + j];
                }
                let uj = ui[j];
                let ur1 = ui[(j + d - 1) % d];
                p1_i[j] = dot1 - rn * uj;
                q2_base[j] = dot2 - rn * (uj * ur1);
            }
            for j in 0..d {
                let ur1 = ui[(j + d - 1) % d];
                let nxt = (j + 1) % d;
                q2_i[j] = q2_base[j] * ur1 + q2_base[nxt] * ui[nxt];
            }
        });

    if include_3rd {
        q3.par_chunks_mut(d).enumerate().for_each(|(i, q3_i)| {
            let ui = &u[i * d..(i + 1) * d];
            let ri = &r[i * c..(i + 1) * c];
            let rn = r_norm2[i] * inv_n;
            let mut q3_base = vec![0.0f32; d];
            for j in 0..d {
                let mut dot3 = 0.0f32;
                for cls in 0..c {
                    dot3 += ri[cls] * m3[cls * d + j];
                }
                let u3j = ui[j] * ui[(j + d - 1) % d] * ui[(j + d - 3) % d];
                q3_base[j] = dot3 - rn * u3j;
            }
            for j in 0..d {
                let ur1 = ui[(j + d - 1) % d];
                let ur3 = ui[(j + d - 3) % d];
                let p1_idx = (j + 1) % d;
                let p3_idx = (j + 3) % d;
                let term1 = q3_base[j] * ur1 * ur3;
                let term2 = q3_base[p1_idx] * ui[p1_idx] * ui[(p1_idx + d - 3) % d];
                let term3 = q3_base[p3_idx] * ui[p3_idx] * ui[(p3_idx + d - 1) % d];
                q3_i[j] = term1 + term2 + term3;
            }
        });
    }

    if center_probes {
        center_rows_inplace(&mut p1, n, d);
        center_rows_inplace(&mut q2, n, d);
        if include_3rd {
            center_rows_inplace(&mut q3, n, d);
        }
    }

    (p1, q2, if include_3rd { Some(q3) } else { None })
}

fn center_rows_inplace(mat: &mut [f32], n: usize, d: usize) {
    if n == 0 {
        return;
    }
    let mut mean = vec![0.0f64; d];
    for i in 0..n {
        let row = &mat[i * d..(i + 1) * d];
        for j in 0..d {
            mean[j] += f64::from(row[j]);
        }
    }
    let inv_n = 1.0 / (n as f64);
    let mean_f32: Vec<f32> = mean.into_iter().map(|v| (v * inv_n) as f32).collect();
    mat.par_chunks_mut(d).for_each(|row| {
        for j in 0..d {
            row[j] -= mean_f32[j];
        }
    });
}

#[allow(clippy::too_many_arguments)]
fn hir_probe_tabular(
    xq: &[f32],
    p_idx: &[usize],
    n_cols: usize,
    keys: &[String],
    residuals: &[f64],
    n_out: usize,
    dim: usize,
    seed_offset: u64,
    include_3rd: bool,
) -> (
    HashMap<String, f64>,
    HashMap<String, f64>,
    HashMap<String, f64>,
) {
    let n = p_idx.len();
    let mut res_sub = Vec::with_capacity(n * n_out);
    for &idx in p_idx {
        res_sub.extend_from_slice(&residuals[idx * n_out..(idx + 1) * n_out]);
    }
    let (r_f32, r_norm2) = normalize_residuals_f32(&res_sub, n, n_out);

    let key_vecs: Vec<Vec<f32>> = keys
        .iter()
        .map(|k| make_key_vec(k, dim, seed_offset))
        .collect();
    let num_params: Vec<NumParams> = keys
        .iter()
        .map(|k| make_num_params(k, dim, seed_offset, include_3rd))
        .collect();

    // Compute per-key mean vector across probe rows, and accumulate centered U.
    let inv_sqrt_p = 1.0 / (n_cols.max(1) as f32).sqrt();
    let key_means: Vec<Vec<f32>> = (0..n_cols)
        .into_par_iter()
        .map(|col| {
            let mut mean = vec![0.0f64; dim];
            let mut tmp = vec![0.0f32; dim];
            for &row_i in p_idx {
                let v = xq[row_i * n_cols + col];
                eval_num_scalar_into(v, &num_params[col], &key_vecs[col], &mut tmp);
                for d_i in 0..dim {
                    mean[d_i] += f64::from(tmp[d_i]);
                }
            }
            let inv_n = 1.0 / (n.max(1) as f64);
            mean.into_iter().map(|m| (m * inv_n) as f32).collect()
        })
        .collect();

    let mut u = vec![0.0f32; n * dim];
    u.par_chunks_mut(dim)
        .enumerate()
        .for_each(|(loc_i, u_row)| {
            let row_i = p_idx[loc_i];
            let mut tmp = vec![0.0f32; dim];
            for col in 0..n_cols {
                let v = xq[row_i * n_cols + col];
                eval_num_scalar_into(v, &num_params[col], &key_vecs[col], &mut tmp);
                let km = &key_means[col];
                for d_i in 0..dim {
                    u_row[d_i] += (tmp[d_i] - km[d_i]) * inv_sqrt_p;
                }
            }
        });

    let (p1, q2, q3_opt) =
        compute_loo_probes(&u, &r_f32, &r_norm2, n, n_out, dim, include_3rd, false);
    let sqrt_n = (n as f64).sqrt();

    let per_col: Vec<(String, f64, f64, Option<f64>)> = (0..n_cols)
        .into_par_iter()
        .map(|col| {
            let mut tmp = vec![0.0f32; dim];
            let km = &key_means[col];
            let mut s1 = 0.0f64;
            let mut sq1 = 0.0f64;
            let mut s2 = 0.0f64;
            let mut sq2 = 0.0f64;
            let mut s3 = 0.0f64;
            let mut sq3 = 0.0f64;

            for (loc_i, &row_i) in p_idx.iter().enumerate() {
                let v = xq[row_i * n_cols + col];
                eval_num_scalar_into(v, &num_params[col], &key_vecs[col], &mut tmp);
                let p1_i = &p1[loc_i * dim..(loc_i + 1) * dim];
                let q2_i = &q2[loc_i * dim..(loc_i + 1) * dim];
                let mut c1 = 0.0f64;
                let mut c2 = 0.0f64;
                let mut c3 = 0.0f64;
                if let Some(ref q3) = q3_opt {
                    let q3_i = &q3[loc_i * dim..(loc_i + 1) * dim];
                    for d_i in 0..dim {
                        let vc = f64::from(tmp[d_i] - km[d_i]);
                        c1 += f64::from(p1_i[d_i]) * vc;
                        c2 += f64::from(q2_i[d_i]) * vc;
                        c3 += f64::from(q3_i[d_i]) * vc;
                    }
                    s3 += c3;
                    sq3 += c3 * c3;
                } else {
                    for d_i in 0..dim {
                        let vc = f64::from(tmp[d_i] - km[d_i]);
                        c1 += f64::from(p1_i[d_i]) * vc;
                        c2 += f64::from(q2_i[d_i]) * vc;
                    }
                }
                s1 += c1;
                sq1 += c1 * c1;
                s2 += c2;
                sq2 += c2 * c2;
            }
            let nf = n.max(1) as f64;
            let m1 = s1 / nf;
            let z1 = m1 / (((sq1 / nf - m1 * m1).max(0.0).sqrt() / sqrt_n) + 1e-12);
            let m2 = s2 / nf;
            let z2 = m2 / (((sq2 / nf - m2 * m2).max(0.0).sqrt() / sqrt_n) + 1e-12);
            let z3 = q3_opt.as_ref().map(|_| {
                let m3 = s3 / nf;
                m3 / (((sq3 / nf - m3 * m3).max(0.0).sqrt() / sqrt_n) + 1e-12)
            });
            (keys[col].clone(), z1, z2, z3)
        })
        .collect();

    let mut z1_map = HashMap::with_capacity(n_cols);
    let mut z2_map = HashMap::with_capacity(n_cols);
    let mut z3_map = HashMap::new();
    for (k, z1, z2, z3) in per_col {
        z1_map.insert(k.clone(), z1);
        z2_map.insert(k.clone(), z2);
        if let Some(v3) = z3 {
            z3_map.insert(k, v3);
        }
    }
    (z1_map, z2_map, z3_map)
}

#[allow(clippy::too_many_arguments)]
fn hir_probe_unstructured(
    records: &[AtomRecord],
    p_idx: &[usize],
    idf_map: &HashMap<String, f64>,
    residuals: &[f64],
    n_out: usize,
    dim: usize,
    seed_offset: u64,
    include_3rd: bool,
) -> (
    HashMap<String, f64>,
    HashMap<String, f64>,
    HashMap<String, f64>,
) {
    let n = p_idx.len();
    let mut res_sub = Vec::with_capacity(n * n_out);
    for &idx in p_idx {
        res_sub.extend_from_slice(&residuals[idx * n_out..(idx + 1) * n_out]);
    }
    let (r_f32, r_norm2) = normalize_residuals_f32(&res_sub, n, n_out);

    let mut key_count: HashMap<&str, usize> = HashMap::new();
    for &idx in p_idx {
        for (k, _) in &records[idx] {
            *key_count.entry(k.as_str()).or_insert(0) += 1;
        }
    }
    let active_keys: HashSet<String> = key_count
        .into_iter()
        .filter(|&(_, cnt)| cnt >= 3)
        .map(|(k, _)| k.to_string())
        .collect();
    if active_keys.is_empty() {
        return (HashMap::new(), HashMap::new(), HashMap::new());
    }

    // Precompute key vectors & numeric params for all active keys.
    let key_vecs: HashMap<String, Vec<f32>> = active_keys
        .par_iter()
        .map(|k| (k.clone(), make_key_vec(k, dim, seed_offset)))
        .collect();
    let num_params: HashMap<String, NumParams> = active_keys
        .par_iter()
        .map(|k| (k.clone(), make_num_params(k, dim, seed_offset, include_3rd)))
        .collect();

    let mut u_raw = vec![0.0f32; n * dim];
    let mut inv_norms = vec![1.0f32; n];

    u_raw
        .par_chunks_mut(dim)
        .zip(inv_norms.par_iter_mut())
        .enumerate()
        .for_each(|(loc_i, (u_row, inv_norm))| {
            let atoms = &records[p_idx[loc_i]];
            let mut tmp = vec![0.0f32; dim];
            let mut w2 = 0.0f64;
            for (k, v) in atoms {
                let Some(kv) = key_vecs.get(k) else {
                    continue;
                };
                let iw = match v {
                    AtomValue::Num(fv) => {
                        let params = &num_params[k];
                        eval_num_scalar_into(*fv as f32, params, kv, &mut tmp);
                        1.0f64
                    }
                    AtomValue::Sym(sym) => {
                        let sv = make_sym_vec(k, sym, dim, seed_offset);
                        for j in 0..dim {
                            tmp[j] = sv[j] * kv[j];
                        }
                        *idf_map.get(k).unwrap_or(&1.0)
                    }
                };
                let iwf = iw as f32;
                for j in 0..dim {
                    u_row[j] += iwf * tmp[j];
                }
                w2 += iw * iw;
            }
            if w2 > 0.0 {
                let inv_s = (1.0 / w2.sqrt()) as f32;
                *inv_norm = inv_s;
                for val in u_row.iter_mut() {
                    *val *= inv_s;
                }
            }
        });

    // Global bipolar absence-centering: U = U_raw - mean(U_raw)
    center_rows_inplace(&mut u_raw, n, dim);
    let (p1, q2, q3_opt) =
        compute_loo_probes(&u_raw, &r_f32, &r_norm2, n, n_out, dim, include_3rd, true);

    // Parallel map-reduce over samples to accumulate per-key sum/sum_sq statistics.
    let (sum1, sq1, sum2, sq2, sum3, sq3) = (0..n)
        .into_par_iter()
        .fold(
            || {
                (
                    HashMap::<String, f64>::new(),
                    HashMap::<String, f64>::new(),
                    HashMap::<String, f64>::new(),
                    HashMap::<String, f64>::new(),
                    HashMap::<String, f64>::new(),
                    HashMap::<String, f64>::new(),
                )
            },
            |(mut s1, mut q1, mut s2, mut q2m, mut s3, mut q3m), loc_i| {
                let atoms = &records[p_idx[loc_i]];
                let p1_i = &p1[loc_i * dim..(loc_i + 1) * dim];
                let q2_i = &q2[loc_i * dim..(loc_i + 1) * dim];
                let q3_i = q3_opt
                    .as_ref()
                    .map(|q3| &q3[loc_i * dim..(loc_i + 1) * dim]);
                let inv_s = f64::from(inv_norms[loc_i]);
                let mut tmp = vec![0.0f32; dim];

                let mut c1_loc: HashMap<&str, f64> = HashMap::new();
                let mut c2_loc: HashMap<&str, f64> = HashMap::new();
                let mut c3_loc: HashMap<&str, f64> = HashMap::new();

                for (k, v) in atoms {
                    let Some(kv) = key_vecs.get(k) else {
                        continue;
                    };
                    let iw = match v {
                        AtomValue::Num(fv) => {
                            let params = &num_params[k];
                            eval_num_scalar_into(*fv as f32, params, kv, &mut tmp);
                            1.0
                        }
                        AtomValue::Sym(sym) => {
                            let sv = make_sym_vec(k, sym, dim, seed_offset);
                            for j in 0..dim {
                                tmp[j] = sv[j] * kv[j];
                            }
                            *idf_map.get(k).unwrap_or(&1.0)
                        }
                    };
                    let scale = iw * inv_s;
                    let mut d1 = 0.0f64;
                    let mut d2 = 0.0f64;
                    let mut d3 = 0.0f64;
                    if let Some(q3_slice) = q3_i {
                        for j in 0..dim {
                            let vc = f64::from(tmp[j]) * scale;
                            d1 += f64::from(p1_i[j]) * vc;
                            d2 += f64::from(q2_i[j]) * vc;
                            d3 += f64::from(q3_slice[j]) * vc;
                        }
                        *c3_loc.entry(k.as_str()).or_insert(0.0) += d3;
                    } else {
                        for j in 0..dim {
                            let vc = f64::from(tmp[j]) * scale;
                            d1 += f64::from(p1_i[j]) * vc;
                            d2 += f64::from(q2_i[j]) * vc;
                        }
                    }
                    *c1_loc.entry(k.as_str()).or_insert(0.0) += d1;
                    *c2_loc.entry(k.as_str()).or_insert(0.0) += d2;
                }

                for (k, v) in c1_loc {
                    *s1.entry(k.to_string()).or_insert(0.0) += v;
                    *q1.entry(k.to_string()).or_insert(0.0) += v * v;
                }
                for (k, v) in c2_loc {
                    *s2.entry(k.to_string()).or_insert(0.0) += v;
                    *q2m.entry(k.to_string()).or_insert(0.0) += v * v;
                }
                for (k, v) in c3_loc {
                    *s3.entry(k.to_string()).or_insert(0.0) += v;
                    *q3m.entry(k.to_string()).or_insert(0.0) += v * v;
                }
                (s1, q1, s2, q2m, s3, q3m)
            },
        )
        .reduce(
            || {
                (
                    HashMap::new(),
                    HashMap::new(),
                    HashMap::new(),
                    HashMap::new(),
                    HashMap::new(),
                    HashMap::new(),
                )
            },
            |(mut a1, mut aq1, mut a2, mut aq2, mut a3, mut aq3), (b1, bq1, b2, bq2, b3, bq3)| {
                for (k, v) in b1 {
                    *a1.entry(k).or_insert(0.0) += v;
                }
                for (k, v) in bq1 {
                    *aq1.entry(k).or_insert(0.0) += v;
                }
                for (k, v) in b2 {
                    *a2.entry(k).or_insert(0.0) += v;
                }
                for (k, v) in bq2 {
                    *aq2.entry(k).or_insert(0.0) += v;
                }
                for (k, v) in b3 {
                    *a3.entry(k).or_insert(0.0) += v;
                }
                for (k, v) in bq3 {
                    *aq3.entry(k).or_insert(0.0) += v;
                }
                (a1, aq1, a2, aq2, a3, aq3)
            },
        );

    let nf = n.max(1) as f64;
    let mut z1_scores = HashMap::with_capacity(active_keys.len());
    let mut z2_scores = HashMap::with_capacity(active_keys.len());
    let mut z3_scores = HashMap::new();

    for k in active_keys {
        let m1 = sum1.get(&k).copied().unwrap_or(0.0) / nf;
        let v1 = (sq1.get(&k).copied().unwrap_or(0.0) / nf - m1 * m1).max(1e-18);
        z1_scores.insert(k.clone(), m1 / ((v1 / nf).sqrt() + 1e-12));

        let m2 = sum2.get(&k).copied().unwrap_or(0.0) / nf;
        let v2 = (sq2.get(&k).copied().unwrap_or(0.0) / nf - m2 * m2).max(1e-18);
        z2_scores.insert(k.clone(), m2 / ((v2 / nf).sqrt() + 1e-12));

        if q3_opt.is_some() {
            let m3 = sum3.get(&k).copied().unwrap_or(0.0) / nf;
            let v3 = (sq3.get(&k).copied().unwrap_or(0.0) / nf - m3 * m3).max(1e-18);
            z3_scores.insert(k, m3 / ((v3 / nf).sqrt() + 1e-12));
        }
    }

    (z1_scores, z2_scores, z3_scores)
}

/// Adaptive LOO-HIR probing with automatic escalation to 3rd-order resonance.
pub(crate) fn run_adaptive_hir(
    parsed: &ParsedDataset,
    preproc: &ResoHDPreproc,
    residuals: &[f64],
    n_out: usize,
    cfg: &ResoHDConfig,
    probe_seed: u64,
    force_3rd: bool,
) -> HirProbeResult {
    let n = parsed.n_rows();
    let p_idx: Vec<usize> = if n > cfg.max_probe_samples {
        // Deterministic reservoir / Fisher-Yates subsample
        let mut rng = SplitMix64::new(probe_seed);
        let mut all: Vec<usize> = (0..n).collect();
        for i in 0..cfg.max_probe_samples {
            let j = i + (rng.next_u64() as usize % (n - i));
            all.swap(i, j);
        }
        all.truncate(cfg.max_probe_samples);
        all
    } else {
        (0..n).collect()
    };

    let run_once = |seed_off: u64, inc_3rd: bool| {
        let dim = if inc_3rd {
            cfg.probe_dim_3rd
        } else {
            cfg.probe_dim
        };
        match parsed {
            ParsedDataset::Tabular { xq, n_cols, .. } => hir_probe_tabular(
                xq,
                &p_idx,
                *n_cols,
                &preproc.tabular_keys,
                residuals,
                n_out,
                dim,
                seed_off,
                inc_3rd,
            ),
            ParsedDataset::Unstructured(recs) => hir_probe_unstructured(
                recs,
                &p_idx,
                &preproc.key_idf,
                residuals,
                n_out,
                dim,
                seed_off,
                inc_3rd,
            ),
        }
    };

    let (mut z1, mut z2, mut z3) = run_once(probe_seed, force_3rd);
    let mut w1 = scores_to_gate(&z1, cfg, 1.0);
    let mut w2 = scores_to_gate(&z2, cfg, 1.0);
    let mut w3 = if force_3rd {
        scores_to_gate(&z3, cfg, 1.05)
    } else {
        HashMap::new()
    };

    if cfg.enable_3rd_order && !force_3rd && w1.is_empty() && w2.is_empty() {
        let (z1_3, z2_3, z3_new) = run_once(probe_seed.wrapping_add(17), true);
        for (k, v) in z1_3 {
            let e = z1.entry(k).or_insert(-1e9);
            if v > *e {
                *e = v;
            }
        }
        for (k, v) in z2_3 {
            let e = z2.entry(k).or_insert(-1e9);
            if v > *e {
                *e = v;
            }
        }
        z3 = z3_new;
        w3 = scores_to_gate(&z3, cfg, 1.05);
    }

    if w2.is_empty() && w1.len() >= 2 {
        w2 = w1.clone();
    }
    if w1.is_empty() && !w2.is_empty() {
        w1 = w2.clone();
    }
    if w1.is_empty() && w2.is_empty() && !w3.is_empty() {
        w1 = w3.clone();
        w2 = w3.clone();
    }

    HirProbeResult {
        z1,
        z2,
        z3,
        w1,
        w2,
        w3,
    }
}

// ---------------------------------------------------------------------------
// Multi-Order Stage Encoding & Streaming Normal Equations
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
pub(crate) fn build_stage_shell(
    cfg: &ResoHDConfig,
    preproc: &ResoHDPreproc,
    t: usize,
    gamma: f32,
    w1: HashMap<String, f64>,
    w2: HashMap<String, f64>,
    w3: HashMap<String, f64>,
    z1: &HashMap<String, f64>,
) -> ResoHDStage {
    let mut rng = SplitMix64::new(
        cfg.seed
            .wrapping_mul(2027)
            .wrapping_add((t as u64).wrapping_mul(97))
            .wrapping_add(13),
    );
    let mix_s1: Vec<f32> = (0..cfg.stage_dim).map(|_| rng.next_sign_f32()).collect();
    let mix_s2: Vec<f32> = (0..cfg.stage_dim).map(|_| rng.next_sign_f32()).collect();
    let mix_phase: Vec<f32> = (0..cfg.stage_dim)
        .map(|_| (rng.next_f64_open() * TAU) as f32)
        .collect();

    let mut skip_keys = Vec::new();
    if cfg.use_linear_skip && !w1.is_empty() {
        let mut cand: Vec<(String, f64)> = w1
            .keys()
            .filter_map(|k| {
                let z = z1.get(k).copied().unwrap_or(0.0);
                if z <= cfg.z_threshold {
                    return None;
                }
                if !preproc.is_tabular && !preproc.num_qnorm.contains_key(k) {
                    return None;
                }
                Some((k.clone(), z))
            })
            .collect();
        cand.sort_by(|a, b| b.1.total_cmp(&a.1));
        cand.truncate(cfg.max_skip_keys);
        skip_keys = cand.into_iter().map(|(k, _)| k).collect();
    }

    let seed_offset = cfg
        .seed
        .wrapping_mul(4099)
        .wrapping_add((t as u64).wrapping_mul(131))
        .wrapping_add(7);

    ResoHDStage {
        seed_offset,
        w1,
        w2,
        w3,
        skip_keys,
        mix_s1,
        mix_s2,
        mix_phase,
        mix_gamma: gamma,
        u1_mean: Vec::new(),
        u2_mean: Vec::new(),
        u3_mean: None,
        weights: Matrix::zeros(1, 1),
        eta: 0.0,
        lam: 1.0,
        hth: Matrix::zeros(1, 1),
        htr: Matrix::zeros(1, 1),
    }
}

/// Encode slice `start..end` of `parsed` into stage feature matrix `H` (`M x D_total`, `f64`).
/// When `fit_means_out` is `Some`, computes and stores `(u1_mean, u2_mean, u3_mean)` without mutating `stage`.
#[allow(clippy::type_complexity)]
pub(crate) fn encode_stage_range(
    parsed: &ParsedDataset,
    preproc: &ResoHDPreproc,
    cfg: &ResoHDConfig,
    stage: &ResoHDStage,
    start: usize,
    end: usize,
    fit_means_out: Option<&mut (Vec<f32>, Vec<f32>, Option<Vec<f32>>)>,
) -> OchreResult<Matrix> {
    let n = end - start;
    let d = cfg.stage_dim;
    let has_w3 = !stage.w3.is_empty();
    let seed_offset = stage.seed_offset;

    let mut active_keys: HashSet<&str> = HashSet::new();
    for k in stage
        .w1
        .keys()
        .chain(stage.w2.keys())
        .chain(stage.w3.keys())
    {
        active_keys.insert(k.as_str());
    }

    let mut u1 = vec![0.0f32; n * d];
    let mut u2_base = vec![0.0f32; n * d];
    let mut u3_base = if has_w3 {
        vec![0.0f32; n * d]
    } else {
        Vec::new()
    };

    match parsed {
        ParsedDataset::Tabular { xq, n_cols, .. } => {
            let active_cols: Vec<(usize, Vec<f32>, NumParams, f32, f32, f32)> = preproc
                .tabular_keys
                .iter()
                .enumerate()
                .filter(|(_, k)| active_keys.contains(k.as_str()))
                .map(|(j, k)| {
                    let kv = make_key_vec(k, d, seed_offset);
                    let np = make_num_params(k, d, seed_offset, has_w3);
                    let w1 = stage.w1.get(k).copied().unwrap_or(0.0) as f32;
                    let w2 = stage.w2.get(k).copied().unwrap_or(0.0) as f32;
                    let w3 = stage.w3.get(k).copied().unwrap_or(0.0) as f32;
                    (j, kv, np, w1, w2, w3)
                })
                .collect();

            let s1: f32 = active_cols.iter().map(|c| c.3 * c.3).sum();
            let s2: f32 = active_cols.iter().map(|c| c.4 * c.4).sum();
            let s3: f32 = active_cols.iter().map(|c| c.5 * c.5).sum();
            let inv1 = if s1 > 0.0 { 1.0 / s1.sqrt() } else { 0.0 };
            let inv2 = if s2 > 0.0 { 1.0 / s2.sqrt() } else { 0.0 };
            let inv3 = if s3 > 0.0 { 1.0 / s3.sqrt() } else { 0.0 };

            if has_w3 {
                u1.par_chunks_mut(d)
                    .zip(u2_base.par_chunks_mut(d))
                    .zip(u3_base.par_chunks_mut(d))
                    .enumerate()
                    .for_each(|(loc_i, ((r1, r2), r3))| {
                        let row_i = start + loc_i;
                        let mut tmp = vec![0.0f32; d];
                        for (col, kv, np, w1, w2, w3) in &active_cols {
                            let val = xq[row_i * n_cols + *col];
                            eval_num_scalar_into(val, np, kv, &mut tmp);
                            if *w1 > 0.0 {
                                let sc = *w1 * inv1;
                                for j in 0..d {
                                    r1[j] += sc * tmp[j];
                                }
                            }
                            if *w2 > 0.0 {
                                let sc = *w2 * inv2;
                                for j in 0..d {
                                    r2[j] += sc * tmp[j];
                                }
                            }
                            if *w3 > 0.0 {
                                let sc = *w3 * inv3;
                                for j in 0..d {
                                    r3[j] += sc * tmp[j];
                                }
                            }
                        }
                    });
            } else {
                u1.par_chunks_mut(d)
                    .zip(u2_base.par_chunks_mut(d))
                    .enumerate()
                    .for_each(|(loc_i, (r1, r2))| {
                        let row_i = start + loc_i;
                        let mut tmp = vec![0.0f32; d];
                        for (col, kv, np, w1, w2, _) in &active_cols {
                            let val = xq[row_i * n_cols + *col];
                            eval_num_scalar_into(val, np, kv, &mut tmp);
                            if *w1 > 0.0 {
                                let sc = *w1 * inv1;
                                for j in 0..d {
                                    r1[j] += sc * tmp[j];
                                }
                            }
                            if *w2 > 0.0 {
                                let sc = *w2 * inv2;
                                for j in 0..d {
                                    r2[j] += sc * tmp[j];
                                }
                            }
                        }
                    });
            }
        }
        ParsedDataset::Unstructured(recs) => {
            let key_vecs: HashMap<&str, Vec<f32>> = active_keys
                .iter()
                .map(|&k| (k, make_key_vec(k, d, seed_offset)))
                .collect();
            let num_params: HashMap<&str, NumParams> = active_keys
                .iter()
                .map(|&k| (k, make_num_params(k, d, seed_offset, has_w3)))
                .collect();

            let encode_row =
                |loc_i: usize, r1: &mut [f32], r2: &mut [f32], mut r3: Option<&mut [f32]>| {
                    let atoms = &recs[start + loc_i];
                    let mut tmp = vec![0.0f32; d];
                    let mut s1 = 0.0f32;
                    let mut s2 = 0.0f32;
                    let mut s3 = 0.0f32;
                    for (k, v) in atoms {
                        let Some(kv) = key_vecs.get(k.as_str()) else {
                            continue;
                        };
                        match v {
                            AtomValue::Num(fv) => {
                                let np = &num_params[k.as_str()];
                                eval_num_scalar_into(*fv as f32, np, kv, &mut tmp);
                            }
                            AtomValue::Sym(sym) => {
                                let sv = make_sym_vec(k, sym, d, seed_offset);
                                for j in 0..d {
                                    tmp[j] = sv[j] * kv[j];
                                }
                            }
                        }
                        let w1 = stage.w1.get(k).copied().unwrap_or(0.0) as f32;
                        let w2 = stage.w2.get(k).copied().unwrap_or(0.0) as f32;
                        let w3 = stage.w3.get(k).copied().unwrap_or(0.0) as f32;
                        if w1 > 0.0 {
                            for j in 0..d {
                                r1[j] += w1 * tmp[j];
                            }
                            s1 += w1 * w1;
                        }
                        if w2 > 0.0 {
                            for j in 0..d {
                                r2[j] += w2 * tmp[j];
                            }
                            s2 += w2 * w2;
                        }
                        if let Some(ref mut r3_mut) = r3
                            && w3 > 0.0
                        {
                            for j in 0..d {
                                r3_mut[j] += w3 * tmp[j];
                            }
                            s3 += w3 * w3;
                        }
                    }
                    if s1 > 0.0 {
                        let inv = 1.0 / s1.sqrt();
                        for val in r1.iter_mut() {
                            *val *= inv;
                        }
                    }
                    if s2 > 0.0 {
                        let inv = 1.0 / s2.sqrt();
                        for val in r2.iter_mut() {
                            *val *= inv;
                        }
                    }
                    if let Some(r3_mut) = r3
                        && s3 > 0.0
                    {
                        let inv = 1.0 / s3.sqrt();
                        for val in r3_mut.iter_mut() {
                            *val *= inv;
                        }
                    }
                };

            if has_w3 {
                u1.par_chunks_mut(d)
                    .zip(u2_base.par_chunks_mut(d))
                    .zip(u3_base.par_chunks_mut(d))
                    .enumerate()
                    .for_each(|(loc_i, ((r1, r2), r3))| encode_row(loc_i, r1, r2, Some(r3)));
            } else {
                u1.par_chunks_mut(d)
                    .zip(u2_base.par_chunks_mut(d))
                    .enumerate()
                    .for_each(|(loc_i, (r1, r2))| encode_row(loc_i, r1, r2, None));
            }
        }
    }

    // Center U1, U2_base, U3_base using stage means so sparse absent keys become exact bipolar (-mean)!
    let (m1_owned, m2_owned, m3_owned);
    let (m1_ref, m2_ref, m3_ref): (&[f32], &[f32], Option<&[f32]>) =
        if let Some(out_means) = fit_means_out {
            m1_owned = col_means_f32(&u1, n, d);
            m2_owned = col_means_f32(&u2_base, n, d);
            m3_owned = if has_w3 {
                Some(col_means_f32(&u3_base, n, d))
            } else {
                None
            };
            out_means.0 = m1_owned.clone();
            out_means.1 = m2_owned.clone();
            out_means.2 = m3_owned.clone();
            (&m1_owned, &m2_owned, m3_owned.as_deref())
        } else {
            (&stage.u1_mean, &stage.u2_mean, stage.u3_mean.as_deref())
        };

    subtract_mean_inplace(&mut u1, m1_ref, d);
    subtract_mean_inplace(&mut u2_base, m2_ref, d);
    if has_w3 && let Some(m3) = m3_ref {
        subtract_mean_inplace(&mut u3_base, m3, d);
    }

    // Optional FWHT nonlinear cosine mix
    let mut u_nl = if cfg.use_nonlinear_mix {
        let norm_scale = 1.0 / (if has_w3 { 3.0f32 } else { 2.0f32 }).sqrt();
        let mut z = vec![0.0f32; n * d];
        z.par_chunks_mut(d).enumerate().for_each(|(i, z_row)| {
            let r1 = &u1[i * d..(i + 1) * d];
            let r2 = &u2_base[i * d..(i + 1) * d];
            if has_w3 {
                let r3 = &u3_base[i * d..(i + 1) * d];
                for j in 0..d {
                    z_row[j] = (r1[j] + r2[j] + r3[j]) * norm_scale * stage.mix_s1[j];
                }
            } else {
                for j in 0..d {
                    z_row[j] = (r1[j] + r2[j]) * norm_scale * stage.mix_s1[j];
                }
            }
        });
        fwht_rows_inplace(&mut z, d);
        let sqrt2 = std::f32::consts::SQRT_2;
        let gamma = stage.mix_gamma;
        z.par_chunks_mut(d).for_each(|z_row| {
            for ((dst, &s2), &phase) in z_row
                .iter_mut()
                .zip(stage.mix_s2.iter())
                .zip(stage.mix_phase.iter())
            {
                let mixed = *dst * s2;
                *dst = sqrt2 * (gamma * mixed + phase).cos();
            }
        });
        z
    } else {
        Vec::new()
    };

    // Assemble final feature matrix H (f64): [U1, U2, (U3), (U_nl), (X_skip), (X_hash_512), 1.0]
    let k_skip = if cfg.use_linear_skip {
        stage.skip_keys.len()
    } else {
        0
    };
    let use_wide_hash = !preproc.is_tabular && preproc.key_idf.len() > 64;
    let d_hash = if use_wide_hash { 512 } else { 0 };
    let d_tot = 2 * d
        + if has_w3 { d } else { 0 }
        + if cfg.use_nonlinear_mix { d } else { 0 }
        + k_skip
        + d_hash
        + 1;

    let skip_tab_cols: Vec<Option<usize>> = if k_skip > 0 && preproc.is_tabular {
        let k2c: HashMap<&str, usize> = preproc
            .tabular_keys
            .iter()
            .enumerate()
            .map(|(idx, k)| (k.as_str(), idx))
            .collect();
        stage
            .skip_keys
            .iter()
            .map(|k| k2c.get(k.as_str()).copied())
            .collect()
    } else {
        Vec::new()
    };
    let skip_key_pos: HashMap<&str, usize> = stage
        .skip_keys
        .iter()
        .enumerate()
        .map(|(pos, k)| (k.as_str(), pos))
        .collect();
    let skip_scale = ((d as f64) / (k_skip.max(1) as f64)).sqrt();
    let hash_seed = seed_offset.wrapping_mul(0x517C_C1B7_2722_0A95);

    let mut out = vec![0.0f64; n * d_tot];
    out.par_chunks_mut(d_tot)
        .enumerate()
        .for_each(|(loc_i, dst)| {
            let r1 = &u1[loc_i * d..(loc_i + 1) * d];
            let r2 = &u2_base[loc_i * d..(loc_i + 1) * d];
            let mut off = 0usize;

            // U1
            for j in 0..d {
                dst[off + j] = f64::from(r1[j]);
            }
            off += d;

            // U2 = U2_base * roll(U2_base, 1)
            for j in 0..d {
                dst[off + j] = f64::from(r2[j] * r2[(j + d - 1) % d]);
            }
            off += d;

            // Optional U3 = U3_base * roll(1) * roll(3)
            if has_w3 {
                let r3 = &u3_base[loc_i * d..(loc_i + 1) * d];
                for j in 0..d {
                    dst[off + j] = f64::from(r3[j] * r3[(j + d - 1) % d] * r3[(j + d - 3) % d]);
                }
                off += d;
            }

            // Optional U_nl
            if cfg.use_nonlinear_mix {
                let rnl = &u_nl[loc_i * d..(loc_i + 1) * d];
                for j in 0..d {
                    dst[off + j] = f64::from(rnl[j]);
                }
                off += d;
            }

            // Optional Equal-Energy Gated Linear Skip-Connection
            if k_skip > 0 {
                match parsed {
                    ParsedDataset::Tabular { xq, n_cols, .. } => {
                        let row_i = start + loc_i;
                        for (pos, col_opt) in skip_tab_cols.iter().enumerate() {
                            if let Some(col_idx) = col_opt {
                                let c = f64::from(xq[row_i * n_cols + *col_idx]);
                                dst[off + pos] = (c / (1.0 + 0.02 * c * c).sqrt()) * skip_scale;
                            }
                        }
                    }
                    ParsedDataset::Unstructured(recs) => {
                        for (k, v) in &recs[start + loc_i] {
                            if let AtomValue::Num(fv) = v
                                && let Some(&pos) = skip_key_pos.get(k.as_str())
                            {
                                dst[off + pos] = (*fv / (1.0 + 0.02 * fv * fv).sqrt()) * skip_scale;
                            }
                        }
                    }
                }
                off += k_skip;
            }

            // Optional Wide Hashed Sparse IDF Channel for high-vocab unstructured data
            if use_wide_hash && let ParsedDataset::Unstructured(recs) = parsed {
                let mut w2 = 0.0f64;
                for (k, v) in &recs[start + loc_i] {
                    if let AtomValue::Sym(sym) = v
                        && preproc.key_df.get(k).copied().unwrap_or(0) >= 3
                    {
                        let iw = preproc.key_idf.get(k).copied().unwrap_or(1.0);
                        let mut combined = String::with_capacity(k.len() + sym.len() + 1);
                        combined.push_str(k);
                        combined.push('=');
                        combined.push_str(sym);
                        let h = stable_hash64(&combined) ^ hash_seed;
                        let bucket = (h as usize) & (d_hash - 1);
                        let sign = if ((h >> 12) & 1) == 0 { 1.0 } else { -1.0 };
                        dst[off + bucket] += sign * iw;
                        w2 += iw * iw;
                    }
                }
                if w2 > 0.0 {
                    let sc = ((d as f64) / w2).sqrt();
                    for j in 0..d_hash {
                        dst[off + j] *= sc;
                    }
                }
                off += d_hash;
            }

            // Bias column
            dst[off] = 1.0;
        });

    // Release temporary nonlinear buffer explicitly before returning Matrix
    u_nl.clear();
    Matrix::from_vec(n, d_tot, out)
}

fn col_means_f32(mat: &[f32], n: usize, d: usize) -> Vec<f32> {
    if n == 0 {
        return vec![0.0; d];
    }
    let mut acc = vec![0.0f64; d];
    for i in 0..n {
        let row = &mat[i * d..(i + 1) * d];
        for j in 0..d {
            acc[j] += f64::from(row[j]);
        }
    }
    let inv_n = 1.0 / (n as f64);
    acc.into_iter().map(|v| (v * inv_n) as f32).collect()
}

fn subtract_mean_inplace(mat: &mut [f32], mean: &[f32], d: usize) {
    if mean.len() != d {
        return;
    }
    mat.par_chunks_mut(d).for_each(|row| {
        for j in 0..d {
            row[j] -= mean[j];
        }
    });
}

/// Parallel Rayon cache-blocked symmetric Gram matrix `A^T * A` (exploits upper-triangle symmetry
/// for 2x fewer FLOPs and mirrors to full symmetric `Matrix`).
fn parallel_syrk_at_a(a: &Matrix) -> Matrix {
    let n = a.rows;
    let p = a.cols;
    if n == 0 || p == 0 {
        return Matrix::zeros(p, p);
    }

    const RB: usize = 64;
    let n_chunks = n.div_ceil(RB);
    let mut out: Vec<f64> = (0..n_chunks)
        .into_par_iter()
        .fold(
            || vec![0.0f64; p * p],
            |mut acc, chunk_idx| {
                let r_start = chunk_idx * RB;
                let r_end = (r_start + RB).min(n);
                for r in r_start..r_end {
                    let row = &a.data[r * p..(r + 1) * p];
                    for i in 0..p {
                        let ai = row[i];
                        if ai == 0.0 {
                            continue;
                        }
                        let acc_row = &mut acc[i * p + i..(i + 1) * p];
                        let src = &row[i..p];
                        for (dst, &aj) in acc_row.iter_mut().zip(src.iter()) {
                            *dst += ai * aj;
                        }
                    }
                }
                acc
            },
        )
        .reduce(
            || vec![0.0f64; p * p],
            |mut a_buf, b_buf| {
                for (dst, &src) in a_buf.iter_mut().zip(b_buf.iter()) {
                    *dst += src;
                }
                a_buf
            },
        );

    for i in 0..p {
        for j in (i + 1)..p {
            let v = out[i * p + j];
            out[j * p + i] = v;
        }
    }
    Matrix {
        rows: p,
        cols: p,
        data: out,
    }
}

/// Parallel Rayon cache-blocked matrix multiplication `A * B` for large dense stages (`H * V`).
pub(crate) fn parallel_matmul_tiled(a: &Matrix, b: &Matrix) -> OchreResult<Matrix> {
    if a.cols != b.rows {
        return Err(OchreError::MatmulDimensionMismatch {
            rows_a: a.rows,
            cols_a: a.cols,
            rows_b: b.rows,
            cols_b: b.cols,
        });
    }
    let m = a.rows;
    let k_dim = a.cols;
    let n = b.cols;
    let mut out = vec![0.0f64; m * n];
    const KB: usize = 64;
    const NB: usize = 128;

    out.par_chunks_mut(n).enumerate().for_each(|(r, out_row)| {
        let a_row = &a.data[r * k_dim..(r + 1) * k_dim];
        let mut k0 = 0;
        while k0 < k_dim {
            let k1 = (k0 + KB).min(k_dim);
            let mut j0 = 0;
            while j0 < n {
                let j1 = (j0 + NB).min(n);
                let out_tile = &mut out_row[j0..j1];
                for (k, &a_rk) in a_row[k0..k1].iter().enumerate() {
                    if a_rk == 0.0 {
                        continue;
                    }
                    let b_slice = &b.data[(k0 + k) * n + j0..(k0 + k) * n + j1];
                    for (dst, &b_kj) in out_tile.iter_mut().zip(b_slice.iter()) {
                        *dst += a_rk * b_kj;
                    }
                }
                j0 = j1;
            }
            k0 = k1;
        }
    });

    Matrix::from_vec(m, n, out)
}

/// Compute `(H^T W H, H^T (W * target), optional H_full)` using streaming chunks for `N > max_loo_samples`.
/// When `sample_weights` is `None`, computes unweighted `(H^T H, H^T target)`.
pub(crate) fn compute_stage_normal_eq(
    backend: &Backend<'_>,
    parsed: &ParsedDataset,
    preproc: &ResoHDPreproc,
    cfg: &ResoHDConfig,
    stage: &mut ResoHDStage,
    target: &Matrix,
    sample_weights: Option<&[f64]>,
) -> OchreResult<(Matrix, Matrix, Option<Matrix>)> {
    let n = parsed.n_rows();
    let is_cpu = matches!(backend, Backend::Cpu);
    if n <= cfg.max_loo_samples {
        let mut fitted_means = (Vec::new(), Vec::new(), None);
        let h_full =
            encode_stage_range(parsed, preproc, cfg, stage, 0, n, Some(&mut fitted_means))?;
        stage.u1_mean = fitted_means.0;
        stage.u2_mean = fitted_means.1;
        stage.u3_mean = fitted_means.2;
        let (hth, htr) = match sample_weights {
            None => (
                if is_cpu {
                    parallel_syrk_at_a(&h_full)
                } else {
                    backend.matmul_at_b(&h_full, &h_full)?
                },
                backend.matmul_at_b(&h_full, target)?,
            ),
            Some(w) => {
                let mut hw = h_full.clone();
                let d = hw.cols;
                hw.data.par_chunks_mut(d).enumerate().for_each(|(i, row)| {
                    let sw = w[i].sqrt();
                    for val in row.iter_mut() {
                        *val *= sw;
                    }
                });
                (
                    if is_cpu {
                        parallel_syrk_at_a(&hw)
                    } else {
                        backend.matmul_at_b(&hw, &hw)?
                    },
                    backend.matmul_at_b(&h_full, target)?,
                )
            }
        };
        return Ok((hth, htr, Some(h_full)));
    }

    // Streaming chunk accumulation for large N > max_loo_samples: O(D^2) RAM!
    let mut hth_acc: Option<Matrix> = None;
    let mut htr_acc: Option<Matrix> = None;
    let c = target.cols;
    let mut start = 0usize;
    let mut is_first = true;

    while start < n {
        let end = (start + cfg.chunk_size).min(n);
        let h_c = if is_first {
            let mut fitted_means = (Vec::new(), Vec::new(), None);
            let h = encode_stage_range(
                parsed,
                preproc,
                cfg,
                stage,
                start,
                end,
                Some(&mut fitted_means),
            )?;
            stage.u1_mean = fitted_means.0;
            stage.u2_mean = fitted_means.1;
            stage.u3_mean = fitted_means.2;
            is_first = false;
            h
        } else {
            encode_stage_range(parsed, preproc, cfg, stage, start, end, None)?
        };
        let t_slice = &target.data[start * c..end * c];
        let t_c = Matrix::from_slice(end - start, c, t_slice)?;

        let (c_hth, c_htr) = match sample_weights {
            None => (
                if is_cpu {
                    parallel_syrk_at_a(&h_c)
                } else {
                    backend.matmul_at_b(&h_c, &h_c)?
                },
                backend.matmul_at_b(&h_c, &t_c)?,
            ),
            Some(w) => {
                let mut hw = h_c.clone();
                let d = hw.cols;
                hw.data.par_chunks_mut(d).enumerate().for_each(|(i, row)| {
                    let sw = w[start + i].sqrt();
                    for val in row.iter_mut() {
                        *val *= sw;
                    }
                });
                (
                    if is_cpu {
                        parallel_syrk_at_a(&hw)
                    } else {
                        backend.matmul_at_b(&hw, &hw)?
                    },
                    backend.matmul_at_b(&h_c, &t_c)?,
                )
            }
        };

        match (&mut hth_acc, &mut htr_acc) {
            (Some(a), Some(b)) => {
                for (dst, &src) in a.data.iter_mut().zip(c_hth.data.iter()) {
                    *dst += src;
                }
                for (dst, &src) in b.data.iter_mut().zip(c_htr.data.iter()) {
                    *dst += src;
                }
            }
            _ => {
                hth_acc = Some(c_hth);
                htr_acc = Some(c_htr);
            }
        }
        start = end;
    }

    match (hth_acc, htr_acc) {
        (Some(hth), Some(htr)) => Ok((hth, htr, None)),
        _ => Err(OchreError::EmptyData),
    }
}

/// Predict stage contribution `H * W` in streaming chunks.
pub(crate) fn predict_stage(
    backend: &Backend<'_>,
    parsed: &ParsedDataset,
    preproc: &ResoHDPreproc,
    cfg: &ResoHDConfig,
    stage: &ResoHDStage,
) -> OchreResult<Matrix> {
    let n = parsed.n_rows();
    let c = stage.weights.cols;
    if n <= cfg.chunk_size {
        let h = encode_stage_range(parsed, preproc, cfg, stage, 0, n, None)?;
        return backend.matmul(&h, &stage.weights);
    }
    let mut out = vec![0.0f64; n * c];
    let mut start = 0usize;
    while start < n {
        let end = (start + cfg.chunk_size).min(n);
        let h_c = encode_stage_range(parsed, preproc, cfg, stage, start, end, None)?;
        let p_c = backend.matmul(&h_c, &stage.weights)?;
        out[start * c..end * c].copy_from_slice(&p_c.data);
        start = end;
    }
    Matrix::from_vec(n, c, out)
}

/// Spectral decomposition `HtH = V diag(evals) V^T` and projection `g = V^T Htr`.
/// Normalizes `HtH` by its maximum diagonal magnitude and applies escalating tiny diagonal
/// jitter on retry so `tql2` converges reliably even on large near-collinear Gram matrices.
pub(crate) fn eig_ridge_prepare(
    backend: &Backend<'_>,
    hth: &Matrix,
    htr: &Matrix,
) -> OchreResult<(Vec<f64>, Matrix, Matrix)> {
    let p = hth.rows;
    let mut max_diag = 0.0f64;
    for i in 0..p {
        let v = hth.data[i * p + i];
        if v.is_finite() && v.abs() > max_diag {
            max_diag = v.abs();
        }
    }
    let scale = max_diag.max(1.0);
    let inv_scale = 1.0 / scale;

    let mut last_err = None;
    let mut eig_opt = None;
    for &jitter in &[0.0, 1e-10, 1e-8, 1e-6, 1e-4] {
        let mut sym = Matrix::zeros(p, p);
        for i in 0..p {
            for j in i..p {
                let v = 0.5 * (hth.data[i * p + j] + hth.data[j * p + i]) * inv_scale;
                sym.data[i * p + j] = v;
                sym.data[j * p + i] = v;
            }
            if jitter > 0.0 {
                sym.data[i * p + i] += jitter;
            }
        }
        match cpu_small_sym_eig_svd(&sym) {
            Ok(res) => {
                eig_opt = Some((res, jitter));
                break;
            }
            Err(err) => {
                last_err = Some(err);
            }
        }
    }

    let (eig, used_jitter) = match eig_opt {
        Some(pair) => pair,
        None => {
            return Err(last_err.unwrap_or_else(|| {
                OchreError::InvalidParameter(
                    "Symmetric eigendecomposition failed to converge (´；ω；`)".to_string(),
                )
            }));
        }
    };

    let evals: Vec<f64> = eig
        .eigenvalues
        .into_iter()
        .map(|v| ((v - used_jitter) * scale).max(0.0))
        .collect();
    let g = backend.matmul_at_b(&eig.eigenvectors, htr)?;
    Ok((evals, eig.eigenvectors, g))
}

/// Reconstruct ridge weight matrix `W = V * (diag(inv_e) * g)`.
pub(crate) fn build_ridge_weights(
    backend: &Backend<'_>,
    evecs: &Matrix,
    inv_e: &[f64],
    g: &Matrix,
) -> OchreResult<Matrix> {
    let d = g.rows;
    let c = g.cols;
    let mut scaled = vec![0.0f64; d * c];
    for i in 0..d {
        let ie = inv_e[i];
        for j in 0..c {
            scaled[i * c + j] = ie * g.data[i * c + j];
        }
    }
    let scaled_mat = Matrix::from_vec(d, c, scaled)?;
    backend.matmul(evecs, &scaled_mat)
}

/// Geometric space `geomspace(start, stop, num)`.
pub(crate) fn geomspace(start: f64, stop: f64, num: usize) -> Vec<f64> {
    if num <= 1 {
        return vec![start];
    }
    let log_s = start.ln();
    let log_e = stop.ln();
    (0..num)
        .map(|i| (log_s + (log_e - log_s) * (i as f64) / ((num - 1) as f64)).exp())
        .collect()
}
