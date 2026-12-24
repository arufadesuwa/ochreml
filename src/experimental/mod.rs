// OchreML Experimental Algorithms Module (＾▽＾)
// WARNING: Experimental research estimators available exclusively in OchreML v1.0.1a5.
// Implements ResoHD v3.2 (Resonant Boosted Hyperdimensional Machine) and
// EntroSketch (Linear-Time Multi-Order Byte/Entropy Context-Sketch Learner) in pure Rust (*≧ω≦*).

pub mod entrosketch;
pub mod resohd;
pub mod resohd_core;

#[cfg(feature = "python")]
pub mod py_bindings;

use crate::dit_io::{ByteReader, write_bool, write_f64, write_f64_vec, write_usize};
use crate::error::OchreResult;

/// Additive `.dit` binary tags for experimental v1.0.1a5 estimators.
pub const TAG_RESOHD_CLASSIFIER: u8 = 130;
pub const TAG_RESOHD_REGRESSOR: u8 = 131;
pub const TAG_ENTROSKETCH_CLASSIFIER: u8 = 132;
pub const TAG_ENTROSKETCH_ANOMALY: u8 = 133;

pub use entrosketch::{
    ByteContextSketch, EntroSketchAnomalyDetector, EntroSketchClassifier, NumericQuantileByteCodec,
    encode_signal_to_bytes,
};
pub use resohd::{ResoHDClassifier, ResoHDRegressor};

/// Schema-free atomic value extracted from arbitrary records (tabular, JSON, sets, text, bytes).
#[derive(Debug, Clone, PartialEq)]
pub enum AtomValue {
    Num(f64),
    Sym(String),
}

/// One schema-free record consisting of `(key, value)` atoms.
pub type AtomRecord = Vec<(String, AtomValue)>;

/// Deterministic 64-bit SplitMix64 mixing finalizer (zero external crate deps).
#[inline(always)]
pub(crate) fn mix64(mut z: u64) -> u64 {
    z = z.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Deterministic 64-bit string hash (FNV-1a + SplitMix64 avalanche).
#[inline]
pub(crate) fn stable_hash64(text: &str) -> u64 {
    let mut h: u64 = 0xCBF2_9CE4_8422_2325;
    for &b in text.as_bytes() {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01B3);
    }
    mix64(h)
}

/// Deterministic fast SplitMix64 PRNG for reproducible hypervectors and RFF projections.
#[derive(Debug, Clone)]
pub(crate) struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    #[inline]
    pub fn new(seed: u64) -> Self {
        Self {
            state: seed.wrapping_add(0x9E37_79B9_7F4A_7C15),
        }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform float in `(0, 1)`.
    #[inline]
    pub fn next_f64_open(&mut self) -> f64 {
        let bits = self.next_u64() >> 11;
        ((bits as f64) + 0.5) * (1.0 / ((1u64 << 53) as f64))
    }

    /// Uniform bipolar sign in `{-1.0, +1.0}`.
    #[inline]
    pub fn next_sign_f32(&mut self) -> f32 {
        if (self.next_u64() & 1) == 0 {
            -1.0
        } else {
            1.0
        }
    }

    /// Standard normal `N(0, 1)` sample via Box-Muller transform.
    #[inline]
    pub fn next_normal_f64(&mut self) -> f64 {
        let u1 = self.next_f64_open().max(1e-15);
        let u2 = self.next_f64_open();
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    }
}

/// Acklam's rational approximation for the inverse standard normal CDF (`ndtri`),
/// accurate to `< 1.15e-9` across `(0, 1)` with zero external dependencies.
pub(crate) fn ndtri(p_in: f64) -> f64 {
    let p = p_in.clamp(1e-12, 1.0 - 1e-12);
    #[allow(clippy::excessive_precision)]
    const A: [f64; 6] = [
        -3.969683028665376e+01,
        2.209460984245205e+02,
        -2.759285104469687e+02,
        1.383577518672690e+02,
        -3.066479806614716e+01,
        2.506628277459239e+00,
    ];
    const B: [f64; 5] = [
        -5.447609879822406e+01,
        1.615858368580409e+02,
        -1.556989798598866e+02,
        6.680131188771972e+01,
        -1.328068155288572e+01,
    ];
    const C: [f64; 6] = [
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e+00,
        -2.549732539343734e+00,
        4.374664141464968e+00,
        2.938163982698783e+00,
    ];
    const D: [f64; 4] = [
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e+00,
        3.754408661907416e+00,
    ];
    const P_LOW: f64 = 0.02425;
    const P_HIGH: f64 = 1.0 - P_LOW;

    if p < P_LOW {
        let q = (-2.0 * p.ln()).sqrt();
        let num = (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q) + C[5];
        let den = ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q) + 1.0;
        num / den
    } else if p <= P_HIGH {
        let q = p - 0.5;
        let r = q * q;
        let num = (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q;
        let den = (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r) + 1.0;
        num / den
    } else {
        let q = (-2.0 * (1.0 - p).ln()).sqrt();
        let num = (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q) + C[5];
        let den = ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q) + 1.0;
        -(num / den)
    }
}

/// Piecewise linear interpolation `interp(x, xs, ys)` with clamped endpoints (`xs` sorted ascending).
#[inline]
pub(crate) fn interp_clamped(x: f64, xs: &[f64], ys: &[f64]) -> f64 {
    if xs.is_empty() || ys.is_empty() {
        return 0.0;
    }
    if x <= xs[0] {
        return ys[0];
    }
    let last = xs.len() - 1;
    if x >= xs[last] {
        return ys[last];
    }
    let idx = xs.partition_point(|&v| v < x);
    let i0 = idx.saturating_sub(1);
    let i1 = idx.min(last);
    if i0 == i1 {
        return ys[i0];
    }
    let denom = xs[i1] - xs[i0];
    if denom <= 1e-18 {
        return ys[i0];
    }
    let t = (x - xs[i0]) / denom;
    ys[i0] + t * (ys[i1] - ys[i0])
}

/// Compact 64-knot empirical quantile -> standard normal mapper (skew & outlier invariant!).
#[derive(Debug, Clone)]
pub struct QuantileNormal1D {
    pub xs: Vec<f64>,
    pub ys: Vec<f64>,
    pub is_const: bool,
}

impl QuantileNormal1D {
    /// Fit a `n_knots`-knot empirical Quantile-Normal transform on finite values.
    pub fn fit(values: &[f64], n_knots: usize) -> Self {
        let mut finite: Vec<f64> = values.iter().copied().filter(|v| v.is_finite()).collect();
        if finite.len() < 8 {
            return Self {
                xs: vec![0.0, 1.0],
                ys: vec![0.0, 0.0],
                is_const: true,
            };
        }
        finite.sort_by(|a, b| a.total_cmp(b));
        let n = finite.len();
        let knots = n_knots.max(4);
        let mut raw_x = Vec::with_capacity(knots);
        for i in 0..knots {
            let q = 0.002 + (0.996 * (i as f64)) / ((knots - 1) as f64);
            let pos = q * ((n - 1) as f64);
            let lo = (pos.floor() as usize).min(n - 1);
            let hi = (lo + 1).min(n - 1);
            let frac = pos - (lo as f64);
            raw_x.push(finite[lo] + frac * (finite[hi] - finite[lo]));
        }

        // Deduplicate ties cleanly (essential for zero-inflated or binary columns).
        let mut uniq_x: Vec<f64> = Vec::with_capacity(knots);
        for x in raw_x {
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
                ys: vec![0.0, 0.0],
                is_const: true,
            };
        }

        // Midpoint empirical CDF mapped through Acklam's ndtri.
        let mut ys = Vec::with_capacity(uniq_x.len());
        let inv_n = 1.0 / (n as f64);
        for &xk in &uniq_x {
            let p_l = finite.partition_point(|&v| v < xk) as f64;
            let p_r = finite.partition_point(|&v| v <= xk) as f64;
            let mid_p = (0.5 * (p_l + p_r) * inv_n).clamp(0.002, 0.998);
            ys.push(ndtri(mid_p));
        }

        // Standardize knots to zero mean and unit variance for balanced feature energy.
        let mean = ys.iter().sum::<f64>() / (ys.len() as f64);
        let var = ys.iter().map(|&v| (v - mean).powi(2)).sum::<f64>() / (ys.len() as f64);
        let sd = var.sqrt();
        if sd > 1e-6 {
            for v in &mut ys {
                *v = (*v - mean) / sd;
            }
        }

        Self {
            xs: uniq_x,
            ys,
            is_const: false,
        }
    }

    #[inline]
    pub fn transform_scalar(&self, val: f64) -> f64 {
        if self.is_const || !val.is_finite() {
            return 0.0;
        }
        interp_clamped(val, &self.xs, &self.ys)
    }

    pub fn write_to(&self, buf: &mut Vec<u8>) {
        write_bool(buf, self.is_const);
        write_f64_vec(buf, &self.xs);
        write_f64_vec(buf, &self.ys);
    }

    pub fn read_from(reader: &mut ByteReader<'_>) -> OchreResult<Self> {
        let is_const = reader.read_bool()?;
        let xs = reader.read_f64_vec()?;
        let ys = reader.read_f64_vec()?;
        Ok(Self { xs, ys, is_const })
    }
}

/// Write a `Vec<u32>` in little-endian format into a `.dit` buffer.
pub(crate) fn write_u32_vec(buf: &mut Vec<u8>, v: &[u32]) {
    write_usize(buf, v.len());
    buf.reserve(v.len() * 4);
    for &x in v {
        buf.extend_from_slice(&x.to_le_bytes());
    }
}

/// Read a little-endian `Vec<u32>` from a `.dit` `ByteReader`.
pub(crate) fn read_u32_vec(reader: &mut ByteReader<'_>) -> OchreResult<Vec<u32>> {
    let len = reader.read_usize()?;
    let byte_len = len
        .checked_mul(4)
        .ok_or(crate::error::OchreError::CorruptedDitFile)?;
    let bytes = reader.read_exact(byte_len)?;
    let (chunks, _) = bytes.as_chunks::<4>();
    let mut out = Vec::with_capacity(len);
    for &c in chunks {
        out.push(u32::from_le_bytes(c));
    }
    Ok(out)
}

/// Write a `HashMap<String, f64>` deterministically (sorted by key) into a `.dit` buffer.
pub(crate) fn write_str_f64_map(buf: &mut Vec<u8>, map: &std::collections::HashMap<String, f64>) {
    let mut pairs: Vec<(&String, &f64)> = map.iter().collect();
    pairs.sort_by(|a, b| a.0.cmp(b.0));
    write_usize(buf, pairs.len());
    for (k, &v) in pairs {
        crate::dit_io::write_str(buf, k);
        write_f64(buf, v);
    }
}

/// Read a `HashMap<String, f64>` from a `.dit` `ByteReader`.
pub(crate) fn read_str_f64_map(
    reader: &mut ByteReader<'_>,
) -> OchreResult<std::collections::HashMap<String, f64>> {
    let len = reader.read_usize()?;
    let mut map = std::collections::HashMap::with_capacity(len);
    for _ in 0..len {
        let k = reader.read_str()?;
        let v = reader.read_f64()?;
        map.insert(k, v);
    }
    Ok(map)
}
