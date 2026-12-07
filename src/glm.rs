// OchreML Robust & Generalized Linear Models (*≧ω≦*)
// Implements HuberRegressor, QuantileRegressor, PoissonRegressor, GammaRegressor, and TweedieRegressor
// with hardware-accelerated L-BFGS / IRLS+CD solvers and .dit persistence.

use crate::backend::{Backend, get_backend};
use crate::device::{DeviceType, parse_device, resolve_loaded_device};
use crate::dit_io::{
    ByteReader, check_magic_and_tag, write_bool, write_f64, write_header, write_opt_f64_vec,
    write_opt_str, write_opt_usize, write_str, write_usize,
};
use crate::error::{OchreError, OchreResult};
use crate::linear_regression::{dot_unrolled, predict_linear_1d};
use crate::logistic_regression::validate_sample_weights;
use crate::matrix::{Matrix, r2_score, solve_cholesky};
#[cfg(feature = "python")]
use crate::preprocessing::py_helpers::{
    buffer_to_f64_1d, buffer_to_pooled_matrix, f64_slice_to_pybytes,
};
use crate::primitives::ElementwiseOp;
use crate::primitives::stats_ops::apply_scalar_op;
#[cfg(feature = "python")]
use crate::pymethods_with_dit;
#[cfg(feature = "python")]
use pyo3::buffer::PyBuffer;
#[cfg(feature = "python")]
use pyo3::prelude::*;
use rayon::prelude::*;

pub const TAG_HUBER_REGRESSOR: u8 = 49;
pub const TAG_QUANTILE_REGRESSOR: u8 = 50;
pub const TAG_POISSON_REGRESSOR: u8 = 51;
pub const TAG_GAMMA_REGRESSOR: u8 = 52;
pub const TAG_TWEEDIE_REGRESSOR: u8 = 53;

const LBFGS_HISTORY: usize = 10;
const SMALL_MATRIX_GPU_THRESHOLD: usize = 262_144;
const SMALL_VEC_GPU_THRESHOLD: usize = 16_384;
const FUSED_PAR_THRESHOLD: usize = 4096;
const FUSED_CHUNK_ROWS: usize = 1024;

#[inline(always)]
fn axpy_add_unrolled(dst: &mut [f64], src: &[f64], scale: f64) {
    let (d_chunks, d_rem) = dst.as_chunks_mut::<4>();
    let (s_chunks, s_rem) = src.as_chunks::<4>();
    for (dc, sc) in d_chunks.iter_mut().zip(s_chunks.iter()) {
        dc[0] += scale * sc[0];
        dc[1] += scale * sc[1];
        dc[2] += scale * sc[2];
        dc[3] += scale * sc[3];
    }
    for (dj, &sj) in d_rem.iter_mut().zip(s_rem.iter()) {
        *dj += scale * sj;
    }
}

const GLM_TILE_ROWS: usize = 64;
const GLM_IRLS_CHUNK_ROWS: usize = 4096;

#[inline(always)]
fn dot64(a: &[f64; GLM_TILE_ROWS], b: &[f64; GLM_TILE_ROWS]) -> f64 {
    let mut acc = [0.0f64; 4];
    for chunk in 0..16 {
        let base = chunk * 4;
        for lane in 0..4 {
            acc[lane] += a[base + lane] * b[base + lane];
        }
    }
    (acc[0] + acc[1]) + (acc[2] + acc[3])
}

#[inline(always)]
fn dot64_1x4(
    a: &[f64; GLM_TILE_ROWS],
    b0: &[f64; GLM_TILE_ROWS],
    b1: &[f64; GLM_TILE_ROWS],
    b2: &[f64; GLM_TILE_ROWS],
    b3: &[f64; GLM_TILE_ROWS],
) -> (f64, f64, f64, f64) {
    let mut acc0 = [0.0f64; 4];
    let mut acc1 = [0.0f64; 4];
    let mut acc2 = [0.0f64; 4];
    let mut acc3 = [0.0f64; 4];
    for chunk in 0..16 {
        let base = chunk * 4;
        for lane in 0..4 {
            let ai = a[base + lane];
            acc0[lane] += ai * b0[base + lane];
            acc1[lane] += ai * b1[base + lane];
            acc2[lane] += ai * b2[base + lane];
            acc3[lane] += ai * b3[base + lane];
        }
    }
    (
        (acc0[0] + acc0[1]) + (acc0[2] + acc0[3]),
        (acc1[0] + acc1[1]) + (acc1[2] + acc1[3]),
        (acc2[0] + acc2[1]) + (acc2[2] + acc2[3]),
        (acc3[0] + acc3[1]) + (acc3[2] + acc3[3]),
    )
}

#[inline(always)]
fn dot64_2x4(
    a0: &[f64; GLM_TILE_ROWS],
    a1: &[f64; GLM_TILE_ROWS],
    b0: &[f64; GLM_TILE_ROWS],
    b1: &[f64; GLM_TILE_ROWS],
    b2: &[f64; GLM_TILE_ROWS],
    b3: &[f64; GLM_TILE_ROWS],
) -> ([f64; 4], [f64; 4]) {
    let mut acc00 = [0.0f64; 4];
    let mut acc01 = [0.0f64; 4];
    let mut acc02 = [0.0f64; 4];
    let mut acc03 = [0.0f64; 4];
    let mut acc10 = [0.0f64; 4];
    let mut acc11 = [0.0f64; 4];
    let mut acc12 = [0.0f64; 4];
    let mut acc13 = [0.0f64; 4];
    for chunk in 0..16 {
        let base = chunk * 4;
        for lane in 0..4 {
            let v_a0 = a0[base + lane];
            let v_a1 = a1[base + lane];
            let v_b0 = b0[base + lane];
            let v_b1 = b1[base + lane];
            let v_b2 = b2[base + lane];
            let v_b3 = b3[base + lane];
            acc00[lane] += v_a0 * v_b0;
            acc01[lane] += v_a0 * v_b1;
            acc02[lane] += v_a0 * v_b2;
            acc03[lane] += v_a0 * v_b3;
            acc10[lane] += v_a1 * v_b0;
            acc11[lane] += v_a1 * v_b1;
            acc12[lane] += v_a1 * v_b2;
            acc13[lane] += v_a1 * v_b3;
        }
    }
    (
        [
            (acc00[0] + acc00[1]) + (acc00[2] + acc00[3]),
            (acc01[0] + acc01[1]) + (acc01[2] + acc01[3]),
            (acc02[0] + acc02[1]) + (acc02[2] + acc02[3]),
            (acc03[0] + acc03[1]) + (acc03[2] + acc03[3]),
        ],
        [
            (acc10[0] + acc10[1]) + (acc10[2] + acc10[3]),
            (acc11[0] + acc11[1]) + (acc11[2] + acc11[3]),
            (acc12[0] + acc12[1]) + (acc12[2] + acc12[3]),
            (acc13[0] + acc13[1]) + (acc13[2] + acc13[3]),
        ],
    )
}

#[inline]
fn accumulate_gram_upper_64(u_t: &[[f64; GLM_TILE_ROWS]], gram: &mut [f64], dim: usize) {
    let mut j = 0;
    while j + 2 <= dim {
        let uj0 = &u_t[j];
        let uj1 = &u_t[j + 1];
        let off0 = j * dim;
        let off1 = (j + 1) * dim;
        gram[off0 + j] += dot64(uj0, uj0);
        gram[off0 + j + 1] += dot64(uj0, uj1);
        gram[off1 + j + 1] += dot64(uj1, uj1);

        let mut k = j + 2;
        while k + 4 <= dim {
            let (r0, r1) = dot64_2x4(uj0, uj1, &u_t[k], &u_t[k + 1], &u_t[k + 2], &u_t[k + 3]);
            gram[off0 + k] += r0[0];
            gram[off0 + k + 1] += r0[1];
            gram[off0 + k + 2] += r0[2];
            gram[off0 + k + 3] += r0[3];
            gram[off1 + k] += r1[0];
            gram[off1 + k + 1] += r1[1];
            gram[off1 + k + 2] += r1[2];
            gram[off1 + k + 3] += r1[3];
            k += 4;
        }
        while k < dim {
            gram[off0 + k] += dot64(uj0, &u_t[k]);
            gram[off1 + k] += dot64(uj1, &u_t[k]);
            k += 1;
        }
        j += 2;
    }
    while j < dim {
        let uj = &u_t[j];
        let row_off = j * dim;
        let mut k = j;
        while k + 4 <= dim {
            let (s0, s1, s2, s3) = dot64_1x4(uj, &u_t[k], &u_t[k + 1], &u_t[k + 2], &u_t[k + 3]);
            gram[row_off + k] += s0;
            gram[row_off + k + 1] += s1;
            gram[row_off + k + 2] += s2;
            gram[row_off + k + 3] += s3;
            k += 4;
        }
        while k < dim {
            gram[row_off + k] += dot64(uj, &u_t[k]);
            k += 1;
        }
        j += 1;
    }
}

#[inline]
fn mirror_upper_to_lower_slice(mat: &mut [f64], dim: usize) {
    for j in 0..dim {
        for k in (j + 1)..dim {
            mat[k * dim + j] = mat[j * dim + k];
        }
    }
}

fn median_in_place(buf: &mut [f64]) -> f64 {
    let n = buf.len();
    if n == 0 {
        return 0.0;
    }
    let mid = n / 2;
    let (_, med_hi, left) = buf.select_nth_unstable_by(mid, |a, b| a.total_cmp(b));
    if n % 2 == 1 {
        *med_hi
    } else {
        let med_lo = left.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        0.5 * (med_lo + *med_hi)
    }
}

#[inline]
fn effective_backend<'a>(device: &'a DeviceType, rows: usize, cols: usize) -> Backend<'a> {
    if rows.saturating_mul(cols) < SMALL_MATRIX_GPU_THRESHOLD {
        Backend::Cpu
    } else {
        get_backend(device)
    }
}

fn validate_fit_inputs(x: &Matrix, y: &[f64], sample_weight: Option<&[f64]>) -> OchreResult<()> {
    if x.rows == 0 || x.cols == 0 {
        return Err(OchreError::EmptyData);
    }
    if x.rows != y.len() {
        return Err(OchreError::LengthMismatch {
            features: x.rows,
            targets: y.len(),
        });
    }
    for &v in &x.data {
        if !v.is_finite() {
            return Err(OchreError::InvalidParameter(
                "Input feature matrix X contains NaN or Inf".to_string(),
            ));
        }
    }
    for &v in y {
        if !v.is_finite() {
            return Err(OchreError::InvalidParameter(
                "Target vector y contains NaN or Inf".to_string(),
            ));
        }
    }
    validate_sample_weights(sample_weight, x.rows)?;
    Ok(())
}

const PREDICT_GPU_THRESHOLD: usize = 2_000_000;

fn validate_predict_shape(x: &Matrix, expected_features: Option<usize>) -> OchreResult<()> {
    let expected = expected_features.ok_or(OchreError::NotFitted)?;
    if x.rows == 0 || x.cols == 0 {
        return Err(OchreError::EmptyData);
    }
    if x.cols != expected {
        return Err(OchreError::FeatureCountMismatch {
            features: x.cols,
            expected,
        });
    }
    Ok(())
}

#[inline(always)]
fn dot_4rows_unrolled(
    r0: &[f64],
    r1: &[f64],
    r2: &[f64],
    r3: &[f64],
    w: &[f64],
) -> (f64, f64, f64, f64) {
    let d = w.len();
    let (w_chunks, w_tail) = w.as_chunks::<4>();
    let (r0_chunks, r0_tail) = r0[..d].as_chunks::<4>();
    let (r1_chunks, r1_tail) = r1[..d].as_chunks::<4>();
    let (r2_chunks, r2_tail) = r2[..d].as_chunks::<4>();
    let (r3_chunks, r3_tail) = r3[..d].as_chunks::<4>();

    let mut acc0 = [0.0f64; 4];
    let mut acc1 = [0.0f64; 4];
    let mut acc2 = [0.0f64; 4];
    let mut acc3 = [0.0f64; 4];

    for ((((&wc, &c0), &c1), &c2), &c3) in w_chunks
        .iter()
        .zip(r0_chunks.iter())
        .zip(r1_chunks.iter())
        .zip(r2_chunks.iter())
        .zip(r3_chunks.iter())
    {
        for lane in 0..4 {
            acc0[lane] += c0[lane] * wc[lane];
            acc1[lane] += c1[lane] * wc[lane];
            acc2[lane] += c2[lane] * wc[lane];
            acc3[lane] += c3[lane] * wc[lane];
        }
    }

    let mut t0 = 0.0;
    let mut t1 = 0.0;
    let mut t2 = 0.0;
    let mut t3 = 0.0;
    for j in 0..w_tail.len() {
        let wv = w_tail[j];
        t0 += r0_tail[j] * wv;
        t1 += r1_tail[j] * wv;
        t2 += r2_tail[j] * wv;
        t3 += r3_tail[j] * wv;
    }

    (
        (acc0[0] + acc0[1]) + (acc0[2] + acc0[3]) + t0,
        (acc1[0] + acc1[1]) + (acc1[2] + acc1[3]) + t1,
        (acc2[0] + acc2[1]) + (acc2[2] + acc2[3]) + t2,
        (acc3[0] + acc3[1]) + (acc3[2] + acc3[3]) + t3,
    )
}

#[inline]
fn predict_chunk_cpu(
    x_chunk: &[f64],
    w: &[f64],
    b: f64,
    apply_exp: bool,
    out_chunk: &mut [f64],
) -> bool {
    let d = w.len();
    let rows = out_chunk.len();
    let mut r = 0usize;
    while r + 4 <= rows {
        let base = r * d;
        let (d0, d1, d2, d3) = dot_4rows_unrolled(
            &x_chunk[base..base + d],
            &x_chunk[base + d..base + 2 * d],
            &x_chunk[base + 2 * d..base + 3 * d],
            &x_chunk[base + 3 * d..base + 4 * d],
            w,
        );
        let e0 = b + d0;
        let e1 = b + d1;
        let e2 = b + d2;
        let e3 = b + d3;
        // Fused NaN/Inf check: for finite weights, any non-finite X entry yields NaN or Inf here.
        if !e0.is_finite() || !e1.is_finite() || !e2.is_finite() || !e3.is_finite() {
            return false;
        }
        if apply_exp {
            out_chunk[r] = e0.exp();
            out_chunk[r + 1] = e1.exp();
            out_chunk[r + 2] = e2.exp();
            out_chunk[r + 3] = e3.exp();
        } else {
            out_chunk[r] = e0;
            out_chunk[r + 1] = e1;
            out_chunk[r + 2] = e2;
            out_chunk[r + 3] = e3;
        }
        r += 4;
    }
    while r < rows {
        let row = &x_chunk[r * d..(r + 1) * d];
        let e = b + dot_unrolled(row, w);
        if !e.is_finite() {
            return false;
        }
        out_chunk[r] = if apply_exp { e.exp() } else { e };
        r += 1;
    }
    true
}

fn predict_glm_fused(
    device: &DeviceType,
    x: &Matrix,
    coef: &[f64],
    intercept: f64,
    apply_exp: bool,
) -> OchreResult<Vec<f64>> {
    let n = x.rows;
    let d = x.cols;
    if d != coef.len() {
        return Err(OchreError::FeatureCountMismatch {
            features: d,
            expected: coef.len(),
        });
    }

    let backend = if n.saturating_mul(d) < PREDICT_GPU_THRESHOLD {
        Backend::Cpu
    } else {
        get_backend(device)
    };

    if matches!(backend, Backend::Cpu) {
        let mut out = vec![0.0; n];
        if n >= 1024 && n.saturating_mul(d) >= 8_192 {
            let ok = std::sync::atomic::AtomicBool::new(true);
            out.par_chunks_mut(512)
                .zip(x.data.par_chunks(512 * d))
                .for_each(|(out_c, x_c)| {
                    if ok.load(std::sync::atomic::Ordering::Relaxed)
                        && !predict_chunk_cpu(x_c, coef, intercept, apply_exp, out_c)
                    {
                        ok.store(false, std::sync::atomic::Ordering::Relaxed);
                    }
                });
            if !ok.load(std::sync::atomic::Ordering::Relaxed) {
                return Err(OchreError::InvalidParameter(
                    "Input feature matrix X contains NaN or Inf".to_string(),
                ));
            }
        } else if !predict_chunk_cpu(&x.data, coef, intercept, apply_exp, &mut out) {
            return Err(OchreError::InvalidParameter(
                "Input feature matrix X contains NaN or Inf".to_string(),
            ));
        }
        return Ok(out);
    }

    if x.data.par_iter().any(|v| !v.is_finite()) {
        return Err(OchreError::InvalidParameter(
            "Input feature matrix X contains NaN or Inf".to_string(),
        ));
    }
    let eta = compute_linear_eta(&backend, x, coef, intercept)?;
    if !apply_exp {
        return Ok(eta);
    }
    if n >= SMALL_VEC_GPU_THRESHOLD {
        let eta_mat = Matrix::from_vec(n, 1, eta)?;
        Ok(backend.elementwise_op(&eta_mat, ElementwiseOp::Exp)?.data)
    } else {
        let mut out = eta;
        out.par_iter_mut().for_each(|v| *v = v.exp());
        Ok(out)
    }
}

fn validate_alpha(alpha: f64) -> OchreResult<()> {
    if alpha < 0.0 || !alpha.is_finite() {
        return Err(OchreError::InvalidAlpha(alpha));
    }
    Ok(())
}

fn validate_max_iter(max_iter: usize) -> OchreResult<()> {
    if max_iter == 0 {
        return Err(OchreError::InvalidParameter(
            "max_iter must be >= 1".to_string(),
        ));
    }
    Ok(())
}

fn validate_tol(tol: f64) -> OchreResult<()> {
    if tol < 0.0 || !tol.is_finite() {
        return Err(OchreError::InvalidParameter(format!(
            "tol ({tol}) must be non-negative and finite"
        )));
    }
    Ok(())
}

fn weighted_r2_score(
    y_true: &[f64],
    y_pred: &[f64],
    sample_weight: Option<&[f64]>,
) -> OchreResult<f64> {
    if y_true.is_empty() {
        return Err(OchreError::EmptyData);
    }
    if y_true.len() != y_pred.len() {
        return Err(OchreError::LengthMismatch {
            features: y_true.len(),
            targets: y_pred.len(),
        });
    }
    validate_sample_weights(sample_weight, y_true.len())?;

    let Some(sw) = sample_weight else {
        return Ok(r2_score(y_true, y_pred));
    };

    let total_w: f64 = sw.iter().sum();
    let y_mean = y_true
        .iter()
        .zip(sw.iter())
        .map(|(&y, &w)| y * w)
        .sum::<f64>()
        / total_w;

    let mut ss_tot = 0.0;
    let mut ss_res = 0.0;
    for ((&yt, &yp), &w) in y_true.iter().zip(y_pred.iter()).zip(sw.iter()) {
        ss_tot += w * (yt - y_mean).powi(2);
        ss_res += w * (yt - yp).powi(2);
    }
    if ss_tot.abs() < 1e-12 {
        return Ok(if ss_res.abs() < 1e-12 { 1.0 } else { 0.0 });
    }
    Ok(1.0 - (ss_res / ss_tot))
}

fn lbfgs_two_loop(
    grad: &[f64],
    s_hist: &[Vec<f64>],
    y_hist: &[Vec<f64>],
    rho_hist: &[f64],
) -> Vec<f64> {
    let dim = grad.len();
    let mut q = grad.to_vec();
    let k = s_hist.len();
    let mut alpha = vec![0.0; k];

    for i in (0..k).rev() {
        let a = rho_hist[i] * dot_unrolled(&s_hist[i], &q);
        alpha[i] = a;
        for d in 0..dim {
            q[d] -= a * y_hist[i][d];
        }
    }

    let gamma = if let (Some(s_last), Some(y_last)) = (s_hist.last(), y_hist.last()) {
        let yy = dot_unrolled(y_last, y_last);
        if yy > 1e-20 {
            dot_unrolled(s_last, y_last) / yy
        } else {
            1.0
        }
    } else {
        1.0
    };

    let mut r: Vec<f64> = q.into_iter().map(|v| v * gamma).collect();
    for i in 0..k {
        let beta = rho_hist[i] * dot_unrolled(&y_hist[i], &r);
        let diff = alpha[i] - beta;
        for d in 0..dim {
            r[d] += diff * s_hist[i][d];
        }
    }

    for v in &mut r {
        *v = -*v;
    }
    r
}

fn run_lbfgs<F, C>(
    init_theta: Vec<f64>,
    max_iter: usize,
    tol: f64,
    clamp_fn: C,
    eval_fn: F,
) -> OchreResult<(Vec<f64>, usize)>
where
    F: FnMut(&[f64], &mut [f64]) -> OchreResult<f64>,
    C: FnMut(&mut [f64]),
{
    run_lbfgs_scaled(init_theta, max_iter, tol, 1.0, clamp_fn, eval_fn)
}

fn run_lbfgs_scaled<F, C>(
    init_theta: Vec<f64>,
    max_iter: usize,
    tol: f64,
    grad_scale: f64,
    mut clamp_fn: C,
    mut eval_fn: F,
) -> OchreResult<(Vec<f64>, usize)>
where
    F: FnMut(&[f64], &mut [f64]) -> OchreResult<f64>,
    C: FnMut(&mut [f64]),
{
    let dim = init_theta.len();
    let scale_denom = grad_scale.max(1.0);
    let mut theta = init_theta;
    clamp_fn(&mut theta);

    let mut grad = vec![0.0; dim];
    let mut loss = eval_fn(&theta, &mut grad)?;

    let mut s_hist: Vec<Vec<f64>> = Vec::with_capacity(LBFGS_HISTORY);
    let mut y_hist: Vec<Vec<f64>> = Vec::with_capacity(LBFGS_HISTORY);
    let mut rho_hist: Vec<f64> = Vec::with_capacity(LBFGS_HISTORY);

    let mut next_theta = vec![0.0; dim];
    let mut next_grad = vec![0.0; dim];
    let mut n_iter = 0usize;

    for iter in 0..max_iter {
        let g_inf = grad.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
        let scaled_g_inf = g_inf / scale_denom;
        if scaled_g_inf <= tol {
            break;
        }
        n_iter = iter + 1;

        let mut dir = lbfgs_two_loop(&grad, &s_hist, &y_hist, &rho_hist);
        let mut dg = dot_unrolled(&dir, &grad);
        if dg >= 0.0 || !dg.is_finite() {
            for (d, &g) in dir.iter_mut().zip(grad.iter()) {
                *d = -g;
            }
            dg = -dot_unrolled(&grad, &grad);
        }

        let mut step = if s_hist.is_empty() {
            let g_norm = dot_unrolled(&grad, &grad).sqrt();
            1.0 / g_norm.max(1.0)
        } else {
            1.0
        };
        let c1 = 1e-4;
        let mut accepted = false;
        let mut next_loss = loss;

        for _ in 0..15 {
            for d in 0..dim {
                next_theta[d] = theta[d] + step * dir[d];
            }
            clamp_fn(&mut next_theta);
            next_loss = eval_fn(&next_theta, &mut next_grad)?;
            if next_loss.is_finite()
                && next_grad.iter().all(|g| g.is_finite())
                && next_loss <= loss + c1 * step * dg
            {
                accepted = true;
                break;
            }
            if next_loss.is_finite() {
                let denom = 2.0 * (next_loss - loss - step * dg);
                let quad_step = if denom > 1e-20 {
                    -(dg * step * step) / denom
                } else {
                    0.5 * step
                };
                step = quad_step.clamp(0.1 * step, 0.5 * step);
            } else {
                step *= 0.25;
            }
        }

        if !accepted {
            break;
        }

        let mut s_vec = vec![0.0; dim];
        let mut y_vec = vec![0.0; dim];
        for d in 0..dim {
            s_vec[d] = next_theta[d] - theta[d];
            y_vec[d] = next_grad[d] - grad[d];
        }
        let sy = dot_unrolled(&s_vec, &y_vec);

        let rel_change = (loss - next_loss).abs() / loss.abs().max(scale_denom);
        theta.copy_from_slice(&next_theta);
        grad.copy_from_slice(&next_grad);
        loss = next_loss;

        if sy > 1e-16 {
            if s_hist.len() == LBFGS_HISTORY {
                s_hist.remove(0);
                y_hist.remove(0);
                rho_hist.remove(0);
            }
            rho_hist.push(1.0 / sy);
            s_hist.push(s_vec);
            y_hist.push(y_vec);
        }

        let next_g_inf = grad.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
        let next_scaled_g_inf = next_g_inf / scale_denom;
        if next_scaled_g_inf <= tol || (rel_change <= 1e-9 && next_scaled_g_inf <= tol.max(1e-3)) {
            break;
        }
    }

    Ok((theta, n_iter))
}

fn compute_linear_eta(
    backend: &Backend<'_>,
    x: &Matrix,
    w: &[f64],
    b: f64,
) -> OchreResult<Vec<f64>> {
    if matches!(backend, Backend::Cpu) {
        if x.rows < 8192 {
            if x.cols != w.len() {
                return Err(OchreError::FeatureCountMismatch {
                    features: x.cols,
                    expected: w.len(),
                });
            }
            let d = x.cols;
            if d == 0 {
                return Ok(vec![b; x.rows]);
            }
            let mut predictions = Vec::with_capacity(x.rows);
            for row_slice in x.data.chunks_exact(d) {
                predictions.push(b + dot_unrolled(row_slice, w));
            }
            return Ok(predictions);
        }
        predict_linear_1d(x, w, b)
    } else {
        let mut eta = backend.matvec(x, w)?;
        if b != 0.0 {
            for v in &mut eta {
                *v += b;
            }
        }
        Ok(eta)
    }
}

fn compute_xt_r(backend: &Backend<'_>, x: &Matrix, r: &[f64]) -> OchreResult<Vec<f64>> {
    let n = x.rows;
    let p = x.cols;
    if matches!(backend, Backend::Cpu) {
        if n >= 2048 {
            const CHUNK_ROWS: usize = 1024;
            let grad_w = x
                .data
                .par_chunks(CHUNK_ROWS * p)
                .zip(r.par_chunks(CHUNK_ROWS))
                .map(|(x_chunk, r_chunk)| {
                    let mut loc = vec![0.0; p];
                    for i in 0..r_chunk.len() {
                        let ri = r_chunk[i];
                        let row = &x_chunk[i * p..(i + 1) * p];
                        for j in 0..p {
                            loc[j] += ri * row[j];
                        }
                    }
                    loc
                })
                .reduce(
                    || vec![0.0; p],
                    |mut a, b| {
                        for j in 0..p {
                            a[j] += b[j];
                        }
                        a
                    },
                );
            Ok(grad_w)
        } else {
            let mut grad_w = vec![0.0; p];
            for (i, &ri) in r.iter().enumerate() {
                let row = &x.data[i * p..(i + 1) * p];
                for j in 0..p {
                    grad_w[j] += ri * row[j];
                }
            }
            Ok(grad_w)
        }
    } else {
        let r_mat = Matrix::from_vec(n, 1, r.to_vec())?;
        let gw_mat = backend.matmul_at_b(x, &r_mat)?;
        Ok(gw_mat.data)
    }
}

fn write_bool_vec(buf: &mut Vec<u8>, v: &[bool]) {
    write_usize(buf, v.len());
    for &b in v {
        write_bool(buf, b);
    }
}

fn write_opt_bool_vec(buf: &mut Vec<u8>, v: &Option<Vec<bool>>) {
    match v {
        Some(vec) => {
            write_bool(buf, true);
            write_bool_vec(buf, vec);
        }
        None => write_bool(buf, false),
    }
}

fn read_opt_bool_vec(reader: &mut ByteReader<'_>) -> OchreResult<Option<Vec<bool>>> {
    if reader.read_bool()? {
        let len = reader.read_usize()?;
        let mut vec = Vec::with_capacity(len);
        for _ in 0..len {
            vec.push(reader.read_bool()?);
        }
        Ok(Some(vec))
    } else {
        Ok(None)
    }
}

// ============================================================================
// 1. HuberRegressor (TAG = 49)
// ============================================================================

#[derive(Debug, Clone)]
pub struct HuberRegressor {
    pub epsilon: f64,
    pub max_iter: usize,
    pub alpha: f64,
    pub fit_intercept: bool,
    pub tol: f64,
    pub coef_: Option<Vec<f64>>,
    pub intercept_: f64,
    pub scale_: f64,
    pub n_iter_: usize,
    pub outliers_: Option<Vec<bool>>,
    pub n_features_in_: Option<usize>,
    pub device_: Option<String>,
    parsed_device: DeviceType,
}

impl HuberRegressor {
    pub fn new(
        epsilon: f64,
        max_iter: usize,
        alpha: f64,
        fit_intercept: bool,
        tol: f64,
        device: Option<String>,
    ) -> OchreResult<Self> {
        if epsilon < 1.0 || !epsilon.is_finite() {
            return Err(OchreError::InvalidParameter(format!(
                "epsilon ({epsilon}) must be >= 1.0 and finite"
            )));
        }
        validate_max_iter(max_iter)?;
        validate_alpha(alpha)?;
        validate_tol(tol)?;

        let dev_str = device.as_deref().unwrap_or("auto");
        let parsed_device = parse_device(Some(dev_str))?;
        let resolved_str = parsed_device.to_string();

        Ok(Self {
            epsilon,
            max_iter,
            alpha,
            fit_intercept,
            tol,
            coef_: None,
            intercept_: 0.0,
            scale_: 1.0,
            n_iter_: 0,
            outliers_: None,
            n_features_in_: None,
            device_: Some(resolved_str),
            parsed_device,
        })
    }

    pub fn set_device(&mut self, device: Option<String>) -> OchreResult<()> {
        let dev_str = device.as_deref().unwrap_or("auto");
        let parsed = parse_device(Some(dev_str))?;
        self.parsed_device = parsed.clone();
        self.device_ = Some(parsed.to_string());
        Ok(())
    }

    pub fn fit(&mut self, x: &Matrix, y: &[f64], sample_weight: Option<&[f64]>) -> OchreResult<()> {
        validate_fit_inputs(x, y, sample_weight)?;
        let n = x.rows;
        let p = x.cols;

        let backend = effective_backend(&self.parsed_device, n, p);
        let dim = p + usize::from(self.fit_intercept) + 1;
        let mut init_theta = vec![0.0; dim];

        // Warm-start scale from 1.4826 * MAD(y) (fallback std(y), clamped >= 1e-3)
        // and w, b from fast Ridge/normal equation (p <= 256) or median intercept.
        let mut y_buf = y.to_vec();
        let med_y = median_in_place(&mut y_buf);
        for v in &mut y_buf {
            *v = (*v - med_y).abs();
        }
        let mad = median_in_place(&mut y_buf);
        let mad_scale = 1.4826 * mad;
        let init_scale = if mad_scale.is_finite() && mad_scale > 1e-6 {
            mad_scale.max(1e-3)
        } else {
            let mean_y = y.iter().sum::<f64>() / (n as f64);
            let var_y = y.iter().map(|&v| (v - mean_y).powi(2)).sum::<f64>() / (n as f64);
            var_y.sqrt().max(1e-3)
        };

        let mut w_init = vec![0.0; p];
        let mut b_init = if self.fit_intercept { med_y } else { 0.0 };
        if p <= 256 && matches!(backend, Backend::Cpu) {
            let (x_bar, y_bar) = if self.fit_intercept {
                let (mut xb, mut yb, mut sw_sum) = (vec![0.0; p], 0.0, 0.0);
                if let Some(sw) = sample_weight {
                    for i in 0..n {
                        let wi = sw[i];
                        sw_sum += wi;
                        yb += wi * y[i];
                        axpy_add_unrolled(&mut xb, &x.data[i * p..(i + 1) * p], wi);
                    }
                } else {
                    sw_sum = n as f64;
                    for (i, &yi) in y.iter().enumerate() {
                        yb += yi;
                        axpy_add_unrolled(&mut xb, &x.data[i * p..(i + 1) * p], 1.0);
                    }
                }
                if sw_sum > 0.0 {
                    let inv = 1.0 / sw_sum;
                    for v in &mut xb {
                        *v *= inv;
                    }
                    (xb, yb * inv)
                } else {
                    (vec![0.0; p], 0.0)
                }
            } else {
                (vec![0.0; p], 0.0)
            };

            let (mut gram_data, rhs) = if n >= FUSED_PAR_THRESHOLD {
                let (g, r) = x
                    .data
                    .par_chunks(FUSED_CHUNK_ROWS * p)
                    .zip(y.par_chunks(FUSED_CHUNK_ROWS))
                    .enumerate()
                    .fold(
                        || (vec![0.0; p * p], vec![0.0; p], vec![0.0; p]),
                        |(mut lg, mut lr, mut centered), (c_idx, (xc, yc))| {
                            let base = c_idx * FUSED_CHUNK_ROWS;
                            for i in 0..yc.len() {
                                let wi = sample_weight.map_or(1.0, |s| s[base + i]);
                                let row = &xc[i * p..(i + 1) * p];
                                for j in 0..p {
                                    centered[j] = row[j] - x_bar[j];
                                }
                                let yci = wi * (yc[i] - y_bar);
                                for j in 0..p {
                                    let w_xj = wi * centered[j];
                                    lr[j] += yci * centered[j];
                                    let g_row = &mut lg[j * p..(j + 1) * p];
                                    for k in j..p {
                                        g_row[k] += w_xj * centered[k];
                                    }
                                }
                            }
                            (lg, lr, centered)
                        },
                    )
                    .map(|(g, r, _)| (g, r))
                    .reduce(
                        || (vec![0.0; p * p], vec![0.0; p]),
                        |(mut g1, mut r1), (g2, r2)| {
                            for idx in 0..p * p {
                                g1[idx] += g2[idx];
                            }
                            for idx in 0..p {
                                r1[idx] += r2[idx];
                            }
                            (g1, r1)
                        },
                    );
                (g, r)
            } else {
                let mut lg = vec![0.0; p * p];
                let mut lr = vec![0.0; p];
                let mut centered = vec![0.0; p];
                for i in 0..n {
                    let wi = sample_weight.map_or(1.0, |s| s[i]);
                    let row = &x.data[i * p..(i + 1) * p];
                    for j in 0..p {
                        centered[j] = row[j] - x_bar[j];
                    }
                    let yci = wi * (y[i] - y_bar);
                    for j in 0..p {
                        let w_xj = wi * centered[j];
                        lr[j] += yci * centered[j];
                        let g_row = &mut lg[j * p..(j + 1) * p];
                        for k in j..p {
                            g_row[k] += w_xj * centered[k];
                        }
                    }
                }
                (lg, lr)
            };

            for j in 0..p {
                for k in (j + 1)..p {
                    gram_data[k * p + j] = gram_data[j * p + k];
                }
            }
            if let Ok(mut gram) = Matrix::from_vec(p, p, gram_data) {
                gram.add_ridge_diagonal(self.alpha.max(1e-4));
                if let Ok(sol) = solve_cholesky(&gram, &rhs)
                    && sol.iter().all(|v| v.is_finite())
                {
                    w_init = sol;
                    if self.fit_intercept {
                        b_init = y_bar - dot_unrolled(&x_bar, &w_init);
                    }
                }
            }
        }

        init_theta[..p].copy_from_slice(&w_init);
        if self.fit_intercept {
            init_theta[p] = b_init;
        }
        init_theta[dim - 1] = init_scale.ln().clamp(-27.6, 50.0);

        let eps = self.epsilon;
        let eps_sq = eps * eps;
        let alpha = self.alpha;
        let fit_intercept = self.fit_intercept;
        let is_cpu = matches!(backend, Backend::Cpu);
        let weight_sum: f64 = sample_weight.map_or(n as f64, |sw| sw.iter().sum());

        let (theta, n_iter) = run_lbfgs_scaled(
            init_theta,
            self.max_iter,
            self.tol,
            weight_sum.max(1.0),
            |t| {
                t[dim - 1] = t[dim - 1].clamp(-27.6, 50.0);
            },
            |t, grad_out| {
                let w = &t[..p];
                let b = if fit_intercept { t[p] } else { 0.0 };
                let scale = t[dim - 1].exp();
                let inv_scale = 1.0 / scale;
                let threshold = eps * scale;

                let (data_loss, grad_b, grad_scale) = if is_cpu {
                    if n >= FUSED_PAR_THRESHOLD {
                        let (dl, gb, gs, gw) = x
                            .data
                            .par_chunks(FUSED_CHUNK_ROWS * p)
                            .zip(y.par_chunks(FUSED_CHUNK_ROWS))
                            .enumerate()
                            .fold(
                                || (0.0_f64, 0.0_f64, 0.0_f64, vec![0.0_f64; p]),
                                |(mut dl, mut gb, mut gs, mut gw), (c_idx, (xc, yc))| {
                                    let base = c_idx * FUSED_CHUNK_ROWS;
                                    for i in 0..yc.len() {
                                        let row = &xc[i * p..(i + 1) * p];
                                        let r = dot_unrolled(row, w) + b - yc[i];
                                        let abs_r = r.abs();
                                        let wi = sample_weight.map_or(1.0, |s| s[base + i]);
                                        let gr = if abs_r <= threshold {
                                            let z = r * inv_scale;
                                            dl += wi * (scale + r * z);
                                            gs += wi * (1.0 - z * z);
                                            wi * 2.0 * z
                                        } else {
                                            dl += wi * (scale + 2.0 * eps * abs_r - eps_sq * scale);
                                            gs += wi * (1.0 - eps_sq);
                                            wi * 2.0 * eps * r.signum()
                                        };
                                        gb += gr;
                                        axpy_add_unrolled(&mut gw, row, gr);
                                    }
                                    (dl, gb, gs, gw)
                                },
                            )
                            .reduce(
                                || (0.0_f64, 0.0_f64, 0.0_f64, vec![0.0_f64; p]),
                                |(dl1, gb1, gs1, mut gw1), (dl2, gb2, gs2, gw2)| {
                                    for j in 0..p {
                                        gw1[j] += gw2[j];
                                    }
                                    (dl1 + dl2, gb1 + gb2, gs1 + gs2, gw1)
                                },
                            );
                        grad_out[..p].copy_from_slice(&gw);
                        (dl, gb, gs)
                    } else {
                        grad_out[..p].fill(0.0);
                        let mut dl = 0.0;
                        let mut gb = 0.0;
                        let mut gs = 0.0;
                        for i in 0..n {
                            let row = &x.data[i * p..(i + 1) * p];
                            let r = dot_unrolled(row, w) + b - y[i];
                            let abs_r = r.abs();
                            let wi = sample_weight.map_or(1.0, |s| s[i]);
                            let gr = if abs_r <= threshold {
                                let z = r * inv_scale;
                                dl += wi * (scale + r * z);
                                gs += wi * (1.0 - z * z);
                                wi * 2.0 * z
                            } else {
                                dl += wi * (scale + 2.0 * eps * abs_r - eps_sq * scale);
                                gs += wi * (1.0 - eps_sq);
                                wi * 2.0 * eps * r.signum()
                            };
                            gb += gr;
                            axpy_add_unrolled(&mut grad_out[..p], row, gr);
                        }
                        (dl, gb, gs)
                    }
                } else {
                    let preds = compute_linear_eta(&backend, x, w, b)?;
                    let mut grad_r = vec![0.0; n];
                    let mut dl = 0.0;
                    let mut gb = 0.0;
                    let mut gs = 0.0;

                    for i in 0..n {
                        let r = preds[i] - y[i];
                        let abs_r = r.abs();
                        let wi = sample_weight.map_or(1.0, |s| s[i]);
                        if abs_r <= threshold {
                            let z = r * inv_scale;
                            dl += wi * (scale + r * z);
                            let gr = wi * 2.0 * z;
                            grad_r[i] = gr;
                            gb += gr;
                            gs += wi * (1.0 - z * z);
                        } else {
                            dl += wi * (scale + 2.0 * eps * abs_r - eps_sq * scale);
                            let gr = wi * 2.0 * eps * r.signum();
                            grad_r[i] = gr;
                            gb += gr;
                            gs += wi * (1.0 - eps_sq);
                        }
                    }

                    let grad_w = compute_xt_r(&backend, x, &grad_r)?;
                    grad_out[..p].copy_from_slice(&grad_w);
                    (dl, gb, gs)
                };

                let mut reg_loss = 0.0;
                for j in 0..p {
                    let wj = w[j];
                    reg_loss += wj * wj;
                    grad_out[j] += 2.0 * alpha * wj;
                }
                if fit_intercept {
                    grad_out[p] = grad_b;
                }
                grad_out[dim - 1] = scale * grad_scale;

                Ok(data_loss + alpha * reg_loss)
            },
        )?;

        let coef = theta[..p].to_vec();
        let intercept = if self.fit_intercept { theta[p] } else { 0.0 };
        let scale = theta[dim - 1].clamp(-27.6, 50.0).exp();
        let preds = compute_linear_eta(&backend, x, &coef, intercept)?;
        let threshold = self.epsilon * scale;
        let outliers: Vec<bool> = preds
            .iter()
            .zip(y.iter())
            .map(|(&yp, &yt)| (yt - yp).abs() > threshold)
            .collect();

        self.coef_ = Some(coef);
        self.intercept_ = intercept;
        self.scale_ = scale;
        self.n_iter_ = n_iter;
        self.outliers_ = Some(outliers);
        self.n_features_in_ = Some(p);
        Ok(())
    }

    pub fn predict(&self, x: &Matrix) -> OchreResult<Vec<f64>> {
        validate_predict_shape(x, self.n_features_in_)?;
        let coef = self.coef_.as_ref().ok_or(OchreError::NotFitted)?;
        predict_glm_fused(&self.parsed_device, x, coef, self.intercept_, false)
    }

    pub fn score(&self, x: &Matrix, y: &[f64], sample_weight: Option<&[f64]>) -> OchreResult<f64> {
        let preds = self.predict(x)?;
        weighted_r2_score(y, &preds, sample_weight)
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut buf = write_header(TAG_HUBER_REGRESSOR);
        write_f64(&mut buf, self.epsilon);
        write_usize(&mut buf, self.max_iter);
        write_f64(&mut buf, self.alpha);
        write_bool(&mut buf, self.fit_intercept);
        write_f64(&mut buf, self.tol);
        write_opt_f64_vec(&mut buf, &self.coef_);
        write_f64(&mut buf, self.intercept_);
        write_f64(&mut buf, self.scale_);
        write_usize(&mut buf, self.n_iter_);
        write_opt_bool_vec(&mut buf, &self.outliers_);
        write_opt_usize(&mut buf, self.n_features_in_);
        write_opt_str(&mut buf, &self.device_);
        buf
    }

    pub fn from_bytes(bytes: &[u8], device: Option<&str>) -> OchreResult<Self> {
        let mut reader = ByteReader::new(bytes);
        check_magic_and_tag(&mut reader, TAG_HUBER_REGRESSOR)?;
        let epsilon = reader.read_f64()?;
        let max_iter = reader.read_usize()?;
        let alpha = reader.read_f64()?;
        let fit_intercept = reader.read_bool()?;
        let tol = reader.read_f64()?;
        let coef_ = reader.read_opt_f64_vec()?;
        let intercept_ = reader.read_f64()?;
        let scale_ = reader.read_f64()?;
        let n_iter_ = reader.read_usize()?;
        let outliers_ = read_opt_bool_vec(&mut reader)?;
        let n_features_in_ = reader.read_opt_usize()?;
        let saved_device = reader.read_opt_str()?;
        let (parsed_device, device_) =
            resolve_loaded_device(saved_device, coef_.is_some(), device)?;

        Ok(Self {
            epsilon,
            max_iter,
            alpha,
            fit_intercept,
            tol,
            coef_,
            intercept_,
            scale_,
            n_iter_,
            outliers_,
            n_features_in_,
            device_,
            parsed_device,
        })
    }
}

#[cfg(feature = "python")]
#[pyclass(from_py_object, name = "HuberRegressor")]
#[derive(Clone)]
pub struct PyHuberRegressor {
    inner: HuberRegressor,
}

#[cfg(feature = "python")]
pymethods_with_dit!(PyHuberRegressor, HuberRegressor, {
    #[new]
    #[pyo3(signature = (epsilon = 1.35, max_iter = 100, alpha = 0.0001, fit_intercept = true, tol = 1e-5, device = None))]
    pub fn new(
        epsilon: f64,
        max_iter: usize,
        alpha: f64,
        fit_intercept: bool,
        tol: f64,
        device: Option<String>,
    ) -> PyResult<Self> {
        Ok(Self {
            inner: HuberRegressor::new(epsilon, max_iter, alpha, fit_intercept, tol, device)?,
        })
    }

    pub fn fit_buffer(
        &mut self,
        py: Python<'_>,
        x: PyBuffer<f64>,
        y: PyBuffer<f64>,
        sample_weight: Option<PyBuffer<f64>>,
    ) -> PyResult<()> {
        let mat = buffer_to_pooled_matrix(py, &x)?;
        let y_vec = buffer_to_f64_1d(py, &y)?;
        let sw_vec = match sample_weight {
            Some(sw) => Some(buffer_to_f64_1d(py, &sw)?),
            None => None,
        };
        self.inner.fit(&mat, &y_vec, sw_vec.as_deref())?;
        Ok(())
    }

    pub fn predict_buffer<'py>(
        &self,
        py: Python<'py>,
        x: PyBuffer<f64>,
    ) -> PyResult<Bound<'py, pyo3::types::PyBytes>> {
        let mat = buffer_to_pooled_matrix(py, &x)?;
        let preds = self.inner.predict(&mat)?;
        f64_slice_to_pybytes(py, &preds)
    }

    pub fn score_buffer(
        &self,
        py: Python<'_>,
        x: PyBuffer<f64>,
        y: PyBuffer<f64>,
        sample_weight: Option<PyBuffer<f64>>,
    ) -> PyResult<f64> {
        let mat = buffer_to_pooled_matrix(py, &x)?;
        let y_vec = buffer_to_f64_1d(py, &y)?;
        let sw_vec = match sample_weight {
            Some(sw) => Some(buffer_to_f64_1d(py, &sw)?),
            None => None,
        };
        Ok(self.inner.score(&mat, &y_vec, sw_vec.as_deref())?)
    }

    #[getter]
    pub fn epsilon(&self) -> f64 {
        self.inner.epsilon
    }
    #[getter]
    pub fn max_iter(&self) -> usize {
        self.inner.max_iter
    }
    #[getter]
    pub fn alpha(&self) -> f64 {
        self.inner.alpha
    }
    #[getter]
    pub fn fit_intercept(&self) -> bool {
        self.inner.fit_intercept
    }
    #[getter]
    pub fn tol(&self) -> f64 {
        self.inner.tol
    }
    #[getter]
    pub fn coef_(&self) -> Option<Vec<f64>> {
        self.inner.coef_.clone()
    }
    #[getter]
    pub fn intercept_(&self) -> f64 {
        self.inner.intercept_
    }
    #[getter]
    pub fn scale_(&self) -> f64 {
        self.inner.scale_
    }
    #[getter]
    pub fn n_iter_(&self) -> usize {
        self.inner.n_iter_
    }
    #[getter]
    pub fn outliers_(&self) -> Option<Vec<bool>> {
        self.inner.outliers_.clone()
    }
    #[getter]
    pub fn n_features_in_(&self) -> Option<usize> {
        self.inner.n_features_in_
    }
});

// ============================================================================
// 2. QuantileRegressor (TAG = 50)
// ============================================================================

fn weighted_quantile(values: &[f64], weights_norm: &[f64], q: f64) -> f64 {
    let mut pairs: Vec<(f64, f64)> = values
        .iter()
        .copied()
        .zip(weights_norm.iter().copied())
        .collect();
    pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut cum = 0.0;
    for &(val, w) in &pairs {
        cum += w;
        if cum >= q {
            return val;
        }
    }
    pairs.last().map_or(0.0, |p| p.0)
}

fn weighted_mean_and_std(values: &[f64], weights_norm: Option<&[f64]>, inv_n: f64) -> (f64, f64) {
    match weights_norm {
        Some(sw) => {
            let mean: f64 = values.iter().zip(sw.iter()).map(|(&v, &w)| v * w).sum();
            let var: f64 = values
                .iter()
                .zip(sw.iter())
                .map(|(&v, &w)| w * (v - mean).powi(2))
                .sum();
            (mean, var.sqrt())
        }
        None => {
            let mean = values.iter().sum::<f64>() * inv_n;
            let var = values.iter().map(|&v| (v - mean).powi(2)).sum::<f64>() * inv_n;
            (mean, var.sqrt())
        }
    }
}

fn compute_weighted_gram_and_rhs(
    backend: &Backend<'_>,
    x: &Matrix,
    y_tilde: &[f64],
    wt: &[f64],
    fit_intercept: bool,
) -> OchreResult<(Matrix, Vec<f64>, Vec<f64>, f64)> {
    let n = x.rows;
    let p = x.cols;
    let sum_wt: f64 = wt.iter().sum();

    let (x_bar, y_bar) = if fit_intercept && sum_wt > 0.0 {
        let mut xb = vec![0.0; p];
        let mut yb = 0.0;
        for i in 0..n {
            let wi = wt[i];
            yb += wi * y_tilde[i];
            let row = &x.data[i * p..(i + 1) * p];
            for j in 0..p {
                xb[j] += wi * row[j];
            }
        }
        let inv = 1.0 / sum_wt;
        for v in &mut xb {
            *v *= inv;
        }
        (xb, yb * inv)
    } else {
        (vec![0.0; p], 0.0)
    };

    if !matches!(backend, Backend::Cpu) {
        let mut wx_data = vec![0.0; n * p];
        let mut x_c_data = vec![0.0; n * p];
        let mut wy_c = vec![0.0; n];
        for i in 0..n {
            let wi = wt[i];
            wy_c[i] = wi * (y_tilde[i] - y_bar);
            let row = &x.data[i * p..(i + 1) * p];
            let xc_row = &mut x_c_data[i * p..(i + 1) * p];
            let wx_row = &mut wx_data[i * p..(i + 1) * p];
            for j in 0..p {
                let xc = row[j] - x_bar[j];
                xc_row[j] = xc;
                wx_row[j] = wi * xc;
            }
        }
        let x_c = Matrix::from_vec(n, p, x_c_data)?;
        let wx = Matrix::from_vec(n, p, wx_data)?;
        let wy_mat = Matrix::from_vec(n, 1, wy_c)?;
        let gram = backend.matmul_at_b(&wx, &x_c)?;
        let rhs_mat = backend.matmul_at_b(&x_c, &wy_mat)?;
        return Ok((gram, rhs_mat.data, x_bar, y_bar));
    }

    let mut gram_data = vec![0.0; p * p];
    let mut rhs = vec![0.0; p];

    if n >= 1024 && p <= 256 {
        const CHUNK: usize = 512;
        let (par_g, par_r) = x
            .data
            .par_chunks(CHUNK * p)
            .zip(y_tilde.par_chunks(CHUNK))
            .zip(wt.par_chunks(CHUNK))
            .map(|((xc, yc), wc)| {
                let mut lg = vec![0.0; p * p];
                let mut lr = vec![0.0; p];
                let mut centered = vec![0.0; p];
                for i in 0..yc.len() {
                    let wi = wc[i];
                    let row = &xc[i * p..(i + 1) * p];
                    for j in 0..p {
                        centered[j] = row[j] - x_bar[j];
                    }
                    let yci = wi * (yc[i] - y_bar);
                    for j in 0..p {
                        let w_xj = wi * centered[j];
                        lr[j] += yci * centered[j];
                        let g_row = &mut lg[j * p..(j + 1) * p];
                        for k in j..p {
                            g_row[k] += w_xj * centered[k];
                        }
                    }
                }
                (lg, lr)
            })
            .reduce(
                || (vec![0.0; p * p], vec![0.0; p]),
                |(mut g1, mut r1), (g2, r2)| {
                    for idx in 0..p * p {
                        g1[idx] += g2[idx];
                    }
                    for idx in 0..p {
                        r1[idx] += r2[idx];
                    }
                    (g1, r1)
                },
            );
        gram_data = par_g;
        rhs = par_r;
    } else {
        let mut centered = vec![0.0; p];
        for i in 0..n {
            let wi = wt[i];
            let row = &x.data[i * p..(i + 1) * p];
            for j in 0..p {
                centered[j] = row[j] - x_bar[j];
            }
            let yci = wi * (y_tilde[i] - y_bar);
            for j in 0..p {
                let w_xj = wi * centered[j];
                rhs[j] += yci * centered[j];
                let g_row = &mut gram_data[j * p..(j + 1) * p];
                for k in j..p {
                    g_row[k] += w_xj * centered[k];
                }
            }
        }
    }

    // Symmetrize upper -> lower
    for j in 0..p {
        for k in (j + 1)..p {
            gram_data[k * p + j] = gram_data[j * p + k];
        }
    }

    Ok((Matrix::from_vec(p, p, gram_data)?, rhs, x_bar, y_bar))
}

#[derive(Debug, Clone)]
pub struct QuantileRegressor {
    pub quantile: f64,
    pub alpha: f64,
    pub fit_intercept: bool,
    pub max_iter: usize,
    pub tol: f64,
    pub coef_: Option<Vec<f64>>,
    pub intercept_: f64,
    pub n_iter_: usize,
    pub n_features_in_: Option<usize>,
    pub device_: Option<String>,
    parsed_device: DeviceType,
}

impl QuantileRegressor {
    pub fn new(
        quantile: f64,
        alpha: f64,
        fit_intercept: bool,
        max_iter: usize,
        tol: f64,
        device: Option<String>,
    ) -> OchreResult<Self> {
        if !(0.0 < quantile && quantile < 1.0) || !quantile.is_finite() {
            return Err(OchreError::InvalidParameter(format!(
                "quantile ({quantile}) must be strictly between 0.0 and 1.0"
            )));
        }
        validate_alpha(alpha)?;
        validate_max_iter(max_iter)?;
        validate_tol(tol)?;

        let dev_str = device.as_deref().unwrap_or("auto");
        let parsed_device = parse_device(Some(dev_str))?;
        let resolved_str = parsed_device.to_string();

        Ok(Self {
            quantile,
            alpha,
            fit_intercept,
            max_iter,
            tol,
            coef_: None,
            intercept_: 0.0,
            n_iter_: 0,
            n_features_in_: None,
            device_: Some(resolved_str),
            parsed_device,
        })
    }

    pub fn set_device(&mut self, device: Option<String>) -> OchreResult<()> {
        let dev_str = device.as_deref().unwrap_or("auto");
        let parsed = parse_device(Some(dev_str))?;
        self.parsed_device = parsed.clone();
        self.device_ = Some(parsed.to_string());
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn accumulate_quantile_tile_chunk(
        x_data: &[f64],
        y_data: &[f64],
        sw_slice: Option<&[f64]>,
        inv_n: f64,
        w: &[f64],
        b_intercept: f64,
        x_shift: &[f64],
        y_shift: f64,
        eps: f64,
        q_shift: f64,
        fit_intercept: bool,
        gram_data: &mut [f64],
        rhs: &mut [f64],
        sum_wt_z: &mut [f64],
        u_t: &mut [[f64; GLM_TILE_ROWS]],
    ) -> (f64, f64) {
        let p = w.len();
        let n_rows = y_data.len();
        let mut sum_wt = 0.0_f64;
        let mut sum_wt_y = 0.0_f64;
        let mut sw_t = [0.0_f64; GLM_TILE_ROWS];
        let mut sw_yt_t = [0.0_f64; GLM_TILE_ROWS];

        let mut row_start = 0usize;
        while row_start < n_rows {
            let row_end = (row_start + GLM_TILE_ROWS).min(n_rows);
            let b_len = row_end - row_start;
            if b_len < GLM_TILE_ROWS {
                for col in u_t.iter_mut() {
                    col[b_len..GLM_TILE_ROWS].fill(0.0);
                }
                sw_t[b_len..GLM_TILE_ROWS].fill(0.0);
                sw_yt_t[b_len..GLM_TILE_ROWS].fill(0.0);
            }

            for (b, i) in (row_start..row_end).enumerate() {
                let row = &x_data[i * p..(i + 1) * p];
                let r = y_data[i] - (dot_unrolled(row, w) + b_intercept);
                let d = r.abs().max(eps);
                let sw_base = sw_slice.map_or(inv_n, |s| s[i]);
                let wt_i = sw_base / (2.0 * d);
                let sw_i = wt_i.sqrt();
                let yt_i = (y_data[i] - y_shift) + d * q_shift;

                sum_wt += wt_i;
                sw_t[b] = sw_i;
                sw_yt_t[b] = sw_i * yt_i;

                if fit_intercept {
                    for j in 0..p {
                        u_t[j][b] = sw_i * (row[j] - x_shift[j]);
                    }
                } else {
                    for j in 0..p {
                        u_t[j][b] = sw_i * row[j];
                    }
                }
            }

            accumulate_gram_upper_64(u_t, gram_data, p);
            if fit_intercept {
                sum_wt_y += dot64(&sw_t, &sw_yt_t);
                for j in 0..p {
                    sum_wt_z[j] += dot64(&u_t[j], &sw_t);
                    rhs[j] += dot64(&u_t[j], &sw_yt_t);
                }
            } else {
                for j in 0..p {
                    rhs[j] += dot64(&u_t[j], &sw_yt_t);
                }
            }

            row_start = row_end;
        }

        (sum_wt, sum_wt_y)
    }

    #[allow(clippy::too_many_arguments)]
    fn quantile_fused_cpu_pass(
        x: &Matrix,
        y: &[f64],
        sw_slice: Option<&[f64]>,
        inv_n: f64,
        w: &[f64],
        b_intercept: f64,
        x_shift: &[f64],
        y_shift: f64,
        eps: f64,
        q_shift: f64,
        fit_intercept: bool,
        gram_data: &mut [f64],
        rhs: &mut [f64],
        sum_wt_z: &mut [f64],
        u_t: &mut [[f64; GLM_TILE_ROWS]],
        x_bar: &mut [f64],
    ) -> f64 {
        let n = x.rows;
        let p = x.cols;
        gram_data.fill(0.0);
        rhs.fill(0.0);
        sum_wt_z.fill(0.0);

        let (sum_wt, sum_wt_y) = if p <= 256 {
            if n >= 1024 && n * p >= 16_384 {
                let chunk_rows = GLM_IRLS_CHUNK_ROWS;
                let (g_par, r_par, z_par, sw_par, sy_par) = x
                    .data
                    .par_chunks(chunk_rows * p)
                    .zip(y.par_chunks(chunk_rows))
                    .enumerate()
                    .fold(
                        || {
                            (
                                vec![0.0; p * p],
                                vec![0.0; p],
                                vec![0.0; p],
                                vec![[0.0f64; GLM_TILE_ROWS]; p],
                                0.0_f64,
                                0.0_f64,
                            )
                        },
                        |(mut lg, mut lr, mut lz, mut lut, mut lsw, mut lsy), (c_idx, (xc, yc))| {
                            let base = c_idx * chunk_rows;
                            let sw_sub = sw_slice.map(|s| &s[base..base + yc.len()]);
                            let (c_sw, c_sy) = Self::accumulate_quantile_tile_chunk(
                                xc,
                                yc,
                                sw_sub,
                                inv_n,
                                w,
                                b_intercept,
                                x_shift,
                                y_shift,
                                eps,
                                q_shift,
                                fit_intercept,
                                &mut lg,
                                &mut lr,
                                &mut lz,
                                &mut lut,
                            );
                            lsw += c_sw;
                            lsy += c_sy;
                            (lg, lr, lz, lut, lsw, lsy)
                        },
                    )
                    .map(|(g, r, z, _, sw, sy)| (g, r, z, sw, sy))
                    .reduce(
                        || {
                            (
                                vec![0.0; p * p],
                                vec![0.0; p],
                                vec![0.0; p],
                                0.0_f64,
                                0.0_f64,
                            )
                        },
                        |(mut g1, mut r1, mut z1, sw1, sy1), (g2, r2, z2, sw2, sy2)| {
                            for idx in 0..p * p {
                                g1[idx] += g2[idx];
                            }
                            for j in 0..p {
                                r1[j] += r2[j];
                                z1[j] += z2[j];
                            }
                            (g1, r1, z1, sw1 + sw2, sy1 + sy2)
                        },
                    );
                gram_data.copy_from_slice(&g_par);
                rhs.copy_from_slice(&r_par);
                sum_wt_z.copy_from_slice(&z_par);
                (sw_par, sy_par)
            } else {
                Self::accumulate_quantile_tile_chunk(
                    &x.data,
                    y,
                    sw_slice,
                    inv_n,
                    w,
                    b_intercept,
                    x_shift,
                    y_shift,
                    eps,
                    q_shift,
                    fit_intercept,
                    gram_data,
                    rhs,
                    sum_wt_z,
                    u_t,
                )
            }
        } else if n >= 1024 {
            let chunk_rows = GLM_IRLS_CHUNK_ROWS;
            let (g_par, r_par, z_par, sw_par, sy_par) = x
                .data
                .par_chunks(chunk_rows * p)
                .zip(y.par_chunks(chunk_rows))
                .enumerate()
                .fold(
                    || {
                        (
                            vec![0.0; p * p],
                            vec![0.0; p],
                            vec![0.0; p],
                            vec![0.0; p],
                            0.0_f64,
                            0.0_f64,
                        )
                    },
                    |(mut lg, mut lr, mut lz, mut z_row, mut lsw, mut lsy), (c_idx, (xc, yc))| {
                        let base = c_idx * chunk_rows;
                        for i in 0..yc.len() {
                            let row = &xc[i * p..(i + 1) * p];
                            let r = yc[i] - (dot_unrolled(row, w) + b_intercept);
                            let d = r.abs().max(eps);
                            let wt_i = sw_slice.map_or(inv_n, |s| s[base + i]) / (2.0 * d);
                            let yt_i = (yc[i] - y_shift) + d * q_shift;
                            lsw += wt_i;
                            if fit_intercept {
                                lsy += wt_i * yt_i;
                                for j in 0..p {
                                    let zj = row[j] - x_shift[j];
                                    z_row[j] = zj;
                                    lz[j] += wt_i * zj;
                                }
                            } else {
                                z_row.copy_from_slice(row);
                            }
                            let wy = wt_i * yt_i;
                            for j in 0..p {
                                let zj = z_row[j];
                                let w_zj = wt_i * zj;
                                lr[j] += wy * zj;
                                let g_row = &mut lg[j * p..(j + 1) * p];
                                for k in j..p {
                                    g_row[k] += w_zj * z_row[k];
                                }
                            }
                        }
                        (lg, lr, lz, z_row, lsw, lsy)
                    },
                )
                .map(|(g, r, z, _, sw, sy)| (g, r, z, sw, sy))
                .reduce(
                    || {
                        (
                            vec![0.0; p * p],
                            vec![0.0; p],
                            vec![0.0; p],
                            0.0_f64,
                            0.0_f64,
                        )
                    },
                    |(mut g1, mut r1, mut z1, sw1, sy1), (g2, r2, z2, sw2, sy2)| {
                        for idx in 0..p * p {
                            g1[idx] += g2[idx];
                        }
                        for j in 0..p {
                            r1[j] += r2[j];
                            z1[j] += z2[j];
                        }
                        (g1, r1, z1, sw1 + sw2, sy1 + sy2)
                    },
                );
            gram_data.copy_from_slice(&g_par);
            rhs.copy_from_slice(&r_par);
            sum_wt_z.copy_from_slice(&z_par);
            (sw_par, sy_par)
        } else {
            let mut lsw = 0.0_f64;
            let mut lsy = 0.0_f64;
            let mut z_row = vec![0.0; p];
            for i in 0..n {
                let row = &x.data[i * p..(i + 1) * p];
                let r = y[i] - (dot_unrolled(row, w) + b_intercept);
                let d = r.abs().max(eps);
                let wt_i = sw_slice.map_or(inv_n, |s| s[i]) / (2.0 * d);
                let yt_i = (y[i] - y_shift) + d * q_shift;
                lsw += wt_i;
                if fit_intercept {
                    lsy += wt_i * yt_i;
                    for j in 0..p {
                        let zj = row[j] - x_shift[j];
                        z_row[j] = zj;
                        sum_wt_z[j] += wt_i * zj;
                    }
                } else {
                    z_row.copy_from_slice(row);
                }
                let wy = wt_i * yt_i;
                for j in 0..p {
                    let zj = z_row[j];
                    let w_zj = wt_i * zj;
                    rhs[j] += wy * zj;
                    let g_row = &mut gram_data[j * p..(j + 1) * p];
                    for k in j..p {
                        g_row[k] += w_zj * z_row[k];
                    }
                }
            }
            (lsw, lsy)
        };

        let y_bar = if fit_intercept && sum_wt > 0.0 {
            let inv_sum_wt = 1.0 / sum_wt;
            let y_bar_shifted = sum_wt_y * inv_sum_wt;
            // Reuse sum_wt_z as z_bar in-place
            for j in 0..p {
                let zb = sum_wt_z[j] * inv_sum_wt;
                sum_wt_z[j] = zb;
                x_bar[j] = x_shift[j] + zb;
            }
            for j in 0..p {
                let sw_zb_j = sum_wt * sum_wt_z[j];
                rhs[j] -= sw_zb_j * y_bar_shifted;
                let g_row = &mut gram_data[j * p..(j + 1) * p];
                for k in j..p {
                    g_row[k] -= sw_zb_j * sum_wt_z[k];
                }
            }
            y_shift + y_bar_shifted
        } else {
            x_bar.fill(0.0);
            0.0
        };

        mirror_upper_to_lower_slice(gram_data, p);
        y_bar
    }

    pub fn fit(&mut self, x: &Matrix, y: &[f64], sample_weight: Option<&[f64]>) -> OchreResult<()> {
        validate_fit_inputs(x, y, sample_weight)?;
        let n = x.rows;
        let p = x.cols;
        let inv_n = 1.0 / (n as f64);
        let sw_norm_opt: Option<Vec<f64>> = sample_weight.map(|sw| {
            let s: f64 = sw.iter().sum();
            sw.iter().map(|&v| v / s).collect()
        });
        let sw_slice = sw_norm_opt.as_deref();

        let backend = effective_backend(&self.parsed_device, n, p);
        let is_cpu = matches!(backend, Backend::Cpu);

        let mut w = vec![0.0; p];
        let mut b = if self.fit_intercept {
            match sw_slice {
                Some(sw) => weighted_quantile(y, sw, self.quantile),
                None => {
                    let mut vals = y.to_vec();
                    let idx = ((self.quantile * (n as f64) - 1e-12).ceil() as usize)
                        .saturating_sub(1)
                        .min(n - 1);
                    let (_, kth, _) = vals.select_nth_unstable_by(idx, |a, b| a.total_cmp(b));
                    *kth
                }
            }
        } else {
            0.0
        };

        let (y_mean, y_std_val) = weighted_mean_and_std(y, sw_slice, inv_n);
        let y_scale = y_std_val.max(1.0);
        let mut eps = (1e-3 * y_scale).max(1e-6);
        let min_eps = 1e-8;
        let q_shift = 2.0 * self.quantile - 1.0;

        let x_shift: Vec<f64> = if is_cpu && self.fit_intercept {
            if n >= FUSED_PAR_THRESHOLD {
                let sums = x
                    .data
                    .par_chunks(FUSED_CHUNK_ROWS * p)
                    .fold(
                        || vec![0.0; p],
                        |mut acc, xc| {
                            for row in xc.chunks_exact(p) {
                                axpy_add_unrolled(&mut acc, row, 1.0);
                            }
                            acc
                        },
                    )
                    .reduce(
                        || vec![0.0; p],
                        |mut a, b_acc| {
                            for j in 0..p {
                                a[j] += b_acc[j];
                            }
                            a
                        },
                    );
                sums.into_iter().map(|s| s * inv_n).collect()
            } else {
                let mut sums = vec![0.0; p];
                for row in x.data.chunks_exact(p) {
                    axpy_add_unrolled(&mut sums, row, 1.0);
                }
                for v in &mut sums {
                    *v *= inv_n;
                }
                sums
            }
        } else {
            Vec::new()
        };
        let y_shift = if self.fit_intercept { y_mean } else { 0.0 };

        let mut wt = if is_cpu { Vec::new() } else { vec![0.0; n] };
        let mut y_tilde = if is_cpu { Vec::new() } else { vec![0.0; n] };
        let mut gram_data = if is_cpu { vec![0.0; p * p] } else { Vec::new() };
        let mut rhs = if is_cpu { vec![0.0; p] } else { Vec::new() };
        let mut sum_wt_z = if is_cpu { vec![0.0; p] } else { Vec::new() };
        let mut x_bar = if is_cpu { vec![0.0; p] } else { Vec::new() };
        let mut u_t = if is_cpu && p <= 256 {
            vec![[0.0f64; GLM_TILE_ROWS]; p]
        } else {
            Vec::new()
        };
        let mut w_new = vec![0.0; p];
        let mut gw = vec![0.0; p];
        let mut n_iter = 0usize;

        for iter in 0..self.max_iter {
            n_iter = iter + 1;
            let (mut gram, rhs_ref, x_bar_ref, y_bar) = if is_cpu {
                let yb = Self::quantile_fused_cpu_pass(
                    x,
                    y,
                    sw_slice,
                    inv_n,
                    &w,
                    b,
                    &x_shift,
                    y_shift,
                    eps,
                    q_shift,
                    self.fit_intercept,
                    &mut gram_data,
                    &mut rhs,
                    &mut sum_wt_z,
                    &mut u_t,
                    &mut x_bar,
                );
                let g_mat = Matrix::from_vec(p, p, std::mem::take(&mut gram_data))?;
                (g_mat, rhs.as_slice(), x_bar.as_slice(), yb)
            } else {
                let preds = compute_linear_eta(&backend, x, &w, b)?;
                for i in 0..n {
                    let r = y[i] - preds[i];
                    let d = r.abs().max(eps);
                    wt[i] = sw_slice.map_or(inv_n, |s| s[i]) / (2.0 * d);
                    y_tilde[i] = y[i] + d * q_shift;
                }
                let (g_mat, r_vec, xb_vec, yb) =
                    compute_weighted_gram_and_rhs(&backend, x, &y_tilde, &wt, self.fit_intercept)?;
                rhs = r_vec;
                x_bar = xb_vec;
                (g_mat, rhs.as_slice(), x_bar.as_slice(), yb)
            };

            w_new.copy_from_slice(&w);
            if self.alpha == 0.0 && p <= 256 {
                gram.add_ridge_diagonal(1e-12);
                if let Ok(sol) = solve_cholesky(&gram, rhs_ref) {
                    w_new.copy_from_slice(&sol);
                }
            } else {
                // Warm-started Coordinate Descent for L1-penalized weighted least squares
                for (j, gw_j) in gw.iter_mut().enumerate() {
                    *gw_j = dot_unrolled(&gram.data[j * p..(j + 1) * p], &w_new);
                }
                for _cd in 0..250 {
                    let mut cd_delta = 0.0_f64;
                    for j in 0..p {
                        let g_jj = gram.data[j * p + j];
                        if g_jj <= 1e-15 {
                            if w_new[j] != 0.0 {
                                let diff = -w_new[j];
                                w_new[j] = 0.0;
                                axpy_add_unrolled(&mut gw, &gram.data[j * p..(j + 1) * p], diff);
                            }
                            continue;
                        }
                        let w_old = w_new[j];
                        let z = rhs_ref[j] - gw[j] + g_jj * w_old;
                        let new_val =
                            apply_scalar_op(z, ElementwiseOp::SoftThreshold { lambda: self.alpha })
                                / g_jj;
                        let diff = new_val - w_old;
                        if diff != 0.0 {
                            w_new[j] = new_val;
                            axpy_add_unrolled(&mut gw, &gram.data[j * p..(j + 1) * p], diff);
                            cd_delta = cd_delta.max(diff.abs());
                        }
                    }
                    if cd_delta < 1e-9 {
                        break;
                    }
                }
            }
            if is_cpu {
                gram_data = gram.data;
            }

            let b_new = if self.fit_intercept {
                y_bar - dot_unrolled(x_bar_ref, &w_new)
            } else {
                0.0
            };

            let mut max_change = (b_new - b).abs();
            for j in 0..p {
                max_change = max_change.max((w_new[j] - w[j]).abs());
            }

            w.copy_from_slice(&w_new);
            b = b_new;

            if eps > min_eps {
                if max_change < eps.max(self.tol) {
                    eps = (eps * 0.1).max(min_eps);
                }
            } else if max_change <= self.tol {
                break;
            }
        }

        self.coef_ = Some(w);
        self.intercept_ = b;
        self.n_iter_ = n_iter;
        self.n_features_in_ = Some(p);
        Ok(())
    }

    pub fn predict(&self, x: &Matrix) -> OchreResult<Vec<f64>> {
        validate_predict_shape(x, self.n_features_in_)?;
        let coef = self.coef_.as_ref().ok_or(OchreError::NotFitted)?;
        predict_glm_fused(&self.parsed_device, x, coef, self.intercept_, false)
    }

    pub fn score(&self, x: &Matrix, y: &[f64], sample_weight: Option<&[f64]>) -> OchreResult<f64> {
        let preds = self.predict(x)?;
        weighted_r2_score(y, &preds, sample_weight)
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut buf = write_header(TAG_QUANTILE_REGRESSOR);
        write_f64(&mut buf, self.quantile);
        write_f64(&mut buf, self.alpha);
        write_bool(&mut buf, self.fit_intercept);
        write_usize(&mut buf, self.max_iter);
        write_f64(&mut buf, self.tol);
        write_opt_f64_vec(&mut buf, &self.coef_);
        write_f64(&mut buf, self.intercept_);
        write_usize(&mut buf, self.n_iter_);
        write_opt_usize(&mut buf, self.n_features_in_);
        write_opt_str(&mut buf, &self.device_);
        buf
    }

    pub fn from_bytes(bytes: &[u8], device: Option<&str>) -> OchreResult<Self> {
        let mut reader = ByteReader::new(bytes);
        check_magic_and_tag(&mut reader, TAG_QUANTILE_REGRESSOR)?;
        let quantile = reader.read_f64()?;
        let alpha = reader.read_f64()?;
        let fit_intercept = reader.read_bool()?;
        let max_iter = reader.read_usize()?;
        let tol = reader.read_f64()?;
        let coef_ = reader.read_opt_f64_vec()?;
        let intercept_ = reader.read_f64()?;
        let n_iter_ = reader.read_usize()?;
        let n_features_in_ = reader.read_opt_usize()?;
        let saved_device = reader.read_opt_str()?;
        let (parsed_device, device_) =
            resolve_loaded_device(saved_device, coef_.is_some(), device)?;

        Ok(Self {
            quantile,
            alpha,
            fit_intercept,
            max_iter,
            tol,
            coef_,
            intercept_,
            n_iter_,
            n_features_in_,
            device_,
            parsed_device,
        })
    }
}

#[cfg(feature = "python")]
#[pyclass(from_py_object, name = "QuantileRegressor")]
#[derive(Clone)]
pub struct PyQuantileRegressor {
    inner: QuantileRegressor,
}

#[cfg(feature = "python")]
pymethods_with_dit!(PyQuantileRegressor, QuantileRegressor, {
    #[new]
    #[pyo3(signature = (quantile = 0.5, alpha = 1.0, fit_intercept = true, max_iter = 1000, tol = 1e-6, device = None))]
    pub fn new(
        quantile: f64,
        alpha: f64,
        fit_intercept: bool,
        max_iter: usize,
        tol: f64,
        device: Option<String>,
    ) -> PyResult<Self> {
        Ok(Self {
            inner: QuantileRegressor::new(quantile, alpha, fit_intercept, max_iter, tol, device)?,
        })
    }

    pub fn fit_buffer(
        &mut self,
        py: Python<'_>,
        x: PyBuffer<f64>,
        y: PyBuffer<f64>,
        sample_weight: Option<PyBuffer<f64>>,
    ) -> PyResult<()> {
        let mat = buffer_to_pooled_matrix(py, &x)?;
        let y_vec = buffer_to_f64_1d(py, &y)?;
        let sw_vec = match sample_weight {
            Some(sw) => Some(buffer_to_f64_1d(py, &sw)?),
            None => None,
        };
        self.inner.fit(&mat, &y_vec, sw_vec.as_deref())?;
        Ok(())
    }

    pub fn predict_buffer<'py>(
        &self,
        py: Python<'py>,
        x: PyBuffer<f64>,
    ) -> PyResult<Bound<'py, pyo3::types::PyBytes>> {
        let mat = buffer_to_pooled_matrix(py, &x)?;
        let preds = self.inner.predict(&mat)?;
        f64_slice_to_pybytes(py, &preds)
    }

    pub fn score_buffer(
        &self,
        py: Python<'_>,
        x: PyBuffer<f64>,
        y: PyBuffer<f64>,
        sample_weight: Option<PyBuffer<f64>>,
    ) -> PyResult<f64> {
        let mat = buffer_to_pooled_matrix(py, &x)?;
        let y_vec = buffer_to_f64_1d(py, &y)?;
        let sw_vec = match sample_weight {
            Some(sw) => Some(buffer_to_f64_1d(py, &sw)?),
            None => None,
        };
        Ok(self.inner.score(&mat, &y_vec, sw_vec.as_deref())?)
    }

    #[getter]
    pub fn quantile(&self) -> f64 {
        self.inner.quantile
    }
    #[getter]
    pub fn alpha(&self) -> f64 {
        self.inner.alpha
    }
    #[getter]
    pub fn fit_intercept(&self) -> bool {
        self.inner.fit_intercept
    }
    #[getter]
    pub fn max_iter(&self) -> usize {
        self.inner.max_iter
    }
    #[getter]
    pub fn tol(&self) -> f64 {
        self.inner.tol
    }
    #[getter]
    pub fn coef_(&self) -> Option<Vec<f64>> {
        self.inner.coef_.clone()
    }
    #[getter]
    pub fn intercept_(&self) -> f64 {
        self.inner.intercept_
    }
    #[getter]
    pub fn n_iter_(&self) -> usize {
        self.inner.n_iter_
    }
    #[getter]
    pub fn n_features_in_(&self) -> Option<usize> {
        self.inner.n_features_in_
    }
});

// ============================================================================
// 3. TweedieRegressor, PoissonRegressor, GammaRegressor (TAGS = 53, 51, 52)
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GlmLink {
    Identity,
    Log,
}

fn resolve_glm_link(link: &str, power: f64) -> OchreResult<GlmLink> {
    match link {
        "auto" => {
            if power <= 0.0 {
                Ok(GlmLink::Identity)
            } else {
                Ok(GlmLink::Log)
            }
        }
        "identity" => Ok(GlmLink::Identity),
        "log" => Ok(GlmLink::Log),
        other => Err(OchreError::InvalidParameter(format!(
            "Invalid link '{other}'. Expected 'auto', 'identity', or 'log'"
        ))),
    }
}

fn validate_tweedie_power(power: f64) -> OchreResult<()> {
    if !power.is_finite() || (0.0 < power && power < 1.0) {
        return Err(OchreError::InvalidParameter(format!(
            "Tweedie power ({power}) must be finite and not in (0, 1)"
        )));
    }
    Ok(())
}

fn validate_tweedie_targets(y: &[f64], power: f64) -> OchreResult<()> {
    if (power - 1.0).abs() < 1e-12 || (1.0 < power && power < 2.0) {
        for &val in y {
            if val < 0.0 {
                return Err(OchreError::InvalidParameter(format!(
                    "Target values y must be non-negative (>= 0) for power={power}, got {val}"
                )));
            }
        }
    } else if power >= 2.0 {
        for &val in y {
            if val <= 0.0 {
                return Err(OchreError::InvalidParameter(format!(
                    "Target values y must be strictly positive (> 0) for power={power}, got {val}"
                )));
            }
        }
    }
    Ok(())
}

#[inline]
fn unit_tweedie_deviance(y: f64, mu: f64, power: f64) -> f64 {
    if power == 0.0 {
        let d = y - mu;
        d * d
    } else if (power - 1.0).abs() < 1e-12 {
        let term = if y > 0.0 { y * (y / mu).ln() } else { 0.0 };
        2.0 * (term - y + mu)
    } else if (power - 2.0).abs() < 1e-12 {
        2.0 * ((mu / y).ln() + y / mu - 1.0)
    } else {
        let one_m_p = 1.0 - power;
        let two_m_p = 2.0 - power;
        let y_term = if y > 0.0 {
            y.powf(two_m_p) / (one_m_p * two_m_p)
        } else {
            0.0
        };
        2.0 * (y_term - y * mu.powf(one_m_p) / one_m_p + mu.powf(two_m_p) / two_m_p)
    }
}

fn tweedie_d2_score(
    y_true: &[f64],
    y_pred: &[f64],
    power: f64,
    sample_weight: Option<&[f64]>,
) -> OchreResult<f64> {
    if y_true.is_empty() {
        return Err(OchreError::EmptyData);
    }
    if y_true.len() != y_pred.len() {
        return Err(OchreError::LengthMismatch {
            features: y_true.len(),
            targets: y_pred.len(),
        });
    }
    validate_sample_weights(sample_weight, y_true.len())?;

    if power == 0.0 {
        return weighted_r2_score(y_true, y_pred, sample_weight);
    }

    let n = y_true.len();
    let total_w: f64 = match sample_weight {
        Some(sw) => sw.iter().sum(),
        None => n as f64,
    };
    let y_mean: f64 = match sample_weight {
        Some(sw) => {
            y_true
                .iter()
                .zip(sw.iter())
                .map(|(&y, &w)| y * w)
                .sum::<f64>()
                / total_w
        }
        None => y_true.iter().sum::<f64>() / total_w,
    };

    let mut dev_model = 0.0;
    let mut dev_null = 0.0;
    for i in 0..n {
        let w = sample_weight.map_or(1.0, |sw| sw[i]);
        let yi = y_true[i];
        let mui = y_pred[i];
        dev_model += w * unit_tweedie_deviance(yi, mui, power);
        dev_null += w * unit_tweedie_deviance(yi, y_mean, power);
    }

    if dev_null.abs() < 1e-12 {
        return Ok(if dev_model.abs() < 1e-12 { 1.0 } else { 0.0 });
    }
    Ok(1.0 - dev_model / dev_null)
}

#[derive(Debug, Clone, Copy)]
enum TweediePowerKind {
    Normal,
    Poisson,
    Half3,
    Gamma,
    General {
        one_m_p: f64,
        two_m_p: f64,
        inv_one_m_p: f64,
        inv_two_m_p: f64,
    },
}

impl TweediePowerKind {
    fn from_power(power: f64) -> Self {
        if power == 0.0 {
            Self::Normal
        } else if (power - 1.0).abs() < 1e-12 {
            Self::Poisson
        } else if (power - 1.5).abs() < 1e-12 {
            Self::Half3
        } else if (power - 2.0).abs() < 1e-12 {
            Self::Gamma
        } else {
            let one_m_p = 1.0 - power;
            let two_m_p = 2.0 - power;
            Self::General {
                one_m_p,
                two_m_p,
                inv_one_m_p: 1.0 / one_m_p,
                inv_two_m_p: 1.0 / two_m_p,
            }
        }
    }

    // Data-independent deviance constant (sum_i w_i * f(y_i)) computed once per fit
    // to eliminate redundant per-row .ln() / .powf() calls on y during optimization.
    fn precompute_loss_const(self, y: &[f64], sw_slice: Option<&[f64]>, inv_n: f64) -> f64 {
        let chunk_const = |yc: &[f64], base: usize| -> f64 {
            let mut acc = 0.0_f64;
            match self {
                Self::Normal => 0.0,
                Self::Poisson => {
                    for (i, &yi) in yc.iter().enumerate() {
                        if yi > 0.0 {
                            let wi = sw_slice.map_or(inv_n, |s| s[base + i]);
                            acc += wi * yi * (yi.ln() - 1.0);
                        }
                    }
                    acc
                }
                Self::Half3 => {
                    for (i, &yi) in yc.iter().enumerate() {
                        if yi > 0.0 {
                            let wi = sw_slice.map_or(inv_n, |s| s[base + i]);
                            acc += wi * (-4.0 * yi.sqrt());
                        }
                    }
                    acc
                }
                Self::Gamma => {
                    for (i, &yi) in yc.iter().enumerate() {
                        let wi = sw_slice.map_or(inv_n, |s| s[base + i]);
                        acc -= wi * (yi.ln() + 1.0);
                    }
                    acc
                }
                Self::General {
                    two_m_p,
                    inv_one_m_p,
                    inv_two_m_p,
                    ..
                } => {
                    let coeff = inv_one_m_p * inv_two_m_p;
                    for (i, &yi) in yc.iter().enumerate() {
                        if yi > 0.0 {
                            let wi = sw_slice.map_or(inv_n, |s| s[base + i]);
                            acc += wi * yi.powf(two_m_p) * coeff;
                        }
                    }
                    acc
                }
            }
        };

        if matches!(self, Self::Normal) {
            return 0.0;
        }
        if y.len() >= FUSED_PAR_THRESHOLD {
            y.par_chunks(FUSED_CHUNK_ROWS)
                .enumerate()
                .map(|(c_idx, yc)| chunk_const(yc, c_idx * FUSED_CHUNK_ROWS))
                .sum()
        } else {
            chunk_const(y, 0)
        }
    }

    #[inline(always)]
    fn loss_and_grad_mu(
        self,
        eff_link: GlmLink,
        yi: f64,
        mui: f64,
        eta_c: f64,
        wi: f64,
    ) -> (f64, f64) {
        match self {
            Self::Normal => {
                let d = mui - yi;
                let loss_var = 0.5 * wi * d * d;
                let g = match eff_link {
                    GlmLink::Identity => wi * d,
                    GlmLink::Log => wi * d * mui,
                };
                (loss_var, g)
            }
            Self::Poisson => match eff_link {
                GlmLink::Identity => {
                    let loss_var = if yi > 0.0 {
                        wi * (mui - yi * mui.ln())
                    } else {
                        wi * mui
                    };
                    (loss_var, wi * (mui - yi) / mui)
                }
                GlmLink::Log => (wi * (mui - yi * eta_c), wi * (mui - yi)),
            },
            Self::Half3 => {
                let sqrt_mu = mui.sqrt();
                let inv_sqrt_mu = 1.0 / sqrt_mu;
                let loss_var = wi * 2.0 * (yi * inv_sqrt_mu + sqrt_mu);
                let g = match eff_link {
                    GlmLink::Identity => wi * (mui - yi) * (inv_sqrt_mu / mui),
                    GlmLink::Log => wi * (mui - yi) * inv_sqrt_mu,
                };
                (loss_var, g)
            }
            Self::Gamma => {
                let inv_mu = 1.0 / mui;
                match eff_link {
                    GlmLink::Identity => (
                        wi * (mui.ln() + yi * inv_mu),
                        wi * (mui - yi) * (inv_mu * inv_mu),
                    ),
                    GlmLink::Log => {
                        let ratio = yi * inv_mu;
                        (wi * (eta_c + ratio), wi * (1.0 - ratio))
                    }
                }
            }
            Self::General {
                one_m_p,
                inv_one_m_p,
                inv_two_m_p,
                ..
            } => {
                let mu_1mp = match eff_link {
                    GlmLink::Identity => mui.powf(one_m_p),
                    GlmLink::Log => (one_m_p * eta_c).exp(),
                };
                let mu_2mp = mu_1mp * mui;
                let loss_var = wi * (mu_2mp * inv_two_m_p - yi * mu_1mp * inv_one_m_p);
                let g = match eff_link {
                    GlmLink::Identity => wi * (mui - yi) * (mu_1mp / mui),
                    GlmLink::Log => wi * (mui - yi) * mu_1mp,
                };
                (loss_var, g)
            }
        }
    }

    #[inline(always)]
    fn loss_and_grad_eta(
        self,
        eff_link: GlmLink,
        yi: f64,
        eta: f64,
        wi: f64,
        check_pos_mu: bool,
    ) -> Option<(f64, f64)> {
        let res = match eff_link {
            GlmLink::Identity => {
                let mui = eta;
                if (check_pos_mu && mui <= 1e-15) || !mui.is_finite() {
                    return None;
                }
                self.loss_and_grad_mu(GlmLink::Identity, yi, mui, eta, wi)
            }
            GlmLink::Log => {
                let eta_c = eta.clamp(-50.0, 50.0);
                if !eta_c.is_finite() {
                    return None;
                }
                match self {
                    Self::Normal => {
                        let mui = eta_c.exp();
                        let d = mui - yi;
                        (0.5 * wi * d * d, wi * d * mui)
                    }
                    Self::Poisson => {
                        let mui = eta_c.exp();
                        (wi * (mui - yi * eta_c), wi * (mui - yi))
                    }
                    Self::Half3 => {
                        let mui = eta_c.exp();
                        let sqrt_mu = mui.sqrt();
                        let inv_sqrt_mu = 1.0 / sqrt_mu;
                        (
                            wi * 2.0 * (yi * inv_sqrt_mu + sqrt_mu),
                            wi * (mui - yi) * inv_sqrt_mu,
                        )
                    }
                    Self::Gamma => {
                        let inv_mu = (-eta_c).exp();
                        let ratio = yi * inv_mu;
                        (wi * (eta_c + ratio), wi * (1.0 - ratio))
                    }
                    Self::General {
                        one_m_p,
                        inv_one_m_p,
                        inv_two_m_p,
                        ..
                    } => {
                        let mui = eta_c.exp();
                        let mu_1mp = (one_m_p * eta_c).exp();
                        let mu_2mp = mu_1mp * mui;
                        (
                            wi * (mu_2mp * inv_two_m_p - yi * mu_1mp * inv_one_m_p),
                            wi * (mui - yi) * mu_1mp,
                        )
                    }
                }
            }
        };
        if res.0.is_finite() && res.1.is_finite() {
            Some(res)
        } else {
            None
        }
    }

    #[inline(always)]
    fn loss_only_eta(
        self,
        eff_link: GlmLink,
        yi: f64,
        eta: f64,
        wi: f64,
        check_pos_mu: bool,
    ) -> Option<f64> {
        let loss_var = match eff_link {
            GlmLink::Identity => {
                let mui = eta;
                if (check_pos_mu && mui <= 1e-15) || !mui.is_finite() {
                    return None;
                }
                match self {
                    Self::Normal => {
                        let d = mui - yi;
                        0.5 * wi * d * d
                    }
                    Self::Poisson => {
                        if yi > 0.0 {
                            wi * (mui - yi * mui.ln())
                        } else {
                            wi * mui
                        }
                    }
                    Self::Half3 => {
                        let sqrt_mu = mui.sqrt();
                        let inv_sqrt_mu = 1.0 / sqrt_mu;
                        wi * 2.0 * (yi * inv_sqrt_mu + sqrt_mu)
                    }
                    Self::Gamma => wi * (mui.ln() + yi / mui),
                    Self::General {
                        one_m_p,
                        inv_one_m_p,
                        inv_two_m_p,
                        ..
                    } => {
                        let mu_1mp = mui.powf(one_m_p);
                        let mu_2mp = mu_1mp * mui;
                        wi * (mu_2mp * inv_two_m_p - yi * mu_1mp * inv_one_m_p)
                    }
                }
            }
            GlmLink::Log => {
                let eta_c = eta.clamp(-50.0, 50.0);
                if !eta_c.is_finite() {
                    return None;
                }
                match self {
                    Self::Normal => {
                        let mui = eta_c.exp();
                        let d = mui - yi;
                        0.5 * wi * d * d
                    }
                    Self::Poisson => {
                        let mui = eta_c.exp();
                        wi * (mui - yi * eta_c)
                    }
                    Self::Half3 => {
                        let sqrt_mu = (0.5 * eta_c).exp();
                        let inv_sqrt_mu = 1.0 / sqrt_mu;
                        wi * 2.0 * (yi * inv_sqrt_mu + sqrt_mu)
                    }
                    Self::Gamma => {
                        let inv_mu = (-eta_c).exp();
                        wi * (eta_c + yi * inv_mu)
                    }
                    Self::General {
                        one_m_p,
                        inv_one_m_p,
                        inv_two_m_p,
                        ..
                    } => {
                        let mui = eta_c.exp();
                        let mu_1mp = (one_m_p * eta_c).exp();
                        let mu_2mp = mu_1mp * mui;
                        wi * (mu_2mp * inv_two_m_p - yi * mu_1mp * inv_one_m_p)
                    }
                }
            }
        };
        if loss_var.is_finite() {
            Some(loss_var)
        } else {
            None
        }
    }

    #[inline(always)]
    fn loss_grad_fisher_eta(
        self,
        eff_link: GlmLink,
        yi: f64,
        eta: f64,
        wi: f64,
        check_pos_mu: bool,
    ) -> Option<(f64, f64, f64)> {
        let res = match eff_link {
            GlmLink::Identity => {
                let mui = eta;
                if (check_pos_mu && mui <= 1e-15) || !mui.is_finite() {
                    return None;
                }
                match self {
                    Self::Normal => {
                        let d = mui - yi;
                        (0.5 * wi * d * d, wi * d, wi)
                    }
                    Self::Poisson => {
                        let loss_var = if yi > 0.0 {
                            wi * (mui - yi * mui.ln())
                        } else {
                            wi * mui
                        };
                        (loss_var, wi * (mui - yi) / mui, wi / mui)
                    }
                    Self::Half3 => {
                        let sqrt_mu = mui.sqrt();
                        let inv_sqrt_mu = 1.0 / sqrt_mu;
                        let loss_var = wi * 2.0 * (yi * inv_sqrt_mu + sqrt_mu);
                        let mu_mp = inv_sqrt_mu / mui;
                        (loss_var, wi * (mui - yi) * mu_mp, wi * mu_mp)
                    }
                    Self::Gamma => {
                        let inv_mu = 1.0 / mui;
                        let inv_mu2 = inv_mu * inv_mu;
                        (
                            wi * (mui.ln() + yi * inv_mu),
                            wi * (mui - yi) * inv_mu2,
                            wi * inv_mu2,
                        )
                    }
                    Self::General {
                        one_m_p,
                        inv_one_m_p,
                        inv_two_m_p,
                        ..
                    } => {
                        let mu_1mp = mui.powf(one_m_p);
                        let mu_2mp = mu_1mp * mui;
                        let loss_var = wi * (mu_2mp * inv_two_m_p - yi * mu_1mp * inv_one_m_p);
                        let mu_mp = mu_1mp / mui;
                        (loss_var, wi * (mui - yi) * mu_mp, wi * mu_mp)
                    }
                }
            }
            GlmLink::Log => {
                let eta_c = eta.clamp(-50.0, 50.0);
                if !eta_c.is_finite() {
                    return None;
                }
                match self {
                    Self::Normal => {
                        let mui = eta_c.exp();
                        let d = mui - yi;
                        (0.5 * wi * d * d, wi * d * mui, wi * mui * mui)
                    }
                    Self::Poisson => {
                        let mui = eta_c.exp();
                        (wi * (mui - yi * eta_c), wi * (mui - yi), wi * mui)
                    }
                    Self::Half3 => {
                        let mui = eta_c.exp();
                        let sqrt_mu = mui.sqrt();
                        let inv_sqrt_mu = 1.0 / sqrt_mu;
                        (
                            wi * 2.0 * (yi * inv_sqrt_mu + sqrt_mu),
                            wi * (mui - yi) * inv_sqrt_mu,
                            wi * sqrt_mu,
                        )
                    }
                    Self::Gamma => {
                        let inv_mu = (-eta_c).exp();
                        let ratio = yi * inv_mu;
                        (wi * (eta_c + ratio), wi * (1.0 - ratio), wi)
                    }
                    Self::General {
                        one_m_p,
                        inv_one_m_p,
                        inv_two_m_p,
                        ..
                    } => {
                        let mui = eta_c.exp();
                        let mu_1mp = (one_m_p * eta_c).exp();
                        let mu_2mp = mu_1mp * mui;
                        let loss_var = wi * (mu_2mp * inv_two_m_p - yi * mu_1mp * inv_one_m_p);
                        (loss_var, wi * (mui - yi) * mu_1mp, wi * mu_2mp)
                    }
                }
            }
        };
        if res.0.is_finite() && res.1.is_finite() && res.2.is_finite() {
            Some(res)
        } else {
            None
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn accumulate_tweedie_irls_chunk(
    x_data: &[f64],
    y_data: &[f64],
    sw_slice: Option<&[f64]>,
    inv_n: f64,
    w: &[f64],
    b_intercept: f64,
    fit_intercept: bool,
    eff_link: GlmLink,
    power_kind: TweediePowerKind,
    check_pos_mu: bool,
    grad: &mut [f64],
    hess: &mut [f64],
    u_t: &mut [[f64; GLM_TILE_ROWS]],
) -> (f64, bool) {
    let p = w.len();
    let dim = p + usize::from(fit_intercept);
    let n_rows = y_data.len();
    let mut dl = 0.0_f64;

    let mut row_start = 0usize;
    while row_start < n_rows {
        let row_end = (row_start + GLM_TILE_ROWS).min(n_rows);
        let b_len = row_end - row_start;
        if b_len < GLM_TILE_ROWS {
            for col in u_t.iter_mut() {
                col[b_len..GLM_TILE_ROWS].fill(0.0);
            }
        }

        for (b, i) in (row_start..row_end).enumerate() {
            let row = &x_data[i * p..(i + 1) * p];
            let eta = dot_unrolled(row, w) + b_intercept;
            let wi = sw_slice.map_or(inv_n, |s| s[i]);
            let Some((l_i, g_i, fisher_i)) =
                power_kind.loss_grad_fisher_eta(eff_link, y_data[i], eta, wi, check_pos_mu)
            else {
                return (f64::INFINITY, true);
            };
            dl += l_i;
            axpy_add_unrolled(&mut grad[..p], row, g_i);
            if fit_intercept {
                grad[p] += g_i;
            }
            let sw_i = fisher_i.max(0.0).sqrt();
            for j in 0..p {
                u_t[j][b] = sw_i * row[j];
            }
            if fit_intercept {
                u_t[p][b] = sw_i;
            }
        }

        accumulate_gram_upper_64(u_t, hess, dim);
        row_start = row_end;
    }

    (dl, false)
}

#[allow(clippy::too_many_arguments)]
fn tweedie_irls_fused_cpu_pass(
    x: &Matrix,
    y: &[f64],
    sw_slice: Option<&[f64]>,
    inv_n: f64,
    theta: &[f64],
    fit_intercept: bool,
    eff_link: GlmLink,
    power_kind: TweediePowerKind,
    check_pos_mu: bool,
    grad: &mut [f64],
    hess: &mut [f64],
    u_t: &mut [[f64; GLM_TILE_ROWS]],
) -> (f64, bool) {
    let n = x.rows;
    let p = x.cols;
    let dim = p + usize::from(fit_intercept);
    let w = &theta[..p];
    let b_intercept = if fit_intercept { theta[p] } else { 0.0 };

    if n >= 1024 && n * dim >= 16_384 {
        let chunk_rows = GLM_IRLS_CHUNK_ROWS;
        let (dl, g_par, h_par, invalid) = x
            .data
            .par_chunks(chunk_rows * p)
            .zip(y.par_chunks(chunk_rows))
            .enumerate()
            .fold(
                || {
                    (
                        0.0_f64,
                        vec![0.0; dim],
                        vec![0.0; dim * dim],
                        vec![[0.0f64; GLM_TILE_ROWS]; dim],
                        false,
                    )
                },
                |(mut l_dl, mut l_g, mut l_h, mut l_ut, l_inv), (c_idx, (xc, yc))| {
                    if l_inv {
                        return (l_dl, l_g, l_h, l_ut, true);
                    }
                    let base = c_idx * chunk_rows;
                    let sw_sub = sw_slice.map(|s| &s[base..base + yc.len()]);
                    let (c_dl, c_inv) = accumulate_tweedie_irls_chunk(
                        xc,
                        yc,
                        sw_sub,
                        inv_n,
                        w,
                        b_intercept,
                        fit_intercept,
                        eff_link,
                        power_kind,
                        check_pos_mu,
                        &mut l_g,
                        &mut l_h,
                        &mut l_ut,
                    );
                    if c_inv {
                        return (0.0, l_g, l_h, l_ut, true);
                    }
                    l_dl += c_dl;
                    (l_dl, l_g, l_h, l_ut, false)
                },
            )
            .map(|(dl, g, h, _, inv)| (dl, g, h, inv))
            .reduce(
                || (0.0_f64, vec![0.0; dim], vec![0.0; dim * dim], false),
                |(dl1, mut g1, mut h1, inv1), (dl2, g2, h2, inv2)| {
                    if inv1 || inv2 {
                        return (0.0, g1, h1, true);
                    }
                    for j in 0..dim {
                        g1[j] += g2[j];
                    }
                    for idx in 0..dim * dim {
                        h1[idx] += h2[idx];
                    }
                    (dl1 + dl2, g1, h1, false)
                },
            );
        if invalid {
            return (f64::INFINITY, true);
        }
        grad.copy_from_slice(&g_par);
        hess.copy_from_slice(&h_par);
        mirror_upper_to_lower_slice(hess, dim);
        (dl, false)
    } else {
        grad.fill(0.0);
        hess.fill(0.0);
        let (dl, invalid) = accumulate_tweedie_irls_chunk(
            &x.data,
            y,
            sw_slice,
            inv_n,
            w,
            b_intercept,
            fit_intercept,
            eff_link,
            power_kind,
            check_pos_mu,
            grad,
            hess,
            u_t,
        );
        if invalid {
            return (f64::INFINITY, true);
        }
        mirror_upper_to_lower_slice(hess, dim);
        (dl, false)
    }
}

#[allow(clippy::too_many_arguments)]
fn tweedie_gamma_log_grad_cpu_pass(
    x: &Matrix,
    y: &[f64],
    sw_slice: Option<&[f64]>,
    inv_n: f64,
    theta: &[f64],
    fit_intercept: bool,
    grad: &mut [f64],
) -> (f64, bool) {
    let n = x.rows;
    let p = x.cols;
    let dim = p + usize::from(fit_intercept);
    let w = &theta[..p];
    let b_intercept = if fit_intercept { theta[p] } else { 0.0 };

    if n >= 1024 && n * dim >= 16_384 {
        let chunk_rows = GLM_IRLS_CHUNK_ROWS;
        let (dl, g_par, invalid) = x
            .data
            .par_chunks(chunk_rows * p)
            .zip(y.par_chunks(chunk_rows))
            .enumerate()
            .fold(
                || (0.0_f64, vec![0.0; dim], false),
                |(mut l_dl, mut l_g, mut l_inv), (c_idx, (xc, yc))| {
                    if l_inv {
                        return (l_dl, l_g, true);
                    }
                    let base = c_idx * chunk_rows;
                    for (i, &yi) in yc.iter().enumerate() {
                        let row = &xc[i * p..(i + 1) * p];
                        let eta_c = (dot_unrolled(row, w) + b_intercept).clamp(-50.0, 50.0);
                        if !eta_c.is_finite() {
                            l_inv = true;
                            break;
                        }
                        let wi = sw_slice.map_or(inv_n, |s| s[base + i]);
                        let ratio = yi * (-eta_c).exp();
                        let l_i = wi * (eta_c + ratio);
                        let g_i = wi * (1.0 - ratio);
                        if !l_i.is_finite() || !g_i.is_finite() {
                            l_inv = true;
                            break;
                        }
                        l_dl += l_i;
                        axpy_add_unrolled(&mut l_g[..p], row, g_i);
                        if fit_intercept {
                            l_g[p] += g_i;
                        }
                    }
                    (l_dl, l_g, l_inv)
                },
            )
            .reduce(
                || (0.0_f64, vec![0.0; dim], false),
                |(dl1, mut g1, inv1), (dl2, g2, inv2)| {
                    if inv1 || inv2 {
                        return (0.0, g1, true);
                    }
                    for j in 0..dim {
                        g1[j] += g2[j];
                    }
                    (dl1 + dl2, g1, false)
                },
            );
        if invalid {
            return (f64::INFINITY, true);
        }
        grad.copy_from_slice(&g_par);
        (dl, false)
    } else {
        grad.fill(0.0);
        let mut dl = 0.0_f64;
        for (i, &yi) in y.iter().enumerate().take(n) {
            let row = &x.data[i * p..(i + 1) * p];
            let eta_c = (dot_unrolled(row, w) + b_intercept).clamp(-50.0, 50.0);
            if !eta_c.is_finite() {
                return (f64::INFINITY, true);
            }
            let wi = sw_slice.map_or(inv_n, |s| s[i]);
            let ratio = yi * (-eta_c).exp();
            let l_i = wi * (eta_c + ratio);
            let g_i = wi * (1.0 - ratio);
            if !l_i.is_finite() || !g_i.is_finite() {
                return (f64::INFINITY, true);
            }
            dl += l_i;
            axpy_add_unrolled(&mut grad[..p], row, g_i);
            if fit_intercept {
                grad[p] += g_i;
            }
        }
        (dl, false)
    }
}

#[allow(clippy::too_many_arguments)]
fn tweedie_loss_only_cpu(
    x: &Matrix,
    y: &[f64],
    sw_slice: Option<&[f64]>,
    inv_n: f64,
    theta: &[f64],
    fit_intercept: bool,
    eff_link: GlmLink,
    power_kind: TweediePowerKind,
    check_pos_mu: bool,
    alpha: f64,
    loss_const: f64,
) -> f64 {
    let n = x.rows;
    let p = x.cols;
    let w = &theta[..p];
    let b = if fit_intercept { theta[p] } else { 0.0 };

    let data_loss = if n >= FUSED_PAR_THRESHOLD {
        let (dl, invalid) = x
            .data
            .par_chunks(FUSED_CHUNK_ROWS * p)
            .zip(y.par_chunks(FUSED_CHUNK_ROWS))
            .enumerate()
            .fold(
                || (0.0_f64, false),
                |(mut dl, mut inv), (c_idx, (xc, yc))| {
                    if inv {
                        return (dl, true);
                    }
                    let base = c_idx * FUSED_CHUNK_ROWS;
                    for i in 0..yc.len() {
                        let row = &xc[i * p..(i + 1) * p];
                        let eta = dot_unrolled(row, w) + b;
                        let wi = sw_slice.map_or(inv_n, |s| s[base + i]);
                        let Some(l_i) =
                            power_kind.loss_only_eta(eff_link, yc[i], eta, wi, check_pos_mu)
                        else {
                            inv = true;
                            break;
                        };
                        dl += l_i;
                    }
                    (dl, inv)
                },
            )
            .reduce(
                || (0.0_f64, false),
                |(dl1, inv1), (dl2, inv2)| {
                    if inv1 || inv2 {
                        (f64::INFINITY, true)
                    } else {
                        (dl1 + dl2, false)
                    }
                },
            );
        if invalid || !dl.is_finite() {
            return f64::INFINITY;
        }
        dl
    } else {
        let mut dl = 0.0_f64;
        for i in 0..n {
            let row = &x.data[i * p..(i + 1) * p];
            let eta = dot_unrolled(row, w) + b;
            let wi = sw_slice.map_or(inv_n, |s| s[i]);
            let Some(l_i) = power_kind.loss_only_eta(eff_link, y[i], eta, wi, check_pos_mu) else {
                return f64::INFINITY;
            };
            dl += l_i;
        }
        dl
    };

    let mut reg_loss = 0.0_f64;
    for &wj in w {
        reg_loss += wj * wj;
    }
    data_loss + loss_const + 0.5 * alpha * reg_loss
}

#[derive(Debug, Clone)]
pub struct TweedieRegressor {
    pub power: f64,
    pub alpha: f64,
    pub fit_intercept: bool,
    pub link: String,
    pub max_iter: usize,
    pub tol: f64,
    pub coef_: Option<Vec<f64>>,
    pub intercept_: f64,
    pub n_iter_: usize,
    pub n_features_in_: Option<usize>,
    pub device_: Option<String>,
    parsed_device: DeviceType,
}

impl TweedieRegressor {
    pub fn new(
        power: f64,
        alpha: f64,
        fit_intercept: bool,
        link: String,
        max_iter: usize,
        tol: f64,
        device: Option<String>,
    ) -> OchreResult<Self> {
        validate_tweedie_power(power)?;
        validate_alpha(alpha)?;
        let _ = resolve_glm_link(&link, power)?;
        validate_max_iter(max_iter)?;
        validate_tol(tol)?;

        let dev_str = device.as_deref().unwrap_or("auto");
        let parsed_device = parse_device(Some(dev_str))?;
        let resolved_str = parsed_device.to_string();

        Ok(Self {
            power,
            alpha,
            fit_intercept,
            link,
            max_iter,
            tol,
            coef_: None,
            intercept_: 0.0,
            n_iter_: 0,
            n_features_in_: None,
            device_: Some(resolved_str),
            parsed_device,
        })
    }

    pub fn set_device(&mut self, device: Option<String>) -> OchreResult<()> {
        let dev_str = device.as_deref().unwrap_or("auto");
        let parsed = parse_device(Some(dev_str))?;
        self.parsed_device = parsed.clone();
        self.device_ = Some(parsed.to_string());
        Ok(())
    }

    pub fn fit(&mut self, x: &Matrix, y: &[f64], sample_weight: Option<&[f64]>) -> OchreResult<()> {
        validate_fit_inputs(x, y, sample_weight)?;
        validate_tweedie_targets(y, self.power)?;
        let eff_link = resolve_glm_link(&self.link, self.power)?;

        let n = x.rows;
        let p = x.cols;
        let inv_n = 1.0 / (n as f64);
        let sw_norm_opt: Option<Vec<f64>> = sample_weight.map(|sw| {
            let s: f64 = sw.iter().sum();
            sw.iter().map(|&v| v / s).collect()
        });
        let sw_slice = sw_norm_opt.as_deref();

        let y_mean: f64 = match sw_slice {
            Some(sw) => y.iter().zip(sw.iter()).map(|(&yi, &wi)| yi * wi).sum(),
            None => y.iter().sum::<f64>() * inv_n,
        };
        let backend = effective_backend(&self.parsed_device, n, p);

        let dim = p + usize::from(self.fit_intercept);
        let mut init_theta = vec![0.0; dim];
        if self.fit_intercept {
            init_theta[p] = match eff_link {
                GlmLink::Identity => y_mean,
                GlmLink::Log => y_mean.max(1e-12).ln(),
            };
        }

        let power = self.power;
        let power_kind = TweediePowerKind::from_power(power);
        let alpha = self.alpha;
        let fit_intercept = self.fit_intercept;
        let is_cpu = matches!(backend, Backend::Cpu);
        let check_pos_mu = eff_link == GlmLink::Identity && power > 0.0;

        let loss_const = power_kind.precompute_loss_const(y, sw_slice, inv_n);
        let mut irls_iters = 0usize;
        let mut irls_converged = false;
        let use_irls = p <= 256 && (is_cpu || n.saturating_mul(p) <= 1_048_576);

        if use_irls {
            let irls_max_iters = self.max_iter.min(25);
            let mut grad = vec![0.0; dim];
            let mut cand_grad = vec![0.0; dim];
            let mut neg_grad = vec![0.0; dim];
            let mut hess_data = vec![0.0; dim * dim];
            let mut cand_hess_data = vec![0.0; dim * dim];
            let mut cand_theta = vec![0.0; dim];
            let mut u_t = if n >= 1024 && n * dim >= 16_384 {
                Vec::new()
            } else {
                vec![[0.0f64; GLM_TILE_ROWS]; dim]
            };

            let add_reg_and_const =
                |theta: &[f64], data_loss: f64, g: &mut [f64], h: &mut [f64]| -> f64 {
                    let mut reg_loss = 0.0;
                    for j in 0..p {
                        let wj = theta[j];
                        reg_loss += wj * wj;
                        g[j] += alpha * wj;
                        h[j * dim + j] += alpha;
                    }
                    data_loss + loss_const + 0.5 * alpha * reg_loss
                };

            let const_hess =
                matches!(power_kind, TweediePowerKind::Gamma) && eff_link == GlmLink::Log;
            let add_reg_grad_only = |theta: &[f64], data_loss: f64, g: &mut [f64]| -> f64 {
                let mut reg_loss = 0.0;
                for j in 0..p {
                    let wj = theta[j];
                    reg_loss += wj * wj;
                    g[j] += alpha * wj;
                }
                data_loss + loss_const + 0.5 * alpha * reg_loss
            };

            let (init_data_loss, init_invalid) = tweedie_irls_fused_cpu_pass(
                x,
                y,
                sw_slice,
                inv_n,
                &init_theta,
                fit_intercept,
                eff_link,
                power_kind,
                check_pos_mu,
                &mut grad,
                &mut hess_data,
                &mut u_t,
            );
            if !init_invalid && init_data_loss.is_finite() {
                let mut loss =
                    add_reg_and_const(&init_theta, init_data_loss, &mut grad, &mut hess_data);
                let mut grad_valid = true;
                let c1 = 1e-4_f64;

                for _ in 0..irls_max_iters {
                    let g_inf = grad.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
                    if g_inf <= self.tol {
                        irls_converged = true;
                        break;
                    }

                    for d in 0..dim {
                        neg_grad[d] = -grad[d];
                    }
                    let hess_mat = Matrix::from_vec(dim, dim, std::mem::take(&mut hess_data))?;
                    let delta_res = solve_cholesky(&hess_mat, &neg_grad);
                    hess_data = hess_mat.data;
                    let Ok(delta) = delta_res else {
                        break;
                    };
                    if !delta.iter().all(|v| v.is_finite()) {
                        break;
                    }
                    let dg = dot_unrolled(&grad, &delta);
                    if !dg.is_finite() || dg >= 0.0 {
                        break;
                    }

                    // Optimistic full Newton step (step = 1.0): compute loss, grad, and (if non-constant) Hessian in one pass.
                    for d in 0..dim {
                        cand_theta[d] = init_theta[d] + delta[d];
                    }
                    let cand_loss = if const_hess {
                        let (cand_data_loss, cand_invalid) = tweedie_gamma_log_grad_cpu_pass(
                            x,
                            y,
                            sw_slice,
                            inv_n,
                            &cand_theta,
                            fit_intercept,
                            &mut cand_grad,
                        );
                        if !cand_invalid && cand_data_loss.is_finite() {
                            add_reg_grad_only(&cand_theta, cand_data_loss, &mut cand_grad)
                        } else {
                            f64::INFINITY
                        }
                    } else {
                        let (cand_data_loss, cand_invalid) = tweedie_irls_fused_cpu_pass(
                            x,
                            y,
                            sw_slice,
                            inv_n,
                            &cand_theta,
                            fit_intercept,
                            eff_link,
                            power_kind,
                            check_pos_mu,
                            &mut cand_grad,
                            &mut cand_hess_data,
                            &mut u_t,
                        );
                        if !cand_invalid && cand_data_loss.is_finite() {
                            add_reg_and_const(
                                &cand_theta,
                                cand_data_loss,
                                &mut cand_grad,
                                &mut cand_hess_data,
                            )
                        } else {
                            f64::INFINITY
                        }
                    };

                    if cand_loss.is_finite() && cand_loss <= loss + c1 * dg {
                        init_theta.copy_from_slice(&cand_theta);
                        std::mem::swap(&mut grad, &mut cand_grad);
                        if !const_hess {
                            std::mem::swap(&mut hess_data, &mut cand_hess_data);
                        }
                        loss = cand_loss;
                        grad_valid = true;
                        irls_iters += 1;
                        continue;
                    }

                    // Step = 1.0 rejected: fall back to loss-only Armijo backtracking.
                    let mut step = 0.5_f64;
                    let mut accepted = false;
                    for _ in 1..20 {
                        for d in 0..dim {
                            cand_theta[d] = init_theta[d] + step * delta[d];
                        }
                        let bt_loss = tweedie_loss_only_cpu(
                            x,
                            y,
                            sw_slice,
                            inv_n,
                            &cand_theta,
                            fit_intercept,
                            eff_link,
                            power_kind,
                            check_pos_mu,
                            alpha,
                            loss_const,
                        );
                        if bt_loss.is_finite() && bt_loss <= loss + c1 * step * dg {
                            init_theta.copy_from_slice(&cand_theta);
                            accepted = true;
                            break;
                        }
                        step *= 0.5;
                    }
                    if !accepted {
                        break;
                    }
                    irls_iters += 1;
                    if irls_iters < irls_max_iters {
                        let (next_data_loss, next_invalid) = tweedie_irls_fused_cpu_pass(
                            x,
                            y,
                            sw_slice,
                            inv_n,
                            &init_theta,
                            fit_intercept,
                            eff_link,
                            power_kind,
                            check_pos_mu,
                            &mut grad,
                            &mut hess_data,
                            &mut u_t,
                        );
                        if next_invalid || !next_data_loss.is_finite() {
                            grad_valid = false;
                            break;
                        }
                        loss = add_reg_and_const(
                            &init_theta,
                            next_data_loss,
                            &mut grad,
                            &mut hess_data,
                        );
                        grad_valid = true;
                    } else {
                        grad_valid = false;
                    }
                }

                if !irls_converged
                    && grad_valid
                    && grad.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs())) <= self.tol
                {
                    irls_converged = true;
                }
            }
        }

        let (theta, n_iter) = if irls_converged || irls_iters >= self.max_iter {
            (init_theta, irls_iters)
        } else {
            let (lbfgs_theta, lbfgs_iters) = run_lbfgs(
                init_theta,
                self.max_iter.saturating_sub(irls_iters),
                self.tol,
                |_| {},
                |t, grad_out| {
                    let w = &t[..p];
                    let b = if fit_intercept { t[p] } else { 0.0 };

                    let (data_loss, grad_b) = if is_cpu {
                        if n >= FUSED_PAR_THRESHOLD {
                            let (dl, gb, gw, invalid) = x
                                .data
                                .par_chunks(FUSED_CHUNK_ROWS * p)
                                .zip(y.par_chunks(FUSED_CHUNK_ROWS))
                                .enumerate()
                                .fold(
                                    || (0.0_f64, 0.0_f64, vec![0.0_f64; p], false),
                                    |(mut dl, mut gb, mut gw, mut inv), (c_idx, (xc, yc))| {
                                        if inv {
                                            return (dl, gb, gw, true);
                                        }
                                        let base = c_idx * FUSED_CHUNK_ROWS;
                                        for i in 0..yc.len() {
                                            let row = &xc[i * p..(i + 1) * p];
                                            let eta = dot_unrolled(row, w) + b;
                                            let wi = sw_slice.map_or(inv_n, |s| s[base + i]);
                                            let Some((l_i, g)) = power_kind.loss_and_grad_eta(
                                                eff_link,
                                                yc[i],
                                                eta,
                                                wi,
                                                check_pos_mu,
                                            ) else {
                                                inv = true;
                                                break;
                                            };
                                            dl += l_i;
                                            gb += g;
                                            axpy_add_unrolled(&mut gw, row, g);
                                        }
                                        (dl, gb, gw, inv)
                                    },
                                )
                                .reduce(
                                    || (0.0_f64, 0.0_f64, vec![0.0_f64; p], false),
                                    |(dl1, gb1, mut gw1, inv1), (dl2, gb2, gw2, inv2)| {
                                        if inv1 || inv2 {
                                            return (0.0, 0.0, gw1, true);
                                        }
                                        for j in 0..p {
                                            gw1[j] += gw2[j];
                                        }
                                        (dl1 + dl2, gb1 + gb2, gw1, false)
                                    },
                                );
                            if invalid {
                                return Ok(f64::INFINITY);
                            }
                            grad_out[..p].copy_from_slice(&gw);
                            (dl + loss_const, gb)
                        } else {
                            grad_out[..p].fill(0.0);
                            let mut dl = 0.0;
                            let mut gb = 0.0;
                            for i in 0..n {
                                let row = &x.data[i * p..(i + 1) * p];
                                let eta = dot_unrolled(row, w) + b;
                                let wi = sw_slice.map_or(inv_n, |s| s[i]);
                                let Some((l_i, g)) = power_kind.loss_and_grad_eta(
                                    eff_link,
                                    y[i],
                                    eta,
                                    wi,
                                    check_pos_mu,
                                ) else {
                                    return Ok(f64::INFINITY);
                                };
                                dl += l_i;
                                gb += g;
                                axpy_add_unrolled(&mut grad_out[..p], row, g);
                            }
                            (dl + loss_const, gb)
                        }
                    } else {
                        let eta = compute_linear_eta(&backend, x, w, b)?;
                        let mut eta_opt: Option<Vec<f64>> = None;
                        let mu: Vec<f64> = match eff_link {
                            GlmLink::Identity => eta,
                            GlmLink::Log => {
                                let m = if n >= SMALL_VEC_GPU_THRESHOLD {
                                    let clamped: Vec<f64> =
                                        eta.iter().map(|&v| v.clamp(-50.0, 50.0)).collect();
                                    let eta_mat = Matrix::from_vec(n, 1, clamped)?;
                                    backend.elementwise_op(&eta_mat, ElementwiseOp::Exp)?.data
                                } else {
                                    eta.iter().map(|&v| v.clamp(-50.0, 50.0).exp()).collect()
                                };
                                eta_opt = Some(eta);
                                m
                            }
                        };

                        let mut dl = 0.0;
                        let mut grad_eta = vec![0.0; n];
                        let mut gb = 0.0;
                        for i in 0..n {
                            let mui = mu[i];
                            if (check_pos_mu && mui <= 1e-15) || !mui.is_finite() {
                                return Ok(f64::INFINITY);
                            }
                            let eta_c = eta_opt.as_deref().map_or(0.0, |e| e[i].clamp(-50.0, 50.0));
                            let wi = sw_slice.map_or(inv_n, |s| s[i]);
                            let (l_i, g) =
                                power_kind.loss_and_grad_mu(eff_link, y[i], mui, eta_c, wi);
                            if !l_i.is_finite() || !g.is_finite() {
                                return Ok(f64::INFINITY);
                            }
                            dl += l_i;
                            grad_eta[i] = g;
                            gb += g;
                        }
                        let grad_w = compute_xt_r(&backend, x, &grad_eta)?;
                        grad_out[..p].copy_from_slice(&grad_w);
                        (dl + loss_const, gb)
                    };

                    let mut reg_loss = 0.0;
                    for j in 0..p {
                        let wj = w[j];
                        reg_loss += wj * wj;
                        grad_out[j] += alpha * wj;
                    }
                    if fit_intercept {
                        grad_out[p] = grad_b;
                    }

                    Ok(data_loss + 0.5 * alpha * reg_loss)
                },
            )?;
            (lbfgs_theta, irls_iters + lbfgs_iters)
        };

        self.coef_ = Some(theta[..p].to_vec());
        self.intercept_ = if self.fit_intercept { theta[p] } else { 0.0 };
        self.n_iter_ = n_iter;
        self.n_features_in_ = Some(p);
        Ok(())
    }

    pub fn predict(&self, x: &Matrix) -> OchreResult<Vec<f64>> {
        validate_predict_shape(x, self.n_features_in_)?;
        let coef = self.coef_.as_ref().ok_or(OchreError::NotFitted)?;
        let eff_link = resolve_glm_link(&self.link, self.power)?;
        predict_glm_fused(
            &self.parsed_device,
            x,
            coef,
            self.intercept_,
            eff_link == GlmLink::Log,
        )
    }

    pub fn score(&self, x: &Matrix, y: &[f64], sample_weight: Option<&[f64]>) -> OchreResult<f64> {
        let preds = self.predict(x)?;
        tweedie_d2_score(y, &preds, self.power, sample_weight)
    }

    fn to_bytes_with_tag(&self, tag: u8) -> Vec<u8> {
        let mut buf = write_header(tag);
        write_f64(&mut buf, self.power);
        write_f64(&mut buf, self.alpha);
        write_bool(&mut buf, self.fit_intercept);
        write_str(&mut buf, &self.link);
        write_usize(&mut buf, self.max_iter);
        write_f64(&mut buf, self.tol);
        write_opt_f64_vec(&mut buf, &self.coef_);
        write_f64(&mut buf, self.intercept_);
        write_usize(&mut buf, self.n_iter_);
        write_opt_usize(&mut buf, self.n_features_in_);
        write_opt_str(&mut buf, &self.device_);
        buf
    }

    fn from_bytes_with_tag(
        bytes: &[u8],
        expected_tag: u8,
        device: Option<&str>,
    ) -> OchreResult<Self> {
        let mut reader = ByteReader::new(bytes);
        check_magic_and_tag(&mut reader, expected_tag)?;
        let power = reader.read_f64()?;
        let alpha = reader.read_f64()?;
        let fit_intercept = reader.read_bool()?;
        let link = reader.read_str()?;
        let max_iter = reader.read_usize()?;
        let tol = reader.read_f64()?;
        let coef_ = reader.read_opt_f64_vec()?;
        let intercept_ = reader.read_f64()?;
        let n_iter_ = reader.read_usize()?;
        let n_features_in_ = reader.read_opt_usize()?;
        let saved_device = reader.read_opt_str()?;
        let (parsed_device, device_) =
            resolve_loaded_device(saved_device, coef_.is_some(), device)?;

        Ok(Self {
            power,
            alpha,
            fit_intercept,
            link,
            max_iter,
            tol,
            coef_,
            intercept_,
            n_iter_,
            n_features_in_,
            device_,
            parsed_device,
        })
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        self.to_bytes_with_tag(TAG_TWEEDIE_REGRESSOR)
    }

    pub fn from_bytes(bytes: &[u8], device: Option<&str>) -> OchreResult<Self> {
        Self::from_bytes_with_tag(bytes, TAG_TWEEDIE_REGRESSOR, device)
    }
}

#[cfg(feature = "python")]
#[pyclass(from_py_object, name = "TweedieRegressor")]
#[derive(Clone)]
pub struct PyTweedieRegressor {
    inner: TweedieRegressor,
}

#[cfg(feature = "python")]
pymethods_with_dit!(PyTweedieRegressor, TweedieRegressor, {
    #[new]
    #[pyo3(signature = (power = 0.0, alpha = 1.0, fit_intercept = true, link = "auto".to_string(), max_iter = 100, tol = 1e-4, device = None))]
    pub fn new(
        power: f64,
        alpha: f64,
        fit_intercept: bool,
        link: String,
        max_iter: usize,
        tol: f64,
        device: Option<String>,
    ) -> PyResult<Self> {
        Ok(Self {
            inner: TweedieRegressor::new(power, alpha, fit_intercept, link, max_iter, tol, device)?,
        })
    }

    pub fn fit_buffer(
        &mut self,
        py: Python<'_>,
        x: PyBuffer<f64>,
        y: PyBuffer<f64>,
        sample_weight: Option<PyBuffer<f64>>,
    ) -> PyResult<()> {
        let mat = buffer_to_pooled_matrix(py, &x)?;
        let y_vec = buffer_to_f64_1d(py, &y)?;
        let sw_vec = match sample_weight {
            Some(sw) => Some(buffer_to_f64_1d(py, &sw)?),
            None => None,
        };
        self.inner.fit(&mat, &y_vec, sw_vec.as_deref())?;
        Ok(())
    }

    pub fn predict_buffer<'py>(
        &self,
        py: Python<'py>,
        x: PyBuffer<f64>,
    ) -> PyResult<Bound<'py, pyo3::types::PyBytes>> {
        let mat = buffer_to_pooled_matrix(py, &x)?;
        let preds = self.inner.predict(&mat)?;
        f64_slice_to_pybytes(py, &preds)
    }

    pub fn score_buffer(
        &self,
        py: Python<'_>,
        x: PyBuffer<f64>,
        y: PyBuffer<f64>,
        sample_weight: Option<PyBuffer<f64>>,
    ) -> PyResult<f64> {
        let mat = buffer_to_pooled_matrix(py, &x)?;
        let y_vec = buffer_to_f64_1d(py, &y)?;
        let sw_vec = match sample_weight {
            Some(sw) => Some(buffer_to_f64_1d(py, &sw)?),
            None => None,
        };
        Ok(self.inner.score(&mat, &y_vec, sw_vec.as_deref())?)
    }

    #[getter]
    pub fn power(&self) -> f64 {
        self.inner.power
    }
    #[getter]
    pub fn alpha(&self) -> f64 {
        self.inner.alpha
    }
    #[getter]
    pub fn fit_intercept(&self) -> bool {
        self.inner.fit_intercept
    }
    #[getter]
    pub fn link(&self) -> String {
        self.inner.link.clone()
    }
    #[getter]
    pub fn max_iter(&self) -> usize {
        self.inner.max_iter
    }
    #[getter]
    pub fn tol(&self) -> f64 {
        self.inner.tol
    }
    #[getter]
    pub fn coef_(&self) -> Option<Vec<f64>> {
        self.inner.coef_.clone()
    }
    #[getter]
    pub fn intercept_(&self) -> f64 {
        self.inner.intercept_
    }
    #[getter]
    pub fn n_iter_(&self) -> usize {
        self.inner.n_iter_
    }
    #[getter]
    pub fn n_features_in_(&self) -> Option<usize> {
        self.inner.n_features_in_
    }
});

// ============================================================================
// 4. PoissonRegressor (TAG = 51) & 5. GammaRegressor (TAG = 52)
// ============================================================================

#[derive(Debug, Clone)]
pub struct PoissonRegressor {
    inner: TweedieRegressor,
    pub device_: Option<String>,
}

impl PoissonRegressor {
    pub fn new(
        alpha: f64,
        fit_intercept: bool,
        max_iter: usize,
        tol: f64,
        device: Option<String>,
    ) -> OchreResult<Self> {
        let inner = TweedieRegressor::new(
            1.0,
            alpha,
            fit_intercept,
            "log".to_string(),
            max_iter,
            tol,
            device,
        )?;
        let device_ = inner.device_.clone();
        Ok(Self { inner, device_ })
    }

    pub fn set_device(&mut self, device: Option<String>) -> OchreResult<()> {
        self.inner.set_device(device)?;
        self.device_ = self.inner.device_.clone();
        Ok(())
    }

    pub fn fit(&mut self, x: &Matrix, y: &[f64], sample_weight: Option<&[f64]>) -> OchreResult<()> {
        self.inner.fit(x, y, sample_weight)
    }

    pub fn predict(&self, x: &Matrix) -> OchreResult<Vec<f64>> {
        self.inner.predict(x)
    }

    pub fn score(&self, x: &Matrix, y: &[f64], sample_weight: Option<&[f64]>) -> OchreResult<f64> {
        self.inner.score(x, y, sample_weight)
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        self.inner.to_bytes_with_tag(TAG_POISSON_REGRESSOR)
    }

    pub fn from_bytes(bytes: &[u8], device: Option<&str>) -> OchreResult<Self> {
        let inner = TweedieRegressor::from_bytes_with_tag(bytes, TAG_POISSON_REGRESSOR, device)?;
        let device_ = inner.device_.clone();
        Ok(Self { inner, device_ })
    }
}

#[cfg(feature = "python")]
#[pyclass(from_py_object, name = "PoissonRegressor")]
#[derive(Clone)]
pub struct PyPoissonRegressor {
    inner: PoissonRegressor,
}

#[cfg(feature = "python")]
pymethods_with_dit!(PyPoissonRegressor, PoissonRegressor, {
    #[new]
    #[pyo3(signature = (alpha = 1.0, fit_intercept = true, max_iter = 100, tol = 1e-4, device = None))]
    pub fn new(
        alpha: f64,
        fit_intercept: bool,
        max_iter: usize,
        tol: f64,
        device: Option<String>,
    ) -> PyResult<Self> {
        Ok(Self {
            inner: PoissonRegressor::new(alpha, fit_intercept, max_iter, tol, device)?,
        })
    }

    pub fn fit_buffer(
        &mut self,
        py: Python<'_>,
        x: PyBuffer<f64>,
        y: PyBuffer<f64>,
        sample_weight: Option<PyBuffer<f64>>,
    ) -> PyResult<()> {
        let mat = buffer_to_pooled_matrix(py, &x)?;
        let y_vec = buffer_to_f64_1d(py, &y)?;
        let sw_vec = match sample_weight {
            Some(sw) => Some(buffer_to_f64_1d(py, &sw)?),
            None => None,
        };
        self.inner.fit(&mat, &y_vec, sw_vec.as_deref())?;
        Ok(())
    }

    pub fn predict_buffer<'py>(
        &self,
        py: Python<'py>,
        x: PyBuffer<f64>,
    ) -> PyResult<Bound<'py, pyo3::types::PyBytes>> {
        let mat = buffer_to_pooled_matrix(py, &x)?;
        let preds = self.inner.predict(&mat)?;
        f64_slice_to_pybytes(py, &preds)
    }

    pub fn score_buffer(
        &self,
        py: Python<'_>,
        x: PyBuffer<f64>,
        y: PyBuffer<f64>,
        sample_weight: Option<PyBuffer<f64>>,
    ) -> PyResult<f64> {
        let mat = buffer_to_pooled_matrix(py, &x)?;
        let y_vec = buffer_to_f64_1d(py, &y)?;
        let sw_vec = match sample_weight {
            Some(sw) => Some(buffer_to_f64_1d(py, &sw)?),
            None => None,
        };
        Ok(self.inner.score(&mat, &y_vec, sw_vec.as_deref())?)
    }

    #[getter]
    pub fn alpha(&self) -> f64 {
        self.inner.inner.alpha
    }
    #[getter]
    pub fn fit_intercept(&self) -> bool {
        self.inner.inner.fit_intercept
    }
    #[getter]
    pub fn max_iter(&self) -> usize {
        self.inner.inner.max_iter
    }
    #[getter]
    pub fn tol(&self) -> f64 {
        self.inner.inner.tol
    }
    #[getter]
    pub fn coef_(&self) -> Option<Vec<f64>> {
        self.inner.inner.coef_.clone()
    }
    #[getter]
    pub fn intercept_(&self) -> f64 {
        self.inner.inner.intercept_
    }
    #[getter]
    pub fn n_iter_(&self) -> usize {
        self.inner.inner.n_iter_
    }
    #[getter]
    pub fn n_features_in_(&self) -> Option<usize> {
        self.inner.inner.n_features_in_
    }
});

#[derive(Debug, Clone)]
pub struct GammaRegressor {
    inner: TweedieRegressor,
    pub device_: Option<String>,
}

impl GammaRegressor {
    pub fn new(
        alpha: f64,
        fit_intercept: bool,
        max_iter: usize,
        tol: f64,
        device: Option<String>,
    ) -> OchreResult<Self> {
        let inner = TweedieRegressor::new(
            2.0,
            alpha,
            fit_intercept,
            "log".to_string(),
            max_iter,
            tol,
            device,
        )?;
        let device_ = inner.device_.clone();
        Ok(Self { inner, device_ })
    }

    pub fn set_device(&mut self, device: Option<String>) -> OchreResult<()> {
        self.inner.set_device(device)?;
        self.device_ = self.inner.device_.clone();
        Ok(())
    }

    pub fn fit(&mut self, x: &Matrix, y: &[f64], sample_weight: Option<&[f64]>) -> OchreResult<()> {
        self.inner.fit(x, y, sample_weight)
    }

    pub fn predict(&self, x: &Matrix) -> OchreResult<Vec<f64>> {
        self.inner.predict(x)
    }

    pub fn score(&self, x: &Matrix, y: &[f64], sample_weight: Option<&[f64]>) -> OchreResult<f64> {
        self.inner.score(x, y, sample_weight)
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        self.inner.to_bytes_with_tag(TAG_GAMMA_REGRESSOR)
    }

    pub fn from_bytes(bytes: &[u8], device: Option<&str>) -> OchreResult<Self> {
        let inner = TweedieRegressor::from_bytes_with_tag(bytes, TAG_GAMMA_REGRESSOR, device)?;
        let device_ = inner.device_.clone();
        Ok(Self { inner, device_ })
    }
}

#[cfg(feature = "python")]
#[pyclass(from_py_object, name = "GammaRegressor")]
#[derive(Clone)]
pub struct PyGammaRegressor {
    inner: GammaRegressor,
}

#[cfg(feature = "python")]
pymethods_with_dit!(PyGammaRegressor, GammaRegressor, {
    #[new]
    #[pyo3(signature = (alpha = 1.0, fit_intercept = true, max_iter = 100, tol = 1e-4, device = None))]
    pub fn new(
        alpha: f64,
        fit_intercept: bool,
        max_iter: usize,
        tol: f64,
        device: Option<String>,
    ) -> PyResult<Self> {
        Ok(Self {
            inner: GammaRegressor::new(alpha, fit_intercept, max_iter, tol, device)?,
        })
    }

    pub fn fit_buffer(
        &mut self,
        py: Python<'_>,
        x: PyBuffer<f64>,
        y: PyBuffer<f64>,
        sample_weight: Option<PyBuffer<f64>>,
    ) -> PyResult<()> {
        let mat = buffer_to_pooled_matrix(py, &x)?;
        let y_vec = buffer_to_f64_1d(py, &y)?;
        let sw_vec = match sample_weight {
            Some(sw) => Some(buffer_to_f64_1d(py, &sw)?),
            None => None,
        };
        self.inner.fit(&mat, &y_vec, sw_vec.as_deref())?;
        Ok(())
    }

    pub fn predict_buffer<'py>(
        &self,
        py: Python<'py>,
        x: PyBuffer<f64>,
    ) -> PyResult<Bound<'py, pyo3::types::PyBytes>> {
        let mat = buffer_to_pooled_matrix(py, &x)?;
        let preds = self.inner.predict(&mat)?;
        f64_slice_to_pybytes(py, &preds)
    }

    pub fn score_buffer(
        &self,
        py: Python<'_>,
        x: PyBuffer<f64>,
        y: PyBuffer<f64>,
        sample_weight: Option<PyBuffer<f64>>,
    ) -> PyResult<f64> {
        let mat = buffer_to_pooled_matrix(py, &x)?;
        let y_vec = buffer_to_f64_1d(py, &y)?;
        let sw_vec = match sample_weight {
            Some(sw) => Some(buffer_to_f64_1d(py, &sw)?),
            None => None,
        };
        Ok(self.inner.score(&mat, &y_vec, sw_vec.as_deref())?)
    }

    #[getter]
    pub fn alpha(&self) -> f64 {
        self.inner.inner.alpha
    }
    #[getter]
    pub fn fit_intercept(&self) -> bool {
        self.inner.inner.fit_intercept
    }
    #[getter]
    pub fn max_iter(&self) -> usize {
        self.inner.inner.max_iter
    }
    #[getter]
    pub fn tol(&self) -> f64 {
        self.inner.inner.tol
    }
    #[getter]
    pub fn coef_(&self) -> Option<Vec<f64>> {
        self.inner.inner.coef_.clone()
    }
    #[getter]
    pub fn intercept_(&self) -> f64 {
        self.inner.inner.intercept_
    }
    #[getter]
    pub fn n_iter_(&self) -> usize {
        self.inner.inner.n_iter_
    }
    #[getter]
    pub fn n_features_in_(&self) -> Option<usize> {
        self.inner.inner.n_features_in_
    }
});

#[cfg(feature = "python")]
pub fn register_py_classes(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyHuberRegressor>()?;
    m.add_class::<PyQuantileRegressor>()?;
    m.add_class::<PyPoissonRegressor>()?;
    m.add_class::<PyGammaRegressor>()?;
    m.add_class::<PyTweedieRegressor>()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_data(n: usize, p: usize) -> (Matrix, Vec<f64>) {
        let mut x_data = Vec::with_capacity(n * p);
        let mut y = Vec::with_capacity(n);
        let mut state: u64 = 0x1234_5678_9ABC_DEF0;
        let mut next_f64 = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            let u = ((state >> 11) as f64) / ((1u64 << 53) as f64);
            u * 2.0 - 1.0
        };
        for i in 0..n {
            let mut lin = 1.5;
            for j in 0..p {
                let v = next_f64();
                x_data.push(v);
                lin += ((j + 1) as f64 * 0.5) * v;
            }
            let noise = 0.05 * next_f64();
            let outlier = if i % 50 == 0 { 25.0 } else { 0.0 };
            y.push(lin + noise + outlier);
        }
        (Matrix::from_vec(n, p, x_data).unwrap(), y)
    }

    #[test]
    fn test_huber_small_and_large_fused() {
        for n in [200, 5000] {
            let (x, y) = synthetic_data(n, 6);
            let mut huber =
                HuberRegressor::new(1.35, 100, 1e-4, true, 1e-5, Some("cpu".to_string())).unwrap();
            huber.fit(&x, &y, None).unwrap();
            let coef = huber.coef_.as_ref().unwrap();
            assert!((coef[0] - 0.5).abs() < 0.1, "coef[0]={}", coef[0]);
            assert!((coef[1] - 1.0).abs() < 0.1, "coef[1]={}", coef[1]);
            assert!(
                (huber.intercept_ - 1.5).abs() < 0.15,
                "intercept={}",
                huber.intercept_
            );
            assert!(
                huber.n_iter_ <= 40,
                "Expected warm-started Huber to converge quickly, took {} iters",
                huber.n_iter_
            );
            let bytes = huber.to_bytes();
            let loaded = HuberRegressor::from_bytes(&bytes, Some("cpu")).unwrap();
            assert_eq!(loaded.predict(&x).unwrap(), huber.predict(&x).unwrap());
        }

        // Large-N (20k) convergence check: normalized L-BFGS stopping should converge well under max_iter
        let (x_big, y_big) = synthetic_data(20_000, 8);
        let mut huber_big =
            HuberRegressor::new(1.35, 100, 1e-4, true, 1e-5, Some("cpu".to_string())).unwrap();
        huber_big.fit(&x_big, &y_big, None).unwrap();
        let coef_big = huber_big.coef_.as_ref().unwrap();
        assert!((coef_big[0] - 0.5).abs() < 0.02, "coef[0]={}", coef_big[0]);
        assert!((coef_big[1] - 1.0).abs() < 0.02, "coef[1]={}", coef_big[1]);
        assert!(
            huber_big.n_iter_ <= 25,
            "Expected normalized Huber L-BFGS on 20k rows to converge in <=25 iters, took {}",
            huber_big.n_iter_
        );
    }

    #[test]
    fn test_glms_and_quantile_fused() {
        let n = 4500;
        let p = 4;
        let mut x_data = Vec::with_capacity(n * p);
        let mut y_pos = Vec::with_capacity(n);
        let mut state: u64 = 0xCAFE_BABE_DEAD_BEEF;
        let mut next_f64 = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((state >> 11) as f64) / ((1u64 << 53) as f64) - 0.5
        };
        for _ in 0..n {
            let mut eta = 0.5;
            for j in 0..p {
                let v = next_f64();
                x_data.push(v);
                eta += 0.3 * ((j + 1) as f64) * v;
            }
            y_pos.push(eta.exp());
        }
        let x = Matrix::from_vec(n, p, x_data).unwrap();

        let mut pois =
            PoissonRegressor::new(1e-4, true, 100, 1e-4, Some("cpu".to_string())).unwrap();
        pois.fit(&x, &y_pos, None).unwrap();
        assert!(pois.score(&x, &y_pos, None).unwrap() > 0.99);

        let mut gamma =
            GammaRegressor::new(1e-4, true, 100, 1e-4, Some("cpu".to_string())).unwrap();
        gamma.fit(&x, &y_pos, None).unwrap();
        assert!(gamma.score(&x, &y_pos, None).unwrap() > 0.99);

        let mut tweedie = TweedieRegressor::new(
            1.5,
            1e-4,
            true,
            "log".to_string(),
            100,
            1e-4,
            Some("cpu".to_string()),
        )
        .unwrap();
        tweedie.fit(&x, &y_pos, None).unwrap();
        assert!(tweedie.score(&x, &y_pos, None).unwrap() > 0.99);

        let mut quant =
            QuantileRegressor::new(0.5, 0.0, true, 100, 1e-5, Some("cpu".to_string())).unwrap();
        quant.fit(&x, &y_pos, None).unwrap();
        assert!(quant.score(&x, &y_pos, None).unwrap() > 0.90);
    }

    #[test]
    fn test_tweedie_newton_irls_and_quantile_edge_cases() {
        let n = 1500;
        let p = 6;
        let mut x_data = Vec::with_capacity(n * p);
        let mut y_lin = Vec::with_capacity(n);
        let mut y_pos = Vec::with_capacity(n);
        let mut sw = Vec::with_capacity(n);
        let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
        let mut next_f64 = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((state >> 11) as f64) / ((1u64 << 53) as f64) - 0.5
        };
        for i in 0..n {
            let mut eta = 0.0;
            for j in 0..p {
                let v = next_f64();
                x_data.push(v + 50.0); // non-zero mean to test shifted Gram centering
                eta += 0.25 * ((j + 1) as f64) * v;
            }
            y_lin.push(1.5 + eta);
            y_pos.push((0.8 + eta).exp());
            sw.push(0.5 + ((i % 5) as f64) * 0.25);
        }
        let x = Matrix::from_vec(n, p, x_data).unwrap();

        // Poisson with sample_weight + fit_intercept=false (zero true intercept)
        let x_centered =
            Matrix::from_vec(n, p, x.data.iter().map(|&v| v - 50.0).collect()).unwrap();
        let y_no_int_pos: Vec<f64> = y_pos.iter().map(|&v| v * (-0.8_f64).exp()).collect();
        let mut pois_no_int =
            PoissonRegressor::new(1e-4, false, 100, 1e-6, Some("cpu".to_string())).unwrap();
        pois_no_int
            .fit(&x_centered, &y_no_int_pos, Some(&sw))
            .unwrap();
        assert!(
            pois_no_int.inner.n_iter_ <= 15,
            "n_iter={}",
            pois_no_int.inner.n_iter_
        );
        assert!(
            pois_no_int
                .score(&x_centered, &y_no_int_pos, Some(&sw))
                .unwrap()
                > 0.99
        );

        // Tweedie Normal with identity link + intercept + sample_weight
        let mut norm_id = TweedieRegressor::new(
            0.0,
            1e-4,
            true,
            "identity".to_string(),
            100,
            1e-6,
            Some("cpu".to_string()),
        )
        .unwrap();
        norm_id.fit(&x, &y_lin, Some(&sw)).unwrap();
        assert!(norm_id.n_iter_ <= 10, "n_iter={}", norm_id.n_iter_);
        assert!(norm_id.score(&x, &y_lin, Some(&sw)).unwrap() > 0.99);

        // Gamma with log link
        let mut gamma =
            GammaRegressor::new(1e-4, true, 100, 1e-6, Some("cpu".to_string())).unwrap();
        gamma.fit(&x, &y_pos, Some(&sw)).unwrap();
        assert!(gamma.inner.n_iter_ <= 15, "n_iter={}", gamma.inner.n_iter_);
        assert!(gamma.score(&x, &y_pos, Some(&sw)).unwrap() > 0.99);

        // Quantile with alpha > 0 (CD) + non-zero feature offset (tests anchor-shifted fused pass)
        let mut quant_l1 =
            QuantileRegressor::new(0.25, 0.01, true, 200, 1e-6, Some("cpu".to_string())).unwrap();
        quant_l1.fit(&x, &y_lin, Some(&sw)).unwrap();
        assert!(quant_l1.score(&x, &y_lin, Some(&sw)).unwrap() > 0.90);

        // Quantile with fit_intercept=false
        let y_no_int: Vec<f64> = y_lin.iter().map(|&v| v - 1.5).collect();
        let mut quant_no_int =
            QuantileRegressor::new(0.5, 0.0, false, 200, 1e-6, Some("cpu".to_string())).unwrap();
        quant_no_int.fit(&x_centered, &y_no_int, None).unwrap();
        assert!(quant_no_int.score(&x_centered, &y_no_int, None).unwrap() > 0.95);
    }

    #[test]
    fn test_fused_predict_nonfinite_and_tweedie_variants() {
        // Test general Tweedie power=2.5 (uses General variant with Log link)
        let n = 1500;
        let p = 5;
        let mut x_data = Vec::with_capacity(n * p);
        let mut y_pos = Vec::with_capacity(n);
        let mut state: u64 = 0x5555_6666_7777_8888;
        let mut next_f64 = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((state >> 11) as f64) / ((1u64 << 53) as f64) - 0.5
        };
        for _ in 0..n {
            let mut eta = 0.3;
            for j in 0..p {
                let v = next_f64();
                x_data.push(v);
                eta += 0.2 * ((j + 1) as f64) * v;
            }
            y_pos.push(eta.exp());
        }
        let x = Matrix::from_vec(n, p, x_data.clone()).unwrap();

        let mut tw_gen = TweedieRegressor::new(
            2.5,
            1e-4,
            true,
            "log".to_string(),
            100,
            1e-6,
            Some("cpu".to_string()),
        )
        .unwrap();
        tw_gen.fit(&x, &y_pos, None).unwrap();
        assert!(tw_gen.score(&x, &y_pos, None).unwrap() > 0.99);

        // NaN and Inf rejection in fused parallel predict (including last tail row)
        let mut x_nan = x_data.clone();
        x_nan[(n - 1) * p + (p - 1)] = f64::NAN;
        let mat_nan = Matrix::from_vec(n, p, x_nan).unwrap();
        assert!(matches!(
            tw_gen.predict(&mat_nan),
            Err(OchreError::InvalidParameter(_))
        ));

        let mut x_inf = x_data;
        x_inf[7 * p + 2] = f64::INFINITY;
        let mat_inf = Matrix::from_vec(n, p, x_inf).unwrap();
        assert!(matches!(
            tw_gen.predict(&mat_inf),
            Err(OchreError::InvalidParameter(_))
        ));

        // Zero-coefficient model must still reject NaN/Inf in X
        let mut gamma = GammaRegressor::new(1e4, true, 50, 1e-4, Some("cpu".to_string())).unwrap();
        gamma.inner.coef_ = Some(vec![0.0; p]);
        gamma.inner.intercept_ = 1.0;
        gamma.inner.n_features_in_ = Some(p);
        assert!(matches!(
            gamma.predict(&mat_nan),
            Err(OchreError::InvalidParameter(_))
        ));
        assert!(matches!(
            gamma.predict(&mat_inf),
            Err(OchreError::InvalidParameter(_))
        ));
    }
}
