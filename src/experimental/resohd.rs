// OchreML ResoHD v3.2 Estimators (＾▽＾)
// Experimental Resonant Boosted Hyperdimensional Classifier & Regressor (v1.0.1a5 only).
// Features 64-knot Quantile-Normal X-outlier immunity, exact LOO-HIR (orders 1/2/3),
// spectral exact Hat-Matrix LOO-CV & Streaming GCV, Huber IRLS y-outlier immunity,
// pure-noise guard (stages = 0), online partial_fit, and .dit binary persistence (*≧ω≦*).

use crate::backend::get_backend;
use crate::device::{DeviceType, parse_device, resolve_loaded_device};
use crate::dit_io::{
    ByteReader, check_magic_and_tag, write_bool, write_f64, write_f64_vec, write_header,
    write_opt_str, write_str, write_usize,
};
use crate::error::{OchreError, OchreResult};
use crate::experimental::resohd_core::{
    ParsedDataset, ResoHDConfig, ResoHDPreproc, ResoHDStage, build_ridge_weights,
    build_stage_shell, compute_stage_normal_eq, eig_ridge_prepare, encode_stage_range, geomspace,
    parallel_matmul_tiled, predict_stage, run_adaptive_hir,
};
use crate::experimental::{
    AtomRecord, TAG_RESOHD_CLASSIFIER, TAG_RESOHD_REGRESSOR, read_str_f64_map, write_str_f64_map,
};
use crate::logistic_regression::{extract_sorted_classes, map_labels_to_indices};
use crate::matrix::{Matrix, solve_cholesky_multi};
use std::collections::{HashMap, HashSet};

fn merge_max_z(dst: &mut HashMap<String, f64>, src: &HashMap<String, f64>) {
    for (k, &v) in src {
        let entry = dst.entry(k.clone()).or_insert(-1e9);
        if v > *entry {
            *entry = v;
        }
    }
}

fn collect_top_resonant(
    z1: &HashMap<String, f64>,
    z2: &HashMap<String, f64>,
    z3: &HashMap<String, f64>,
    k: usize,
) -> Vec<(String, f64, f64, f64)> {
    let mut keys: HashSet<&String> = HashSet::new();
    keys.extend(z1.keys());
    keys.extend(z2.keys());
    keys.extend(z3.keys());
    let mut items: Vec<(String, f64, f64, f64)> = keys
        .into_iter()
        .map(|key| {
            (
                key.clone(),
                z1.get(key).copied().unwrap_or(0.0),
                z2.get(key).copied().unwrap_or(0.0),
                z3.get(key).copied().unwrap_or(0.0),
            )
        })
        .collect();
    items.sort_by(|a, b| {
        let ma = a.1.max(a.2).max(a.3);
        let mb = b.1.max(b.2).max(b.3);
        mb.total_cmp(&ma)
    });
    items.truncate(k);
    items
}

fn logits_to_proba(logits: &[f64], n: usize, c: usize) -> Vec<f64> {
    let mut out = vec![0.0f64; n * c];
    for i in 0..n {
        let row = &logits[i * c..(i + 1) * c];
        let max_v = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let mut sum = 0.0f64;
        for j in 0..c {
            let e = (row[j] - max_v).clamp(-40.0, 40.0).exp();
            out[i * c + j] = e;
            sum += e;
        }
        let inv = 1.0 / sum.max(1e-30);
        for j in 0..c {
            out[i * c + j] *= inv;
        }
    }
    out
}

fn cross_entropy_loss(y_idx: &[usize], logits: &[f64], c: usize) -> f64 {
    let n = y_idx.len();
    if n == 0 {
        return 0.0;
    }
    let mut total = 0.0f64;
    for (i, &yi) in y_idx.iter().enumerate() {
        let row = &logits[i * c..(i + 1) * c];
        let max_v = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let mut sum = 0.0f64;
        for &v in row {
            sum += (v - max_v).clamp(-40.0, 40.0).exp();
        }
        let log_p = (row[yi] - max_v) - sum.ln();
        total -= log_p.max(-27.631_021_115_9); // ln(1e-12)
    }
    total / (n as f64)
}

fn median_slice(vals: &[f64]) -> f64 {
    if vals.is_empty() {
        return 0.0;
    }
    let mut sorted: Vec<f64> = vals.iter().copied().filter(|v| v.is_finite()).collect();
    if sorted.is_empty() {
        return 0.0;
    }
    sorted.sort_by(|a, b| a.total_cmp(b));
    let mid = sorted.len() / 2;
    if sorted.len() % 2 == 1 {
        sorted[mid]
    } else {
        0.5 * (sorted[mid - 1] + sorted[mid])
    }
}

fn robust_mad_scale(err: &[f64], n: usize, c: usize) -> f64 {
    if n == 0 || c == 0 {
        return 1.0;
    }
    let mut col_med = vec![0.0f64; c];
    for j in 0..c {
        let col: Vec<f64> = (0..n).map(|i| err[i * c + j]).collect();
        col_med[j] = median_slice(&col);
    }
    let mut abs_dev = Vec::with_capacity(n * c);
    for i in 0..n {
        for j in 0..c {
            abs_dev.push((err[i * c + j] - col_med[j]).abs());
        }
    }
    let mad = median_slice(&abs_dev);
    let mut scale = 1.4826 * mad;
    if scale < 1e-6 {
        let mean = err.iter().sum::<f64>() / (err.len() as f64);
        let var = err.iter().map(|&v| (v - mean).powi(2)).sum::<f64>() / (err.len() as f64);
        scale = var.sqrt();
    }
    scale.max(1e-6)
}

fn huber_loss(err: &[f64], delta: f64) -> f64 {
    if err.is_empty() {
        return 0.0;
    }
    let mut total = 0.0f64;
    for &e in err {
        let ae = e.abs();
        let quad = ae.min(delta);
        let lin = ae - quad;
        total += 0.5 * quad * quad + delta * lin;
    }
    total / (err.len() as f64)
}

fn solve_ridge_update(hth: &Matrix, htr: &Matrix, lam: f64) -> OchreResult<Matrix> {
    let d_tot = hth.rows;
    let mut a = hth.clone();
    for i in 0..d_tot.saturating_sub(1) {
        a[(i, i)] += lam;
    }
    if d_tot > 0 {
        a[(d_tot - 1, d_tot - 1)] += 1e-4;
    }
    solve_cholesky_multi(&a, htr)
}

// ============================================================================
// ResoHDClassifier (v3.2) (*≧ω≦*)
// ============================================================================

/// Experimental Resonant Boosted Hyperdimensional Classifier (`ResoHD v3.2`, v1.0.1a5 only) (＾▽＾).
#[derive(Debug, Clone)]
pub struct ResoHDClassifier {
    cfg: ResoHDConfig,
    device: DeviceType,
    pub device_: Option<String>,
    preproc: ResoHDPreproc,
    pub classes_: Vec<f64>,
    base_logits_: Vec<f64>,
    stages_: Vec<ResoHDStage>,
    global_z1_: HashMap<String, f64>,
    global_z2_: HashMap<String, f64>,
    global_z3_: HashMap<String, f64>,
    pub signal_detected_: bool,
    pub n_features_in_: Option<usize>,
    fitted: bool,
}

impl ResoHDClassifier {
    /// Construct a new `ResoHDClassifier` with v3.2 defaults.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        n_stages: usize,
        probe_dim: usize,
        probe_dim_3rd: usize,
        stage_dim: usize,
        z_threshold: f64,
        bonferroni_scale: f64,
        enable_3rd_order: bool,
        top_k_keys: Option<usize>,
        use_nonlinear_mix: bool,
        use_linear_skip: bool,
        max_skip_keys: usize,
        max_probe_samples: usize,
        max_loo_samples: usize,
        chunk_size: usize,
        seed: u64,
        device: Option<String>,
    ) -> OchreResult<Self> {
        let cfg = ResoHDConfig {
            n_stages,
            probe_dim,
            probe_dim_3rd,
            stage_dim,
            z_threshold,
            bonferroni_scale: bonferroni_scale.max(1.20),
            enable_3rd_order,
            top_k_keys,
            use_nonlinear_mix,
            use_linear_skip,
            max_skip_keys,
            max_probe_samples,
            max_loo_samples,
            chunk_size,
            seed,
        };
        cfg.validate()?;
        let dev = parse_device(device.as_deref())?;
        Ok(Self {
            cfg,
            device: dev,
            device_: None,
            preproc: ResoHDPreproc::default(),
            classes_: Vec::new(),
            base_logits_: Vec::new(),
            stages_: Vec::new(),
            global_z1_: HashMap::new(),
            global_z2_: HashMap::new(),
            global_z3_: HashMap::new(),
            signal_detected_: false,
            n_features_in_: None,
            fitted: false,
        })
    }

    pub fn n_stages_fitted(&self) -> usize {
        self.stages_.len()
    }

    pub fn top_resonant_keys(&self, k: usize) -> Vec<(String, f64, f64, f64)> {
        collect_top_resonant(&self.global_z1_, &self.global_z2_, &self.global_z3_, k)
    }

    pub fn set_device(&mut self, device: Option<&str>) -> OchreResult<()> {
        self.device = parse_device(device)?;
        self.device_ = Some(self.device.to_string());
        Ok(())
    }

    /// Fit on dense tabular 2D `Matrix` features and numeric class labels.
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
        let parsed = self.preproc.fit_transform_tabular(x);
        self.fit_parsed(&parsed, y)
    }

    /// Fit on schema-free unstructured records (`Vec<AtomRecord>`) and numeric class labels.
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
        let parsed = self.preproc.fit_transform_atoms(records);
        self.fit_parsed(&parsed, y)
    }

    fn fit_parsed(&mut self, parsed: &ParsedDataset, y: &[f64]) -> OchreResult<()> {
        let classes = extract_sorted_classes(y);
        if classes.len() < 2 {
            return Err(OchreError::InsufficientClasses(classes.len()));
        }
        let y_idx = map_labels_to_indices(y, &classes)?;
        let n = y_idx.len();
        let c = classes.len();
        let backend = get_backend(&self.device);
        self.device_ = Some(self.device.to_string());

        let mut counts = vec![0.0f64; c];
        for &yi in &y_idx {
            counts[yi] += 1.0;
        }
        let base_logits: Vec<f64> = counts
            .iter()
            .map(|&cnt| (cnt / (n as f64)).clamp(1e-6, 1.0).ln())
            .collect();

        let mut f_mat = vec![0.0f64; n * c];
        for i in 0..n {
            f_mat[i * c..(i + 1) * c].copy_from_slice(&base_logits);
        }
        let mut curr_loss = cross_entropy_loss(&y_idx, &f_mat, c);

        self.classes_ = classes;
        self.base_logits_ = base_logits;
        self.stages_.clear();
        self.global_z1_.clear();
        self.global_z2_.clear();
        self.global_z3_.clear();
        self.signal_detected_ = false;

        let gammas = geomspace(0.45, 2.2, self.cfg.n_stages);
        let lam_scale = ((n as f64).sqrt() / 25.0).max(1.0);
        let lam_grid: Vec<f64> = [0.2, 1.0, 4.0, 15.0, 60.0, 250.0, 1000.0]
            .iter()
            .map(|&l| l * lam_scale)
            .collect();
        let mut escalated_3rd = false;

        for (t, &gamma_t) in gammas.iter().enumerate() {
            let proba = logits_to_proba(&f_mat, n, c);
            let mut residuals = vec![0.0f64; n * c];
            let mut newton_target = vec![0.0f64; n * c];
            for i in 0..n {
                for j in 0..c {
                    let y_oh = if j == y_idx[i] { 1.0 } else { 0.0 };
                    let r = y_oh - proba[i * c + j];
                    residuals[i * c + j] = r;
                    newton_target[i * c + j] = 4.0 * r;
                }
            }

            let probe_seed = self
                .cfg
                .seed
                .wrapping_mul(1009)
                .wrapping_add((t as u64).wrapping_mul(37))
                .wrapping_add(1);
            let hir = run_adaptive_hir(
                parsed,
                &self.preproc,
                &residuals,
                c,
                &self.cfg,
                probe_seed,
                escalated_3rd,
            );
            merge_max_z(&mut self.global_z1_, &hir.z1);
            merge_max_z(&mut self.global_z2_, &hir.z2);
            merge_max_z(&mut self.global_z3_, &hir.z3);

            if hir.w1.is_empty() && hir.w2.is_empty() && hir.w3.is_empty() {
                break;
            }

            let has_w3 = !hir.w3.is_empty();
            let mut stage = build_stage_shell(
                &self.cfg,
                &self.preproc,
                t,
                gamma_t as f32,
                hir.w1,
                hir.w2,
                hir.w3,
                &hir.z1,
            );
            let target_mat = Matrix::from_vec(n, c, newton_target)?;
            let (hth, htr, h_full_opt) = compute_stage_normal_eq(
                &backend,
                parsed,
                &self.preproc,
                &self.cfg,
                &mut stage,
                &target_mat,
                None,
            )?;
            let (evals, evecs, g) = eig_ridge_prepare(&backend, &hth, &htr)?;

            let mut best_loss = curr_loss;
            let mut best_w: Option<Matrix> = None;
            let mut best_eta = 0.0f64;
            let mut best_lam = lam_grid[lam_grid.len() / 2];
            let mut best_pred: Option<Vec<f64>> = None;

            if let Some(ref h_full) = h_full_opt {
                let z_mat = if matches!(backend, crate::backend::Backend::Cpu) {
                    parallel_matmul_tiled(h_full, &evecs)?
                } else {
                    backend.matmul(h_full, &evecs)?
                };
                let d_tot = evals.len();
                let z_sq: Vec<f64> = z_mat.data.iter().map(|&v| v * v).collect();
                let mut cand_logits = vec![0.0f64; n * c];
                let mut best_inv_e: Option<Vec<f64>> = None;

                for &lam in &lam_grid {
                    let inv_e: Vec<f64> = evals.iter().map(|&e| 1.0 / (e + lam)).collect();
                    // h_diag = clip(Z_sq @ inv_e, 0.0, 0.995)
                    let h_diag: Vec<f64> = (0..n)
                        .map(|i| {
                            let row = &z_sq[i * d_tot..(i + 1) * d_tot];
                            let h_ii: f64 =
                                row.iter().zip(inv_e.iter()).map(|(&a, &b)| a * b).sum();
                            h_ii.clamp(0.0, 0.995)
                        })
                        .collect();
                    // pred = Z @ (inv_e * g)
                    let mut scaled_g = vec![0.0f64; d_tot * c];
                    for k in 0..d_tot {
                        let ie = inv_e[k];
                        for j in 0..c {
                            scaled_g[k * c + j] = ie * g.data[k * c + j];
                        }
                    }
                    let scaled_g_mat = Matrix::from_vec(d_tot, c, scaled_g)?;
                    let pred_mat = backend.matmul(&z_mat, &scaled_g_mat)?;

                    let mut pred_loo = vec![0.0f64; n * c];
                    for (i, &h_ii) in h_diag.iter().enumerate() {
                        let inv_1mh = 1.0 / (1.0 - h_ii);
                        for j in 0..c {
                            let idx = i * c + j;
                            pred_loo[idx] =
                                (pred_mat.data[idx] - h_ii * target_mat.data[idx]) * inv_1mh;
                        }
                    }

                    for &eta in &[0.15, 0.35, 0.65, 1.0] {
                        for idx in 0..(n * c) {
                            cand_logits[idx] = f_mat[idx] + eta * pred_loo[idx];
                        }
                        let cand_loss = cross_entropy_loss(&y_idx, &cand_logits, c);
                        if cand_loss < best_loss - 1e-3 {
                            best_loss = cand_loss;
                            best_eta = eta;
                            best_lam = lam;
                            best_inv_e = Some(inv_e.clone());
                            best_pred = Some(pred_mat.data.clone());
                        }
                    }
                }
                if let Some(ref inv_e) = best_inv_e {
                    best_w = Some(build_ridge_weights(&backend, &evecs, inv_e, &g)?);
                }
            } else {
                // Streaming GCV for N > max_loo_samples
                let target_norm2: f64 = target_mat.data.iter().map(|&v| v * v).sum();
                let mut best_gcv = f64::INFINITY;
                let mut best_inv_e = Vec::new();
                for &lam in &lam_grid {
                    let inv_e: Vec<f64> = evals.iter().map(|&e| 1.0 / (e + lam)).collect();
                    let df: f64 = evals.iter().zip(inv_e.iter()).map(|(&e, &ie)| e * ie).sum();
                    let denom = (1.0 - df / (n as f64)).max(1e-6);
                    let mut quad = 0.0f64;
                    let mut cross = 0.0f64;
                    for k in 0..evals.len() {
                        let ie = inv_e[k];
                        let ek = evals[k];
                        for j in 0..c {
                            let gkj = g.data[k * c + j];
                            let wq = ie * gkj;
                            cross += gkj * wq;
                            quad += ek * wq * wq;
                        }
                    }
                    let rss = (target_norm2 - 2.0 * cross + quad).max(0.0);
                    let gcv = (rss / (n as f64)) / (denom * denom);
                    if gcv < best_gcv {
                        best_gcv = gcv;
                        best_lam = lam;
                        best_inv_e = inv_e;
                    }
                }
                if !best_inv_e.is_empty() {
                    let w_cand = build_ridge_weights(&backend, &evecs, &best_inv_e, &g)?;
                    stage.weights = w_cand.clone();
                    let pred_mat =
                        predict_stage(&backend, parsed, &self.preproc, &self.cfg, &stage)?;
                    let mut cand_logits = vec![0.0f64; n * c];
                    for &eta in &[0.2, 0.45, 0.75] {
                        for idx in 0..(n * c) {
                            cand_logits[idx] = f_mat[idx] + eta * pred_mat.data[idx];
                        }
                        let cand_loss = cross_entropy_loss(&y_idx, &cand_logits, c);
                        if cand_loss < best_loss - 2e-3 {
                            best_loss = cand_loss;
                            best_eta = eta;
                            best_w = Some(w_cand.clone());
                            best_pred = Some(pred_mat.data.clone());
                        }
                    }
                }
            }

            let (Some(w_final), Some(pred_final)) = (best_w, best_pred) else {
                if self.cfg.enable_3rd_order && !escalated_3rd && !has_w3 {
                    escalated_3rd = true;
                    continue;
                }
                break;
            };
            if best_eta == 0.0 {
                break;
            }

            self.signal_detected_ = true;
            stage.weights = w_final;
            stage.eta = best_eta;
            stage.lam = best_lam;
            stage.hth = hth;
            stage.htr = htr;
            self.stages_.push(stage);

            for idx in 0..(n * c) {
                f_mat[idx] += best_eta * pred_final[idx];
            }
            curr_loss = cross_entropy_loss(&y_idx, &f_mat, c);
            escalated_3rd = false;
        }

        self.fitted = true;
        Ok(())
    }

    /// Online exponential-forgetting update on tabular data (handles concept drift!).
    pub fn partial_fit_tabular(
        &mut self,
        x: &Matrix,
        y: &[f64],
        forgetting_factor: f64,
    ) -> OchreResult<()> {
        if !self.fitted || self.stages_.is_empty() {
            return self.fit_tabular(x, y);
        }
        let parsed = self.preproc.transform_tabular(x);
        self.partial_fit_parsed(&parsed, y, forgetting_factor)
    }

    /// Online exponential-forgetting update on schema-free atom records.
    pub fn partial_fit_atoms(
        &mut self,
        records: &[AtomRecord],
        y: &[f64],
        forgetting_factor: f64,
    ) -> OchreResult<()> {
        if !self.fitted || self.stages_.is_empty() {
            return self.fit_atoms(records, y);
        }
        let parsed = self.preproc.transform_atoms(records);
        self.partial_fit_parsed(&parsed, y, forgetting_factor)
    }

    fn partial_fit_parsed(
        &mut self,
        parsed: &ParsedDataset,
        y: &[f64],
        forgetting_factor: f64,
    ) -> OchreResult<()> {
        let y_idx = map_labels_to_indices(y, &self.classes_)?;
        let n = y_idx.len();
        let c = self.classes_.len();
        let backend = get_backend(&self.device);
        let gamma_f = forgetting_factor.clamp(0.05, 1.0);

        let mut f_mat = vec![0.0f64; n * c];
        for i in 0..n {
            f_mat[i * c..(i + 1) * c].copy_from_slice(&self.base_logits_);
        }

        for stage in &mut self.stages_ {
            let proba = logits_to_proba(&f_mat, n, c);
            let mut newton_target = vec![0.0f64; n * c];
            for i in 0..n {
                for j in 0..c {
                    let y_oh = if j == y_idx[i] { 1.0 } else { 0.0 };
                    newton_target[i * c + j] = 4.0 * (y_oh - proba[i * c + j]);
                }
            }
            let h_new = encode_stage_range(parsed, &self.preproc, &self.cfg, stage, 0, n, None)?;
            let target_mat = Matrix::from_vec(n, c, newton_target)?;
            let hth_new = backend.matmul_at_b(&h_new, &h_new)?;
            let htr_new = backend.matmul_at_b(&h_new, &target_mat)?;

            for (dst, &src) in stage.hth.data.iter_mut().zip(hth_new.data.iter()) {
                *dst = gamma_f * (*dst) + src;
            }
            for (dst, &src) in stage.htr.data.iter_mut().zip(htr_new.data.iter()) {
                *dst = gamma_f * (*dst) + src;
            }
            stage.weights = solve_ridge_update(&stage.hth, &stage.htr, stage.lam)?;
            let pred = backend.matmul(&h_new, &stage.weights)?;
            for (dst, &p) in f_mat.iter_mut().zip(pred.data.iter()) {
                *dst += stage.eta * p;
            }
        }
        Ok(())
    }

    /// Predict class probabilities `(N, C)` on tabular `Matrix`.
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
        let parsed = self.preproc.transform_tabular(x);
        self.predict_proba_parsed(&parsed)
    }

    /// Predict class probabilities `(N, C)` on schema-free atom records.
    pub fn predict_proba_atoms(&self, records: &[AtomRecord]) -> OchreResult<Matrix> {
        if !self.fitted {
            return Err(OchreError::NotFitted);
        }
        let parsed = self.preproc.transform_atoms(records);
        self.predict_proba_parsed(&parsed)
    }

    fn predict_proba_parsed(&self, parsed: &ParsedDataset) -> OchreResult<Matrix> {
        let n = parsed.n_rows();
        let c = self.classes_.len();
        if n == 0 {
            return Matrix::from_vec(0, c, Vec::new());
        }
        let backend = get_backend(&self.device);
        let mut f_mat = vec![0.0f64; n * c];
        for i in 0..n {
            f_mat[i * c..(i + 1) * c].copy_from_slice(&self.base_logits_);
        }
        for stage in &self.stages_ {
            let p = predict_stage(&backend, parsed, &self.preproc, &self.cfg, stage)?;
            for (dst, &val) in f_mat.iter_mut().zip(p.data.iter()) {
                *dst += stage.eta * val;
            }
        }
        Matrix::from_vec(n, c, logits_to_proba(&f_mat, n, c))
    }

    /// Predict class labels on tabular `Matrix`.
    pub fn predict_tabular(&self, x: &Matrix) -> OchreResult<Vec<f64>> {
        let proba = self.predict_proba_tabular(x)?;
        Ok(self.argmax_classes(&proba))
    }

    /// Predict class labels on schema-free atom records.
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

    /// Serialize fitted `ResoHDClassifier` to `.dit` binary bytes (`TAG_RESOHD_CLASSIFIER = 130`).
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut buf = write_header(TAG_RESOHD_CLASSIFIER);
        self.cfg.write_to(&mut buf);
        write_opt_str(&mut buf, &self.device_);
        write_bool(&mut buf, self.fitted);
        write_bool(&mut buf, self.signal_detected_);
        crate::dit_io::write_opt_usize(&mut buf, self.n_features_in_);
        self.preproc.write_to(&mut buf);
        write_f64_vec(&mut buf, &self.classes_);
        write_f64_vec(&mut buf, &self.base_logits_);
        write_str_f64_map(&mut buf, &self.global_z1_);
        write_str_f64_map(&mut buf, &self.global_z2_);
        write_str_f64_map(&mut buf, &self.global_z3_);
        write_usize(&mut buf, self.stages_.len());
        for stage in &self.stages_ {
            stage.write_to(&mut buf);
        }
        buf
    }

    /// Deserialize `ResoHDClassifier` from `.dit` binary bytes.
    pub fn from_bytes(bytes: &[u8], device: Option<&str>) -> OchreResult<Self> {
        let mut reader = ByteReader::new(bytes);
        check_magic_and_tag(&mut reader, TAG_RESOHD_CLASSIFIER)?;
        let cfg = ResoHDConfig::read_from(&mut reader)?;
        let saved_dev = reader.read_opt_str()?;
        let fitted = reader.read_bool()?;
        let signal_detected_ = reader.read_bool()?;
        let n_features_in_ = reader.read_opt_usize()?;
        let preproc = ResoHDPreproc::read_from(&mut reader)?;
        let classes_ = reader.read_f64_vec()?;
        let base_logits_ = reader.read_f64_vec()?;
        let global_z1_ = read_str_f64_map(&mut reader)?;
        let global_z2_ = read_str_f64_map(&mut reader)?;
        let global_z3_ = read_str_f64_map(&mut reader)?;
        let n_stages = reader.read_usize()?;
        let mut stages_ = Vec::with_capacity(n_stages);
        for _ in 0..n_stages {
            stages_.push(ResoHDStage::read_from(&mut reader)?);
        }
        let (dev, device_) = resolve_loaded_device(saved_dev, fitted, device)?;
        Ok(Self {
            cfg,
            device_,
            device: dev,
            preproc,
            classes_,
            base_logits_,
            stages_,
            global_z1_,
            global_z2_,
            global_z3_,
            signal_detected_,
            n_features_in_,
            fitted,
        })
    }
}

// ============================================================================
// ResoHDRegressor (v3.2: Robust Huber IRLS + Exact Weighted LOO + MSE option)
// ============================================================================

/// Experimental Resonant Boosted Hyperdimensional Regressor (`ResoHD v3.2`, v1.0.1a5 only) (＾▽＾).
#[derive(Debug, Clone)]
pub struct ResoHDRegressor {
    cfg: ResoHDConfig,
    pub loss: String,
    pub huber_k: f64,
    pub loo_min_rel_gain: f64,
    device: DeviceType,
    pub device_: Option<String>,
    preproc: ResoHDPreproc,
    base_pred_: Vec<f64>,
    stages_: Vec<ResoHDStage>,
    global_z1_: HashMap<String, f64>,
    global_z2_: HashMap<String, f64>,
    global_z3_: HashMap<String, f64>,
    pub signal_detected_: bool,
    pub n_features_in_: Option<usize>,
    fitted: bool,
}

impl ResoHDRegressor {
    /// Construct a new `ResoHDRegressor` (`loss = "huber"` default for X+y outlier immunity, or `"mse"`).
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        loss: String,
        huber_k: f64,
        loo_min_rel_gain: f64,
        n_stages: usize,
        probe_dim: usize,
        probe_dim_3rd: usize,
        stage_dim: usize,
        z_threshold: f64,
        bonferroni_scale: f64,
        enable_3rd_order: bool,
        top_k_keys: Option<usize>,
        use_nonlinear_mix: bool,
        use_linear_skip: bool,
        max_skip_keys: usize,
        max_probe_samples: usize,
        max_loo_samples: usize,
        chunk_size: usize,
        seed: u64,
        device: Option<String>,
    ) -> OchreResult<Self> {
        if loss != "huber" && loss != "mse" {
            return Err(OchreError::InvalidParameter(format!(
                "loss must be 'huber' or 'mse', got '{loss}'"
            )));
        }
        if huber_k <= 0.0 || !huber_k.is_finite() {
            return Err(OchreError::InvalidParameter(format!(
                "huber_k ({huber_k}) must be strictly positive"
            )));
        }
        let cfg = ResoHDConfig {
            n_stages,
            probe_dim,
            probe_dim_3rd,
            stage_dim,
            z_threshold,
            bonferroni_scale: bonferroni_scale.max(1.20),
            enable_3rd_order,
            top_k_keys,
            use_nonlinear_mix,
            use_linear_skip,
            max_skip_keys,
            max_probe_samples,
            max_loo_samples,
            chunk_size,
            seed,
        };
        cfg.validate()?;
        let dev = parse_device(device.as_deref())?;
        Ok(Self {
            cfg,
            loss,
            huber_k,
            loo_min_rel_gain: loo_min_rel_gain.max(0.0),
            device: dev,
            device_: None,
            preproc: ResoHDPreproc::default(),
            base_pred_: Vec::new(),
            stages_: Vec::new(),
            global_z1_: HashMap::new(),
            global_z2_: HashMap::new(),
            global_z3_: HashMap::new(),
            signal_detected_: false,
            n_features_in_: None,
            fitted: false,
        })
    }

    pub fn n_stages_fitted(&self) -> usize {
        self.stages_.len()
    }

    pub fn top_resonant_keys(&self, k: usize) -> Vec<(String, f64, f64, f64)> {
        collect_top_resonant(&self.global_z1_, &self.global_z2_, &self.global_z3_, k)
    }

    pub fn set_device(&mut self, device: Option<&str>) -> OchreResult<()> {
        self.device = parse_device(device)?;
        self.device_ = Some(self.device.to_string());
        Ok(())
    }

    /// Fit on dense tabular 2D `Matrix` and 1D continuous target vector `y`.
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
        let parsed = self.preproc.fit_transform_tabular(x);
        self.fit_parsed(&parsed, y)
    }

    /// Fit on schema-free unstructured atom records and 1D continuous target vector `y`.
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
        let parsed = self.preproc.fit_transform_atoms(records);
        self.fit_parsed(&parsed, y)
    }

    fn fit_parsed(&mut self, parsed: &ParsedDataset, y: &[f64]) -> OchreResult<()> {
        if y.iter().any(|v| !v.is_finite()) {
            return Err(OchreError::InvalidParameter(
                "Target y contains NaN or Inf values".to_string(),
            ));
        }
        let n = y.len();
        let backend = get_backend(&self.device);
        self.device_ = Some(self.device.to_string());
        let is_huber = self.loss == "huber";

        let base_val = if is_huber {
            median_slice(y)
        } else {
            y.iter().sum::<f64>() / (n as f64)
        };
        self.base_pred_ = vec![base_val];
        let mut f_vec = vec![base_val; n];
        let init_err: Vec<f64> = y.iter().map(|&yi| yi - base_val).collect();
        let y_var = init_err.iter().map(|&e| e * e).sum::<f64>() / (n as f64) + 1e-12;
        let delta_eval = self.huber_k * robust_mad_scale(&init_err, n, 1);
        let mut curr_mse = y_var - 1e-12;

        self.stages_.clear();
        self.global_z1_.clear();
        self.global_z2_.clear();
        self.global_z3_.clear();
        self.signal_detected_ = false;

        let gammas = geomspace(0.4, 2.2, self.cfg.n_stages);
        let lam_scale = ((n as f64).sqrt() / 25.0).max(1.0);
        let lam_grid: Vec<f64> = [0.05, 0.25, 1.0, 4.0, 16.0, 64.0, 256.0, 1024.0]
            .iter()
            .map(|&l| l * lam_scale)
            .collect();
        let mut escalated_3rd = false;

        for (t, &gamma_t) in gammas.iter().enumerate() {
            let raw_err: Vec<f64> = (0..n).map(|i| y[i] - f_vec[i]).collect();

            // Huber IRLS pseudo-residuals & weights: w_i * e_i == clip(e_i, -delta, +delta)
            let (w_irls_opt, target_vec) = if is_huber {
                let delta = self.huber_k * robust_mad_scale(&raw_err, n, 1);
                let mut w_irls = Vec::with_capacity(n);
                let mut clipped = Vec::with_capacity(n);
                for &e in &raw_err {
                    let wi = (delta / (e * e + 1e-12).sqrt()).min(1.0);
                    w_irls.push(wi);
                    clipped.push(wi * e);
                }
                (Some(w_irls), clipped)
            } else {
                (None, raw_err.clone())
            };

            let probe_seed = self
                .cfg
                .seed
                .wrapping_mul(1009)
                .wrapping_add((t as u64).wrapping_mul(37))
                .wrapping_add(1);
            let hir = run_adaptive_hir(
                parsed,
                &self.preproc,
                &target_vec,
                1,
                &self.cfg,
                probe_seed,
                escalated_3rd,
            );
            merge_max_z(&mut self.global_z1_, &hir.z1);
            merge_max_z(&mut self.global_z2_, &hir.z2);
            merge_max_z(&mut self.global_z3_, &hir.z3);

            if hir.w1.is_empty() && hir.w2.is_empty() && hir.w3.is_empty() {
                break;
            }

            let has_w3 = !hir.w3.is_empty();
            let mut stage = build_stage_shell(
                &self.cfg,
                &self.preproc,
                t,
                gamma_t as f32,
                hir.w1,
                hir.w2,
                hir.w3,
                &hir.z1,
            );
            let target_mat = Matrix::from_vec(n, 1, target_vec)?;
            let (hth, htr, h_full_opt) = compute_stage_normal_eq(
                &backend,
                parsed,
                &self.preproc,
                &self.cfg,
                &mut stage,
                &target_mat,
                w_irls_opt.as_deref(),
            )?;
            let (evals, evecs, g) = eig_ridge_prepare(&backend, &hth, &htr)?;

            let mut best_w: Option<Matrix> = None;
            let mut best_eta = 0.0f64;
            let mut best_lam = lam_grid[lam_grid.len() / 2];
            let mut best_pred: Option<Vec<f64>> = None;

            if is_huber {
                let w_irls = w_irls_opt.as_deref().unwrap_or(&[]);
                let mut best_loss = huber_loss(&raw_err, delta_eval);
                if let Some(ref h_full) = h_full_opt {
                    let z_mat = if matches!(backend, crate::backend::Backend::Cpu) {
                        parallel_matmul_tiled(h_full, &evecs)?
                    } else {
                        backend.matmul(h_full, &evecs)?
                    };
                    let d_tot = evals.len();
                    let z_sq: Vec<f64> = z_mat.data.iter().map(|&v| v * v).collect();
                    let mut cand_err = vec![0.0f64; n];
                    let mut best_inv_e: Option<Vec<f64>> = None;

                    for &lam in &lam_grid {
                        let inv_e: Vec<f64> = evals.iter().map(|&e| 1.0 / (e + lam)).collect();
                        let scaled_g: Vec<f64> = (0..d_tot).map(|k| inv_e[k] * g.data[k]).collect();
                        let pred = z_mat.matvec(&scaled_g)?;
                        let mut pred_loo = vec![0.0f64; n];
                        for i in 0..n {
                            let row = &z_sq[i * d_tot..(i + 1) * d_tot];
                            let mut lev = 0.0f64;
                            for k in 0..d_tot {
                                lev += row[k] * inv_e[k];
                            }
                            let h_ii = (w_irls[i] * lev).clamp(0.0, 0.995);
                            pred_loo[i] = (pred[i] - h_ii * raw_err[i]) / (1.0 - h_ii);
                        }
                        for &eta in &[0.2, 0.45, 0.7, 0.9] {
                            for i in 0..n {
                                cand_err[i] = raw_err[i] - eta * pred_loo[i];
                            }
                            let cand_loss = huber_loss(&cand_err, delta_eval);
                            if cand_loss < best_loss * (1.0 - self.loo_min_rel_gain) {
                                best_loss = cand_loss;
                                best_eta = eta;
                                best_lam = lam;
                                best_inv_e = Some(inv_e.clone());
                                best_pred = Some(pred.clone());
                            }
                        }
                    }
                    if let Some(ref inv_e) = best_inv_e {
                        best_w = Some(build_ridge_weights(&backend, &evecs, inv_e, &g)?);
                    }
                } else {
                    // Streaming weighted GCV for large N
                    let w_err_norm2: f64 = w_irls
                        .iter()
                        .zip(raw_err.iter())
                        .map(|(&w, &e)| w * e * e)
                        .sum();
                    let mut best_gcv = f64::INFINITY;
                    let mut best_inv_e = Vec::new();
                    for &lam in &lam_grid {
                        let inv_e: Vec<f64> = evals.iter().map(|&e| 1.0 / (e + lam)).collect();
                        let df: f64 = evals.iter().zip(inv_e.iter()).map(|(&e, &ie)| e * ie).sum();
                        let denom = (1.0 - df / (n as f64)).max(1e-6);
                        let mut cross = 0.0f64;
                        let mut quad = 0.0f64;
                        for k in 0..evals.len() {
                            let wq = inv_e[k] * g.data[k];
                            cross += g.data[k] * wq;
                            quad += evals[k] * wq * wq;
                        }
                        let rss = (w_err_norm2 - 2.0 * cross + quad).max(0.0);
                        let gcv = (rss / (n as f64)) / (denom * denom);
                        if gcv < best_gcv {
                            best_gcv = gcv;
                            best_lam = lam;
                            best_inv_e = inv_e;
                        }
                    }
                    if !best_inv_e.is_empty() {
                        let w_cand = build_ridge_weights(&backend, &evecs, &best_inv_e, &g)?;
                        stage.weights = w_cand.clone();
                        let pred =
                            predict_stage(&backend, parsed, &self.preproc, &self.cfg, &stage)?.data;
                        let mut cand_err = vec![0.0f64; n];
                        for &eta in &[0.25, 0.5, 0.75] {
                            for i in 0..n {
                                cand_err[i] = raw_err[i] - eta * pred[i];
                            }
                            let cand_loss = huber_loss(&cand_err, delta_eval);
                            if cand_loss < best_loss * (1.0 - self.loo_min_rel_gain) {
                                best_loss = cand_loss;
                                best_eta = eta;
                                best_w = Some(w_cand.clone());
                                best_pred = Some(pred.clone());
                            }
                        }
                    }
                }
            } else {
                // Standard MSE mode with exact LOO closed-form eta_opt
                let mut best_mse = curr_mse;
                if let Some(ref h_full) = h_full_opt {
                    let z_mat = if matches!(backend, crate::backend::Backend::Cpu) {
                        parallel_matmul_tiled(h_full, &evecs)?
                    } else {
                        backend.matmul(h_full, &evecs)?
                    };
                    let d_tot = evals.len();
                    let z_sq: Vec<f64> = z_mat.data.iter().map(|&v| v * v).collect();
                    let mut best_inv_e: Option<Vec<f64>> = None;
                    for &lam in &lam_grid {
                        let inv_e: Vec<f64> = evals.iter().map(|&e| 1.0 / (e + lam)).collect();
                        let scaled_g: Vec<f64> = (0..d_tot).map(|k| inv_e[k] * g.data[k]).collect();
                        let pred = z_mat.matvec(&scaled_g)?;
                        let mut pred_loo = vec![0.0f64; n];
                        let mut num = 0.0f64;
                        let mut den = 0.0f64;
                        for i in 0..n {
                            let row = &z_sq[i * d_tot..(i + 1) * d_tot];
                            let mut h_ii = 0.0f64;
                            for k in 0..d_tot {
                                h_ii += row[k] * inv_e[k];
                            }
                            h_ii = h_ii.clamp(0.0, 0.995);
                            let pl = (pred[i] - h_ii * raw_err[i]) / (1.0 - h_ii);
                            pred_loo[i] = pl;
                            num += raw_err[i] * pl;
                            den += pl * pl;
                        }
                        if den <= 1e-12 {
                            continue;
                        }
                        let eta_opt = (num / den).clamp(0.0, 1.0);
                        if eta_opt < 0.05 {
                            continue;
                        }
                        let eta_cap = if t + 1 < self.cfg.n_stages { 0.85 } else { 1.0 };
                        let eta_use = eta_opt.min(eta_cap);
                        let cand_mse = (0..n)
                            .map(|i| (raw_err[i] - eta_use * pred_loo[i]).powi(2))
                            .sum::<f64>()
                            / (n as f64);
                        if cand_mse < best_mse - 1e-3 * y_var {
                            best_mse = cand_mse;
                            best_eta = eta_use;
                            best_lam = lam;
                            best_inv_e = Some(inv_e.clone());
                            best_pred = Some(pred);
                        }
                    }
                    if let Some(ref inv_e) = best_inv_e {
                        best_w = Some(build_ridge_weights(&backend, &evecs, inv_e, &g)?);
                    }
                } else {
                    let res_norm2: f64 = raw_err.iter().map(|&e| e * e).sum();
                    let mut best_gcv = curr_mse;
                    let mut best_inv_e = Vec::new();
                    for &lam in &lam_grid {
                        let inv_e: Vec<f64> = evals.iter().map(|&e| 1.0 / (e + lam)).collect();
                        let df: f64 = evals.iter().zip(inv_e.iter()).map(|(&e, &ie)| e * ie).sum();
                        let denom = (1.0 - df / (n as f64)).max(1e-6);
                        let mut cross = 0.0f64;
                        let mut quad = 0.0f64;
                        for k in 0..evals.len() {
                            let wq = inv_e[k] * g.data[k];
                            cross += g.data[k] * wq;
                            quad += evals[k] * wq * wq;
                        }
                        let rss = (res_norm2 - 2.0 * cross + quad).max(0.0);
                        let gcv = (rss / (n as f64)) / (denom * denom);
                        if gcv < best_gcv - 1e-3 * y_var {
                            best_gcv = gcv;
                            best_lam = lam;
                            best_inv_e = inv_e;
                        }
                    }
                    if !best_inv_e.is_empty() {
                        let w_cand = build_ridge_weights(&backend, &evecs, &best_inv_e, &g)?;
                        stage.weights = w_cand.clone();
                        best_pred = Some(
                            predict_stage(&backend, parsed, &self.preproc, &self.cfg, &stage)?.data,
                        );
                        best_eta = 0.7;
                        best_w = Some(w_cand);
                    }
                }
            }

            let (Some(w_final), Some(pred_final)) = (best_w, best_pred) else {
                if self.cfg.enable_3rd_order && !escalated_3rd && !has_w3 {
                    escalated_3rd = true;
                    continue;
                }
                break;
            };
            if best_eta == 0.0 {
                break;
            }

            self.signal_detected_ = true;
            stage.weights = w_final;
            stage.eta = best_eta;
            stage.lam = best_lam;
            stage.hth = hth;
            stage.htr = htr;
            self.stages_.push(stage);

            for i in 0..n {
                f_vec[i] += best_eta * pred_final[i];
            }
            curr_mse = (0..n).map(|i| (y[i] - f_vec[i]).powi(2)).sum::<f64>() / (n as f64);
            escalated_3rd = false;
        }

        self.fitted = true;
        Ok(())
    }

    /// Online exponential-forgetting update on tabular data.
    pub fn partial_fit_tabular(
        &mut self,
        x: &Matrix,
        y: &[f64],
        forgetting_factor: f64,
    ) -> OchreResult<()> {
        if !self.fitted || self.stages_.is_empty() {
            return self.fit_tabular(x, y);
        }
        let parsed = self.preproc.transform_tabular(x);
        self.partial_fit_parsed(&parsed, y, forgetting_factor)
    }

    /// Online exponential-forgetting update on schema-free atom records.
    pub fn partial_fit_atoms(
        &mut self,
        records: &[AtomRecord],
        y: &[f64],
        forgetting_factor: f64,
    ) -> OchreResult<()> {
        if !self.fitted || self.stages_.is_empty() {
            return self.fit_atoms(records, y);
        }
        let parsed = self.preproc.transform_atoms(records);
        self.partial_fit_parsed(&parsed, y, forgetting_factor)
    }

    fn partial_fit_parsed(
        &mut self,
        parsed: &ParsedDataset,
        y: &[f64],
        forgetting_factor: f64,
    ) -> OchreResult<()> {
        let n = y.len();
        let backend = get_backend(&self.device);
        let gamma_f = forgetting_factor.clamp(0.05, 1.0);
        let mut f_vec = vec![self.base_pred_[0]; n];

        for stage in &mut self.stages_ {
            let res: Vec<f64> = (0..n).map(|i| y[i] - f_vec[i]).collect();
            let h_new = encode_stage_range(parsed, &self.preproc, &self.cfg, stage, 0, n, None)?;
            let target_mat = Matrix::from_vec(n, 1, res)?;
            let hth_new = backend.matmul_at_b(&h_new, &h_new)?;
            let htr_new = backend.matmul_at_b(&h_new, &target_mat)?;

            for (dst, &src) in stage.hth.data.iter_mut().zip(hth_new.data.iter()) {
                *dst = gamma_f * (*dst) + src;
            }
            for (dst, &src) in stage.htr.data.iter_mut().zip(htr_new.data.iter()) {
                *dst = gamma_f * (*dst) + src;
            }
            stage.weights = solve_ridge_update(&stage.hth, &stage.htr, stage.lam)?;
            let pred = backend.matmul(&h_new, &stage.weights)?;
            for (dst, &p) in f_vec.iter_mut().zip(pred.data.iter()) {
                *dst += stage.eta * p;
            }
        }
        Ok(())
    }

    /// Predict continuous outputs on tabular `Matrix`.
    pub fn predict_tabular(&self, x: &Matrix) -> OchreResult<Vec<f64>> {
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
        let parsed = self.preproc.transform_tabular(x);
        self.predict_parsed(&parsed)
    }

    /// Predict continuous outputs on schema-free atom records.
    pub fn predict_atoms(&self, records: &[AtomRecord]) -> OchreResult<Vec<f64>> {
        if !self.fitted {
            return Err(OchreError::NotFitted);
        }
        let parsed = self.preproc.transform_atoms(records);
        self.predict_parsed(&parsed)
    }

    fn predict_parsed(&self, parsed: &ParsedDataset) -> OchreResult<Vec<f64>> {
        let n = parsed.n_rows();
        if n == 0 {
            return Ok(Vec::new());
        }
        let backend = get_backend(&self.device);
        let mut out = vec![self.base_pred_[0]; n];
        for stage in &self.stages_ {
            let p = predict_stage(&backend, parsed, &self.preproc, &self.cfg, stage)?;
            for (dst, &val) in out.iter_mut().zip(p.data.iter()) {
                *dst += stage.eta * val;
            }
        }
        Ok(out)
    }

    /// Serialize fitted `ResoHDRegressor` to `.dit` binary bytes (`TAG_RESOHD_REGRESSOR = 131`).
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut buf = write_header(TAG_RESOHD_REGRESSOR);
        self.cfg.write_to(&mut buf);
        write_str(&mut buf, &self.loss);
        write_f64(&mut buf, self.huber_k);
        write_f64(&mut buf, self.loo_min_rel_gain);
        write_opt_str(&mut buf, &self.device_);
        write_bool(&mut buf, self.fitted);
        write_bool(&mut buf, self.signal_detected_);
        crate::dit_io::write_opt_usize(&mut buf, self.n_features_in_);
        self.preproc.write_to(&mut buf);
        write_f64_vec(&mut buf, &self.base_pred_);
        write_str_f64_map(&mut buf, &self.global_z1_);
        write_str_f64_map(&mut buf, &self.global_z2_);
        write_str_f64_map(&mut buf, &self.global_z3_);
        write_usize(&mut buf, self.stages_.len());
        for stage in &self.stages_ {
            stage.write_to(&mut buf);
        }
        buf
    }

    /// Deserialize `ResoHDRegressor` from `.dit` binary bytes.
    pub fn from_bytes(bytes: &[u8], device: Option<&str>) -> OchreResult<Self> {
        let mut reader = ByteReader::new(bytes);
        check_magic_and_tag(&mut reader, TAG_RESOHD_REGRESSOR)?;
        let cfg = ResoHDConfig::read_from(&mut reader)?;
        let loss = reader.read_str()?;
        let huber_k = reader.read_f64()?;
        let loo_min_rel_gain = reader.read_f64()?;
        let saved_dev = reader.read_opt_str()?;
        let fitted = reader.read_bool()?;
        let signal_detected_ = reader.read_bool()?;
        let n_features_in_ = reader.read_opt_usize()?;
        let preproc = ResoHDPreproc::read_from(&mut reader)?;
        let base_pred_ = reader.read_f64_vec()?;
        let global_z1_ = read_str_f64_map(&mut reader)?;
        let global_z2_ = read_str_f64_map(&mut reader)?;
        let global_z3_ = read_str_f64_map(&mut reader)?;
        let n_stages = reader.read_usize()?;
        let mut stages_ = Vec::with_capacity(n_stages);
        for _ in 0..n_stages {
            stages_.push(ResoHDStage::read_from(&mut reader)?);
        }
        let (dev, device_) = resolve_loaded_device(saved_dev, fitted, device)?;
        Ok(Self {
            cfg,
            loss,
            huber_k,
            loo_min_rel_gain,
            device_,
            device: dev,
            preproc,
            base_pred_,
            stages_,
            global_z1_,
            global_z2_,
            global_z3_,
            signal_detected_,
            n_features_in_,
            fitted,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::experimental::SplitMix64;
    use crate::matrix::r2_score;

    fn make_xor3_data(n: usize, p: usize, seed: u64) -> (Matrix, Vec<f64>) {
        let mut rng = SplitMix64::new(seed);
        let mut data = vec![0.0; n * p];
        let mut y = vec![0.0; n];
        for i in 0..n {
            for j in 0..p {
                data[i * p + j] = rng.next_normal_f64();
            }
            let prod = data[i * p + 1] * data[i * p + 5] * data[i * p + 9];
            y[i] = if prod > 0.0 { 1.0 } else { 0.0 };
        }
        (Matrix::from_vec(n, p, data).unwrap(), y)
    }

    #[test]
    fn test_resohd_clf_cracks_3way_xor_and_dit_roundtrip() {
        let (x_tr, y_tr) = make_xor3_data(2200, 12, 42);
        let (x_te, y_te) = make_xor3_data(600, 12, 999);
        let mut clf = ResoHDClassifier::new(
            4,
            128,
            256,
            128,
            2.0,
            1.20,
            true,
            None,
            true,
            true,
            32,
            2200,
            5000,
            2048,
            42,
            Some("cpu".to_string()),
        )
        .unwrap();
        clf.fit_tabular(&x_tr, &y_tr).unwrap();
        assert!(clf.signal_detected_);
        assert!(clf.n_stages_fitted() >= 1);

        let preds = clf.predict_tabular(&x_te).unwrap();
        let acc = preds
            .iter()
            .zip(y_te.iter())
            .filter(|(a, b)| (*a - *b).abs() < 1e-9)
            .count() as f64
            / (y_te.len() as f64);
        assert!(acc > 0.85, "3-way XOR accuracy too low: {acc}");

        // .dit binary roundtrip must preserve exact predictions
        let raw = clf.to_bytes();
        let loaded = ResoHDClassifier::from_bytes(&raw, Some("cpu")).unwrap();
        let preds2 = loaded.predict_tabular(&x_te).unwrap();
        assert_eq!(preds, preds2);
    }

    #[test]
    fn test_resohd_pure_noise_guard_stops_at_zero_stages() {
        let mut rng = SplitMix64::new(77);
        let n = 800;
        let p = 20;
        let mut data = vec![0.0; n * p];
        let mut y_clf = vec![0.0; n];
        let mut y_reg = vec![0.0; n];
        for i in 0..n {
            for j in 0..p {
                data[i * p + j] = rng.next_normal_f64();
            }
            y_clf[i] = if (rng.next_u64() & 1) == 0 { 0.0 } else { 1.0 };
            y_reg[i] = rng.next_normal_f64();
        }
        let x = Matrix::from_vec(n, p, data).unwrap();

        let mut clf = ResoHDClassifier::new(
            4,
            128,
            256,
            128,
            2.0,
            1.20,
            true,
            None,
            true,
            true,
            32,
            800,
            5000,
            2048,
            42,
            Some("cpu".to_string()),
        )
        .unwrap();
        clf.fit_tabular(&x, &y_clf).unwrap();
        assert!(!clf.signal_detected_);
        assert_eq!(clf.n_stages_fitted(), 0);

        let mut reg = ResoHDRegressor::new(
            "huber".to_string(),
            1.35,
            2e-3,
            4,
            128,
            256,
            128,
            2.0,
            1.20,
            true,
            None,
            true,
            true,
            32,
            800,
            5000,
            2048,
            42,
            Some("cpu".to_string()),
        )
        .unwrap();
        reg.fit_tabular(&x, &y_reg).unwrap();
        assert!(!reg.signal_detected_);
        assert_eq!(reg.n_stages_fitted(), 0);
    }

    #[test]
    fn test_resohd_huber_regressor_survives_xy_outliers() {
        let mut rng = SplitMix64::new(123);
        let n_tr = 1200;
        let n_te = 400;
        let p = 15;
        let mut make_split = |n: usize, corrupt: bool| {
            let mut data = vec![0.0; n * p];
            let mut y = vec![0.0; n];
            for i in 0..n {
                for j in 0..p {
                    data[i * p + j] = rng.next_normal_f64();
                }
                y[i] = 2.0 * data[i * p + 1] * data[i * p + 4]
                    + 1.2 * (1.8 * data[i * p + 7]).sin()
                    + 0.2 * rng.next_normal_f64();
                if corrupt && i < n / 20 {
                    // 5% simultaneous 1e5 X-outliers + +-50 sigma y-outliers!
                    data[i * p + 1] += 1e5;
                    data[i * p + 4] -= 1e5;
                    y[i] += if i % 2 == 0 { 120.0 } else { -120.0 };
                }
            }
            (Matrix::from_vec(n, p, data).unwrap(), y)
        };
        let (x_tr, y_tr) = make_split(n_tr, true);
        let (x_te, y_te) = make_split(n_te, false);

        let mut reg = ResoHDRegressor::new(
            "huber".to_string(),
            1.35,
            2e-3,
            5,
            128,
            256,
            128,
            2.0,
            1.05,
            true,
            None,
            true,
            true,
            32,
            1200,
            5000,
            2048,
            42,
            Some("cpu".to_string()),
        )
        .unwrap();
        reg.fit_tabular(&x_tr, &y_tr).unwrap();
        let pred = reg.predict_tabular(&x_te).unwrap();
        let r2 = r2_score(&y_te, &pred);
        assert!(
            r2 > 0.78,
            "Huber ResoHD R2 under X+y outliers too low: {r2}"
        );

        let bytes = reg.to_bytes();
        let loaded = ResoHDRegressor::from_bytes(&bytes, Some("cpu")).unwrap();
        let pred2 = loaded.predict_tabular(&x_te).unwrap();
        assert_eq!(pred, pred2);
    }
}
