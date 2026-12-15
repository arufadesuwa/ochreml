// OchreML Native Sparse Matrix Engine (CSR / CSC) (*≧ω≦*)
// Provides validated f64 CsrMatrix & CscMatrix with Rayon-parallel SpMV, transposed SpMV,
// SpMM, and zero-dense PyBuffer ingestion from scipy.sparse.

use crate::error::{OchreError, OchreResult};
use crate::matrix::Matrix;
#[cfg(feature = "python")]
use pyo3::buffer::PyBuffer;
#[cfg(feature = "python")]
use pyo3::prelude::*;
use rayon::prelude::*;

const PARALLEL_NNZ_THRESHOLD: usize = 16_384;
const PARALLEL_ROWS_THRESHOLD: usize = 512;

/// Compressed Sparse Row (CSR) `f64` matrix for high-dimensional ML workloads (＾▽＾).
#[derive(Debug, Clone, PartialEq)]
pub struct CsrMatrix {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<f64>,
    pub indices: Vec<usize>,
    pub indptr: Vec<usize>,
}

/// Compressed Sparse Column (CSC) `f64` matrix (o´∀｀o).
#[derive(Debug, Clone, PartialEq)]
pub struct CscMatrix {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<f64>,
    pub indices: Vec<usize>,
    pub indptr: Vec<usize>,
}

fn validate_compressed(
    major_dim: usize,
    minor_dim: usize,
    data: &[f64],
    indices: &[usize],
    indptr: &[usize],
    label: &str,
) -> OchreResult<()> {
    if indptr.len() != major_dim + 1 {
        return Err(OchreError::InvalidParameter(format!(
            "{label} indptr length ({}) must equal major dimension + 1 ({}) ( >_< )",
            indptr.len(),
            major_dim + 1
        )));
    }
    if data.len() != indices.len() {
        return Err(OchreError::InvalidParameter(format!(
            "{label} data length ({}) must match indices length ({}) ( >_< )",
            data.len(),
            indices.len()
        )));
    }
    if indptr[0] != 0 {
        return Err(OchreError::InvalidParameter(format!(
            "{label} indptr[0] must be 0, got {} ( >_< )",
            indptr[0]
        )));
    }
    for w in indptr.windows(2) {
        if w[1] < w[0] {
            return Err(OchreError::InvalidParameter(format!(
                "{label} indptr must be monotonically non-decreasing ({} > {}) ( >_< )",
                w[0], w[1]
            )));
        }
    }
    let last = *indptr.last().unwrap_or(&0);
    if last != data.len() {
        return Err(OchreError::InvalidParameter(format!(
            "{label} indptr last entry ({last}) must equal nnz ({}) ( >_< )",
            data.len()
        )));
    }
    for &idx in indices {
        if idx >= minor_dim {
            return Err(OchreError::InvalidParameter(format!(
                "{label} index {idx} is out of bounds for minor dimension {minor_dim} ( >_< )"
            )));
        }
    }
    if data.iter().any(|v| !v.is_finite()) {
        return Err(OchreError::InvalidParameter(format!(
            "{label} data contains NaN or Inf values ( >_< )"
        )));
    }
    Ok(())
}

impl CsrMatrix {
    /// Constructs and validates a CSR matrix (`rows x cols`) (＾▽＾).
    pub fn new(
        rows: usize,
        cols: usize,
        data: Vec<f64>,
        indices: Vec<usize>,
        indptr: Vec<usize>,
    ) -> OchreResult<Self> {
        validate_compressed(rows, cols, &data, &indices, &indptr, "CSR")?;
        Ok(Self {
            rows,
            cols,
            data,
            indices,
            indptr,
        })
    }

    /// Constructs a CSR matrix from SciPy-style `i32` index buffers without dense materialization.
    pub fn from_i32_indices(
        rows: usize,
        cols: usize,
        data: Vec<f64>,
        indices: &[i32],
        indptr: &[i32],
    ) -> OchreResult<Self> {
        let mut idx_u = Vec::with_capacity(indices.len());
        for &v in indices {
            if v < 0 {
                return Err(OchreError::InvalidParameter(format!(
                    "Negative CSR column index {v} ( >_< )"
                )));
            }
            idx_u.push(v as usize);
        }
        let mut ptr_u = Vec::with_capacity(indptr.len());
        for &v in indptr {
            if v < 0 {
                return Err(OchreError::InvalidParameter(format!(
                    "Negative CSR indptr entry {v} ( >_< )"
                )));
            }
            ptr_u.push(v as usize);
        }
        Self::new(rows, cols, data, idx_u, ptr_u)
    }

    /// Constructs a CSR matrix from SciPy-style `i64` index buffers without dense materialization.
    pub fn from_i64_indices(
        rows: usize,
        cols: usize,
        data: Vec<f64>,
        indices: &[i64],
        indptr: &[i64],
    ) -> OchreResult<Self> {
        let mut idx_u = Vec::with_capacity(indices.len());
        for &v in indices {
            if v < 0 {
                return Err(OchreError::InvalidParameter(format!(
                    "Negative CSR column index {v} ( >_< )"
                )));
            }
            idx_u.push(v as usize);
        }
        let mut ptr_u = Vec::with_capacity(indptr.len());
        for &v in indptr {
            if v < 0 {
                return Err(OchreError::InvalidParameter(format!(
                    "Negative CSR indptr entry {v} ( >_< )"
                )));
            }
            ptr_u.push(v as usize);
        }
        Self::new(rows, cols, data, idx_u, ptr_u)
    }

    /// Converts a dense `Matrix` into CSR format, dropping entries with `|v| <= tol`.
    pub fn from_dense(mat: &Matrix, tol: f64) -> Self {
        let mut data = Vec::new();
        let mut indices = Vec::new();
        let mut indptr = Vec::with_capacity(mat.rows + 1);
        indptr.push(0);
        for r in 0..mat.rows {
            let row = &mat.data[(r * mat.cols)..((r + 1) * mat.cols)];
            for (c, &v) in row.iter().enumerate() {
                if v.abs() > tol {
                    data.push(v);
                    indices.push(c);
                }
            }
            indptr.push(data.len());
        }
        Self {
            rows: mat.rows,
            cols: mat.cols,
            data,
            indices,
            indptr,
        }
    }

    /// Number of stored non-zero entries.
    #[inline]
    pub fn nnz(&self) -> usize {
        self.data.len()
    }

    /// Fraction of non-zero entries in `[0.0, 1.0]`.
    #[inline]
    pub fn density(&self) -> f64 {
        let total = self.rows.saturating_mul(self.cols);
        if total == 0 {
            0.0
        } else {
            self.data.len() as f64 / total as f64
        }
    }

    /// Returns `(col_indices, values)` slice for row `r`.
    #[inline]
    pub fn row_slice(&self, r: usize) -> (&[usize], &[f64]) {
        let start = self.indptr[r];
        let end = self.indptr[r + 1];
        (&self.indices[start..end], &self.data[start..end])
    }

    /// Materializes a dense row-major `Matrix` (use only when dense output is explicitly required).
    pub fn to_dense(&self) -> Matrix {
        let mut out = Matrix::zeros(self.rows, self.cols);
        for r in 0..self.rows {
            let (cols, vals) = self.row_slice(r);
            let dst = &mut out.data[(r * self.cols)..((r + 1) * self.cols)];
            for (&c, &v) in cols.iter().zip(vals.iter()) {
                dst[c] += v;
            }
        }
        out
    }

    /// Converts CSR to CSC in `O(nnz + rows + cols)` time.
    pub fn to_csc(&self) -> CscMatrix {
        let mut col_counts = vec![0usize; self.cols];
        for &c in &self.indices {
            col_counts[c] += 1;
        }
        let mut indptr = vec![0usize; self.cols + 1];
        for c in 0..self.cols {
            indptr[c + 1] = indptr[c] + col_counts[c];
        }
        let mut next = indptr[..self.cols].to_vec();
        let mut indices = vec![0usize; self.nnz()];
        let mut data = vec![0.0f64; self.nnz()];
        for r in 0..self.rows {
            let (cols, vals) = self.row_slice(r);
            for (&c, &v) in cols.iter().zip(vals.iter()) {
                let pos = next[c];
                indices[pos] = r;
                data[pos] = v;
                next[c] += 1;
            }
        }
        CscMatrix {
            rows: self.rows,
            cols: self.cols,
            data,
            indices,
            indptr,
        }
    }

    /// Computes sparse matrix-vector product `out = A * x` (*≧ω≦*).
    pub fn spmv_into(&self, x: &[f64], out: &mut [f64]) -> OchreResult<()> {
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
        if self.nnz() >= PARALLEL_NNZ_THRESHOLD && self.rows >= PARALLEL_ROWS_THRESHOLD {
            out.par_iter_mut().enumerate().for_each(|(r, dst)| {
                let (cols, vals) = self.row_slice(r);
                let mut acc = 0.0;
                for (&c, &v) in cols.iter().zip(vals.iter()) {
                    acc += v * x[c];
                }
                *dst = acc;
            });
        } else {
            for (r, dst) in out.iter_mut().enumerate() {
                let (cols, vals) = self.row_slice(r);
                let mut acc = 0.0;
                for (&c, &v) in cols.iter().zip(vals.iter()) {
                    acc += v * x[c];
                }
                *dst = acc;
            }
        }
        Ok(())
    }

    /// Computes sparse matrix-vector product `y = A * x` (＾▽＾).
    pub fn spmv(&self, x: &[f64]) -> OchreResult<Vec<f64>> {
        let mut out = vec![0.0; self.rows];
        self.spmv_into(x, &mut out)?;
        Ok(out)
    }

    /// Computes transposed sparse matrix-vector product `out = A^T * y` (*≧ω≦*).
    pub fn spmv_t_into(&self, y: &[f64], out: &mut [f64]) -> OchreResult<()> {
        if y.len() != self.rows {
            return Err(OchreError::MatvecDimensionMismatch {
                cols: self.rows,
                len: y.len(),
            });
        }
        if out.len() != self.cols {
            return Err(OchreError::DimensionMismatch {
                expected_rows: self.cols,
                expected_cols: 1,
                actual_rows: out.len(),
                actual_cols: 1,
            });
        }
        if self.nnz() >= PARALLEL_NNZ_THRESHOLD * 2
            && self.rows >= PARALLEL_ROWS_THRESHOLD
            && self.cols <= 262_144
        {
            let cols = self.cols;
            let threads = rayon::current_num_threads().max(1);
            let chunk = self.rows.div_ceil(threads).max(64);
            let reduced = (0..self.rows)
                .into_par_iter()
                .step_by(chunk)
                .map(|start| {
                    let end = (start + chunk).min(self.rows);
                    let mut local = vec![0.0f64; cols];
                    for (r, &yr) in y.iter().enumerate().take(end).skip(start) {
                        if yr == 0.0 {
                            continue;
                        }
                        let (rcols, rvals) = self.row_slice(r);
                        for (&c, &v) in rcols.iter().zip(rvals.iter()) {
                            local[c] += v * yr;
                        }
                    }
                    local
                })
                .reduce(
                    || vec![0.0f64; cols],
                    |mut a, b| {
                        for (dst, &src) in a.iter_mut().zip(b.iter()) {
                            *dst += src;
                        }
                        a
                    },
                );
            out.copy_from_slice(&reduced);
        } else {
            out.fill(0.0);
            for (r, &yr) in y.iter().enumerate() {
                if yr == 0.0 {
                    continue;
                }
                let (rcols, rvals) = self.row_slice(r);
                for (&c, &v) in rcols.iter().zip(rvals.iter()) {
                    out[c] += v * yr;
                }
            }
        }
        Ok(())
    }

    /// Computes transposed sparse matrix-vector product `z = A^T * y` (＾▽＾).
    pub fn spmv_t(&self, y: &[f64]) -> OchreResult<Vec<f64>> {
        let mut out = vec![0.0; self.cols];
        self.spmv_t_into(y, &mut out)?;
        Ok(out)
    }

    /// Computes sparse-dense matrix product `C = A * B` (`rows x b.cols`) (*≧ω≦*).
    pub fn spmm_dense(&self, b: &Matrix) -> OchreResult<Matrix> {
        if self.cols != b.rows {
            return Err(OchreError::MatmulDimensionMismatch {
                rows_a: self.rows,
                cols_a: self.cols,
                rows_b: b.rows,
                cols_b: b.cols,
            });
        }
        let k = b.cols;
        let mut out = Matrix::zeros(self.rows, k);
        if k == 0 || self.rows == 0 {
            return Ok(out);
        }
        let use_par = self.nnz().saturating_mul(k) >= PARALLEL_NNZ_THRESHOLD && self.rows >= 64;
        if use_par {
            out.data
                .par_chunks_mut(k)
                .enumerate()
                .for_each(|(r, out_row)| {
                    let (rcols, rvals) = self.row_slice(r);
                    for (&c, &v) in rcols.iter().zip(rvals.iter()) {
                        let b_row = &b.data[(c * k)..((c + 1) * k)];
                        for (dst, &bv) in out_row.iter_mut().zip(b_row.iter()) {
                            *dst += v * bv;
                        }
                    }
                });
        } else {
            for r in 0..self.rows {
                let out_row = &mut out.data[(r * k)..((r + 1) * k)];
                let (rcols, rvals) = self.row_slice(r);
                for (&c, &v) in rcols.iter().zip(rvals.iter()) {
                    let b_row = &b.data[(c * k)..((c + 1) * k)];
                    for (dst, &bv) in out_row.iter_mut().zip(b_row.iter()) {
                        *dst += v * bv;
                    }
                }
            }
        }
        Ok(out)
    }

    /// Computes transposed sparse-dense matrix product `C = A^T * B` (`cols x b.cols`) (＾▽＾).
    pub fn spmm_t_dense(&self, b: &Matrix) -> OchreResult<Matrix> {
        if self.rows != b.rows {
            return Err(OchreError::MatmulDimensionMismatch {
                rows_a: self.cols,
                cols_a: self.rows,
                rows_b: b.rows,
                cols_b: b.cols,
            });
        }
        let k = b.cols;
        let out_elems = self.cols.saturating_mul(k);
        if k == 0 || self.cols == 0 {
            return Ok(Matrix::zeros(self.cols, k));
        }
        let use_par = self.nnz().saturating_mul(k) >= PARALLEL_NNZ_THRESHOLD * 2
            && self.rows >= PARALLEL_ROWS_THRESHOLD
            && out_elems <= 2_097_152;
        if use_par {
            let threads = rayon::current_num_threads().max(1);
            let chunk = self.rows.div_ceil(threads).max(64);
            let data = (0..self.rows)
                .into_par_iter()
                .step_by(chunk)
                .map(|start| {
                    let end = (start + chunk).min(self.rows);
                    let mut local = vec![0.0f64; out_elems];
                    for r in start..end {
                        let b_row = &b.data[(r * k)..((r + 1) * k)];
                        let (rcols, rvals) = self.row_slice(r);
                        for (&c, &v) in rcols.iter().zip(rvals.iter()) {
                            let dst_row = &mut local[(c * k)..((c + 1) * k)];
                            for (dst, &bv) in dst_row.iter_mut().zip(b_row.iter()) {
                                *dst += v * bv;
                            }
                        }
                    }
                    local
                })
                .reduce(
                    || vec![0.0f64; out_elems],
                    |mut a, b_acc| {
                        for (dst, &src) in a.iter_mut().zip(b_acc.iter()) {
                            *dst += src;
                        }
                        a
                    },
                );
            Matrix::from_vec(self.cols, k, data)
        } else {
            let mut out = Matrix::zeros(self.cols, k);
            for r in 0..self.rows {
                let b_row = &b.data[(r * k)..((r + 1) * k)];
                let (rcols, rvals) = self.row_slice(r);
                for (&c, &v) in rcols.iter().zip(rvals.iter()) {
                    let dst_row = &mut out.data[(c * k)..((c + 1) * k)];
                    for (dst, &bv) in dst_row.iter_mut().zip(b_row.iter()) {
                        *dst += v * bv;
                    }
                }
            }
            Ok(out)
        }
    }

    /// Computes squared L2 norm of each row.
    pub fn row_norms_sq(&self) -> Vec<f64> {
        (0..self.rows)
            .map(|r| {
                let (_, vals) = self.row_slice(r);
                vals.iter().map(|&v| v * v).sum()
            })
            .collect()
    }

    /// Computes column sums `1^T * A`.
    pub fn col_sums(&self) -> Vec<f64> {
        let mut sums = vec![0.0f64; self.cols];
        for (&c, &v) in self.indices.iter().zip(self.data.iter()) {
            sums[c] += v;
        }
        sums
    }

    /// Computes weighted column sums `w^T * A`.
    pub fn weighted_col_sums(&self, sample_weight: &[f64]) -> OchreResult<Vec<f64>> {
        self.spmv_t(sample_weight)
    }
}

impl CscMatrix {
    /// Constructs and validates a CSC matrix (`rows x cols`) (＾▽＾).
    pub fn new(
        rows: usize,
        cols: usize,
        data: Vec<f64>,
        indices: Vec<usize>,
        indptr: Vec<usize>,
    ) -> OchreResult<Self> {
        validate_compressed(cols, rows, &data, &indices, &indptr, "CSC")?;
        Ok(Self {
            rows,
            cols,
            data,
            indices,
            indptr,
        })
    }

    /// Number of stored non-zero entries.
    #[inline]
    pub fn nnz(&self) -> usize {
        self.data.len()
    }

    /// Returns `(row_indices, values)` slice for column `c`.
    #[inline]
    pub fn col_slice(&self, c: usize) -> (&[usize], &[f64]) {
        let start = self.indptr[c];
        let end = self.indptr[c + 1];
        (&self.indices[start..end], &self.data[start..end])
    }

    /// Converts CSC to CSR in `O(nnz + rows + cols)` time.
    pub fn to_csr(&self) -> CsrMatrix {
        let mut row_counts = vec![0usize; self.rows];
        for &r in &self.indices {
            row_counts[r] += 1;
        }
        let mut indptr = vec![0usize; self.rows + 1];
        for r in 0..self.rows {
            indptr[r + 1] = indptr[r] + row_counts[r];
        }
        let mut next = indptr[..self.rows].to_vec();
        let mut indices = vec![0usize; self.nnz()];
        let mut data = vec![0.0f64; self.nnz()];
        for c in 0..self.cols {
            let (rows, vals) = self.col_slice(c);
            for (&r, &v) in rows.iter().zip(vals.iter()) {
                let pos = next[r];
                indices[pos] = c;
                data[pos] = v;
                next[r] += 1;
            }
        }
        CsrMatrix {
            rows: self.rows,
            cols: self.cols,
            data,
            indices,
            indptr,
        }
    }

    /// Materializes a dense row-major `Matrix`.
    pub fn to_dense(&self) -> Matrix {
        let mut out = Matrix::zeros(self.rows, self.cols);
        for c in 0..self.cols {
            let (rows, vals) = self.col_slice(c);
            for (&r, &v) in rows.iter().zip(vals.iter()) {
                out.data[r * self.cols + c] += v;
            }
        }
        out
    }

    /// Computes `y = A * x` directly on CSC storage.
    pub fn spmv(&self, x: &[f64]) -> OchreResult<Vec<f64>> {
        if x.len() != self.cols {
            return Err(OchreError::MatvecDimensionMismatch {
                cols: self.cols,
                len: x.len(),
            });
        }
        let mut out = vec![0.0f64; self.rows];
        for (c, &xc) in x.iter().enumerate() {
            if xc == 0.0 {
                continue;
            }
            let (rows, vals) = self.col_slice(c);
            for (&r, &v) in rows.iter().zip(vals.iter()) {
                out[r] += v * xc;
            }
        }
        Ok(out)
    }

    /// Computes `z = A^T * y` directly on CSC storage.
    pub fn spmv_t(&self, y: &[f64]) -> OchreResult<Vec<f64>> {
        if y.len() != self.rows {
            return Err(OchreError::MatvecDimensionMismatch {
                cols: self.rows,
                len: y.len(),
            });
        }
        let mut out = vec![0.0f64; self.cols];
        for (c, dst) in out.iter_mut().enumerate() {
            let (rows, vals) = self.col_slice(c);
            let mut acc = 0.0;
            for (&r, &v) in rows.iter().zip(vals.iter()) {
                acc += v * y[r];
            }
            *dst = acc;
        }
        Ok(out)
    }
}

#[cfg(feature = "python")]
fn read_index_buffer(py: Python<'_>, obj: &Bound<'_, PyAny>, name: &str) -> PyResult<Vec<usize>> {
    if let Ok(buf) = PyBuffer::<i32>::get(obj) {
        let vals = buf.to_vec(py)?;
        let mut out = Vec::with_capacity(vals.len());
        for v in vals {
            if v < 0 {
                return Err(OchreError::InvalidParameter(format!(
                    "Negative sparse {name} entry {v} ( >_< )"
                ))
                .into());
            }
            out.push(v as usize);
        }
        return Ok(out);
    }
    if let Ok(buf) = PyBuffer::<i64>::get(obj) {
        let vals = buf.to_vec(py)?;
        let mut out = Vec::with_capacity(vals.len());
        for v in vals {
            if v < 0 {
                return Err(OchreError::InvalidParameter(format!(
                    "Negative sparse {name} entry {v} ( >_< )"
                ))
                .into());
            }
            out.push(v as usize);
        }
        return Ok(out);
    }
    Err(OchreError::InvalidParameter(format!(
        "Sparse {name} buffer must be contiguous int32 or int64 ( >_< )"
    ))
    .into())
}

/// Zero-dense PyBuffer ingestion from SciPy `csr_matrix` / `csc_matrix` components (*≧ω≦*).
#[cfg(feature = "python")]
pub fn py_buffers_to_csr(
    py: Python<'_>,
    data: &Bound<'_, PyAny>,
    indices: &Bound<'_, PyAny>,
    indptr: &Bound<'_, PyAny>,
    rows: usize,
    cols: usize,
) -> PyResult<CsrMatrix> {
    let data_buf = PyBuffer::<f64>::get(data)?;
    let data_vec = data_buf.to_vec(py)?;
    let idx_vec = read_index_buffer(py, indices, "indices")?;
    let ptr_vec = read_index_buffer(py, indptr, "indptr")?;
    Ok(CsrMatrix::new(rows, cols, data_vec, idx_vec, ptr_vec)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_csr_csc_roundtrip_and_spmv_spmm_parity() {
        let dense = Matrix::from_vec(
            4,
            5,
            vec![
                1.0, 0.0, 2.5, 0.0, -1.0, // row 0
                0.0, 0.0, 0.0, 3.0, 0.0, // row 1
                0.0, 0.0, 0.0, 0.0, 0.0, // row 2 (all zero)
                -2.0, 4.0, 0.0, 0.5, 1.5, // row 3
            ],
        )
        .unwrap();
        let csr = CsrMatrix::from_dense(&dense, 0.0);
        assert_eq!(csr.nnz(), 8);
        assert_eq!(csr.to_dense().data, dense.data);

        let csc = csr.to_csc();
        assert_eq!(csc.nnz(), 8);
        assert_eq!(csc.to_dense().data, dense.data);
        assert_eq!(csc.to_csr().to_dense().data, dense.data);

        let x = vec![0.5, -1.0, 2.0, 0.25, 3.0];
        let y_dense = dense.matvec(&x).unwrap();
        let y_csr = csr.spmv(&x).unwrap();
        let y_csc = csc.spmv(&x).unwrap();
        for i in 0..4 {
            assert!((y_dense[i] - y_csr[i]).abs() < 1e-12);
            assert!((y_dense[i] - y_csc[i]).abs() < 1e-12);
        }

        let v = vec![1.5, -0.5, 2.0, 0.75];
        let z_csr = csr.spmv_t(&v).unwrap();
        let z_csc = csc.spmv_t(&v).unwrap();
        let dense_t = dense.transpose();
        let z_dense = dense_t.matvec(&v).unwrap();
        for j in 0..5 {
            assert!((z_dense[j] - z_csr[j]).abs() < 1e-12);
            assert!((z_dense[j] - z_csc[j]).abs() < 1e-12);
        }

        let b = Matrix::from_vec(5, 3, (0..15).map(|i| (i as f64) * 0.3 - 1.0).collect()).unwrap();
        let ab_dense = dense.matmul(&b).unwrap();
        let ab_csr = csr.spmm_dense(&b).unwrap();
        for (a, s) in ab_dense.data.iter().zip(ab_csr.data.iter()) {
            assert!((a - s).abs() < 1e-12);
        }

        let b2 = Matrix::from_vec(4, 3, (0..12).map(|i| (i as f64) * 0.2 + 0.5).collect()).unwrap();
        let atb_dense = dense_t.matmul(&b2).unwrap();
        let atb_csr = csr.spmm_t_dense(&b2).unwrap();
        for (a, s) in atb_dense.data.iter().zip(atb_csr.data.iter()) {
            assert!((a - s).abs() < 1e-12);
        }
    }

    #[test]
    fn test_csr_validation_rejects_bad_inputs() {
        assert!(CsrMatrix::new(2, 3, vec![1.0], vec![3], vec![0, 1, 1]).is_err());
        assert!(CsrMatrix::new(2, 3, vec![1.0], vec![0], vec![0, 2, 1]).is_err());
        assert!(CsrMatrix::new(2, 3, vec![f64::NAN], vec![0], vec![0, 1, 1]).is_err());
        assert!(CsrMatrix::from_i32_indices(1, 2, vec![1.0], &[-1], &[0, 1]).is_err());
    }
}
