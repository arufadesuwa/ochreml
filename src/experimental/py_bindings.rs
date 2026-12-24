// OchreML PyO3 Bindings for Experimental Algorithms (_ochreml.experimental) (*≧ω≦*)
// WARNING: Experimental estimators (ResoHD v3.2 & EntroSketch) available exclusively in v1.0.1a5.

use crate::dit_io::validate_dit_path;
use crate::experimental::{
    AtomRecord, AtomValue, EntroSketchAnomalyDetector, EntroSketchClassifier, ResoHDClassifier,
    ResoHDRegressor, encode_signal_to_bytes,
};
use crate::matrix::Matrix;
use crate::preprocessing::py_helpers::buffer_to_pooled_matrix;
use pyo3::buffer::PyBuffer;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use std::fs;

fn py_buf_to_matrix(
    py: Python<'_>,
    x_buf: &PyBuffer<f64>,
    rows: usize,
    cols: usize,
) -> PyResult<Matrix> {
    if x_buf.dimensions() == 2 {
        let pooled = buffer_to_pooled_matrix(py, x_buf)?;
        return Ok(pooled.mat.clone());
    }
    let flat = x_buf.to_vec(py)?;
    Ok(Matrix::from_vec(rows, cols, flat)?)
}

type PyAtomTuple = (String, bool, f64, String);

fn convert_py_atoms(raw: Vec<Vec<PyAtomTuple>>) -> Vec<AtomRecord> {
    raw.into_iter()
        .map(|rec| {
            rec.into_iter()
                .map(|(k, is_num, num_val, sym_val)| {
                    if is_num {
                        (k, AtomValue::Num(num_val))
                    } else {
                        (k, AtomValue::Sym(sym_val))
                    }
                })
                .collect()
        })
        .collect()
}

fn matrix_to_nested(m: &crate::matrix::Matrix) -> Vec<Vec<f64>> {
    let mut out = Vec::with_capacity(m.rows);
    for r in 0..m.rows {
        out.push(m.data[r * m.cols..(r + 1) * m.cols].to_vec());
    }
    out
}

/// Encode a 1D numeric waveform into Delta-Bytes for EntroSketch (o´∀｀o).
#[pyfunction]
fn py_encode_signal_to_bytes<'py>(py: Python<'py>, sig: Vec<f64>) -> Bound<'py, PyBytes> {
    let bytes = encode_signal_to_bytes(&sig);
    PyBytes::new(py, &bytes)
}

// ============================================================================
// PyResoHDClassifier
// ============================================================================

#[pyclass(name = "ResoHDClassifier")]
pub struct PyResoHDClassifier {
    inner: ResoHDClassifier,
}

#[pymethods]
impl PyResoHDClassifier {
    #[new]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        n_stages = 8,
        probe_dim = 256,
        probe_dim_3rd = 512,
        stage_dim = 256,
        z_threshold = 2.0,
        bonferroni_scale = 1.20,
        enable_3rd_order = true,
        top_k_keys = None,
        use_nonlinear_mix = true,
        use_linear_skip = true,
        max_skip_keys = 64,
        max_probe_samples = 4096,
        max_loo_samples = 12000,
        chunk_size = 8192,
        seed = 42,
        device = None
    ))]
    fn new(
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
    ) -> PyResult<Self> {
        let inner = ResoHDClassifier::new(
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
            device,
        )?;
        Ok(Self { inner })
    }

    fn fit_buffer(
        &mut self,
        py: Python<'_>,
        x_buf: PyBuffer<f64>,
        rows: usize,
        cols: usize,
        y: Vec<f64>,
    ) -> PyResult<()> {
        let x = py_buf_to_matrix(py, &x_buf, rows, cols)?;
        py.detach(|| self.inner.fit_tabular(&x, &y))?;
        Ok(())
    }

    fn fit_atoms(
        &mut self,
        py: Python<'_>,
        records: Vec<Vec<PyAtomTuple>>,
        y: Vec<f64>,
    ) -> PyResult<()> {
        let atoms = convert_py_atoms(records);
        py.detach(|| self.inner.fit_atoms(&atoms, &y))?;
        Ok(())
    }

    fn partial_fit_buffer(
        &mut self,
        py: Python<'_>,
        x_buf: PyBuffer<f64>,
        rows: usize,
        cols: usize,
        y: Vec<f64>,
        forgetting_factor: f64,
    ) -> PyResult<()> {
        let x = py_buf_to_matrix(py, &x_buf, rows, cols)?;
        py.detach(|| self.inner.partial_fit_tabular(&x, &y, forgetting_factor))?;
        Ok(())
    }

    fn partial_fit_atoms(
        &mut self,
        py: Python<'_>,
        records: Vec<Vec<PyAtomTuple>>,
        y: Vec<f64>,
        forgetting_factor: f64,
    ) -> PyResult<()> {
        let atoms = convert_py_atoms(records);
        py.detach(|| self.inner.partial_fit_atoms(&atoms, &y, forgetting_factor))?;
        Ok(())
    }

    fn predict_buffer(
        &self,
        py: Python<'_>,
        x_buf: PyBuffer<f64>,
        rows: usize,
        cols: usize,
    ) -> PyResult<Vec<f64>> {
        let x = py_buf_to_matrix(py, &x_buf, rows, cols)?;
        Ok(py.detach(|| self.inner.predict_tabular(&x))?)
    }

    fn predict_atoms(&self, py: Python<'_>, records: Vec<Vec<PyAtomTuple>>) -> PyResult<Vec<f64>> {
        let atoms = convert_py_atoms(records);
        Ok(py.detach(|| self.inner.predict_atoms(&atoms))?)
    }

    fn predict_proba_buffer(
        &self,
        py: Python<'_>,
        x_buf: PyBuffer<f64>,
        rows: usize,
        cols: usize,
    ) -> PyResult<Vec<Vec<f64>>> {
        let x = py_buf_to_matrix(py, &x_buf, rows, cols)?;
        let mat = py.detach(|| self.inner.predict_proba_tabular(&x))?;
        Ok(matrix_to_nested(&mat))
    }

    fn predict_proba_atoms(
        &self,
        py: Python<'_>,
        records: Vec<Vec<PyAtomTuple>>,
    ) -> PyResult<Vec<Vec<f64>>> {
        let atoms = convert_py_atoms(records);
        let mat = py.detach(|| self.inner.predict_proba_atoms(&atoms))?;
        Ok(matrix_to_nested(&mat))
    }

    #[pyo3(signature = (k = 8))]
    fn top_resonant_keys(&self, k: usize) -> Vec<(String, f64, f64, f64)> {
        self.inner.top_resonant_keys(k)
    }

    fn set_device(&mut self, device: Option<&str>) -> PyResult<()> {
        self.inner.set_device(device)?;
        Ok(())
    }

    fn to_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.inner.to_bytes())
    }

    #[staticmethod]
    #[pyo3(signature = (data, device = None))]
    fn from_bytes(data: &[u8], device: Option<&str>) -> PyResult<Self> {
        Ok(Self {
            inner: ResoHDClassifier::from_bytes(data, device)?,
        })
    }

    fn save(&self, path: &str) -> PyResult<()> {
        validate_dit_path(path)?;
        fs::write(path, self.inner.to_bytes())
            .map_err(|e| PyValueError::new_err(format!("Failed to save .dit file: {e} (´；ω；`)")))
    }

    #[staticmethod]
    #[pyo3(signature = (path, device = None))]
    fn load(path: &str, device: Option<&str>) -> PyResult<Self> {
        validate_dit_path(path)?;
        let bytes = fs::read(path).map_err(|e| {
            PyValueError::new_err(format!("Failed to read .dit file: {e} (´；ω；`)"))
        })?;
        Self::from_bytes(&bytes, device)
    }

    #[getter]
    fn classes_(&self) -> Vec<f64> {
        self.inner.classes_.clone()
    }
    #[getter]
    fn n_stages_(&self) -> usize {
        self.inner.n_stages_fitted()
    }
    #[getter]
    fn signal_detected_(&self) -> bool {
        self.inner.signal_detected_
    }
    #[getter]
    fn n_features_in_(&self) -> Option<usize> {
        self.inner.n_features_in_
    }
    #[getter]
    fn device_(&self) -> Option<String> {
        self.inner.device_.clone()
    }
}

// ============================================================================
// PyResoHDRegressor
// ============================================================================

#[pyclass(name = "ResoHDRegressor")]
pub struct PyResoHDRegressor {
    inner: ResoHDRegressor,
}

#[pymethods]
impl PyResoHDRegressor {
    #[new]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        loss = "huber",
        huber_k = 1.35,
        loo_min_rel_gain = 2e-3,
        n_stages = 8,
        probe_dim = 256,
        probe_dim_3rd = 512,
        stage_dim = 256,
        z_threshold = 2.0,
        bonferroni_scale = 1.20,
        enable_3rd_order = true,
        top_k_keys = None,
        use_nonlinear_mix = true,
        use_linear_skip = true,
        max_skip_keys = 64,
        max_probe_samples = 4096,
        max_loo_samples = 12000,
        chunk_size = 8192,
        seed = 42,
        device = None
    ))]
    fn new(
        loss: &str,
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
    ) -> PyResult<Self> {
        let inner = ResoHDRegressor::new(
            loss.to_string(),
            huber_k,
            loo_min_rel_gain,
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
            device,
        )?;
        Ok(Self { inner })
    }

    fn fit_buffer(
        &mut self,
        py: Python<'_>,
        x_buf: PyBuffer<f64>,
        rows: usize,
        cols: usize,
        y: Vec<f64>,
    ) -> PyResult<()> {
        let x = py_buf_to_matrix(py, &x_buf, rows, cols)?;
        py.detach(|| self.inner.fit_tabular(&x, &y))?;
        Ok(())
    }

    fn fit_atoms(
        &mut self,
        py: Python<'_>,
        records: Vec<Vec<PyAtomTuple>>,
        y: Vec<f64>,
    ) -> PyResult<()> {
        let atoms = convert_py_atoms(records);
        py.detach(|| self.inner.fit_atoms(&atoms, &y))?;
        Ok(())
    }

    fn partial_fit_buffer(
        &mut self,
        py: Python<'_>,
        x_buf: PyBuffer<f64>,
        rows: usize,
        cols: usize,
        y: Vec<f64>,
        forgetting_factor: f64,
    ) -> PyResult<()> {
        let x = py_buf_to_matrix(py, &x_buf, rows, cols)?;
        py.detach(|| self.inner.partial_fit_tabular(&x, &y, forgetting_factor))?;
        Ok(())
    }

    fn partial_fit_atoms(
        &mut self,
        py: Python<'_>,
        records: Vec<Vec<PyAtomTuple>>,
        y: Vec<f64>,
        forgetting_factor: f64,
    ) -> PyResult<()> {
        let atoms = convert_py_atoms(records);
        py.detach(|| self.inner.partial_fit_atoms(&atoms, &y, forgetting_factor))?;
        Ok(())
    }

    fn predict_buffer(
        &self,
        py: Python<'_>,
        x_buf: PyBuffer<f64>,
        rows: usize,
        cols: usize,
    ) -> PyResult<Vec<f64>> {
        let x = py_buf_to_matrix(py, &x_buf, rows, cols)?;
        Ok(py.detach(|| self.inner.predict_tabular(&x))?)
    }

    fn predict_atoms(&self, py: Python<'_>, records: Vec<Vec<PyAtomTuple>>) -> PyResult<Vec<f64>> {
        let atoms = convert_py_atoms(records);
        Ok(py.detach(|| self.inner.predict_atoms(&atoms))?)
    }

    #[pyo3(signature = (k = 8))]
    fn top_resonant_keys(&self, k: usize) -> Vec<(String, f64, f64, f64)> {
        self.inner.top_resonant_keys(k)
    }

    fn set_device(&mut self, device: Option<&str>) -> PyResult<()> {
        self.inner.set_device(device)?;
        Ok(())
    }

    fn to_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.inner.to_bytes())
    }

    #[staticmethod]
    #[pyo3(signature = (data, device = None))]
    fn from_bytes(data: &[u8], device: Option<&str>) -> PyResult<Self> {
        Ok(Self {
            inner: ResoHDRegressor::from_bytes(data, device)?,
        })
    }

    fn save(&self, path: &str) -> PyResult<()> {
        validate_dit_path(path)?;
        fs::write(path, self.inner.to_bytes())
            .map_err(|e| PyValueError::new_err(format!("Failed to save .dit file: {e} (´；ω；`)")))
    }

    #[staticmethod]
    #[pyo3(signature = (path, device = None))]
    fn load(path: &str, device: Option<&str>) -> PyResult<Self> {
        validate_dit_path(path)?;
        let bytes = fs::read(path).map_err(|e| {
            PyValueError::new_err(format!("Failed to read .dit file: {e} (´；ω；`)"))
        })?;
        Self::from_bytes(&bytes, device)
    }

    #[getter]
    fn loss(&self) -> String {
        self.inner.loss.clone()
    }
    #[getter]
    fn n_stages_(&self) -> usize {
        self.inner.n_stages_fitted()
    }
    #[getter]
    fn signal_detected_(&self) -> bool {
        self.inner.signal_detected_
    }
    #[getter]
    fn n_features_in_(&self) -> Option<usize> {
        self.inner.n_features_in_
    }
    #[getter]
    fn device_(&self) -> Option<String> {
        self.inner.device_.clone()
    }
}

// ============================================================================
// PyEntroSketchClassifier
// ============================================================================

#[pyclass(name = "EntroSketchClassifier")]
pub struct PyEntroSketchClassifier {
    inner: EntroSketchClassifier,
}

#[pymethods]
impl PyEntroSketchClassifier {
    #[new]
    #[pyo3(signature = (
        max_order = 5,
        sketch_bits = 18,
        numeric_aware = true,
        max_bytes = 8192,
        calibrate = true,
        mdl_z_threshold = 2.5,
        device = None
    ))]
    fn new(
        max_order: usize,
        sketch_bits: usize,
        numeric_aware: bool,
        max_bytes: usize,
        calibrate: bool,
        mdl_z_threshold: f64,
        device: Option<String>,
    ) -> PyResult<Self> {
        let inner = EntroSketchClassifier::new(
            max_order,
            sketch_bits,
            numeric_aware,
            max_bytes,
            calibrate,
            mdl_z_threshold,
            device,
        )?;
        Ok(Self { inner })
    }

    fn fit_bytes(&mut self, py: Python<'_>, docs: Vec<Vec<u8>>, y: Vec<f64>) -> PyResult<()> {
        py.detach(|| self.inner.fit_bytes(&docs, &y))?;
        Ok(())
    }

    fn fit_buffer(
        &mut self,
        py: Python<'_>,
        x_buf: PyBuffer<f64>,
        rows: usize,
        cols: usize,
        y: Vec<f64>,
    ) -> PyResult<()> {
        let x = py_buf_to_matrix(py, &x_buf, rows, cols)?;
        py.detach(|| self.inner.fit_tabular(&x, &y))?;
        Ok(())
    }

    fn fit_atoms(
        &mut self,
        py: Python<'_>,
        records: Vec<Vec<PyAtomTuple>>,
        y: Vec<f64>,
    ) -> PyResult<()> {
        let atoms = convert_py_atoms(records);
        py.detach(|| self.inner.fit_atoms(&atoms, &y))?;
        Ok(())
    }

    fn partial_fit_bytes(
        &mut self,
        py: Python<'_>,
        docs: Vec<Vec<u8>>,
        y: Vec<f64>,
    ) -> PyResult<()> {
        py.detach(|| self.inner.partial_fit_bytes(&docs, &y))?;
        Ok(())
    }

    fn partial_fit_buffer(
        &mut self,
        py: Python<'_>,
        x_buf: PyBuffer<f64>,
        rows: usize,
        cols: usize,
        y: Vec<f64>,
    ) -> PyResult<()> {
        let x = py_buf_to_matrix(py, &x_buf, rows, cols)?;
        py.detach(|| self.inner.partial_fit_tabular(&x, &y))?;
        Ok(())
    }

    fn partial_fit_atoms(
        &mut self,
        py: Python<'_>,
        records: Vec<Vec<PyAtomTuple>>,
        y: Vec<f64>,
    ) -> PyResult<()> {
        let atoms = convert_py_atoms(records);
        py.detach(|| self.inner.partial_fit_atoms(&atoms, &y))?;
        Ok(())
    }

    fn predict_bytes(&self, py: Python<'_>, docs: Vec<Vec<u8>>) -> PyResult<Vec<f64>> {
        Ok(py.detach(|| self.inner.predict_bytes(&docs))?)
    }

    fn predict_buffer(
        &self,
        py: Python<'_>,
        x_buf: PyBuffer<f64>,
        rows: usize,
        cols: usize,
    ) -> PyResult<Vec<f64>> {
        let x = py_buf_to_matrix(py, &x_buf, rows, cols)?;
        Ok(py.detach(|| self.inner.predict_tabular(&x))?)
    }

    fn predict_atoms(&self, py: Python<'_>, records: Vec<Vec<PyAtomTuple>>) -> PyResult<Vec<f64>> {
        let atoms = convert_py_atoms(records);
        Ok(py.detach(|| self.inner.predict_atoms(&atoms))?)
    }

    fn predict_proba_bytes(&self, py: Python<'_>, docs: Vec<Vec<u8>>) -> PyResult<Vec<Vec<f64>>> {
        let mat = py.detach(|| self.inner.predict_proba_bytes(&docs))?;
        Ok(matrix_to_nested(&mat))
    }

    fn predict_proba_buffer(
        &self,
        py: Python<'_>,
        x_buf: PyBuffer<f64>,
        rows: usize,
        cols: usize,
    ) -> PyResult<Vec<Vec<f64>>> {
        let x = py_buf_to_matrix(py, &x_buf, rows, cols)?;
        let mat = py.detach(|| self.inner.predict_proba_tabular(&x))?;
        Ok(matrix_to_nested(&mat))
    }

    fn predict_proba_atoms(
        &self,
        py: Python<'_>,
        records: Vec<Vec<PyAtomTuple>>,
    ) -> PyResult<Vec<Vec<f64>>> {
        let atoms = convert_py_atoms(records);
        let mat = py.detach(|| self.inner.predict_proba_atoms(&atoms))?;
        Ok(matrix_to_nested(&mat))
    }

    #[pyo3(signature = (docs, window_size = 16))]
    fn anomaly_score_bytes(
        &self,
        py: Python<'_>,
        docs: Vec<Vec<u8>>,
        window_size: usize,
    ) -> PyResult<Vec<f64>> {
        Ok(py.detach(|| self.inner.anomaly_score_bytes(&docs, window_size))?)
    }

    #[pyo3(signature = (x_buf, rows, cols, window_size = 16))]
    fn anomaly_score_buffer(
        &self,
        py: Python<'_>,
        x_buf: PyBuffer<f64>,
        rows: usize,
        cols: usize,
        window_size: usize,
    ) -> PyResult<Vec<f64>> {
        let x = py_buf_to_matrix(py, &x_buf, rows, cols)?;
        Ok(py.detach(|| self.inner.anomaly_score_tabular(&x, window_size))?)
    }

    #[pyo3(signature = (records, window_size = 16))]
    fn anomaly_score_atoms(
        &self,
        py: Python<'_>,
        records: Vec<Vec<PyAtomTuple>>,
        window_size: usize,
    ) -> PyResult<Vec<f64>> {
        let atoms = convert_py_atoms(records);
        Ok(py.detach(|| self.inner.anomaly_score_atoms(&atoms, window_size))?)
    }

    fn set_device(&mut self, device: Option<&str>) -> PyResult<()> {
        self.inner.set_device(device)?;
        Ok(())
    }

    fn to_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.inner.to_bytes())
    }

    #[staticmethod]
    #[pyo3(signature = (data, device = None))]
    fn from_bytes(data: &[u8], device: Option<&str>) -> PyResult<Self> {
        Ok(Self {
            inner: EntroSketchClassifier::from_bytes(data, device)?,
        })
    }

    fn save(&self, path: &str) -> PyResult<()> {
        validate_dit_path(path)?;
        fs::write(path, self.inner.to_bytes())
            .map_err(|e| PyValueError::new_err(format!("Failed to save .dit file: {e} (´；ω；`)")))
    }

    #[staticmethod]
    #[pyo3(signature = (path, device = None))]
    fn load(path: &str, device: Option<&str>) -> PyResult<Self> {
        validate_dit_path(path)?;
        let bytes = fs::read(path).map_err(|e| {
            PyValueError::new_err(format!("Failed to read .dit file: {e} (´；ω；`)"))
        })?;
        Self::from_bytes(&bytes, device)
    }

    #[getter]
    fn max_bytes(&self) -> usize {
        self.inner.max_bytes
    }
    #[getter]
    fn classes_(&self) -> Vec<f64> {
        self.inner.classes_.clone()
    }
    #[getter]
    fn signal_detected_(&self) -> bool {
        self.inner.signal_detected_
    }
    #[getter]
    fn mdl_bit_gain_(&self) -> f64 {
        self.inner.mdl_bit_gain_
    }
    #[getter]
    fn mdl_z_score_(&self) -> f64 {
        self.inner.mdl_z_score_
    }
    #[getter]
    fn mean_bg_bpb_(&self) -> f64 {
        self.inner.mean_bg_bpb_
    }
    #[getter]
    fn n_features_in_(&self) -> Option<usize> {
        self.inner.n_features_in_
    }
    #[getter]
    fn device_(&self) -> Option<String> {
        self.inner.device_.clone()
    }
}

// ============================================================================
// PyEntroSketchAnomalyDetector
// ============================================================================

#[pyclass(name = "EntroSketchAnomalyDetector")]
pub struct PyEntroSketchAnomalyDetector {
    inner: EntroSketchAnomalyDetector,
}

#[pymethods]
impl PyEntroSketchAnomalyDetector {
    #[new]
    #[pyo3(signature = (
        max_order = 5,
        sketch_bits = 18,
        numeric_aware = true,
        max_bytes = 8192,
        window_size = 16
    ))]
    fn new(
        max_order: usize,
        sketch_bits: usize,
        numeric_aware: bool,
        max_bytes: usize,
        window_size: usize,
    ) -> PyResult<Self> {
        let inner = EntroSketchAnomalyDetector::new(
            max_order,
            sketch_bits,
            numeric_aware,
            max_bytes,
            window_size,
        )?;
        Ok(Self { inner })
    }

    fn fit_bytes(&mut self, py: Python<'_>, docs: Vec<Vec<u8>>) -> PyResult<()> {
        py.detach(|| self.inner.fit_bytes(&docs))?;
        Ok(())
    }

    fn fit_buffer(
        &mut self,
        py: Python<'_>,
        x_buf: PyBuffer<f64>,
        rows: usize,
        cols: usize,
    ) -> PyResult<()> {
        let x = py_buf_to_matrix(py, &x_buf, rows, cols)?;
        py.detach(|| self.inner.fit_tabular(&x))?;
        Ok(())
    }

    fn fit_atoms(&mut self, py: Python<'_>, records: Vec<Vec<PyAtomTuple>>) -> PyResult<()> {
        let atoms = convert_py_atoms(records);
        py.detach(|| self.inner.fit_atoms(&atoms))?;
        Ok(())
    }

    fn score_samples_bytes(&self, py: Python<'_>, docs: Vec<Vec<u8>>) -> PyResult<Vec<f64>> {
        Ok(py.detach(|| self.inner.score_samples_bytes(&docs))?)
    }

    fn score_samples_buffer(
        &self,
        py: Python<'_>,
        x_buf: PyBuffer<f64>,
        rows: usize,
        cols: usize,
    ) -> PyResult<Vec<f64>> {
        let x = py_buf_to_matrix(py, &x_buf, rows, cols)?;
        Ok(py.detach(|| self.inner.score_samples_tabular(&x))?)
    }

    fn score_samples_atoms(
        &self,
        py: Python<'_>,
        records: Vec<Vec<PyAtomTuple>>,
    ) -> PyResult<Vec<f64>> {
        let atoms = convert_py_atoms(records);
        Ok(py.detach(|| self.inner.score_samples_atoms(&atoms))?)
    }

    fn to_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.inner.to_bytes())
    }

    #[staticmethod]
    fn from_bytes(data: &[u8]) -> PyResult<Self> {
        Ok(Self {
            inner: EntroSketchAnomalyDetector::from_bytes(data)?,
        })
    }

    fn save(&self, path: &str) -> PyResult<()> {
        validate_dit_path(path)?;
        fs::write(path, self.inner.to_bytes())
            .map_err(|e| PyValueError::new_err(format!("Failed to save .dit file: {e} (´；ω；`)")))
    }

    #[staticmethod]
    fn load(path: &str) -> PyResult<Self> {
        validate_dit_path(path)?;
        let bytes = fs::read(path).map_err(|e| {
            PyValueError::new_err(format!("Failed to read .dit file: {e} (´；ω；`)"))
        })?;
        Self::from_bytes(&bytes)
    }

    #[getter]
    fn max_bytes(&self) -> usize {
        self.inner.max_bytes
    }
    #[getter]
    fn normal_mean_bpb_(&self) -> f64 {
        self.inner.normal_mean_bpb_
    }
    #[getter]
    fn normal_std_bpb_(&self) -> f64 {
        self.inner.normal_std_bpb_
    }
    #[getter]
    fn n_features_in_(&self) -> Option<usize> {
        self.inner.n_features_in_
    }
}

/// Register experimental classes onto `_ochreml.experimental` submodule (＾▽＾).
pub fn register_experimental_submodule(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(py_encode_signal_to_bytes, m)?)?;
    m.add_class::<PyResoHDClassifier>()?;
    m.add_class::<PyResoHDRegressor>()?;
    m.add_class::<PyEntroSketchClassifier>()?;
    m.add_class::<PyEntroSketchAnomalyDetector>()?;
    Ok(())
}
