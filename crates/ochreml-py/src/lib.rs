//! Thin PyO3 Python extension entrypoint (`ochreml._ochreml`) for OchreML (＾▽＾)

use pyo3::prelude::*;

#[pymodule]
fn _ochreml(m: &Bound<'_, PyModule>) -> PyResult<()> {
    ochreml::register_ochreml_pymodule(m)
}
