//! Integration smoke tests for OchreML C FFI Runtime (`ochreml-ffi`) (*≧ω≦*).

use ochreml::dit_io::append_omfn_trailer;
use ochreml::matrix::Matrix;
use ochreml::ridge::Ridge;
use ochreml_ffi::{
    OCHREML_ERR_BUFFER_TOO_SMALL, OCHREML_OK, ochreml_free_model, ochreml_free_string,
    ochreml_last_error, ochreml_load_dit, ochreml_load_dit_bytes, ochreml_model_n_features,
    ochreml_model_n_outputs, ochreml_model_tag, ochreml_predict_f64, ochreml_version,
};
use std::ffi::{CStr, CString};

#[test]
fn test_ffi_load_dit_with_omfn_and_predict_exact_parity() {
    let x = Matrix::from_2d(&[
        vec![1.0, 2.0, 0.5],
        vec![2.0, -1.0, 1.5],
        vec![3.0, 0.5, -2.0],
        vec![-1.0, 4.0, 1.0],
        vec![0.5, -2.5, 3.0],
    ])
    .unwrap();
    let y = vec![5.5, 2.25, 1.0, 7.5, -0.5];

    let mut ridge = Ridge::new(0.25, true, Some("cpu".to_string())).unwrap();
    ridge.fit(&x, &y).unwrap();
    let rust_preds = ridge.predict(&x).unwrap();

    // Write .dit WITH self-delimiting OMFN trailer to confirm C FFI strips it cleanly
    let raw_bytes = append_omfn_trailer(
        &ridge.to_bytes(),
        &["feat_a".into(), "feat_b".into(), "feat_c".into()],
    );

    let mut tmp = std::env::temp_dir();
    tmp.push(format!("ochreml_ffi_smoke_{}.dit", std::process::id()));
    std::fs::write(&tmp, &raw_bytes).unwrap();

    let c_path = CString::new(tmp.to_string_lossy().as_ref()).unwrap();
    let c_dev = CString::new("cpu").unwrap();

    // SAFETY: Valid C strings, output buffers, and handle lifecycle verified in test.
    unsafe {
        let ver_ptr = ochreml_version();
        assert!(!ver_ptr.is_null());
        let ver = CStr::from_ptr(ver_ptr).to_str().unwrap();
        assert!(!ver.is_empty());
        ochreml_free_string(ver_ptr);

        let handle = ochreml_load_dit(c_path.as_ptr(), c_dev.as_ptr());
        assert!(
            !handle.is_null(),
            "Failed to load .dit: {:?}",
            CStr::from_ptr(ochreml_last_error())
        );
        assert_eq!(ochreml_model_tag(handle), 4); // TAG_RIDGE
        assert_eq!(ochreml_model_n_features(handle), 3);
        assert_eq!(ochreml_model_n_outputs(handle), 1);

        let mut out = vec![0.0f64; x.rows];
        let rc = ochreml_predict_f64(
            handle,
            x.data.as_ptr(),
            x.rows,
            x.cols,
            out.as_mut_ptr(),
            out.len(),
        );
        assert_eq!(rc, OCHREML_OK);
        for (a, b) in rust_preds.iter().zip(out.iter()) {
            assert!((a - b).abs() < 1e-12, "FFI mismatch: {a} vs {b}");
        }

        // Buffer-too-small error handling check
        let mut tiny = [0.0f64; 1];
        let rc_small = ochreml_predict_f64(
            handle,
            x.data.as_ptr(),
            x.rows,
            x.cols,
            tiny.as_mut_ptr(),
            tiny.len(),
        );
        assert_eq!(rc_small, OCHREML_ERR_BUFFER_TOO_SMALL);
        assert!(!ochreml_last_error().is_null());

        ochreml_free_model(handle);

        // Also test in-memory bytes load
        let mem_handle =
            ochreml_load_dit_bytes(raw_bytes.as_ptr(), raw_bytes.len(), std::ptr::null());
        assert!(!mem_handle.is_null());
        let mut out2 = vec![0.0f64; x.rows];
        assert_eq!(
            ochreml_predict_f64(
                mem_handle,
                x.data.as_ptr(),
                x.rows,
                x.cols,
                out2.as_mut_ptr(),
                out2.len()
            ),
            OCHREML_OK
        );
        for (a, b) in rust_preds.iter().zip(out2.iter()) {
            assert!((a - b).abs() < 1e-12);
        }
        ochreml_free_model(mem_handle);
    }

    let _ = std::fs::remove_file(&tmp);
}
