use std::ffi::{c_char, c_int, CStr};
use std::slice;

use crate::block_data::CheckObject;

unsafe extern "C" {
    fn cuda_filter_batch(
        start: u64,
        root_count: u64,
        checks: *const CheckObject,
        stage_offsets: *const u64,
        stage_counts: *const u64,
        stage_count: u64,
        host_results: *mut *mut u64,
        result_count: *mut u64,
    ) -> c_int;
    fn cuda_release_results(results: *mut u64);
    fn cuda_error_message(error: c_int) -> *const c_char;
}

pub(crate) fn filter_batch(
    start: u64,
    root_count: u64,
    stages: &[Vec<CheckObject>],
) -> Result<Vec<u64>, String> {
    let mut checks = Vec::new();
    let mut offsets = Vec::with_capacity(stages.len());
    let mut counts = Vec::with_capacity(stages.len());
    for stage in stages {
        offsets.push(checks.len() as u64);
        counts.push(stage.len() as u64);
        checks.extend_from_slice(stage);
    }

    let mut result_ptr = std::ptr::null_mut();
    let mut result_count = 0;
    let status = unsafe {
        cuda_filter_batch(
            start,
            root_count,
            checks.as_ptr(),
            offsets.as_ptr(),
            counts.as_ptr(),
            stages.len() as u64,
            &mut result_ptr,
            &mut result_count,
        )
    };
    if status != 0 {
        let message = unsafe {
            let text = CStr::from_ptr(cuda_error_message(status));
            text.to_string_lossy().into_owned()
        };
        return Err(format!("CUDA search failed: {message} (error {status})"));
    }

    let results = if result_count == 0 {
        Vec::new()
    } else {
        if result_ptr.is_null() || result_count > usize::MAX as u64 {
            unsafe { cuda_release_results(result_ptr) };
            return Err("CUDA search returned an invalid result buffer".to_string());
        }
        unsafe { slice::from_raw_parts(result_ptr, result_count as usize).to_vec() }
    };
    if !result_ptr.is_null() {
        unsafe { cuda_release_results(result_ptr) };
    }
    Ok(results)
}
