//! LLM-Fold12 P12 linear forward helpers (extracted overlay).
use std::ffi::c_void;
use anyhow::Result;
use onecat_ops::{OnecatStream, Session, OnecatGemmP12Desc, linear as ops_linear};
use crate::linear_weight::LinearWeight;

impl LinearWeight {
    #[allow(clippy::too_many_arguments)]
    #[allow(clippy::too_many_arguments)]
    pub fn forward_p12_split4(
        &self,
        sess: &Session,
        input: *const c_void,
        out0: *mut c_void,
        out1: *mut c_void,
        out2: *mut c_void,
        out3: *mut c_void,
        d0: i32,
        d1: i32,
        d2: i32,
        d3: i32,
        m: i32,
        stream: OnecatStream,
    ) -> Result<bool> {
        let Self::P12 {
            sm, ex, exp_lut, rowptr, ecol, eval, num_escapes, n, k,
        } = *self else {
            return Ok(false);
        };
        let k_ok = if m == 1 { (k & 15) == 0 } else { (k & 127) == 0 };
        let d3_pad = (d3 + 7) & !7;
        if !(1..=16).contains(&m)
            || !k_ok
            || d0 <= 0
            || d1 <= 0
            || d2 <= 0
            || d3 <= 0
            || (d0 & 7) != 0
            || (d1 & 7) != 0
            || (d2 & 7) != 0
            || (d0 + d1 + d2 + d3_pad) != n
        {
            return Ok(false);
        }
        ops_linear::gemm_p12_split4(
            sess,
            &OnecatGemmP12Desc {
                input,
                sm: sm.as_ptr(),
                ex: ex.as_ptr(),
                exp_lut: exp_lut.as_ptr(),
                rowptr: rowptr.as_ptr(),
                ecol: ecol.as_ptr(),
                eval: eval.as_ptr(),
                bias: std::ptr::null(),
                output: std::ptr::null_mut(),
                workspace: std::ptr::null_mut(),
                workspace_bytes: 0,
                m,
                n,
                k,
                num_escapes,
                dp_slot0: [std::ptr::null_mut(); 3],
                dp_slot1: [std::ptr::null_mut(); 3],
                dp_push_gen: std::ptr::null(),
                dp_world_size: 0,
            },
            out0, out1, out2, out3, d0, d1, d2, d3, stream,
        )?;
        Ok(true)
    }

    pub fn forward_p12_swiglu(
        &self,
        sess: &Session,
        input: *const c_void,
        out_mid: *mut c_void,
        inter_local: i32,
        m: i32,
        stream: OnecatStream,
    ) -> Result<bool> {
        let Self::P12 {
            sm, ex, exp_lut, rowptr, ecol, eval, num_escapes, n, k,
        } = *self else {
            return Ok(false);
        };
        if !(2..=8).contains(&m) || (k & 127) != 0 || (inter_local & 7) != 0 || n != 2 * inter_local {
            return Ok(false);
        }
        ops_linear::gemm_p12_swiglu(
            sess,
            &OnecatGemmP12Desc {
                input,
                sm: sm.as_ptr(),
                ex: ex.as_ptr(),
                exp_lut: exp_lut.as_ptr(),
                rowptr: rowptr.as_ptr(),
                ecol: ecol.as_ptr(),
                eval: eval.as_ptr(),
                bias: std::ptr::null(),
                output: std::ptr::null_mut(),
                workspace: std::ptr::null_mut(),
                workspace_bytes: 0,
                m,
                n,
                k,
                num_escapes,
                dp_slot0: [std::ptr::null_mut(); 3],
                dp_slot1: [std::ptr::null_mut(); 3],
                dp_push_gen: std::ptr::null(),
                dp_world_size: 0,
            },
            out_mid,
            inter_local,
            stream,
        )?;
        Ok(true)
    }

    pub fn forward_p12_geglu(
        &self,
        sess: &Session,
        input: *const c_void,
        out_mid: *mut c_void,
        inter_local: i32,
        m: i32,
        stream: OnecatStream,
    ) -> Result<bool> {
        let Self::P12 {
            sm, ex, exp_lut, rowptr, ecol, eval, num_escapes, n, k,
        } = *self else {
            return Ok(false);
        };
        if !(6..=8).contains(&m) || (k & 127) != 0 || (inter_local & 7) != 0 || n != 2 * inter_local {
            return Ok(false);
        }
        ops_linear::gemm_p12_geglu(
            sess,
            &OnecatGemmP12Desc {
                input,
                sm: sm.as_ptr(),
                ex: ex.as_ptr(),
                exp_lut: exp_lut.as_ptr(),
                rowptr: rowptr.as_ptr(),
                ecol: ecol.as_ptr(),
                eval: eval.as_ptr(),
                bias: std::ptr::null(),
                output: std::ptr::null_mut(),
                workspace: std::ptr::null_mut(),
                workspace_bytes: 0,
                m,
                n,
                k,
                num_escapes,
                dp_slot0: [std::ptr::null_mut(); 3],
                dp_slot1: [std::ptr::null_mut(); 3],
                dp_push_gen: std::ptr::null(),
                dp_world_size: 0,
            },
            out_mid,
            inter_local,
            stream,
        )?;
        Ok(true)
    }

    pub fn forward_p12_direct_push(
        &self,
        sess: &Session,
        input: *const c_void,
        output: *mut c_void,
        m: i32,
        workspace: *mut c_void,
        workspace_bytes: usize,
        mb: &onecat_ops::DirectPushMailbox,
        stream: OnecatStream,
    ) -> Result<bool> {
        let Self::P12 {
            sm, ex, exp_lut, rowptr, ecol, eval, num_escapes, n, k,
        } = *self else {
            return Ok(false);
        };
        if (n & 7) != 0 || (mb.world_size != 2 && mb.world_size != 4) {
            return Ok(false);
        }
        ops_linear::gemm_p12(
            sess,
            &OnecatGemmP12Desc {
                input,
                sm: sm.as_ptr(),
                ex: ex.as_ptr(),
                exp_lut: exp_lut.as_ptr(),
                rowptr: rowptr.as_ptr(),
                ecol: ecol.as_ptr(),
                eval: eval.as_ptr(),
                bias: std::ptr::null(),
                output,
                workspace,
                workspace_bytes,
                m,
                n,
                k,
                num_escapes,
                dp_slot0: [mb.slot0[0].as_mut_ptr(), mb.slot0[1].as_mut_ptr(), mb.slot0[2].as_mut_ptr()],
                dp_slot1: [mb.slot1[0].as_mut_ptr(), mb.slot1[1].as_mut_ptr(), mb.slot1[2].as_mut_ptr()],
                dp_push_gen: mb.push_gen.as_ptr(),
                dp_world_size: mb.world_size,
            },
            stream,
        )?;
        Ok(true)
    }

    /// Zero-copy prefix row view (`0..prefix_n`) over a `LinearWeight::P12` matrix.
    /// Valid because `sm` `[n, k]`, `ex` `[n, k/2]`, and `rowptr` `[n+1]` (`rowptr[0] == 0`) are
    /// row-major from row `0`, sharing `exp_lut`, `ecol`, and `eval` unmodified.
    #[inline]
    pub fn slice_p12_prefix_rows(&self, prefix_n: i32) -> Option<Self> {
        let Self::P12 {
            sm, ex, exp_lut, rowptr, ecol, eval, num_escapes, n, k,
        } = *self else {
            return None;
        };
        if prefix_n <= 0 || prefix_n > n {
            return None;
        }
        Some(Self::P12 {
            sm,
            ex,
            exp_lut,
            rowptr,
            ecol,
            eval,
            num_escapes,
            n: prefix_n,
            k,
        })
    }

    pub fn forward_p12_relu2(
        &self,
        sess: &Session,
        input: *const c_void,
        output: *mut c_void,
        clamp_scale: f32,
        m: i32,
        stream: OnecatStream,
    ) -> Result<bool> {
        let Self::P12 {
            sm, ex, exp_lut, rowptr, ecol, eval, num_escapes, n, k,
        } = *self else {
            return Ok(false);
        };
        if !(1..=16).contains(&m) || (k & 15) != 0 {
            return Ok(false);
        }
        ops_linear::gemm_p12_relu2(
            sess,
            &OnecatGemmP12Desc {
                input,
                sm: sm.as_ptr(),
                ex: ex.as_ptr(),
                exp_lut: exp_lut.as_ptr(),
                rowptr: rowptr.as_ptr(),
                ecol: ecol.as_ptr(),
                eval: eval.as_ptr(),
                bias: std::ptr::null(),
                output,
                workspace: std::ptr::null_mut(),
                workspace_bytes: 0,
                m,
                n,
                k,
                num_escapes,
                dp_slot0: [std::ptr::null_mut(); 3],
                dp_slot1: [std::ptr::null_mut(); 3],
                dp_push_gen: std::ptr::null(),
                dp_world_size: 0,
            },
            clamp_scale,
            stream,
        )?;
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_p12_split2_fp32(
        &self,
        sess: &Session,
        input: *const c_void,
        out0_fp16: *mut c_void,
        out1_fp32: *mut c_void,
        d0: i32,
        d1: i32,
        m: i32,
        workspace: *mut c_void,
        workspace_bytes: usize,
        stream: OnecatStream,
    ) -> Result<bool> {
        let Self::P12 {
            sm, ex, exp_lut, rowptr, ecol, eval, num_escapes, n, k,
        } = *self else {
            return Ok(false);
        };
        if m <= 0
            || (k & 15) != 0
            || d0 <= 0
            || d1 <= 0
            || (d0 & 7) != 0
            || (d1 & 7) != 0
            || (d0 + d1) != n
        {
            return Ok(false);
        }
        if m > 1 && m <= 16 && (k & 127) != 0 {
            return Ok(false);
        }
        ops_linear::gemm_p12_split2_fp32(
            sess,
            &OnecatGemmP12Desc {
                input,
                sm: sm.as_ptr(),
                ex: ex.as_ptr(),
                exp_lut: exp_lut.as_ptr(),
                rowptr: rowptr.as_ptr(),
                ecol: ecol.as_ptr(),
                eval: eval.as_ptr(),
                bias: std::ptr::null(),
                output: std::ptr::null_mut(),
                workspace,
                workspace_bytes,
                m,
                n,
                k,
                num_escapes,
                dp_slot0: [std::ptr::null_mut(); 3],
                dp_slot1: [std::ptr::null_mut(); 3],
                dp_push_gen: std::ptr::null(),
                dp_world_size: 0,
            },
            out0_fp16,
            out1_fp32,
            d0,
            d1,
            stream,
        )?;
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_p12_beta_strided(
        &self,
        sess: &Session,
        input: *const c_void,
        output: *mut c_void,
        m: i32,
        a_row_stride: i32,
        beta: f32,
        workspace: *mut c_void,
        workspace_bytes: usize,
        stream: OnecatStream,
    ) -> Result<bool> {
        let Self::P12 {
            sm, ex, exp_lut, rowptr, ecol, eval, num_escapes, n, k,
        } = *self else {
            return Ok(false);
        };
        if m <= 0 || (k & 15) != 0 || (a_row_stride > 0 && a_row_stride < k) {
            return Ok(false);
        }
        ops_linear::gemm_p12_beta_strided(
            sess,
            &OnecatGemmP12Desc {
                input,
                sm: sm.as_ptr(),
                ex: ex.as_ptr(),
                exp_lut: exp_lut.as_ptr(),
                rowptr: rowptr.as_ptr(),
                ecol: ecol.as_ptr(),
                eval: eval.as_ptr(),
                bias: std::ptr::null(),
                output,
                workspace,
                workspace_bytes,
                m,
                n,
                k,
                num_escapes,
                dp_slot0: [std::ptr::null_mut(); 3],
                dp_slot1: [std::ptr::null_mut(); 3],
                dp_push_gen: std::ptr::null(),
                dp_world_size: 0,
            },
            a_row_stride,
            beta,
            stream,
        )?;
        Ok(true)
    }

}
