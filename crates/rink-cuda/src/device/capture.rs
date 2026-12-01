//! Stream capture for fixed, rank-local work including cuBLAS calls.
use super::{Cuda, Owner};
use cudarc::{
    cublas,
    driver::{result, sys},
};
use rink_core::{Result, ensure};
use std::{ptr, rc::Rc};

pub struct StreamCapture {
    owner: Rc<Owner>,
    active: bool,
    before: u64,
}

pub struct CapturedGraph {
    owner: Rc<Owner>,
    exec: sys::CUgraphExec,
    dispatches: u64,
}

impl Cuda {
    // cuBLAS otherwise may add an allocation to each captured GEMM graph.
    pub fn prepare_blas_capture(&mut self) -> Result<()> {
        if self.blas_workspace.is_none() {
            let buffer = self.alloc_buffer(32 << 20)?;
            let handle = self
                .blas
                .as_ref()
                .ok_or_else(|| rink_core::Error::msg("cuBLAS unavailable"))?;
            unsafe {
                cublas::sys::cublasSetWorkspace_v2(
                    *handle.handle(),
                    buffer.ptr as *mut _,
                    buffer.len,
                )
                .result()?;
            }
            self.blas_workspace = Some(buffer);
        }
        Ok(())
    }
    pub fn begin_stream_capture(&mut self) -> Result<StreamCapture> {
        self.flush_graph()?;
        self.begin_encoding()?;
        self.owner
            .stream
            .begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
        Ok(StreamCapture {
            owner: self.owner.clone(),
            active: true,
            before: self.stats.dispatches,
        })
    }
}

impl StreamCapture {
    pub fn finish(mut self, device: &mut Cuda) -> Result<CapturedGraph> {
        ensure!(
            Rc::ptr_eq(&self.owner, &device.owner),
            "ending CUDA capture on another device"
        );
        self.owner.stream.context().bind_to_thread()?;
        self.active = false;
        let raw = unsafe { result::stream::end_capture(self.owner.stream.cu_stream())? };
        ensure!(!raw.is_null(), "empty CUDA capture");
        let mut exec = ptr::null_mut();
        unsafe {
            let result = sys::cuGraphInstantiateWithFlags(&mut exec, raw, 0).result();
            sys::cuGraphDestroy(raw);
            result?;
        }
        let dispatches = device.stats.dispatches - self.before;
        device.stats.dispatches = self.before;
        Ok(CapturedGraph {
            owner: self.owner.clone(),
            exec,
            dispatches,
        })
    }
}

impl Drop for StreamCapture {
    fn drop(&mut self) {
        if self.active && self.owner.stream.context().bind_to_thread().is_ok() {
            unsafe {
                if let Ok(raw) = result::stream::end_capture(self.owner.stream.cu_stream()) {
                    if !raw.is_null() {
                        sys::cuGraphDestroy(raw);
                    }
                }
            }
        }
    }
}

impl CapturedGraph {
    /// Materialize the executable before launching cooperating peer kernels.
    pub fn upload(&self) -> Result<()> {
        self.owner.stream.context().bind_to_thread()?;
        unsafe {
            sys::cuGraphUpload(self.exec, self.owner.stream.cu_stream()).result()?;
        }
        self.owner.stream.synchronize()?;
        Ok(())
    }
    /// Run the captured operations on their original stream.
    ///
    /// # Safety
    /// All captured device addresses and kernels must remain valid, and inputs must
    /// be initialized for this execution before it reaches the stream.
    pub unsafe fn launch(&self, device: &mut Cuda) -> Result<()> {
        ensure!(
            Rc::ptr_eq(&device.owner, &self.owner),
            "CUDA graph belongs to another device"
        );
        self.owner.stream.context().bind_to_thread()?;
        unsafe {
            sys::cuGraphLaunch(self.exec, self.owner.stream.cu_stream()).result()?;
        }
        device.stats.dispatches += self.dispatches;
        self.owner.pending.set(true);
        Ok(())
    }
}

impl Drop for CapturedGraph {
    fn drop(&mut self) {
        if self.owner.stream.context().bind_to_thread().is_ok() {
            unsafe {
                sys::cuGraphExecDestroy(self.exec);
            }
        }
    }
}
