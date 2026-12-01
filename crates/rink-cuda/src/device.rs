use crate::graph::{Graph, Launch};
use cudarc::{
    cublas::{self, CudaBlas},
    driver::{CudaContext, CudaEvent, CudaStream, result, sys},
    nvrtc::{CompileOptions, compile_ptx_with_opts},
};
use rink_core::{
    Accelerator, AcceleratorKind, Argument, Buffer, DeviceStats, InsufficientMemory, KernelSource,
    KernelStats, Result, ensure,
};
use std::{
    cell::Cell,
    collections::{BTreeMap, HashMap},
    ffi::{CString, c_void},
    rc::Rc,
    sync::Arc,
    time::Instant,
};

struct Owner {
    stream: Arc<CudaStream>,
    pending: Cell<bool>,
}

impl Owner {
    fn sync(&self) -> Result<()> {
        self.stream.context().bind_to_thread()?;
        if self.pending.get() {
            self.stream.synchronize()?;
            self.pending.set(false);
        }
        Ok(())
    }
}

struct Allocation {
    owner: Rc<Owner>,
    ptr: u64,
}

impl Drop for Allocation {
    fn drop(&mut self) {
        // A view may outlive the device handle. Wait before freeing its last owner.
        if self.owner.sync().is_ok() {
            unsafe {
                let _ = result::free_sync(self.ptr);
            }
        }
    }
}

#[derive(Clone)]
pub struct CudaBuffer {
    allocation: Rc<Allocation>,
    ptr: u64,
    len: usize,
}
impl CudaBuffer {
    /// Address for device-side pointer tables on this buffer’s owning GPU.
    /// The address is valid while the allocation is alive.
    pub fn device_address(&self) -> u64 {
        self.ptr
    }
}
impl Buffer for CudaBuffer {
    fn byte_len(&self) -> usize {
        self.len
    }
    fn view(&self, offset: usize, bytes: usize) -> Result<Self> {
        ensure!(
            offset % 256 == 0 && bytes > 0 && offset <= self.len && bytes <= self.len - offset,
            "invalid CUDA buffer view"
        );
        Ok(Self {
            allocation: self.allocation.clone(),
            ptr: self.ptr + offset as u64,
            len: bytes,
        })
    }
}

struct Module {
    owner: Rc<Owner>,
    raw: sys::CUmodule,
    source: String,
}
impl Drop for Module {
    fn drop(&mut self) {
        if self.owner.sync().is_ok() {
            unsafe {
                let _ = result::module::unload(self.raw);
            }
        }
    }
}
pub struct CudaKernel {
    module: Rc<Module>,
    raw: sys::CUfunction,
    name: Rc<str>,
}

pub struct Cuda {
    blas: Option<CudaBlas>,
    blas_workspace: Option<CudaBuffer>,
    // Keep a bounded cache for the two default serving slots. Other slots
    // can reuse either entry after all bindings and launch parameters update.
    graphs: [Option<Graph>; 2],
    recording: Option<usize>,
    commands: Vec<Launch>,
    retained: Vec<Rc<Allocation>>,
    owner: Rc<Owner>,
    modules: HashMap<String, Rc<Module>>,
    name: String,
    total: u64,
    compute: (i32, i32),
    stats: DeviceStats,
    profiling: bool,
    kernels: Option<BTreeMap<String, KernelStats>>,
    samples: Vec<(Rc<str>, CudaEvent, CudaEvent)>,
    start: Option<CudaEvent>,
}

impl Cuda {
    pub fn new() -> Result<Self> {
        Self::on_device(0)
    }

    pub fn device_count() -> Result<usize> {
        ensure!(
            unsafe { sys::is_culib_present() },
            "CUDA driver unavailable"
        );
        Ok(usize::try_from(CudaContext::device_count()?)?)
    }

    pub fn on_device(ordinal: usize) -> Result<Self> {
        ensure!(
            unsafe { sys::is_culib_present() },
            "NVIDIA CUDA driver library is unavailable"
        );
        ensure!(
            unsafe { cudarc::nvrtc::sys::is_culib_present() },
            "CUDA NVRTC library is unavailable"
        );
        let context = CudaContext::new(ordinal)?;
        let compute = context.compute_capability()?;
        ensure!(
            compute.0 >= 8,
            "Rink CUDA kernels require compute capability 8.0 or newer"
        );
        let name = context.name()?;
        let (_, total) = result::mem_get_info()?;
        let stream = context.new_stream()?;
        let blas = if unsafe { cublas::sys::is_culib_present() } {
            Some(CudaBlas::new(stream.clone())?)
        } else {
            None
        };
        Ok(Self {
            blas,
            blas_workspace: None,
            graphs: [None, None],
            recording: None,
            commands: Vec::new(),
            retained: Vec::new(),
            owner: Rc::new(Owner {
                stream,
                pending: Cell::new(false),
            }),
            modules: HashMap::new(),
            name,
            total: total as u64,
            compute,
            stats: DeviceStats::default(),
            profiling: false,
            kernels: None,
            samples: Vec::new(),
            start: None,
        })
    }
    pub fn recommended_memory(&self) -> u64 {
        self.total
    }
    pub fn max_buffer_bytes(&self) -> usize {
        self.total as usize
    }
    pub fn allocated_memory(&self) -> u64 {
        // Include the driver's workspace and allocations from other processes.
        self.owner
            .stream
            .context()
            .bind_to_thread()
            .and_then(|_| result::mem_get_info())
            .map(|(free, total)| (total - free) as u64)
            .unwrap_or(self.total)
    }
    pub fn set_profiling(&mut self, enabled: bool) {
        self.profiling = enabled;
    }
    pub fn set_kernel_profiling(&mut self, enabled: bool) -> Result<()> {
        self.synchronize()?;
        self.kernels = enabled.then(BTreeMap::new);
        Ok(())
    }
    pub fn stats(&self) -> DeviceStats {
        self.stats
    }
    pub fn reset_stats(&mut self) {
        self.stats = DeviceStats {
            peak_allocated_bytes: self.allocated_memory(),
            ..Default::default()
        };
        if let Some(k) = &mut self.kernels {
            k.clear();
        }
    }
    pub fn kernel_stats(&self) -> Option<&BTreeMap<String, KernelStats>> {
        self.kernels.as_ref()
    }
    fn check_buffer(&self, b: &CudaBuffer) -> Result<()> {
        ensure!(
            Rc::ptr_eq(&self.owner, &b.allocation.owner),
            "buffer belongs to a different CUDA device"
        );
        Ok(())
    }
    fn alloc_buffer(&mut self, len: usize) -> Result<CudaBuffer> {
        ensure!(len > 0, "invalid zero-length CUDA allocation");
        self.owner.stream.context().bind_to_thread()?;
        let start = self.profiling.then(Instant::now);
        let ptr = unsafe { result::malloc_sync(len) }.map_err(|err| {
            if err.0 == sys::CUresult::CUDA_ERROR_OUT_OF_MEMORY {
                rink_core::Error::new(InsufficientMemory(format!(
                    "CUDA allocation of {len} bytes exceeds available VRAM"
                )))
            } else {
                err.into()
            }
        })?;
        self.stats.allocations += 1;
        self.stats.allocated_bytes += len as u64;
        self.stats.peak_allocated_bytes =
            self.stats.peak_allocated_bytes.max(self.allocated_memory());
        if let Some(start) = start {
            self.stats.allocation_seconds += start.elapsed().as_secs_f64();
        }
        Ok(CudaBuffer {
            ptr,
            len,
            allocation: Rc::new(Allocation {
                owner: self.owner.clone(),
                ptr,
            }),
        })
    }
    fn begin_encoding(&mut self) -> Result<Option<Instant>> {
        let cpu_start = self.profiling.then(Instant::now);
        if self.profiling && self.start.is_none() {
            self.start = Some(self.event()?);
        }
        Ok(cpu_start)
    }
    fn event(&self) -> Result<CudaEvent> {
        Ok(self
            .owner
            .stream
            .record_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT))?)
    }
    fn flush_graph(&mut self) -> Result<()> {
        let Some(slot) = self.recording else {
            return Ok(());
        };
        if self.commands.is_empty() {
            self.recording = None;
            return Ok(());
        }
        self.owner.stream.context().bind_to_thread()?;
        self.recording = None;
        let index = slot % self.graphs.len();
        let result = Graph::submit(
            &mut self.graphs[index],
            &self.commands,
            self.owner.stream.cu_stream(),
        );
        if result.is_ok() {
            self.owner.pending.set(true);
        }
        self.commands.clear();
        // The last owner waits before freeing any allocation used by a launch.
        self.retained.clear();
        result
    }
}

impl Drop for Cuda {
    fn drop(&mut self) {
        let _ = self.synchronize();
    }
}

// SAFETY: allocations and modules retain their owning stream. Their final drop
// synchronizes outstanding work before releasing raw driver resources. Dispatch
// validates device identity and copies host arguments during cuLaunchKernel.
unsafe impl Accelerator for Cuda {
    type Buffer = CudaBuffer;
    type Kernel = CudaKernel;
    fn kind(&self) -> AcceleratorKind {
        AcceleratorKind::Cuda
    }
    fn name(&self) -> &str {
        &self.name
    }
    fn has_bf16_matmul(&self) -> bool {
        self.blas.is_some()
    }
    unsafe fn bf16_matmul(
        &mut self,
        output: &CudaBuffer,
        weights: &CudaBuffer,
        input: &CudaBuffer,
        [batch, rows, cols]: [usize; 3],
    ) -> Result<()> {
        use cublas::sys::{cublasComputeType_t, cublasGemmAlgo_t, cublasOperation_t, cudaDataType};
        self.flush_graph()?;
        let cpu_start = self.begin_encoding()?;
        self.owner.stream.context().bind_to_thread()?;
        for (buffer, n, m, bytes) in [
            (output, batch, rows, 4),
            (weights, rows, cols, 2),
            (input, batch, cols, 2),
        ] {
            self.check_buffer(buffer)?;
            ensure!(
                n > 0 && m > 0 && n <= buffer.len / bytes / m,
                "GEMM exceeds CUDA buffer"
            );
        }
        let blas = self
            .blas
            .as_ref()
            .ok_or_else(|| rink_core::Error::msg("cuBLAS unavailable"))?;
        let (batch, rows, cols) = (
            i32::try_from(batch)?,
            i32::try_from(rows)?,
            i32::try_from(cols)?,
        );
        let begin = self.kernels.is_some().then(|| self.event()).transpose()?;
        // Column-major cuBLAS sees W transposed and the row-major input as K x batch.
        unsafe {
            cublas::result::gemm_ex(
                *blas.handle(),
                cublasOperation_t::CUBLAS_OP_T,
                cublasOperation_t::CUBLAS_OP_N,
                rows,
                batch,
                cols,
                (&1f32 as *const f32).cast(),
                weights.ptr as *const _,
                cudaDataType::CUDA_R_16BF,
                cols,
                input.ptr as *const _,
                cudaDataType::CUDA_R_16BF,
                cols,
                (&0f32 as *const f32).cast(),
                output.ptr as *mut _,
                cudaDataType::CUDA_R_32F,
                rows,
                cublasComputeType_t::CUBLAS_COMPUTE_32F,
                cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT,
            )?;
        }
        self.owner.pending.set(true);
        self.stats.dispatches += 1;
        if let Some(begin) = begin {
            let end = self.event()?;
            self.samples
                .push((Rc::from("cuBLAS::bf16_matmul"), begin, end));
        }
        if let Some(start) = cpu_start {
            self.stats.encoding_seconds += start.elapsed().as_secs_f64();
        }
        Ok(())
    }
    fn begin_decode(&mut self, slot: usize) -> Result<()> {
        self.flush_graph()?;
        if self.kernels.is_none() {
            self.recording = Some(slot);
        }
        Ok(())
    }
    fn allocate(&mut self, bytes: usize) -> Result<CudaBuffer> {
        self.flush_graph()?;
        let b = self.alloc_buffer(bytes)?;
        unsafe {
            result::memset_d8_async(b.ptr, 0, bytes, self.owner.stream.cu_stream())?;
        }
        self.owner.pending.set(true);
        Ok(b)
    }
    unsafe fn allocate_uninitialized(&mut self, bytes: usize) -> Result<CudaBuffer> {
        self.alloc_buffer(bytes)
    }
    fn upload(&mut self, bytes: &[u8]) -> Result<CudaBuffer> {
        let b = self.alloc_buffer(bytes.len())?;
        self.write(&b, 0, bytes)?;
        Ok(b)
    }
    fn write(&mut self, buffer: &CudaBuffer, offset: usize, data: &[u8]) -> Result<()> {
        self.check_buffer(buffer)?;
        ensure!(
            offset <= buffer.len && data.len() <= buffer.len - offset,
            "CUDA write exceeds buffer"
        );
        self.synchronize()?;
        if !data.is_empty() {
            unsafe {
                result::memcpy_htod_async(
                    buffer.ptr + offset as u64,
                    data,
                    self.owner.stream.cu_stream(),
                )?;
            }
            // A borrowed host slice may be dropped or overwritten on return.
            self.owner.stream.synchronize()?;
        }
        Ok(())
    }
    fn compile(&mut self, source: &KernelSource<'_>, entry: &str) -> Result<CudaKernel> {
        let code = source
            .cuda
            .ok_or_else(|| rink_core::Error::msg(format!("{} has no CUDA source", source.name)))?;
        ensure!(
            source.subgroup_size.is_none_or(|n| n == 32),
            "CUDA requires warp width 32"
        );
        self.owner.stream.context().bind_to_thread()?;
        let module = if let Some(m) = self.modules.get(source.name) {
            ensure!(
                m.source == code,
                "CUDA module name reused for different source"
            );
            m.clone()
        } else {
            let (major, minor) = self.compute;
            let opts = CompileOptions {
                name: Some(source.name.into()),
                // The shared scalar and vector attention tiles must use the
                // same rounding at each multiply/add, including tail lanes.
                fmad: Some(false),
                options: vec![
                    "--std=c++17".into(),
                    format!("--gpu-architecture=compute_{major}{minor}"),
                ],
                ..Default::default()
            };
            let ptx = compile_ptx_with_opts(code, opts)
                .map_err(|e| rink_core::Error::msg(format!("compiling {}: {e}", source.name)))?;
            let text = CString::new(ptx.to_src())?;
            let raw = unsafe { result::module::load_data(text.as_ptr().cast()) }?;
            let m = Rc::new(Module {
                owner: self.owner.clone(),
                raw,
                source: code.to_string(),
            });
            self.modules.insert(source.name.into(), m.clone());
            m
        };
        let raw = unsafe { result::module::get_function(module.raw, CString::new(entry)?) }?;
        Ok(CudaKernel {
            module,
            raw,
            name: Rc::from(format!("{}::{entry}", source.name)),
        })
    }
    unsafe fn dispatch(
        &mut self,
        kernel: &CudaKernel,
        args: &[Argument<'_, CudaBuffer>],
        threads: usize,
        group_size: usize,
    ) -> Result<()> {
        ensure!(
            Rc::ptr_eq(&self.owner, &kernel.module.owner),
            "kernel belongs to a different CUDA device"
        );
        ensure!(
            group_size > 0 && group_size <= 1024 && args.len() <= 32,
            "invalid CUDA launch geometry or argument count"
        );
        if threads == 0 {
            return Ok(());
        }
        let cpu_start = self.begin_encoding()?;
        if self.recording.is_some() {
            // Model kernels share fifteen optional buffer bindings and one
            // by-value Params block. Other user kernels can use any launch ABI.
            let model_args = match args {
                [buffers @ .., Argument::Bytes(bytes)]
                    if buffers.len() == 15
                        && bytes.len() == 128
                        && buffers.iter().all(|arg| !matches!(arg, Argument::Bytes(_))) =>
                {
                    Some((buffers, bytes))
                }
                _ => None,
            };
            if let Some((buffers, bytes)) = model_args {
                let blocks = threads.div_ceil(group_size).try_into()?;
                let mut addresses = [0; 15];
                for (i, arg) in buffers.iter().enumerate() {
                    if let Argument::Buffer(b) = arg {
                        self.check_buffer(b)?;
                        addresses[i] = b.ptr;
                    }
                }
                self.retained
                    .extend(buffers.iter().filter_map(|arg| match arg {
                        Argument::Buffer(b) => Some(Rc::clone(&b.allocation)),
                        _ => None,
                    }));
                self.commands.push(Launch {
                    function: kernel.raw,
                    blocks,
                    threads: group_size as u32,
                    buffers: addresses,
                    parameters: (*bytes).try_into()?,
                });
                self.stats.dispatches += 1;
                if let Some(start) = cpu_start {
                    self.stats.encoding_seconds += start.elapsed().as_secs_f64();
                }
                return Ok(());
            }
            self.flush_graph()?;
        }
        self.owner.stream.context().bind_to_thread()?;
        let begin = self.kernels.is_some().then(|| self.event()).transpose()?;
        let mut ptrs = [0u64; 32];
        let mut params = [std::ptr::null_mut::<c_void>(); 32];
        for (i, arg) in args.iter().enumerate() {
            params[i] = match arg {
                Argument::Buffer(b) => {
                    self.check_buffer(b)?;
                    ptrs[i] = b.ptr;
                    (&mut ptrs[i] as *mut u64).cast()
                }
                Argument::Skip => (&mut ptrs[i] as *mut u64).cast(),
                Argument::Bytes(bytes) => bytes.as_ptr().cast_mut().cast(),
            };
        }
        unsafe {
            result::launch_kernel(
                kernel.raw,
                (threads.div_ceil(group_size).try_into()?, 1, 1),
                (group_size as u32, 1, 1),
                0,
                self.owner.stream.cu_stream(),
                &mut params[..args.len()],
            )?;
        }
        self.owner.pending.set(true);
        if let Some(begin) = begin {
            let end = self.event()?;
            self.samples.push((kernel.name.clone(), begin, end));
        }
        self.stats.dispatches += 1;
        if let Some(start) = cpu_start {
            self.stats.encoding_seconds += start.elapsed().as_secs_f64();
        }
        Ok(())
    }
    fn synchronize(&mut self) -> Result<()> {
        self.flush_graph()?;
        let cpu_start = self.profiling.then(Instant::now);
        let end = self.start.as_ref().map(|_| self.event()).transpose()?;
        self.owner.sync()?;
        if let (Some(begin), Some(end)) = (self.start.take(), end) {
            self.stats.gpu_seconds += begin.elapsed_ms(&end)? as f64 / 1000.;
        }
        if let Some(kernels) = &mut self.kernels {
            for (name, start, end) in self.samples.drain(..) {
                let k = kernels.entry(name.to_string()).or_default();
                k.dispatches += 1;
                k.gpu_seconds += start.elapsed_ms(&end)? as f64 / 1000.;
            }
        }
        if let Some(start) = cpu_start {
            self.stats.wait_seconds += start.elapsed().as_secs_f64();
        }
        Ok(())
    }
    fn read(&mut self, buffer: &CudaBuffer) -> Result<Vec<u8>> {
        self.read_prefix(buffer, buffer.len)
    }
    fn read_prefix(&mut self, buffer: &CudaBuffer, bytes: usize) -> Result<Vec<u8>> {
        ensure!(bytes <= buffer.len, "CUDA read exceeds buffer");
        let mut out = vec![0; bytes];
        self.read_into(buffer, &mut out)?;
        Ok(out)
    }
    fn read_into(&mut self, buffer: &CudaBuffer, out: &mut [u8]) -> Result<()> {
        self.check_buffer(buffer)?;
        ensure!(out.len() <= buffer.len, "CUDA read exceeds buffer");
        self.synchronize()?;
        if !out.is_empty() {
            unsafe {
                result::memcpy_dtoh_sync(out, buffer.ptr)?;
            }
        }
        self.stats.readback_bytes += out.len() as u64;
        Ok(())
    }
}

mod capture;
pub use capture::{CapturedGraph, StreamCapture};
mod collective;
pub use collective::Collective;
