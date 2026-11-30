//! Ordered CUDA graphs for repeated decoder launches. The graph stores a copy
//! of each launch ABI. A replay updates every changed argument and grid first.
use cudarc::driver::sys;
use rink_core::Result;
use std::{ffi::c_void, ptr};

#[derive(Clone, PartialEq, Eq)]
pub(super) struct Launch {
    pub function: sys::CUfunction,
    pub blocks: u32,
    pub threads: u32,
    pub buffers: [u64; 15],
    pub parameters: [u8; 128],
}

impl Launch {
    fn with_params<T>(&self, f: impl FnOnce(&sys::CUDA_KERNEL_NODE_PARAMS) -> T) -> T {
        let mut args = [ptr::null_mut::<c_void>(); 16];
        for (arg, address) in args.iter_mut().zip(&self.buffers) {
            *arg = ptr::from_ref(address).cast_mut().cast();
        }
        args[15] = self.parameters.as_ptr().cast_mut().cast();
        f(&sys::CUDA_KERNEL_NODE_PARAMS {
            func: self.function,
            gridDimX: self.blocks,
            gridDimY: 1,
            gridDimZ: 1,
            blockDimX: self.threads,
            blockDimY: 1,
            blockDimZ: 1,
            sharedMemBytes: 0,
            kernelParams: args.as_mut_ptr(),
            extra: ptr::null_mut(),
            kern: ptr::null_mut(),
            ctx: ptr::null_mut(),
        })
    }
}

// The device owns all modules and binds its CUDA context before using or
// destroying these handles. CUDA copies kernel parameter bytes into the node.
pub(super) struct Graph {
    raw: sys::CUgraph,
    exec: sys::CUgraphExec,
    nodes: Vec<sys::CUgraphNode>,
    previous: Vec<Launch>,
}

impl Graph {
    fn new(launches: &[Launch]) -> Result<Self> {
        let mut raw = ptr::null_mut();
        unsafe {
            sys::cuGraphCreate(&mut raw, 0).result()?;
        }
        let mut graph = Self {
            raw,
            exec: ptr::null_mut(),
            nodes: Vec::with_capacity(launches.len()),
            previous: launches.to_vec(),
        };
        for launch in launches {
            let mut node = ptr::null_mut();
            let dependency = graph.nodes.last();
            launch.with_params(|params| unsafe {
                sys::cuGraphAddKernelNode_v2(
                    &mut node,
                    raw,
                    dependency.map_or(ptr::null(), ptr::from_ref),
                    usize::from(dependency.is_some()),
                    params,
                )
                .result()
            })?;
            graph.nodes.push(node);
        }
        unsafe {
            sys::cuGraphInstantiateWithFlags(&mut graph.exec, raw, 0).result()?;
        }
        Ok(graph)
    }

    pub(super) fn submit(
        cache: &mut Option<Self>,
        launches: &[Launch],
        stream: sys::CUstream,
    ) -> Result<()> {
        let mut graph = match cache.take() {
            Some(g)
                if g.previous.len() == launches.len()
                    && g.previous
                        .iter()
                        .zip(launches)
                        .all(|(a, b)| a.function == b.function) =>
            {
                g
            }
            _ => Self::new(launches)?,
        };
        for ((old, new), node) in graph.previous.iter_mut().zip(launches).zip(&graph.nodes) {
            if old != new {
                new.with_params(|params| unsafe {
                    sys::cuGraphExecKernelNodeSetParams_v2(graph.exec, *node, params).result()
                })?;
                old.clone_from(new);
            }
        }
        unsafe {
            sys::cuGraphLaunch(graph.exec, stream).result()?;
        }
        *cache = Some(graph);
        Ok(())
    }
}

impl Drop for Graph {
    fn drop(&mut self) {
        unsafe {
            if !self.exec.is_null() {
                sys::cuGraphExecDestroy(self.exec);
            }
            sys::cuGraphDestroy(self.raw);
        }
    }
}
