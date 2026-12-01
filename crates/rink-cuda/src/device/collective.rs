//! Single-process NCCL groups. The rank order is CUDA_VISIBLE_DEVICES order.
use super::{Cuda, CudaBuffer, Owner};
use cudarc::nccl::sys as nccl;
use rink_core::{Result, ensure};
use std::{ptr, rc::Rc};

pub struct Collective {
    comms: Vec<nccl::ncclComm_t>,
    owners: Vec<Rc<Owner>>,
    failed: bool,
    library: Option<nccl::Lib>,
}

fn check(code: nccl::ncclResult_t) -> Result<()> {
    ensure!(
        code == nccl::ncclResult_t::ncclSuccess,
        "NCCL returned {code:?}"
    );
    Ok(())
}

impl Cuda {
    /// Enable direct loads and system-scope signaling on a native peer link.
    pub fn enable_atomic_peer(&self, peer: &Cuda) -> Result<bool> {
        use cudarc::driver::sys;
        let local = self.owner.stream.context();
        let remote = peer.owner.stream.context();
        let mut supported = 0;
        unsafe {
            sys::cuDeviceGetP2PAttribute(
                &mut supported,
                sys::CUdevice_P2PAttribute::CU_DEVICE_P2P_ATTRIBUTE_NATIVE_ATOMIC_SUPPORTED,
                local.cu_device(),
                remote.cu_device(),
            )
            .result()?;
        }
        if supported == 0
            || local.attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)?
                < 32
        {
            return Ok(false);
        }
        local.bind_to_thread()?;
        let result = unsafe { sys::cuCtxEnablePeerAccess(remote.cu_ctx(), 0) };
        if result != sys::CUresult::CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED {
            result.result()?;
        }
        Ok(true)
    }
}

impl Collective {
    pub fn new(devices: &[Cuda]) -> Result<Self> {
        ensure!(!devices.is_empty(), "empty CUDA group");
        let owners = devices.iter().map(|d| d.owner.clone()).collect();
        let mut group = Self {
            comms: Vec::new(),
            owners,
            failed: false,
            library: None,
        };
        if devices.len() > 1 {
            let lib = unsafe { nccl::Lib::new("libnccl.so.2") }
                .map_err(|e| rink_core::Error::msg(format!("loading NCCL 2: {e}")))?;
            let lib = group.library.insert(lib);
            let ids: Vec<_> = devices
                .iter()
                .map(|d| d.owner.stream.context().ordinal() as i32)
                .collect();
            group.comms.resize(ids.len(), ptr::null_mut());
            check(unsafe {
                (lib.ncclCommInitAll)(group.comms.as_mut_ptr(), ids.len() as i32, ids.as_ptr())
            })?;
        }
        Ok(group)
    }

    /// Sum the first count FP32 elements in place on every rank's ordered stream.
    ///
    /// # Safety
    /// The caller must initialize these elements on each rank before submission.
    pub unsafe fn sum_f32(&mut self, buffers: &[&CudaBuffer], count: usize) -> Result<()> {
        ensure!(
            !self.failed && buffers.len() == self.owners.len(),
            "invalid NCCL group"
        );
        for (owner, buffer) in self.owners.iter().zip(buffers) {
            ensure!(
                Rc::ptr_eq(owner, &buffer.allocation.owner) && count <= buffer.len / 4,
                "incorrect buffer for NCCL rank"
            );
        }
        let Some(lib) = &self.library else {
            return Ok(());
        };
        check(unsafe { (lib.ncclGroupStart)() })?;
        let submitted = (|| {
            for ((owner, &comm), buffer) in self.owners.iter().zip(&self.comms).zip(buffers) {
                owner.stream.context().bind_to_thread()?;
                let data = buffer.ptr as *mut _;
                check(unsafe {
                    (lib.ncclAllReduce)(
                        data,
                        data,
                        count,
                        nccl::ncclDataType_t::ncclFloat32,
                        nccl::ncclRedOp_t::ncclSum,
                        comm,
                        owner.stream.cu_stream().cast(),
                    )
                })?;
                owner.pending.set(true);
            }
            Ok(())
        })();
        let ended = check(unsafe { (lib.ncclGroupEnd)() });
        self.failed = submitted.is_err() || ended.is_err();
        submitted.and(ended)
    }
}

impl Drop for Collective {
    fn drop(&mut self) {
        let Some(lib) = &self.library else {
            return;
        };
        for &comm in &self.comms {
            if !comm.is_null() {
                unsafe {
                    (lib.ncclCommAbort)(comm);
                }
            }
        }
    }
}
