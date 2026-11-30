//! CUDA device, stream, and module management. Models own the kernel sources.
#[cfg(target_os = "linux")]
mod device;
#[cfg(target_os = "linux")]
mod graph;
#[cfg(target_os = "linux")]
pub use device::*;
