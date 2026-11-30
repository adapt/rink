#![cfg(target_os = "linux")]
use rink_cuda::Cuda as Device;
#[path = "../../rink-core/tests/support/device.rs"]
mod contract;
