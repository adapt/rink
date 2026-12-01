pub mod chat;
pub mod config;
#[cfg(target_os = "linux")]
mod model;
#[cfg(target_os = "linux")]
pub use model::Ergo;
#[cfg(target_os = "linux")]
mod kernels;
#[cfg(target_os = "linux")]
mod weights;
