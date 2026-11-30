//! Prepare the model-owned CUDA source at build time. Device compilation is done
//! once per library and GPU architecture by the CUDA backend.
use std::{env, process::Command};

fn main() {
    if env::var("CARGO_CFG_TARGET_OS").unwrap() != "linux" {
        return;
    }
    for path in ["src", "../cuda/prepare.py", "../cuda/primitives.cuh"] {
        println!("cargo:rerun-if-changed={path}");
    }
    let model = env::var("CARGO_PKG_NAME").unwrap();
    let status = Command::new("python3")
        .args(["../cuda/prepare.py", model.strip_prefix("rink-").unwrap()])
        .arg(env::var_os("OUT_DIR").unwrap())
        .status()
        .expect("python3 is required to prepare CUDA source");
    assert!(status.success(), "preparing CUDA kernels failed");
}
