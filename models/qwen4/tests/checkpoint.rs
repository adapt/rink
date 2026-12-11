#![cfg(target_os = "macos")]

use anyhow::Result;
use rink_core::{AutoregressiveModel, MultiSequenceModel, greedy};
use rink_metal::Metal;
use rink_qwen4::Qwen4;
use std::path::{Path, PathBuf};

#[test]
#[ignore = "requires the official 35B checkpoint and a Metal GPU"]
fn official_checkpoint_matches_independent_three_token_reference() -> Result<()> {
    let path = std::env::var_os("QWEN4_CHECKPOINT")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../checkpoints/Qwen4-35B-A3B-original")
        });
    let mut model = Qwen4::load(Metal::new()?, &path, 128, 32)?;
    model.reserve_slot(0, 128)?;
    let ids = [8678, 198, 24342];
    let logits = model.prefill(&ids)?;
    // Independent NumPy FP32 forward pass after groupwise affine Q4 packing
    // of the original c93e56b checkpoint. These are unnormalized logits.
    assert_eq!(greedy(&logits)?, 3296);
    for (id, expected) in [
        (3296, 12.315838),
        (220, 6.0500464),
        (15380, 6.0494795),
        (271, 5.8591847),
    ] {
        assert!(
            (logits[id] - expected).abs() < 0.05,
            "token {id}: {} vs {expected}",
            logits[id]
        );
    }
    model.reset()?;
    model.prefill_prefix(&ids[..2])?;
    assert_eq!(model.step_greedy(ids[2])?, 3296);
    Ok(())
}
