//! Native Metal inference for Qwen4-35B-A3B.
pub mod chat;
pub mod image;
#[cfg(target_os = "macos")]
mod kernels;
#[cfg(target_os = "macos")]
mod pack;
#[cfg(target_os = "macos")]
pub use pack::prepare;
#[cfg(target_os = "macos")]
mod model;
#[cfg(target_os = "macos")]
mod vision;
#[cfg(target_os = "macos")]
mod weights;
use anyhow::{Context, Result, ensure};
#[cfg(target_os = "macos")]
pub use model::Qwen4;
use serde_json::{Value, json};
use std::path::Path;

pub const VOCAB: usize = 248320;
pub const MAX_CONTEXT: usize = 1048576;
pub const DEFAULT_PREFILL_BATCH: usize = 512;
pub const EOS: u32 = 248044;
pub const END_MESSAGE: u32 = 248046;

// The Metal SIMD kernels specialize to the released checkpoint's geometry.
pub fn validate(directory: &Path) -> Result<()> {
    let c: Value = serde_json::from_slice(&std::fs::read(directory.join("config.json"))?)?;
    ensure!(c["model_type"] == "qwen4_moe", "expected qwen4_moe");
    ensure!(
        c.get("quantization").is_none() && c.get("quantization_config").is_none(),
        "use the original Qwen/Qwen4-35B-A3B BF16 checkpoint"
    );
    let t = &c["text_config"];
    for (field, expected) in [
        ("hidden_size", 2048),
        ("num_hidden_layers", 40),
        ("num_attention_heads", 16),
        ("num_key_value_heads", 2),
        ("head_dim", 256),
        ("linear_num_key_heads", 16),
        ("linear_num_value_heads", 32),
        ("linear_key_head_dim", 128),
        ("linear_value_head_dim", 128),
        ("linear_conv_kernel_dim", 4),
        ("num_experts", 256),
        ("num_experts_per_tok", 8),
        ("moe_intermediate_size", 512),
        ("shared_expert_intermediate_size", 512),
        ("hc_count", 4),
        ("hc_lowrank", 256),
        ("heads_per_ngram", 8),
        ("ngram_size", 3),
        ("ple_embed_dim", 2048),
        ("ple_conv_kernel_size", 4),
        ("split_ngram_parts", 128),
        ("indexer_head_dim", 128),
        ("indexer_n_heads", 4),
        ("indexer_kv_heads", 1),
        ("indexer_compress_ratio", 4),
        ("indexer_budget", 2048),
        ("vocab_size", VOCAB),
        ("max_position_embeddings", MAX_CONTEXT),
        ("eos_token_id", EOS as usize),
    ] {
        ensure!(
            t[field].as_u64() == Some(expected as u64),
            "unsupported Qwen4 {field}, expected {expected}"
        );
    }
    let layers = t["layer_types"]
        .as_array()
        .context("missing Qwen4 layer_types")?;
    ensure!(
        layers.len() == 40
            && layers.iter().enumerate().all(|(i, ty)| *ty
                == if i % 4 == 3 {
                    "full_attention"
                } else {
                    "linear_attention"
                }),
        "unsupported Qwen4 attention schedule"
    );
    ensure!(
        t["rope_parameters"]["rope_type"] == "default"
            && t["rope_parameters"]["mrope_interleaved"] == true
            && t["rope_parameters"]["mrope_section"] == json!([11, 11, 10])
            && t["ple_layer_ids"] == json!([2])
            && t["output_gate_type"] == "sigmoid"
            && t["hidden_act"] == "silu"
            && t["rms_norm_eps"].as_f64() == Some(1e-6)
            && t["rope_parameters"]["rope_theta"].as_f64() == Some(1e7)
            && t["rope_parameters"]["partial_rotary_factor"].as_f64() == Some(0.25)
            && t.get("norm_topk_prob").is_none_or(|v| v == true)
            && t["attention_bias"] == false
            && t["tie_word_embeddings"] == false,
        "unsupported Qwen4 decoder configuration"
    );
    let v = &c["vision_config"];
    for (key, value) in [
        ("depth", 27),
        ("hidden_size", 1152),
        ("num_heads", 16),
        ("intermediate_size", 4304),
        ("out_hidden_size", 2048),
        ("num_position_embeddings", 2304),
        ("patch_size", 16),
        ("temporal_patch_size", 2),
        ("spatial_merge_size", 2),
        ("in_channels", 3),
    ] {
        ensure!(
            v[key].as_u64() == Some(value),
            "unsupported Qwen4 vision {key}"
        );
    }
    ensure!(
        v["hidden_act"] == "gelu_pytorch_tanh"
            && v["deepstack_visual_indexes"] == json!([])
            && c["image_token_id"] == image::PATCH_TOKEN
            && c["vision_start_token_id"] == image::VISION_START
            && c["vision_end_token_id"] == image::VISION_END,
        "unsupported Qwen4 vision configuration"
    );
    Ok(())
}
