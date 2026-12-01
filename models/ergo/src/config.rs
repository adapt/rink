use anyhow::{Result, ensure};
use serde::Deserialize;
use std::path::Path;

#[derive(Clone, Deserialize)]
pub struct Config {
    pub model_type: String,
    pub hidden_size: usize,
    pub vocab_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    pub num_dense_blocks: usize,
    pub first_dense_intermediate_size: usize,
    pub shared_intermediate_size: usize,
    pub moe_intermediate_size: usize,
    pub global_attention_every_n_layers: usize,
    pub local_attention_window: usize,
    pub max_position_embeddings: usize,
    pub global_attention_scale: Option<f32>,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    pub moe_routed_scaling_factor: f32,
    quantization_config: Quantization,
    moe_expert_output_rms_norm: bool,
    moe_routing_method: String,
    moe_latent_size: usize,
    tie_word_embeddings: bool,
}
#[derive(Clone, Deserialize)]
struct Quantization {
    quant_method: String,
}

impl Config {
    pub fn load(directory: &Path) -> Result<Self> {
        let c: Self = serde_json::from_slice(&std::fs::read(directory.join("config.json"))?)?;
        ensure!(
            c.model_type == "ergo"
                && c.quantization_config.quant_method == "mxfp4"
                && c.moe_expert_output_rms_norm
                && c.moe_routing_method == "sigmoid_topk"
                && c.moe_latent_size == 0
                && !c.tie_word_embeddings,
            "expected an Ergo MXFP4 checkpoint"
        );
        ensure!(
            (1..=1024).contains(&c.num_hidden_layers)
                && c.num_dense_blocks < c.num_hidden_layers
                && c.global_attention_every_n_layers > 0
                && c.max_position_embeddings <= i32::MAX as usize - 1024
                && c.local_attention_window > 0
                && c.local_attention_window <= c.max_position_embeddings
                && c.rms_norm_eps.is_finite()
                && c.rms_norm_eps > 0.0
                && c.rope_theta.is_finite()
                && c.rope_theta > 0.0
                && c.global_attention_scale
                    .is_none_or(|s| s.is_finite() && s > 0.)
                && c.moe_routed_scaling_factor.is_finite(),
            "invalid Ergo layer configuration"
        );
        ensure!(
            c.head_dim == 128
                && c.num_key_value_heads > 0
                && (1..=1024).contains(&c.num_attention_heads)
                && c.num_attention_heads % c.num_key_value_heads == 0
                && (128..=65536).contains(&c.hidden_size)
                && c.hidden_size % 128 == 0
                && (1..=65536).contains(&c.moe_intermediate_size)
                && c.moe_intermediate_size % 32 == 0
                && (1..=131072).contains(&c.first_dense_intermediate_size)
                && (1..=131072).contains(&c.shared_intermediate_size)
                && (1..=i32::MAX as usize).contains(&c.vocab_size)
                && (1..=256).contains(&c.num_experts)
                && (1..=8).contains(&c.num_experts_per_tok)
                && c.num_experts_per_tok <= c.num_experts,
            "unsupported Ergo dimensions"
        );
        Ok(c)
    }
    pub fn validate_parallelism(&self, ranks: usize) -> Result<()> {
        ensure!(
            ranks > 0
                && [
                    self.num_key_value_heads,
                    self.num_experts,
                    self.shared_intermediate_size,
                    self.first_dense_intermediate_size,
                    self.vocab_size
                ]
                .into_iter()
                .all(|n| n % ranks == 0),
            "Ergo KV heads, experts, dense widths and vocabulary must divide evenly across {ranks} CUDA devices"
        );
        Ok(())
    }
    pub fn global(&self, layer: usize) -> bool {
        (layer + 1) % self.global_attention_every_n_layers == 0
    }
}
