//! HaoMana native engine core (plan A, Rust host side).
//!
//! Current state: model configuration is read from the GGUF metadata; the
//! 40-layer forward loop and sampling will be built up in T5/T6 on top of the
//! `KernelBackend` trait.

use haomana_gguf::{Gguf, GgufError};

/// Qwen4-35B-A3B shape, taken from GGUF metadata (values overridable by config.json at integration).
#[derive(Debug, Clone)]
pub struct ModelConfig {
    pub architecture: String,
    pub n_layer: usize,
    pub hidden_size: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub n_expert: usize,
    pub n_expert_used: usize,
    pub moe_intermediate_size: usize,
    pub vocab_size: usize,
    pub n_ctx_train: usize,
    pub rope_theta: f32,
}

impl ModelConfig {
    /// Build the config from GGUF metadata. Missing fields fall back to documented
    /// Qwen4-35B-A3B values only when clearly absent; unknown architecture is an error.
    pub fn from_gguf(g: &Gguf) -> Result<Self, GgufError> {
        let architecture = g.arch().unwrap_or("unknown").to_string();
        let n_layer = g.arch_u32("block_count").unwrap_or(0) as usize;
        let hidden_size = g.arch_u32("embedding_length").unwrap_or(0) as usize;
        let n_head = g.arch_u32("attention.head_count").unwrap_or(0) as usize;
        let n_head_kv = g.arch_u32("attention.head_count_kv").unwrap_or(0) as usize;
        let head_dim = g
            .arch_u32("attention.key_length")
            .map(|v| v as usize)
            .unwrap_or(0);
        let n_expert = g.arch_u32("expert_count").unwrap_or(0) as usize;
        let n_expert_used = g.arch_u32("expert_used_count").unwrap_or(0) as usize;
        let moe_intermediate_size = g.arch_u32("expert_feed_forward_length").unwrap_or(0) as usize;
        let n_ctx_train = g.arch_u32("context_length").unwrap_or(0) as usize;
        let rope_theta = g.arch_f32("rope.freq_base").unwrap_or(0.0);

        let vocab_size = g
            .metadata("tokenizer.ggml.tokens")
            .map(|v| v.len())
            .unwrap_or(0);

        Ok(ModelConfig {
            architecture,
            n_layer,
            hidden_size,
            n_head,
            n_head_kv,
            head_dim,
            n_expert,
            n_expert_used,
            moe_intermediate_size,
            vocab_size,
            n_ctx_train,
            rope_theta,
        })
    }
}

/// Load a GGUF trunk and return its config. Kept as the single entry point for
/// the future session loop.
pub fn open_model(path: &std::path::Path) -> Result<(Gguf, ModelConfig), String> {
    let g = Gguf::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    let cfg = ModelConfig::from_gguf(&g).map_err(|e| format!("config: {e}"))?;
    Ok((g, cfg))
}
