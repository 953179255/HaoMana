//! HaoMana native engine core (plan A, Rust host side).
//!
//! This crate holds the model geometry, the weights view and the forward
//! implementation. The first complete path is the CPU reference forward
//! (`cpu`): every layer of Qwen4-Exp (hyper-connections, GDN, QSA + indexer,
//! MoE, PLE n-gram embeddings, LM head) runs on the host over the mmap'd GGUF.
//! It is the numerical oracle the Level Zero kernels are checked against, and
//! it can serve the model by itself (slowly).

pub mod cpu;
pub mod cpu_gemv;
pub mod cpu_pool;
pub mod rk4v4;
#[cfg(windows)]
pub mod gpu;
pub mod weight;
pub mod vram;

pub use cpu::{Model, Session};

/// Rayon's default global pool uses all logical CPUs; on SMT machines the
/// memory-bound CPU expert path measured faster with physical-core threads
/// (5700X3D: 16 logical -> 8 threads, ~6% decode gain). Honour an explicit
/// RAYON_NUM_THREADS override.
pub fn init_default_thread_pool() {
    if std::env::var_os("RAYON_NUM_THREADS").is_some() {
        return;
    }
    let logical = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
    // Leave two logical CPUs (one physical core) for the GPU submission and
    // staging threads: the CPU expert path is DRAM-bandwidth bound and
    // contention hurts more than the extra threads help (5700X3D: 16 logical
    // -> 6 threads measured ~2% faster decode than 8 on the h01 cold-cache
    // case; 4 threads slower, 16 slower).
    let threads = if logical >= 8 {
        (logical / 2).saturating_sub(2).max(4)
    } else {
        logical
    };
    let _ = rayon::ThreadPoolBuilder::new()
        .num_threads(threads.max(1))
        .build_global();
}

use haomana_gguf::{Gguf, GgufError, MetaValue};

/// Qwen4-35B-A3B geometry, taken from GGUF metadata.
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

    // qwen4-exp specifics
    pub rms_eps: f32,
    pub n_rot: usize,
    pub hc: usize,
    pub hc_lr: usize,
    pub n_ff_shexp: usize,
    pub ssm_state: usize,
    pub ssm_k_heads: usize,
    pub ssm_v_heads: usize,
    pub ssm_d_conv: usize,
    pub ssm_conv_channels: usize,
    pub ssm_value_dim: usize,
    pub idx_heads: usize,
    pub idx_dim: usize,
    pub idx_block: usize,
    pub idx_top_k: usize,
    pub recurrent_layers: Vec<bool>,
    pub ple_layer: Option<usize>,
    pub ple_ngram: usize,
    pub ple_heads_per_ngram: usize,
    pub ple_head_dim: usize,
    pub ple_conv_kernel: usize,
    pub ple_dilation: usize,
    pub ple_eos: i32,
    pub ple_mult: Vec<u64>,
    pub ple_offsets: Vec<u64>,
    pub ple_vocab: Vec<u64>,
}

fn meta_u64_vec(g: &Gguf, key: &str) -> Result<Vec<u64>, GgufError> {
    let v = g.metadata(key).ok_or_else(|| GgufError::MissingTensor(key.to_string()))?;
    let arr = v.as_array().ok_or_else(|| GgufError::MissingTensor(key.to_string()))?;
    Ok(arr.iter().filter_map(|m| m.as_u64()).collect())
}

fn meta_bool_vec(g: &Gguf, key: &str) -> Vec<bool> {
    g.metadata(key)
        .and_then(MetaValue::as_array)
        .map(|a| a.iter().map(|m| m.as_bool().unwrap_or(false)).collect())
        .unwrap_or_default()
}

impl ModelConfig {
    /// Build the config from GGUF metadata. Unknown architecture is an error.
    pub fn from_gguf(g: &Gguf) -> Result<Self, GgufError> {
        let architecture = g.arch().unwrap_or("unknown").to_string();
        if architecture != "qwen4exp" {
            return Err(GgufError::MissingTensor(format!(
                "unsupported architecture {architecture:?} (expected qwen4exp)"
            )));
        }
        let n_layer = g.arch_u32("block_count").unwrap_or(0) as usize;
        let hidden_size = g.arch_u32("embedding_length").unwrap_or(0) as usize;
        let n_head = g.arch_u32("attention.head_count").unwrap_or(0) as usize;
        let n_head_kv = g.arch_u32("attention.head_count_kv").unwrap_or(0) as usize;
        let head_dim = g.arch_u32("attention.key_length").unwrap_or(0) as usize;
        let n_expert = g.arch_u32("expert_count").unwrap_or(0) as usize;
        let n_expert_used = g.arch_u32("expert_used_count").unwrap_or(0) as usize;
        let moe_intermediate_size = g.arch_u32("expert_feed_forward_length").unwrap_or(0) as usize;
        let n_ff_shexp = g.arch_u32("expert_shared_feed_forward_length").unwrap_or(0) as usize;
        let n_ctx_train = g.arch_u32("context_length").unwrap_or(0) as usize;
        let rope_theta = g.arch_f32("rope.freq_base").unwrap_or(0.0);
        let rms_eps = g.arch_f32("attention.layer_norm_rms_epsilon").unwrap_or(1e-6);
        let n_rot = g.arch_u32("rope.dimension_count").unwrap_or(64) as usize;
        let hc = g.arch_u32("hyper_connection.count").unwrap_or(4) as usize;
        let hc_lr = g.arch_u32("hyper_connection.low_rank").unwrap_or(256) as usize;
        let ssm_state = g.arch_u32("ssm.state_size").unwrap_or(128) as usize;
        let ssm_k_heads = g.arch_u32("ssm.group_count").unwrap_or(16) as usize;
        let ssm_v_heads = g.arch_u32("ssm.time_step_rank").unwrap_or(32) as usize;
        let ssm_d_conv = g.arch_u32("ssm.conv_kernel").unwrap_or(4) as usize;
        let ssm_value_dim = g.arch_u32("ssm.inner_size").unwrap_or(4096) as usize;
        let ssm_conv_channels =
            g.arch_u32("ssm.inner_size").unwrap_or(0) as usize + 2 * ssm_state * ssm_k_heads;
        let idx_heads = g.arch_u32("attention.indexer.head_count").unwrap_or(0) as usize;
        let idx_dim = g.arch_u32("attention.indexer.key_length").unwrap_or(0) as usize;
        let idx_top_k = g.arch_u32("attention.indexer.top_k").unwrap_or(0) as usize;
        let idx_block = {
            let r = meta_u64_vec(g, &format!("{architecture}.attention.compress_ratios"))?;
            r.into_iter().find(|&v| v > 0).unwrap_or(4) as usize
        };
        let recurrent_layers = meta_bool_vec(g, &format!("{architecture}.attention.recurrent_layers"));
        let recurrent_layers = if recurrent_layers.len() == n_layer {
            recurrent_layers
        } else {
            let interval = g.arch_u32("full_attention_interval").unwrap_or(4) as usize;
            (0..n_layer).map(|i| (i + 1) % interval != 0).collect()
        };
        let ple_layers = meta_u64_vec(g, &format!("{architecture}.ple.layers")).unwrap_or_default();
        let ple_layer = ple_layers.first().map(|&v| v as usize);
        let ple_ngram = g.arch_u32("ple.ngram_size").unwrap_or(3) as usize;
        let ple_heads_per_ngram = g.arch_u32("ple.heads_per_ngram").unwrap_or(8) as usize;
        let ple_conv_kernel = g.arch_u32("ple.conv_kernel").unwrap_or(4) as usize;
        let ple_head_dim = g.arch_u32("embedding_length_per_layer_input").unwrap_or(128) as usize;
        let ple_eos = if let Some(v) = g.arch_u32("ple.eos_token_id") {
            v as i32
        } else {
            g.metadata("tokenizer.ggml.padding_token_id")
                .and_then(MetaValue::as_i64)
                .unwrap_or(248044) as i32
        };
        let ple_mult = meta_u64_vec(g, &format!("{architecture}.ple.layer_multipliers")).unwrap_or_default();
        let ple_offsets = meta_u64_vec(g, &format!("{architecture}.ple.head_offsets")).unwrap_or_default();
        let ple_vocab = meta_u64_vec(g, &format!("{architecture}.ple.head_vocab_sizes")).unwrap_or_default();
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
            rms_eps,
            n_rot,
            hc,
            hc_lr,
            n_ff_shexp,
            ssm_state,
            ssm_k_heads,
            ssm_v_heads,
            ssm_d_conv,
            ssm_conv_channels,
            ssm_value_dim,
            idx_heads,
            idx_dim,
            idx_block,
            idx_top_k,
            recurrent_layers,
            ple_layer,
            ple_ngram,
            ple_heads_per_ngram,
            ple_head_dim,
            ple_conv_kernel,
            ple_dilation: 3,
            ple_eos,
            ple_mult,
            ple_offsets,
            ple_vocab,
        })
    }
}

/// Load a GGUF trunk and return its config.
pub fn open_model(path: &std::path::Path) -> Result<(Gguf, ModelConfig), String> {
    let g = Gguf::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    let cfg = ModelConfig::from_gguf(&g).map_err(|e| format!("config: {e}"))?;
    Ok((g, cfg))
}
