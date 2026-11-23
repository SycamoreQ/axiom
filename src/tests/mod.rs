//! Shared test utilities.

#[cfg(test)]
pub mod integration_test;

use crate::core::backend::Backend;
use crate::core::device::Device;
use crate::core::shape::Shape;
use crate::core::tensor::TensorOps;
use crate::model::model::LlamaModel;
use crate::weights::loader::{BlockLayer, LlamaTensor};

/// Initial state for [`xorshift_f32`] streams.
pub fn xorshift_f32_state(seed: u64) -> u64 {
    seed | 1
}

/// Deterministic xorshift64 -> f32 in [-1, 1). Uses the TOP 24 bits of the
/// 64-bit state — a naive `(x >> k) as f32 / 2^n` on low bits produces
/// values up to 2^32 and silently poisons every downstream test.
pub fn xorshift_f32(state: &mut u64) -> f32 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    ((x >> 40) as f32) / ((1u64 << 24) as f32) * 2.0 - 1.0
}

/// Fill every weight of a freshly-constructed LlamaModel with deterministic
/// pseudo-random values (seeded, so tests are reproducible).
///
/// A fresh LlamaModel::new zero-initializes all weights, which makes every
/// logits-based test vacuous (all logits are identically 0 — greedy always
/// picks the same token and any two "different" models agree). Tests that
/// verify forward-pass math MUST randomize first.
pub fn randomize_weights<B: Backend>(
    model: &mut LlamaModel<B>,
    seed: u64,
    device: &Device,
    vocab: usize,
) {
    let cfg = model.config().clone();
    let head_dim = cfg.hidden_size / cfg.num_attention_heads;
    let kv_dim = cfg.num_key_value_heads * head_dim;
    let (h, inter) = (cfg.hidden_size, cfg.intermediate_size);
    let mut s = seed | 1;

    let randn = |n: usize, scale: f32, s: &mut u64| -> Vec<f32> {
        (0..n).map(|_| xorshift_f32(s) * scale).collect()
    };
    let norm = |n: usize, s: &mut u64| -> Vec<f32> {
        (0..n).map(|_| 1.0 + 0.05 * xorshift_f32(s)).collect()
    };

    let mut set = |kind: LlamaTensor, data: Vec<f32>, shape: &[usize]| {
        let t = B::Tensor::from_slice(&data, &Shape::new(shape), device).unwrap();
        model.set_tensor(&kind, t).unwrap();
    };

    set(
        LlamaTensor::TokenEmbd,
        randn(vocab * h, 0.1, &mut s),
        &[vocab, h],
    );
    set(
        LlamaTensor::Output,
        randn(vocab * h, 0.1, &mut s),
        &[vocab, h],
    );
    set(LlamaTensor::OutputNorm, norm(h, &mut s), &[h]);
    for i in 0..cfg.num_hidden_layers {
        set(
            LlamaTensor::Block(i, BlockLayer::AttnNorm),
            norm(h, &mut s),
            &[h],
        );
        set(
            LlamaTensor::Block(i, BlockLayer::AttnQ),
            randn(h * h, 0.1, &mut s),
            &[h, h],
        );
        set(
            LlamaTensor::Block(i, BlockLayer::AttnK),
            randn(kv_dim * h, 0.1, &mut s),
            &[kv_dim, h],
        );
        set(
            LlamaTensor::Block(i, BlockLayer::AttnV),
            randn(kv_dim * h, 0.1, &mut s),
            &[kv_dim, h],
        );
        set(
            LlamaTensor::Block(i, BlockLayer::AttnOutput),
            randn(h * h, 0.1, &mut s),
            &[h, h],
        );
        set(
            LlamaTensor::Block(i, BlockLayer::FfnNorm),
            norm(h, &mut s),
            &[h],
        );
        set(
            LlamaTensor::Block(i, BlockLayer::FfnGate),
            randn(inter * h, 0.1, &mut s),
            &[inter, h],
        );
        set(
            LlamaTensor::Block(i, BlockLayer::FfnUp),
            randn(inter * h, 0.1, &mut s),
            &[inter, h],
        );
        set(
            LlamaTensor::Block(i, BlockLayer::FfnDown),
            randn(h * inter, 0.1, &mut s),
            &[h, inter],
        );
    }
}
