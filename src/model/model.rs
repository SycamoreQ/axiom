use crate::core::backend::Backend;
#[cfg(feature = "metal")]
use crate::core::backend::MetalTensor;
use crate::core::device::Device;
use crate::core::dtype::DType;
use crate::core::error::CoreError;
use crate::core::error::Result;
use crate::core::shape::Shape;
use crate::core::tensor::TensorOps;
use crate::model::block::Block;
use crate::model::block::FeedForwardLayer;
use crate::model::config::ModelConfig;
use crate::model::embedding::Embedding;
use crate::model::linear::Linear;
use crate::model::norm::RmsNorm;
use std::time::Instant;

pub struct LlamaModel<B: Backend> {
    pub embedding: Embedding<B>,
    pub blocks: Vec<Block<B>>,
    norm: RmsNorm<B>,
    pub lm_head: Linear<B>,
    config: ModelConfig,
    pub metal_lm_head_weight: Option<B::Tensor>,
}

#[derive(Debug)]
pub enum ForwardResult<T> {
    Logits(T),
    Token(u32),
}

impl<B: Backend> LlamaModel<B> {
    pub fn new(config: &ModelConfig, device: &Device) -> Result<Self> {
        let embedding = Embedding::new(B::Tensor::zeros(
            &Shape::new(&[config.vocab_size, config.hidden_size]),
            DType::F32,
            device,
        )?);

        let blocks: Vec<Block<B>> = (0..config.num_hidden_layers)
            .map(|layer_idx| Block::new(config, layer_idx, device))
            .collect::<Result<Vec<_>>>()?;

        let norm = RmsNorm::new(
            B::Tensor::ones(&Shape::new(&[config.hidden_size]), DType::F32, device)?,
            config.rms_norm_eps as f32,
        );

        let lm_head = Linear::new(
            B::Tensor::zeros(
                &Shape::new(&[config.vocab_size, config.hidden_size]),
                DType::F32,
                device,
            )?,
            None,
        );

        Ok(Self {
            embedding,
            blocks,
            norm,
            lm_head,
            config: config.clone(),
            metal_lm_head_weight: Option::None,
        })
    }

    pub fn prepare_metal(&mut self) -> Result<()> {
        for block in self.blocks.iter_mut() {
            block.prepare_metal()?;
        }
        let lm_trans = if self.lm_head.weight().dtype().is_quantized() {
            self.lm_head.weight().clone()
        } else {
            self.lm_head.weight().transpose(0, 1)?.contiguous()?
        };
        let dev = self.lm_head.weight().device();
        let dummy = B::Tensor::zeros(&Shape::new(&[1, 1]), DType::F32, &dev)?;
        self.lm_head = Linear::new(dummy, None);
        self.metal_lm_head_weight = Some(lm_trans);
        Ok(())
    }

    pub fn config(&self) -> &ModelConfig {
        &self.config
    }

    fn causal_mask(&self, seq_len: usize, offset: usize, device: &Device) -> Result<B::Tensor> {
        let total_kv_len = offset + seq_len;
        if seq_len == 1 && total_kv_len == 1 {
            return B::Tensor::from_slice(&[0.0f32], &Shape::new(&[1, 1, 1, 1]), device);
        }
        let mut mask = vec![0.0f32; seq_len * total_kv_len];
        for i in 0..seq_len {
            for j in 0..total_kv_len {
                if j > offset + i {
                    mask[i * total_kv_len + j] = f32::NEG_INFINITY;
                }
            }
        }
        B::Tensor::from_slice(&mask, &Shape::new(&[1, 1, seq_len, total_kv_len]), device)
    }

    pub fn forward(
        &mut self,
        token_ids: &[u32],
        mut kv_cache: Option<&mut Vec<(B::Tensor, B::Tensor)>>,
        offset: usize,
        max_seq_len: usize,
    ) -> Result<B::Tensor> {
        let _span =
            tracing::info_span!("model_forward", seq_len = token_ids.len(), offset = offset)
                .entered();
        // Route Metal workloads through the Metal path for both prefill and decode.
        if self.embedding.weight().device().is_metal() {
            #[cfg(feature = "metal")]
            return self.forward_metal(token_ids, kv_cache, offset, max_seq_len);
            #[cfg(not(feature = "metal"))]
            return Err(CoreError::Internal("Metal feature not enabled".into()));
        }

        let seq_len = token_ids.len();
        let x = self.embedding.forward(token_ids)?;
        let mut x = x.unsqueeze(0)?;
        let device = x.device().clone();
        let mask = self.causal_mask(seq_len, offset, &device)?;
        let hidden_size = self.config.hidden_size;
        let vocab_size = self.config.vocab_size;

        for (i, block) in self.blocks.iter_mut().enumerate() {
            let cache = kv_cache
                .as_deref()
                .and_then(|v| v.get(i).map(|(k, v)| (k, v)));
            let mask_ref = if token_ids.len() > 1 {
                Some(&mask)
            } else {
                None
            };
            let (block_out, new_k, new_v) = block.forward(&x, mask_ref, cache, offset)?;
            x = block_out;
            if let Some(ref mut cache) = kv_cache {
                if i < cache.len() {
                    cache[i] = (new_k, new_v);
                } else {
                    cache.push((new_k, new_v));
                }
            }
        }

        let x_pre_norm = x.to_vec_f32()?;
        let w_norm = self.norm.weight().to_vec_f32()?;
        let eps = self.norm.eps();

        let mut normed = vec![0.0f32; x_pre_norm.len()];
        for i in 0..x_pre_norm.len() {
            let row_start = (i / hidden_size) * hidden_size;
            let row = &x_pre_norm[row_start..row_start + hidden_size];
            let ms = row.iter().map(|v| v * v).sum::<f32>() / hidden_size as f32;
            let rms = (ms + eps).sqrt();
            normed[i] = x_pre_norm[i] * w_norm[i % hidden_size] / rms;
        }

        let w_lm_head = self.lm_head.weight().to_vec_f32()?;
        let mut logits_cpu = vec![0.0f32; seq_len * vocab_size];
        for pos in 0..seq_len {
            let hidden_start = pos * hidden_size;
            let hidden_row = &normed[hidden_start..hidden_start + hidden_size];
            let offset_logits = pos * vocab_size;
            for v in 0..vocab_size {
                let mut sum = 0.0;
                for d in 0..hidden_size {
                    sum += hidden_row[d] * w_lm_head[v * hidden_size + d];
                }
                logits_cpu[offset_logits + v] = sum;
            }
        }

        let logits_shape = Shape::new(&[1, seq_len, vocab_size]);
        let logits = B::Tensor::from_slice(&logits_cpu, &logits_shape, &device)?;

        Ok(logits)
    }

    #[cfg(feature = "metal")]
    fn forward_metal(
        &mut self,
        token_ids: &[u32],
        kv_cache: Option<&mut Vec<(B::Tensor, B::Tensor)>>,
        offset: usize,
        max_seq_len: usize,
    ) -> Result<B::Tensor> {
        match self.forward_metal_internal(token_ids, kv_cache, offset, max_seq_len, None)? {
            ForwardResult::Logits(t) => Ok(t),
            _ => unreachable!(),
        }
    }

    #[cfg(feature = "metal")]
    fn forward_metal_internal(
        &mut self,
        token_ids: &[u32],
        mut kv_cache: Option<&mut Vec<(B::Tensor, B::Tensor)>>,
        offset: usize,
        max_seq_len: usize,
        sample_params: Option<(&[u32], f32, &[u32])>,
    ) -> Result<ForwardResult<B::Tensor>> {
        use std::eprintln;

        use crate::core::tensor::TensorOps;
        use crate::metal::runner::MetalRunner;
        use crate::metal::state::global_metal_state;

        let seq_len = token_ids.len();

        let hidden = self.config.hidden_size;
        let n_heads = self.config.num_attention_heads;
        let n_kv_heads = self.config.num_key_value_heads;
        let head_dim = self.config.head_dim();
        let theta = self.config.rope_theta as f32;
        let eps = self.config.rms_norm_eps as f32;

        let state = global_metal_state()
            .ok_or_else(|| CoreError::Internal("Metal state not initialized".into()))?;
        let alloc = &state.alloc;
        // Safe iff nothing pool-backed survives past this function returning.
        // That's true here as long as the two things that DO outlive this
        // call -- the KV cache persist buffers and the returned logits --
        // keep going through zeros() (dedicated MTLBuffer) rather than
        // uninit_pooled(). Every zeros_pooled() tensor below is created and
        // fully consumed within this one call.
        alloc.reset();
        let _t_encode_start = Instant::now();
        let mut runner = MetalRunner::new(&state, alloc)?;

        let x_emb = self.embedding.forward(token_ids)?;
        let mut x = x_emb.unsqueeze(0)?; // [1, seq_len, hidden]

        let mut residual: Option<B::Tensor> = None;

        for (i, block) in self.blocks.iter_mut().enumerate() {
            let norm_out = B::Tensor::uninit_pooled(&x.shape(), x.dtype(), x.device())?;
            if let Some(ref res) = residual {
                runner.add_rms_norm(
                    x.as_metal()
                        .ok_or_else(|| CoreError::Internal("x not Metal".into()))?,
                    res.as_metal()
                        .ok_or_else(|| CoreError::Internal("res not Metal".into()))?,
                    block
                        .attn_norm
                        .weight()
                        .as_metal()
                        .ok_or_else(|| CoreError::Internal("attn_norm not Metal".into()))?,
                    norm_out
                        .as_metal()
                        .ok_or_else(|| CoreError::Internal("norm_out not Metal".into()))?,
                    eps,
                )?;
            } else {
                runner.rms_norm(
                    x.as_metal()
                        .ok_or_else(|| CoreError::Internal("x not Metal".into()))?,
                    block
                        .attn_norm
                        .weight()
                        .as_metal()
                        .ok_or_else(|| CoreError::Internal("attn_norm not Metal".into()))?,
                    norm_out
                        .as_metal()
                        .ok_or_else(|| CoreError::Internal("norm_out not Metal".into()))?,
                    eps,
                )?;
            }

            let norm_2d = norm_out.reshape(&Shape::new(&[seq_len, hidden]))?;

            let q_weight = block.attn.metal_q_weight.as_ref().ok_or_else(|| {
                CoreError::Internal(
                    "metal weights not prepared — call model.prepare_metal()".into(),
                )
            })?;
            let k_weight = block.attn.metal_k_weight.as_ref().ok_or_else(|| {
                CoreError::Internal(
                    "metal weights not prepared — call model.prepare_metal()".into(),
                )
            })?;
            let v_weight = block.attn.metal_v_weight.as_ref().ok_or_else(|| {
                CoreError::Internal(
                    "metal weights not prepared — call model.prepare_metal()".into(),
                )
            })?;

            let q_2d = B::Tensor::uninit_pooled(
                &Shape::new(&[seq_len, n_heads * head_dim]),
                x.dtype(),
                x.device(),
            )?;
            runner.broadcast_matmul(
                norm_2d
                    .as_metal()
                    .ok_or_else(|| CoreError::Internal("norm_2d not Metal".into()))?,
                q_weight
                    .as_metal()
                    .ok_or_else(|| CoreError::Internal("q_weight not Metal".into()))?,
                q_2d.as_metal()
                    .ok_or_else(|| CoreError::Internal("q_2d not Metal".into()))?,
            )?;
            if let Some(ref q_bias) = block.attn.metal_q_bias {
                if seq_len == 1 {
                    runner.add(
                        q_2d.as_metal()
                            .ok_or_else(|| CoreError::Internal("q_2d not Metal".into()))?,
                        q_bias
                            .as_metal()
                            .ok_or_else(|| CoreError::Internal("q_bias not Metal".into()))?,
                        q_2d.as_metal()
                            .ok_or_else(|| CoreError::Internal("q_2d not Metal".into()))?,
                    )?;
                } else {
                    for s in 0..seq_len {
                        let row = q_2d.narrow(0, s, 1)?;
                        runner.add(
                            row.as_metal()
                                .ok_or_else(|| CoreError::Internal("row not Metal".into()))?,
                            q_bias
                                .as_metal()
                                .ok_or_else(|| CoreError::Internal("q_bias not Metal".into()))?,
                            row.as_metal()
                                .ok_or_else(|| CoreError::Internal("row not Metal".into()))?,
                        )?;
                    }
                }
            }

            let k_2d = B::Tensor::uninit_pooled(
                &Shape::new(&[seq_len, n_kv_heads * head_dim]),
                x.dtype(),
                x.device(),
            )?;
            runner.broadcast_matmul(
                norm_2d
                    .as_metal()
                    .ok_or_else(|| CoreError::Internal("norm_2d not Metal".into()))?,
                k_weight
                    .as_metal()
                    .ok_or_else(|| CoreError::Internal("k_weight not Metal".into()))?,
                k_2d.as_metal()
                    .ok_or_else(|| CoreError::Internal("k_2d not Metal".into()))?,
            )?;
            if let Some(ref k_bias) = block.attn.metal_k_bias {
                if seq_len == 1 {
                    runner.add(
                        k_2d.as_metal()
                            .ok_or_else(|| CoreError::Internal("k_2d not Metal".into()))?,
                        k_bias
                            .as_metal()
                            .ok_or_else(|| CoreError::Internal("k_bias not Metal".into()))?,
                        k_2d.as_metal()
                            .ok_or_else(|| CoreError::Internal("k_2d not Metal".into()))?,
                    )?;
                } else {
                    for s in 0..seq_len {
                        let row = k_2d.narrow(0, s, 1)?;
                        runner.add(
                            row.as_metal()
                                .ok_or_else(|| CoreError::Internal("row not Metal".into()))?,
                            k_bias
                                .as_metal()
                                .ok_or_else(|| CoreError::Internal("k_bias not Metal".into()))?,
                            row.as_metal()
                                .ok_or_else(|| CoreError::Internal("row not Metal".into()))?,
                        )?;
                    }
                }
            }

            let v_2d = B::Tensor::uninit_pooled(
                &Shape::new(&[seq_len, n_kv_heads * head_dim]),
                x.dtype(),
                x.device(),
            )?;
            runner.broadcast_matmul(
                norm_2d
                    .as_metal()
                    .ok_or_else(|| CoreError::Internal("norm_2d not Metal".into()))?,
                v_weight
                    .as_metal()
                    .ok_or_else(|| CoreError::Internal("v_weight not Metal".into()))?,
                v_2d.as_metal()
                    .ok_or_else(|| CoreError::Internal("v_2d not Metal".into()))?,
            )?;
            if let Some(ref v_bias) = block.attn.metal_v_bias {
                if seq_len == 1 {
                    runner.add(
                        v_2d.as_metal()
                            .ok_or_else(|| CoreError::Internal("v_2d not Metal".into()))?,
                        v_bias
                            .as_metal()
                            .ok_or_else(|| CoreError::Internal("v_bias not Metal".into()))?,
                        v_2d.as_metal()
                            .ok_or_else(|| CoreError::Internal("v_2d not Metal".into()))?,
                    )?;
                } else {
                    for s in 0..seq_len {
                        let row = v_2d.narrow(0, s, 1)?;
                        runner.add(
                            row.as_metal()
                                .ok_or_else(|| CoreError::Internal("row not Metal".into()))?,
                            v_bias
                                .as_metal()
                                .ok_or_else(|| CoreError::Internal("v_bias not Metal".into()))?,
                            row.as_metal()
                                .ok_or_else(|| CoreError::Internal("row not Metal".into()))?,
                        )?;
                    }
                }
            }

            let q = q_2d.reshape(&Shape::new(&[1, seq_len, n_heads, head_dim]))?;
            let k = k_2d.reshape(&Shape::new(&[1, seq_len, n_kv_heads, head_dim]))?;
            let v = v_2d.reshape(&Shape::new(&[1, seq_len, n_kv_heads, head_dim]))?;

            // Qwen3-style per-head QK-norm: RMSNorm over head_dim, applied
            // after projection and before RoPE — mirroring the generic path
            // (Attention::forward). Skipped when the model has no q/k norms
            // (e.g. LLaMA), so zero cost for models that don't use them.
            let q_rope = match block.attn.q_norm() {
                Some(norm) => {
                    let q_normed = B::Tensor::uninit_pooled(&q.shape(), q.dtype(), q.device())?;
                    runner.rms_norm(
                        q.as_metal()
                            .ok_or_else(|| CoreError::Internal("q not Metal".into()))?,
                        norm.weight()
                            .as_metal()
                            .ok_or_else(|| CoreError::Internal("q_norm weight not Metal".into()))?,
                        q_normed
                            .as_metal()
                            .ok_or_else(|| CoreError::Internal("q_normed not Metal".into()))?,
                        eps,
                    )?;
                    q_normed
                }
                None => q,
            };
            let k_rope_input = match block.attn.k_norm() {
                Some(norm) => {
                    let k_normed = B::Tensor::uninit_pooled(&k.shape(), k.dtype(), k.device())?;
                    runner.rms_norm(
                        k.as_metal()
                            .ok_or_else(|| CoreError::Internal("k not Metal".into()))?,
                        norm.weight()
                            .as_metal()
                            .ok_or_else(|| CoreError::Internal("k_norm weight not Metal".into()))?,
                        k_normed
                            .as_metal()
                            .ok_or_else(|| CoreError::Internal("k_normed not Metal".into()))?,
                        eps,
                    )?;
                    k_normed
                }
                None => k,
            };

            // RoPE on Q (K RoPE is fused directly into rope_cache_write below)
            if block.attn.is_neox {
                runner.rope_neox(
                    q_rope
                        .as_metal()
                        .ok_or_else(|| CoreError::Internal("q not Metal".into()))?,
                    seq_len as u32,
                    n_heads as u32,
                    head_dim as u32,
                    theta,
                    offset as u32,
                )?;
                if kv_cache.is_none() {
                    runner.rope_neox(
                        k_rope_input
                            .as_metal()
                            .ok_or_else(|| CoreError::Internal("k not Metal".into()))?,
                        seq_len as u32,
                        n_kv_heads as u32,
                        head_dim as u32,
                        theta,
                        offset as u32,
                    )?;
                }
            } else {
                runner.rope(
                    q_rope
                        .as_metal()
                        .ok_or_else(|| CoreError::Internal("q not Metal".into()))?,
                    seq_len as u32,
                    n_heads as u32,
                    head_dim as u32,
                    theta,
                    offset as u32,
                )?;
                if kv_cache.is_none() {
                    runner.rope(
                        k_rope_input
                            .as_metal()
                            .ok_or_else(|| CoreError::Internal("k not Metal".into()))?,
                        seq_len as u32,
                        n_kv_heads as u32,
                        head_dim as u32,
                        theta,
                        offset as u32,
                    )?;
                }
            }

            let q_rope = q_rope;
            let k_rope = k_rope_input;

            // flush() used to be required here so cat()'s CPU-side cache growth
            // could read raw bytes off the K/V buffers. Now that the cache is
            // preallocated and grown via cache_write (a GPU kernel that reads
            // these same buffers directly, still within this encoder), nothing
            // downstream needs the CPU to see this data -- Metal already
            // sequences dependent GPU work correctly within one encoder.

            // k_rope/v are [1, seq_len, n_kv_heads, head_dim] here. Flatten to
            // [seq_len, n_kv_heads, head_dim] -- cache_write treats its src
            // and cache buffers as flat [positions, n_kv_heads, head_dim]
            // regardless of the Tensor's own declared shape.
            let k_flat = k_rope.reshape(&Shape::new(&[seq_len, n_kv_heads, head_dim]))?;
            let v_flat = v.reshape(&Shape::new(&[seq_len, n_kv_heads, head_dim]))?;

            if let Some(ref mut cache) = kv_cache {
                if i >= cache.len() {
                    // No cache for this layer at all yet (e.g. forward_metal
                    // called directly with no prior prefill). Allocate the
                    // full max_seq_len buffer up front.
                    let cache_shape = Shape::new(&[max_seq_len, n_kv_heads, head_dim]);
                    let k_persist = B::Tensor::zeros(&cache_shape, DType::F16, x.device())?;
                    let v_persist = B::Tensor::zeros(&cache_shape, DType::F16, x.device())?;
                    cache.push((k_persist, v_persist));
                } else if cache[i].0.shape().dims()[0] != max_seq_len {
                    // Cache exists but is still the tightly-sized
                    // [1, filled_len, n_kv_heads, head_dim] tensor the
                    // generic (non-Metal) prefill path builds via cat().
                    // Migrate its contents into a max_seq_len buffer once,
                    // so every later decode step can cache_write in place
                    // instead of reallocating on every call.
                    let filled_len = offset;
                    let cache_shape = Shape::new(&[max_seq_len, n_kv_heads, head_dim]);
                    let k_persist = B::Tensor::zeros(&cache_shape, DType::F16, x.device())?;
                    let v_persist = B::Tensor::zeros(&cache_shape, DType::F16, x.device())?;
                    if filled_len > 0 {
                        let (old_k, old_v) = &cache[i];
                        let old_k_flat =
                            old_k.reshape(&Shape::new(&[filled_len, n_kv_heads, head_dim]))?;
                        let old_v_flat =
                            old_v.reshape(&Shape::new(&[filled_len, n_kv_heads, head_dim]))?;
                        runner.cache_write(
                            old_k_flat.as_metal().ok_or_else(|| {
                                CoreError::Internal("old_k_flat not Metal".into())
                            })?,
                            k_persist
                                .as_metal()
                                .ok_or_else(|| CoreError::Internal("k_persist not Metal".into()))?,
                            0u32,
                            n_kv_heads as u32,
                            head_dim as u32,
                            filled_len as u32,
                        )?;
                        runner.cache_write(
                            old_v_flat.as_metal().ok_or_else(|| {
                                CoreError::Internal("old_v_flat not Metal".into())
                            })?,
                            v_persist
                                .as_metal()
                                .ok_or_else(|| CoreError::Internal("v_persist not Metal".into()))?,
                            0u32,
                            n_kv_heads as u32,
                            head_dim as u32,
                            filled_len as u32,
                        )?;
                    }
                    cache[i] = (k_persist, v_persist);
                }

                let (k_cache, v_cache) = &cache[i];
                runner.rope_cache_write(
                    k_flat
                        .as_metal()
                        .ok_or_else(|| CoreError::Internal("k_flat not Metal".into()))?,
                    k_cache
                        .as_metal()
                        .ok_or_else(|| CoreError::Internal("k_cache not Metal".into()))?,
                    offset as u32,
                    n_kv_heads as u32,
                    head_dim as u32,
                    seq_len as u32,
                    theta,
                    block.attn.is_neox,
                )?;
                runner.cache_write(
                    v_flat
                        .as_metal()
                        .ok_or_else(|| CoreError::Internal("v_flat not Metal".into()))?,
                    v_cache
                        .as_metal()
                        .ok_or_else(|| CoreError::Internal("v_cache not Metal".into()))?,
                    offset as u32,
                    n_kv_heads as u32,
                    head_dim as u32,
                    seq_len as u32,
                )?;
            }

            let (k_for_attn, v_for_attn): (&B::Tensor, &B::Tensor) = match &kv_cache {
                Some(cache) => (&cache[i].0, &cache[i].1),
                None => (&k_flat, &v_flat),
            };

            // One shared output buffer for the whole batch of query positions.
            let attn_out_all = B::Tensor::uninit_pooled(
                &Shape::new(&[seq_len, n_heads, head_dim]),
                x.dtype(),
                x.device(),
            )?;

            let valid_kv_len = offset + seq_len;

            let q_3d = q_rope.squeeze(0)?.contiguous()?;

            let k_3d = {
                let squeezed = if k_for_attn.rank() == 4 {
                    k_for_attn.squeeze(0)?
                } else {
                    k_for_attn.clone()
                };
                if squeezed.shape().dims()[0] > valid_kv_len {
                    squeezed.narrow(0, 0, valid_kv_len)?.contiguous()?
                } else {
                    squeezed.contiguous()?
                }
            };

            let v_3d = {
                let squeezed = if v_for_attn.rank() == 4 {
                    v_for_attn.squeeze(0)?
                } else {
                    v_for_attn.clone()
                };
                if squeezed.shape().dims()[0] > valid_kv_len {
                    squeezed.narrow(0, 0, valid_kv_len)?.contiguous()?
                } else {
                    squeezed.contiguous()?
                }
            };

            // The tiled kernel works on blocks of eight query positions, so
            // keep the single-token decode path on its one-query kernel.
            if seq_len == 1 {
                runner.attention_decode(
                    q_3d.as_metal()
                        .ok_or_else(|| CoreError::Internal("q_3d not Metal".into()))?,
                    k_3d.as_metal()
                        .ok_or_else(|| CoreError::Internal("k_3d not Metal".into()))?,
                    v_3d.as_metal()
                        .ok_or_else(|| CoreError::Internal("v_3d not Metal".into()))?,
                    attn_out_all
                        .as_metal()
                        .ok_or_else(|| CoreError::Internal("attn_out_all not Metal".into()))?,
                    n_heads as u32,
                    n_kv_heads as u32,
                    head_dim as u32,
                    valid_kv_len as u32,
                )?;
            } else {
                runner.prefill_flash_attention(
                    q_3d.as_metal()
                        .ok_or_else(|| CoreError::Internal("q_3d not Metal".into()))?,
                    k_3d.as_metal()
                        .ok_or_else(|| CoreError::Internal("k_3d not Metal".into()))?,
                    v_3d.as_metal()
                        .ok_or_else(|| CoreError::Internal("v_3d not Metal".into()))?,
                    attn_out_all
                        .as_metal()
                        .ok_or_else(|| CoreError::Internal("attn_out_all not Metal".into()))?,
                    offset,
                    n_heads,
                    n_kv_heads,
                    head_dim,
                )?;
            }

            let attn_reshaped =
                attn_out_all.reshape(&Shape::new(&[1, seq_len, n_heads * head_dim]))?;

            let o_weight = block.attn.metal_o_weight.as_ref().ok_or_else(|| {
                CoreError::Internal(
                    "metal weights not prepared — call model.prepare_metal()".into(),
                )
            })?;

            // Was [1, 1, hidden] -- fine by coincidence when seq_len was always 1, but
            // broadcast_matmul's output here is [1, seq_len, hidden]; undersized by a
            // factor of seq_len for prefill, which would have under-run the buffer and
            // corrupted whatever pool memory sits right after it.
            let attn_proj = B::Tensor::uninit_pooled(
                &Shape::new(&[1, seq_len, hidden]),
                x.dtype(),
                x.device(),
            )?;

            runner.broadcast_matmul(
                attn_reshaped
                    .as_metal()
                    .ok_or_else(|| CoreError::Internal("attn_reshaped not Metal".into()))?,
                o_weight
                    .as_metal()
                    .ok_or_else(|| CoreError::Internal("o_weight not Metal".into()))?,
                attn_proj
                    .as_metal()
                    .ok_or_else(|| CoreError::Internal("attn_proj not Metal".into()))?,
            )?;

            let ffn_norm_out = B::Tensor::uninit_pooled(&x.shape(), x.dtype(), x.device())?;
            runner.add_rms_norm(
                x.as_metal()
                    .ok_or_else(|| CoreError::Internal("x not Metal".into()))?,
                attn_proj
                    .as_metal()
                    .ok_or_else(|| CoreError::Internal("attn_proj not Metal".into()))?,
                block
                    .ffn_norm
                    .weight()
                    .as_metal()
                    .ok_or_else(|| CoreError::Internal("ffn_norm not Metal".into()))?,
                ffn_norm_out
                    .as_metal()
                    .ok_or_else(|| CoreError::Internal("ffn_norm_out not Metal".into()))?,
                eps,
            )?;

            let ffn_2d = ffn_norm_out.reshape(&Shape::new(&[seq_len, hidden]))?;

            let down_2d: B::Tensor = match &mut block.ffn {
                FeedForwardLayer::Dense(ff) => {
                    let gate_weight = ff.metal_gate_weight.as_ref().ok_or_else(|| {
                        CoreError::Internal(
                            "metal weights not prepared — call model.prepare_metal()".into(),
                        )
                    })?;
                    let up_weight = ff.metal_up_weight.as_ref().ok_or_else(|| {
                        CoreError::Internal(
                            "metal weights not prepared — call model.prepare_metal()".into(),
                        )
                    })?;
                    let down_weight = ff.metal_down_weight.as_ref().ok_or_else(|| {
                        CoreError::Internal(
                            "metal weights not prepared — call model.prepare_metal()".into(),
                        )
                    })?;

                    let gate_2d = B::Tensor::uninit_pooled(
                        &Shape::new(&[seq_len, self.config.intermediate_size]),
                        x.dtype(),
                        x.device(),
                    )?;
                    runner.broadcast_matmul(
                        ffn_2d
                            .as_metal()
                            .ok_or_else(|| CoreError::Internal("ffn_2d not Metal".into()))?,
                        gate_weight
                            .as_metal()
                            .ok_or_else(|| CoreError::Internal("gate_weight not Metal".into()))?,
                        gate_2d
                            .as_metal()
                            .ok_or_else(|| CoreError::Internal("gate_2d not Metal".into()))?,
                    )?;

                    let up_2d = B::Tensor::uninit_pooled(
                        &Shape::new(&[seq_len, self.config.intermediate_size]),
                        x.dtype(),
                        x.device(),
                    )?;
                    runner.broadcast_matmul(
                        ffn_2d
                            .as_metal()
                            .ok_or_else(|| CoreError::Internal("ffn_2d not Metal".into()))?,
                        up_weight
                            .as_metal()
                            .ok_or_else(|| CoreError::Internal("up_weight not Metal".into()))?,
                        up_2d
                            .as_metal()
                            .ok_or_else(|| CoreError::Internal("up_2d not Metal".into()))?,
                    )?;

                    let swiglu_out = B::Tensor::uninit_pooled(
                        &Shape::new(&[seq_len, self.config.intermediate_size]),
                        x.dtype(),
                        x.device(),
                    )?;
                    runner.swiglu(
                        gate_2d
                            .as_metal()
                            .ok_or_else(|| CoreError::Internal("gate_2d not Metal".into()))?,
                        up_2d
                            .as_metal()
                            .ok_or_else(|| CoreError::Internal("up_2d not Metal".into()))?,
                        swiglu_out
                            .as_metal()
                            .ok_or_else(|| CoreError::Internal("swiglu_out not Metal".into()))?,
                        (seq_len * self.config.intermediate_size) as u32,
                    )?;

                    let down_2d = B::Tensor::uninit_pooled(
                        &Shape::new(&[seq_len, hidden]),
                        x.dtype(),
                        x.device(),
                    )?;
                    runner.broadcast_matmul(
                        swiglu_out
                            .as_metal()
                            .ok_or_else(|| CoreError::Internal("swiglu_out not Metal".into()))?,
                        down_weight
                            .as_metal()
                            .ok_or_else(|| CoreError::Internal("down_weight not Metal".into()))?,
                        down_2d
                            .as_metal()
                            .ok_or_else(|| CoreError::Internal("down_2d not Metal".into()))?,
                    )?;
                    down_2d
                }
                FeedForwardLayer::Moe(_) => {
                    return Err(CoreError::Internal(
                        "dense-eager MoE not supported on the Metal fast path yet".into(),
                    ));
                }
                FeedForwardLayer::LazyMoe(moe) => {
                    let moe_out = moe.forward(&ffn_norm_out, offset, Some(&mut runner))?;
                    moe_out
                        .hidden_states
                        .reshape(&Shape::new(&[seq_len, hidden]))?
                }
            };

            residual = Some(down_2d);
        }

        let final_norm = B::Tensor::uninit_pooled(&x.shape(), x.dtype(), x.device())?;
        if let Some(ref res) = residual {
            runner.add_rms_norm(
                x.as_metal()
                    .ok_or_else(|| CoreError::Internal("x not Metal".into()))?,
                res.as_metal()
                    .ok_or_else(|| CoreError::Internal("res not Metal".into()))?,
                self.norm
                    .weight()
                    .as_metal()
                    .ok_or_else(|| CoreError::Internal("norm weight not Metal".into()))?,
                final_norm
                    .as_metal()
                    .ok_or_else(|| CoreError::Internal("final_norm not Metal".into()))?,
                eps,
            )?;
        } else {
            runner.rms_norm(
                x.as_metal()
                    .ok_or_else(|| CoreError::Internal("x not Metal".into()))?,
                self.norm
                    .weight()
                    .as_metal()
                    .ok_or_else(|| CoreError::Internal("norm weight not Metal".into()))?,
                final_norm
                    .as_metal()
                    .ok_or_else(|| CoreError::Internal("final_norm not Metal".into()))?,
                eps,
            )?;
        }

        let final_2d = final_norm.reshape(&Shape::new(&[seq_len, hidden]))?;
        let lm_weight = self.metal_lm_head_weight.as_ref().ok_or_else(|| {
            CoreError::Internal("metal weights not prepared — call model.prepare_metal()".into())
        })?;

        if let Some((penalized_tokens, penalty, banned_tokens)) = sample_params {
            let logits_2d = B::Tensor::uninit_pooled(
                &Shape::new(&[seq_len, self.config.vocab_size]),
                x.dtype(),
                x.device(),
            )?;
            runner.broadcast_matmul(
                final_2d
                    .as_metal()
                    .ok_or_else(|| CoreError::Internal("final_2d not Metal".into()))?,
                lm_weight
                    .as_metal()
                    .ok_or_else(|| CoreError::Internal("lm_weight not Metal".into()))?,
                logits_2d
                    .as_metal()
                    .ok_or_else(|| CoreError::Internal("logits_2d not Metal".into()))?,
            )?;

            let token_out = B::Tensor::zeros(&Shape::new(&[1]), DType::U32, x.device())?;

            runner.sample_argmax(
                logits_2d
                    .as_metal()
                    .ok_or_else(|| CoreError::Internal("logits_2d not Metal".into()))?,
                token_out
                    .as_metal()
                    .ok_or_else(|| CoreError::Internal("token_out not Metal".into()))?,
                penalized_tokens,
                penalty,
                banned_tokens,
            )?;

            runner.finish()?;

            let next_token = token_out.to_vec_u32()?[0];
            Ok(ForwardResult::Token(next_token))
        } else {
            let logits_2d = B::Tensor::zeros(
                &Shape::new(&[seq_len, self.config.vocab_size]),
                x.dtype(),
                x.device(),
            )?;
            runner.broadcast_matmul(
                final_2d
                    .as_metal()
                    .ok_or_else(|| CoreError::Internal("final_2d not Metal".into()))?,
                lm_weight
                    .as_metal()
                    .ok_or_else(|| CoreError::Internal("lm_weight not Metal".into()))?,
                logits_2d
                    .as_metal()
                    .ok_or_else(|| CoreError::Internal("logits_2d not Metal".into()))?,
            )?;

            runner.finish()?;

            let logits = logits_2d.reshape(&Shape::new(&[1, seq_len, self.config.vocab_size]))?;
            Ok(ForwardResult::Logits(logits))
        }
    }

    pub fn forward_decode_and_sample(
        &mut self,
        token_id: u32,
        kv_cache: Option<&mut Vec<(B::Tensor, B::Tensor)>>,
        offset: usize,
        max_seq_len: usize,
        penalized_tokens: &[u32],
        penalty: f32,
        banned_tokens: &[u32],
    ) -> Result<u32> {
        let _span = tracing::info_span!("forward_decode_and_sample", offset = offset).entered();
        if self.embedding.weight().device().is_metal() {
            #[cfg(feature = "metal")]
            {
                match self.forward_metal_internal(
                    &[token_id],
                    kv_cache,
                    offset,
                    max_seq_len,
                    Some((penalized_tokens, penalty, banned_tokens)),
                )? {
                    ForwardResult::Token(tok) => return Ok(tok),
                    _ => unreachable!(),
                }
            }
            #[cfg(not(feature = "metal"))]
            return Err(CoreError::Internal("Metal feature not enabled".into()));
        }

        let logits = self.forward(&[token_id], kv_cache, offset, max_seq_len)?;
        let mut logits_vec = logits.to_vec_f32()?;
        if penalty != 1.0 {
            for &t in penalized_tokens {
                let idx = t as usize;
                if idx < logits_vec.len() {
                    if logits_vec[idx] > 0.0 {
                        logits_vec[idx] /= penalty;
                    } else {
                        logits_vec[idx] *= penalty;
                    }
                }
            }
        }
        for &t in banned_tokens {
            let idx = t as usize;
            if idx < logits_vec.len() {
                logits_vec[idx] = f32::NEG_INFINITY;
            }
        }
        let best = logits_vec
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.total_cmp(b))
            .map(|(i, _)| i as u32)
            .unwrap_or(0);
        Ok(best)
    }

    pub fn set_tensor(
        &mut self,
        kind: &crate::weights::loader::LlamaTensor,
        tensor: B::Tensor,
    ) -> crate::core::error::Result<()> {
        use crate::model::embedding::Embedding;
        use crate::model::linear::Linear;
        use crate::model::norm::RmsNorm;
        use crate::weights::loader::{BlockLayer, LlamaTensor};

        match kind {
            LlamaTensor::TokenEmbd => {
                // Shape is now correctly row-major at the source (gguf.rs
                // reverses ne[] on parse), so no orientation heuristic is
                // needed or safe here anymore — trust the shape as-is.
                self.embedding = Embedding::new(tensor);
            }
            LlamaTensor::OutputNorm => {
                let eps = self.norm.eps();
                self.norm = RmsNorm::new(tensor, eps);
            }
            LlamaTensor::Output => {
                self.lm_head = Linear::new(tensor, None);
            }
            LlamaTensor::Block(i, layer) => {
                let block = self.blocks.get_mut(*i).ok_or_else(|| {
                    crate::core::error::CoreError::Internal(format!(
                        "block index {} out of range",
                        i
                    ))
                })?;
                match layer {
                    BlockLayer::AttnNorm => block.set_attn_norm(tensor),
                    BlockLayer::AttnQ => block.set_attn_q(tensor),
                    BlockLayer::AttnK => block.set_attn_k(tensor)?,
                    BlockLayer::AttnV => block.set_attn_v(tensor)?,
                    BlockLayer::AttnOutput => block.set_attn_o(tensor),
                    BlockLayer::FfnNorm => block.set_ffn_norm(tensor),
                    BlockLayer::FfnGate => block.set_ffn_gate(tensor),
                    BlockLayer::FfnUp => block.set_ffn_up(tensor),
                    BlockLayer::FfnDown => block.set_ffn_down(tensor),
                    BlockLayer::AttnQNorm => block.set_attn_q_norm(tensor),
                    BlockLayer::AttnKNorm => block.set_attn_k_norm(tensor),
                    BlockLayer::AttnQBias => block.set_attn_q_bias(tensor),
                    BlockLayer::AttnKBias => block.set_attn_k_bias(tensor),
                    BlockLayer::AttnVBias => block.set_attn_v_bias(tensor),
                }
            }
        }
        Ok(())
    }

    pub fn set_block_lazy_moe(&mut self, i: usize, layer: crate::model::moe::LazyMoeLayer<B>) {
        if let Some(block) = self.blocks.get_mut(i) {
            block.set_lazy_moe(layer);
        }
    }
}

// Tests section remains identical to preserve test safety...
#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::backend::{CandleBackend, CandleTensor};
    use crate::core::device::Device;
    use crate::core::dtype::DType;
    use crate::core::shape::Shape;
    use crate::core::tensor::TensorOps;
    use crate::model::config::ModelConfig;

    fn cpu() -> Device {
        Device::Cpu
    }

    pub(super) fn make_config() -> ModelConfig {
        ModelConfig {
            hidden_size: 64,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            num_key_value_heads: 4,
            intermediate_size: 128,
            vocab_size: 256,
            max_position_embeddings: 128,
            rms_norm_eps: 1e-5,
            hidden_act: "silu".to_string(),
            rope_theta: 10000.0,
            rope_freqs: None,
            rope_scaling: None,
            num_local_experts: None,
            num_experts_per_tok: None,
            num_shared_experts: None,
            expert_interval: None,
            prefetch_threshold: None,
            torch_dtype: "float32".to_string(),
            architectures: None,
            model_type: Some("llama".to_string()),
            head_dim_override: None,
            lazy_moe: false,
        }
    }

    pub(super) fn make_moe_config() -> ModelConfig {
        ModelConfig {
            hidden_size: 64,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            intermediate_size: 128,
            vocab_size: 256,
            max_position_embeddings: 128,
            rms_norm_eps: 1e-5,
            hidden_act: "silu".to_string(),
            rope_theta: 10000.0,
            rope_freqs: None,
            rope_scaling: None,
            num_local_experts: Some(4),
            num_experts_per_tok: Some(2),
            num_shared_experts: Some(1),
            expert_interval: Some(1),
            prefetch_threshold: Some(0.3),
            torch_dtype: "float32".to_string(),
            architectures: None,
            model_type: Some("deepseek".to_string()),
            head_dim_override: None,
            lazy_moe: false,
        }
    }

    #[test]
    fn test_model_construction() {
        let config = make_config();
        let model = LlamaModel::<CandleBackend>::new(&config, &cpu());
        assert!(model.is_ok());
    }

    #[test]
    fn test_moe_model_construction() {
        let config = make_moe_config();
        let model = LlamaModel::<CandleBackend>::new(&config, &cpu());
        assert!(model.is_ok());
    }

    #[test]
    fn test_block_count() {
        let config = make_config();
        let model = LlamaModel::<CandleBackend>::new(&config, &cpu()).unwrap();
        assert_eq!(model.blocks.len(), config.num_hidden_layers);
    }

    #[test]
    fn test_forward_output_shape() {
        let config = make_config();
        let mut model = LlamaModel::<CandleBackend>::new(&config, &cpu()).unwrap();
        let token_ids = vec![1u32, 2, 3, 4];
        let logits = model.forward(&token_ids, None, 0, 128).unwrap();
        assert_eq!(logits.shape().dim(0).unwrap(), 1);
        assert_eq!(logits.shape().dim(1).unwrap(), 4);
        assert_eq!(logits.shape().dims().last().unwrap(), &256);
    }

    #[test]
    fn test_forward_single_token() {
        let config = make_config();
        let mut model = LlamaModel::<CandleBackend>::new(&config, &cpu()).unwrap();
        let logits = model.forward(&[42u32], None, 0, 128).unwrap();
        assert_eq!(logits.shape().dim(0).unwrap(), 1);
        assert_eq!(logits.shape().dim(1).unwrap(), 1);
        assert_eq!(logits.shape().dims().last().unwrap(), &256);
    }

    #[test]
    fn test_causal_mask_shape() {
        let config = make_config();
        let model = LlamaModel::<CandleBackend>::new(&config, &cpu()).unwrap();
        let device = cpu();
        let mask = model.causal_mask(4, 0, &device).unwrap();
        assert_eq!(mask.shape(), &Shape::new(&[1, 1, 4, 4]));
    }

    #[test]
    fn test_causal_mask_values() {
        let config = make_config();
        let model = LlamaModel::<CandleBackend>::new(&config, &cpu()).unwrap();
        let device = cpu();
        let mask = model.causal_mask(3, 0, &device).unwrap();
        let flat = mask.to_vec_f32().unwrap();
        assert_eq!(flat[0], 0.0);
        assert!(flat[1].is_infinite() && flat[1] < 0.0);
        assert_eq!(flat[3], 0.0);
        assert_eq!(flat[4], 0.0);
        assert!(flat[5].is_infinite() && flat[5] < 0.0);
    }

    #[test]
    fn test_forward_with_kv_cache() {
        let config = make_config();
        let mut model = LlamaModel::<CandleBackend>::new(&config, &cpu()).unwrap();
        let mut cache = Vec::new();
        let _ = model
            .forward(&[1u32, 2, 3, 4], Some(&mut cache), 0, 128)
            .unwrap();
        assert_eq!(cache.len(), config.num_hidden_layers);
        let logits2 = model.forward(&[5u32], Some(&mut cache), 4, 128).unwrap();
        assert_eq!(logits2.shape().dim(0).unwrap(), 1);
    }

    #[test]
    fn test_forward_kv_cache_grows() {
        let config = make_config();
        let mut model = LlamaModel::<CandleBackend>::new(&config, &cpu()).unwrap();
        let mut cache = Vec::new();
        model
            .forward(&[1u32, 2, 3, 4], Some(&mut cache), 0, 128)
            .unwrap();
        let first_k_seq = cache[0].0.shape().dim(1).unwrap();
        model.forward(&[5u32], Some(&mut cache), 4, 128).unwrap();
        let second_k_seq = cache[0].0.shape().dim(1).unwrap();
        assert_eq!(second_k_seq, first_k_seq + 1);
    }

    #[test]
    fn test_moe_model_forward() {
        let config = make_moe_config();
        let mut model = LlamaModel::<CandleBackend>::new(&config, &cpu()).unwrap();
        let logits = model.forward(&[1u32, 2, 3], None, 0, 128).unwrap();
        assert_eq!(logits.shape().dims().last().unwrap(), &256);
    }
}

#[cfg(feature = "metal")]
#[cfg(test)]
mod metal_tests {
    use super::*;
    use crate::core::backend::{CandleBackend, MetalBackend};
    use crate::core::device::Device;
    use crate::core::tensor::TensorOps;

    fn ensure_metal_device() -> Device {
        if crate::metal::state::global_metal_state().is_none() {
            let _ = crate::metal::state::init_global_metal_state(512 * 1024 * 1024);
        }
        Device::Metal(0)
    }

    fn make_config() -> ModelConfig {
        super::tests::make_config()
    }

    #[test]
    fn test_metal_model_construction() {
        let device = ensure_metal_device();
        let config = make_config();
        let model = LlamaModel::<MetalBackend>::new(&config, &device);
        assert!(model.is_ok());
    }

    #[test]
    fn test_metal_forward_single_token() {
        let device = ensure_metal_device();
        let config = make_config();
        let mut model = LlamaModel::<MetalBackend>::new(&config, &device).unwrap();
        model.prepare_metal().unwrap();
        let mut cache = Vec::new();
        let logits = model.forward(&[42u32], Some(&mut cache), 0, 128).unwrap();
        assert_eq!(logits.shape().dim(0).unwrap(), 1);
        assert_eq!(logits.shape().dim(1).unwrap(), 1);
    }

    #[test]
    fn test_metal_logits_are_finite() {
        let device = ensure_metal_device();
        let config = make_config();
        let mut model = LlamaModel::<MetalBackend>::new(&config, &device).unwrap();
        model.prepare_metal().unwrap();
        let mut cache = Vec::new();
        let logits = model.forward(&[42u32], Some(&mut cache), 0, 128).unwrap();
        let values = logits.to_vec_f32().unwrap();
        assert!(!values.iter().any(|x| x.is_nan()));
        assert!(!values.iter().any(|x| x.is_infinite()));
    }

    // Both backends run the SAME random weights through the SAME config; the
    // Metal fast path (fused kernels, F16 KV cache, FlashDecoding) must agree
    // with the Candle CPU reference. This is the wiring-level regression test:
    // kernel-internal math is covered by CPU-reference tests in metal/kernels.rs,
    // but only this catches e.g. a norm applied on one path and skipped on the
    // other, or a fusion writing the wrong residual.
    #[test]
    fn test_metal_cpu_logit_parity_random_weights() {
        let metal_device = ensure_metal_device();
        let config = make_config();

        let mut cpu_model = LlamaModel::<CandleBackend>::new(&config, &Device::Cpu).unwrap();
        crate::tests::randomize_weights(&mut cpu_model, 2024, &Device::Cpu, config.vocab_size);
        let mut metal_model = LlamaModel::<MetalBackend>::new(&config, &metal_device).unwrap();
        crate::tests::randomize_weights(&mut metal_model, 2024, &metal_device, config.vocab_size);
        metal_model.prepare_metal().unwrap();

        let prompt = vec![3u32, 17, 8, 42, 255];

        // Prefill: full [1, seq, vocab] logits must match closely.
        let mut cpu_cache = Vec::new();
        let mut metal_cache = Vec::new();
        let cpu_logits = cpu_model
            .forward(&prompt, Some(&mut cpu_cache), 0, 128)
            .unwrap();
        let metal_logits = metal_model
            .forward(&prompt, Some(&mut metal_cache), 0, 128)
            .unwrap();

        let cpu_vec = cpu_logits.to_vec_f32().unwrap();
        let metal_vec = metal_logits.to_vec_f32().unwrap();
        assert_eq!(cpu_vec.len(), metal_vec.len());

        let max_diff = cpu_vec
            .iter()
            .zip(metal_vec.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff < 0.1,
            "prefill logits diverge between CPU and Metal: max diff {}",
            max_diff
        );

        // Greedy argmax agreement on the last position.
        let cpu_argmax = cpu_vec
            [(prompt.len() - 1) * config.vocab_size..prompt.len() * config.vocab_size]
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.total_cmp(b))
            .map(|(i, _)| i)
            .unwrap();
        let metal_argmax = metal_vec
            [(prompt.len() - 1) * config.vocab_size..prompt.len() * config.vocab_size]
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.total_cmp(b))
            .map(|(i, _)| i)
            .unwrap();
        assert_eq!(
            cpu_argmax, metal_argmax,
            "greedy pick differs between backends"
        );

        // Decode: 3 single-token steps after prefill must stay in agreement.
        let mut cpu_next = cpu_argmax as u32;
        let mut metal_next = metal_argmax as u32;
        for step in 0..3 {
            let pos = prompt.len() + step;
            let cpu_l = cpu_model
                .forward(&[cpu_next], Some(&mut cpu_cache), pos, 128)
                .unwrap();
            let metal_l = metal_model
                .forward(&[metal_next], Some(&mut metal_cache), pos, 128)
                .unwrap();
            let cpu_v = cpu_l.to_vec_f32().unwrap();
            let metal_v = metal_l.to_vec_f32().unwrap();
            cpu_next = cpu_v
                .iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| a.total_cmp(b))
                .map(|(i, _)| i as u32)
                .unwrap();
            metal_next = metal_v
                .iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| a.total_cmp(b))
                .map(|(i, _)| i as u32)
                .unwrap();
            assert_eq!(
                cpu_next, metal_next,
                "decode step {} diverged between backends",
                step
            );
        }
    }
}
