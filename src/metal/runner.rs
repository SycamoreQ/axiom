use crate::core::backend::MetalTensor;
use crate::core::dtype::DType;
use crate::core::error::{CoreError, Result};
use crate::core::tensor::TensorOps;
use crate::metal::allocator::BlockHandle;
use crate::metal::allocator::MetalAllocator;
use crate::metal::error::MetalError;
use crate::metal::state::MetalState;
use crate::weights::gguf::GgufDType;
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::MTLCommandEncoder;
use objc2_metal::{MTLCommandBuffer, MTLComputeCommandEncoder};

pub struct MetalRunner<'a> {
    state: &'a MetalState,
    cmd_buf: Retained<ProtocolObject<dyn MTLCommandBuffer>>,
    encoder: Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>,
    pub allocator: &'a MetalAllocator,
}

impl<'a> MetalRunner<'a> {
    pub fn new(state: &'a MetalState, allocator: &'a MetalAllocator) -> Result<Self> {
        let cmd_buf = state.ctx.command_buffer()?;
        let encoder = cmd_buf
            .computeCommandEncoder()
            .ok_or_else(|| MetalError::Internal("failed to create compute encoder".into()))?;
        Ok(Self {
            state,
            cmd_buf,
            encoder,
            allocator,
        })
    }

    pub fn flush(&mut self) -> Result<()> {
        self.encoder.endEncoding();
        self.cmd_buf.commit();
        self.cmd_buf.waitUntilCompleted();

        let cmd_buf = self.state.ctx.command_buffer()?;
        let encoder = cmd_buf
            .computeCommandEncoder()
            .ok_or_else(|| MetalError::Internal("failed to create compute encoder".into()))?;
        self.cmd_buf = cmd_buf;
        self.encoder = encoder;
        Ok(())
    }

    pub fn read_f32(&mut self, tensor: &MetalTensor) -> Result<Vec<f32>> {
        self.flush()?;
        tensor.to_vec_f32()
    }

    pub fn rms_norm(
        &self,
        input: &MetalTensor,
        weight: &MetalTensor,
        output: &MetalTensor,
        eps: f32,
    ) -> Result<()> {
        let shape = input.metal_shape();
        let hidden = *shape
            .dims()
            .last()
            .ok_or_else(|| MetalError::Internal("empty shape".into()))?;
        let num_tokens = shape.numel() / hidden;

        match input.metal_dtype() {
            DType::F32 => {
                self.state.kernels.rms_norm_f32(
                    &self.encoder,
                    self.allocator,
                    input.block(),
                    weight.block(),
                    output.block(),
                    num_tokens as u32,
                    hidden as u32,
                    eps,
                )?;
            }
            DType::F16 => {
                self.state.kernels.rms_norm_f16(
                    &self.encoder,
                    self.allocator,
                    input.block(),
                    weight.block(),
                    output.block(),
                    num_tokens as u32,
                    hidden as u32,
                    eps,
                )?;
            }
            _ => return Err(MetalError::Internal("rms_norm: unsupported dtype".into()).into()),
        }
        Ok(())
    }

    pub fn softmax(&self, input: &MetalTensor, output: &MetalTensor) -> Result<()> {
        let shape = input.metal_shape();
        let row_size = *shape
            .dims()
            .last()
            .ok_or_else(|| MetalError::Internal("empty shape".into()))?;
        let num_rows = shape.numel() / row_size;

        match input.metal_dtype() {
            DType::F32 => {
                self.state.kernels.softmax_f32(
                    &self.encoder,
                    self.allocator,
                    input.block(),
                    output.block(),
                    num_rows as u32,
                    row_size as u32,
                )?;
            }
            DType::F16 => {
                self.state.kernels.softmax_f16(
                    &self.encoder,
                    self.allocator,
                    input.block(),
                    output.block(),
                    num_rows as u32,
                    row_size as u32,
                )?;
            }
            _ => return Err(MetalError::Internal("softmax: unsupported dtype".into()).into()),
        }
        Ok(())
    }

    pub fn rope(
        &self,
        x: &MetalTensor,
        seq_len: u32,
        n_heads: u32,
        head_dim: u32,
        theta: f32,
        offset: u32,
    ) -> Result<()> {
        match x.metal_dtype() {
            DType::F32 => {
                self.state.kernels.rope_f32(
                    &self.encoder,
                    self.allocator,
                    x.block(),
                    seq_len,
                    n_heads,
                    head_dim,
                    theta,
                    offset,
                )?;
            }
            DType::F16 => {
                self.state.kernels.rope_f16(
                    &self.encoder,
                    self.allocator,
                    x.block(),
                    seq_len,
                    n_heads,
                    head_dim,
                    theta,
                    offset,
                )?;
            }
            _ => return Err(MetalError::Internal("rope: unsupported dtype".into()).into()),
        }
        Ok(())
    }

    pub fn rope_neox(
        &self,
        x: &MetalTensor,
        seq_len: u32,
        n_heads: u32,
        head_dim: u32,
        theta: f32,
        offset: u32,
    ) -> Result<()> {
        match x.metal_dtype() {
            DType::F32 => {
                self.state.kernels.rope_neox_f32(
                    &self.encoder,
                    self.allocator,
                    x.block(),
                    seq_len,
                    n_heads,
                    head_dim,
                    theta,
                    offset,
                )?;
            }
            DType::F16 => {
                self.state.kernels.rope_neox_f16(
                    &self.encoder,
                    self.allocator,
                    x.block(),
                    seq_len,
                    n_heads,
                    head_dim,
                    theta,
                    offset,
                )?;
            }
            _ => return Err(MetalError::Internal("rope_neox: unsupported dtype".into()).into()),
        }
        Ok(())
    }

    pub fn dequantize_q4k(
        &self,
        data: &MetalTensor,
        out: &MetalTensor,
        num_blocks: u32,
        numel: u32,
    ) -> Result<()> {
        self.state.kernels.dequantize_q4_k_f32(
            &self.encoder,
            self.allocator,
            data.block(),
            out.block(),
            num_blocks,
            numel,
        )?;
        Ok(())
    }

    pub fn dequantize_q4k_raw(
        &self,
        data: &BlockHandle,
        out: &BlockHandle,
        num_blocks: u32,
        numel: u32,
    ) -> Result<()> {
        self.state.kernels.dequantize_q4_k_f32(
            &self.encoder,
            self.allocator,
            data,
            out,
            num_blocks,
            numel,
        )?;
        Ok(())
    }

    pub fn dequantize_q6k_raw(
        &self,
        data: &BlockHandle,
        out: &BlockHandle,
        num_blocks: u32,
        numel: u32,
    ) -> Result<()> {
        self.state.kernels.dequantize_q6_k_f32(
            &self.encoder,
            self.allocator,
            data,
            out,
            num_blocks,
            numel,
        )?;
        Ok(())
    }

    pub fn dequantize_q3k_raw(
        &self,
        data: &BlockHandle,
        out: &BlockHandle,
        num_blocks: u32,
        numel: u32,
    ) -> Result<()> {
        self.state.kernels.dequantize_q3_k_f32(
            &self.encoder,
            self.allocator,
            data,
            out,
            num_blocks,
            numel,
        )?;
        Ok(())
    }

    pub fn dequantize_q2k_raw(
        &self,
        data: &BlockHandle,
        out: &BlockHandle,
        num_blocks: u32,
        numel: u32,
    ) -> Result<()> {
        self.state.kernels.dequantize_q2_k_f32(
            &self.encoder,
            self.allocator,
            data,
            out,
            num_blocks,
            numel,
        )?;
        Ok(())
    }

    pub fn dequantize_raw(
        &self,
        dtype: GgufDType,
        data: &BlockHandle,
        out: &BlockHandle,
        num_blocks: u32,
        numel: u32,
    ) -> Result<()> {
        match dtype {
            GgufDType::Q4_K => self.dequantize_q4k_raw(data, out, num_blocks, numel),
            GgufDType::Q6_K => self.dequantize_q6k_raw(data, out, num_blocks, numel),
            GgufDType::Q3_K => self.dequantize_q3k_raw(data, out, num_blocks, numel),
            GgufDType::Q2_K => self.dequantize_q2k_raw(data, out, num_blocks, numel),
            other => Err(CoreError::Internal(format!(
                "unsupported metal dequant dtype: {:?}",
                other
            ))),
        }
    }

    pub fn matmul(&self, a: &MetalTensor, b: &MetalTensor, c: &MetalTensor) -> Result<()> {
        let a_shape = a.metal_shape();
        let b_shape = b.metal_shape();
        if a_shape.rank() != 2 || b_shape.rank() != 2 {
            return Err(MetalError::Internal("matmul only supports 2D tensors".into()).into());
        }
        let m = a_shape.dims()[0];
        let k = a_shape.dims()[1];
        let n = b_shape.dims()[1];
        if b_shape.dims()[0] != k {
            return Err(MetalError::Internal("inner dimension mismatch".into()).into());
        }

        match a.metal_dtype() {
            DType::F32 => {
                self.state.kernels.matmul_f32(
                    &self.encoder,
                    self.allocator,
                    a.block(),
                    b.block(),
                    c.block(),
                    m as u32,
                    n as u32,
                    k as u32,
                )?;
            }
            DType::F16 => {
                self.state.kernels.matmul_f16(
                    &self.encoder,
                    self.allocator,
                    a.block(),
                    b.block(),
                    c.block(),
                    m as u32,
                    n as u32,
                    k as u32,
                )?;
            }
            _ => return Err(MetalError::Internal("matmul: unsupported dtype".into()).into()),
        }
        Ok(())
    }

    pub fn transpose(&self, a: &MetalTensor, b: &MetalTensor) -> Result<()> {
        let a_shape = a.metal_shape();
        if a_shape.rank() != 2 {
            return Err(MetalError::Internal("transpose only supports 2D tensors".into()).into());
        }
        let rows = a_shape.dims()[0];
        let cols = a_shape.dims()[1];
        self.state.kernels.transpose_f32(
            &self.encoder,
            self.allocator,
            a.block(),
            b.block(),
            rows as u32,
            cols as u32,
        )?;
        Ok(())
    }

    pub fn broadcast_matmul(
        &self,
        a: &MetalTensor,
        b: &MetalTensor,
        c: &MetalTensor,
    ) -> Result<()> {
        let rank_a = a.metal_shape().rank();
        let rank_b = b.metal_shape().rank();
        let k = a.metal_shape().dims()[rank_a - 1];

        let n = if b.metal_dtype().is_quantized() {
            if b.metal_shape().dims()[1] != k {
                return Err(MetalError::Internal(format!(
                    "quantized weight inner dim mismatch: input inner {} vs weight in_features {}",
                    k,
                    b.metal_shape().dims()[1]
                ))
                .into());
            }
            b.metal_shape().dims()[0]
        } else if rank_b == 2 {
            if b.metal_shape().dims()[0] != k {
                return Err(MetalError::Internal(format!(
                    "inner dim mismatch: {} vs {}",
                    k,
                    b.metal_shape().dims()[0]
                ))
                .into());
            }
            b.metal_shape().dims()[1]
        } else {
            b.metal_shape().dims()[rank_b - 1]
        };

        let m_per = a.metal_shape().dims()[rank_a - 2];
        let batch_a: usize = a.metal_shape().dims()[..rank_a - 2].iter().product();
        let batch_b: usize = if rank_b > 2 {
            b.metal_shape().dims()[..rank_b - 2].iter().product()
        } else {
            1
        };
        let batch_out = batch_a.max(batch_b);

        let dtype_size = a.metal_dtype().size_in_bytes();
        let stride_a = m_per * k * dtype_size;
        let stride_b = if b.metal_dtype().is_quantized() {
            let (block_elems, block_bytes) = b.metal_dtype().block_info().unwrap();
            (n * k / block_elems) * block_bytes
        } else {
            k * n * dtype_size
        };
        let stride_c = m_per * n * dtype_size;

        for batch_idx in 0..batch_out {
            let self_b = if batch_a == 1 { 0 } else { batch_idx };
            let other_b = if batch_b == 1 { 0 } else { batch_idx };

            let mut block_a = (*a.block()).clone();
            block_a.offset_bytes += a.metal_offset() + self_b * stride_a;

            let mut block_b = (*b.block()).clone();
            block_b.offset_bytes += b.metal_offset() + other_b * stride_b;

            let mut block_c = (*c.block()).clone();
            block_c.offset_bytes += c.metal_offset() + batch_idx * stride_c;

            match b.metal_dtype() {
                DType::Q4_K => {
                    self.state.kernels.gemv_q4_k(
                        &self.encoder,
                        self.allocator,
                        &block_b,
                        &block_a,
                        &block_c,
                        k as u32,
                        n as u32,
                        m_per as u32,
                    )?;
                }
                DType::Q6_K => {
                    self.state.kernels.gemv_q6_k(
                        &self.encoder,
                        self.allocator,
                        &block_b,
                        &block_a,
                        &block_c,
                        k as u32,
                        n as u32,
                        m_per as u32,
                    )?;
                }
                DType::Q8_0 => {
                    self.state.kernels.gemv_q8_0(
                        &self.encoder,
                        self.allocator,
                        &block_b,
                        &block_a,
                        &block_c,
                        k as u32,
                        n as u32,
                        m_per as u32,
                    )?;
                }
                _ => match a.metal_dtype() {
                    DType::F32 => {
                        self.state.kernels.matmul_f32(
                            &self.encoder,
                            self.allocator,
                            &block_a,
                            &block_b,
                            &block_c,
                            m_per as u32,
                            n as u32,
                            k as u32,
                        )?;
                    }
                    DType::F16 => {
                        self.state.kernels.matmul_f16(
                            &self.encoder,
                            self.allocator,
                            &block_a,
                            &block_b,
                            &block_c,
                            m_per as u32,
                            n as u32,
                            k as u32,
                        )?;
                    }
                    _ => {
                        return Err(MetalError::Internal(
                            "broadcast_matmul: unsupported dtype".into(),
                        )
                        .into())
                    }
                },
            }
        }
        Ok(())
    }

    pub fn attention_qk(
        &self,
        q: &MetalTensor,
        k_cache: &MetalTensor,
        scores: &MetalTensor,
        n_heads: u32,
        n_kv_heads: u32,
        head_dim: u32,
        seq_len: u32,
        current_pos: u32,
    ) -> Result<()> {
        // q.block() alone ignores q's own tensor-level offset_bytes -- fine as
        // long as every caller only ever passed a fresh, non-narrowed tensor
        // (offset always 0), which was true when this only ran for
        // single-token decode. forward_metal now passes narrow()'d views (one
        // query position out of a multi-position batch) for prefill, so the
        // offset has to be folded in here, same as broadcast_matmul already
        // does for its operands.
        let mut block_q = (*q.block()).clone();
        block_q.offset_bytes += q.metal_offset();
        let mut block_k = (*k_cache.block()).clone();
        block_k.offset_bytes += k_cache.metal_offset();
        let mut block_scores = (*scores.block()).clone();
        block_scores.offset_bytes += scores.metal_offset();

        match q.metal_dtype() {
            DType::F32 => self.state.kernels.attention_qk_f32(
                &self.encoder,
                self.allocator,
                &block_q,
                &block_k,
                &block_scores,
                n_heads,
                n_kv_heads,
                head_dim,
                seq_len,
                current_pos,
            )?,
            DType::F16 => self.state.kernels.attention_qk_f16(
                &self.encoder,
                self.allocator,
                &block_q,
                &block_k,
                &block_scores,
                n_heads,
                head_dim,
                seq_len,
                current_pos,
            )?,
            _ => return Err(MetalError::Internal("attention_qk: unsupported dtype".into()).into()),
        }
        Ok(())
    }

    pub fn attention_pv(
        &self,
        scores: &MetalTensor,
        v_cache: &MetalTensor,
        out: &MetalTensor,
        n_heads: u32,
        n_kv_heads: u32,
        seq_len: u32,
        head_dim: u32,
        current_pos: u32,
    ) -> Result<()> {
        // See attention_qk: `out` is now often a narrow()'d row (p) of a shared
        // [seq_len, n_heads, head_dim] buffer during prefill, so its
        // tensor-level offset has to be folded into the block before binding,
        // or every position would silently write to row 0.
        let mut block_scores = (*scores.block()).clone();
        block_scores.offset_bytes += scores.metal_offset();
        let mut block_v = (*v_cache.block()).clone();
        block_v.offset_bytes += v_cache.metal_offset();
        let mut block_out = (*out.block()).clone();
        block_out.offset_bytes += out.metal_offset();

        match scores.metal_dtype() {
            DType::F32 => self.state.kernels.attention_pv_f32(
                &self.encoder,
                self.allocator,
                &block_scores,
                &block_v,
                &block_out,
                n_heads,
                n_kv_heads,
                seq_len,
                head_dim,
                current_pos,
            )?,
            DType::F16 => self.state.kernels.attention_pv_f16(
                &self.encoder,
                self.allocator,
                &block_scores,
                &block_v,
                &block_out,
                n_heads,
                seq_len,
                head_dim,
                current_pos,
            )?,
            _ => return Err(MetalError::Internal("attention_pv: unsupported dtype".into()).into()),
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn attention_decode(
        &self,
        q: &MetalTensor,
        k_cache: &MetalTensor,
        v_cache: &MetalTensor,
        out: &MetalTensor,
        n_heads: u32,
        n_kv_heads: u32,
        head_dim: u32,
        cache_len: u32,
    ) -> Result<()> {
        let mut block_q = (*q.block()).clone();
        block_q.offset_bytes += q.metal_offset();
        let mut block_k = (*k_cache.block()).clone();
        block_k.offset_bytes += k_cache.metal_offset();
        let mut block_v = (*v_cache.block()).clone();
        block_v.offset_bytes += v_cache.metal_offset();
        let mut block_out = (*out.block()).clone();
        block_out.offset_bytes += out.metal_offset();

        match (q.metal_dtype(), k_cache.metal_dtype()) {
            (DType::F32, DType::F16) => {
                self.state.kernels.attention_decode_f32_kv_f16(
                    &self.encoder,
                    self.allocator,
                    &block_q,
                    &block_k,
                    &block_v,
                    &block_out,
                    n_heads,
                    n_kv_heads,
                    head_dim,
                    cache_len,
                )?;
            }
            (DType::F16, DType::F16) => {
                self.state.kernels.attention_decode_f16(
                    &self.encoder,
                    self.allocator,
                    &block_q,
                    &block_k,
                    &block_v,
                    &block_out,
                    n_heads,
                    n_kv_heads,
                    head_dim,
                    cache_len,
                )?;
            }
            (DType::F32, DType::F32) => {
                self.state.kernels.attention_decode_f32(
                    &self.encoder,
                    self.allocator,
                    &block_q,
                    &block_k,
                    &block_v,
                    &block_out,
                    n_heads,
                    n_kv_heads,
                    head_dim,
                    cache_len,
                )?;
            }
            _ => {
                return Err(MetalError::Internal(format!(
                    "attention_decode: unsupported dtype combination: Q={:?}, KV={:?}",
                    q.metal_dtype(),
                    k_cache.metal_dtype()
                ))
                .into());
            }
        }
        Ok(())
    }

    /// Runs tiled causal prefill attention over contiguous [seq, heads, 64]
    /// queries/output and [capacity, kv_heads, 64] key/value tensors.
    pub fn prefill_flash_attention(
        &self,
        q: &MetalTensor,
        k: &MetalTensor,
        v: &MetalTensor,
        out: &MetalTensor,
        query_offset: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
    ) -> Result<()> {
        let invalid = |detail: String| {
            MetalError::InvalidConfig(format!("prefill_flash_attention: {detail}"))
        };
        if head_dim != 64 {
            return Err(invalid(format!("kernel requires head_dim=64, got {head_dim}")).into());
        }
        if n_heads == 0 || n_kv_heads == 0 || n_heads % n_kv_heads != 0 {
            return Err(invalid(format!(
                "invalid head counts n_heads={n_heads}, n_kv_heads={n_kv_heads}"
            ))
            .into());
        }
        for tensor in [k, v, out] {
            crate::core::device::Device::check_same(
                "prefill_flash_attention",
                q.device(),
                tensor.device(),
            )?;
        }

        let q_dims = q.metal_shape().dims();
        let seq_len = match q_dims {
            [1, seq, heads, dim] if *heads == n_heads && *dim == head_dim => *seq,
            [seq, heads, dim] if *heads == n_heads && *dim == head_dim => *seq,
            _ => return Err(invalid(format!("Q must be [seq,{n_heads},{head_dim}] or [1,seq,{n_heads},{head_dim}], got {q_dims:?}" )).into()),
        };
        if seq_len == 0 {
            return Err(invalid("query sequence must be non-empty".into()).into());
        }
        let expected_out = [seq_len, n_heads, head_dim];
        if out.metal_shape().dims() != expected_out {
            return Err(invalid(format!(
                "output shape must be {expected_out:?}, got {:?}",
                out.metal_shape().dims()
            ))
            .into());
        }

        let k_dims = k.metal_shape().dims();
        let v_dims = v.metal_shape().dims();
        if k_dims.len() != 3
            || v_dims.len() != 3
            || k_dims[1..] != [n_kv_heads, head_dim]
            || v_dims != k_dims
        {
            return Err(invalid(format!("K and V must have matching [capacity,{n_kv_heads},{head_dim}] shapes, got K={k_dims:?}, V={v_dims:?}" )).into());
        }
        let kv_len = query_offset
            .checked_add(seq_len)
            .ok_or_else(|| invalid("query_offset + seq_len overflowed".into()))?;
        if kv_len > k_dims[0] {
            return Err(invalid(format!(
                "query range ends at {kv_len}, beyond KV capacity {}",
                k_dims[0]
            ))
            .into());
        }
        if q.metal_dtype() != DType::F32 || out.metal_dtype() != DType::F32 {
            return Err(invalid(format!(
                "Q and output must be F32, got Q={:?}, output={:?}",
                q.metal_dtype(),
                out.metal_dtype()
            ))
            .into());
        }
        if k.metal_dtype() != v.metal_dtype() || !matches!(k.metal_dtype(), DType::F32 | DType::F16)
        {
            return Err(invalid(format!(
                "K and V must both be F32 or both F16, got K={:?}, V={:?}",
                k.metal_dtype(),
                v.metal_dtype()
            ))
            .into());
        }

        let contiguous = |dims: &[usize]| {
            let mut strides = vec![1; dims.len()];
            for i in (0..dims.len().saturating_sub(1)).rev() {
                strides[i] = strides[i + 1] * dims[i + 1];
            }
            strides
        };
        let q_contiguous = contiguous(q_dims);
        if q.metal_strides() != q_contiguous
            || k.metal_strides() != contiguous(k_dims)
            || v.metal_strides() != contiguous(v_dims)
            || out.metal_strides() != contiguous(expected_out.as_slice())
        {
            return Err(invalid(
                "Q, K, V, and output must be contiguous in their supported layouts".into(),
            )
            .into());
        }

        let as_u32 = |name: &str, value: usize| {
            u32::try_from(value)
                .map_err(|_| invalid(format!("{name}={value} exceeds Metal's u32 dispatch range")))
        };
        let (seq_len_u32, kv_len_u32, query_offset_u32, n_heads_u32, n_kv_heads_u32) = (
            as_u32("seq_len", seq_len)?,
            as_u32("kv_len", kv_len)?,
            as_u32("query_offset", query_offset)?,
            as_u32("n_heads", n_heads)?,
            as_u32("n_kv_heads", n_kv_heads)?,
        );
        let scale = 1.0 / (head_dim as f32).sqrt();
        let mut block_q = (*q.block()).clone();
        block_q.offset_bytes += q.metal_offset();
        let mut block_k = (*k.block()).clone();
        block_k.offset_bytes += k.metal_offset();
        let mut block_v = (*v.block()).clone();
        block_v.offset_bytes += v.metal_offset();
        let mut block_out = (*out.block()).clone();
        block_out.offset_bytes += out.metal_offset();

        match k.metal_dtype() {
            DType::F32 => self.state.kernels.prefill_flash_attention_f32_kv_f32(
                &self.encoder,
                self.allocator,
                &block_q,
                &block_k,
                &block_v,
                &block_out,
                seq_len_u32,
                kv_len_u32,
                query_offset_u32,
                n_heads_u32,
                n_kv_heads_u32,
                scale,
            )?,
            DType::F16 => self.state.kernels.prefill_flash_attention_f32_kv_f16(
                &self.encoder,
                self.allocator,
                &block_q,
                &block_k,
                &block_v,
                &block_out,
                seq_len_u32,
                kv_len_u32,
                query_offset_u32,
                n_heads_u32,
                n_kv_heads_u32,
                scale,
            )?,
            _ => unreachable!("validated K/V dtype"),
        }
        Ok(())
    }

    pub fn add_rms_norm(
        &self,
        x: &MetalTensor,
        residual: &MetalTensor,
        weight: &MetalTensor,
        norm_out: &MetalTensor,
        eps: f32,
    ) -> Result<()> {
        // The fused kernel is F32-only. Silent dtype mismatches here would
        // bind F16 bytes to a `device float*` kernel and corrupt x in place —
        // fail loudly instead.
        for (name, t) in [
            ("x", x),
            ("residual", residual),
            ("weight", weight),
            ("norm_out", norm_out),
        ] {
            if t.metal_dtype() != DType::F32 {
                return Err(MetalError::Internal(format!(
                    "add_rms_norm: {} is {:?} but the fused kernel is F32-only",
                    name,
                    t.metal_dtype()
                ))
                .into());
            }
        }

        let shape = x.metal_shape();
        let hidden = *shape.dims().last().unwrap();
        let num_rows = shape.numel() / hidden;

        let mut block_x = (*x.block()).clone();
        block_x.offset_bytes += x.metal_offset();
        let mut block_res = (*residual.block()).clone();
        block_res.offset_bytes += residual.metal_offset();
        let mut block_w = (*weight.block()).clone();
        block_w.offset_bytes += weight.metal_offset();
        let mut block_out = (*norm_out.block()).clone();
        block_out.offset_bytes += norm_out.metal_offset();

        self.state.kernels.add_rms_norm_f32(
            &self.encoder,
            self.allocator,
            &block_x,
            &block_res,
            &block_w,
            &block_out,
            num_rows as u32,
            hidden as u32,
            eps,
        )?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn rope_cache_write(
        &self,
        k_src: &MetalTensor,
        k_cache: &MetalTensor,
        write_pos: u32,
        n_kv_heads: u32,
        head_dim: u32,
        write_len: u32,
        theta: f32,
        is_neox: bool,
    ) -> Result<()> {
        // The fused kernel reads the K source as F32 and stores F16 into the
        // cache. An F16 K source bound to a float* kernel reads garbage —
        // error loudly instead.
        if k_src.metal_dtype() != DType::F32 {
            return Err(MetalError::Internal(format!(
                "rope_cache_write: k_src is {:?} but the fused kernel expects F32 source",
                k_src.metal_dtype()
            ))
            .into());
        }

        let mut block_src = (*k_src.block()).clone();
        block_src.offset_bytes += k_src.metal_offset();
        let mut block_cache = (*k_cache.block()).clone();
        block_cache.offset_bytes += k_cache.metal_offset();

        self.state.kernels.rope_cache_write_f32_to_f16(
            &self.encoder,
            self.allocator,
            &block_src,
            &block_cache,
            write_pos,
            n_kv_heads,
            head_dim,
            write_len,
            theta,
            is_neox,
        )?;
        Ok(())
    }

    pub fn swiglu(
        &self,
        gate: &MetalTensor,
        up: &MetalTensor,
        output: &MetalTensor,
        num_elements: u32,
    ) -> Result<()> {
        match gate.metal_dtype() {
            DType::F32 => self.state.kernels.swiglu_f32(
                &self.encoder,
                self.allocator,
                gate.block(),
                up.block(),
                output.block(),
                num_elements,
            )?,
            DType::F16 => self.state.kernels.swiglu_f16(
                &self.encoder,
                self.allocator,
                gate.block(),
                up.block(),
                output.block(),
                num_elements,
            )?,
            _ => return Err(MetalError::Internal("swiglu: unsupported dtype".into()).into()),
        }
        Ok(())
    }

    pub fn add(&self, a: &MetalTensor, b: &MetalTensor, output: &MetalTensor) -> Result<()> {
        let num_elements = output.metal_shape().numel() as u32;
        match a.metal_dtype() {
            DType::F32 => self.state.kernels.add_f32(
                &self.encoder,
                self.allocator,
                a.block(),
                b.block(),
                output.block(),
                num_elements,
            )?,
            DType::F16 => self.state.kernels.add_f16(
                &self.encoder,
                self.allocator,
                a.block(),
                b.block(),
                output.block(),
                num_elements,
            )?,
            _ => return Err(MetalError::Internal("add: unsupported dtype".into()).into()),
        }
        Ok(())
    }

    pub fn cache_write(
        &self,
        src: &MetalTensor,
        cache: &MetalTensor,
        write_pos: u32,
        n_kv_heads: u32,
        head_dim: u32,
        write_len: u32,
    ) -> Result<()> {
        match (src.metal_dtype(), cache.metal_dtype()) {
            (DType::F32, DType::F32) => self.state.kernels.cache_write_f32(
                &self.encoder,
                self.allocator,
                src.block(),
                cache.block(),
                write_pos,
                n_kv_heads,
                head_dim,
                write_len,
            )?,
            (DType::F16, DType::F16) => self.state.kernels.cache_write_f16(
                &self.encoder,
                self.allocator,
                src.block(),
                cache.block(),
                write_pos,
                n_kv_heads,
                head_dim,
                write_len,
            )?,
            (DType::F32, DType::F16) => self.state.kernels.cache_write_f32_to_f16(
                &self.encoder,
                self.allocator,
                src.block(),
                cache.block(),
                write_pos,
                n_kv_heads,
                head_dim,
                write_len,
            )?,
            _ => {
                return Err(MetalError::Internal(format!(
                    "cache_write: unsupported dtype combination: src={:?}, cache={:?}",
                    src.metal_dtype(),
                    cache.metal_dtype()
                ))
                .into())
            }
        }
        Ok(())
    }

    pub fn sample_argmax(
        &self,
        logits: &MetalTensor,
        output_token: &MetalTensor,
        penalized_tokens: &[u32],
        penalty: f32,
        banned_tokens: &[u32],
    ) -> Result<()> {
        if logits.metal_dtype() != DType::F32 {
            return Err(MetalError::Internal(format!(
                "sample_argmax: logits are {:?} but the GPU sampling kernels are F32-only",
                logits.metal_dtype()
            ))
            .into());
        }

        let shape = logits.metal_shape();
        let vocab_size = *shape
            .dims()
            .last()
            .ok_or_else(|| MetalError::Internal("empty shape".into()))?
            as u32;
        let num_rows = (shape.numel() / vocab_size as usize) as u32;

        if penalty != 1.0 || !banned_tokens.is_empty() {
            self.state.kernels.apply_penalties_f32(
                &self.encoder,
                self.allocator,
                logits.block(),
                penalized_tokens,
                penalty,
                banned_tokens,
                vocab_size,
            )?;
        }

        self.state.kernels.argmax_f32(
            &self.encoder,
            self.allocator,
            logits.block(),
            output_token.block(),
            num_rows,
            vocab_size,
        )?;

        Ok(())
    }

    pub fn free_tensor(&self, t: &MetalTensor) {
        let block = t.block();
        let handle = BlockHandle {
            index: block.index,
            ptr: block.ptr,
            offset_bytes: block.offset_bytes,
            size_bytes: block.size_bytes,
            owned_buffer: block.owned_buffer.clone(),
        };
        self.allocator.free(handle);
    }

    pub fn commit_async(self) -> Result<Retained<ProtocolObject<dyn MTLCommandBuffer>>> {
        self.encoder.endEncoding();
        self.cmd_buf.commit();
        Ok(self.cmd_buf)
    }

    pub fn finish(self) -> Result<()> {
        self.encoder.endEncoding();
        self.cmd_buf.commit();
        self.cmd_buf.waitUntilCompleted();
        Ok(())
    }
}
