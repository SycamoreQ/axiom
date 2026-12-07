use crate::metal::allocator::{BlockHandle, MetalAllocator};
use crate::metal::error::{MetalError, Result};
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::{ns_string, NSString};
use objc2_metal::MTLCommandEncoder;
use objc2_metal::{
    MTLComputeCommandEncoder, MTLComputePipelineState, MTLDevice, MTLLibrary, MTLSize,
};
use std::ffi::c_void;
use std::ptr::NonNull;

const RMS_NORM_MSL: &str = include_str!("kernels/rms_norm_f16.metal");
const RMS_NORM_F32_MSL: &str = include_str!("kernels/rms_norm_f32.metal");
const ROPE_MSL: &str = include_str!("kernels/rope_f16.metal");
const ROPE_F32_MSL: &str = include_str!("kernels/rope_f32.metal");
const SWIGLU_MSL: &str = include_str!("kernels/swiglu_f16.metal");
const SWIGLU_F32_MSL: &str = include_str!("kernels/swiglu_f32.metal");
const MATMUL_MSL: &str = include_str!("kernels/matmul_f16.metal");
const MATMUL_F32_MSL: &str = include_str!("kernels/matmul_f32.metal");
const ATTN_QK_MSL: &str = include_str!("kernels/attention_qk_f16.metal");
const ATTN_PV_MSL: &str = include_str!("kernels/attention_pv_f16.metal");
const SOFTMAX_F32_MSL: &str = include_str!("kernels/softmax_f32.metal");
const SOFTMAX_F16_MSL: &str = include_str!("kernels/softmax_f16.metal");
const ADD_F32_MSL: &str = include_str!("kernels/add_f32.metal");
const ATTN_QK_F32_MSL: &str = include_str!("kernels/attention_qk_f32.metal");
const ATTN_PV_F32_MSL: &str = include_str!("kernels/attention_pv_f32.metal");
const ADD_F16_MSL: &str = include_str!("kernels/add_f16.metal");
const CACHE_WRITE_F32_MSL: &str = include_str!("kernels/cache_write_f32.metal");
const CACHE_WRITE_F16_MSL: &str = include_str!("kernels/cache_write_f16.metal");
const ROPE_NEOX_F16_MSL: &str = include_str!("kernels/rope_neox_f16.metal");
const ROPE_NEOX_F32_MSL: &str = include_str!("kernels/rope_neox_f32.metal");
const DEQUANTIZE_Q4_K_MSL: &str = include_str!("kernels/dequantize_q4_k.metal");
const DEQUANTIZE_Q6_K_MSL: &str = include_str!("kernels/dequantize_q6_k.metal");
const DEQUANTIZE_Q3_K_MSL: &str = include_str!("kernels/dequantize_q3_k.metal");
const DEQUANTIZE_Q2_K_MSL: &str = include_str!("kernels/dequantize_q2_k.metal");
const TRANSPOSE_F32_MSL: &str = include_str!("kernels/transpose_f32.metal");
const GEMV_Q4_K_MSL: &str = include_str!("kernels/gemv_q4_k.metal");
const GEMV_Q6_K_MSL: &str = include_str!("kernels/gemv_q6_k.metal");
const GEMV_Q8_0_MSL: &str = include_str!("kernels/gemv_q8_0.metal");
const ATTN_DECODE_MSL: &str = include_str!("kernels/attention_decode.metal");
const PREFILL_FLASH_ATTN_MSL: &str = include_str!("kernels/flashattn_f32.metal");
const ADD_RMS_NORM_MSL: &str = include_str!("kernels/add_rms_norm.metal");
const ROPE_CACHE_WRITE_MSL: &str = include_str!("kernels/rope_cache_write.metal");
const ARGMAX_MSL: &str = include_str!("kernels/argmax.metal");

pub struct MetalKernels {
    pub rms_norm_pipeline: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub rms_norm_f32_pipeline: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub rope_pipeline: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub rope_f32_pipeline: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub swiglu_pipeline: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub swiglu_f32_pipeline: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub matmul_pipeline: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub matmul_f32_pipeline: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub attention_qk_pipeline: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub attention_pv_pipeline: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub softmax_f32_pipeline: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub softmax_f16_pipeline: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub add_f32_pipeline: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub attention_qk_f32_pipeline: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub attention_pv_f32_pipeline: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub add_f16_pipeline: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub cache_write_f32_pipeline: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub cache_write_f16_pipeline: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub rope_neox_pipeline: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub rope_neox_f32_pipeline: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub dequantize_q4_k_pipeline: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub dequantize_q6_k_pipeline: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub dequantize_q3_k_pipeline: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub dequantize_q2_k_pipeline: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub transpose_f32_pipeline: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub gemv_q4_k_pipeline: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub gemv_q6_k_pipeline: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub gemv_q8_0_pipeline: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub attention_decode_f16_pipeline: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub attention_decode_f32_pipeline: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub attention_decode_f32_kv_f16_pipeline: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub prefill_flash_attn_f32_kv_f32_pipeline:
        Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub prefill_flash_attn_f32_kv_f16_pipeline:
        Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub cache_write_f32_to_f16_pipeline: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub add_rms_norm_f32_pipeline: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub rope_cache_write_f32_to_f16_pipeline: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub argmax_f32_pipeline: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub apply_penalties_f32_pipeline: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
}

impl std::fmt::Debug for MetalKernels {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MetalKernels")
            .field("rms_norm_pipeline", &"MTLComputePipelineState")
            .field("rm_norm_f32_pipeline", &"MTLComputePipelineState")
            .field("rope_pipeline", &"MTLComputePipelineState")
            .field("rope_f32_pipeline", &"MTLComputePipelineState")
            .field("swiglu_pipeline", &"MTLComputePipelineState")
            .field("swiglu_f32_pipeline", &"MTLComputePipelineState")
            .field("matmul_pipeline", &"MTLComputePipelineState")
            .field("matmul_f32_pipeline", &"MTLComputePipelineState")
            .field("attention_qk_pipeline", &"MTLComputePipelineState")
            .field("attention_pv_pipeline", &"MTLComputePipelineState")
            .field("softmax_f32_pipeline", &"MTLComputePipelineState")
            .field("softmax_f16_pipeline", &"MTLComputePipelineState")
            .finish()
    }
}

impl MetalKernels {
    pub fn new(device: &ProtocolObject<dyn MTLDevice>) -> Result<Self> {
        let build_pipeline =
            |source: &str,
             func_name: &'static str|
             -> Result<Retained<ProtocolObject<dyn MTLComputePipelineState>>> {
                let source_str = NSString::from_str(source);
                let library = device
                    .newLibraryWithSource_options_error(&source_str, None)
                    .map_err(|e| {
                        MetalError::LibraryCompilation(e.localizedDescription().to_string())
                    })?;

                let func_name_ns = NSString::from_str(func_name);
                let function = library
                    .newFunctionWithName(&func_name_ns)
                    .ok_or(MetalError::KernelNotLoaded(func_name))?;

                device
                    .newComputePipelineStateWithFunction_error(&function)
                    .map_err(|e| MetalError::Internal(e.localizedDescription().to_string()))
            };

        Ok(Self {
            rms_norm_pipeline: build_pipeline(RMS_NORM_MSL, "rms_norm_f16")?,
            rms_norm_f32_pipeline: build_pipeline(RMS_NORM_F32_MSL, "rms_norm_f32")?,
            rope_pipeline: build_pipeline(ROPE_MSL, "rope_f16")?,
            rope_f32_pipeline: build_pipeline(ROPE_F32_MSL, "rope_f32")?,
            swiglu_pipeline: build_pipeline(SWIGLU_MSL, "swiglu_f16")?,
            swiglu_f32_pipeline: build_pipeline(SWIGLU_F32_MSL, "swiglu_f32")?,
            matmul_pipeline: build_pipeline(MATMUL_MSL, "matmul_f16")?,
            matmul_f32_pipeline: build_pipeline(MATMUL_F32_MSL, "matmul_f32")?,
            attention_qk_pipeline: build_pipeline(ATTN_QK_MSL, "attention_qk_f16")?,
            attention_pv_pipeline: build_pipeline(ATTN_PV_MSL, "attention_pv_float")?,
            softmax_f32_pipeline: build_pipeline(SOFTMAX_F32_MSL, "softmax_f32")?,
            softmax_f16_pipeline: build_pipeline(SOFTMAX_F16_MSL, "softmax_f16")?,
            add_f32_pipeline: build_pipeline(ADD_F32_MSL, "add_f32")?,
            attention_qk_f32_pipeline: build_pipeline(ATTN_QK_F32_MSL, "attention_qk_f32")?,
            attention_pv_f32_pipeline: build_pipeline(ATTN_PV_F32_MSL, "attention_pv_f32")?,
            add_f16_pipeline: build_pipeline(ADD_F16_MSL, "add_f16")?,
            cache_write_f32_pipeline: build_pipeline(CACHE_WRITE_F32_MSL, "cache_write_f32")?,
            cache_write_f16_pipeline: build_pipeline(CACHE_WRITE_F16_MSL, "cache_write_f16")?,
            rope_neox_pipeline: build_pipeline(ROPE_NEOX_F16_MSL, "rope_neox_f16")?,
            rope_neox_f32_pipeline: build_pipeline(ROPE_NEOX_F32_MSL, "rope_neox_f32")?,
            dequantize_q4_k_pipeline: build_pipeline(DEQUANTIZE_Q4_K_MSL, "dequantize_q4_k_f32")?,
            dequantize_q6_k_pipeline: build_pipeline(DEQUANTIZE_Q6_K_MSL, "dequantize_q6_k_f32")?,
            dequantize_q3_k_pipeline: build_pipeline(DEQUANTIZE_Q3_K_MSL, "dequantize_q3_k_f32")?,
            dequantize_q2_k_pipeline: build_pipeline(DEQUANTIZE_Q2_K_MSL, "dequantize_q2_k_f32")?,
            transpose_f32_pipeline: build_pipeline(TRANSPOSE_F32_MSL, "transpose_f32")?,
            gemv_q4_k_pipeline: build_pipeline(GEMV_Q4_K_MSL, "gemv_q4_k_f32")?,
            gemv_q6_k_pipeline: build_pipeline(GEMV_Q6_K_MSL, "gemv_q6_k_f32")?,
            gemv_q8_0_pipeline: build_pipeline(GEMV_Q8_0_MSL, "gemv_q8_0_f32")?,
            attention_decode_f16_pipeline: build_pipeline(ATTN_DECODE_MSL, "attention_decode_f16")?,
            attention_decode_f32_pipeline: build_pipeline(ATTN_DECODE_MSL, "attention_decode_f32")?,
            attention_decode_f32_kv_f16_pipeline: build_pipeline(
                ATTN_DECODE_MSL,
                "attention_decode_f32_kv_f16",
            )?,
            prefill_flash_attn_f32_kv_f32_pipeline: build_pipeline(
                PREFILL_FLASH_ATTN_MSL,
                "prefill_flash_attn_f32_kv_f32",
            )?,
            prefill_flash_attn_f32_kv_f16_pipeline: build_pipeline(
                PREFILL_FLASH_ATTN_MSL,
                "prefill_flash_attn_f32_kv_f16",
            )?,
            cache_write_f32_to_f16_pipeline: build_pipeline(
                CACHE_WRITE_F16_MSL,
                "cache_write_f32_to_f16",
            )?,
            add_rms_norm_f32_pipeline: build_pipeline(ADD_RMS_NORM_MSL, "add_rms_norm_f32")?,
            rope_cache_write_f32_to_f16_pipeline: build_pipeline(
                ROPE_CACHE_WRITE_MSL,
                "rope_cache_write_f32_to_f16",
            )?,
            argmax_f32_pipeline: build_pipeline(ARGMAX_MSL, "argmax_f32")?,
            apply_penalties_f32_pipeline: build_pipeline(ARGMAX_MSL, "apply_penalties_f32")?,
        })
    }

    pub fn rms_norm_f16(
        &self,
        encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        allocator: &MetalAllocator,
        input: &BlockHandle,
        weight: &BlockHandle,
        output: &BlockHandle,
        num_tokens: u32,
        hidden: u32,
        eps: f32,
    ) -> Result<()> {
        encoder.setComputePipelineState(&self.rms_norm_pipeline);

        unsafe {
            encoder.setBuffer_offset_atIndex(
                Some(input.metal_buffer(allocator)),
                input.offset_bytes,
                0,
            );
            encoder.setBuffer_offset_atIndex(
                Some(weight.metal_buffer(allocator)),
                weight.offset_bytes,
                1,
            );
            encoder.setBuffer_offset_atIndex(
                Some(output.metal_buffer(allocator)),
                output.offset_bytes,
                2,
            );

            encoder.setBytes_length_atIndex(
                NonNull::new_unchecked(&hidden as *const u32 as *mut c_void),
                std::mem::size_of::<u32>(),
                3,
            );
            encoder.setBytes_length_atIndex(
                NonNull::new_unchecked(&eps as *const f32 as *mut c_void),
                std::mem::size_of::<f32>(),
                4,
            );
        }

        let grid = MTLSize {
            width: num_tokens as usize,
            height: 1,
            depth: 1,
        };
        let threadgroup = MTLSize {
            width: 1,
            height: 1,
            depth: 1,
        };

        unsafe {
            encoder.dispatchThreads_threadsPerThreadgroup(grid, threadgroup);
        }

        Ok(())
    }

    pub fn softmax_f32(
        &self,
        encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        allocator: &MetalAllocator,
        input: &BlockHandle,
        output: &BlockHandle,
        num_rows: u32,
        row_size: u32,
    ) -> Result<()> {
        encoder.setComputePipelineState(&self.softmax_f32_pipeline);

        unsafe {
            encoder.setBuffer_offset_atIndex(
                Some(input.metal_buffer(allocator)),
                input.offset_bytes,
                0,
            );
            encoder.setBuffer_offset_atIndex(
                Some(output.metal_buffer(allocator)),
                output.offset_bytes,
                1,
            );
            encoder.setBytes_length_atIndex(
                NonNull::new_unchecked(&row_size as *const u32 as *mut c_void),
                std::mem::size_of::<u32>(),
                2,
            );
        }

        let grid = MTLSize {
            width: num_rows as usize,
            height: 1,
            depth: 1,
        };
        let threadgroup = MTLSize {
            width: 1,
            height: 1,
            depth: 1,
        };

        unsafe {
            encoder.dispatchThreads_threadsPerThreadgroup(grid, threadgroup);
        }

        Ok(())
    }

    pub fn softmax_f16(
        &self,
        encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        allocator: &MetalAllocator,
        input: &BlockHandle,
        output: &BlockHandle,
        num_rows: u32,
        row_size: u32,
    ) -> Result<()> {
        encoder.setComputePipelineState(&self.softmax_f16_pipeline);

        unsafe {
            encoder.setBuffer_offset_atIndex(
                Some(input.metal_buffer(allocator)),
                input.offset_bytes,
                0,
            );
            encoder.setBuffer_offset_atIndex(
                Some(output.metal_buffer(allocator)),
                output.offset_bytes,
                1,
            );
            encoder.setBytes_length_atIndex(
                NonNull::new_unchecked(&row_size as *const u32 as *mut c_void),
                std::mem::size_of::<u32>(),
                2,
            );
        }

        let grid = MTLSize {
            width: num_rows as usize,
            height: 1,
            depth: 1,
        };
        let threadgroup = MTLSize {
            width: 1,
            height: 1,
            depth: 1,
        };

        unsafe {
            encoder.dispatchThreads_threadsPerThreadgroup(grid, threadgroup);
        }

        Ok(())
    }

    pub fn rms_norm_f32(
        &self,
        encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        allocator: &MetalAllocator,
        input: &BlockHandle,
        weight: &BlockHandle,
        output: &BlockHandle,
        num_tokens: u32,
        hidden: u32,
        eps: f32,
    ) -> Result<()> {
        encoder.setComputePipelineState(&self.rms_norm_f32_pipeline);

        unsafe {
            encoder.setBuffer_offset_atIndex(
                Some(input.metal_buffer(allocator)),
                input.offset_bytes,
                0,
            );
            encoder.setBuffer_offset_atIndex(
                Some(weight.metal_buffer(allocator)),
                weight.offset_bytes,
                1,
            );
            encoder.setBuffer_offset_atIndex(
                Some(output.metal_buffer(allocator)),
                output.offset_bytes,
                2,
            );

            encoder.setBytes_length_atIndex(
                NonNull::new_unchecked(&hidden as *const u32 as *mut c_void),
                std::mem::size_of::<u32>(),
                3,
            );
            encoder.setBytes_length_atIndex(
                NonNull::new_unchecked(&eps as *const f32 as *mut c_void),
                std::mem::size_of::<f32>(),
                4,
            );
        }

        let grid = MTLSize {
            width: num_tokens as usize,
            height: 1,
            depth: 1,
        };
        let threadgroup = MTLSize {
            width: 1,
            height: 1,
            depth: 1,
        };

        unsafe {
            encoder.dispatchThreads_threadsPerThreadgroup(grid, threadgroup);
        }

        Ok(())
    }

    pub fn rope_f16(
        &self,
        encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        allocator: &MetalAllocator,
        x: &BlockHandle,
        seq_len: u32,
        n_heads: u32,
        head_dim: u32,
        theta: f32,
        offset: u32,
    ) -> Result<()> {
        encoder.setComputePipelineState(&self.rope_pipeline);

        unsafe {
            encoder.setBuffer_offset_atIndex(Some(x.metal_buffer(allocator)), x.offset_bytes, 0);

            encoder.setBytes_length_atIndex(
                NonNull::new_unchecked(&seq_len as *const u32 as *mut c_void),
                std::mem::size_of::<u32>(),
                1,
            );
            encoder.setBytes_length_atIndex(
                NonNull::new_unchecked(&n_heads as *const u32 as *mut c_void),
                std::mem::size_of::<u32>(),
                2,
            );
            encoder.setBytes_length_atIndex(
                NonNull::new_unchecked(&head_dim as *const u32 as *mut c_void),
                std::mem::size_of::<u32>(),
                3,
            );
            encoder.setBytes_length_atIndex(
                NonNull::new_unchecked(&theta as *const f32 as *mut c_void),
                std::mem::size_of::<f32>(),
                4,
            );
            encoder.setBytes_length_atIndex(
                NonNull::new_unchecked(&offset as *const u32 as *mut c_void),
                std::mem::size_of::<u32>(),
                5,
            );
        }

        let grid = MTLSize {
            width: seq_len as usize,
            height: n_heads as usize,
            depth: 1,
        };
        let threadgroup = MTLSize {
            width: 1,
            height: 1,
            depth: 1,
        };

        unsafe {
            encoder.dispatchThreads_threadsPerThreadgroup(grid, threadgroup);
        }

        Ok(())
    }

    pub fn rope_neox_f16(
        &self,
        encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        allocator: &MetalAllocator,
        x: &BlockHandle,
        seq_len: u32,
        n_heads: u32,
        head_dim: u32,
        theta: f32,
        offset: u32,
    ) -> Result<()> {
        encoder.setComputePipelineState(&self.rope_neox_pipeline);

        unsafe {
            encoder.setBuffer_offset_atIndex(Some(x.metal_buffer(allocator)), x.offset_bytes, 0);

            encoder.setBytes_length_atIndex(
                NonNull::new_unchecked(&seq_len as *const u32 as *mut c_void),
                std::mem::size_of::<u32>(),
                1,
            );
            encoder.setBytes_length_atIndex(
                NonNull::new_unchecked(&n_heads as *const u32 as *mut c_void),
                std::mem::size_of::<u32>(),
                2,
            );
            encoder.setBytes_length_atIndex(
                NonNull::new_unchecked(&head_dim as *const u32 as *mut c_void),
                std::mem::size_of::<u32>(),
                3,
            );
            encoder.setBytes_length_atIndex(
                NonNull::new_unchecked(&theta as *const f32 as *mut c_void),
                std::mem::size_of::<f32>(),
                4,
            );
            encoder.setBytes_length_atIndex(
                NonNull::new_unchecked(&offset as *const u32 as *mut c_void),
                std::mem::size_of::<u32>(),
                5,
            );
        }

        let grid = MTLSize {
            width: seq_len as usize,
            height: n_heads as usize,
            depth: 1,
        };
        let threadgroup = MTLSize {
            width: 1,
            height: 1,
            depth: 1,
        };

        unsafe {
            encoder.dispatchThreads_threadsPerThreadgroup(grid, threadgroup);
        }

        Ok(())
    }

    pub fn rope_f32(
        &self,
        encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        allocator: &MetalAllocator,
        x: &BlockHandle,
        seq_len: u32,
        n_heads: u32,
        head_dim: u32,
        theta: f32,
        offset: u32,
    ) -> Result<()> {
        encoder.setComputePipelineState(&self.rope_f32_pipeline);

        unsafe {
            encoder.setBuffer_offset_atIndex(Some(x.metal_buffer(allocator)), x.offset_bytes, 0);

            encoder.setBytes_length_atIndex(
                NonNull::new_unchecked(&seq_len as *const u32 as *mut c_void),
                std::mem::size_of::<u32>(),
                1,
            );
            encoder.setBytes_length_atIndex(
                NonNull::new_unchecked(&n_heads as *const u32 as *mut c_void),
                std::mem::size_of::<u32>(),
                2,
            );
            encoder.setBytes_length_atIndex(
                NonNull::new_unchecked(&head_dim as *const u32 as *mut c_void),
                std::mem::size_of::<u32>(),
                3,
            );
            encoder.setBytes_length_atIndex(
                NonNull::new_unchecked(&theta as *const f32 as *mut c_void),
                std::mem::size_of::<f32>(),
                4,
            );
            encoder.setBytes_length_atIndex(
                NonNull::new_unchecked(&offset as *const u32 as *mut c_void),
                std::mem::size_of::<u32>(),
                5,
            );
        }

        let grid = MTLSize {
            width: seq_len as usize,
            height: n_heads as usize,
            depth: 1,
        };
        let threadgroup = MTLSize {
            width: 1,
            height: 1,
            depth: 1,
        };

        unsafe {
            encoder.dispatchThreads_threadsPerThreadgroup(grid, threadgroup);
        }

        Ok(())
    }

    pub fn rope_neox_f32(
        &self,
        encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        allocator: &MetalAllocator,
        x: &BlockHandle,
        seq_len: u32,
        n_heads: u32,
        head_dim: u32,
        theta: f32,
        offset: u32,
    ) -> Result<()> {
        encoder.setComputePipelineState(&self.rope_neox_f32_pipeline);

        unsafe {
            encoder.setBuffer_offset_atIndex(Some(x.metal_buffer(allocator)), x.offset_bytes, 0);

            encoder.setBytes_length_atIndex(
                NonNull::new_unchecked(&seq_len as *const u32 as *mut c_void),
                std::mem::size_of::<u32>(),
                1,
            );
            encoder.setBytes_length_atIndex(
                NonNull::new_unchecked(&n_heads as *const u32 as *mut c_void),
                std::mem::size_of::<u32>(),
                2,
            );
            encoder.setBytes_length_atIndex(
                NonNull::new_unchecked(&head_dim as *const u32 as *mut c_void),
                std::mem::size_of::<u32>(),
                3,
            );
            encoder.setBytes_length_atIndex(
                NonNull::new_unchecked(&theta as *const f32 as *mut c_void),
                std::mem::size_of::<f32>(),
                4,
            );
            encoder.setBytes_length_atIndex(
                NonNull::new_unchecked(&offset as *const u32 as *mut c_void),
                std::mem::size_of::<u32>(),
                5,
            );
        }

        let grid = MTLSize {
            width: seq_len as usize,
            height: n_heads as usize,
            depth: 1,
        };
        let threadgroup = MTLSize {
            width: 1,
            height: 1,
            depth: 1,
        };

        unsafe {
            encoder.dispatchThreads_threadsPerThreadgroup(grid, threadgroup);
        }

        Ok(())
    }

    pub fn swiglu_f16(
        &self,
        encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        allocator: &MetalAllocator,
        gate: &BlockHandle,
        up: &BlockHandle,
        output: &BlockHandle,
        num_elements: u32,
    ) -> Result<()> {
        encoder.setComputePipelineState(&self.swiglu_pipeline);

        unsafe {
            encoder.setBuffer_offset_atIndex(
                Some(gate.metal_buffer(allocator)),
                gate.offset_bytes,
                0,
            );
            encoder.setBuffer_offset_atIndex(Some(up.metal_buffer(allocator)), up.offset_bytes, 1);
            encoder.setBuffer_offset_atIndex(
                Some(output.metal_buffer(allocator)),
                output.offset_bytes,
                2,
            );

            encoder.setBytes_length_atIndex(
                NonNull::new_unchecked(&num_elements as *const u32 as *mut c_void),
                std::mem::size_of::<u32>(),
                3,
            );
        }

        let num_vectors = (num_elements as usize + 3) / 4;
        let grid = MTLSize {
            width: num_vectors,
            height: 1,
            depth: 1,
        };
        let threadgroup = MTLSize {
            width: 64.min(num_vectors).max(1),
            height: 1,
            depth: 1,
        };

        unsafe {
            encoder.dispatchThreads_threadsPerThreadgroup(grid, threadgroup);
        }

        Ok(())
    }

    pub fn swiglu_f32(
        &self,
        encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        allocator: &MetalAllocator,
        gate: &BlockHandle,
        up: &BlockHandle,
        output: &BlockHandle,
        num_elements: u32,
    ) -> Result<()> {
        encoder.setComputePipelineState(&self.swiglu_f32_pipeline);

        unsafe {
            encoder.setBuffer_offset_atIndex(
                Some(gate.metal_buffer(allocator)),
                gate.offset_bytes,
                0,
            );
            encoder.setBuffer_offset_atIndex(Some(up.metal_buffer(allocator)), up.offset_bytes, 1);
            encoder.setBuffer_offset_atIndex(
                Some(output.metal_buffer(allocator)),
                output.offset_bytes,
                2,
            );

            encoder.setBytes_length_atIndex(
                NonNull::new_unchecked(&num_elements as *const u32 as *mut c_void),
                std::mem::size_of::<u32>(),
                3,
            );
        }

        let num_vectors = (num_elements as usize + 3) / 4;
        let grid = MTLSize {
            width: num_vectors,
            height: 1,
            depth: 1,
        };
        let threadgroup = MTLSize {
            width: 64.min(num_vectors).max(1),
            height: 1,
            depth: 1,
        };

        unsafe {
            encoder.dispatchThreads_threadsPerThreadgroup(grid, threadgroup);
        }

        Ok(())
    }

    pub fn matmul_f16(
        &self,
        encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        allocator: &MetalAllocator,
        a: &BlockHandle,
        b: &BlockHandle,
        c: &BlockHandle,
        m: u32,
        n: u32,
        k: u32,
    ) -> Result<()> {
        encoder.setComputePipelineState(&self.matmul_pipeline);

        unsafe {
            encoder.setBuffer_offset_atIndex(Some(a.metal_buffer(allocator)), a.offset_bytes, 0);
            encoder.setBuffer_offset_atIndex(Some(b.metal_buffer(allocator)), b.offset_bytes, 1);
            encoder.setBuffer_offset_atIndex(Some(c.metal_buffer(allocator)), c.offset_bytes, 2);

            encoder.setBytes_length_atIndex(
                NonNull::new_unchecked(&m as *const u32 as *mut c_void),
                std::mem::size_of::<u32>(),
                3,
            );
            encoder.setBytes_length_atIndex(
                NonNull::new_unchecked(&n as *const u32 as *mut c_void),
                std::mem::size_of::<u32>(),
                4,
            );
            encoder.setBytes_length_atIndex(
                NonNull::new_unchecked(&k as *const u32 as *mut c_void),
                std::mem::size_of::<u32>(),
                5,
            );
        }

        let blocksize = 16usize;

        let grid = MTLSize {
            width: (n as usize + blocksize - 1) / blocksize,
            height: (m as usize + blocksize - 1) / blocksize,
            depth: 1,
        };

        let threadgroup = MTLSize {
            width: blocksize,
            height: blocksize,
            depth: 1,
        };

        unsafe {
            encoder.dispatchThreadgroups_threadsPerThreadgroup(grid, threadgroup);
            // No endEncoding, commit, or wait here
        }

        Ok(())
    }

    pub fn matmul_f32(
        &self,
        encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        allocator: &MetalAllocator,
        a: &BlockHandle,
        b: &BlockHandle,
        c: &BlockHandle,
        m: u32,
        n: u32,
        k: u32,
    ) -> Result<()> {
        encoder.setComputePipelineState(&self.matmul_f32_pipeline);

        unsafe {
            encoder.setBuffer_offset_atIndex(Some(a.metal_buffer(allocator)), a.offset_bytes, 0);
            encoder.setBuffer_offset_atIndex(Some(b.metal_buffer(allocator)), b.offset_bytes, 1);
            encoder.setBuffer_offset_atIndex(Some(c.metal_buffer(allocator)), c.offset_bytes, 2);

            encoder.setBytes_length_atIndex(
                NonNull::new_unchecked(&m as *const u32 as *mut c_void),
                std::mem::size_of::<u32>(),
                3,
            );
            encoder.setBytes_length_atIndex(
                NonNull::new_unchecked(&n as *const u32 as *mut c_void),
                std::mem::size_of::<u32>(),
                4,
            );
            encoder.setBytes_length_atIndex(
                NonNull::new_unchecked(&k as *const u32 as *mut c_void),
                std::mem::size_of::<u32>(),
                5,
            );
        }
        let block_size = 16;

        let threads_per_threadgroup = MTLSize {
            width: block_size as usize,
            height: block_size as usize,
            depth: 1,
        };

        let threadgroups_per_grid = MTLSize {
            width: ((n + block_size - 1) / block_size) as usize,
            height: ((m + block_size - 1) / block_size) as usize,
            depth: 1,
        };

        unsafe {
            encoder.dispatchThreadgroups_threadsPerThreadgroup(
                threadgroups_per_grid,
                threads_per_threadgroup,
            );
        }

        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn attention_qk_f16(
        &self,
        encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        allocator: &MetalAllocator,
        q: &BlockHandle,
        k_cache: &BlockHandle,
        scores: &BlockHandle,
        n_heads: u32,
        head_dim: u32,
        seq_len: u32,
        current_pos: u32,
    ) -> Result<()> {
        encoder.setComputePipelineState(&self.attention_qk_pipeline);

        unsafe {
            encoder.setBuffer_offset_atIndex(Some(q.metal_buffer(allocator)), q.offset_bytes, 0);
            encoder.setBuffer_offset_atIndex(
                Some(k_cache.metal_buffer(allocator)),
                k_cache.offset_bytes,
                1,
            );
            encoder.setBuffer_offset_atIndex(
                Some(scores.metal_buffer(allocator)),
                scores.offset_bytes,
                2,
            );

            encoder.setBytes_length_atIndex(
                NonNull::new_unchecked(&n_heads as *const u32 as *mut c_void),
                std::mem::size_of::<u32>(),
                3,
            );
            encoder.setBytes_length_atIndex(
                NonNull::new_unchecked(&head_dim as *const u32 as *mut c_void),
                std::mem::size_of::<u32>(),
                4,
            );
            encoder.setBytes_length_atIndex(
                NonNull::new_unchecked(&seq_len as *const u32 as *mut c_void),
                std::mem::size_of::<u32>(),
                5,
            );
            encoder.setBytes_length_atIndex(
                NonNull::new_unchecked(&current_pos as *const u32 as *mut c_void),
                std::mem::size_of::<u32>(),
                6,
            );
        }

        let grid = MTLSize {
            width: seq_len as usize,
            height: n_heads as usize,
            depth: 1,
        };
        let threadgroup = MTLSize {
            width: 1,
            height: 1,
            depth: 1,
        };
        unsafe {
            encoder.dispatchThreads_threadsPerThreadgroup(grid, threadgroup);
        }

        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn attention_pv_f16(
        &self,
        encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        allocator: &MetalAllocator,
        scores: &BlockHandle,
        v_cache: &BlockHandle,
        out: &BlockHandle,
        n_heads: u32,
        seq_len: u32,
        head_dim: u32,
        current_pos: u32,
    ) -> Result<()> {
        encoder.setComputePipelineState(&self.attention_pv_pipeline);

        unsafe {
            encoder.setBuffer_offset_atIndex(
                Some(scores.metal_buffer(allocator)),
                scores.offset_bytes,
                0,
            );
            encoder.setBuffer_offset_atIndex(
                Some(v_cache.metal_buffer(allocator)),
                v_cache.offset_bytes,
                1,
            );
            encoder.setBuffer_offset_atIndex(
                Some(out.metal_buffer(allocator)),
                out.offset_bytes,
                2,
            );

            encoder.setBytes_length_atIndex(
                NonNull::new_unchecked(&n_heads as *const u32 as *mut c_void),
                std::mem::size_of::<u32>(),
                3,
            );
            encoder.setBytes_length_atIndex(
                NonNull::new_unchecked(&seq_len as *const u32 as *mut c_void),
                std::mem::size_of::<u32>(),
                4,
            );
            encoder.setBytes_length_atIndex(
                NonNull::new_unchecked(&head_dim as *const u32 as *mut c_void),
                std::mem::size_of::<u32>(),
                5,
            );
            encoder.setBytes_length_atIndex(
                NonNull::new_unchecked(&current_pos as *const u32 as *mut c_void),
                std::mem::size_of::<u32>(),
                6,
            );
        }

        let threadgroup = MTLSize {
            width: 32,
            height: 1,
            depth: 1,
        };
        let grid = MTLSize {
            width: (n_heads * 32) as usize,
            height: 1,
            depth: 1,
        };

        unsafe {
            encoder.dispatchThreads_threadsPerThreadgroup(grid, threadgroup);
        }

        Ok(())
    }

    pub fn add_f32(
        &self,
        encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        allocator: &MetalAllocator,
        a: &BlockHandle,
        b: &BlockHandle,
        output: &BlockHandle,
        num_elements: u32,
    ) -> Result<()> {
        encoder.setComputePipelineState(&self.add_f32_pipeline);
        unsafe {
            encoder.setBuffer_offset_atIndex(Some(a.metal_buffer(allocator)), a.offset_bytes, 0);
            encoder.setBuffer_offset_atIndex(Some(b.metal_buffer(allocator)), b.offset_bytes, 1);
            encoder.setBuffer_offset_atIndex(
                Some(output.metal_buffer(allocator)),
                output.offset_bytes,
                2,
            );
            encoder.setBytes_length_atIndex(
                NonNull::new_unchecked(&num_elements as *const u32 as *mut c_void),
                std::mem::size_of::<u32>(),
                3,
            );
        }
        let grid = MTLSize {
            width: num_elements as usize,
            height: 1,
            depth: 1,
        };
        let threadgroup = MTLSize {
            width: 1,
            height: 1,
            depth: 1,
        };
        unsafe {
            encoder.dispatchThreads_threadsPerThreadgroup(grid, threadgroup);
        }
        Ok(())
    }

    pub fn attention_qk_f32(
        &self,
        encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        allocator: &MetalAllocator,
        q: &BlockHandle,
        k_cache: &BlockHandle,
        scores: &BlockHandle,
        n_heads: u32,
        n_kv_heads: u32,
        head_dim: u32,
        seq_len: u32,
        current_pos: u32,
    ) -> Result<()> {
        encoder.setComputePipelineState(&self.attention_qk_f32_pipeline);
        unsafe {
            encoder.setBuffer_offset_atIndex(Some(q.metal_buffer(allocator)), q.offset_bytes, 0);
            encoder.setBuffer_offset_atIndex(
                Some(k_cache.metal_buffer(allocator)),
                k_cache.offset_bytes,
                1,
            );
            encoder.setBuffer_offset_atIndex(
                Some(scores.metal_buffer(allocator)),
                scores.offset_bytes,
                2,
            );
            encoder.setBytes_length_atIndex(
                NonNull::new_unchecked(&n_heads as *const u32 as *mut c_void),
                4,
                3,
            );
            encoder.setBytes_length_atIndex(
                NonNull::new_unchecked(&n_kv_heads as *const u32 as *mut c_void),
                4,
                4,
            );
            encoder.setBytes_length_atIndex(
                NonNull::new_unchecked(&head_dim as *const u32 as *mut c_void),
                4,
                5,
            );
            encoder.setBytes_length_atIndex(
                NonNull::new_unchecked(&seq_len as *const u32 as *mut c_void),
                4,
                6,
            );
            encoder.setBytes_length_atIndex(
                NonNull::new_unchecked(&current_pos as *const u32 as *mut c_void),
                4,
                7,
            );
        }
        let grid = MTLSize {
            width: seq_len as usize,
            height: n_heads as usize,
            depth: 1,
        };
        let threadgroup = MTLSize {
            width: 1,
            height: 1,
            depth: 1,
        };
        unsafe {
            encoder.dispatchThreads_threadsPerThreadgroup(grid, threadgroup);
        }
        Ok(())
    }

    pub fn attention_pv_f32(
        &self,
        encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        allocator: &MetalAllocator,
        scores: &BlockHandle,
        v_cache: &BlockHandle,
        out: &BlockHandle,
        n_heads: u32,
        n_kv_heads: u32,
        seq_len: u32,
        head_dim: u32,
        current_pos: u32,
    ) -> Result<()> {
        encoder.setComputePipelineState(&self.attention_pv_f32_pipeline);
        unsafe {
            encoder.setBuffer_offset_atIndex(
                Some(scores.metal_buffer(allocator)),
                scores.offset_bytes,
                0,
            );
            encoder.setBuffer_offset_atIndex(
                Some(v_cache.metal_buffer(allocator)),
                v_cache.offset_bytes,
                1,
            );
            encoder.setBuffer_offset_atIndex(
                Some(out.metal_buffer(allocator)),
                out.offset_bytes,
                2,
            );
            encoder.setBytes_length_atIndex(
                NonNull::new_unchecked(&n_heads as *const u32 as *mut c_void),
                4,
                3,
            );
            encoder.setBytes_length_atIndex(
                NonNull::new_unchecked(&n_kv_heads as *const u32 as *mut c_void),
                4,
                4,
            );
            encoder.setBytes_length_atIndex(
                NonNull::new_unchecked(&seq_len as *const u32 as *mut c_void),
                4,
                5,
            );
            encoder.setBytes_length_atIndex(
                NonNull::new_unchecked(&head_dim as *const u32 as *mut c_void),
                4,
                6,
            );
            encoder.setBytes_length_atIndex(
                NonNull::new_unchecked(&current_pos as *const u32 as *mut c_void),
                4,
                7,
            );
        }
        let threadgroup = MTLSize {
            width: 32,
            height: 1,
            depth: 1,
        };
        let grid = MTLSize {
            width: (n_heads * 32) as usize,
            height: 1,
            depth: 1,
        };
        unsafe {
            encoder.dispatchThreads_threadsPerThreadgroup(grid, threadgroup);
        }
        Ok(())
    }

    pub fn add_f16(
        &self,
        encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        allocator: &MetalAllocator,
        a: &BlockHandle,
        b: &BlockHandle,
        c: &BlockHandle,
        num_elements: u32,
    ) -> Result<()> {
        encoder.setComputePipelineState(&self.add_f16_pipeline);

        unsafe {
            encoder.setBuffer_offset_atIndex(Some(a.metal_buffer(allocator)), a.offset_bytes, 0);
            encoder.setBuffer_offset_atIndex(Some(b.metal_buffer(allocator)), b.offset_bytes, 1);
            encoder.setBuffer_offset_atIndex(Some(c.metal_buffer(allocator)), c.offset_bytes, 2);
            encoder.setBytes_length_atIndex(
                NonNull::new_unchecked(&num_elements as *const u32 as *mut c_void),
                std::mem::size_of::<u32>(),
                3,
            );
        }

        let grid = MTLSize {
            width: num_elements as usize,
            height: 1,
            depth: 1,
        };
        let threadgroup = MTLSize {
            width: 64,
            height: 1,
            depth: 1,
        };
        unsafe {
            encoder.dispatchThreads_threadsPerThreadgroup(grid, threadgroup);
        }
        Ok(())
    }

    pub fn cache_write_f32(
        &self,
        encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        allocator: &MetalAllocator,
        src: &BlockHandle,
        cache: &BlockHandle,
        write_pos: u32,
        n_kv_heads: u32,
        head_dim: u32,
        write_len: u32,
    ) -> Result<()> {
        encoder.setComputePipelineState(&self.cache_write_f32_pipeline);
        unsafe {
            encoder.setBuffer_offset_atIndex(
                Some(src.metal_buffer(allocator)),
                src.offset_bytes,
                0,
            );
            encoder.setBuffer_offset_atIndex(
                Some(cache.metal_buffer(allocator)),
                cache.offset_bytes,
                1,
            );
            encoder.setBytes_length_atIndex(
                NonNull::new_unchecked(&write_pos as *const u32 as *mut c_void),
                4,
                2,
            );
            encoder.setBytes_length_atIndex(
                NonNull::new_unchecked(&n_kv_heads as *const u32 as *mut c_void),
                4,
                3,
            );
            encoder.setBytes_length_atIndex(
                NonNull::new_unchecked(&head_dim as *const u32 as *mut c_void),
                4,
                4,
            );
            encoder.setBytes_length_atIndex(
                NonNull::new_unchecked(&write_len as *const u32 as *mut c_void),
                4,
                5,
            );
        }
        let grid = MTLSize {
            width: write_len as usize,
            height: n_kv_heads as usize,
            depth: head_dim as usize,
        };
        let threadgroup = MTLSize {
            width: 1,
            height: 1,
            depth: 1,
        };
        unsafe {
            encoder.dispatchThreads_threadsPerThreadgroup(grid, threadgroup);
        }
        Ok(())
    }

    pub fn cache_write_f16(
        &self,
        encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        allocator: &MetalAllocator,
        src: &BlockHandle,
        cache: &BlockHandle,
        write_pos: u32,
        n_kv_heads: u32,
        head_dim: u32,
        write_len: u32,
    ) -> Result<()> {
        encoder.setComputePipelineState(&self.cache_write_f16_pipeline);
        unsafe {
            encoder.setBuffer_offset_atIndex(
                Some(src.metal_buffer(allocator)),
                src.offset_bytes,
                0,
            );
            encoder.setBuffer_offset_atIndex(
                Some(cache.metal_buffer(allocator)),
                cache.offset_bytes,
                1,
            );
            encoder.setBytes_length_atIndex(
                NonNull::new_unchecked(&write_pos as *const u32 as *mut c_void),
                4,
                2,
            );
            encoder.setBytes_length_atIndex(
                NonNull::new_unchecked(&n_kv_heads as *const u32 as *mut c_void),
                4,
                3,
            );
            encoder.setBytes_length_atIndex(
                NonNull::new_unchecked(&head_dim as *const u32 as *mut c_void),
                4,
                4,
            );
            encoder.setBytes_length_atIndex(
                NonNull::new_unchecked(&write_len as *const u32 as *mut c_void),
                4,
                5,
            );
        }
        let grid = MTLSize {
            width: write_len as usize,
            height: n_kv_heads as usize,
            depth: head_dim as usize,
        };
        let threadgroup = MTLSize {
            width: 1,
            height: 1,
            depth: 1,
        };
        unsafe {
            encoder.dispatchThreads_threadsPerThreadgroup(grid, threadgroup);
        }
        Ok(())
    }

    pub fn cache_write_f32_to_f16(
        &self,
        encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        allocator: &MetalAllocator,
        src: &BlockHandle,
        cache: &BlockHandle,
        write_pos: u32,
        n_kv_heads: u32,
        head_dim: u32,
        write_len: u32,
    ) -> Result<()> {
        encoder.setComputePipelineState(&self.cache_write_f32_to_f16_pipeline);
        unsafe {
            encoder.setBuffer_offset_atIndex(
                Some(src.metal_buffer(allocator)),
                src.offset_bytes,
                0,
            );
            encoder.setBuffer_offset_atIndex(
                Some(cache.metal_buffer(allocator)),
                cache.offset_bytes,
                1,
            );
            encoder.setBytes_length_atIndex(
                NonNull::new_unchecked(&write_pos as *const u32 as *mut c_void),
                4,
                2,
            );
            encoder.setBytes_length_atIndex(
                NonNull::new_unchecked(&n_kv_heads as *const u32 as *mut c_void),
                4,
                3,
            );
            encoder.setBytes_length_atIndex(
                NonNull::new_unchecked(&head_dim as *const u32 as *mut c_void),
                4,
                4,
            );
            encoder.setBytes_length_atIndex(
                NonNull::new_unchecked(&write_len as *const u32 as *mut c_void),
                4,
                5,
            );
        }
        let grid = MTLSize {
            width: write_len as usize,
            height: n_kv_heads as usize,
            depth: head_dim as usize,
        };
        let threadgroup = MTLSize {
            width: 1,
            height: 1,
            depth: 1,
        };
        unsafe {
            encoder.dispatchThreads_threadsPerThreadgroup(grid, threadgroup);
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_attention_decode(
        &self,
        pipeline: &ProtocolObject<dyn MTLComputePipelineState>,
        encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        allocator: &MetalAllocator,
        q: &BlockHandle,
        k_cache: &BlockHandle,
        v_cache: &BlockHandle,
        output: &BlockHandle,
        n_heads: u32,
        n_kv_heads: u32,
        head_dim: u32,
        cache_len: u32,
    ) -> Result<()> {
        encoder.setComputePipelineState(pipeline);

        unsafe {
            encoder.setBuffer_offset_atIndex(Some(q.metal_buffer(allocator)), q.offset_bytes, 0);
            encoder.setBuffer_offset_atIndex(
                Some(k_cache.metal_buffer(allocator)),
                k_cache.offset_bytes,
                1,
            );
            encoder.setBuffer_offset_atIndex(
                Some(v_cache.metal_buffer(allocator)),
                v_cache.offset_bytes,
                2,
            );
            encoder.setBuffer_offset_atIndex(
                Some(output.metal_buffer(allocator)),
                output.offset_bytes,
                3,
            );

            encoder.setBytes_length_atIndex(
                NonNull::new_unchecked(&n_heads as *const u32 as *mut c_void),
                std::mem::size_of::<u32>(),
                4,
            );
            encoder.setBytes_length_atIndex(
                NonNull::new_unchecked(&n_kv_heads as *const u32 as *mut c_void),
                std::mem::size_of::<u32>(),
                5,
            );
            encoder.setBytes_length_atIndex(
                NonNull::new_unchecked(&head_dim as *const u32 as *mut c_void),
                std::mem::size_of::<u32>(),
                6,
            );
            encoder.setBytes_length_atIndex(
                NonNull::new_unchecked(&cache_len as *const u32 as *mut c_void),
                std::mem::size_of::<u32>(),
                7,
            );
        }

        let grid = MTLSize {
            width: n_heads as usize,
            height: 1,
            depth: 1,
        };
        let threadgroup = MTLSize {
            width: 32,
            height: 1,
            depth: 1,
        };

        unsafe {
            encoder.dispatchThreadgroups_threadsPerThreadgroup(grid, threadgroup);
        }

        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn attention_decode_f16(
        &self,
        encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        allocator: &MetalAllocator,
        q: &BlockHandle,
        k_cache: &BlockHandle,
        v_cache: &BlockHandle,
        output: &BlockHandle,
        n_heads: u32,
        n_kv_heads: u32,
        head_dim: u32,
        cache_len: u32,
    ) -> Result<()> {
        self.dispatch_attention_decode(
            &self.attention_decode_f16_pipeline,
            encoder,
            allocator,
            q,
            k_cache,
            v_cache,
            output,
            n_heads,
            n_kv_heads,
            head_dim,
            cache_len,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn attention_decode_f32(
        &self,
        encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        allocator: &MetalAllocator,
        q: &BlockHandle,
        k_cache: &BlockHandle,
        v_cache: &BlockHandle,
        output: &BlockHandle,
        n_heads: u32,
        n_kv_heads: u32,
        head_dim: u32,
        cache_len: u32,
    ) -> Result<()> {
        self.dispatch_attention_decode(
            &self.attention_decode_f32_pipeline,
            encoder,
            allocator,
            q,
            k_cache,
            v_cache,
            output,
            n_heads,
            n_kv_heads,
            head_dim,
            cache_len,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn attention_decode_f32_kv_f16(
        &self,
        encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        allocator: &MetalAllocator,
        q: &BlockHandle,
        k_cache: &BlockHandle,
        v_cache: &BlockHandle,
        output: &BlockHandle,
        n_heads: u32,
        n_kv_heads: u32,
        head_dim: u32,
        cache_len: u32,
    ) -> Result<()> {
        self.dispatch_attention_decode(
            &self.attention_decode_f32_kv_f16_pipeline,
            encoder,
            allocator,
            q,
            k_cache,
            v_cache,
            output,
            n_heads,
            n_kv_heads,
            head_dim,
            cache_len,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_prefill_flash_attention(
        &self,
        pipeline: &ProtocolObject<dyn MTLComputePipelineState>,
        encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        allocator: &MetalAllocator,
        q: &BlockHandle,
        k: &BlockHandle,
        v: &BlockHandle,
        output: &BlockHandle,
        seq_len: u32,
        kv_len: u32,
        query_offset: u32,
        n_heads: u32,
        n_kv_heads: u32,
        scale: f32,
    ) -> Result<()> {
        encoder.setComputePipelineState(pipeline);
        unsafe {
            for (block, index) in [(q, 0), (k, 1), (v, 2), (output, 3)] {
                encoder.setBuffer_offset_atIndex(
                    Some(block.metal_buffer(allocator)),
                    block.offset_bytes,
                    index,
                );
            }
            for (value, index) in [
                (&seq_len, 4),
                (&kv_len, 5),
                (&query_offset, 6),
                (&n_heads, 7),
                (&n_kv_heads, 8),
            ] {
                encoder.setBytes_length_atIndex(
                    NonNull::new_unchecked(value as *const u32 as *mut c_void),
                    std::mem::size_of::<u32>(),
                    index,
                );
            }
            encoder.setBytes_length_atIndex(
                NonNull::new_unchecked(&scale as *const f32 as *mut c_void),
                std::mem::size_of::<f32>(),
                9,
            );
        }

        let grid = MTLSize {
            width: (seq_len as usize).div_ceil(8),
            height: n_heads as usize,
            depth: 1,
        };
        let threadgroup = MTLSize {
            width: 32,
            height: 1,
            depth: 1,
        };
        unsafe { encoder.dispatchThreadgroups_threadsPerThreadgroup(grid, threadgroup) };
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn prefill_flash_attention_f32_kv_f32(
        &self,
        encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        allocator: &MetalAllocator,
        q: &BlockHandle,
        k: &BlockHandle,
        v: &BlockHandle,
        output: &BlockHandle,
        seq_len: u32,
        kv_len: u32,
        query_offset: u32,
        n_heads: u32,
        n_kv_heads: u32,
        scale: f32,
    ) -> Result<()> {
        self.dispatch_prefill_flash_attention(
            &self.prefill_flash_attn_f32_kv_f32_pipeline,
            encoder,
            allocator,
            q,
            k,
            v,
            output,
            seq_len,
            kv_len,
            query_offset,
            n_heads,
            n_kv_heads,
            scale,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn prefill_flash_attention_f32_kv_f16(
        &self,
        encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        allocator: &MetalAllocator,
        q: &BlockHandle,
        k: &BlockHandle,
        v: &BlockHandle,
        output: &BlockHandle,
        seq_len: u32,
        kv_len: u32,
        query_offset: u32,
        n_heads: u32,
        n_kv_heads: u32,
        scale: f32,
    ) -> Result<()> {
        self.dispatch_prefill_flash_attention(
            &self.prefill_flash_attn_f32_kv_f16_pipeline,
            encoder,
            allocator,
            q,
            k,
            v,
            output,
            seq_len,
            kv_len,
            query_offset,
            n_heads,
            n_kv_heads,
            scale,
        )
    }

    pub fn add_rms_norm_f32(
        &self,
        encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        allocator: &MetalAllocator,
        x: &BlockHandle,
        residual: &BlockHandle,
        weight: &BlockHandle,
        norm_out: &BlockHandle,
        num_rows: u32,
        hidden: u32,
        eps: f32,
    ) -> Result<()> {
        encoder.setComputePipelineState(&self.add_rms_norm_f32_pipeline);

        unsafe {
            encoder.setBuffer_offset_atIndex(Some(x.metal_buffer(allocator)), x.offset_bytes, 0);
            encoder.setBuffer_offset_atIndex(
                Some(residual.metal_buffer(allocator)),
                residual.offset_bytes,
                1,
            );
            encoder.setBuffer_offset_atIndex(
                Some(weight.metal_buffer(allocator)),
                weight.offset_bytes,
                2,
            );
            encoder.setBuffer_offset_atIndex(
                Some(norm_out.metal_buffer(allocator)),
                norm_out.offset_bytes,
                3,
            );

            encoder.setBytes_length_atIndex(
                NonNull::new_unchecked(&hidden as *const u32 as *mut c_void),
                std::mem::size_of::<u32>(),
                4,
            );
            encoder.setBytes_length_atIndex(
                NonNull::new_unchecked(&eps as *const f32 as *mut c_void),
                std::mem::size_of::<f32>(),
                5,
            );
        }

        let grid = MTLSize {
            width: 1,
            height: num_rows as usize,
            depth: 1,
        };
        let threadgroup = MTLSize {
            width: 32,
            height: 1,
            depth: 1,
        };

        unsafe {
            encoder.dispatchThreadgroups_threadsPerThreadgroup(grid, threadgroup);
        }

        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn rope_cache_write_f32_to_f16(
        &self,
        encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        allocator: &MetalAllocator,
        src: &BlockHandle,
        k_cache: &BlockHandle,
        write_pos: u32,
        n_kv_heads: u32,
        head_dim: u32,
        write_len: u32,
        theta: f32,
        is_neox: bool,
    ) -> Result<()> {
        encoder.setComputePipelineState(&self.rope_cache_write_f32_to_f16_pipeline);

        let is_neox_u32 = if is_neox { 1u32 } else { 0u32 };

        unsafe {
            encoder.setBuffer_offset_atIndex(
                Some(src.metal_buffer(allocator)),
                src.offset_bytes,
                0,
            );
            encoder.setBuffer_offset_atIndex(
                Some(k_cache.metal_buffer(allocator)),
                k_cache.offset_bytes,
                1,
            );

            encoder.setBytes_length_atIndex(
                NonNull::new_unchecked(&write_pos as *const u32 as *mut c_void),
                std::mem::size_of::<u32>(),
                2,
            );
            encoder.setBytes_length_atIndex(
                NonNull::new_unchecked(&n_kv_heads as *const u32 as *mut c_void),
                std::mem::size_of::<u32>(),
                3,
            );
            encoder.setBytes_length_atIndex(
                NonNull::new_unchecked(&head_dim as *const u32 as *mut c_void),
                std::mem::size_of::<u32>(),
                4,
            );
            encoder.setBytes_length_atIndex(
                NonNull::new_unchecked(&write_len as *const u32 as *mut c_void),
                std::mem::size_of::<u32>(),
                5,
            );
            encoder.setBytes_length_atIndex(
                NonNull::new_unchecked(&theta as *const f32 as *mut c_void),
                std::mem::size_of::<f32>(),
                6,
            );
            encoder.setBytes_length_atIndex(
                NonNull::new_unchecked(&is_neox_u32 as *const u32 as *mut c_void),
                std::mem::size_of::<u32>(),
                7,
            );
        }

        let grid = MTLSize {
            width: write_len as usize,
            height: n_kv_heads as usize,
            depth: 1,
        };
        let threadgroup = MTLSize {
            width: 32,
            height: 1,
            depth: 1,
        };

        unsafe {
            encoder.dispatchThreadgroups_threadsPerThreadgroup(grid, threadgroup);
        }

        Ok(())
    }

    pub fn apply_penalties_f32(
        &self,
        encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        allocator: &MetalAllocator,
        logits: &BlockHandle,
        penalized_tokens: &[u32],
        penalty: f32,
        banned_tokens: &[u32],
        vocab_size: u32,
    ) -> Result<()> {
        let num_penalized = penalized_tokens.len() as u32;
        let num_banned = banned_tokens.len() as u32;
        let total_threads = (num_penalized + num_banned) as usize;
        if total_threads == 0 {
            return Ok(());
        }

        encoder.setComputePipelineState(&self.apply_penalties_f32_pipeline);

        let dummy: u32 = 0;
        let pen_ptr = if !penalized_tokens.is_empty() {
            penalized_tokens.as_ptr()
        } else {
            &dummy as *const u32
        };
        let pen_len = if !penalized_tokens.is_empty() {
            penalized_tokens.len() * std::mem::size_of::<u32>()
        } else {
            std::mem::size_of::<u32>()
        };

        let ban_ptr = if !banned_tokens.is_empty() {
            banned_tokens.as_ptr()
        } else {
            &dummy as *const u32
        };
        let ban_len = if !banned_tokens.is_empty() {
            banned_tokens.len() * std::mem::size_of::<u32>()
        } else {
            std::mem::size_of::<u32>()
        };

        unsafe {
            encoder.setBuffer_offset_atIndex(
                Some(logits.metal_buffer(allocator)),
                logits.offset_bytes,
                0,
            );
            encoder.setBytes_length_atIndex(
                NonNull::new_unchecked(pen_ptr as *mut c_void),
                pen_len,
                1,
            );
            encoder.setBytes_length_atIndex(
                NonNull::new_unchecked(&penalty as *const f32 as *mut c_void),
                std::mem::size_of::<f32>(),
                2,
            );
            encoder.setBytes_length_atIndex(
                NonNull::new_unchecked(&num_penalized as *const u32 as *mut c_void),
                std::mem::size_of::<u32>(),
                3,
            );
            encoder.setBytes_length_atIndex(
                NonNull::new_unchecked(ban_ptr as *mut c_void),
                ban_len,
                4,
            );
            encoder.setBytes_length_atIndex(
                NonNull::new_unchecked(&num_banned as *const u32 as *mut c_void),
                std::mem::size_of::<u32>(),
                5,
            );
            encoder.setBytes_length_atIndex(
                NonNull::new_unchecked(&vocab_size as *const u32 as *mut c_void),
                std::mem::size_of::<u32>(),
                6,
            );
        }

        let grid = MTLSize {
            width: total_threads,
            height: 1,
            depth: 1,
        };
        let threadgroup = MTLSize {
            width: total_threads.min(256),
            height: 1,
            depth: 1,
        };

        unsafe {
            encoder.dispatchThreads_threadsPerThreadgroup(grid, threadgroup);
        }

        Ok(())
    }

    pub fn argmax_f32(
        &self,
        encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        allocator: &MetalAllocator,
        logits: &BlockHandle,
        output_idx: &BlockHandle,
        num_rows: u32,
        vocab_size: u32,
    ) -> Result<()> {
        encoder.setComputePipelineState(&self.argmax_f32_pipeline);

        unsafe {
            encoder.setBuffer_offset_atIndex(
                Some(logits.metal_buffer(allocator)),
                logits.offset_bytes,
                0,
            );
            encoder.setBuffer_offset_atIndex(
                Some(output_idx.metal_buffer(allocator)),
                output_idx.offset_bytes,
                1,
            );
            encoder.setBytes_length_atIndex(
                NonNull::new_unchecked(&vocab_size as *const u32 as *mut c_void),
                std::mem::size_of::<u32>(),
                2,
            );
        }

        let grid = MTLSize {
            width: 1,
            height: num_rows as usize,
            depth: 1,
        };
        let threadgroup = MTLSize {
            width: 256,
            height: 1,
            depth: 1,
        };

        unsafe {
            encoder.dispatchThreadgroups_threadsPerThreadgroup(grid, threadgroup);
        }

        Ok(())
    }

    pub fn dequantize_q4_k_f32(
        &self,
        encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        allocator: &MetalAllocator,
        data: &BlockHandle,
        out: &BlockHandle,
        num_blocks: u32,
        numel: u32,
    ) -> Result<()> {
        encoder.setComputePipelineState(&self.dequantize_q4_k_pipeline);

        unsafe {
            encoder.setBuffer_offset_atIndex(
                Some(data.metal_buffer(allocator)),
                data.offset_bytes,
                0,
            );
            encoder.setBuffer_offset_atIndex(
                Some(out.metal_buffer(allocator)),
                out.offset_bytes,
                1,
            );
            encoder.setBytes_length_atIndex(
                NonNull::new_unchecked(&num_blocks as *const u32 as *mut c_void),
                std::mem::size_of::<u32>(),
                2,
            );
            encoder.setBytes_length_atIndex(
                NonNull::new_unchecked(&numel as *const u32 as *mut c_void),
                std::mem::size_of::<u32>(),
                3,
            );
        }

        let threads_per_group = 256usize.min(num_blocks as usize).max(1);
        let grid_size = MTLSize {
            width: num_blocks as usize,
            height: 1,
            depth: 1,
        };
        let group_size = MTLSize {
            width: threads_per_group,
            height: 1,
            depth: 1,
        };
        encoder.dispatchThreads_threadsPerThreadgroup(grid_size, group_size);

        Ok(())
    }

    pub fn dequantize_q6_k_f32(
        &self,
        encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        allocator: &MetalAllocator,
        data: &BlockHandle,
        out: &BlockHandle,
        num_blocks: u32,
        numel: u32,
    ) -> Result<()> {
        encoder.setComputePipelineState(&self.dequantize_q6_k_pipeline);

        unsafe {
            encoder.setBuffer_offset_atIndex(
                Some(data.metal_buffer(allocator)),
                data.offset_bytes,
                0,
            );
            encoder.setBuffer_offset_atIndex(
                Some(out.metal_buffer(allocator)),
                out.offset_bytes,
                1,
            );
            encoder.setBytes_length_atIndex(
                NonNull::new_unchecked(&num_blocks as *const u32 as *mut c_void),
                std::mem::size_of::<u32>(),
                2,
            );
            encoder.setBytes_length_atIndex(
                NonNull::new_unchecked(&numel as *const u32 as *mut c_void),
                std::mem::size_of::<u32>(),
                3,
            );
        }

        let threads_per_group = 256usize.min(num_blocks as usize).max(1);
        let grid_size = MTLSize {
            width: num_blocks as usize,
            height: 1,
            depth: 1,
        };
        let group_size = MTLSize {
            width: threads_per_group,
            height: 1,
            depth: 1,
        };
        encoder.dispatchThreads_threadsPerThreadgroup(grid_size, group_size);

        Ok(())
    }

    pub fn dequantize_q3_k_f32(
        &self,
        encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        allocator: &MetalAllocator,
        data: &BlockHandle,
        out: &BlockHandle,
        num_blocks: u32,
        numel: u32,
    ) -> Result<()> {
        encoder.setComputePipelineState(&self.dequantize_q3_k_pipeline);

        unsafe {
            encoder.setBuffer_offset_atIndex(
                Some(data.metal_buffer(allocator)),
                data.offset_bytes,
                0,
            );
            encoder.setBuffer_offset_atIndex(
                Some(out.metal_buffer(allocator)),
                out.offset_bytes,
                1,
            );
            encoder.setBytes_length_atIndex(
                NonNull::new_unchecked(&num_blocks as *const u32 as *mut c_void),
                std::mem::size_of::<u32>(),
                2,
            );
            encoder.setBytes_length_atIndex(
                NonNull::new_unchecked(&numel as *const u32 as *mut c_void),
                std::mem::size_of::<u32>(),
                3,
            );
        }

        let threads_per_group = 256usize.min(num_blocks as usize).max(1);
        let grid_size = MTLSize {
            width: num_blocks as usize,
            height: 1,
            depth: 1,
        };
        let group_size = MTLSize {
            width: threads_per_group,
            height: 1,
            depth: 1,
        };
        encoder.dispatchThreads_threadsPerThreadgroup(grid_size, group_size);

        Ok(())
    }

    pub fn dequantize_q2_k_f32(
        &self,
        encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        allocator: &MetalAllocator,
        data: &BlockHandle,
        out: &BlockHandle,
        num_blocks: u32,
        numel: u32,
    ) -> Result<()> {
        encoder.setComputePipelineState(&self.dequantize_q2_k_pipeline);

        unsafe {
            encoder.setBuffer_offset_atIndex(
                Some(data.metal_buffer(allocator)),
                data.offset_bytes,
                0,
            );
            encoder.setBuffer_offset_atIndex(
                Some(out.metal_buffer(allocator)),
                out.offset_bytes,
                1,
            );
            encoder.setBytes_length_atIndex(
                NonNull::new_unchecked(&num_blocks as *const u32 as *mut c_void),
                std::mem::size_of::<u32>(),
                2,
            );
            encoder.setBytes_length_atIndex(
                NonNull::new_unchecked(&numel as *const u32 as *mut c_void),
                std::mem::size_of::<u32>(),
                3,
            );
        }

        let threads_per_group = 256usize.min(num_blocks as usize).max(1);
        let grid_size = MTLSize {
            width: num_blocks as usize,
            height: 1,
            depth: 1,
        };
        let group_size = MTLSize {
            width: threads_per_group,
            height: 1,
            depth: 1,
        };
        encoder.dispatchThreads_threadsPerThreadgroup(grid_size, group_size);

        Ok(())
    }

    pub fn transpose_f32(
        &self,
        encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        allocator: &MetalAllocator,
        in_buf: &BlockHandle,
        out_buf: &BlockHandle,
        rows: u32,
        cols: u32,
    ) -> Result<()> {
        encoder.setComputePipelineState(&self.transpose_f32_pipeline);

        unsafe {
            encoder.setBuffer_offset_atIndex(
                Some(in_buf.metal_buffer(allocator)),
                in_buf.offset_bytes,
                0,
            );
            encoder.setBuffer_offset_atIndex(
                Some(out_buf.metal_buffer(allocator)),
                out_buf.offset_bytes,
                1,
            );
            encoder.setBytes_length_atIndex(
                NonNull::new_unchecked(&rows as *const u32 as *mut c_void),
                std::mem::size_of::<u32>(),
                2,
            );
            encoder.setBytes_length_atIndex(
                NonNull::new_unchecked(&cols as *const u32 as *mut c_void),
                std::mem::size_of::<u32>(),
                3,
            );
        }

        let grid_size = MTLSize {
            width: cols as usize,
            height: rows as usize,
            depth: 1,
        };
        let group_size = MTLSize {
            width: 16.min(cols as usize).max(1),
            height: 16.min(rows as usize).max(1),
            depth: 1,
        };
        encoder.dispatchThreads_threadsPerThreadgroup(grid_size, group_size);
        Ok(())
    }

    pub fn gemv_q4_k(
        &self,
        encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        allocator: &MetalAllocator,
        w: &BlockHandle,
        x: &BlockHandle,
        y: &BlockHandle,
        k: u32,
        n: u32,
        m: u32,
    ) -> Result<()> {
        encoder.setComputePipelineState(&self.gemv_q4_k_pipeline);

        unsafe {
            encoder.setBuffer_offset_atIndex(Some(w.metal_buffer(allocator)), w.offset_bytes, 0);
            encoder.setBuffer_offset_atIndex(Some(x.metal_buffer(allocator)), x.offset_bytes, 1);
            encoder.setBuffer_offset_atIndex(Some(y.metal_buffer(allocator)), y.offset_bytes, 2);

            encoder.setBytes_length_atIndex(
                NonNull::new_unchecked(&k as *const u32 as *mut c_void),
                std::mem::size_of::<u32>(),
                3,
            );
            encoder.setBytes_length_atIndex(
                NonNull::new_unchecked(&n as *const u32 as *mut c_void),
                std::mem::size_of::<u32>(),
                4,
            );
            encoder.setBytes_length_atIndex(
                NonNull::new_unchecked(&m as *const u32 as *mut c_void),
                std::mem::size_of::<u32>(),
                5,
            );
        }

        let threads_per_threadgroup = MTLSize {
            width: 32,
            height: 1,
            depth: 1,
        };
        let threadgroups_per_grid = MTLSize {
            width: n as usize,
            height: m as usize,
            depth: 1,
        };
        encoder.dispatchThreadgroups_threadsPerThreadgroup(
            threadgroups_per_grid,
            threads_per_threadgroup,
        );

        Ok(())
    }

    pub fn gemv_q6_k(
        &self,
        encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        allocator: &MetalAllocator,
        w: &BlockHandle,
        x: &BlockHandle,
        y: &BlockHandle,
        k: u32,
        n: u32,
        m: u32,
    ) -> Result<()> {
        encoder.setComputePipelineState(&self.gemv_q6_k_pipeline);

        unsafe {
            encoder.setBuffer_offset_atIndex(Some(w.metal_buffer(allocator)), w.offset_bytes, 0);
            encoder.setBuffer_offset_atIndex(Some(x.metal_buffer(allocator)), x.offset_bytes, 1);
            encoder.setBuffer_offset_atIndex(Some(y.metal_buffer(allocator)), y.offset_bytes, 2);

            encoder.setBytes_length_atIndex(
                NonNull::new_unchecked(&k as *const u32 as *mut c_void),
                std::mem::size_of::<u32>(),
                3,
            );
            encoder.setBytes_length_atIndex(
                NonNull::new_unchecked(&n as *const u32 as *mut c_void),
                std::mem::size_of::<u32>(),
                4,
            );
            encoder.setBytes_length_atIndex(
                NonNull::new_unchecked(&m as *const u32 as *mut c_void),
                std::mem::size_of::<u32>(),
                5,
            );
        }

        let threads_per_threadgroup = MTLSize {
            width: 32,
            height: 1,
            depth: 1,
        };
        let threadgroups_per_grid = MTLSize {
            width: n as usize,
            height: m as usize,
            depth: 1,
        };
        encoder.dispatchThreadgroups_threadsPerThreadgroup(
            threadgroups_per_grid,
            threads_per_threadgroup,
        );

        Ok(())
    }

    pub fn gemv_q8_0(
        &self,
        encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
        allocator: &MetalAllocator,
        w: &BlockHandle,
        x: &BlockHandle,
        y: &BlockHandle,
        k: u32,
        n: u32,
        m: u32,
    ) -> Result<()> {
        encoder.setComputePipelineState(&self.gemv_q8_0_pipeline);

        unsafe {
            encoder.setBuffer_offset_atIndex(Some(w.metal_buffer(allocator)), w.offset_bytes, 0);
            encoder.setBuffer_offset_atIndex(Some(x.metal_buffer(allocator)), x.offset_bytes, 1);
            encoder.setBuffer_offset_atIndex(Some(y.metal_buffer(allocator)), y.offset_bytes, 2);

            encoder.setBytes_length_atIndex(
                NonNull::new_unchecked(&k as *const u32 as *mut c_void),
                std::mem::size_of::<u32>(),
                3,
            );
            encoder.setBytes_length_atIndex(
                NonNull::new_unchecked(&n as *const u32 as *mut c_void),
                std::mem::size_of::<u32>(),
                4,
            );
            encoder.setBytes_length_atIndex(
                NonNull::new_unchecked(&m as *const u32 as *mut c_void),
                std::mem::size_of::<u32>(),
                5,
            );
        }

        let threads_per_threadgroup = MTLSize {
            width: 32,
            height: 1,
            depth: 1,
        };
        let threadgroups_per_grid = MTLSize {
            width: n as usize,
            height: m as usize,
            depth: 1,
        };
        encoder.dispatchThreadgroups_threadsPerThreadgroup(
            threadgroups_per_grid,
            threads_per_threadgroup,
        );

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metal::context::MetalContext;
    use crate::metal::device::MetalDevice;
    use half::f16;
    use objc2_metal::MTLCommandBuffer;

    fn setup() -> (MetalContext, MetalAllocator, MetalKernels) {
        let device = MetalDevice::system_default().unwrap();
        let ctx = MetalContext::new(device).unwrap();
        let alloc = MetalAllocator::new(&ctx, 64 * 1024 * 1024).unwrap();
        let kernels = MetalKernels::new(ctx.device.raw()).unwrap();
        (ctx, alloc, kernels)
    }

    fn rms_norm_ref(input: &[f32], weight: &[f32], eps: f32) -> Vec<f32> {
        let mean_sq = input.iter().map(|x| x * x).sum::<f32>() / input.len() as f32;
        let scale = 1.0 / (mean_sq + eps).sqrt();
        input
            .iter()
            .zip(weight.iter())
            .map(|(x, w)| x * scale * w)
            .collect()
    }

    fn rope_ref(
        input: &[f32],
        seq_len: usize,
        n_heads: usize,
        head_dim: usize,
        theta: f32,
    ) -> Vec<f32> {
        let mut out = input.to_vec();
        for pos in 0..seq_len {
            for head in 0..n_heads {
                let row = &mut out[(pos * n_heads + head) * head_dim..];
                for i in 0..head_dim / 2 {
                    let freq = 1.0f32 / theta.powf(2.0 * i as f32 / head_dim as f32);
                    let angle = pos as f32 * freq;
                    let (sin_a, cos_a) = angle.sin_cos();
                    let x0 = row[2 * i];
                    let x1 = row[2 * i + 1];
                    row[2 * i] = x0 * cos_a - x1 * sin_a;
                    row[2 * i + 1] = x0 * sin_a + x1 * cos_a;
                }
            }
        }
        out
    }

    fn swiglu_ref(gate: &[f32], up: &[f32]) -> Vec<f32> {
        gate.iter()
            .zip(up.iter())
            .map(|(&g, &u)| {
                let silu_gate = g * (1.0 / (1.0 + (-g).exp()));
                silu_gate * u
            })
            .collect()
    }

    fn matmul_ref(a: &[f16], b: &[f16], m: usize, n: usize, k: usize) -> Vec<f32> {
        let mut c = vec![0.0f32; m * n];
        for i in 0..m {
            for j in 0..n {
                let mut sum = 0.0f32;
                for p in 0..k {
                    sum += a[i * k + p].to_f32() * b[p * n + j].to_f32();
                }
                c[i * n + j] = sum;
            }
        }
        c
    }

    fn attention_qk_ref(
        q: &[f16],
        k_cache: &[f16],
        head_dim: usize,
        n_heads: usize,
        seq_len: usize,
    ) -> Vec<f32> {
        let mut scores = vec![0.0f32; n_heads * seq_len];
        let scale_fac = 1.0f32 / (head_dim as f32).sqrt();
        for h in 0..n_heads {
            for t in 0..seq_len {
                let mut sum = 0.0f32;
                for d in 0..head_dim {
                    let q_idx = h * head_dim + d;
                    let k_idx = t * (n_heads * head_dim) + h * head_dim + d;
                    sum += q[q_idx].to_f32() * k_cache[k_idx].to_f32();
                }
                scores[h * seq_len + t] = sum * scale_fac;
            }
        }
        scores
    }

    fn attention_pv_ref(
        scores: &[f16],
        v_cache: &[f16],
        head_dim: usize,
        n_heads: usize,
        seq_len: usize,
    ) -> Vec<f32> {
        let mut out = vec![0.0f32; n_heads * head_dim];
        for h in 0..n_heads {
            let mut max_val = f32::NEG_INFINITY;
            for t in 0..seq_len {
                let s = scores[h * seq_len + t].to_f32();
                if s > max_val {
                    max_val = s;
                }
            }
            let mut sum_exp = 0.0f32;
            let mut weights = vec![0.0f32; seq_len];
            for t in 0..seq_len {
                let e = (scores[h * seq_len + t].to_f32() - max_val).exp();
                sum_exp += e;
                weights[t] = e;
            }
            for t in 0..seq_len {
                weights[t] /= sum_exp;
            }
            for d in 0..head_dim {
                let mut acc = 0.0f32;
                for t in 0..seq_len {
                    acc += weights[t] * v_cache[(t * n_heads + h) * head_dim + d].to_f32();
                }
                out[h * head_dim + d] = acc;
            }
        }
        out
    }

    #[test]
    fn test_rms_norm_single_token() {
        let (ctx, mut alloc, kernels) = setup();
        let hidden = 8usize;
        let eps = 1e-5f32;

        let input_f32 = vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let weight_f32 = vec![1.0f32; hidden];

        let block_size = hidden * std::mem::size_of::<f16>();
        let in_block = alloc.alloc(block_size, 16).unwrap();
        let wt_block = alloc.alloc(block_size, 16).unwrap();
        let out_block = alloc.alloc(block_size, 16).unwrap();

        unsafe {
            let in_ptr = in_block.ptr as *mut f16;
            let wt_ptr = wt_block.ptr as *mut f16;
            for i in 0..hidden {
                in_ptr.add(i).write(f16::from_f32(input_f32[i]));
                wt_ptr.add(i).write(f16::from_f32(weight_f32[i]));
            }
        }

        let cmd_buf = ctx.command_buffer().unwrap();
        let encoder = cmd_buf
            .computeCommandEncoder()
            .expect("failed to create compute encoder");

        kernels
            .rms_norm_f16(
                &encoder,
                &alloc,
                &in_block,
                &wt_block,
                &out_block,
                1,
                hidden as u32,
                eps,
            )
            .unwrap();

        encoder.endEncoding();
        cmd_buf.commit();
        cmd_buf.waitUntilCompleted();

        let mut output_f32 = vec![0.0f32; hidden];
        unsafe {
            let out_ptr = out_block.ptr as *const f16;
            for i in 0..hidden {
                output_f32[i] = out_ptr.add(i).read().to_f32();
            }
        }

        let expected = rms_norm_ref(&input_f32, &weight_f32, eps);
        for i in 0..hidden {
            assert!((output_f32[i] - expected[i]).abs() < 1e-2);
        }
    }

    #[test]
    fn test_rms_norm_f32_execution() {
        let (ctx, mut alloc, kernels) = setup();
        let hidden = 8usize;
        let eps = 1e-5f32;

        let input_f32 = vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let weight_f32 = vec![1.0f32; hidden];

        let block_size = hidden * std::mem::size_of::<f32>();
        let in_block = alloc.alloc(block_size, 16).unwrap();
        let wt_block = alloc.alloc(block_size, 16).unwrap();
        let out_block = alloc.alloc(block_size, 16).unwrap();

        unsafe {
            let in_ptr = in_block.ptr as *mut f32;
            let wt_ptr = wt_block.ptr as *mut f32;
            for i in 0..hidden {
                in_ptr.add(i).write(input_f32[i]);
                wt_ptr.add(i).write(weight_f32[i]);
            }
        }

        let cmd_buf = ctx.command_buffer().unwrap();
        let encoder = cmd_buf
            .computeCommandEncoder()
            .expect("failed to create compute encoder");

        kernels
            .rms_norm_f32(
                &encoder,
                &alloc,
                &in_block,
                &wt_block,
                &out_block,
                1,
                hidden as u32,
                eps,
            )
            .unwrap();

        encoder.endEncoding();
        cmd_buf.commit();
        cmd_buf.waitUntilCompleted();

        let mut output_f32 = vec![0.0f32; hidden];
        unsafe {
            let out_ptr = out_block.ptr as *const f32;
            for i in 0..hidden {
                output_f32[i] = out_ptr.add(i).read();
            }
        }

        let expected = rms_norm_ref(&input_f32, &weight_f32, eps);
        for i in 0..hidden {
            assert!(
                (output_f32[i] - expected[i]).abs() < 1e-2,
                "index {}: got {}, want {}",
                i,
                output_f32[i],
                expected[i]
            );
        }
    }

    #[test]
    fn test_rms_norm_multi_token() {
        let (ctx, mut alloc, kernels) = setup();
        let hidden = 16usize;
        let num_tokens = 4usize;
        let eps = 1e-5f32;

        let input_f32: Vec<f32> = (0..num_tokens * hidden)
            .map(|i| (i as f32 + 1.0) * 0.1)
            .collect();
        let weight_f32 = vec![1.0f32; hidden];

        let block_size = num_tokens * hidden * std::mem::size_of::<f16>();
        let in_block = alloc.alloc(block_size, 16).unwrap();
        let wt_block = alloc
            .alloc(hidden * std::mem::size_of::<f16>(), 16)
            .unwrap();
        let out_block = alloc.alloc(block_size, 16).unwrap();

        unsafe {
            let in_ptr = in_block.ptr as *mut f16;
            let wt_ptr = wt_block.ptr as *mut f16;
            for i in 0..num_tokens * hidden {
                in_ptr.add(i).write(f16::from_f32(input_f32[i]));
            }
            for i in 0..hidden {
                wt_ptr.add(i).write(f16::from_f32(weight_f32[i]));
            }
        }

        let cmd_buf = ctx.command_buffer().unwrap();
        let encoder = cmd_buf
            .computeCommandEncoder()
            .expect("failed to create compute encoder");

        kernels
            .rms_norm_f16(
                &encoder,
                &alloc,
                &in_block,
                &wt_block,
                &out_block,
                num_tokens as u32,
                hidden as u32,
                eps,
            )
            .unwrap();

        encoder.endEncoding();
        cmd_buf.commit();
        cmd_buf.waitUntilCompleted();

        unsafe {
            let out_ptr = out_block.ptr as *const f16;
            for t in 0..num_tokens {
                let row_in: Vec<f32> = (0..hidden).map(|i| input_f32[t * hidden + i]).collect();
                let expected = rms_norm_ref(&row_in, &weight_f32, eps);
                for i in 0..hidden {
                    let got = out_ptr.add(t * hidden + i).read().to_f32();
                    assert!((got - expected[i]).abs() < 1e-2);
                }
            }
        }
    }

    #[test]
    fn test_rms_norm_weight_scaling() {
        let (ctx, mut alloc, kernels) = setup();
        let hidden = 4usize;
        let eps = 1e-5f32;

        let input_f32 = vec![1.0f32, 1.0, 1.0, 1.0];
        let weight_f32 = vec![2.0f32, 0.5, 1.0, 3.0];

        let block_size = hidden * std::mem::size_of::<f16>();
        let in_block = alloc.alloc(block_size, 16).unwrap();
        let wt_block = alloc.alloc(block_size, 16).unwrap();
        let out_block = alloc.alloc(block_size, 16).unwrap();

        unsafe {
            let in_ptr = in_block.ptr as *mut f16;
            let wt_ptr = wt_block.ptr as *mut f16;
            for i in 0..hidden {
                in_ptr.add(i).write(f16::from_f32(input_f32[i]));
                wt_ptr.add(i).write(f16::from_f32(weight_f32[i]));
            }
        }

        let cmd_buf = ctx.command_buffer().unwrap();
        let encoder = cmd_buf
            .computeCommandEncoder()
            .expect("failed to create compute encoder");

        kernels
            .rms_norm_f16(
                &encoder,
                &alloc,
                &in_block,
                &wt_block,
                &out_block,
                1,
                hidden as u32,
                eps,
            )
            .unwrap();

        encoder.endEncoding();
        cmd_buf.commit();
        cmd_buf.waitUntilCompleted();

        let expected = rms_norm_ref(&input_f32, &weight_f32, eps);
        unsafe {
            let out_ptr = out_block.ptr as *const f16;
            for i in 0..hidden {
                let got = out_ptr.add(i).read().to_f32();
                assert!((got - expected[i]).abs() < 1e-2);
            }
        }
    }

    #[test]
    fn test_rope_position_zero_is_identity() {
        let (ctx, mut alloc, kernels) = setup();
        let n_heads = 2usize;
        let head_dim = 8usize;
        let seq_len = 1usize;

        let input_f32: Vec<f32> = (0..seq_len * n_heads * head_dim)
            .map(|i| (i as f32 + 1.0) * 0.5)
            .collect();
        let block_size = input_f32.len() * std::mem::size_of::<f16>();
        let x_block = alloc.alloc(block_size, 16).unwrap();

        unsafe {
            let ptr = x_block.ptr as *mut f16;
            for i in 0..input_f32.len() {
                ptr.add(i).write(f16::from_f32(input_f32[i]));
            }
        }

        let cmd_buf = ctx.command_buffer().unwrap();
        let encoder = cmd_buf
            .computeCommandEncoder()
            .expect("failed to create compute encoder");

        kernels
            .rope_f16(
                &encoder,
                &alloc,
                &x_block,
                seq_len as u32,
                n_heads as u32,
                head_dim as u32,
                10000.0,
                0,
            )
            .unwrap();

        encoder.endEncoding();
        cmd_buf.commit();
        cmd_buf.waitUntilCompleted();

        unsafe {
            let ptr = x_block.ptr as *const f16;
            for i in 0..input_f32.len() {
                let got = ptr.add(i).read().to_f32();
                assert!((got - input_f32[i]).abs() < 1e-2);
            }
        }
    }

    #[test]
    fn test_rope_multi_token() {
        let (ctx, mut alloc, kernels) = setup();
        let n_heads = 2usize;
        let head_dim = 8usize;
        let seq_len = 4usize;

        let input_f32: Vec<f32> = (0..seq_len * n_heads * head_dim)
            .map(|i| (i as f32 + 1.0) * 0.1)
            .collect();
        let block_size = input_f32.len() * std::mem::size_of::<f16>();
        let x_block = alloc.alloc(block_size, 16).unwrap();

        unsafe {
            let ptr = x_block.ptr as *mut f16;
            for i in 0..input_f32.len() {
                ptr.add(i).write(f16::from_f32(input_f32[i]));
            }
        }

        let cmd_buf = ctx.command_buffer().unwrap();
        let encoder = cmd_buf
            .computeCommandEncoder()
            .expect("failed to create compute encoder");

        kernels
            .rope_f16(
                &encoder,
                &alloc,
                &x_block,
                seq_len as u32,
                n_heads as u32,
                head_dim as u32,
                10000.0,
                0,
            )
            .unwrap();

        encoder.endEncoding();
        cmd_buf.commit();
        cmd_buf.waitUntilCompleted();

        let expected = rope_ref(&input_f32, seq_len, n_heads, head_dim, 10000.0);
        unsafe {
            let ptr = x_block.ptr as *const f16;
            for i in 0..input_f32.len() {
                let got = ptr.add(i).read().to_f32();
                assert!((got - expected[i]).abs() < 1e-2);
            }
        }
    }

    #[test]
    fn test_rope_different_positions_differ() {
        let (ctx, mut alloc, kernels) = setup();
        let n_heads = 1usize;
        let head_dim = 8usize;
        let seq_len = 2usize;

        let input_f32 = vec![1.0f32; seq_len * n_heads * head_dim];
        let block_size = input_f32.len() * std::mem::size_of::<f16>();
        let x_block = alloc.alloc(block_size, 16).unwrap();

        unsafe {
            let ptr = x_block.ptr as *mut f16;
            for i in 0..input_f32.len() {
                ptr.add(i).write(f16::from_f32(input_f32[i]));
            }
        }

        let cmd_buf = ctx.command_buffer().unwrap();
        let encoder = cmd_buf
            .computeCommandEncoder()
            .expect("failed to create compute encoder");

        kernels
            .rope_f16(
                &encoder,
                &alloc,
                &x_block,
                seq_len as u32,
                n_heads as u32,
                head_dim as u32,
                10000.0,
                0,
            )
            .unwrap();

        encoder.endEncoding();
        cmd_buf.commit();
        cmd_buf.waitUntilCompleted();

        unsafe {
            let ptr = x_block.ptr as *const f16;
            let t0: Vec<f32> = (0..head_dim).map(|i| ptr.add(i).read().to_f32()).collect();
            let t1: Vec<f32> = (0..head_dim)
                .map(|i| ptr.add(head_dim + i).read().to_f32())
                .collect();
            assert_ne!(t0, t1);
        }
    }

    // --------------------------------------------------------------
    // SwiGLU Test
    // --------------------------------------------------------------

    #[test]
    fn test_swiglu_f16_execution() {
        let (ctx, mut alloc, kernels) = setup();
        let num_elements = 8usize;

        let gate_f32 = vec![1.0f32, -2.0, 3.0, -4.0, 0.0, 0.5, -0.5, 2.0];
        let up_f32 = vec![2.0f32, 1.5, -1.0, 2.0, 4.0, -2.0, 1.0, 0.5];

        let block_size = num_elements * std::mem::size_of::<f16>();
        let gate_block = alloc.alloc(block_size, 16).unwrap();
        let up_block = alloc.alloc(block_size, 16).unwrap();
        let out_block = alloc.alloc(block_size, 16).unwrap();

        unsafe {
            let gate_ptr = gate_block.ptr as *mut f16;
            let up_ptr = up_block.ptr as *mut f16;
            for i in 0..num_elements {
                gate_ptr.add(i).write(f16::from_f32(gate_f32[i]));
                up_ptr.add(i).write(f16::from_f32(up_f32[i]));
            }
        }

        let cmd_buf = ctx.command_buffer().unwrap();
        let encoder = cmd_buf
            .computeCommandEncoder()
            .expect("failed to create compute encoder");

        kernels
            .swiglu_f16(
                &encoder,
                &alloc,
                &gate_block,
                &up_block,
                &out_block,
                num_elements as u32,
            )
            .unwrap();

        encoder.endEncoding();
        cmd_buf.commit();
        cmd_buf.waitUntilCompleted();

        let mut output_f32 = vec![0.0f32; num_elements];
        unsafe {
            let out_ptr = out_block.ptr as *const f16;
            for i in 0..num_elements {
                output_f32[i] = out_ptr.add(i).read().to_f32();
            }
        }

        let expected = swiglu_ref(&gate_f32, &up_f32);
        for i in 0..num_elements {
            assert!((output_f32[i] - expected[i]).abs() < 1e-2);
        }
    }

    // --------------------------------------------------------------
    // MatMul Tests
    // --------------------------------------------------------------

    #[test]
    fn test_matmul_f32_execution() {
        let (ctx, mut alloc, kernels) = setup();

        let m = 64usize;
        let n = 64usize;
        let k = 64usize;

        let a_f16: Vec<f16> = (0..m * k)
            .map(|i| f16::from_f32((i % 10) as f32 * 0.1))
            .collect();
        let b_f16: Vec<f16> = (0..k * n)
            .map(|i| f16::from_f32((i % 10) as f32 * 0.1))
            .collect();
        let c_f16 = vec![f16::from_f32(0.0); m * n];

        let a_bytes = m * k * std::mem::size_of::<f16>();
        let b_bytes = k * n * std::mem::size_of::<f16>();
        let c_bytes = m * n * std::mem::size_of::<f16>();

        let a_block = alloc.alloc(a_bytes, 16).unwrap();
        let b_block = alloc.alloc(b_bytes, 16).unwrap();
        let c_block = alloc.alloc(c_bytes, 16).unwrap();

        unsafe {
            let a_ptr = a_block.ptr as *mut f16;
            let b_ptr = b_block.ptr as *mut f16;
            let c_ptr = c_block.ptr as *mut f16;

            for i in 0..m * k {
                a_ptr.add(i).write(a_f16[i]);
            }
            for i in 0..k * n {
                b_ptr.add(i).write(b_f16[i]);
            }
            for i in 0..m * n {
                c_ptr.add(i).write(c_f16[i]);
            }
        }

        let cmd_buf = ctx.command_buffer().unwrap();
        let encoder = cmd_buf
            .computeCommandEncoder()
            .expect("failed to create compute encoder");

        kernels
            .matmul_f16(
                &encoder, &alloc, &a_block, &b_block, &c_block, m as u32, n as u32, k as u32,
            )
            .unwrap();

        encoder.endEncoding();
        cmd_buf.commit();
        cmd_buf.waitUntilCompleted();

        let expected_c = matmul_ref(&a_f16, &b_f16, m, n, k);

        unsafe {
            let out_ptr = c_block.ptr as *const f16;
            for i in 0..m * n {
                let got = out_ptr.add(i).read().to_f32();
                assert!((got - expected_c[i]).abs() < 0.5);
            }
        }
    }

    #[test]
    fn test_matmul_non_multiple_of_blocksize() {
        let (ctx, mut alloc, kernels) = setup();
        let m = 17usize;
        let n = 17usize;
        let k = 17usize;

        let a_f16: Vec<f16> = (0..m * k)
            .map(|i| f16::from_f32((i % 10) as f32 * 0.1))
            .collect();
        let b_f16: Vec<f16> = (0..k * n)
            .map(|i| f16::from_f32((i % 10) as f32 * 0.1))
            .collect();
        let c_f16 = vec![f16::from_f32(0.0); m * n];

        let a_bytes = m * k * std::mem::size_of::<f16>();
        let b_bytes = k * n * std::mem::size_of::<f16>();
        let c_bytes = m * n * std::mem::size_of::<f16>();

        let a_block = alloc.alloc(a_bytes, 16).unwrap();
        let b_block = alloc.alloc(b_bytes, 16).unwrap();
        let c_block = alloc.alloc(c_bytes, 16).unwrap();

        unsafe {
            let a_ptr = a_block.ptr as *mut f16;
            let b_ptr = b_block.ptr as *mut f16;
            let c_ptr = c_block.ptr as *mut f16;

            for i in 0..m * k {
                a_ptr.add(i).write(a_f16[i]);
            }
            for i in 0..k * n {
                b_ptr.add(i).write(b_f16[i]);
            }
            for i in 0..m * n {
                c_ptr.add(i).write(c_f16[i]);
            }
        }

        let cmd_buf = ctx.command_buffer().unwrap();
        let encoder = cmd_buf
            .computeCommandEncoder()
            .expect("failed to create compute encoder");

        kernels
            .matmul_f16(
                &encoder, &alloc, &a_block, &b_block, &c_block, m as u32, n as u32, k as u32,
            )
            .unwrap();

        encoder.endEncoding();
        cmd_buf.commit();
        cmd_buf.waitUntilCompleted();

        let expected_c = matmul_ref(&a_f16, &b_f16, m, n, k);

        unsafe {
            let out_ptr = c_block.ptr as *const f16;
            for i in 0..m * n {
                let got = out_ptr.add(i).read().to_f32();
                assert!((got - expected_c[i]).abs() < 0.5);
            }
        }
    }

    // --------------------------------------------------------------
    // Attention Tests
    // --------------------------------------------------------------

    #[test]
    fn test_attention_qk_execution() {
        let (ctx, mut alloc, kernels) = setup();

        let head_dim = 64usize;
        let seq_len = 64usize;
        let n_heads = 64usize;
        let current_pos = 64usize;

        let q_f16: Vec<f16> = (0..(n_heads * head_dim))
            .map(|i| f16::from_f32((i % 10) as f32 * 0.1))
            .collect();
        let k_f16: Vec<f16> = (0..(seq_len * n_heads * head_dim))
            .map(|i| f16::from_f32((i % 10) as f32 * 0.1))
            .collect();
        let scores_f16: Vec<f16> = vec![f16::from_f32(0.0); seq_len * n_heads];

        let q_block = alloc.alloc(n_heads * head_dim * 2, 16).unwrap();
        let k_block = alloc.alloc(seq_len * n_heads * head_dim * 2, 16).unwrap();
        let scores_block = alloc.alloc(seq_len * n_heads * 2, 16).unwrap();

        unsafe {
            std::ptr::copy_nonoverlapping(q_f16.as_ptr(), q_block.ptr as *mut f16, q_f16.len());
            std::ptr::copy_nonoverlapping(k_f16.as_ptr(), k_block.ptr as *mut f16, k_f16.len());
            std::ptr::copy_nonoverlapping(
                scores_f16.as_ptr(),
                scores_block.ptr as *mut f16,
                scores_f16.len(),
            );
        }

        let cmd_buf = ctx.command_buffer().unwrap();
        let encoder = cmd_buf
            .computeCommandEncoder()
            .expect("failed to create compute encoder");

        kernels
            .attention_qk_f16(
                &encoder,
                &alloc,
                &q_block,
                &k_block,
                &scores_block,
                n_heads as u32,
                head_dim as u32,
                seq_len as u32,
                current_pos as u32,
            )
            .unwrap();

        encoder.endEncoding();
        cmd_buf.commit();
        cmd_buf.waitUntilCompleted();

        let expected_score = attention_qk_ref(&q_f16, &k_f16, head_dim, n_heads, seq_len);

        unsafe {
            let out_ptr = scores_block.ptr as *const f16;
            for i in 0..(seq_len * n_heads) {
                let got = out_ptr.add(i).read().to_f32();
                assert!((got - expected_score[i]).abs() < 0.5);
            }
        }
    }

    #[test]
    fn test_attention_pv_execution() {
        let (ctx, mut alloc, kernels) = setup();

        let head_dim = 64usize;
        let seq_len = 64usize;
        let n_heads = 12usize;
        let current_pos = 63usize;

        let scores_f16: Vec<f16> = (0..(n_heads * seq_len))
            .map(|i| f16::from_f32((i % 10) as f32 * 0.1))
            .collect();
        let v_f16: Vec<f16> = (0..(seq_len * n_heads * head_dim))
            .map(|i| f16::from_f32((i % 5) as f32 * 0.1))
            .collect();
        let out_f16 = vec![f16::from_f32(0.0); n_heads * head_dim];

        let scores_block = alloc.alloc(n_heads * seq_len * 2, 16).unwrap();
        let v_block = alloc.alloc(seq_len * n_heads * head_dim * 2, 16).unwrap();
        let out_block = alloc.alloc(n_heads * head_dim * 2, 16).unwrap();

        unsafe {
            std::ptr::copy_nonoverlapping(
                scores_f16.as_ptr(),
                scores_block.ptr as *mut f16,
                scores_f16.len(),
            );
            std::ptr::copy_nonoverlapping(v_f16.as_ptr(), v_block.ptr as *mut f16, v_f16.len());
            std::ptr::copy_nonoverlapping(
                out_f16.as_ptr(),
                out_block.ptr as *mut f16,
                out_f16.len(),
            );
        }

        let cmd_buf = ctx.command_buffer().unwrap();
        let encoder = cmd_buf
            .computeCommandEncoder()
            .expect("failed to create compute encoder");

        kernels
            .attention_pv_f16(
                &encoder,
                &alloc,
                &scores_block,
                &v_block,
                &out_block,
                n_heads as u32,
                seq_len as u32,
                head_dim as u32,
                current_pos as u32,
            )
            .unwrap();

        encoder.endEncoding();
        cmd_buf.commit();
        cmd_buf.waitUntilCompleted();

        let expected_out = attention_pv_ref(&scores_f16, &v_f16, head_dim, n_heads, seq_len);

        unsafe {
            let out_ptr = out_block.ptr as *const f16;
            for i in 0..(n_heads * head_dim) {
                let got = out_ptr.add(i).read().to_f32();
                assert!((got - expected_out[i]).abs() < 0.05);
            }
        }
    }

    // --------------------------------------------------------------
    // Reference / Ground Truth Tests (unchanged – no Metal calls)
    // --------------------------------------------------------------

    #[test]
    fn test_rope_ref_matches_llama_cpp_ground_truth() {
        let head_dim = 8usize;
        let seq_len = 2usize;
        let n_heads = 1usize;
        let mut input = vec![0.0f32; seq_len * n_heads * head_dim];
        input[head_dim] = 0.4288;
        input[head_dim + 1] = -0.2099;

        let out = rope_ref(&input, seq_len, n_heads, head_dim, 500000.0);

        assert!(
            (out[head_dim] - 0.4083).abs() < 1e-3,
            "channel 0 @ pos 1: got {}, want 0.4083",
            out[head_dim]
        );
        assert!(
            (out[head_dim + 1] - 0.2474).abs() < 1e-3,
            "channel 1 @ pos 1: got {}, want 0.2474",
            out[head_dim + 1]
        );
    }

    #[test]
    fn test_rope_f16_kernel_matches_llama_cpp_ground_truth() {
        let (ctx, mut alloc, kernels) = setup();
        let n_heads = 1usize;
        let head_dim = 8usize;
        let seq_len = 2usize;

        let mut input_f32 = vec![0.0f32; seq_len * n_heads * head_dim];
        input_f32[head_dim] = 0.4288;
        input_f32[head_dim + 1] = -0.2099;

        let block_size = input_f32.len() * std::mem::size_of::<f16>();
        let x_block = alloc.alloc(block_size, 16).unwrap();
        unsafe {
            let ptr = x_block.ptr as *mut f16;
            for i in 0..input_f32.len() {
                ptr.add(i).write(f16::from_f32(input_f32[i]));
            }
        }

        let cmd_buf = ctx.command_buffer().unwrap();
        let encoder = cmd_buf
            .computeCommandEncoder()
            .expect("failed to create compute encoder");

        kernels
            .rope_f16(
                &encoder,
                &alloc,
                &x_block,
                seq_len as u32,
                n_heads as u32,
                head_dim as u32,
                500000.0,
                0,
            )
            .unwrap();

        encoder.endEncoding();
        cmd_buf.commit();
        cmd_buf.waitUntilCompleted();

        unsafe {
            let ptr = x_block.ptr as *const f16;
            let got0 = ptr.add(head_dim).read().to_f32();
            let got1 = ptr.add(head_dim + 1).read().to_f32();
            assert!(
                (got0 - 0.4083).abs() < 1e-2,
                "channel 0 @ pos 1: got {}, want 0.4083",
                got0
            );
            assert!(
                (got1 - 0.2474).abs() < 1e-2,
                "channel 1 @ pos 1: got {}, want 0.2474",
                got1
            );
        }
    }

    #[test]
    fn test_gemv_q4_k_execution() {
        let (ctx, mut alloc, kernels) = setup();
        let k = 256u32;
        let n = 4u32;
        let m = 1u32;

        let num_blocks = (n * (k / 256)) as usize;
        let w_bytes_len = num_blocks * 144;
        let mut w_bytes = vec![0u8; w_bytes_len];

        // Fill with valid Q4_K blocks: d = 1.0 (0x3C00), scales[0]=1, qs=0x55
        for b in 0..num_blocks {
            let base = b * 144;
            w_bytes[base] = 0x00;
            w_bytes[base + 1] = 0x3C; // d = 1.0
            w_bytes[base + 4] = 0x01; // scale 0
            for i in 16..144 {
                w_bytes[base + i] = 0x21; // nibble 1 = 1, nibble 2 = 2
            }
        }

        // Dequantize on CPU as reference
        let w_dequant = crate::weights::quantize::dequantize(
            &w_bytes,
            crate::weights::gguf::GgufDType::Q4_K,
            (n * k) as usize,
        );

        let mut x_vals = vec![0.0f32; (m * k) as usize];
        for i in 0..x_vals.len() {
            x_vals[i] = (i as f32) * 0.01;
        }

        // CPU reference GEMV: y[row] = sum_j (w[row, j] * x[j])
        let mut y_ref = vec![0.0f32; (m * n) as usize];
        for r in 0..n as usize {
            let mut sum = 0.0f32;
            for j in 0..k as usize {
                sum += w_dequant[r * (k as usize) + j] * x_vals[j];
            }
            y_ref[r] = sum;
        }

        let w_block = alloc.alloc(w_bytes_len, 256).unwrap();
        let x_block = alloc.alloc(x_vals.len() * 4, 256).unwrap();
        let y_block = alloc.alloc(y_ref.len() * 4, 256).unwrap();

        unsafe {
            std::ptr::copy_nonoverlapping(w_bytes.as_ptr(), w_block.ptr, w_bytes_len);
            std::ptr::copy_nonoverlapping(
                x_vals.as_ptr() as *const u8,
                x_block.ptr,
                x_vals.len() * 4,
            );
        }

        let cmd_buf = ctx.command_buffer().unwrap();
        let encoder = cmd_buf.computeCommandEncoder().unwrap();
        kernels
            .gemv_q4_k(&encoder, &alloc, &w_block, &x_block, &y_block, k, n, m)
            .unwrap();
        encoder.endEncoding();
        cmd_buf.commit();
        cmd_buf.waitUntilCompleted();

        let mut y_got = vec![0.0f32; (m * n) as usize];
        unsafe {
            std::ptr::copy_nonoverlapping(
                y_block.ptr,
                y_got.as_mut_ptr() as *mut u8,
                y_ref.len() * 4,
            );
        }

        for r in 0..n as usize {
            let diff = (y_got[r] - y_ref[r]).abs();
            assert!(
                diff < 1e-2,
                "GEMV Q4_K mismatch at row {}: got {}, want {}, diff {}",
                r,
                y_got[r],
                y_ref[r],
                diff
            );
        }
    }

    #[test]
    fn test_gemv_q6_k_execution() {
        let (ctx, mut alloc, kernels) = setup();
        let k = 256u32;
        let n = 4u32;
        let m = 1u32;

        let num_blocks = (n * (k / 256)) as usize;
        let w_bytes_len = num_blocks * 210;
        let mut w_bytes = vec![0u8; w_bytes_len];

        // Fill with valid Q6_K blocks: d = 1.0 (0x3C00) at 208..209
        for b in 0..num_blocks {
            let base = b * 210;
            w_bytes[base + 208] = 0x00;
            w_bytes[base + 209] = 0x3C; // d = 1.0
                                        // scales: set scale 0 to 1
            w_bytes[base + 192] = 1;
            for i in 0..128 {
                w_bytes[base + i] = 0x22;
            }
        }

        let w_dequant = crate::weights::quantize::dequantize(
            &w_bytes,
            crate::weights::gguf::GgufDType::Q6_K,
            (n * k) as usize,
        );

        let mut x_vals = vec![0.0f32; (m * k) as usize];
        for i in 0..x_vals.len() {
            x_vals[i] = (i as f32) * 0.01;
        }

        let mut y_ref = vec![0.0f32; (m * n) as usize];
        for r in 0..n as usize {
            let mut sum = 0.0f32;
            for j in 0..k as usize {
                sum += w_dequant[r * (k as usize) + j] * x_vals[j];
            }
            y_ref[r] = sum;
        }

        let w_block = alloc.alloc(w_bytes_len, 256).unwrap();
        let x_block = alloc.alloc(x_vals.len() * 4, 256).unwrap();
        let y_block = alloc.alloc(y_ref.len() * 4, 256).unwrap();

        unsafe {
            std::ptr::copy_nonoverlapping(w_bytes.as_ptr(), w_block.ptr, w_bytes_len);
            std::ptr::copy_nonoverlapping(
                x_vals.as_ptr() as *const u8,
                x_block.ptr,
                x_vals.len() * 4,
            );
        }

        let cmd_buf = ctx.command_buffer().unwrap();
        let encoder = cmd_buf.computeCommandEncoder().unwrap();
        kernels
            .gemv_q6_k(&encoder, &alloc, &w_block, &x_block, &y_block, k, n, m)
            .unwrap();
        encoder.endEncoding();
        cmd_buf.commit();
        cmd_buf.waitUntilCompleted();

        let mut y_got = vec![0.0f32; (m * n) as usize];
        unsafe {
            std::ptr::copy_nonoverlapping(
                y_block.ptr,
                y_got.as_mut_ptr() as *mut u8,
                y_ref.len() * 4,
            );
        }

        for r in 0..n as usize {
            let diff = (y_got[r] - y_ref[r]).abs();
            assert!(
                diff < 1e-2,
                "GEMV Q6_K mismatch at row {}: got {}, want {}, diff {}",
                r,
                y_got[r],
                y_ref[r],
                diff
            );
        }
    }

    #[test]
    fn test_gemv_q8_0_execution() {
        let (ctx, mut alloc, kernels) = setup();
        let k = 32u32;
        let n = 4u32;
        let m = 1u32;

        let num_blocks = (n * (k / 32)) as usize;
        let w_bytes_len = num_blocks * 34;
        let mut w_bytes = vec![0u8; w_bytes_len];

        // Fill with valid Q8_0 blocks: d = 1.0 (0x3C00) at 0..1, qs = 2
        for b in 0..num_blocks {
            let base = b * 34;
            w_bytes[base] = 0x00;
            w_bytes[base + 1] = 0x3C; // d = 1.0
            for i in 2..34 {
                w_bytes[base + i] = 2; // q = 2
            }
        }

        let w_dequant = crate::weights::quantize::dequantize(
            &w_bytes,
            crate::weights::gguf::GgufDType::Q8_0,
            (n * k) as usize,
        );

        let mut x_vals = vec![0.0f32; (m * k) as usize];
        for i in 0..x_vals.len() {
            x_vals[i] = (i as f32) * 0.05;
        }

        let mut y_ref = vec![0.0f32; (m * n) as usize];
        for r in 0..n as usize {
            let mut sum = 0.0f32;
            for j in 0..k as usize {
                sum += w_dequant[r * (k as usize) + j] * x_vals[j];
            }
            y_ref[r] = sum;
        }

        let w_block = alloc.alloc(w_bytes_len, 256).unwrap();
        let x_block = alloc.alloc(x_vals.len() * 4, 256).unwrap();
        let y_block = alloc.alloc(y_ref.len() * 4, 256).unwrap();

        unsafe {
            std::ptr::copy_nonoverlapping(w_bytes.as_ptr(), w_block.ptr, w_bytes_len);
            std::ptr::copy_nonoverlapping(
                x_vals.as_ptr() as *const u8,
                x_block.ptr,
                x_vals.len() * 4,
            );
        }

        let cmd_buf = ctx.command_buffer().unwrap();
        let encoder = cmd_buf.computeCommandEncoder().unwrap();
        kernels
            .gemv_q8_0(&encoder, &alloc, &w_block, &x_block, &y_block, k, n, m)
            .unwrap();
        encoder.endEncoding();
        cmd_buf.commit();
        cmd_buf.waitUntilCompleted();

        let mut y_got = vec![0.0f32; (m * n) as usize];
        unsafe {
            std::ptr::copy_nonoverlapping(
                y_block.ptr,
                y_got.as_mut_ptr() as *mut u8,
                y_ref.len() * 4,
            );
        }

        for r in 0..n as usize {
            let diff = (y_got[r] - y_ref[r]).abs();
            assert!(
                diff < 1e-2,
                "GEMV Q8_0 mismatch at row {}: got {}, want {}, diff {}",
                r,
                y_got[r],
                y_ref[r],
                diff
            );
        }
    }

    fn attention_decode_cpu_ref(
        q: &[f32],
        k_cache: &[f32],
        v_cache: &[f32],
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        cache_len: usize,
    ) -> Vec<f32> {
        let repeat_factor = n_heads / n_kv_heads;
        let kv_stride = n_kv_heads * head_dim;
        let scale = 1.0f32 / (head_dim as f32).sqrt();
        let mut out = vec![0.0f32; n_heads * head_dim];

        for h in 0..n_heads {
            let kv_head = h / repeat_factor;
            let mut scores = vec![0.0f32; cache_len];
            let mut max_score = f32::NEG_INFINITY;

            for t in 0..cache_len {
                let base_kv = t * kv_stride + kv_head * head_dim;
                let mut dot = 0.0f32;
                for d in 0..head_dim {
                    dot += q[h * head_dim + d] * k_cache[base_kv + d];
                }
                let s = dot * scale;
                scores[t] = s;
                if s > max_score {
                    max_score = s;
                }
            }

            let mut sum_exp = 0.0f32;
            let mut weights = vec![0.0f32; cache_len];
            for t in 0..cache_len {
                let w = (scores[t] - max_score).exp();
                weights[t] = w;
                sum_exp += w;
            }

            for d in 0..head_dim {
                let mut acc = 0.0f32;
                for t in 0..cache_len {
                    let base_kv = t * kv_stride + kv_head * head_dim;
                    acc += (weights[t] / sum_exp) * v_cache[base_kv + d];
                }
                out[h * head_dim + d] = acc;
            }
        }
        out
    }

    #[test]
    fn test_attention_decode_f32_execution() {
        let (ctx, mut alloc, kernels) = setup();

        let n_heads = 16usize;
        let n_kv_heads = 8usize;
        let head_dim = 64usize;
        let cache_len = 32usize;

        let mut q = vec![0.0f32; n_heads * head_dim];
        for (i, val) in q.iter_mut().enumerate() {
            *val = ((i as f32) * 0.03).sin() * 0.5;
        }

        let mut k_cache = vec![0.0f32; cache_len * n_kv_heads * head_dim];
        let mut v_cache = vec![0.0f32; cache_len * n_kv_heads * head_dim];
        for (i, val) in k_cache.iter_mut().enumerate() {
            *val = ((i as f32) * 0.07).cos() * 0.5;
        }
        for (i, val) in v_cache.iter_mut().enumerate() {
            *val = ((i as f32) * 0.05).sin() * 0.5;
        }

        let expected = attention_decode_cpu_ref(
            &q, &k_cache, &v_cache, n_heads, n_kv_heads, head_dim, cache_len,
        );

        let q_block = alloc.alloc(q.len() * 4, 256).unwrap();
        let k_block = alloc.alloc(k_cache.len() * 4, 256).unwrap();
        let v_block = alloc.alloc(v_cache.len() * 4, 256).unwrap();
        let out_block = alloc.alloc(expected.len() * 4, 256).unwrap();

        unsafe {
            std::ptr::copy_nonoverlapping(q.as_ptr() as *const u8, q_block.ptr, q.len() * 4);
            std::ptr::copy_nonoverlapping(
                k_cache.as_ptr() as *const u8,
                k_block.ptr,
                k_cache.len() * 4,
            );
            std::ptr::copy_nonoverlapping(
                v_cache.as_ptr() as *const u8,
                v_block.ptr,
                v_cache.len() * 4,
            );
        }

        let cmd_buf = ctx.command_buffer().unwrap();
        let encoder = cmd_buf.computeCommandEncoder().unwrap();
        kernels
            .attention_decode_f32(
                &encoder,
                &alloc,
                &q_block,
                &k_block,
                &v_block,
                &out_block,
                n_heads as u32,
                n_kv_heads as u32,
                head_dim as u32,
                cache_len as u32,
            )
            .unwrap();
        encoder.endEncoding();
        cmd_buf.commit();
        cmd_buf.waitUntilCompleted();

        let mut got = vec![0.0f32; expected.len()];
        unsafe {
            std::ptr::copy_nonoverlapping(
                out_block.ptr,
                got.as_mut_ptr() as *mut u8,
                expected.len() * 4,
            );
        }

        for i in 0..expected.len() {
            let diff = (got[i] - expected[i]).abs();
            assert!(
                diff < 1e-4,
                "attention_decode_f32 mismatch at {}: got {}, want {}, diff {}",
                i,
                got[i],
                expected[i],
                diff
            );
        }
    }

    #[test]
    fn test_attention_decode_f32_kv_f16_execution() {
        let (ctx, mut alloc, kernels) = setup();

        let n_heads = 16usize;
        let n_kv_heads = 8usize;
        let head_dim = 64usize;
        let cache_len = 32usize;

        let mut q = vec![0.0f32; n_heads * head_dim];
        for (i, val) in q.iter_mut().enumerate() {
            *val = ((i as f32) * 0.03).sin() * 0.5;
        }

        let mut k_f32 = vec![0.0f32; cache_len * n_kv_heads * head_dim];
        let mut v_f32 = vec![0.0f32; cache_len * n_kv_heads * head_dim];
        let mut k_f16 = vec![f16::ZERO; cache_len * n_kv_heads * head_dim];
        let mut v_f16 = vec![f16::ZERO; cache_len * n_kv_heads * head_dim];

        for (i, val) in k_f32.iter_mut().enumerate() {
            *val = ((i as f32) * 0.07).cos() * 0.5;
            k_f16[i] = f16::from_f32(*val);
            *val = k_f16[i].to_f32(); // match f16 quantization in ref
        }
        for (i, val) in v_f32.iter_mut().enumerate() {
            *val = ((i as f32) * 0.05).sin() * 0.5;
            v_f16[i] = f16::from_f32(*val);
            *val = v_f16[i].to_f32();
        }

        let expected =
            attention_decode_cpu_ref(&q, &k_f32, &v_f32, n_heads, n_kv_heads, head_dim, cache_len);

        let q_block = alloc.alloc(q.len() * 4, 256).unwrap();
        let k_block = alloc.alloc(k_f16.len() * 2, 256).unwrap();
        let v_block = alloc.alloc(v_f16.len() * 2, 256).unwrap();
        let out_block = alloc.alloc(expected.len() * 4, 256).unwrap();

        unsafe {
            std::ptr::copy_nonoverlapping(q.as_ptr() as *const u8, q_block.ptr, q.len() * 4);
            std::ptr::copy_nonoverlapping(
                k_f16.as_ptr() as *const u8,
                k_block.ptr,
                k_f16.len() * 2,
            );
            std::ptr::copy_nonoverlapping(
                v_f16.as_ptr() as *const u8,
                v_block.ptr,
                v_f16.len() * 2,
            );
        }

        let cmd_buf = ctx.command_buffer().unwrap();
        let encoder = cmd_buf.computeCommandEncoder().unwrap();
        kernels
            .attention_decode_f32_kv_f16(
                &encoder,
                &alloc,
                &q_block,
                &k_block,
                &v_block,
                &out_block,
                n_heads as u32,
                n_kv_heads as u32,
                head_dim as u32,
                cache_len as u32,
            )
            .unwrap();
        encoder.endEncoding();
        cmd_buf.commit();
        cmd_buf.waitUntilCompleted();

        let mut got = vec![0.0f32; expected.len()];
        unsafe {
            std::ptr::copy_nonoverlapping(
                out_block.ptr,
                got.as_mut_ptr() as *mut u8,
                expected.len() * 4,
            );
        }

        for i in 0..expected.len() {
            let diff = (got[i] - expected[i]).abs();
            assert!(
                diff < 1e-3,
                "attention_decode_f32_kv_f16 mismatch at {}: got {}, want {}, diff {}",
                i,
                got[i],
                expected[i],
                diff
            );
        }
    }

    #[test]
    fn test_cache_write_f32_to_f16_execution() {
        let (ctx, mut alloc, kernels) = setup();

        let write_len = 4u32;
        let n_kv_heads = 8u32;
        let head_dim = 64u32;
        let write_pos = 12u32;
        let max_seq_len = 64u32;

        let num_src_elems = (write_len * n_kv_heads * head_dim) as usize;
        let num_cache_elems = (max_seq_len * n_kv_heads * head_dim) as usize;

        let mut src_f32 = vec![0.0f32; num_src_elems];
        for (i, val) in src_f32.iter_mut().enumerate() {
            *val = (i as f32) * 0.125;
        }

        let src_block = alloc.alloc(num_src_elems * 4, 256).unwrap();
        let cache_block = alloc.alloc(num_cache_elems * 2, 256).unwrap();

        unsafe {
            std::ptr::copy_nonoverlapping(
                src_f32.as_ptr() as *const u8,
                src_block.ptr,
                num_src_elems * 4,
            );
            std::ptr::write_bytes(cache_block.ptr, 0, num_cache_elems * 2);
        }

        let cmd_buf = ctx.command_buffer().unwrap();
        let encoder = cmd_buf.computeCommandEncoder().unwrap();
        kernels
            .cache_write_f32_to_f16(
                &encoder,
                &alloc,
                &src_block,
                &cache_block,
                write_pos,
                n_kv_heads,
                head_dim,
                write_len,
            )
            .unwrap();
        encoder.endEncoding();
        cmd_buf.commit();
        cmd_buf.waitUntilCompleted();

        let mut cache_f16 = vec![f16::ZERO; num_cache_elems];
        unsafe {
            std::ptr::copy_nonoverlapping(
                cache_block.ptr,
                cache_f16.as_mut_ptr() as *mut u8,
                num_cache_elems * 2,
            );
        }

        for pos in 0..write_len {
            for kv in 0..n_kv_heads {
                for d in 0..head_dim {
                    let src_idx = ((pos * n_kv_heads + kv) * head_dim + d) as usize;
                    let dst_idx = (((write_pos + pos) * n_kv_heads + kv) * head_dim + d) as usize;
                    let got = cache_f16[dst_idx].to_f32();
                    let want = f16::from_f32(src_f32[src_idx]).to_f32();
                    assert_eq!(
                        got, want,
                        "cache_write mismatch at pos={}, kv={}, d={}",
                        pos, kv, d
                    );
                }
            }
        }
    }

    #[test]
    fn test_add_rms_norm_f32_execution() {
        let (ctx, mut alloc, kernels) = setup();

        let hidden = 2048usize;
        let num_rows = 2usize;
        let eps = 1e-5f32;

        let mut x = vec![0.0f32; num_rows * hidden];
        let mut residual = vec![0.0f32; num_rows * hidden];
        let mut weight = vec![0.0f32; hidden];

        for i in 0..x.len() {
            x[i] = ((i as f32) * 0.02).sin();
            residual[i] = ((i as f32) * 0.03).cos();
        }
        for i in 0..hidden {
            weight[i] = 1.0 + ((i as f32) * 0.01).sin() * 0.1;
        }

        let mut expected_x = x.clone();
        let mut expected_norm = vec![0.0f32; num_rows * hidden];

        for r in 0..num_rows {
            let offset = r * hidden;
            let mut sum_sq = 0.0f32;
            for i in 0..hidden {
                let val = x[offset + i] + residual[offset + i];
                expected_x[offset + i] = val;
                sum_sq += val * val;
            }
            let mean_sq = sum_sq / (hidden as f32);
            let scale = 1.0 / (mean_sq + eps).sqrt();
            for i in 0..hidden {
                expected_norm[offset + i] = expected_x[offset + i] * scale * weight[i];
            }
        }

        let x_block = alloc.alloc(x.len() * 4, 256).unwrap();
        let res_block = alloc.alloc(residual.len() * 4, 256).unwrap();
        let w_block = alloc.alloc(weight.len() * 4, 256).unwrap();
        let out_block = alloc.alloc(expected_norm.len() * 4, 256).unwrap();

        unsafe {
            std::ptr::copy_nonoverlapping(x.as_ptr() as *const u8, x_block.ptr, x.len() * 4);
            std::ptr::copy_nonoverlapping(
                residual.as_ptr() as *const u8,
                res_block.ptr,
                residual.len() * 4,
            );
            std::ptr::copy_nonoverlapping(
                weight.as_ptr() as *const u8,
                w_block.ptr,
                weight.len() * 4,
            );
        }

        let cmd_buf = ctx.command_buffer().unwrap();
        let encoder = cmd_buf.computeCommandEncoder().unwrap();
        kernels
            .add_rms_norm_f32(
                &encoder,
                &alloc,
                &x_block,
                &res_block,
                &w_block,
                &out_block,
                num_rows as u32,
                hidden as u32,
                eps,
            )
            .unwrap();
        encoder.endEncoding();
        cmd_buf.commit();
        cmd_buf.waitUntilCompleted();

        let mut got_x = vec![0.0f32; expected_x.len()];
        let mut got_norm = vec![0.0f32; expected_norm.len()];

        unsafe {
            std::ptr::copy_nonoverlapping(
                x_block.ptr,
                got_x.as_mut_ptr() as *mut u8,
                expected_x.len() * 4,
            );
            std::ptr::copy_nonoverlapping(
                out_block.ptr,
                got_norm.as_mut_ptr() as *mut u8,
                expected_norm.len() * 4,
            );
        }

        for i in 0..expected_x.len() {
            let diff_x = (got_x[i] - expected_x[i]).abs();
            assert!(
                diff_x < 1e-5,
                "add_rms_norm x mismatch at {}: got {}, want {}",
                i,
                got_x[i],
                expected_x[i]
            );
            let diff_norm = (got_norm[i] - expected_norm[i]).abs();
            assert!(
                diff_norm < 1e-4,
                "add_rms_norm norm mismatch at {}: got {}, want {}",
                i,
                got_norm[i],
                expected_norm[i]
            );
        }
    }

    #[test]
    fn test_rope_cache_write_f32_to_f16_execution() {
        let (ctx, mut alloc, kernels) = setup();

        let write_len = 2u32;
        let n_kv_heads = 8u32;
        let head_dim = 64u32;
        let write_pos = 10u32;
        let max_seq_len = 64u32;
        let theta = 10000.0f32;

        let num_src_elems = (write_len * n_kv_heads * head_dim) as usize;
        let num_cache_elems = (max_seq_len * n_kv_heads * head_dim) as usize;

        let mut src_f32 = vec![0.0f32; num_src_elems];
        for (i, val) in src_f32.iter_mut().enumerate() {
            *val = ((i as f32) * 0.05).sin();
        }

        let src_block = alloc.alloc(num_src_elems * 4, 256).unwrap();
        let cache_block = alloc.alloc(num_cache_elems * 2, 256).unwrap();

        unsafe {
            std::ptr::copy_nonoverlapping(
                src_f32.as_ptr() as *const u8,
                src_block.ptr,
                num_src_elems * 4,
            );
            std::ptr::write_bytes(cache_block.ptr, 0, num_cache_elems * 2);
        }

        let cmd_buf = ctx.command_buffer().unwrap();
        let encoder = cmd_buf.computeCommandEncoder().unwrap();
        kernels
            .rope_cache_write_f32_to_f16(
                &encoder,
                &alloc,
                &src_block,
                &cache_block,
                write_pos,
                n_kv_heads,
                head_dim,
                write_len,
                theta,
                false,
            )
            .unwrap();
        encoder.endEncoding();
        cmd_buf.commit();
        cmd_buf.waitUntilCompleted();

        let mut cache_f16 = vec![f16::ZERO; num_cache_elems];
        unsafe {
            std::ptr::copy_nonoverlapping(
                cache_block.ptr,
                cache_f16.as_mut_ptr() as *mut u8,
                num_cache_elems * 2,
            );
        }

        let half_dim = (head_dim / 2) as usize;
        for pos in 0..write_len as usize {
            let current_token = (write_pos as usize) + pos;
            for kv in 0..n_kv_heads as usize {
                let src_base = (pos * (n_kv_heads as usize) + kv) * (head_dim as usize);
                let dst_base = (current_token * (n_kv_heads as usize) + kv) * (head_dim as usize);
                for i in 0..half_dim {
                    let freq = 1.0f32 / theta.powf((2 * i) as f32 / (head_dim as f32));
                    let angle = (current_token as f32) * freq;
                    let cos_a = angle.cos();
                    let sin_a = angle.sin();

                    let x0 = src_f32[src_base + 2 * i];
                    let x1 = src_f32[src_base + 2 * i + 1];

                    let expected_rot0 = x0 * cos_a - x1 * sin_a;
                    let expected_rot1 = x0 * sin_a + x1 * cos_a;

                    let got0 = cache_f16[dst_base + 2 * i].to_f32();
                    let got1 = cache_f16[dst_base + 2 * i + 1].to_f32();

                    assert!(
                        (got0 - expected_rot0).abs() < 1e-3,
                        "rot0 mismatch: got {}, want {}",
                        got0,
                        expected_rot0
                    );
                    assert!(
                        (got1 - expected_rot1).abs() < 1e-3,
                        "rot1 mismatch: got {}, want {}",
                        got1,
                        expected_rot1
                    );
                }
            }
        }
    }

    #[test]
    fn test_argmax_f32_execution() {
        let (ctx, alloc, kernels) = setup();

        let vocab_size = 128256;
        let mut logits = vec![0.0f32; vocab_size];
        for i in 0..vocab_size {
            logits[i] = (i as f32 * 0.001).sin();
        }
        let target_max_idx = 42137;
        logits[target_max_idx] = 999.0;

        let logits_block = alloc.alloc(vocab_size * 4, 16).unwrap();
        let out_block = alloc.alloc(4, 16).unwrap();

        unsafe {
            std::ptr::copy_nonoverlapping(
                logits.as_ptr() as *const u8,
                logits_block.ptr,
                vocab_size * 4,
            );
        }

        let cmd_buf = ctx.command_buffer().unwrap();
        let encoder = cmd_buf.computeCommandEncoder().unwrap();
        kernels
            .argmax_f32(
                &encoder,
                &alloc,
                &logits_block,
                &out_block,
                1,
                vocab_size as u32,
            )
            .unwrap();
        encoder.endEncoding();
        cmd_buf.commit();
        cmd_buf.waitUntilCompleted();

        let mut got_idx = 0u32;
        unsafe {
            std::ptr::copy_nonoverlapping(out_block.ptr, &mut got_idx as *mut u32 as *mut u8, 4);
        }

        assert_eq!(got_idx, target_max_idx as u32);
    }

    #[test]
    fn test_apply_penalties_and_argmax_f32_execution() {
        let (ctx, alloc, kernels) = setup();

        let vocab_size = 1000;
        let mut logits = vec![1.0f32; vocab_size];
        let original_winner = 100;
        let second_winner = 200;
        logits[original_winner] = 10.0;
        logits[second_winner] = 8.0;

        let penalized = vec![original_winner as u32];
        let banned = vec![];

        let logits_block = alloc.alloc(vocab_size * 4, 16).unwrap();
        let out_block = alloc.alloc(4, 16).unwrap();

        unsafe {
            std::ptr::copy_nonoverlapping(
                logits.as_ptr() as *const u8,
                logits_block.ptr,
                vocab_size * 4,
            );
        }

        let cmd_buf = ctx.command_buffer().unwrap();
        let encoder = cmd_buf.computeCommandEncoder().unwrap();
        kernels
            .apply_penalties_f32(
                &encoder,
                &alloc,
                &logits_block,
                &penalized,
                2.0,
                &banned,
                vocab_size as u32,
            )
            .unwrap();
        kernels
            .argmax_f32(
                &encoder,
                &alloc,
                &logits_block,
                &out_block,
                1,
                vocab_size as u32,
            )
            .unwrap();
        encoder.endEncoding();
        cmd_buf.commit();
        cmd_buf.waitUntilCompleted();

        let mut got_idx = 0u32;
        unsafe {
            std::ptr::copy_nonoverlapping(out_block.ptr, &mut got_idx as *mut u32 as *mut u8, 4);
        }

        assert_eq!(got_idx, second_winner as u32);
    }
}
