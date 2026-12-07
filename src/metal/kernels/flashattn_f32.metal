#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

// Expected layouts:
//   Q, O: [seq_len, n_heads, 64]
//   K, V: [kv_len, n_kv_heads, 64]
// Dispatch grid: (ceil(seq_len / 8), n_heads, 1), 32 threads per group.
// query_offset is the absolute position of Q[0] in the KV sequence.
template <typename T_KV>
inline void prefill_flash_attn_impl(
    device const float* Q,
    device const T_KV* K,
    device const T_KV* V,
    device float* O,
    constant uint& seq_len,
    constant uint& kv_len,
    constant uint& query_offset,
    constant uint& n_heads,
    constant uint& n_kv_heads,
    constant float& scale,
    threadgroup half* Q_tile,
    threadgroup half* K_tile,
    threadgroup half* V_tile,
    threadgroup float* S_shared,
    threadgroup half* P_shared,
    threadgroup float* O_shared,
    threadgroup float* m_prev,
    threadgroup float* l_prev,
    uint3 tgid,
    uint simd_lane_id
) {
    constexpr uint BLOCK_M  = 8;
    constexpr uint BLOCK_N  = 8;
    constexpr uint HEAD_DIM = 64;
    constexpr float LOG2E   = 1.4426950408889634f;

    uint q_row_offset = tgid.x * BLOCK_M;
    uint head = tgid.y;
    if (head >= n_heads || n_kv_heads == 0 || n_heads % n_kv_heads != 0) {
        return;
    }
    uint kv_head = head / (n_heads / n_kv_heads);
    uint q_stride = n_heads * HEAD_DIM;
    uint kv_stride = n_kv_heads * HEAD_DIM;

    // 1. Cooperatively load Q (float -> half) into threadgroup memory & zero O_shared
    for (uint idx = simd_lane_id; idx < BLOCK_M * HEAD_DIM; idx += 32) {
        uint r = idx / HEAD_DIM;
        uint c = idx % HEAD_DIM;
        uint global_r = q_row_offset + r;
        Q_tile[idx] = (global_r < seq_len)
            ? half(Q[global_r * q_stride + head * HEAD_DIM + c])
            : half(0.0h);
        O_shared[idx] = 0.0f;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_matrix<half, 8, 8> Q_frag[HEAD_DIM / 8];
    for (uint d = 0; d < HEAD_DIM / 8; ++d) {
        simdgroup_load(Q_frag[d], Q_tile + d * 8, HEAD_DIM);
    }

    // Per-row softmax statistics (stored in threadgroup so all 32 lanes can read/update)
    if (simd_lane_id < BLOCK_M) {
        m_prev[simd_lane_id] = -INFINITY;
        l_prev[simd_lane_id] = 0.0f;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    uint query_end = query_offset + min(q_row_offset + BLOCK_M, seq_len);
    uint max_kv_block = min(kv_len, query_end);

    // 2. Main loop over K/V blocks
    for (uint kv_start = 0; kv_start < max_kv_block; kv_start += BLOCK_N) {
        for (uint idx = simd_lane_id; idx < BLOCK_N * HEAD_DIM; idx += 32) {
            uint r = idx / HEAD_DIM;
            uint c = idx % HEAD_DIM;
            uint global_r = kv_start + r;
            bool valid = (global_r < kv_len);
            uint kv_index = global_r * kv_stride + kv_head * HEAD_DIM + c;
            K_tile[idx] = valid ? half(float(K[kv_index])) : half(0.0h);
            V_tile[idx] = valid ? half(float(V[kv_index])) : half(0.0h);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Compute full 8x8 attention score tile S = Q * K^T
        simdgroup_matrix<float, 8, 8> S_frag(0.0f);
        for (uint d = 0; d < HEAD_DIM / 8; ++d) {
            simdgroup_matrix<half, 8, 8> K_frag;
            simdgroup_load(K_frag, K_tile + d * 8, HEAD_DIM, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(S_frag, Q_frag[d], K_frag, S_frag);
        }
        simdgroup_store(S_frag, S_shared, BLOCK_N);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        // 4. Online Softmax + Output Rescaling (threads 0..7 each own 1 row of BLOCK_M)
        if (simd_lane_id < BLOCK_M) {
            uint row = simd_lane_id;
            uint local_q = q_row_offset + row;
            uint global_q = query_offset + local_q;

            // Find row max after applying scale and causal/bounds mask
            float m_block = -INFINITY;
            float scaled_scores[BLOCK_N];
            for (uint col = 0; col < BLOCK_N; ++col) {
                uint global_k = kv_start + col;
                float val = S_shared[row * BLOCK_N + col] * scale;
                if (global_k > global_q || global_k >= kv_len) {
                    val = -INFINITY;
                }
                scaled_scores[col] = val;
                m_block = max(m_block, val);
            }

            float m_old = m_prev[row];
            float m_new = max(m_old, m_block);

            // Compute alpha = exp(m_old - m_new) safely (avoid exp(-inf - (-inf)) = NaN)
            float alpha = (m_old == -INFINITY) ? 0.0f : exp2((m_old - m_new) * LOG2E);

            // Compute P_tilde and row sum
            float p_sum = 0.0f;
            for (uint col = 0; col < BLOCK_N; ++col) {
                float p = (scaled_scores[col] == -INFINITY)
                        ? 0.0f
                        : exp2((scaled_scores[col] - m_new) * LOG2E);
                P_shared[row * BLOCK_N + col] = half(p);
                p_sum += p;
            }

            // Rescale existing accumulated output row O_shared[row, :] by alpha
            for (uint d = 0; d < HEAD_DIM; ++d) {
                O_shared[row * HEAD_DIM + d] *= alpha;
            }

            // Update running statistics
            l_prev[row] = l_prev[row] * alpha + p_sum;
            m_prev[row] = m_new;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        // 5. Load rescaled O_shared into O_acc, accumulate P * V, and store back
        simdgroup_matrix<half, 8, 8> P_frag;
        simdgroup_load(P_frag, P_shared, BLOCK_N);

        for (uint d = 0; d < HEAD_DIM / 8; ++d) {
            simdgroup_matrix<float, 8, 8> O_acc;
            simdgroup_matrix<half, 8, 8> V_frag;
            simdgroup_load(O_acc, O_shared + d * 8, HEAD_DIM);
            simdgroup_load(V_frag, V_tile + d * 8, HEAD_DIM);
            simdgroup_multiply_accumulate(O_acc, P_frag, V_frag, O_acc);
            simdgroup_store(O_acc, O_shared + d * 8, HEAD_DIM);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 6. Epilogue: normalize O_shared and write F32 for the model activation path.
    for (uint idx = simd_lane_id; idx < BLOCK_M * HEAD_DIM; idx += 32) {
        uint row = idx / HEAD_DIM;
        uint col = idx % HEAD_DIM;
        uint global_r = q_row_offset + row;
        if (global_r < seq_len) {
            float inv_l = (l_prev[row] > 0.0f) ? (1.0f / l_prev[row]) : 0.0f;
            O[global_r * q_stride + head * HEAD_DIM + col] = O_shared[idx] * inv_l;
        }
    }
}

// The model stores activations and non-cached K/V as F32. Persistent Metal KV
// caches are F16, so both input cache formats are supported without a staging
// conversion. Dispatch one 32-thread SIMD group per (query tile, query head).
#define PREFILL_FLASH_ATTN_ARGS \
    device const float* Q [[buffer(0)]], \
    constant uint& seq_len [[buffer(4)]], \
    constant uint& kv_len [[buffer(5)]], \
    constant uint& query_offset [[buffer(6)]], \
    constant uint& n_heads [[buffer(7)]], \
    constant uint& n_kv_heads [[buffer(8)]], \
    constant float& scale [[buffer(9)]], \
    uint3 tgid [[threadgroup_position_in_grid]], \
    uint simd_lane_id [[thread_index_in_simdgroup]]

kernel void prefill_flash_attn_f32_kv_f32(
    PREFILL_FLASH_ATTN_ARGS,
    device const float* K [[buffer(1)]],
    device const float* V [[buffer(2)]],
    device float* O [[buffer(3)]]
) {
    threadgroup half Q_tile[8 * 64];
    threadgroup half K_tile[8 * 64];
    threadgroup half V_tile[8 * 64];
    threadgroup float S_shared[8 * 8];
    threadgroup half P_shared[8 * 8];
    threadgroup float O_shared[8 * 64];
    threadgroup float m_prev[8];
    threadgroup float l_prev[8];
    prefill_flash_attn_impl<float>(
        Q, K, V, O, seq_len, kv_len, query_offset, n_heads, n_kv_heads,
        scale, Q_tile, K_tile, V_tile, S_shared, P_shared, O_shared,
        m_prev, l_prev, tgid, simd_lane_id
    );
}

kernel void prefill_flash_attn_f32_kv_f16(
    PREFILL_FLASH_ATTN_ARGS,
    device const half* K [[buffer(1)]],
    device const half* V [[buffer(2)]],
    device float* O [[buffer(3)]]
) {
    threadgroup half Q_tile[8 * 64];
    threadgroup half K_tile[8 * 64];
    threadgroup half V_tile[8 * 64];
    threadgroup float S_shared[8 * 8];
    threadgroup half P_shared[8 * 8];
    threadgroup float O_shared[8 * 64];
    threadgroup float m_prev[8];
    threadgroup float l_prev[8];
    prefill_flash_attn_impl<half>(
        Q, K, V, O, seq_len, kv_len, query_offset, n_heads, n_kv_heads,
        scale, Q_tile, K_tile, V_tile, S_shared, P_shared, O_shared,
        m_prev, l_prev, tgid, simd_lane_id
    );
}
