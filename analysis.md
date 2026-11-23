# Axiom × Qwen3-30B-A3B — Performance Analysis & Fixes

> **Status note (updated):** Bugs #1–#3 below have been fixed — active-expert
> precomputation was already in place, and the LazyMoe Metal path now flushes
> the runner before every CPU-side readback (routing, dispatch, combine), so
> it no longer reads uncommitted GPU buffers. The P2/P3 items (GPU-side
> dispatch/combine, fused dequant-matmul) and the scalability options remain
> open roadmap.

## NEXT LEVER: batched prefill/verify attention (dense LLaMA path)

Speculative decoding is now correct (KV-cache rollback fixed, exact
stochastic verification, seeded RNG) and verified byte-identical to dense
greedy on real models. But it still **loses** to dense decoding where it
should win, because the batched verification forward costs ~5x a decode
step instead of ~1x. Measured on Llama-3.1-8B (Q4_K_M, M4, 32 tokens):

| Config | Decode tok/s | Notes |
|---|---|---|
| 8B dense | 9.7 | baseline |
| 8B target + 1B draft, gamma=4 | 6.4 | 61% acceptance, output identical to dense |
| 1B dense | 55.5 | |
| 1B target + 1B draft, gamma=4 | 26.9 | 90% acceptance (was 20.1 @ 50% before the fix) |

With gamma=4 and 61% acceptance, ~2.4 tokens are emitted per verification
round. If the 5-token verify forward cost the same as a 1-token decode
(decode is memory-bound and roughly batch-invariant on GPU), that would be
~2x dense. Instead each round costs ~1 draft pass + ~5
decode-equivalents -- a net loss.

Two causes, both in `LlamaModel::forward_metal_internal`
(`src/model/model.rs`), both now promoted to the top of the roadmap:

1. **Attention runs one `attention_decode` dispatch per query position**
   (the `seq_len > 1` branch). Each dispatch scans the full KV prefix, so a
   5-token verify does 5x the prefix scans plus 5x the kernel-launch
   round-trips -- O(gamma x prefix) work instead of O(prefix) with a batched
   causal prefill kernel. The whole-sequence QK^T / PV kernels
   (`attention_qk` / `attention_pv`) already exist but are dead code on this
   path. Fix: dispatch a single batched prefill attention (or a chunked
   FlashDecoding over the gamma+1 queries sharing one prefix scan).

2. **Full-vocab logits are computed for every position** -- the LM-head
   matmul emits `[seq_len, vocab]` (~2.6 MB per position for a 128k vocab)
   and the sampler narrows to the last row. During spec verification only
   the draft positions need argmax/penalties and the final row needs
   sampling, but every row still pays the full `[5, 128256]` matmul. Fix:
   narrow the hidden states to the needed positions BEFORE the LM-head
   matmul, not after.

Also worth doing in the same pass (smaller, from the kernel audit):

- `cache_write`-style 1-thread-per-element dispatches -> one threadgroup
  per token (per-step launch overhead).
- Precompute a sin/cos RoPE table instead of recomputing `pow/sin/cos` per
  lane per position inside `rope_cache_write` (the precomputed table in
  `rope.rs` is currently dead code on the Metal path).
- `attention_pv` recomputes `exp(score)/sum` per output element -- cache
  the weights in threadgroup memory.

After these land, re-run the 8B+1B benchmark: the same 61% acceptance
should translate into a ~1.8-2.2x win over dense instead of a 34% loss.

---

## Executive Summary

The slowness comes from **two major bugs** and **several architectural bottlenecks**. The bugs are fixable right now; the architectural items need incremental work.

---

## 🐛 Bug #1 (Critical): Router + Dispatch + Combine run on CPU every layer

The `LazyMoeLayer::forward()` calls `self.router.forward(x)` — which calls [`Linear::forward()`](file:///Users/kaushikmuthukumar/Documents/projects/axiom/src/model/linear.rs#L17-L24), which calls `x.broadcast_matmul()` on the **Candle backend's CPU path**, even when `x` is a Metal tensor. Then `dispatch()`, `combine()` all operate via `to_vec_u32()`, `to_vec_f32()`, `narrow()`, `broadcast_mul()`, `add()` — all going through Candle's CPU-side generic ops.

**Impact**: For every one of the 48 layers, you're:
1. **Flushing the GPU** (the `runner.finish()` or implicit sync happens when `to_vec_f32()` reads back data to do routing on CPU)
2. Running the gating linear projection **on CPU** (`[1, 2048] × [2048, 128]` — small but serialized)
3. Running softmax + top-k **on CPU**
4. Running dispatch/combine with per-token `narrow()` + `broadcast_mul()` + `add()` — **O(k × T) individual tensor ops, each a separate Candle kernel**

This is the **single biggest bottleneck**. Even though the actual expert matmuls run on Metal via `expert_forward_via_runner`, the surrounding routing and combine work **serializes every layer** and forces GPU↔CPU round-trips.

## 🐛 Bug #2 (Critical): Iterating ALL 128 experts per layer

In [`LazyMoeLayer::forward()`](file:///Users/kaushikmuthukumar/Documents/projects/axiom/src/model/moe.rs#L1127), the loop is:

```rust
for e in 0..self.expert_bank.num_experts {  // 128 experts!
    let (gathered, positions, k_slots) = dispatch(..., ExpertIndex(e), ...)?;
    if positions.is_empty() { continue; }
    // dequantize + forward expert...
}
```

Qwen3-30B-A3B has **128 routed experts** per layer, with **top-8** activation. So each layer iterates 128 experts, calling `dispatch()` for all 128 (each doing `to_vec_u32()` + scan), and 120 of those iterations do nothing. But:

- Each `dispatch()` call does `routing_output.expert_indices.to_vec_u32()` — that's a **GPU→CPU readback of the same tensor 128 times** per layer
- Even the `continue` path has non-trivial overhead at 128 × 48 = **6,144 iterations per token**

**Fix**: Pre-compute which experts are active from the routing output once, then only iterate those.

---

## 🐛 Bug #3 (Moderate): `dequantize_expert_via_runner` transposes + `.contiguous()` on CPU

In [`LazyExpertBank::dequantize_expert_via_runner()`](file:///Users/kaushikmuthukumar/Documents/projects/axiom/src/model/moe.rs#L488-L535), after the GPU dequantization kernel runs, the code does:

```rust
.transpose(0, 1)?
.contiguous()?
```

The `.contiguous()` call on a transposed Metal tensor almost certainly falls through to a CPU copy (read back all values, rewrite in transposed order, upload again), because the Metal backend doesn't have a dedicated transpose-copy kernel. This happens **3 times per expert × 8 active experts × 48 layers = 1,152 CPU transpose-copies per decode step**.

---

## Architecture Bottlenecks (Not bugs, but slow-by-design)

### 4. No fused dequant-matmul kernel
Each expert forward does: dequantize Q4_K → F32 → matmul. A fused kernel that reads quantized weights and multiplies on-the-fly would cut memory bandwidth ~4× and eliminate the intermediate F32 buffer.

### 5. Pool allocator size (4 GB)
[`smoke.rs` L56](file:///Users/kaushikmuthukumar/Documents/projects/axiom/src/bin/smoke.rs#L56) allocates 4GB for the pool. The README explicitly warns oversized pools cause "real problems under memory pressure." With a 30B model whose dequantized expert weights are transient but large, the pool + model weights may exceed your Mac's unified memory, causing kernel memory compression/swap.

### 6. Single command buffer for all 48 layers + all expert work
The `MetalRunner` encodes **everything** into a single command buffer before `finish()`. For a 30B MoE model this is a massively long encoding that can't pipeline GPU execution with CPU-side command buffer construction.

---

## Recommended Fixes (Ordered by Impact)

| Priority | Fix | Expected Impact |
|:--------:|-----|:---------------:|
| **P0** | Pre-compute active expert set from routing output, skip inactive experts | **~16× fewer dispatch iterations** |
| **P0** | Cache `to_vec_u32()` result in dispatch loop instead of re-reading each iteration | **~128× fewer GPU readbacks per layer** |
| **P1** | Output dequantized weights in transposed layout directly (swap out_rows/out_cols in `dequant_one`) to eliminate `.transpose().contiguous()` CPU round-trip | **Eliminates 1,152 CPU copies/step** |
| **P1** | Reduce pool size from 4GB to ~512MB–1GB | **Reduces memory pressure** |
| **P2** | Move router gating + softmax + top-k to Metal | Further reduces GPU↔CPU syncs |
| **P2** | Move dispatch/combine to Metal (scatter/gather kernels) | Eliminates all per-token CPU work |
| **P3** | Fused dequant-matmul kernel | ~4× bandwidth reduction for expert matmuls |

---

## Scalability Options (Beyond Code Fixes)

If after the above fixes the model is still too slow for your needs:

1. **Smaller quantization**: If using Q4_K_M, try Q4_K_S or Q3_K — trades quality for speed
2. **Mac Studio / M2 Ultra / M4 Max**: More GPU cores + more unified memory bandwidth is the single biggest hardware lever for Apple Silicon inference
3. **Expert parallelism across machines**: Rent 2–4 Mac Minis with M4 chips, shard experts across them via network. Each machine handles a subset of experts. The communication volume is small (just the routed hidden states for active experts).
4. **Cloud GPU inference**: For batch throughput, a single A100/H100 with vLLM will be dramatically faster than Apple Silicon for a 30B model. Modal, RunPod, or Lambda Labs offer pay-per-second GPU rental.
5. **Speculative decoding**: Your `draft.rs` / `speculative.rs` files exist but aren't wired in. A small draft model (e.g., Qwen3-0.5B) verifying against the 30B model can yield 2–3× speedup.
