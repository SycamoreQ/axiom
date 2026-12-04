# Axiom

A large language model inference engine built in Rust, targeting Apple Silicon via
Metal. Axiom loads GGUF-quantized LLaMA-family models and runs inference through a
hand-written Metal Shading Language kernel path, with a generic (backend-agnostic)
CPU fallback used for anything not yet on the fast path. This document covers the
project through the dense LLaMA (Llama 3.2 1B) milestone — Metal-accelerated prefill
and decode. In a ten-prompt Apple M4 benchmark, Axiom measured 50.2 decode tok/s
versus 121.0 tok/s for native vllm-mlx; the model quantizations differ, so treat
this as a directional engine comparison. See [Performance](#performance) for
conditions and measurement caveats. Mixture-of-Experts support is under active
development on top of this foundation and isn't covered here.

---

## Architecture Overview

```
axiom/
  src/
    core/
      tensor.rs        — TensorOps trait; CandleTensor (CPU) and MetalTensor impls
      backend.rs        — Backend trait; TopKLastDimOp trait + per-backend impls
    metal/
      allocator.rs       — MetalAllocator: bump allocator + free list, arena-style pool
      runner.rs           — MetalRunner: command buffer/encoder lifecycle, per-op dispatch
      kernels.rs           — Rust wrappers binding buffers and dispatching each .metal kernel
      kernels/*.metal       — Metal Shading Language kernel source
      state.rs, context.rs, device.rs — global Metal state, device/context setup
    model/
      model.rs           — LlamaModel<B>: forward() dispatcher, forward_metal() fast path
      block.rs            — Block<B>, FeedForwardLayer (Dense; Moe/LazyMoe in progress)
      attention.rs          — GQA attention, RoPE application
      rope.rs, norm.rs, linear.rs — supporting layers
      config.rs            — ModelConfig
      moe.rs                — MoE (Router, Expert, dispatch/combine) — WIP, not on the fast path
    weights/
      loader.rs            — GGUF -> ModelConfig + LlamaModel, tensor name -> field mapping
      gguf.rs               — memory-mapped GGUF parser (metadata + tensor info)
      quantize.rs            — dequantize(): F32/F16/BF16 + Q4_0/Q4_1/Q8_0/Q4_K/Q6_K
      lazy.rs                — QuantizedWeight: partial/lazy dequantization (materialize_rows)
    inference/
      session.rs            — prompt/generated tokens, KV cache, offset, EOS tracking
      sampler.rs             — greedy, temperature, top-k, top-p, repetition penalty, no-repeat-ngram
      generator.rs            — wires model forward + sampler + session into one step
      draft.rs, speculative.rs — speculative decoding (draft proposals + verification)
      engine.rs               — submit/step over a batch of sessions
    tokenizer/
      tokenizer.rs          — BPE encode/decode over a loaded vocab (GPT-2 and
                              SentencePiece conventions)
      loader.rs              — loads HuggingFace-format tokenizer.json or GGUF-embedded vocab
    bin/
      smoke.rs              — CLI: load a GGUF + tokenizer, run a prompt, print tok/s
      profile_inference.rs  — repeatable benchmark harness (warmup, multi-run, JSON export)
      compare_profiles.rs   — diff two profile JSONs
```

---

## What's implemented

- **Dense LLaMA architecture** — RMSNorm, grouped-query attention, RoPE, SwiGLU
  feed-forward, tied through a generic `forward()` and a Metal-accelerated
  `forward_metal()`.
- **GGUF loading** — memory-mapped parser, full metadata + tensor info; dequantizes
  F32/F16/BF16 directly and Q4_0/Q4_1/Q8_0/Q4_K/Q6_K via block-wise dequantization.
- **Metal fast path** — hand-written kernels for every op in the forward pass (see
  below), dispatched through a single command buffer/encoder per forward call.
- **Pooled tensor allocation** — an arena allocator for the scratch tensors created
  and discarded within one `forward_metal` call (see *Tensor Allocation* below).
- **Sampling** — greedy, temperature, top-k, top-p, repetition penalty, no-repeat-ngram.
- **Tokenizer** — loads a HuggingFace `tokenizer.json` (GPT-2 byte-level BPE) or a
  GGUF-embedded vocab (SentencePiece convention); exercised in practice against
  LLaMA 3's and Qwen3's formats.
- **Backend abstraction** — `TensorOps` is implemented for `CandleTensor` (CPU,
  via the `candle` crate) and `MetalTensor` (Apple Silicon).

## Metal Kernels

Each kernel has a `.metal` source file plus a Rust wrapper in `kernels.rs` that
binds buffers (correctly offset into the shared pool where relevant) and dispatches
it via `MetalRunner`. Primary path is F32; some kernels (`rms_norm`, `attention_qk`,
`attention_pv`) also have F16 variants.

| Kernel | Purpose |
|---|---|
| `rms_norm` | RMSNorm over the trailing dimension, any leading rank |
| `rope` | Rotary position embedding, in-place on Q/K |
| `matmul` / `broadcast_matmul` | Tiled matmul; `broadcast_matmul` adds per-batch offset handling |
| `attention_qk` | Q·K^T against the KV cache, causal-masked by `current_pos` |
| `attention_pv` | Attention-weighted V accumulation |
| `cache_write` | Scatter new K/V rows into the persistent KV cache at a given offset |
| `swiglu` | SwiGLU activation (`silu(gate) * up`) |
| `add` | Elementwise residual addition |

All of these are dispatched within one `MetalRunner`-owned encoder per
`forward_metal` call — the whole forward pass for one call (every layer) is
encoded before anything is committed to the GPU, then run and waited on once
via `runner.finish()`.

## Tensor Allocation

Every intermediate tensor in `forward_metal` — norm outputs, projections,
attention scores, FFN activations — used to get its own dedicated `MTLBuffer`
via `newBufferWithBytes_length_options`, one Metal API call per tensor per
layer per token. That's correct but has real per-call overhead, and was one of
two things standing between the naive implementation and a reasonable
throughput number.

The fix is a bump allocator (`MetalAllocator`) backed by one large, persistent
`MTLBuffer`, reset to empty at the start of every `forward_metal` call
(`alloc.reset()`). Ephemeral per-layer scratch tensors (`zeros_pooled` /
`uninit_pooled` — the latter skips the zero-fill for tensors that are about to
be fully overwritten by a kernel anyway) get bump-allocated from this pool and
implicitly freed in bulk on the next call's reset. Two things are deliberately
**not** pooled, since they need to survive past a single call: the KV cache
persist buffers, and the returned logits tensor — both still go through
dedicated buffers.

The pool only ever needs to hold one call's worth of scratch tensors — for
this model, on the order of a few MB for decode and tens of MB for a full
prefill (most per-layer allocations scale with `seq_len`, not just fixed
per-layer constants). An oversized pool (an early version used 8GB, sized for
a since-abandoned design where the pool held far more than transient scratch)
turned out to cause real problems under memory pressure on top of dequantized
model weights, not just wasted allocation — right-sizing it fixed a
correctness issue, not just a performance one.

## Weight Loading

GGUF files are memory-mapped (`GgufFile::from_file`) and exposed as a metadata
map plus a tensor-name-to-`GgufTensorInfo` map. `weights/loader.rs` reads model
hyperparameters from metadata keys, builds a `ModelConfig`, constructs the
model skeleton (`LlamaModel::new`), then iterates every tensor in the file,
dequantizes it (`quantize::dequantize`), and writes it into the matching field
via `LlamaTensor::parse` + `set_tensor`.

`weights/lazy.rs`'s `QuantizedWeight` supports **partial** dequantization —
`materialize_rows(start, end)` dequantizes a contiguous row range out of a
larger tensor without touching the rest, and without ever fully materializing
it. Not exercised on this milestone's path (dense LLaMA weights are small
enough to dequantize eagerly at load time), but load-bearing infrastructure
for anything where eager dequantization of the full tensor isn't viable.

## Inference Engine

`Session` tracks a single generation's prompt tokens, generated tokens, KV
cache, and position offset. `Generator::step` runs one forward pass (dispatched
by `LlamaModel::forward` to either the generic or Metal path depending on
backend) and samples the next token via `Sampler`. `Engine` wraps a batch of
sessions and exposes `submit`/`step` as the top-level API; `smoke.rs` is a thin
CLI driving one session through the batch loop and printing decoded text plus
tokens/sec.

## Performance

### Ten-prompt Axiom vs. vllm-mlx

Ten varied prompts (17–200 input tokens) were run on an Apple M4, with one warmup
and three measured trials per prompt at concurrency 1. Both engines received
exactly the same prompt token counts. The table shows the median of the ten
prompt-level medians; ranges are the minimum and maximum of those ten medians.

| Metric | Axiom (Rust/Metal, GGUF Q4_K_M) | vllm-mlx (MLX 4-bit) |
|---|---:|---:|
| TTFT | 516.8 ms (269.2–3,296.2) | 111.2 ms (67.3–233.6) |
| Decode inter-token latency | 19.94 ms (18.93–22.82) | 8.27 ms (8.09–8.45) |
| Decode throughput | 50.2 tok/s (43.8–52.8) | 121.0 tok/s (118.4–123.6) |
| Overall generated-token throughput | 30.8 tok/s (13.5–39.6) | 96.7 tok/s (31.1–100.8) |

Across prompts, the median per-prompt decode-rate ratio was 2.42× for vllm-mlx
over Axiom; the median per-prompt Axiom/vllm-mlx TTFT ratio was 4.62×. The
longest prompt (200 tokens) had 3.30 s Axiom TTFT versus 233.6 ms for vllm-mlx.
These are serving-path measurements, not kernel-only timings. Axiom's overall
rate uses local profiler inference time; vllm-mlx's includes loopback HTTP
request/stream time.

The comparison is directional rather than perfectly controlled: Axiom uses a
GGUF Q4_K_M model, while vllm-mlx uses the MLX-community 4-bit checkpoint
(group size 64). Axiom also enables `no_repeat_ngram_size=3`, which this vllm-mlx
version does not support.

#### Conditions and measurement notes

- Apple M4, 10-core CPU/GPU, 16 GB unified memory, macOS 27.2.1, arm64, Metal 4.
- Axiom model: Llama 3.2 1B Instruct GGUF Q4_K_M, repository revision
  `067b946cf014b7c697f3654f621d577a3e3afd1c`; SHA-256
  `6f85a640a97cf2bf5b8e764087b1e83da0fdb51d7c9fab7d0fece9385611df83`.
- vllm-mlx 0.6.0, MLX 0.32.5, mlx-lm 0.31.3, Python 3.12.14; model
  `mlx-community/Llama-3.2-1B-Instruct-4bit`, revision
  `08231374eeacb049a0eade7922910865b8fce912`.
- Both used temperature 0, top-p 0.9, top-k 50, repetition penalty 1.1, and a
  64-token output cap. vllm-mlx prefix caching was disabled; model startup was
  excluded. The native macOS vllm-mlx server was used because the running
  Linux/arm64 Docker environment cannot access Apple Metal.
- Decode tok/s is recomputed as `(generated tokens - 1) / time between first and
  last generated-token events`. vllm-mlx stream event counts matched API usage
  counts. No MSL-kernel TFLOP/s is reported: the run did not capture defensible
  per-kernel timings and operation counts.
- vllm-mlx process RSS peaked at 1,292 MB; its MLX-reported Metal memory peaked
  at 0.95 GB. Axiom profiler process high-water RSS had a 3,490 MB median across
  prompts. These memory readings use different sampling methods and should not
  be treated as a direct memory-efficiency comparison.

The earlier five-trial, single-prompt Axiom run measured 354.5 ms TTFT,
54.3 decode tok/s, and 34.7 overall tok/s. It is a separate baseline, not part
of the ten-prompt comparison.


## Build & Run

On Apple Silicon, build with Metal support. The GGUF weights are local-only and
ignored by Git; put `Llama-3.2-1B-Instruct-Q4_K_M.gguf` in `models/` (or replace
the path below with your own GGUF). The tokenizer JSON is tracked in `testdata/`.

```bash
# Build the Metal engine
cargo build --release --features metal

# Run one prompt and print generated text and throughput
cargo run --release --features metal --bin smoke -- \
    models/Llama-3.2-1B-Instruct-Q4_K_M.gguf \
    testdata/tokenizer_llama.json \
    "Explain quantum computing in one short paragraph." 64 0.0

# One-time setup: real-GGUF tests expect the model under testdata/
ln -s ../models/Llama-3.2-1B-Instruct-Q4_K_M.gguf \
    testdata/Llama-3.2-1B-Instruct-Q4_K_M.gguf

# Run the Rust test suite (CPU/default backend)
cargo test

# Run tests with the Apple Metal feature enabled
cargo test --features metal

# Profile TTFT and decode throughput for three measured runs (after one warmup)
cargo run --release --features metal --bin profile_inference -- \
    models/Llama-3.2-1B-Instruct-Q4_K_M.gguf \
    testdata/tokenizer_llama.json \
    --prompt "Explain quantum computing in one short paragraph." \
    --max-tokens 64 --temperature 0 --warmup 1 --runs 3 \
    --json /tmp/axiom-profile.json --quiet
```

The GGUF loader tests require the local model at the symlinked `testdata/` path;
the smoke and profiler commands load it from `models/`. The profiler reports
TTFT through the first generated token (including prefill); decode throughput
excludes that first token. Use `--help` with `profile_inference` to see all
options.

## Status

- Dense LLaMA: Metal fast path for both prefill and decode; speculative
  decoding (`draft.rs`/`speculative.rs`) with greedy parity and exact
  stochastic verification, wired into `Engine::with_draft_model`.
- Mixture-of-Experts: scaffolding exists (`model/moe.rs` — router, dispatch/
  combine, lazy per-expert weight materialization). Currently being debugged
  against a real MoE model. Not yet on the Metal fast path.
- GGUF-embedded tokenizer loading (`tokenizer::loader::load_from_gguf`): the
  GGUF path loads vocab + scores; a separate `tokenizer.json` is still
  recommended for BPE models with merges.
