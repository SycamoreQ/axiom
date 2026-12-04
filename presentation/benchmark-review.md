# Axiom vs. vllm-mlx: inference benchmark

## Presentation takeaway

On an Apple M4, Axiom sustained a median **50.2 decode tok/s** across ten prompts;
native vllm-mlx measured **121.0 decode tok/s (2.42×)**. Median TTFT was **516.8
ms for Axiom** and **111.2 ms for vllm-mlx**. Both saw exactly the same prompt
token counts, but the model quantizations and some sampler behavior differ. Use
this as a directional engine comparison, not a perfectly controlled backend-only
or output-quality comparison.

### Scores

Each cell is the median across ten prompt-level medians. A prompt-level median
comes from three measured trials; ranges show the min/max of those ten prompt
medians.

| Metric | Axiom | vllm-mlx |
| --- | ---: | ---: |
| TTFT | 516.8 ms (269.2–3,296.2) | 111.2 ms (67.3–233.6) |
| Decode inter-token latency | 19.94 ms (18.93–22.82) | 8.27 ms (8.09–8.45) |
| Decode throughput | 50.2 tok/s (43.8–52.8) | 121.0 tok/s (118.4–123.6) |
| Overall generated-token throughput | 30.8 tok/s (13.5–39.6) | 96.7 tok/s (31.1–100.8) |

The median of the ten per-prompt decode-rate ratios is 2.42× (range 2.32×–2.71×)
in favor of vllm-mlx. The median per-prompt Axiom/vllm-mlx TTFT ratio is 4.62×
(range 3.90×–14.11×). The longest prompt was 200 input tokens: Axiom TTFT was
3.30 s, compared with 233.6 ms for vllm-mlx.

![Decode throughput by prompt](ten-prompt-decode-throughput.svg)

![TTFT by prompt](ten-prompt-ttft.svg)

Other charts: [inter-token latency](ten-prompt-inter-token-latency.svg) ·
[prompt length vs. TTFT](ten-prompt-length-vs-ttft.svg).

## What the result says

**Axiom strengths:** It runs locally as a Rust inference engine with a native
Metal path and loads the GGUF Q4_K_M artifact directly. Decode performance was
consistent across this prompt set (43.8–52.8 tok/s at prompt-level medians).
That provides a concrete baseline for the Metal implementation and a
self-contained, offline deployment path.

**Axiom weaknesses:** In this run, vllm-mlx had lower TTFT and higher decode
throughput. Axiom's TTFT and overall latency rose sharply on longer prompts,
pointing first to prefill/context processing as an optimization target. This
test was serial and does not establish concurrent-server throughput.

**Next improvements:** Profile prefill separately from decode across context
lengths; optimize attention/prefill and memory movement in the Metal path; move
profiling and text-decoding overhead outside the timed inference region where
appropriate; and rerun with matched model weights/quantization and equivalent
sampler options. Add repeated independent runs and concurrency sweeps before
making broader serving claims. No MSL TFLOP/s is reported because this run did
not capture defensible per-kernel timings and operation counts.

## Method and conditions

- **Host:** Apple M4, 10-core CPU/GPU, 16 GB unified memory, macOS 27.2.1,
  arm64, Metal 4.
- **Axiom model:** Llama 3.2 1B Instruct, GGUF Q4_K_M from bartowski, revision
  `067b946cf014b7c697f3654f621d577a3e3afd1c`; SHA-256
  `6f85a640a97cf2bf5b8e764087b1e83da0fdb51d7c9fab7d0fece9385611df83`.
- **vllm-mlx model/runtime:** `mlx-community/Llama-3.2-1B-Instruct-4bit`,
  revision `08231374eeacb049a0eade7922910865b8fce912`, MLX 4-bit group size 64;
  vllm-mlx 0.6.0, MLX 0.32.5, mlx-lm 0.31.3, Python 3.12.14. This is a
  different quantized model artifact from Axiom's GGUF.
- **Prompt set:** ten prompts across greeting, arithmetic, factual Q&A, coding,
  comparison, explanation, summarization, and reasoning; exact input lengths
  were 17, 25, 26, 24, 35, 31, 44, 200, 58, and 135 tokens. The runner asserts
  token-count parity before recording scores.
- **Trials:** one warmup plus three measured trials per prompt, concurrency 1,
  maximum 64 output tokens, temperature 0, top-p 0.9, top-k 50, repetition
  penalty 1.1. vllm-mlx prefix caching was disabled; model startup was excluded.
  Axiom also uses `no_repeat_ngram_size=3`, unsupported in this vllm-mlx
  release, so output sequences and token counts may differ.
- **Serving environment:** Docker was Linux/arm64 and could not use macOS Metal.
  The approved native macOS vllm-mlx environment was used; the server listened
  on loopback and was stopped after benchmarking. Its startup took 4.05 s,
  excluded from the reported scores.

### Metric definitions and caveats

- Axiom TTFT is the profiler's elapsed time to its first generated token,
  including prompt prefill. vllm-mlx TTFT is client-measured loopback HTTP/SSE
  time to the first streamed token.
- Decode tok/s is recomputed from token timings as `(generated tokens - 1) /
  (last token event time - first token event time)`. The terminal metadata-only
  SSE event is excluded; for all measured vllm-mlx runs, token-event counts
  matched API completion-token usage.
- Overall Axiom tok/s is generated tokens divided by local profiler inference
  time. vllm-mlx overall tok/s is completion tokens divided by client-observed
  request/stream duration. The latter includes loopback serving and parsing, so
  these overall rates are useful end-to-end indicators but not identical timing
  boundaries.
- TTFT includes prompt prefill; decode ITL and decode tok/s exclude the first
  token. This is a serving-path comparison, not a kernel-only comparison.
- Prompt serialization was made explicit and verified with token-count parity.
  Quantization, sampler behavior, completion lengths, and TTFT timing boundaries
  still prevent treating results as a controlled quality or backend-only test.
- vllm-mlx process RSS peaked at 1,292 MB (1,290 MB median sampled); its
  MLX-reported Metal memory peaked at 0.95 GB (0.70 GB active). Axiom profiler
  process high-water RSS had a 3,490 MB median across prompt profiles
  (2,815–3,633 MB). These are different sampling methods and are not a direct
  memory-efficiency comparison. vllm-mlx used an average 0.46 CPU cores during
  its sampled phase; this is not a GPU utilization measure.

## Reproducibility and artifacts

- [`run_10_prompt_comparison.py`](run_10_prompt_comparison.py): runner, timing,
  process profiling, validation assertions, and chart generation. It expects
  the local GGUF, built Axiom profiler, and cached MLX model; set
  `AXIOM_VLLM_MLX_VENV` if the vllm-mlx virtual environment is not at its
  default path.
- [`benchmark-prompts.json`](benchmark-prompts.json): exact prompt set.
- [`ten-prompt-comparison.json`](ten-prompt-comparison.json): measured summary,
  raw per-trial timings, runtime/model metadata, and resource samples.
- [`axiom-10-prompts/`](axiom-10-prompts/): per-prompt Axiom profile files.
- [`axiom-q4_k_m-profile.json`](axiom-q4_k_m-profile.json): earlier separate
  five-trial single-prompt baseline, 354.5 ms TTFT, 54.3 decode tok/s, and
  34.7 overall tok/s.
- [`reported-throughput.svg`](reported-throughput.svg): visualization of that
  earlier Axiom-only baseline.

Historical README claims of 6.1–6.2 and 9.0 tok/s have no retained raw profiles
or conditions and are not used as benchmark evidence.
