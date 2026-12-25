# ferrum-llm

[![CI](https://github.com/Harsh22-06/ferrum-llm/actions/workflows/ci.yml/badge.svg)](https://github.com/Harsh22-06/ferrum-llm/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A **zero-ML-framework**, scratch quantized Transformer inference engine in **Rust** for **Apple Silicon (`aarch64-apple-darwin`)**, featuring dual compute backends (**Apple Metal GPU v2** + **ARMv8.2 `SDOT` CPU**), a model-free **Suffix Automaton speculative decoder** with **0-ULP batch invariance**, an **`f16` KV cache** with **`O(1)` rollback**, an **OpenAI-compatible HTTP/SSE server**, an embedded **Web Studio UI**, and a native **SwiftUI macOS app (`Ferrum.app`)**.

> **Minimal runtime dependencies:** `memmap2`, `rayon`, `half`, `rustc-hash`, `clap` (+ `criterion` dev-dependency for benchmarks).  
> Zero `candle`, `burn`, `ort`, `tch`, `llama-cpp-rs`, `ggml`, `tokio`, `serde`, `regex`, or external Swift packages.

---

## Highlights

- **Apple Metal GPU v2 backend (`build.rs`, `src/metal_bridge.m`, `src/kernels.metal`, `src/metal.rs`)**:
  - Zero-dependency Objective-C ARC C-ABI shim compiled via `/usr/bin/clang -fobjc-arc` and linked against `Metal` + `Foundation`.
  - Zero-copy page-aligned `newBufferWithBytesNoCopy` over `memmap2` GGUF weights.
  - **Dual `MTLLibrary` compilation:** `MTLMathModeFast` for `simdgroup_matrix` prefill GEMMs, attention, RoPE, norms, and SwiGLU; `MTLMathModeSafe` + `MTLMathFloatingPointFunctionsPrecise` for exact **0-ULP batch-invariant** decode and verification matmuls.
  - **Concurrent command encoder** (`MTLDispatchTypeConcurrent`) with explicit buffer memory barriers (`memoryBarrierWithScope:MTLBarrierScopeBuffers`).
  - All 9 GGML dtypes (`F32`, `F16`, `BF16`, `Q4_0`, `Q5_0`, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`) implemented in MSL:
    - Hardware `simdgroup_matrix` (8×8) prefill GEMMs (`BM=64, BN=32, BK=32`, 8 KB threadgroup memory)
    - Coalesced `NR=2` single-token decode (`_b1`) + matched `dot4_exact` batched (`B=2..17`) kernels
    - Fused `matmul_swiglu_{q4_0,q8_0,q4_k,q6_k}_b1` MLP kernels and fused optional QK-Norm + RoPE + `f16` KV write
    - Vectorized `half4`/`float4` online-softmax causal GQA attention across 8 simdgroups (`-FLT_MAX` fast-math safe)
- **ARMv8.2 `SDOT` CPU backend (`src/quant.rs`, `src/model.rs`)**:
  - Structure-of-Arrays online `Q8_0` activation quantization with precomputed sub-block sums for `Q4_K` mins.
  - Native `vdotq_s32` (`SDOT`) kernels for `Q4_0`, `Q8_0`, `Q4_K`, and `Q6_K`, hardware FP16 (`fcvt`/`fcvtl`/`fcvtn`), fused QKV/SwiGLU/LM-head argmax, and **0-ULP batch invariance**.
- **Online Suffix Automaton speculative decoding (`src/sam.rs`, `src/engine.rs`, `src/kv_cache.rs`)**:
  - Blumer's automaton over `u32` token IDs with `O(1)` amortized `extend`, `min_endpos` + lazy recency tracking, confidence-gated adaptive draft length (`--max-draft-len 7` default), and append-only verified updates.
  - Contiguous `f16` KV cache with `O(1)` `truncate(new_len)` rollback, automatic multi-turn KV+SAM prefix reuse, clean mid-stream cancellation, and greedy + lossless stochastic rejection sampling.
- **Native macOS App & Web Studio (`macos/`, `src/server.rs`, `src/web_ui.html`)**:
  - Pure `SwiftUI` + `AppKit` desktop app (`Ferrum.app`) with local model switching, Hugging Face GGUF **Model Hub** downloader (`⌘D`), persistent chats & Markdown export (`⌘E`), live Markdown rendering (headings, inline code pills, GFM tables, nested lists, copyable code blocks, collapsible Qwen3 `<think>` blocks), optional SAM draft highlighting, a collapsible Analytics sidebar (`⌘⌥I`), and a copyable Local OpenAI API endpoint.
  - Zero-dependency HTTP/1.1 + SSE server (`/v1/chat/completions`, `/v1/models`, `/health`, `/api/benchmark`, `/api/reset`) with embedded dark-mode Web Studio UI and optional `"ferrum_trace": true` per-token provenance events.

---

## Architecture

```mermaid
flowchart LR
    GGUF["GGUF v2/v3 (mmap2)"] --> Parser["gguf.rs + tokenizer.rs"]
    Parser --> GPU["metal.rs + kernels.metal\n(Metal v2: Fast GEMM + Safe/Precise Decode)"]
    Parser --> CPU["model.rs + quant.rs\n(ARMv8.2 SDOT + f16 KV)"]
    SAM["sam.rs\n(O(1) recency draft)"] --> Engine["engine.rs\n(Verify + Bonus + O(1) Rollback)"]
    GPU --> Engine
    CPU --> Engine
    Engine --> CLI["main.rs\n(pipe / --file / --verify / --benchmark)"]
    Engine --> Server["server.rs + web_ui.html\n(OpenAI HTTP/SSE + Web Studio)"]
    Server --> App["Ferrum.app\n(Native SwiftUI Client + Model Hub)"]
```

---

## Benchmarks (Apple M5, 16 GB Unified Memory)

Hardware: **Apple M5** (4 P-cores + 6 E-cores, **8 GPU cores**, Metal 4, `MTLGPUFamilyApple10`, 16 GB unified memory).  
Baseline comparison: **`llama.cpp 1.2.0`** (`ggml 1.3.0`, `-ngl 99 -fa 1 -r 3` on Metal; `-ngl 0 -r 2` on CPU) on the exact same local `.gguf` files.

### Metal GPU Vanilla Decode (`tg256`) — **87.6–91.1% of `llama.cpp`**

| Model | File Size | `ferrum` v1 | **`ferrum` Metal v2** | v1 → v2 | `llama.cpp` | % of `llama.cpp` | Eff. BW (`v2` / `llama.cpp`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Qwen2.5-0.5B Q4_0` | 0.429 GB | 168.69 tok/s | **220.15 tok/s** | +30.5% | 251.33 tok/s | **87.6%** | 94.4 / 107.8 GB/s |
| `Qwen3-0.6B Q8_0` | 0.639 GB | 91.63 tok/s | **137.58 tok/s** | +50.1% | 156.97 tok/s | **87.6%** | 88.0 / 100.4 GB/s |
| `Llama-3.2-1B Q4_K_M` | 0.808 GB | 110.70 tok/s | **119.13 tok/s** | +7.6% | 130.72 tok/s | **91.1%** | 96.2 / 105.6 GB/s |
| `Qwen2.5-Coder-3B Q4_K_M` | 2.105 GB | 41.86 tok/s | **49.58 tok/s** | +18.4% | 55.82 tok/s | **88.8%** | 104.4 / 117.5 GB/s |

### Metal GPU Prefill (`pp~227` vs `llama.cpp` `pp256`) — **3.3×–4.7× Faster**

| Model | `ferrum` v1 | **`ferrum` Metal v2** | v1 → v2 | `llama.cpp` (`-fa 1`) | % of `llama.cpp` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `Qwen2.5-0.5B Q4_0` | 527.26 tok/s | **1,847.00 tok/s** | **3.50×** | 8,340.83 tok/s | 22.1% |
| `Qwen3-0.6B Q8_0` | 460.98 tok/s | **1,503.03 tok/s** | **3.26×** | 6,504.12 tok/s | 23.1% |
| `Llama-3.2-1B Q4_K_M` | 197.88 tok/s | **780.60 tok/s** | **3.94×** | 3,679.22 tok/s | 21.2% |
| `Qwen2.5-Coder-3B Q4_K_M` | 64.84 tok/s | **304.84 tok/s** | **4.70×** | 1,266.92 tok/s | 24.1% |

*(Prompt latency on `3B Q4_K_M` dropped from **3.50 s → 0.74 s**. `llama.cpp` additionally uses Metal 4's tensor API `mul_mm_tensor` on `MTLGPUFamilyApple10`.)*

### SAM Speculative Decode (`--benchmark -n 256 --max-draft-len 7`, All 100% Lossless `PASS`)

| Model | Vanilla Avg | **Spec Avg** | **Spec Peak** | Peak vs `llama.cpp` Vanilla | Accept Rate | Tok/Step |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Qwen2.5-0.5B Q4_0` | 208.63 tok/s | **270.93 tok/s** | **293.00 tok/s** | **1.17×** | 76.66% | 3.98 |
| `Qwen3-0.6B Q8_0` | 132.03 tok/s | 125.89 tok/s | 130.84 tok/s | 0.83× | 23.37% | 1.26 |
| `Llama-3.2-1B Q4_K_M` | 117.99 tok/s | **148.30 tok/s** | **169.82 tok/s** | **1.30×** | 71.08% | 3.64 |
| `Qwen2.5-Coder-3B Q4_K_M` | 49.36 tok/s | **51.88 tok/s** | **63.87 tok/s** | **1.14×** | 61.87% | 3.28 |

*`Qwen3-0.6B` shows lower SAM acceptance on short 256-token prompts because it spends initial tokens in free-form `<think>` reasoning prose with minimal verbatim repetition.*

### CPU Vanilla (`tg256` & `pp~227` vs `llama.cpp` `-ngl 0`)

| Model | `ferrum` CPU `tg` | `llama.cpp` CPU `tg` | % | `ferrum` CPU `pp` | `llama.cpp` CPU `pp` | % |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Qwen2.5-0.5B Q4_0` | 118.66 tok/s | 195.02 tok/s | 60.8% | 497.66 tok/s | 1,004.70 tok/s | 49.5% |
| `Qwen3-0.6B Q8_0` | 77.14 tok/s | 104.08 tok/s | 74.1% | 357.18 tok/s | 558.74 tok/s | 63.9% |
| `Llama-3.2-1B Q4_K_M` | **72.22 tok/s** | 60.92 tok/s | **118.5%** | **156.46 tok/s** | 143.36 tok/s | **109.1%** |
| `Qwen2.5-Coder-3B Q4_K_M` | **30.66 tok/s** | 23.78 tok/s | **128.9%** | **58.97 tok/s** | 50.10 tok/s | **117.7%** |

*Note: `llama-bench` defaulted to `-t 4` P-cores on CPU, whereas `ferrum-llm` uses `rayon` across all 10 cores. On `Q4_0`/`Q8_0` prefill, `llama.cpp`'s BLAS/Accelerate path remains ~1.6–2× faster.*

### Criterion CPU Kernel Microbenchmarks (`benches/inference_bench.rs`)

| Format (Shape) | Batch `B` | Scalar | `neon_f32` | **`neon_sdot`** | `SDOT` vs Scalar |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `Q4_0` (`4864 × 896`) | 1 / 8 / 16 | 572 µs / 2.43 ms / 4.69 ms | 116 µs / 266 µs / 1.04 ms | **59.1 / 125.7 / 233.2 µs** | **9.7× / 19.3× / 20.1×** |
| `Q8_0` (`4864 × 896`) | 1 / 8 / 16 | 963 µs / 4.31 ms / 7.08 ms | 122 µs / 311 µs / 866 µs | **67.6 / 128.1 / 246.1 µs** | **14.2× / 33.7× / 28.8×** |
| `Q4_K` (`4864 × 1024`) | 1 / 8 / 16 | 1.67 ms / 5.43 ms / — | 839 µs / 789 µs / — | **54.2 / 155.9 / 294.3 µs** | **30.9× / 34.9× / —** |
| `Q6_K` (`4864 × 1024`) | 1 / 8 / 16 | 1.88 ms / 5.00 ms / 8.98 ms | 1.09 ms / 640 µs / 1.25 ms | **63.4 / 166.1 / 330.4 µs** | **29.7× / 30.1× / 27.2×** |

- `sam_extend_1024`: **30.27 µs** (~30 ns/token) · `sam_propose_draft`: **11.27 ns** · `sam_propose_adaptive_draft`: **11.79 ns**

---

## Supported Architectures & Scaling to Larger Models

Support is **per architecture, not per parameter count** — hyperparameters are read dynamically from `{arch}.*` GGUF metadata:

| Architecture (`general.architecture`) | Tokenizers | Key Features | Status |
| :--- | :--- | :--- | :--- |
| **Qwen2 / Qwen2.5** (`qwen2`) | GPT-2 byte-level BPE | NeoX RoPE, QKV bias, GQA, SwiGLU | **Verified** (`0.5B Q4_0`, `3B Q4_K_M`, CPU + Metal) |
| **Qwen3 dense** (`qwen3`) | GPT-2 byte-level BPE | Per-head QK-Norm, NeoX RoPE, `q_dim != hidden_dim` | **Verified** (`0.6B Q8_0`, CPU + Metal) |
| **Llama 3 / 3.1 / 3.2** (`llama`) | GPT-2 byte-level BPE | Interleaved RoPE, `rope_freqs.weight`, no QKV bias | **Verified** (`1B Q4_K_M`, CPU + Metal) |
| **Llama 2 / Mistral v0.x** (`llama`) | SentencePiece (`▁` + `<0xXX>`) | Score-priority merges, `[INST] ... [/INST]` | **Unit-tested** (tokenizer round-trip) |

**Running 7B–70B+ models:**
- **Already works today** for any dense `qwen2`, `qwen3`, or `llama` GGUF (7B, 8B, 14B, 32B, 70B) with zero code changes, bounded only by unified memory and Metal's single-buffer `maxBufferLength` (~12.7 GB on a 16 GB M5 — comfortably enough for **7B–8B `Q4_K_M`** models on 16 GB Macs, and larger on 32–128 GB Macs).
- **Planned upgrades for larger models & new families:**
  1. Per-tensor Metal buffer wrapping (bypassing single-buffer `maxBufferLength` for >12 GB models).
  2. Multi-shard GGUF loading (`-00001-of-0000N.gguf`).
  3. Quantized KV cache (`Q8_0`) for long contexts (16K–128K).
  4. New architectures: MoE routing (`qwen3moe`, `mixtral`) and Gemma 2/3 (GeGLU, logit soft-cap, sliding window).

---

## Engineering Notes & Metal v3 Roadmap

- **`Q4_0` split-nibble layout:** GGML stores elements `0..15` in the low nibbles and `16..31` in the high nibbles (not interleaved).
- **macOS 15+ 0-ULP batch invariance discovery:** Setting `MTLMathModeSafe` alone still leaves `mathFloatingPointFunctions` at `MTLMathFloatingPointFunctionsFast` on macOS 15+, which caused 1–2 ULP drift between `NR=2` single-token decode and `B=8` verification (`dot()` contraction order). Pairing `MTLMathModeSafe` + `MTLMathFloatingPointFunctionsPrecise` with explicit `dot4_exact` + `fma(..., acc)` chains restored **exact 0-ULP bit equality across all 9 dtypes** while keeping `MTLMathModeFast` active for prefill GEMMs and attention.
- **Metal v3 targets:**
  - Route `B=2..17` speculative verification through `simdgroup_matrix` / fast tiled dequant (closing the `B=6..8` overhead that held `0.5B` spec to `270.9 tok/s` vs `320.9 tok/s` on v1).
  - Vectorized `half` dequant + larger `BM/BN/BK` tiles (and Metal 4 tensor API exploration on `MTLGPUFamilyApple10`) to push prefill closer to `llama.cpp`.

---

## Quick Start

### Build & Launch Native macOS App (`Ferrum.app`)
```bash
cargo build --release
chmod +x macos/build_app.sh && ./macos/build_app.sh
open Ferrum.app
```

### Launch Web Studio UI + OpenAI-Compatible Server
```bash
target/release/ferrum-llm -m models/qwen2.5-coder-3b-instruct-q4_k_m.gguf \
  --serve --open --host 127.0.0.1 --port 8080
```
- **Web Studio UI:** `http://127.0.0.1:8080/`
- **OpenAI API:** `POST /v1/chat/completions`, `GET /v1/models`
- **Diagnostics:** `GET /health`, `POST /api/benchmark`, `POST /api/reset`
- Pass `"ferrum_trace": true` in `/v1/chat/completions` SSE requests for per-token provenance events.

### CLI Usage
```bash
# Inspect any GGUF file
target/release/ferrum-llm --inspect models/qwen3-0.6b-q8_0.gguf

# Generate (--device auto|metal|cpu, --mode spec|vanilla, --max-draft-len 7)
target/release/ferrum-llm -m models/qwen2.5-coder-3b-instruct-q4_k_m.gguf \
  -n 256 -p "Write an iterative Rust binary search function."

# Pipe stdin or attach files (ideal for SAM speculative refactoring)
git diff | target/release/ferrum-llm -m models/qwen2.5-0.5b-instruct-q4_0.gguf \
  -p "Summarize these changes concisely."
target/release/ferrum-llm -m models/qwen2.5-coder-3b-instruct-q4_k_m.gguf \
  --file src/kv_cache.rs -p "Add a doc comment to every public method."

# Verify bit-for-bit greedy parity or run built-in 3-prompt benchmark
target/release/ferrum-llm -m models/qwen3-0.6b-q8_0.gguf --device metal --verify -n 128 \
  -p "Write a concise Rust function is_prime(n: u64) -> bool."
target/release/ferrum-llm -m models/qwen2.5-0.5b-instruct-q4_0.gguf --device metal --benchmark -n 256

# Full tests & Criterion microbenchmarks
cargo test --release
cargo bench --bench inference_bench
```

---

## Verification Status
- `cargo clippy --all-targets -- -D warnings` — **0 warnings**.
- `swiftc` (`./macos/build_app.sh`) — **0 warnings**.
- `cargo test --release` — **37/37 unit tests** + **4/4 integration tests** passed on live Apple M5 Metal GPU (exact 0-ULP batch invariance across all 9 dtypes, `metal_gemm_matches_scalar`, `metal_transformer_matches_cpu_logits`, `golden_lossless_equivalence_three_prompts`, `prefix_cache_reuse_is_lossless`, `metal_lossless_equivalence`, and `mid_stream_cancellation_preserves_cache_consistency`).
