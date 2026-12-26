# ferrum-llm

[![CI](https://github.com/Harsh22-06/ferrum-llm/actions/workflows/ci.yml/badge.svg)](https://github.com/Harsh22-06/ferrum-llm/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/Harsh22-06/ferrum-llm?label=Apple%20Silicon)](https://github.com/Harsh22-06/ferrum-llm/releases/latest)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A scratch quantized Transformer inference engine in **Rust** for **Apple Silicon**, built with **zero ML frameworks** and only 5 runtime crates (`memmap2`, `rayon`, `half`, `rustc-hash`, `clap`).  
Runs Qwen2/2.5/3 and Llama-3 GGUF models on **Apple Metal GPU** and **ARMv8.2 `SDOT` CPU**, paired with a **Suffix Automaton speculative decoder** and a native **SwiftUI macOS app**.

### At a Glance
- **Metal GPU v4 (`90–97%` decode, `94–111%` prefill of `llama.cpp`):** Custom MSL decode kernels hit **110.0 GB/s** effective bandwidth on `Qwen2.5-Coder-3B Q4_K_M` (`52.25` vs `55.82 tok/s`). Metal 4 `mpp::tensor_ops::matmul2d` GEMMs + `fa_tensor` FlashAttention (with automatic Metal 3 `simdgroup_matrix` fallback on M1–M4) **beat `llama.cpp` prefill on 3 of 4 models** (`1,401` vs `1,279 tok/s` on 3B `pp512`, `6,852` vs `6,571` on 0.6B `pp256`, `3,821` vs `3,448` on 1B `pp512`).
- **Model-free speculative decoding:** Blumer's online Suffix Automaton (`O(1)` amortized) + `O(1)` KV rollback + **0-ULP batch invariance** across all 9 GGML dtypes — peaking at **1.27–1.42×** vanilla `llama.cpp` on structured tasks.
- **Native macOS app (`Ferrum.app`):** Zero-package SwiftUI client with a Hugging Face GGUF Model Hub (`⌘D`), live Markdown + Qwen3 `<think>` blocks, optional SAM draft highlighting, and a collapsible Analytics sidebar (`⌘⌥I`).
- **CLI + OpenAI API:** Pipe files/stdin, run `--verify`/`--benchmark`, or launch an OpenAI-compatible HTTP/SSE server with an embedded Web Studio UI.

---

## Install (Apple Silicon)

### Prebuilt Release (`macOS 14+`, `arm64`)
Download from [**Releases**](https://github.com/Harsh22-06/ferrum-llm/releases/latest):
- **`Ferrum-v0.1.0-arm64.zip`** — native macOS app (`Ferrum.app`) with bundled engine.
- **`ferrum-llm-v0.1.0-aarch64-apple-darwin.tar.gz`** — standalone CLI + server binary.

```bash
# First launch for ad-hoc signed Ferrum.app (clears quarantine flag)
unzip Ferrum-v0.1.0-arm64.zip && xattr -cr Ferrum.app && open Ferrum.app
```

### Build from Source
```bash
cargo build --release
chmod +x macos/build_app.sh && ./macos/build_app.sh
open Ferrum.app
```

---

## Benchmarks (Apple M5, 16 GB Unified Memory)

Measured against **`llama.cpp 1.2.0`** (`ggml 1.3.0`, `-ngl 99 -fa 1 -r 3` on Metal) on the exact same `.gguf` files (Apple M5: 4 P-cores + 6 E-cores, 8 GPU cores, Metal 4).

### Metal GPU Vanilla Decode (`tg256`) & Prefill (`pp256` / `pp512`)

| Model | `ferrum` Decode | `llama.cpp` Decode | % | Eff. BW | `ferrum` `pp256` | `llama.cpp` `pp256` | % | `ferrum` `pp512` | `llama.cpp` `pp512` | % |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Qwen2.5-0.5B Q4_0` | **228.24 tok/s** | 251.33 tok/s | **90.8%** | 97.9 GB/s | **7,922–8,565** | 8,341 | **95–103%** | **8,407** | 8,923 | **94.2%** |
| `Qwen3-0.6B Q8_0` | **141.96 tok/s** | 156.97 tok/s | **90.4%** | 90.8 GB/s | **6,852** | 6,571 | **104.3%** | **6,777** | 6,469 | **104.8%** |
| `Llama-3.2-1B Q4_K_M` | **126.78 tok/s** | 130.72 tok/s | **97.0%** | 102.4 GB/s | **3,802** | 3,831 | **99.2%** | **3,821** | 3,448 | **110.8%** |
| `Qwen2.5-Coder-3B Q4_K_M` | **52.25 tok/s** | 55.82 tok/s | **93.6%** | **110.0 GB/s** | **1,391** | 1,267 | **109.8%** | **1,401** | 1,279 | **109.5%** |

*Set `FERRUM_METAL_TENSOR_DISABLE=1` to force the Metal 3 `simdgroup_matrix` fallback path used on M1–M4 Macs.*

### SAM Speculative Decode (`--benchmark -n 256 --max-draft-len 7`, All `PASS` Lossless)

| Model | Vanilla Avg | **Spec Avg** | **Spec Peak** | Peak vs `llama.cpp` Vanilla | Accept Rate | Tok/Step |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Qwen2.5-0.5B Q4_0` | 217.77 tok/s | **285.93 tok/s** | **309.24–320.04 tok/s** | **1.23–1.27×** | 76.66% | 3.98 |
| `Qwen3-0.6B Q8_0` | 138.34 tok/s | 131.26 tok/s | 136.72 tok/s | 0.87× | 23.37% | 1.26 |
| `Llama-3.2-1B Q4_K_M` | 120.91 tok/s | **154.62 tok/s** | **178.03 tok/s** | **1.36×** | 71.08% | 3.64 |
| `Qwen2.5-Coder-3B Q4_K_M` | 49.42 tok/s | **56.59–58.60 tok/s** | **70.64–74.09 tok/s** | **1.27–1.33×** | 61.87% | 3.28 |

*`Qwen3-0.6B` shows lower acceptance on short 256-token benchmarks because it spends initial tokens in free-form `<think>` reasoning with minimal verbatim repetition.*

<details>
<summary><strong>More benchmarks:</strong> CPU vs. <code>llama.cpp</code> & Criterion NEON <code>SDOT</code> microbenchmarks</summary>

#### CPU Vanilla (`tg256` & `pp~227` vs `llama.cpp` `-ngl 0`)

| Model | `ferrum` CPU `tg` | `llama.cpp` CPU `tg` | % | `ferrum` CPU `pp` | `llama.cpp` CPU `pp` | % |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Qwen2.5-0.5B Q4_0` | 118.66 tok/s | 195.02 tok/s | 60.8% | 497.66 tok/s | 1,004.70 tok/s | 49.5% |
| `Qwen3-0.6B Q8_0` | 77.14 tok/s | 104.08 tok/s | 74.1% | 357.18 tok/s | 558.74 tok/s | 63.9% |
| `Llama-3.2-1B Q4_K_M` | **72.22 tok/s** | 60.92 tok/s | **118.5%** | **156.46 tok/s** | 143.36 tok/s | **109.1%** |
| `Qwen2.5-Coder-3B Q4_K_M` | **30.66 tok/s** | 23.78 tok/s | **128.9%** | **58.97 tok/s** | 50.10 tok/s | **117.7%** |

*Note: `llama-bench` defaulted to `-t 4` P-cores on CPU, whereas `ferrum-llm` uses `rayon` across all 10 cores. On `Q4_0`/`Q8_0` prefill, `llama.cpp`'s BLAS/Accelerate path remains ~1.6–2× faster.*

#### Criterion CPU Kernel Microbenchmarks (`benches/inference_bench.rs`)

| Format (Shape) | Batch `B` | Scalar | `neon_f32` | **`neon_sdot`** | `SDOT` vs Scalar |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `Q4_0` (`4864 × 896`) | 1 / 8 / 16 | 572 µs / 2.43 ms / 4.69 ms | 116 µs / 266 µs / 1.04 ms | **59.1 / 125.7 / 233.2 µs** | **9.7× / 19.3× / 20.1×** |
| `Q8_0` (`4864 × 896`) | 1 / 8 / 16 | 963 µs / 4.31 ms / 7.08 ms | 122 µs / 311 µs / 866 µs | **67.6 / 128.1 / 246.1 µs** | **14.2× / 33.7× / 28.8×** |
| `Q4_K` (`4864 × 1024`) | 1 / 8 / 16 | 1.67 ms / 5.43 ms / — | 839 µs / 789 µs / — | **54.2 / 155.9 / 294.3 µs** | **30.9× / 34.9× / —** |
| `Q6_K` (`4864 × 1024`) | 1 / 8 / 16 | 1.88 ms / 5.00 ms / 8.98 ms | 1.09 ms / 640 µs / 1.25 ms | **63.4 / 166.1 / 330.4 µs** | **29.7× / 30.1× / 27.2×** |

- `sam_extend_1024`: **30.27 µs** (~30 ns/token) · `sam_propose_draft`: **11.27 ns** · `sam_propose_adaptive_draft`: **11.79 ns**

</details>

---

## Architecture

```mermaid
flowchart LR
    GGUF["GGUF v2/v3 (mmap2)"] --> Parser["gguf.rs + tokenizer.rs"]
    Parser --> GPU["metal.rs + kernels.metal + kernels_m4.metal\n(Metal 4 Tensor GEMM/FA + 0-ULP Decode)"]
    Parser --> CPU["model.rs + quant.rs\n(ARMv8.2 SDOT + f16 KV)"]
    SAM["sam.rs\n(O(1) recency draft)"] --> Engine["engine.rs\n(Verify + Bonus + O(1) Rollback)"]
    GPU --> Engine
    CPU --> Engine
    Engine --> CLI["main.rs\n(CLI / --verify / --benchmark)"]
    Engine --> Server["server.rs + web_ui.html\n(OpenAI HTTP/SSE + Web Studio)"]
    Server --> App["Ferrum.app\n(Native SwiftUI Client)"]
```

- **9 GGML dtypes in MSL & CPU:** `F32`, `F16`, `BF16`, `Q4_0`, `Q5_0`, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`.
- **Dual-library Metal 3 + runtime Metal 4 compilation:** `MTLMathModeFast` for prefill GEMMs, attention, RoPE, norms, and SwiGLU; `MTLMathModeSafe` + `MTLMathFloatingPointFunctionsPrecise` for exact 0-ULP decode and speculative verification. On Apple M5+ (`MTLGPUFamilyMetal4` / `Apple10`), `kernels_m4.metal` compiles at runtime with `MTLLanguageVersion4_0` to run `mpp::tensor_ops::matmul2d` prefill GEMMs (`half × half → float`), `fa_tensor` FlashAttention (`BQ=32, BC=32`), and zero-cast fused FP16 norms/SwiGLU — automatically falling back to Metal 3 `simdgroup_matrix` + tiled FlashAttention on M1–M4 Macs.
- **Zero-copy weights & concurrent dispatch:** Page-aligned `newBufferWithBytesNoCopy` over `memmap2`, `MTLDispatchTypeConcurrent` command encoder with explicit buffer memory barriers.
- **No external runtime stack:** Zero `tokio`, `serde`, `regex`, or Swift packages — the HTTP/1.1 + SSE server, JSON parser, and embedded Web Studio UI are written from scratch.

---

## Supported Models & Scaling

Support is **per architecture, not per parameter count** (hyperparameters come dynamically from `{arch}.*` GGUF metadata):

| Architecture | Tokenizers | Status |
| :--- | :--- | :--- |
| **Qwen2 / Qwen2.5** (`qwen2`) | GPT-2 byte-level BPE | **Verified** (`0.5B Q4_0`, `3B Q4_K_M`, CPU + Metal) |
| **Qwen3 dense** (`qwen3`) | GPT-2 byte-level BPE | **Verified** (`0.6B Q8_0`, CPU + Metal) |
| **Llama 3 / 3.1 / 3.2** (`llama`) | GPT-2 byte-level BPE | **Verified** (`1B Q4_K_M`, CPU + Metal) |
| **Llama 2 / Mistral v0.x** (`llama`) | SentencePiece (`▁` + `<0xXX>`) | **Unit-tested** (tokenizer round-trip) |

Dense `7B–70B+` models in these architectures already work with zero code changes within unified memory and Metal's single-buffer `maxBufferLength` (~12.7 GB on a 16 GB M5 — fits **7B–8B `Q4_K_M`** comfortably). Planned scaling upgrades: per-tensor Metal buffer wrapping (>12 GB models), multi-shard GGUF loading, `Q8_0` KV cache, MoE (`qwen3moe`, `mixtral`), and Gemma 2/3.

---

## CLI & Server Usage

```bash
# Inspect any GGUF file
ferrum-llm --inspect models/qwen3-0.6b-q8_0.gguf

# Generate (--device auto|metal|cpu, --mode spec|vanilla, --max-draft-len 7)
ferrum-llm -m models/qwen2.5-coder-3b-instruct-q4_k_m.gguf -n 256 \
  -p "Write an iterative Rust binary search function."

# Pipe stdin or attach files (ideal for SAM speculative refactoring)
git diff | ferrum-llm -m models/qwen2.5-0.5b-instruct-q4_0.gguf -p "Summarize these changes."
ferrum-llm -m models/qwen2.5-coder-3b-instruct-q4_k_m.gguf --file src/kv_cache.rs \
  -p "Add a doc comment to every public method."

# OpenAI-compatible HTTP/SSE server + embedded Web Studio UI
ferrum-llm -m models/qwen2.5-coder-3b-instruct-q4_k_m.gguf --serve --open --port 8080

# Bit-for-bit greedy parity check & built-in 3-prompt benchmark
ferrum-llm -m models/qwen3-0.6b-q8_0.gguf --device metal --verify -n 128 -p "Write is_prime in Rust."
ferrum-llm -m models/qwen2.5-0.5b-instruct-q4_0.gguf --device metal --benchmark -n 256
```

Pass `"ferrum_trace": true` in `POST /v1/chat/completions` SSE requests for per-token speculative provenance events (`draft_accepted`, `bonus`, `target_correction`, `standard`, `prefill`).

---

## Engineering Notes & Roadmap

- **`Q4_0` split-nibble layout:** Elements `0..15` occupy low nibbles and `16..31` occupy high nibbles (not interleaved).
- **macOS 15+ 0-ULP batch invariance:** `MTLMathModeSafe` alone still leaves `mathFloatingPointFunctions` at `MTLMathFloatingPointFunctionsFast`, causing 1–2 ULP drift between `NR=2` decode and `B=8` verification. Pairing `MTLMathModeSafe` + `MTLMathFloatingPointFunctionsPrecise` with explicit `dot4_exact` + `fma(..., acc)` chains restored **exact 0-ULP equality across all 9 dtypes** while keeping fast math active for prefill GEMMs and attention.
- **Metal v3 roadmap:** Route `B=2..17` speculative verify through `simdgroup_matrix` / fast tiled dequant (recovering `0.5B` spec from `270.9` past `320.9+ tok/s`) and explore larger tiles + Metal 4 tensor ops for prefill.

## Verification
- `cargo clippy --all-targets -- -D warnings` — **0 warnings**
- `swiftc` (`./macos/build_app.sh`) — **0 warnings**
- `cargo test --release` — **37/37 unit + 4/4 integration tests** passed on Apple M5 Metal GPU
- `cargo bench --no-run` — compiles cleanly
