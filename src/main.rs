use std::fs;
use std::io::{self, IsTerminal, Read, Write};
use std::path::{Path, PathBuf};

use clap::Parser;
use ferrum_llm::engine::{
    ContentPart, DeviceChoice, Engine, GenerationConfig, GenerationMode, PromptSegment,
    SamplingParams,
};
use ferrum_llm::gguf::GgufFile;
use ferrum_llm::server;

#[derive(Parser, Debug)]
#[command(
    name = "ferrum-llm",
    about = "Zero-framework quantized Rust LLM inference engine with Suffix Automaton speculative decoding"
)]
struct Cli {
    /// Inspect a GGUF file's metadata, architecture, and tensor inventory.
    #[arg(long, value_name = "MODEL.gguf")]
    inspect: Option<PathBuf>,

    /// Path to a GGUF v2/v3 model file for generation, serving, or benchmarking.
    #[arg(short, long, value_name = "MODEL.gguf")]
    model: Option<PathBuf>,

    /// Optional path to a companion vision projector (`mmproj`) GGUF file (auto-discovered when present).
    #[arg(long, value_name = "MMPROJ.gguf")]
    mmproj: Option<PathBuf>,

    /// Image file(s) to include with the prompt (repeatable; requires Gemma-3 mmproj).
    #[arg(long = "image", value_name = "PATH")]
    images: Vec<PathBuf>,

    /// Prompt text to generate a response for (also reads piped stdin when present).
    #[arg(short, long)]
    prompt: Option<String>,

    /// Include file contents in context (repeatable; great for code refactoring & SAM drafting).
    #[arg(short, long = "file", value_name = "PATH")]
    files: Vec<PathBuf>,

    /// System prompt used when applying the chat template.
    #[arg(long, default_value = "You are a helpful, concise assistant.")]
    system: String,

    /// Disable the architecture chat template and feed the raw prompt directly.
    #[arg(long)]
    raw_prompt: bool,

    /// Compute backend: `auto` (Metal GPU on macOS), `metal`, or `cpu`.
    #[arg(long, value_enum, default_value_t = DeviceChoice::Auto)]
    device: DeviceChoice,

    /// Decoding mode: `vanilla` or `spec`.
    #[arg(long, value_enum, default_value_t = GenerationMode::Spec)]
    mode: GenerationMode,

    /// Maximum number of new tokens to generate (default: 128, or 256 in --benchmark mode).
    #[arg(short = 'n', long)]
    max_tokens: Option<usize>,

    /// Maximum KV-cache context length.
    #[arg(long, default_value_t = 4096)]
    ctx_len: usize,

    /// Minimum Suffix Automaton suffix match length to trigger drafting.
    #[arg(long, default_value_t = 2)]
    min_match_len: usize,

    /// Maximum adaptive draft length cap.
    #[arg(long, default_value_t = 7)]
    max_draft_len: usize,

    /// Sampling temperature (`0.0` = greedy argmax).
    #[arg(long, default_value_t = 0.0)]
    temp: f32,

    /// Top-k sampling cutoff (`0` = disabled).
    #[arg(long, default_value_t = 40)]
    top_k: usize,

    /// Top-p (nucleus) sampling threshold.
    #[arg(long, default_value_t = 0.9)]
    top_p: f32,

    /// Deterministic PRNG seed for sampling.
    #[arg(long, default_value_t = 42)]
    seed: u64,

    /// Number of Rayon worker threads (default: auto-tuned for Apple Silicon P-cores).
    #[arg(long)]
    threads: Option<usize>,

    /// Disable live token streaming to stdout.
    #[arg(long)]
    no_stream: bool,

    /// Run both vanilla and speculative decoding and assert bit-for-bit equality (greedy).
    #[arg(long)]
    verify: bool,

    /// Run end-to-end Vanilla vs Speculative benchmark suite and print Markdown table.
    #[arg(long)]
    benchmark: bool,

    /// Run stateful multi-turn interactive REPL chat mode (type `/clear` to reset context).
    #[arg(long)]
    interactive: bool,

    /// Start an OpenAI-compatible HTTP/SSE server (`/v1/chat/completions`, `/v1/models`, `/health`).
    #[arg(long)]
    serve: bool,

    /// Bind host for `--serve`.
    #[arg(long, default_value = "127.0.0.1")]
    host: String,

    /// Bind port for `--serve`.
    #[arg(long, default_value_t = 8080)]
    port: u16,

    /// Open the built-in Web Studio UI in the default browser when `--serve` starts.
    #[arg(long)]
    open: bool,
}

/// Choose an optimal default Rayon thread count for Apple Silicon's heterogeneous
/// P-core / E-core topology (avoids E-core stragglers on tight matmul barriers).
fn default_optimal_threads() -> usize {
    let logical = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);

    #[cfg(target_os = "macos")]
    {
        extern "C" {
            fn sysctlbyname(
                name: *const std::ffi::c_char,
                oldp: *mut std::ffi::c_void,
                oldlenp: *mut usize,
                newp: *mut std::ffi::c_void,
                newlen: usize,
            ) -> i32;
        }
        let mut p_cores: i32 = 0;
        let mut size = std::mem::size_of::<i32>();
        // SAFETY: querying a standard read-only integer sysctl value on macOS.
        let rc = unsafe {
            sysctlbyname(
                c"hw.perflevel0.physicalcpu".as_ptr(),
                (&mut p_cores as *mut i32).cast(),
                &mut size,
                std::ptr::null_mut(),
                0,
            )
        };
        if rc == 0 && p_cores > 0 {
            return ((p_cores as usize) + 2).min(logical);
        }
    }

    logical
}

const BENCH_PROMPTS: [(&str, &str); 3] = [
    (
        "Code Refactor",
        "Refactor the following Rust struct and impl by adding a `tenant_id: u64` field to `MetricsWindow`, accepting `tenant_id` in `new`, and keeping all existing fields, methods, and logic intact:\n\n```rust\npub struct MetricsWindow {\n    pub window_id: u64,\n    pub request_count: u64,\n    pub error_count: u64,\n    pub latency_sum_ms: f64,\n    pub max_latency_ms: f64,\n}\n\nimpl MetricsWindow {\n    pub fn new(window_id: u64) -> Self {\n        Self {\n            window_id,\n            request_count: 0,\n            error_count: 0,\n            latency_sum_ms: 0.0,\n            max_latency_ms: 0.0,\n        }\n    }\n\n    pub fn record(&mut self, latency_ms: f64, is_error: bool) {\n        self.request_count += 1;\n        if is_error {\n            self.error_count += 1;\n        }\n        self.latency_sum_ms += latency_ms;\n        if latency_ms > self.max_latency_ms {\n            self.max_latency_ms = latency_ms;\n        }\n    }\n\n    pub fn mean_latency_ms(&self) -> f64 {\n        if self.request_count == 0 {\n            0.0\n        } else {\n            self.latency_sum_ms / (self.request_count as f64)\n        }\n    }\n\n    pub fn error_rate(&self) -> f64 {\n        if self.request_count == 0 {\n            0.0\n        } else {\n            (self.error_count as f64) / (self.request_count as f64)\n        }\n    }\n}\n```",
    ),
    (
        "JSON Reformat",
        "Reformat the following JSON array by adding `\"currency\": \"USD\"` and `\"in_stock\": true` to every record. Keep every existing key, value, and order exactly:\n\n```json\n[\n  {\"sku\": \"KB-101\", \"name\": \"Mechanical Keyboard\", \"price\": 129.99, \"category\": \"peripherals\"},\n  {\"sku\": \"MS-204\", \"name\": \"Wireless Mouse\", \"price\": 59.50, \"category\": \"peripherals\"},\n  {\"sku\": \"MN-309\", \"name\": \"27-inch Monitor\", \"price\": 349.00, \"category\": \"displays\"},\n  {\"sku\": \"HD-412\", \"name\": \"USB-C Dock\", \"price\": 89.00, \"category\": \"accessories\"},\n  {\"sku\": \"WB-518\", \"name\": \"1080p Webcam\", \"price\": 74.99, \"category\": \"video\"},\n  {\"sku\": \"CH-620\", \"name\": \"Desk Chair Mat\", \"price\": 45.00, \"category\": \"office\"},\n  {\"sku\": \"SP-733\", \"name\": \"Studio Speakers\", \"price\": 199.00, \"category\": \"audio\"},\n  {\"sku\": \"LP-841\", \"name\": \"Laptop Stand\", \"price\": 49.95, \"category\": \"accessories\"}\n]\n```",
    ),
    (
        "Document Summary",
        "Summarize the following release report clearly in bullet points, keeping exact service names and metric numbers:\n\nRelease v4.2 Performance Report:\n- Service `auth-gateway`: p50 latency dropped from 14.2 ms to 11.8 ms, p99 latency dropped from 48.5 ms to 32.1 ms, throughput rose from 4,200 req/s to 5,100 req/s.\n- Service `billing-worker`: p50 latency dropped from 22.4 ms to 18.0 ms, p99 latency dropped from 91.0 ms to 64.3 ms, throughput rose from 1,150 req/s to 1,480 req/s.\n- Service `search-indexer`: p50 latency dropped from 31.6 ms to 24.5 ms, p99 latency dropped from 112.4 ms to 79.2 ms, throughput rose from 2,800 req/s to 3,650 req/s.\n- Service `metrics-collector`: p50 latency dropped from 8.9 ms to 6.7 ms, p99 latency dropped from 27.3 ms to 19.4 ms, throughput rose from 12,500 req/s to 15,800 req/s.\nAll four services (`auth-gateway`, `billing-worker`, `search-indexer`, `metrics-collector`) completed zero-downtime rollout across `us-east-1` and `eu-west-1` with error rate below 0.02%.",
    ),
];

fn run_benchmark(
    engine: &mut Engine,
    arch: &str,
    system: &str,
    max_tokens: usize,
    min_match_len: usize,
    max_draft_len: usize,
) -> Result<(), String> {
    let warmup_prompt = engine.tokenizer.format_chat_prompt(arch, system, "Hi");
    let _ = engine.generate(
        &warmup_prompt,
        &GenerationConfig {
            mode: GenerationMode::Vanilla,
            max_new_tokens: 8,
            min_match_len,
            max_draft_len,
            sampling: SamplingParams::default(),
        },
    );

    println!("| Prompt | Tokens | Vanilla (tok/s) | Spec (tok/s) | Speedup | Accept Rate | Tokens/Step | Lossless |");
    println!("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |");

    let mut total_vanilla_tps = 0.0f64;
    let mut total_spec_tps = 0.0f64;
    let mut total_speedup = 0.0f64;
    let mut total_accept_pct = 0.0f64;
    let mut total_tok_per_step = 0.0f64;
    let mut all_lossless = true;

    for (name, user_prompt) in BENCH_PROMPTS {
        let formatted = engine
            .tokenizer
            .format_chat_prompt(arch, system, user_prompt);
        let vanilla_cfg = GenerationConfig {
            mode: GenerationMode::Vanilla,
            max_new_tokens: max_tokens,
            min_match_len,
            max_draft_len,
            sampling: SamplingParams::default(),
        };
        let spec_cfg = GenerationConfig {
            mode: GenerationMode::Spec,
            ..vanilla_cfg.clone()
        };

        let vanilla = engine.generate(&formatted, &vanilla_cfg);
        let spec = engine.generate(&formatted, &spec_cfg);
        let lossless = vanilla.tokens == spec.tokens;
        all_lossless &= lossless;

        let speedup = if vanilla.telemetry.decode_tok_per_sec > 0.0 {
            spec.telemetry.decode_tok_per_sec / vanilla.telemetry.decode_tok_per_sec
        } else {
            0.0
        };

        total_vanilla_tps += vanilla.telemetry.decode_tok_per_sec;
        total_spec_tps += spec.telemetry.decode_tok_per_sec;
        total_speedup += speedup;
        total_accept_pct += spec.telemetry.acceptance_rate_pct;
        total_tok_per_step += spec.telemetry.mean_tokens_per_step;

        println!(
            "| {} | {} | {:.2} | {:.2} | {:.2}x | {:.2}% | {:.2} | {} |",
            name,
            spec.tokens.len(),
            vanilla.telemetry.decode_tok_per_sec,
            spec.telemetry.decode_tok_per_sec,
            speedup,
            spec.telemetry.acceptance_rate_pct,
            spec.telemetry.mean_tokens_per_step,
            if lossless { "PASS" } else { "FAIL" }
        );
    }

    let count = BENCH_PROMPTS.len() as f64;
    println!(
        "| **Average** | — | **{:.2}** | **{:.2}** | **{:.2}x** | **{:.2}%** | **{:.2}** | **{}** |",
        total_vanilla_tps / count,
        total_spec_tps / count,
        total_speedup / count,
        total_accept_pct / count,
        total_tok_per_step / count,
        if all_lossless { "PASS" } else { "FAIL" }
    );

    if !all_lossless {
        return Err("benchmark detected a lossless equivalence mismatch".to_string());
    }
    Ok(())
}

fn assemble_user_prompt(
    files: &[PathBuf],
    piped_stdin: Option<&str>,
    prompt: Option<&str>,
) -> Result<String, String> {
    let mut parts = Vec::new();
    for path in files {
        let content = fs::read_to_string(path)
            .map_err(|e| format!("failed to read --file {}: {e}", path.display()))?;
        let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("");
        parts.push(format!(
            "File `{}`:\n```{ext}\n{content}\n```",
            path.display()
        ));
    }
    if let Some(stdin_txt) = piped_stdin {
        let trimmed = stdin_txt.trim();
        if !trimmed.is_empty() {
            parts.push(format!("Input:\n```\n{trimmed}\n```"));
        }
    }
    if let Some(p) = prompt {
        if !p.trim().is_empty() {
            parts.push(p.to_string());
        }
    }
    if parts.is_empty() {
        return Err(
            "missing --prompt <text> (or pipe stdin / pass --file / --benchmark / --interactive / --serve)"
                .to_string(),
        );
    }
    Ok(parts.join("\n\n"))
}

/// Auto-discover a compatible Gemma-3 `mmproj` GGUF in the same directory as `model_path`.
fn auto_discover_mmproj(model_path: &Path) -> Option<PathBuf> {
    let model_gguf = GgufFile::open(model_path).ok()?;
    let cfg = model_gguf.model_config().ok()?;
    if cfg.arch != "gemma3" {
        return None;
    }
    let hidden_dim = cfg.hidden_dim;
    let dir = model_path.parent()?;
    let model_stem = model_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_lowercase();

    let mut best: Option<(usize, PathBuf)> = None;
    let entries = fs::read_dir(dir).ok()?;
    for entry in entries.flatten() {
        let path = entry.path();
        if path == model_path {
            continue;
        }
        let Some(name) = path.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        let lower = name.to_lowercase();
        if !lower.ends_with(".gguf") || !lower.contains("mmproj") {
            continue;
        }
        let Ok(gguf) = GgufFile::open(&path) else {
            continue;
        };
        if gguf.get_str("clip.projector_type") != Some("gemma3") {
            continue;
        }
        if gguf.get_usize("clip.vision.projection_dim") != Some(hidden_dim) {
            continue;
        }
        let score = usize::from(!model_stem.is_empty() && lower.contains(&model_stem))
            + usize::from(model_stem.contains("4b") && lower.contains("4b"));
        if best.as_ref().is_none_or(|(bs, _)| score > *bs) {
            best = Some((score, path));
        }
    }
    best.map(|(_, p)| p)
}

fn main() -> Result<(), String> {
    let cli = Cli::parse();

    let threads = cli.threads.unwrap_or_else(default_optimal_threads);
    if threads > 0 {
        let _ = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build_global();
    }

    if let Some(path) = cli.inspect {
        let gguf = GgufFile::open(&path)?;
        gguf.print_summary();
        return Ok(());
    }

    let model_path = cli
        .model
        .ok_or_else(|| "missing --model <path.gguf> (or use --inspect <path.gguf>)".to_string())?;

    let model_name = model_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("ferrum-model")
        .to_string();

    let mmproj_path = cli.mmproj.clone().or_else(|| auto_discover_mmproj(&model_path));
    if let Some(ref mp) = mmproj_path {
        eprintln!(
            "[vision] loading projector: {}",
            mp.file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("mmproj.gguf")
        );
    }

    let mut engine =
        Engine::load_with_device_and_mmproj(&model_path, mmproj_path.as_deref(), cli.ctx_len, cli.device)?;
    let arch = engine.config().arch.clone();

    if cli.serve {
        if cli.open {
            #[cfg(target_os = "macos")]
            {
                let url = format!("http://{}:{}", cli.host, cli.port);
                let _ = std::process::Command::new("open").arg(url).spawn();
            }
        }
        return server::serve(
            &mut engine,
            &cli.host,
            cli.port,
            &model_name,
            cli.mode,
            cli.min_match_len,
            cli.max_draft_len,
        );
    }

    if cli.benchmark {
        eprintln!(
            "Benchmarking {model_name} (arch={arch}, device={}, threads={threads}, max_draft_len={})",
            engine.device_name(),
            cli.max_draft_len
        );
        let max_tokens = cli.max_tokens.unwrap_or(256);
        return run_benchmark(
            &mut engine,
            &arch,
            &cli.system,
            max_tokens,
            cli.min_match_len,
            cli.max_draft_len,
        );
    }

    let max_tokens = cli.max_tokens.unwrap_or(128);
    let sampling = SamplingParams {
        temperature: cli.temp,
        top_k: cli.top_k,
        top_p: cli.top_p,
        seed: cli.seed,
    };

    if cli.interactive {
        let stdin = io::stdin();
        let mut line = String::new();
        let mut first_turn = true;
        eprintln!(
            "ferrum-llm interactive ({model_name}, {arch}, {}, {threads} threads, persistent KV+SAM). Commands: /clear, quit",
            engine.device_name()
        );
        loop {
            print!("\n> ");
            io::stdout().flush().map_err(|e| e.to_string())?;
            line.clear();
            let n = stdin.read_line(&mut line).map_err(|e| e.to_string())?;
            let trimmed = line.trim();
            if n == 0 || trimmed == "quit" {
                break;
            }
            if trimmed == "/clear" {
                engine.reset_session();
                first_turn = true;
                eprintln!("Session cleared.");
                continue;
            }
            if trimmed.is_empty() {
                continue;
            }

            let delta_text = if cli.raw_prompt {
                line.clone()
            } else if first_turn {
                engine
                    .tokenizer
                    .format_chat_prompt(&arch, &cli.system, trimmed)
            } else {
                engine.tokenizer.format_followup_turn(&arch, trimmed)
            };
            let delta_tokens = engine.tokenizer.encode(&delta_text, first_turn);
            first_turn = false;

            let cfg = GenerationConfig {
                mode: cli.mode,
                max_new_tokens: max_tokens,
                min_match_len: cli.min_match_len,
                max_draft_len: cli.max_draft_len,
                sampling,
            };
            println!();
            let out = if cli.no_stream {
                let o = engine.generate_turn_streaming(&delta_tokens, &cfg, |_| {});
                println!("{}", o.text);
                o
            } else {
                let o = engine.generate_turn_streaming(&delta_tokens, &cfg, |chunk| {
                    print!("{chunk}");
                    let _ = io::stdout().flush();
                });
                println!();
                o
            };
            eprintln!("\n{}", out.telemetry);
        }
        return Ok(());
    }

    let piped_stdin = if !io::stdin().is_terminal() {
        let mut buf = String::new();
        io::stdin()
            .read_to_string(&mut buf)
            .map_err(|e| format!("failed to read stdin: {e}"))?;
        Some(buf)
    } else {
        None
    };

    let user_prompt = assemble_user_prompt(&cli.files, piped_stdin.as_deref(), cli.prompt.as_deref())?;

    if !cli.images.is_empty() {
        if !engine.has_vision() {
            return Err(
                "image input requires a compatible Gemma-3 mmproj GGUF (pass --mmproj <path>)"
                    .to_string(),
            );
        }
        let mut user_parts = Vec::with_capacity(cli.images.len() + 1);
        for img_path in &cli.images {
            let bytes = fs::read(img_path)
                .map_err(|e| format!("failed to read image '{}': {e}", img_path.display()))?;
            let (_, encoded) = engine.encode_image_bytes(&bytes)?;
            eprintln!(
                "[vision] encoded {} -> {} tokens in {:.1} ms",
                img_path
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("image"),
                encoded.n_tokens,
                encoded.encode_ms
            );
            user_parts.push(ContentPart::ImageBytes(bytes));
        }
        user_parts.push(ContentPart::Text(user_prompt));

        let mut messages = Vec::new();
        if !cli.system.is_empty() {
            messages.push(("system".to_string(), vec![ContentPart::Text(cli.system.clone())]));
        }
        messages.push(("user".to_string(), user_parts));
        let segments: Vec<PromptSegment> = engine.build_multimodal_segments(&arch, &messages)?;

        if cli.verify {
            let vanilla_cfg = GenerationConfig {
                mode: GenerationMode::Vanilla,
                max_new_tokens: max_tokens,
                min_match_len: cli.min_match_len,
                max_draft_len: cli.max_draft_len,
                sampling: SamplingParams::default(),
            };
            let spec_cfg = GenerationConfig {
                mode: GenerationMode::Spec,
                ..vanilla_cfg.clone()
            };
            let vanilla = engine.generate_multimodal_events(&segments, &vanilla_cfg, |_| true);
            let spec = engine.generate_multimodal_events(&segments, &spec_cfg, |_| true);
            println!("{}\n", spec.text);
            eprintln!("{}\n", vanilla.telemetry);
            eprintln!("{}\n", spec.telemetry);
            if vanilla.tokens == spec.tokens {
                eprintln!(
                    "LOSSLESS VERIFICATION: PASS ({} tokens match bit-for-bit)",
                    spec.tokens.len()
                );
                return Ok(());
            } else {
                return Err(format!(
                    "LOSSLESS VERIFICATION: FAIL (vanilla len {} vs spec len {})",
                    vanilla.tokens.len(),
                    spec.tokens.len()
                ));
            }
        }

        let cfg = GenerationConfig {
            mode: cli.mode,
            max_new_tokens: max_tokens,
            min_match_len: cli.min_match_len,
            max_draft_len: cli.max_draft_len,
            sampling,
        };
        let out = if cli.no_stream {
            let o = engine.generate_multimodal_events(&segments, &cfg, |_| true);
            println!("{}", o.text);
            o
        } else {
            let o = engine.generate_multimodal_events(&segments, &cfg, |ev| {
                print!("{}", ev.text);
                let _ = io::stdout().flush();
                true
            });
            println!();
            o
        };
        eprintln!("\n{}", out.telemetry);
        return Ok(());
    }

    let formatted = if cli.raw_prompt {
        user_prompt
    } else {
        engine
            .tokenizer
            .format_chat_prompt(&arch, &cli.system, &user_prompt)
    };

    if cli.verify {
        let vanilla_cfg = GenerationConfig {
            mode: GenerationMode::Vanilla,
            max_new_tokens: max_tokens,
            min_match_len: cli.min_match_len,
            max_draft_len: cli.max_draft_len,
            sampling: SamplingParams::default(),
        };
        let spec_cfg = GenerationConfig {
            mode: GenerationMode::Spec,
            ..vanilla_cfg.clone()
        };
        let vanilla = engine.generate(&formatted, &vanilla_cfg);
        let spec = engine.generate(&formatted, &spec_cfg);
        println!("{}\n", spec.text);
        eprintln!("{}\n", vanilla.telemetry);
        eprintln!("{}\n", spec.telemetry);
        if vanilla.tokens == spec.tokens {
            eprintln!(
                "LOSSLESS VERIFICATION: PASS ({} tokens match bit-for-bit)",
                spec.tokens.len()
            );
            return Ok(());
        } else {
            return Err(format!(
                "LOSSLESS VERIFICATION: FAIL (vanilla len {} vs spec len {})",
                vanilla.tokens.len(),
                spec.tokens.len()
            ));
        }
    }

    let cfg = GenerationConfig {
        mode: cli.mode,
        max_new_tokens: max_tokens,
        min_match_len: cli.min_match_len,
        max_draft_len: cli.max_draft_len,
        sampling,
    };
    let out = if cli.no_stream {
        let o = engine.generate(&formatted, &cfg);
        println!("{}", o.text);
        o
    } else {
        let o = engine.generate_streaming(&formatted, &cfg, |chunk| {
            print!("{chunk}");
            let _ = io::stdout().flush();
        });
        println!();
        o
    };
    eprintln!("\n{}", out.telemetry);
    Ok(())
}
