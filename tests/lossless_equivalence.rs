use std::path::PathBuf;

use ferrum_llm::engine::{DeviceChoice, Engine, GenerationConfig, GenerationMode};

fn find_test_model() -> Option<PathBuf> {
    if let Ok(path) = std::env::var("FERRUM_TEST_MODEL") {
        let p = PathBuf::from(path);
        if p.exists() {
            return Some(p);
        }
    }
    let default = PathBuf::from("models/qwen2.5-0.5b-instruct-q4_0.gguf");
    if default.exists() {
        return Some(default);
    }
    if let Ok(entries) = std::fs::read_dir("models") {
        for entry in entries.flatten() {
            let p = entry.path();
            if p.extension().and_then(|e| e.to_str()) == Some("gguf") {
                return Some(p);
            }
        }
    }
    None
}

#[test]
fn golden_lossless_equivalence_three_prompts() {
    let Some(model_path) = find_test_model() else {
        eprintln!("Skipping golden_lossless_equivalence_three_prompts: no GGUF model in models/");
        return;
    };

    let mut engine = Engine::load_with_device(&model_path, 2048, DeviceChoice::Cpu)
        .expect("failed to load test model on CPU");
    let arch = engine.config().arch.clone();
    let system = "You are a helpful, precise assistant. Respond directly with the requested output.";

    let prompts: [(&str, &str, bool); 3] = [
        (
            "code_refactor",
            "Refactor the following Rust struct by adding a `tenant_id: u64` field to `SessionRecord` and passing `tenant_id` into `new`. Keep all existing methods, field names, and comments intact:\n\n```rust\npub struct SessionRecord {\n    pub session_id: u64,\n    pub user_id: u64,\n    pub active: bool,\n}\n\nimpl SessionRecord {\n    pub fn new(session_id: u64, user_id: u64) -> Self {\n        Self {\n            session_id,\n            user_id,\n            active: true,\n        }\n    }\n\n    pub fn deactivate(&mut self) {\n        self.active = false;\n    }\n\n    pub fn is_active(&self) -> bool {\n        self.active\n    }\n}\n```",
            true,
        ),
        (
            "json_transform",
            "Transform the following JSON array by adding `\"currency\": \"USD\"` and `\"in_stock\": true` to every item. Preserve all existing keys, values, and order exactly:\n\n```json\n[\n  {\"sku\": \"KB-101\", \"name\": \"Mechanical Keyboard\", \"price\": 129.99, \"category\": \"peripherals\"},\n  {\"sku\": \"MS-204\", \"name\": \"Wireless Mouse\", \"price\": 59.50, \"category\": \"peripherals\"},\n  {\"sku\": \"MN-309\", \"name\": \"27-inch Monitor\", \"price\": 349.00, \"category\": \"displays\"},\n  {\"sku\": \"HD-412\", \"name\": \"USB-C Dock\", \"price\": 89.00, \"category\": \"accessories\"},\n  {\"sku\": \"WB-518\", \"name\": \"1080p Webcam\", \"price\": 74.99, \"category\": \"video\"},\n  {\"sku\": \"CH-620\", \"name\": \"Desk Chair Mat\", \"price\": 45.00, \"category\": \"office\"}\n]\n```",
            true,
        ),
        (
            "open_ended",
            "Explain how a hash table resolves collisions with linear probing versus separate chaining, and compare their cache performance and memory overhead in detail.",
            false,
        ),
    ];

    let max_new_tokens = 128;

    for (name, user_prompt, expect_draft_hits) in prompts {
        let formatted = engine
            .tokenizer
            .format_chat_prompt(&arch, system, user_prompt);

        let vanilla_cfg = GenerationConfig {
            mode: GenerationMode::Vanilla,
            max_new_tokens,
            min_match_len: 2,
            max_draft_len: 16,
            ..GenerationConfig::default()
        };
        let spec_cfg = GenerationConfig {
            mode: GenerationMode::Spec,
            ..vanilla_cfg.clone()
        };

        let vanilla = engine.generate(&formatted, &vanilla_cfg);
        let spec = engine.generate(&formatted, &spec_cfg);

        println!("\n=== Prompt: {name} ===");
        println!("{}", vanilla.telemetry);
        println!("{}", spec.telemetry);

        assert_eq!(
            vanilla.tokens, spec.tokens,
            "bit-for-bit token mismatch on prompt '{name}'"
        );
        assert_eq!(
            vanilla.text, spec.text,
            "decoded text mismatch on prompt '{name}'"
        );
        assert!(
            vanilla.tokens.len() >= 64,
            "prompt '{name}' produced only {} tokens (expected >= 64)",
            vanilla.tokens.len()
        );
        if expect_draft_hits {
            assert!(
                spec.telemetry.draft_tokens_accepted > 0,
                "expected speculative decoding to accept draft tokens on '{name}'"
            );
        }
    }
}

#[test]
fn prefix_cache_reuse_is_lossless() {
    let Some(model_path) = find_test_model() else {
        return;
    };
    let mut engine = Engine::load_with_device(&model_path, 2048, DeviceChoice::Cpu)
        .expect("failed to load test model on CPU");
    let arch = engine.config().arch.clone();
    let system = "You are a helpful coding assistant. Answer concisely.";

    let shared_code = "```rust\npub struct RingBuffer<T> {\n    buf: Vec<Option<T>>,\n    head: usize,\n    tail: usize,\n}\n```";
    let p1 = engine.tokenizer.format_chat_prompt(
        &arch,
        system,
        &format!("Summarize this struct:\n{shared_code}"),
    );
    let p2 = engine.tokenizer.format_chat_prompt(
        &arch,
        system,
        &format!("Summarize this struct and list its fields:\n{shared_code}"),
    );
    let p1_tokens = engine.tokenizer.encode(&p1, true);
    let p2_tokens = engine.tokenizer.encode(&p2, true);

    let cfg = GenerationConfig {
        mode: GenerationMode::Spec,
        max_new_tokens: 64,
        min_match_len: 2,
        max_draft_len: 16,
        ..GenerationConfig::default()
    };

    // Baseline: fresh generation of p2 with empty cache.
    let fresh = engine.generate_tokens(&p2_tokens, &cfg);

    // Warm prefix cache with p1, then run p2 via prefix cache reuse.
    let _ = engine.generate_tokens(&p1_tokens, &cfg);
    let reused = engine.generate_with_prefix_cache_streaming(&p2_tokens, &cfg, |_| {});

    assert!(
        reused.telemetry.prefix_cache_hit > 0,
        "expected positive prefix cache hit"
    );
    assert_eq!(fresh.tokens, reused.tokens, "prefix cache diverged from fresh run");
    assert_eq!(fresh.text, reused.text);
}

#[test]
fn mid_stream_cancellation_preserves_cache_consistency() {
    let Some(model_path) = find_test_model() else {
        return;
    };
    let mut engine = Engine::load_with_device(&model_path, 2048, DeviceChoice::Cpu)
        .expect("failed to load test model on CPU");
    let arch = engine.config().arch.clone();
    let prompt = engine.tokenizer.format_chat_prompt(
        &arch,
        "You are a helpful coding assistant.",
        "List the numbers 1 through 40 with a short note for each.",
    );
    let tokens = engine.tokenizer.encode(&prompt, true);

    let cfg = GenerationConfig {
        mode: GenerationMode::Spec,
        max_new_tokens: 64,
        min_match_len: 2,
        max_draft_len: 7,
        ..GenerationConfig::default()
    };

    let mut events_seen = 0usize;
    let partial = engine.generate_with_prefix_cache_events(&tokens, &cfg, |_ev| {
        events_seen += 1;
        events_seen < 5
    });
    assert!(events_seen >= 5, "expected cancellation callback to fire");
    assert!(
        partial.tokens.len() < cfg.max_new_tokens,
        "expected generation to stop early on cancel"
    );

    // Subsequent prefix-cache reuse after cancellation must still match a fresh run bit-for-bit.
    let reused = engine.generate_with_prefix_cache_events(&tokens, &cfg, |_| true);
    let fresh = engine.generate_tokens(&tokens, &cfg);
    assert_eq!(fresh.tokens, reused.tokens, "post-cancel prefix cache diverged");
    assert_eq!(fresh.text, reused.text);
}

#[test]
fn metal_lossless_equivalence() {
    let Some(model_path) = find_test_model() else {
        return;
    };
    let mut engine = match Engine::load_with_device(&model_path, 2048, DeviceChoice::Metal) {
        Ok(e) => e,
        Err(err) if err.contains("no Metal GPU device") => {
            eprintln!("Skipping metal_lossless_equivalence: {err}");
            return;
        }
        Err(err) => panic!("failed to initialize Metal backend: {err}"),
    };
    let arch = engine.config().arch.clone();
    let system = "You are a helpful, precise assistant. Respond directly with the requested output.";
    let prompt = engine.tokenizer.format_chat_prompt(
        &arch,
        system,
        "Refactor the following Rust struct by adding `tenant_id: u64` and keeping all fields and methods:\n```rust\npub struct SessionRecord {\n    pub session_id: u64,\n    pub user_id: u64,\n}\nimpl SessionRecord {\n    pub fn new(session_id: u64, user_id: u64) -> Self {\n        Self { session_id, user_id }\n    }\n}\n```",
    );

    let vanilla_cfg = GenerationConfig {
        mode: GenerationMode::Vanilla,
        max_new_tokens: 128,
        min_match_len: 2,
        max_draft_len: 16,
        ..GenerationConfig::default()
    };
    let spec_cfg = GenerationConfig {
        mode: GenerationMode::Spec,
        ..vanilla_cfg.clone()
    };

    let vanilla = engine.generate(&prompt, &vanilla_cfg);
    let spec = engine.generate(&prompt, &spec_cfg);
    assert_eq!(vanilla.tokens, spec.tokens, "Metal vanilla vs spec token mismatch");
    assert_eq!(vanilla.text, spec.text, "Metal vanilla vs spec text mismatch");
    assert!(
        spec.telemetry.draft_tokens_accepted > 0,
        "expected Metal speculative decoding to accept draft tokens"
    );
}
