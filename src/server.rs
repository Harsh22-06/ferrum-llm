use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::engine::{ContentPart, Engine, GenerationConfig, GenerationMode, SamplingParams, Telemetry};

const WEB_UI_HTML: &str = include_str!("web_ui.html");
const DEFAULT_RACE_PROMPT: &str = "Refactor the following Rust struct and impl by adding a `tenant_id: u64` field to `MetricsWindow`, accepting `tenant_id` in `new`, and keeping all existing fields, methods, and logic intact:\n\n```rust\npub struct MetricsWindow {\n    pub window_id: u64,\n    pub request_count: u64,\n    pub error_count: u64,\n    pub latency_sum_ms: f64,\n    pub max_latency_ms: f64,\n}\n\nimpl MetricsWindow {\n    pub fn new(window_id: u64) -> Self {\n        Self {\n            window_id,\n            request_count: 0,\n            error_count: 0,\n            latency_sum_ms: 0.0,\n            max_latency_ms: 0.0,\n        }\n    }\n\n    pub fn record(&mut self, latency_ms: f64, is_error: bool) {\n        self.request_count += 1;\n        if is_error {\n            self.error_count += 1;\n        }\n        self.latency_sum_ms += latency_ms;\n        if latency_ms > self.max_latency_ms {\n            self.max_latency_ms = latency_ms;\n        }\n    }\n}\n```";

const MAX_BODY_BYTES: usize = 16 * 1024 * 1024;
const CORS_HEADERS: &str = "Access-Control-Allow-Origin: *\r\nAccess-Control-Allow-Headers: Content-Type, Authorization\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\n";

/// Start a zero-dependency, OpenAI-compatible HTTP/1.1 + SSE server with built-in Web Studio GUI.
///
/// Endpoints:
/// - `GET /` (embedded zero-dependency Web Studio Workbench UI)
/// - `GET /health`
/// - `GET /v1/models`
/// - `POST /api/reset`
/// - `POST /api/benchmark`
/// - `POST /v1/chat/completions` (streaming SSE with optional `ferrum_trace` + non-streaming JSON)
pub fn serve(
    engine: &mut Engine,
    host: &str,
    port: u16,
    model_name: &str,
    default_mode: GenerationMode,
    min_match_len: usize,
    max_draft_len: usize,
) -> Result<(), String> {
    let addr = format!("{host}:{port}");
    let listener = TcpListener::bind(&addr).map_err(|e| format!("failed to bind {addr}: {e}"))?;
    let arch = engine.config().arch.clone();
    let max_ctx = engine.max_ctx();
    let device = engine.device_name().to_string();

    eprintln!(
        "ferrum-llm listening on http://{addr} (model={model_name}, arch={arch}, device={device}, ctx={max_ctx})"
    );
    eprintln!("  Web Studio : http://{addr}/");
    eprintln!("  OpenAI API : http://{addr}/v1/chat/completions");
    eprintln!("  Health     : http://{addr}/health");

    let mut req_counter = 0u64;
    for incoming in listener.incoming() {
        let mut stream = match incoming {
            Ok(s) => s,
            Err(e) => {
                eprintln!("accept error: {e}");
                continue;
            }
        };
        let _ = stream.set_nodelay(true);
        req_counter += 1;

        if let Err(e) = handle_connection(
            &mut stream,
            engine,
            &arch,
            model_name,
            default_mode,
            min_match_len,
            max_draft_len,
            req_counter,
        ) {
            eprintln!("[req {req_counter}] error: {e}");
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn handle_connection(
    stream: &mut TcpStream,
    engine: &mut Engine,
    arch: &str,
    model_name: &str,
    default_mode: GenerationMode,
    min_match_len: usize,
    max_draft_len: usize,
    req_id: u64,
) -> Result<(), String> {
    let (method, path, body) = match read_http_request(stream) {
        Ok(Some(req)) => req,
        Ok(None) => return Ok(()),
        Err(msg) => {
            let _ = write_json_response(
                stream,
                "400 Bad Request",
                &format!(r#"{{"error":{{"message":"{}"}}}}"#, json_escape(&msg)),
            );
            return Ok(());
        }
    };

    let route = path.split('?').next().unwrap_or(path.as_str());

    if method == "OPTIONS" {
        let resp = format!("HTTP/1.1 204 No Content\r\n{CORS_HEADERS}Content-Length: 0\r\nConnection: close\r\n\r\n");
        let _ = stream.write_all(resp.as_bytes());
        return Ok(());
    }

    match (method.as_str(), route) {
        ("GET", "/") | ("GET", "/index.html") => write_html_response(stream, "200 OK", WEB_UI_HTML),
        ("GET", "/health") => {
            let cfg = engine.config();
            let mode_str = match default_mode {
                GenerationMode::Vanilla => "vanilla",
                GenerationMode::Spec => "spec",
            };
            let mmproj_json = match engine.mmproj_name() {
                Some(name) => format!(r#""{}""#, json_escape(name)),
                None => "null".to_string(),
            };
            let payload = format!(
                r#"{{"status":"ok","model":"{}","arch":"{}","device":"{}","is_metal":{},"has_vision":{},"mmproj":{mmproj_json},"max_ctx":{},"kv_used":{},"n_layers":{},"hidden_dim":{},"vocab_size":{},"sam_states":{},"default_mode":"{mode_str}","default_max_draft":{max_draft_len}}}"#,
                json_escape(model_name),
                json_escape(arch),
                json_escape(engine.device_name()),
                engine.is_metal(),
                engine.has_vision(),
                engine.max_ctx(),
                engine.kv_len(),
                cfg.n_layers,
                cfg.hidden_dim,
                cfg.vocab_size,
                engine.sam_state_count()
            );
            write_json_response(stream, "200 OK", &payload)
        }
        ("GET", "/v1/models") => {
            let payload = format!(
                r#"{{"object":"list","data":[{{"id":"{}","object":"model","created":{},"owned_by":"ferrum-llm"}}]}}"#,
                json_escape(model_name),
                unix_ts()
            );
            write_json_response(stream, "200 OK", &payload)
        }
        ("POST", "/api/reset") => {
            engine.reset_session();
            write_json_response(stream, "200 OK", r#"{"status":"ok"}"#)
        }
        ("POST", "/api/benchmark") => handle_benchmark(
            stream,
            engine,
            arch,
            &body,
            min_match_len,
            max_draft_len,
            req_id,
        ),
        ("POST", "/v1/chat/completions") => handle_chat_completions(
            stream,
            engine,
            arch,
            model_name,
            &body,
            default_mode,
            min_match_len,
            max_draft_len,
            req_id,
        ),
        _ => write_json_response(
            stream,
            "404 Not Found",
            r#"{"error":{"message":"not found"}}"#,
        ),
    }
}

fn handle_benchmark(
    stream: &mut TcpStream,
    engine: &mut Engine,
    arch: &str,
    body: &[u8],
    min_match_len: usize,
    default_max_draft: usize,
    req_id: u64,
) -> Result<(), String> {
    let body_str = std::str::from_utf8(body).unwrap_or("{}");
    let json = if body_str.trim().is_empty() {
        JsonVal::Object(Vec::new())
    } else {
        match parse_json(body_str) {
            Ok(v) => v,
            Err(e) => {
                return write_json_response(
                    stream,
                    "400 Bad Request",
                    &format!(r#"{{"error":{{"message":"invalid JSON: {}"}}}}"#, json_escape(&e)),
                );
            }
        }
    };

    let user_prompt = json
        .get_str("prompt")
        .filter(|s| !s.trim().is_empty())
        .unwrap_or(DEFAULT_RACE_PROMPT);
    let system = json
        .get_str("system")
        .unwrap_or("You are a helpful, concise assistant.");
    let max_tokens = json
        .get_number("max_tokens")
        .map(|n| (n.max(16.0) as usize).min(512))
        .unwrap_or(192);
    let max_draft_len = json
        .get_number("max_draft_len")
        .map(|n| (n.max(1.0) as usize).min(32))
        .unwrap_or(default_max_draft);

    let formatted = engine.tokenizer.format_chat_prompt(arch, system, user_prompt);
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
    let speedup = if vanilla.telemetry.decode_tok_per_sec > 0.0 {
        spec.telemetry.decode_tok_per_sec / vanilla.telemetry.decode_tok_per_sec
    } else {
        0.0
    };

    eprintln!(
        "[req {req_id}] race vanilla={:.1}tok/s spec={:.1}tok/s speedup={:.2}x accept={:.1}% lossless={lossless}",
        vanilla.telemetry.decode_tok_per_sec,
        spec.telemetry.decode_tok_per_sec,
        speedup,
        spec.telemetry.acceptance_rate_pct
    );

    let payload = format!(
        r#"{{"lossless":{lossless},"speedup":{speedup:.3},"vanilla_text":"{}","spec_text":"{}","vanilla":{},"spec":{}}}"#,
        json_escape(&vanilla.text),
        json_escape(&spec.text),
        telemetry_json(&vanilla.telemetry),
        telemetry_json(&spec.telemetry),
    );
    write_json_response(stream, "200 OK", &payload)
}

fn telemetry_json(t: &Telemetry) -> String {
    format!(
        r#"{{"prompt_tokens":{},"prefix_cache_hit":{},"generated_tokens":{},"prefill_ms":{:.2},"decode_ms":{:.2},"prefill_tok_per_sec":{:.2},"decode_tok_per_sec":{:.2},"decode_forward_passes":{},"total_forward_passes":{},"drafts_proposed":{},"draft_tokens_proposed":{},"draft_tokens_accepted":{},"acceptance_rate_pct":{:.2},"mean_tokens_per_step":{:.2}}}"#,
        t.prompt_tokens,
        t.prefix_cache_hit,
        t.generated_tokens,
        t.prefill_ms,
        t.decode_ms,
        t.prefill_tok_per_sec,
        t.decode_tok_per_sec,
        t.decode_forward_passes,
        t.total_forward_passes,
        t.drafts_proposed,
        t.draft_tokens_proposed,
        t.draft_tokens_accepted,
        t.acceptance_rate_pct,
        t.mean_tokens_per_step
    )
}

#[allow(clippy::too_many_arguments)]
fn handle_chat_completions(
    stream: &mut TcpStream,
    engine: &mut Engine,
    arch: &str,
    model_name: &str,
    body: &[u8],
    default_mode: GenerationMode,
    min_match_len: usize,
    max_draft_len: usize,
    req_id: u64,
) -> Result<(), String> {
    let body_str = std::str::from_utf8(body).map_err(|_| "request body must be valid UTF-8")?;
    let json = match parse_json(body_str) {
        Ok(v) => v,
        Err(e) => {
            return write_json_response(
                stream,
                "400 Bad Request",
                &format!(r#"{{"error":{{"message":"invalid JSON: {}"}}}}"#, json_escape(&e)),
            );
        }
    };

    let (rich_messages, has_images) = match extract_rich_messages(&json) {
        Ok((m, hi)) if !m.is_empty() => (m, hi),
        Ok(_) => {
            return write_json_response(
                stream,
                "400 Bad Request",
                r#"{"error":{"message":"messages array must not be empty"}}"#,
            );
        }
        Err(e) => {
            return write_json_response(
                stream,
                "400 Bad Request",
                &format!(r#"{{"error":{{"message":"{}"}}}}"#, json_escape(&e)),
            );
        }
    };

    if has_images && !engine.has_vision() {
        return write_json_response(
            stream,
            "400 Bad Request",
            r#"{"error":{"message":"image input requires a compatible Gemma-3 mmproj vision projector"}}"#,
        );
    }

    let max_tokens = json
        .get_number("max_tokens")
        .or_else(|| json.get_number("max_completion_tokens"))
        .map(|n| n.max(1.0) as usize)
        .unwrap_or(256);
    let temperature = json.get_number("temperature").unwrap_or(0.0) as f32;
    let top_p = json.get_number("top_p").unwrap_or(0.9) as f32;
    let top_k = json
        .get_number("top_k")
        .map(|n| n.max(0.0) as usize)
        .unwrap_or(40);
    let seed = json.get_number("seed").map(|n| n as u64).unwrap_or(42);
    let stream_sse = json.get_bool("stream").unwrap_or(false);
    let ferrum_trace = json.get_bool("ferrum_trace").unwrap_or(false);
    let req_max_draft = json
        .get_number("max_draft_len")
        .map(|n| (n.max(1.0) as usize).min(32))
        .unwrap_or(max_draft_len);
    let req_min_match = json
        .get_number("min_match_len")
        .map(|n| (n.max(1.0) as usize).min(16))
        .unwrap_or(min_match_len);
    let mode = match json.get_str("mode") {
        Some("vanilla") => GenerationMode::Vanilla,
        Some("spec") => GenerationMode::Spec,
        _ => default_mode,
    };

    let max_ctx = engine.max_ctx();
    let multimodal_segments = if has_images {
        match engine.build_multimodal_segments(arch, &rich_messages) {
            Ok(segs) => Some(segs),
            Err(e) => {
                return write_json_response(
                    stream,
                    "400 Bad Request",
                    &format!(r#"{{"error":{{"message":"{}"}}}}"#, json_escape(&e)),
                );
            }
        }
    } else {
        None
    };

    let (prompt_tokens, prompt_len) = if let Some(ref segs) = multimodal_segments {
        let len: usize = segs.iter().map(|s| s.len()).sum();
        (Vec::new(), len)
    } else {
        let text_messages: Vec<(String, String)> = rich_messages
            .iter()
            .map(|(role, parts)| {
                let mut combined = String::new();
                for p in parts {
                    if let ContentPart::Text(t) = p {
                        combined.push_str(t);
                    }
                }
                (role.clone(), combined)
            })
            .collect();
        let formatted = engine.tokenizer.format_messages(arch, &text_messages);
        let toks = engine.tokenizer.encode(&formatted, true);
        let len = toks.len();
        (toks, len)
    };

    if prompt_len >= max_ctx {
        return write_json_response(
            stream,
            "400 Bad Request",
            &format!(
                r#"{{"error":{{"message":"prompt length ({prompt_len}) exceeds context window ({max_ctx})"}}}}"#
            ),
        );
    }

    let cfg = GenerationConfig {
        mode,
        max_new_tokens: max_tokens.min(max_ctx.saturating_sub(prompt_len)),
        min_match_len: req_min_match,
        max_draft_len: req_max_draft,
        sampling: SamplingParams {
            temperature,
            top_k,
            top_p,
            seed,
        },
    };

    let id = format!("chatcmpl-ferrum-{req_id}");
    let created = unix_ts();
    let esc_model = json_escape(model_name);

    if stream_sse {
        let headers = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n{CORS_HEADERS}\r\n"
        );
        stream
            .write_all(headers.as_bytes())
            .map_err(|e| format!("failed to write SSE headers: {e}"))?;
        let _ = stream.flush();

        let mut client_ok = true;
        let mut emit_event = |ev: crate::engine::StreamEvent<'_>| {
            if !client_ok {
                return false;
            }
            let event = if ferrum_trace {
                format!(
                    "data: {{\"id\":\"{id}\",\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":\"{esc_model}\",\"choices\":[{{\"index\":0,\"delta\":{{\"content\":\"{}\"}},\"finish_reason\":null}}],\"ferrum\":{{\"origin\":\"{}\",\"step\":{},\"step_emitted\":{},\"step_drafted\":{}}}}}\n\n",
                    json_escape(ev.text),
                    ev.origin.as_str(),
                    ev.step,
                    ev.step_emitted,
                    ev.step_drafted
                )
            } else {
                format!(
                    "data: {{\"id\":\"{id}\",\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":\"{esc_model}\",\"choices\":[{{\"index\":0,\"delta\":{{\"content\":\"{}\"}},\"finish_reason\":null}}]}}\n\n",
                    json_escape(ev.text)
                )
            };
            if stream.write_all(event.as_bytes()).is_err() || stream.flush().is_err() {
                client_ok = false;
                return false;
            }
            true
        };
        let out = if let Some(ref segs) = multimodal_segments {
            engine.generate_multimodal_events(segs, &cfg, &mut emit_event)
        } else {
            engine.generate_with_prefix_cache_events(&prompt_tokens, &cfg, &mut emit_event)
        };

        let finish_reason = if out.tokens.len() >= cfg.max_new_tokens {
            "length"
        } else {
            "stop"
        };
        if client_ok {
            let final_event = if ferrum_trace {
                format!(
                    "data: {{\"id\":\"{id}\",\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":\"{esc_model}\",\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":\"{finish_reason}\"}}],\"ferrum_telemetry\":{}}}\n\ndata: [DONE]\n\n",
                    telemetry_json(&out.telemetry)
                )
            } else {
                format!(
                    "data: {{\"id\":\"{id}\",\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":\"{esc_model}\",\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":\"{finish_reason}\"}}]}}\n\ndata: [DONE]\n\n"
                )
            };
            let _ = stream.write_all(final_event.as_bytes());
            let _ = stream.flush();
        }

        let t = &out.telemetry;
        eprintln!(
            "[req {req_id}] stream prompt={} (cache_hit={}) gen={} prefill={:.1}tok/s decode={:.1}tok/s accept={:.1}% tok/step={:.2}",
            t.prompt_tokens, t.prefix_cache_hit, t.generated_tokens, t.prefill_tok_per_sec,
            t.decode_tok_per_sec, t.acceptance_rate_pct, t.mean_tokens_per_step
        );
        Ok(())
    } else {
        let out = if let Some(ref segs) = multimodal_segments {
            engine.generate_multimodal_events(segs, &cfg, |_| true)
        } else {
            engine.generate_with_prefix_cache_streaming(&prompt_tokens, &cfg, |_| {})
        };
        let finish_reason = if out.tokens.len() >= cfg.max_new_tokens {
            "length"
        } else {
            "stop"
        };
        let t = &out.telemetry;
        let payload = format!(
            r#"{{"id":"{id}","object":"chat.completion","created":{created},"model":"{esc_model}","choices":[{{"index":0,"message":{{"role":"assistant","content":"{}"}},"finish_reason":"{finish_reason}"}}],"usage":{{"prompt_tokens":{},"completion_tokens":{},"total_tokens":{}}},"ferrum_telemetry":{{"prefix_cache_hit":{},"prefill_tok_per_sec":{:.2},"decode_tok_per_sec":{:.2},"acceptance_rate_pct":{:.2},"mean_tokens_per_step":{:.2}}}}}"#,
            json_escape(&out.text),
            t.prompt_tokens,
            t.generated_tokens,
            t.prompt_tokens + t.generated_tokens,
            t.prefix_cache_hit,
            t.prefill_tok_per_sec,
            t.decode_tok_per_sec,
            t.acceptance_rate_pct,
            t.mean_tokens_per_step
        );
        eprintln!(
            "[req {req_id}] json prompt={} (cache_hit={}) gen={} prefill={:.1}tok/s decode={:.1}tok/s accept={:.1}% tok/step={:.2}",
            t.prompt_tokens, t.prefix_cache_hit, t.generated_tokens, t.prefill_tok_per_sec,
            t.decode_tok_per_sec, t.acceptance_rate_pct, t.mean_tokens_per_step
        );
        write_json_response(stream, "200 OK", &payload)
    }
}

fn read_http_request(stream: &mut TcpStream) -> Result<Option<(String, String, Vec<u8>)>, String> {
    let mut reader = BufReader::new(stream);
    let mut request_line = String::new();
    let n = reader
        .read_line(&mut request_line)
        .map_err(|e| format!("failed to read request line: {e}"))?;
    if n == 0 {
        return Ok(None);
    }
    let mut parts = request_line.split_whitespace();
    let method = parts
        .next()
        .ok_or_else(|| "missing HTTP method".to_string())?
        .to_string();
    let path = parts
        .next()
        .ok_or_else(|| "missing HTTP path".to_string())?
        .to_string();

    let mut content_length = 0usize;
    loop {
        let mut line = String::new();
        let read = reader
            .read_line(&mut line)
            .map_err(|e| format!("failed to read header: {e}"))?;
        if read == 0 || line == "\r\n" || line == "\n" {
            break;
        }
        if let Some((name, val)) = line.split_once(':') {
            if name.trim().eq_ignore_ascii_case("content-length") {
                content_length = val
                    .trim()
                    .parse::<usize>()
                    .map_err(|_| "invalid Content-Length header".to_string())?;
                if content_length > MAX_BODY_BYTES {
                    return Err("request body exceeds maximum allowed size".to_string());
                }
            }
        }
    }

    let mut body = vec![0u8; content_length];
    if content_length > 0 {
        reader
            .read_exact(&mut body)
            .map_err(|e| format!("failed to read request body: {e}"))?;
    }
    Ok(Some((method, path, body)))
}

fn write_html_response(stream: &mut TcpStream, status: &str, body: &str) -> Result<(), String> {
    let resp = format!(
        "HTTP/1.1 {status}\r\nContent-Type: text/html; charset=utf-8\r\n{CORS_HEADERS}Content-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    stream
        .write_all(resp.as_bytes())
        .map_err(|e| format!("failed to write HTML response: {e}"))?;
    let _ = stream.flush();
    Ok(())
}

fn write_json_response(stream: &mut TcpStream, status: &str, body: &str) -> Result<(), String> {
    let resp = format!(
        "HTTP/1.1 {status}\r\nContent-Type: application/json\r\n{CORS_HEADERS}Content-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    stream
        .write_all(resp.as_bytes())
        .map_err(|e| format!("failed to write HTTP response: {e}"))?;
    let _ = stream.flush();
    Ok(())
}

fn unix_ts() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// Escape a string for safe JSON embedding.
pub fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0C}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out
}

// ============================================================================
// Minimal zero-dependency JSON parser for OpenAI API request payloads
// ============================================================================

#[derive(Debug, Clone, PartialEq)]
enum JsonVal {
    Null,
    Bool(bool),
    Number(f64),
    Str(String),
    Array(Vec<JsonVal>),
    Object(Vec<(String, JsonVal)>),
}

impl JsonVal {
    fn get(&self, key: &str) -> Option<&JsonVal> {
        match self {
            JsonVal::Object(pairs) => pairs.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }

    fn get_str(&self, key: &str) -> Option<&str> {
        match self.get(key) {
            Some(JsonVal::Str(s)) => Some(s.as_str()),
            _ => None,
        }
    }

    fn get_number(&self, key: &str) -> Option<f64> {
        match self.get(key) {
            Some(JsonVal::Number(n)) => Some(*n),
            _ => None,
        }
    }

    fn get_bool(&self, key: &str) -> Option<bool> {
        match self.get(key) {
            Some(JsonVal::Bool(b)) => Some(*b),
            _ => None,
        }
    }
}

type RichMessages = Vec<(String, Vec<ContentPart>)>;

#[cfg(test)]
fn extract_messages(root: &JsonVal) -> Result<Vec<(String, String)>, String> {
    let (rich, _) = extract_rich_messages(root)?;
    Ok(rich
        .into_iter()
        .map(|(role, parts)| {
            let mut combined = String::new();
            for p in parts {
                if let ContentPart::Text(t) = p {
                    combined.push_str(&t);
                }
            }
            (role, combined)
        })
        .collect())
}

fn extract_rich_messages(root: &JsonVal) -> Result<(RichMessages, bool), String> {
    let Some(JsonVal::Array(items)) = root.get("messages") else {
        return Err("missing 'messages' array".to_string());
    };
    let mut out = Vec::with_capacity(items.len());
    let mut has_images = false;
    for item in items {
        let role = item
            .get_str("role")
            .ok_or_else(|| "each message must have a string 'role'".to_string())?
            .to_string();
        let mut parts_out = Vec::new();
        match item.get("content") {
            Some(JsonVal::Str(s)) => parts_out.push(ContentPart::Text(s.clone())),
            Some(JsonVal::Array(parts)) => {
                for part in parts {
                    let ptype = part.get_str("type").unwrap_or("text");
                    if ptype == "image_url" {
                        let url = part
                            .get("image_url")
                            .and_then(|o| o.get_str("url"))
                            .ok_or_else(|| "image_url part missing 'image_url.url'".to_string())?;
                        let bytes = parse_data_uri_image(url)?;
                        has_images = true;
                        parts_out.push(ContentPart::ImageBytes(bytes));
                    } else if let Some(txt) = part.get_str("text") {
                        parts_out.push(ContentPart::Text(txt.to_string()));
                    }
                }
            }
            _ => parts_out.push(ContentPart::Text(String::new())),
        };
        out.push((role, parts_out));
    }
    Ok((out, has_images))
}

fn parse_data_uri_image(url: &str) -> Result<Vec<u8>, String> {
    let rest = url
        .strip_prefix("data:")
        .ok_or_else(|| "only data:image/...;base64,... URIs are supported".to_string())?;
    let (meta, b64) = rest
        .split_once(',')
        .ok_or_else(|| "malformed data URI (missing comma)".to_string())?;
    if !meta.starts_with("image/") || !meta.contains(";base64") {
        return Err(format!("unsupported image data URI header: '{meta}'"));
    }
    decode_base64(b64)
}

/// Zero-dependency RFC 4648 base64 decoder ignoring ASCII whitespace.
fn decode_base64(input: &str) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity((input.len() / 4) * 3);
    let mut buf = [0u8; 4];
    let mut count = 0usize;

    let val_of = |b: u8| -> Option<u8> {
        match b {
            b'A'..=b'Z' => Some(b - b'A'),
            b'a'..=b'z' => Some(b - b'a' + 26),
            b'0'..=b'9' => Some(b - b'0' + 52),
            b'+' | b'-' => Some(62),
            b'/' | b'_' => Some(63),
            _ => None,
        }
    };

    for &b in input.as_bytes() {
        if b.is_ascii_whitespace() {
            continue;
        }
        if b == b'=' {
            buf[count] = 255;
            count += 1;
        } else if let Some(v) = val_of(b) {
            buf[count] = v;
            count += 1;
        } else {
            return Err(format!("invalid base64 byte: 0x{b:02x}"));
        }
        if count == 4 {
            let a = buf[0];
            let b = buf[1];
            let c = buf[2];
            let d = buf[3];
            if a == 255 || b == 255 {
                return Err("invalid base64 padding".to_string());
            }
            out.push((a << 2) | (b >> 4));
            if c != 255 {
                out.push((b << 4) | (c >> 2));
                if d != 255 {
                    out.push((c << 6) | d);
                }
            }
            count = 0;
        }
    }
    if count != 0 {
        return Err("truncated base64 input".to_string());
    }
    Ok(out)
}

struct JsonParser<'a> {
    src: &'a [u8],
    pos: usize,
}

fn parse_json(input: &str) -> Result<JsonVal, String> {
    let mut p = JsonParser {
        src: input.as_bytes(),
        pos: 0,
    };
    p.skip_ws();
    let val = p.parse_value()?;
    p.skip_ws();
    Ok(val)
}

impl<'a> JsonParser<'a> {
    fn skip_ws(&mut self) {
        while self.pos < self.src.len() && self.src[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
    }

    fn peek(&self) -> Option<u8> {
        self.src.get(self.pos).copied()
    }

    fn expect_byte(&mut self, expected: u8) -> Result<(), String> {
        match self.peek() {
            Some(b) if b == expected => {
                self.pos += 1;
                Ok(())
            }
            other => Err(format!(
                "expected '{}' at byte {}, got {other:?}",
                expected as char, self.pos
            )),
        }
    }

    fn parse_value(&mut self) -> Result<JsonVal, String> {
        self.skip_ws();
        match self.peek() {
            Some(b'{') => self.parse_object(),
            Some(b'[') => self.parse_array(),
            Some(b'"') => self.parse_string().map(JsonVal::Str),
            Some(b't') => {
                self.expect_lit(b"true")?;
                Ok(JsonVal::Bool(true))
            }
            Some(b'f') => {
                self.expect_lit(b"false")?;
                Ok(JsonVal::Bool(false))
            }
            Some(b'n') => {
                self.expect_lit(b"null")?;
                Ok(JsonVal::Null)
            }
            Some(b'-') | Some(b'0'..=b'9') => self.parse_number().map(JsonVal::Number),
            other => Err(format!("unexpected token {other:?} at byte {}", self.pos)),
        }
    }

    fn expect_lit(&mut self, lit: &[u8]) -> Result<(), String> {
        if self.src[self.pos..].starts_with(lit) {
            self.pos += lit.len();
            Ok(())
        } else {
            Err(format!("invalid literal at byte {}", self.pos))
        }
    }

    fn parse_object(&mut self) -> Result<JsonVal, String> {
        self.expect_byte(b'{')?;
        self.skip_ws();
        let mut pairs = Vec::new();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(JsonVal::Object(pairs));
        }
        loop {
            self.skip_ws();
            let key = self.parse_string()?;
            self.skip_ws();
            self.expect_byte(b':')?;
            let val = self.parse_value()?;
            pairs.push((key, val));
            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                }
                Some(b'}') => {
                    self.pos += 1;
                    break;
                }
                _ => return Err(format!("expected ',' or '}}' at byte {}", self.pos)),
            }
        }
        Ok(JsonVal::Object(pairs))
    }

    fn parse_array(&mut self) -> Result<JsonVal, String> {
        self.expect_byte(b'[')?;
        self.skip_ws();
        let mut items = Vec::new();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(JsonVal::Array(items));
        }
        loop {
            items.push(self.parse_value()?);
            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                }
                Some(b']') => {
                    self.pos += 1;
                    break;
                }
                _ => return Err(format!("expected ',' or ']' at byte {}", self.pos)),
            }
        }
        Ok(JsonVal::Array(items))
    }

    fn parse_string(&mut self) -> Result<String, String> {
        self.expect_byte(b'"')?;
        let mut out = String::new();
        while self.pos < self.src.len() {
            let b = self.src[self.pos];
            if b == b'"' {
                self.pos += 1;
                return Ok(out);
            }
            if b == b'\\' {
                self.pos += 1;
                let esc = *self
                    .src
                    .get(self.pos)
                    .ok_or_else(|| "unterminated escape sequence".to_string())?;
                self.pos += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\u{08}'),
                    b'f' => out.push('\u{0C}'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        let code = self.parse_hex4()?;
                        if (0xD800..=0xDBFF).contains(&code)
                            && self.src[self.pos..].starts_with(b"\\u")
                        {
                            self.pos += 2;
                            let low = self.parse_hex4()?;
                            let full = 0x10000
                                + (((code as u32 - 0xD800) << 10) | (low as u32 - 0xDC00));
                            if let Some(ch) = char::from_u32(full) {
                                out.push(ch);
                            }
                        } else if let Some(ch) = char::from_u32(code as u32) {
                            out.push(ch);
                        }
                    }
                    other => return Err(format!("invalid escape '\\{}'", other as char)),
                }
            } else {
                // Consume valid UTF-8 scalar directly.
                let rest = std::str::from_utf8(&self.src[self.pos..])
                    .map_err(|_| "invalid UTF-8 in JSON string".to_string())?;
                let ch = rest.chars().next().unwrap();
                out.push(ch);
                self.pos += ch.len_utf8();
            }
        }
        Err("unterminated JSON string".to_string())
    }

    fn parse_hex4(&mut self) -> Result<u16, String> {
        if self.pos + 4 > self.src.len() {
            return Err("truncated \\uXXXX escape".to_string());
        }
        let s = std::str::from_utf8(&self.src[self.pos..self.pos + 4])
            .map_err(|_| "invalid \\uXXXX escape".to_string())?;
        self.pos += 4;
        u16::from_str_radix(s, 16).map_err(|_| format!("invalid hex escape '{s}'"))
    }

    fn parse_number(&mut self) -> Result<f64, String> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        while let Some(b) = self.peek() {
            if b.is_ascii_digit() || matches!(b, b'.' | b'e' | b'E' | b'+' | b'-') {
                self.pos += 1;
            } else {
                break;
            }
        }
        let s = std::str::from_utf8(&self.src[start..self.pos])
            .map_err(|_| "invalid number".to_string())?;
        s.parse::<f64>()
            .map_err(|_| format!("invalid JSON number '{s}'"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_openai_chat_request_json() {
        let raw = r#"{
            "model": "qwen2.5-coder-3b",
            "max_tokens": 128,
            "temperature": 0.7,
            "stream": true,
            "messages": [
                {"role": "system", "content": "Be concise."},
                {"role": "user", "content": "Refactor \"foo\" ->\nfn bar() {} \uD83E\uDD80"}
            ]
        }"#;
        let val = parse_json(raw).unwrap();
        assert_eq!(val.get_number("max_tokens"), Some(128.0));
        assert_eq!(val.get_number("temperature"), Some(0.7));
        assert_eq!(val.get_bool("stream"), Some(true));
        let msgs = extract_messages(&val).unwrap();
        assert_eq!(msgs.len(), 2);
        assert_eq!(msgs[0], ("system".into(), "Be concise.".into()));
        assert_eq!(msgs[1].1, "Refactor \"foo\" ->\nfn bar() {} 🦀");
    }

    #[test]
    fn json_escape_round_trips() {
        let s = "hello \"world\" \\ \n\t\r end";
        let escaped = json_escape(s);
        let parsed = parse_json(&format!(r#""{escaped}""#)).unwrap();
        assert_eq!(parsed, JsonVal::Str(s.to_string()));
    }

    #[test]
    fn embedded_web_ui_and_trace_fields_sanity() {
        assert!(WEB_UI_HTML.contains("<!doctype html>"));
        assert!(WEB_UI_HTML.contains("/v1/chat/completions"));
        assert!(WEB_UI_HTML.contains("/api/benchmark"));
        assert!(WEB_UI_HTML.contains("/api/reset"));
        assert!(WEB_UI_HTML.contains("ferrum_trace"));
        assert!(!WEB_UI_HTML.contains("https://"));

        let req = r#"{"ferrum_trace":true,"max_draft_len":7,"min_match_len":3,"messages":[{"role":"user","content":"hi"}]}"#;
        let v = parse_json(req).unwrap();
        assert_eq!(v.get_bool("ferrum_trace"), Some(true));
        assert_eq!(v.get_number("max_draft_len"), Some(7.0));
        assert_eq!(v.get_number("min_match_len"), Some(3.0));

        assert_eq!(crate::engine::TokenOrigin::Prefill.as_str(), "prefill");
        assert_eq!(
            crate::engine::TokenOrigin::DraftAccepted.as_str(),
            "draft_accepted"
        );
        assert_eq!(
            crate::engine::TokenOrigin::TargetCorrection.as_str(),
            "target_correction"
        );
        assert_eq!(crate::engine::TokenOrigin::Bonus.as_str(), "bonus");
    }

    #[test]
    fn base64_and_multimodal_message_parsing() {
        assert_eq!(decode_base64("aGVsbG8=").unwrap(), b"hello");
        assert_eq!(decode_base64("Zm9v\nYmFy").unwrap(), b"foobar");
        assert_eq!(decode_base64("AQID").unwrap(), &[1, 2, 3]);
        assert_eq!(
            parse_data_uri_image("data:image/png;base64,aGVsbG8=").unwrap(),
            b"hello"
        );
        assert!(parse_data_uri_image("https://example.com/img.png").is_err());

        let raw = r#"{
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,AQID"}},
                        {"type": "text", "text": "What is this?"}
                    ]
                }
            ]
        }"#;
        let val = parse_json(raw).unwrap();
        let (msgs, has_images) = extract_rich_messages(&val).unwrap();
        assert!(has_images);
        assert_eq!(msgs.len(), 1);
        assert_eq!(msgs[0].1.len(), 2);
        match &msgs[0].1[0] {
            ContentPart::ImageBytes(b) => assert_eq!(b, &[1, 2, 3]),
            _ => panic!("expected image bytes"),
        }
        match &msgs[0].1[1] {
            ContentPart::Text(t) => assert_eq!(t, "What is this?"),
            _ => panic!("expected text"),
        }
    }
}
