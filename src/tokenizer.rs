use rustc_hash::FxHashMap;

use crate::gguf::GgufFile;

/// Tokenizer backend matching GGUF `tokenizer.ggml.model`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TokenizerKind {
    /// GPT-2 byte-level BPE (Qwen2/2.5/3, Llama-3).
    Gpt2Bpe,
    /// SentencePiece unigram/BPE with `▁` space prefix and `<0xXX>` byte fallback (Llama-2, Mistral).
    SentencePiece,
}

/// GGUF-embedded tokenizer supporting GPT-2 byte-level BPE and SentencePiece.
#[derive(Debug, Clone)]
pub struct Tokenizer {
    kind: TokenizerKind,
    vocab: Vec<String>,
    token_to_id: FxHashMap<String, u32>,
    merge_ranks: FxHashMap<(u32, u32), (usize, u32)>,
    scores: Vec<f32>,
    token_types: Vec<i32>,
    byte_to_char: [char; 256],
    char_to_byte: FxHashMap<char, u8>,
    /// Special tokens sorted longest-first for greedy literal matching during `encode`.
    special_tokens: Vec<(String, u32)>,
    /// Fast lookup of first bytes that can begin any special token.
    special_start_bytes: [bool; 256],
    pub bos_token_id: Option<u32>,
    pub eos_token_id: Option<u32>,
    pub add_bos_token: bool,
    pub add_space_prefix: bool,
    pub stop_tokens: Vec<u32>,
    /// `true` for Qwen2/Qwen3-style single-digit splitting, `false` for Llama-3 up-to-3-digit splitting.
    single_digit_pretok: bool,
}

/// Build the canonical GPT-2 invertible byte <-> Unicode character mapping.
fn build_byte_unicode_tables() -> ([char; 256], FxHashMap<char, u8>) {
    let mut byte_to_char = ['\0'; 256];
    let mut char_to_byte = FxHashMap::with_capacity_and_hasher(256, Default::default());
    let mut extra: u32 = 256;

    for b in 0u16..=255 {
        let is_direct = matches!(b, 33..=126 | 161..=172 | 174..=255);
        let code = if is_direct {
            b as u32
        } else {
            let c = extra;
            extra += 1;
            c
        };
        let ch = char::from_u32(code).expect("valid GPT-2 byte-level unicode scalar");
        byte_to_char[b as usize] = ch;
        char_to_byte.insert(ch, b as u8);
    }

    (byte_to_char, char_to_byte)
}

impl Tokenizer {
    /// Construct a `Tokenizer` from a parsed `GgufFile`.
    pub fn from_gguf(gguf: &GgufFile) -> Result<Self, String> {
        let vocab = gguf
            .metadata
            .get("tokenizer.ggml.tokens")
            .and_then(|v| v.as_string_array())
            .ok_or_else(|| "missing metadata 'tokenizer.ggml.tokens'".to_string())?
            .to_vec();

        let merges = gguf
            .metadata
            .get("tokenizer.ggml.merges")
            .and_then(|v| v.as_string_array())
            .map(|s| s.to_vec())
            .unwrap_or_default();

        let token_types = gguf
            .metadata
            .get("tokenizer.ggml.token_type")
            .and_then(|v| v.as_i32_array())
            .map(|s| s.to_vec())
            .unwrap_or_else(|| vec![1; vocab.len()]);

        let scores = gguf
            .metadata
            .get("tokenizer.ggml.scores")
            .and_then(|v| v.as_f32_array())
            .map(|s| s.to_vec())
            .unwrap_or_default();

        let bos_token_id = gguf
            .metadata
            .get("tokenizer.ggml.bos_token_id")
            .and_then(|v| v.as_u32());
        let eos_token_id = gguf
            .metadata
            .get("tokenizer.ggml.eos_token_id")
            .and_then(|v| v.as_u32());
        let arch = gguf.get_str("general.architecture").unwrap_or("");
        let pre = gguf.get_str("tokenizer.ggml.pre").unwrap_or("");
        let model_type = gguf.get_str("tokenizer.ggml.model").unwrap_or("");
        let kind = if model_type == "llama" || (merges.is_empty() && !scores.is_empty()) {
            TokenizerKind::SentencePiece
        } else {
            TokenizerKind::Gpt2Bpe
        };
        let add_bos_token = gguf
            .get_bool("tokenizer.ggml.add_bos_token")
            .unwrap_or(arch == "llama" || arch.starts_with("gemma"));
        let add_space_prefix = gguf
            .get_bool("tokenizer.ggml.add_space_prefix")
            .unwrap_or(!arch.starts_with("gemma"));
        let single_digit_pretok = pre.contains("qwen") || arch == "qwen2" || arch == "qwen3";

        let mut tok = Self::from_parts(
            vocab,
            &merges,
            token_types,
            bos_token_id,
            eos_token_id,
            add_bos_token,
            single_digit_pretok,
        )?;
        tok.kind = kind;
        tok.scores = scores;
        tok.add_space_prefix = add_space_prefix;
        Ok(tok)
    }

    /// Construct a `Tokenizer` from explicit vocab, merges, and special token settings (SentencePiece mode).
    pub fn from_sentencepiece_parts(
        vocab: Vec<String>,
        scores: Vec<f32>,
        token_types: Vec<i32>,
        bos_token_id: Option<u32>,
        eos_token_id: Option<u32>,
        add_bos_token: bool,
        add_space_prefix: bool,
    ) -> Result<Self, String> {
        let mut tok = Self::from_parts(
            vocab,
            &[],
            token_types,
            bos_token_id,
            eos_token_id,
            add_bos_token,
            false,
        )?;
        tok.kind = TokenizerKind::SentencePiece;
        tok.scores = scores;
        tok.add_space_prefix = add_space_prefix;
        Ok(tok)
    }

    /// Construct a `Tokenizer` from explicit vocab, merges, and special token settings.
    pub fn from_parts(
        vocab: Vec<String>,
        merges: &[String],
        token_types: Vec<i32>,
        bos_token_id: Option<u32>,
        eos_token_id: Option<u32>,
        add_bos_token: bool,
        single_digit_pretok: bool,
    ) -> Result<Self, String> {
        let (byte_to_char, char_to_byte) = build_byte_unicode_tables();

        let mut token_to_id = FxHashMap::with_capacity_and_hasher(vocab.len(), Default::default());
        for (id, tok) in vocab.iter().enumerate() {
            token_to_id.insert(tok.clone(), id as u32);
        }

        let mut merge_ranks = FxHashMap::with_capacity_and_hasher(merges.len(), Default::default());
        for (rank, merge_str) in merges.iter().enumerate() {
            let Some((left, right)) = merge_str.split_once(' ') else {
                continue;
            };
            let (Some(&left_id), Some(&right_id)) =
                (token_to_id.get(left), token_to_id.get(right))
            else {
                continue;
            };
            let mut merged = String::with_capacity(left.len() + right.len());
            merged.push_str(left);
            merged.push_str(right);
            if let Some(&merged_id) = token_to_id.get(&merged) {
                merge_ranks.entry((left_id, right_id)).or_insert((rank, merged_id));
            }
        }

        // Collect control (3) and user-defined special (4) tokens, plus known chat tags.
        let mut special_map: FxHashMap<String, u32> = FxHashMap::default();
        for (id, tok) in vocab.iter().enumerate() {
            let tt = token_types.get(id).copied().unwrap_or(1);
            if (tt == 3 || tt == 4) && !tok.is_empty() {
                special_map.insert(tok.clone(), id as u32);
            }
        }
        for tag in [
            "<|im_start|>",
            "<|im_end|>",
            "<|endoftext|>",
            "<|begin_of_text|>",
            "<|end_of_text|>",
            "<|start_header_id|>",
            "<|end_header_id|>",
            "<|eot_id|>",
            "<bos>",
            "<eos>",
            "<start_of_turn>",
            "<end_of_turn>",
            "<start_of_image>",
            "<end_of_image>",
            "<think>",
            "</think>",
            "[INST]",
            "[/INST]",
            "<s>",
            "</s>",
        ] {
            if let Some(&id) = token_to_id.get(tag) {
                special_map.insert(tag.to_string(), id);
            }
        }
        let mut special_tokens: Vec<(String, u32)> = special_map.into_iter().collect();
        special_tokens.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then_with(|| a.1.cmp(&b.1)));

        let mut special_start_bytes = [false; 256];
        for (s, _) in &special_tokens {
            if let Some(&b) = s.as_bytes().first() {
                special_start_bytes[b as usize] = true;
            }
        }

        let mut stop_tokens = Vec::new();
        if let Some(eos) = eos_token_id {
            stop_tokens.push(eos);
        }
        for tag in [
            "<|im_end|>",
            "<|endoftext|>",
            "<|end_of_text|>",
            "<|eot_id|>",
            "<eos>",
            "<end_of_turn>",
            "</s>",
        ] {
            if let Some(&id) = token_to_id.get(tag) {
                if !stop_tokens.contains(&id) {
                    stop_tokens.push(id);
                }
            }
        }

        Ok(Self {
            kind: TokenizerKind::Gpt2Bpe,
            vocab,
            token_to_id,
            merge_ranks,
            scores: Vec::new(),
            token_types,
            byte_to_char,
            char_to_byte,
            special_tokens,
            special_start_bytes,
            bos_token_id,
            eos_token_id,
            add_bos_token,
            add_space_prefix: false,
            stop_tokens,
            single_digit_pretok,
        })
    }

    #[inline]
    pub fn kind(&self) -> TokenizerKind {
        self.kind
    }

    #[inline]
    pub fn vocab_size(&self) -> usize {
        self.vocab.len()
    }

    #[inline]
    pub fn is_stop_token(&self, token_id: u32) -> bool {
        self.stop_tokens.contains(&token_id)
    }

    #[inline]
    pub fn is_special_token(&self, token_id: u32) -> bool {
        matches!(self.token_types.get(token_id as usize).copied(), Some(3))
    }

    /// Encode text into token IDs, matching special tokens literally and applying
    /// GPT-2 byte-level BPE or SentencePiece merging to regular spans.
    pub fn encode(&self, text: &str, add_bos: bool) -> Vec<u32> {
        let mut out = Vec::new();
        if add_bos && self.add_bos_token {
            if let Some(bos) = self.bos_token_id {
                let already_starts_with_bos = self
                    .vocab
                    .get(bos as usize)
                    .is_some_and(|tok| !tok.is_empty() && text.starts_with(tok.as_str()));
                if !already_starts_with_bos {
                    out.push(bos);
                }
            }
        }

        let mut pos = 0usize;
        let mut span_start = 0usize;
        while pos < text.len() {
            let rest = &text[pos..];
            let matched_special = if self.special_start_bytes[rest.as_bytes()[0] as usize] {
                self.special_tokens
                    .iter()
                    .find(|(s, _)| rest.starts_with(s.as_str()))
            } else {
                None
            };

            if let Some((spec_str, spec_id)) = matched_special {
                if span_start < pos {
                    self.encode_regular(&text[span_start..pos], span_start == 0, &mut out);
                }
                out.push(*spec_id);
                pos += spec_str.len();
                span_start = pos;
            } else {
                let ch = rest.chars().next().unwrap();
                pos += ch.len_utf8();
            }
        }

        if span_start < text.len() {
            self.encode_regular(&text[span_start..], span_start == 0, &mut out);
        }

        out
    }

    fn encode_regular(&self, text: &str, is_start: bool, out: &mut Vec<u32>) {
        match self.kind {
            TokenizerKind::Gpt2Bpe => {
                for piece in pre_tokenize(text, self.single_digit_pretok) {
                    self.encode_piece(piece, out);
                }
            }
            TokenizerKind::SentencePiece => {
                self.encode_span_spm(text, is_start, out);
            }
        }
    }

    fn encode_span_spm(&self, span: &str, prepend_space_prefix: bool, out: &mut Vec<u32>) {
        if span.is_empty() {
            return;
        }
        let mut norm = String::with_capacity(span.len() + 4);
        if prepend_space_prefix && self.add_space_prefix {
            norm.push('\u{2581}');
        }
        for ch in span.chars() {
            if ch == ' ' {
                norm.push('\u{2581}');
            } else {
                norm.push(ch);
            }
        }

        let mut ids: Vec<u32> = Vec::with_capacity(norm.len());
        let mut buf = [0u8; 4];
        for ch in norm.chars() {
            let s = ch.encode_utf8(&mut buf);
            if let Some(&id) = self.token_to_id.get(s) {
                ids.push(id);
            } else {
                for &b in s.as_bytes() {
                    let byte_tok = format!("<0x{b:02X}>");
                    if let Some(&id) = self.token_to_id.get(&byte_tok) {
                        ids.push(id);
                    }
                }
            }
        }

        if ids.len() <= 1 {
            out.extend_from_slice(&ids);
            return;
        }

        if !self.merge_ranks.is_empty() {
            // SentencePiece-BPE mode (e.g., Gemma 3 GGUFs carrying `tokenizer.ggml.merges`).
            loop {
                let mut best_rank = usize::MAX;
                let mut best_idx = 0usize;
                let mut best_merged = 0u32;

                for i in 0..(ids.len() - 1) {
                    if let Some(&(rank, merged_id)) = self.merge_ranks.get(&(ids[i], ids[i + 1])) {
                        if rank < best_rank {
                            best_rank = rank;
                            best_idx = i;
                            best_merged = merged_id;
                        }
                    }
                }

                if best_rank == usize::MAX {
                    break;
                }
                ids[best_idx] = best_merged;
                ids.remove(best_idx + 1);
                if ids.len() <= 1 {
                    break;
                }
            }
        } else {
            let mut merged = String::new();
            loop {
                let mut best_score = f32::NEG_INFINITY;
                let mut best_idx = usize::MAX;
                let mut best_id = 0u32;

                for i in 0..(ids.len() - 1) {
                    let a = &self.vocab[ids[i] as usize];
                    let b = &self.vocab[ids[i + 1] as usize];
                    merged.clear();
                    merged.push_str(a);
                    merged.push_str(b);
                    if let Some(&cand_id) = self.token_to_id.get(&merged) {
                        let sc = self.scores.get(cand_id as usize).copied().unwrap_or(0.0);
                        if sc > best_score {
                            best_score = sc;
                            best_idx = i;
                            best_id = cand_id;
                        }
                    }
                }

                if best_idx == usize::MAX {
                    break;
                }
                ids[best_idx] = best_id;
                ids.remove(best_idx + 1);
                if ids.len() <= 1 {
                    break;
                }
            }
        }

        out.extend_from_slice(&ids);
    }

    fn encode_piece(&self, piece: &str, out: &mut Vec<u32>) {
        let mut encoded = String::with_capacity(piece.len() * 2);
        for &b in piece.as_bytes() {
            encoded.push(self.byte_to_char[b as usize]);
        }

        // Fast path: whole pre-token exists directly in vocab.
        if let Some(&id) = self.token_to_id.get(&encoded) {
            out.push(id);
            return;
        }

        // Split into single byte-level characters.
        let mut ids: Vec<u32> = Vec::with_capacity(piece.len());
        let mut tmp = [0u8; 4];
        for &b in piece.as_bytes() {
            let s = self.byte_to_char[b as usize].encode_utf8(&mut tmp);
            if let Some(&id) = self.token_to_id.get(s) {
                ids.push(id);
            }
        }

        if ids.len() <= 1 {
            out.extend_from_slice(&ids);
            return;
        }

        // Iteratively apply the lowest-rank adjacent BPE merge until convergence.
        loop {
            let mut best_rank = usize::MAX;
            let mut best_idx = 0usize;
            let mut best_merged = 0u32;

            for i in 0..(ids.len() - 1) {
                if let Some(&(rank, merged_id)) = self.merge_ranks.get(&(ids[i], ids[i + 1])) {
                    if rank < best_rank {
                        best_rank = rank;
                        best_idx = i;
                        best_merged = merged_id;
                    }
                }
            }

            if best_rank == usize::MAX {
                break;
            }

            ids[best_idx] = best_merged;
            ids.remove(best_idx + 1);
            if ids.len() <= 1 {
                break;
            }
        }

        out.extend_from_slice(&ids);
    }

    fn push_token_bytes(&self, token_id: u32, skip_special: bool, out: &mut Vec<u8>) {
        let idx = token_id as usize;
        if idx >= self.vocab.len() {
            return;
        }
        if skip_special && self.is_special_token(token_id) {
            return;
        }
        let tok = &self.vocab[idx];
        if self.is_special_token(token_id) {
            out.extend_from_slice(tok.as_bytes());
        } else if self.kind == TokenizerKind::SentencePiece {
            let tt = self.token_types.get(idx).copied().unwrap_or(1);
            if let Some(byte) = parse_spm_byte_token(tok, tt) {
                out.push(byte);
            } else {
                for ch in tok.chars() {
                    if ch == '\u{2581}' {
                        out.push(b' ');
                    } else {
                        let mut buf = [0u8; 4];
                        out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                    }
                }
            }
        } else {
            for ch in tok.chars() {
                if let Some(&b) = self.char_to_byte.get(&ch) {
                    out.push(b);
                } else {
                    let mut buf = [0u8; 4];
                    out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                }
            }
        }
    }

    /// Decode token IDs into a UTF-8 string.
    ///
    /// Accumulates raw bytes across all tokens before UTF-8 conversion so multi-byte
    /// characters split across BPE token boundaries decode accurately.
    pub fn decode(&self, tokens: &[u32], skip_special: bool) -> String {
        let mut bytes: Vec<u8> = Vec::with_capacity(tokens.len() * 4);
        for &id in tokens {
            self.push_token_bytes(id, skip_special, &mut bytes);
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    /// Decode a single token ID for streaming/debugging.
    pub fn decode_token(&self, token: u32) -> String {
        self.decode(&[token], false)
    }

    /// Format a system + user turn using the architecture's standard chat template.
    pub fn format_chat_prompt(&self, arch: &str, system: &str, user: &str) -> String {
        if arch.starts_with("gemma") || self.token_to_id.contains_key("<start_of_turn>") {
            if system.is_empty() {
                format!("<bos><start_of_turn>user\n{user}<end_of_turn>\n<start_of_turn>model\n")
            } else {
                format!(
                    "<bos><start_of_turn>user\n{system}\n\n{user}<end_of_turn>\n<start_of_turn>model\n"
                )
            }
        } else if arch == "llama" && self.token_to_id.contains_key("<|start_header_id|>") {
            format!(
                "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n{system}<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n{user}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
            )
        } else if self.token_to_id.contains_key("<|im_start|>") {
            format!(
                "<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n"
            )
        } else if arch == "llama" {
            if system.is_empty() {
                format!("<s>[INST] {user} [/INST]")
            } else {
                format!("<s>[INST] <<SYS>>\n{system}\n<</SYS>>\n\n{user} [/INST]")
            }
        } else {
            format!("{system}\n\n{user}\n")
        }
    }

    /// Format a subsequent user turn for stateful multi-turn sessions (KV cache already primed).
    pub fn format_followup_turn(&self, arch: &str, user: &str) -> String {
        if arch.starts_with("gemma") || self.token_to_id.contains_key("<start_of_turn>") {
            format!("<end_of_turn>\n<start_of_turn>user\n{user}<end_of_turn>\n<start_of_turn>model\n")
        } else if arch == "llama" && self.token_to_id.contains_key("<|start_header_id|>") {
            format!(
                "<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n{user}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
            )
        } else if self.token_to_id.contains_key("<|im_start|>") {
            format!("<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n")
        } else if arch == "llama" {
            format!("</s><s>[INST] {user} [/INST]")
        } else {
            format!("\n{user}\n")
        }
    }

    /// Format a full list of `(role, content)` chat messages using the architecture's template.
    pub fn format_messages(&self, arch: &str, messages: &[(String, String)]) -> String {
        let mut out = String::new();
        if arch.starts_with("gemma") || self.token_to_id.contains_key("<start_of_turn>") {
            out.push_str("<bos>");
            let mut sys_prefix = String::new();
            let mut first_user = true;
            for (role, content) in messages {
                match role.as_str() {
                    "system" => {
                        if !sys_prefix.is_empty() {
                            sys_prefix.push('\n');
                        }
                        sys_prefix.push_str(content);
                    }
                    "user" => {
                        out.push_str("<start_of_turn>user\n");
                        if first_user && !sys_prefix.is_empty() {
                            out.push_str(&sys_prefix);
                            out.push_str("\n\n");
                            sys_prefix.clear();
                        }
                        first_user = false;
                        out.push_str(content);
                        out.push_str("<end_of_turn>\n");
                    }
                    "assistant" | "model" => {
                        out.push_str("<start_of_turn>model\n");
                        out.push_str(content);
                        out.push_str("<end_of_turn>\n");
                    }
                    _ => {
                        out.push_str("<start_of_turn>user\n");
                        out.push_str(role);
                        out.push_str(": ");
                        out.push_str(content);
                        out.push_str("<end_of_turn>\n");
                    }
                }
            }
            if !sys_prefix.is_empty() {
                out.push_str("<start_of_turn>user\n");
                out.push_str(&sys_prefix);
                out.push_str("<end_of_turn>\n");
            }
            out.push_str("<start_of_turn>model\n");
        } else if arch == "llama" && self.token_to_id.contains_key("<|start_header_id|>") {
            out.push_str("<|begin_of_text|>");
            for (role, content) in messages {
                out.push_str("<|start_header_id|>");
                out.push_str(role);
                out.push_str("<|end_header_id|>\n\n");
                out.push_str(content);
                out.push_str("<|eot_id|>");
            }
            out.push_str("<|start_header_id|>assistant<|end_header_id|>\n\n");
        } else if self.token_to_id.contains_key("<|im_start|>") {
            for (role, content) in messages {
                out.push_str("<|im_start|>");
                out.push_str(role);
                out.push('\n');
                out.push_str(content);
                out.push_str("<|im_end|>\n");
            }
            out.push_str("<|im_start|>assistant\n");
        } else if arch == "llama" {
            let mut sys_prefix = String::new();
            let mut opened = false;
            for (role, content) in messages {
                match role.as_str() {
                    "system" => {
                        if !sys_prefix.is_empty() {
                            sys_prefix.push('\n');
                        }
                        sys_prefix.push_str(content);
                    }
                    "user" => {
                        if !opened {
                            out.push_str("<s>[INST] ");
                            if !sys_prefix.is_empty() {
                                out.push_str("<<SYS>>\n");
                                out.push_str(&sys_prefix);
                                out.push_str("\n<</SYS>>\n\n");
                                sys_prefix.clear();
                            }
                            opened = true;
                        } else {
                            out.push_str("<s>[INST] ");
                        }
                        out.push_str(content);
                        out.push_str(" [/INST]");
                    }
                    "assistant" => {
                        out.push(' ');
                        out.push_str(content);
                        out.push_str("</s>");
                    }
                    _ => {
                        out.push_str(role);
                        out.push_str(": ");
                        out.push_str(content);
                        out.push('\n');
                    }
                }
            }
        } else {
            for (role, content) in messages {
                out.push_str(role);
                out.push_str(": ");
                out.push_str(content);
                out.push('\n');
            }
        }
        out
    }
}

/// Incremental UTF-8 decoder for token-by-token streaming without emitting replacement chars
/// when multi-byte codepoints (e.g., CJK or emoji) span multiple BPE tokens.
#[derive(Debug, Default)]
pub struct StreamDecoder {
    pending_bytes: Vec<u8>,
}

impl StreamDecoder {
    pub fn new() -> Self {
        Self::default()
    }

    /// Append one token's decoded bytes and return the longest valid UTF-8 prefix ready to print.
    pub fn push(&mut self, tokenizer: &Tokenizer, token: u32, skip_special: bool) -> String {
        tokenizer.push_token_bytes(token, skip_special, &mut self.pending_bytes);
        if self.pending_bytes.is_empty() {
            return String::new();
        }
        match std::str::from_utf8(&self.pending_bytes) {
            Ok(valid) => {
                let out = valid.to_owned();
                self.pending_bytes.clear();
                out
            }
            Err(err) => {
                let valid_up_to = err.valid_up_to();
                let out = String::from_utf8(self.pending_bytes[..valid_up_to].to_vec())
                    .expect("prefix validated by from_utf8");
                if err.error_len().is_some() {
                    // Truly invalid byte sequence: emit lossily and clear.
                    let lossy = String::from_utf8_lossy(&self.pending_bytes).into_owned();
                    self.pending_bytes.clear();
                    lossy
                } else {
                    // Incomplete multi-byte UTF-8 tail: retain until subsequent token completes it.
                    self.pending_bytes.drain(..valid_up_to);
                    out
                }
            }
        }
    }

    /// Flush any remaining trailing bytes (e.g., at end of generation).
    pub fn flush(&mut self) -> String {
        if self.pending_bytes.is_empty() {
            return String::new();
        }
        let out = String::from_utf8_lossy(&self.pending_bytes).into_owned();
        self.pending_bytes.clear();
        out
    }
}

/// Pure-Rust pre-tokenizer matching Qwen2 / Llama-3 GPT-2 regex splitting rules.
fn pre_tokenize(text: &str, single_digit: bool) -> Vec<&str> {
    let mut pieces = Vec::new();
    let bytes = text.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;

    while i < len {
        // 1. Case-insensitive English contractions: 's, 't, 're, 've, 'm, 'll, 'd.
        if bytes[i] == b'\'' {
            let rest = &text[i + 1..];
            let mut contraction_len = 0usize;
            for pat in ["re", "ve", "ll", "s", "t", "m", "d"] {
                if rest.len() >= pat.len()
                    && rest.is_char_boundary(pat.len())
                    && rest[..pat.len()].eq_ignore_ascii_case(pat)
                {
                    contraction_len = 1 + pat.len();
                    break;
                }
            }
            if contraction_len > 0 {
                pieces.push(&text[i..i + contraction_len]);
                i += contraction_len;
                continue;
            }
        }

        let ch = next_char(text, i);

        // 2. Digits: 1 digit at a time for Qwen2, up to 3 for Llama-3.
        if ch.is_ascii_digit() {
            let max_digits = if single_digit { 1 } else { 3 };
            let mut end = i + 1;
            let mut count = 1;
            while count < max_digits && end < len && bytes[end].is_ascii_digit() {
                end += 1;
                count += 1;
            }
            pieces.push(&text[i..end]);
            i = end;
            continue;
        }

        // 3. Optional non-alphanumeric, non-newline prefix + 1+ letters.
        if ch.is_alphabetic() {
            let mut end = i + ch.len_utf8();
            while end < len {
                let c = next_char(text, end);
                if c.is_alphabetic() {
                    end += c.len_utf8();
                } else {
                    break;
                }
            }
            pieces.push(&text[i..end]);
            i = end;
            continue;
        }

        if !is_newline(ch) && !ch.is_numeric() {
            let after_prefix = i + ch.len_utf8();
            if after_prefix < len {
                let next_c = next_char(text, after_prefix);
                if next_c.is_alphabetic() {
                    let mut end = after_prefix + next_c.len_utf8();
                    while end < len {
                        let c = next_char(text, end);
                        if c.is_alphabetic() {
                            end += c.len_utf8();
                        } else {
                            break;
                        }
                    }
                    pieces.push(&text[i..end]);
                    i = end;
                    continue;
                }
            }
        }

        // 4. Optional single space + 1+ punctuation/symbol chars + optional trailing newlines.
        if ch == ' ' && i + 1 < len {
            let next_c = next_char(text, i + 1);
            if !next_c.is_whitespace() && !next_c.is_alphabetic() && !next_c.is_numeric() {
                let mut end = i + 1 + next_c.len_utf8();
                while end < len {
                    let c = next_char(text, end);
                    if !c.is_whitespace() && !c.is_alphabetic() && !c.is_numeric() {
                        end += c.len_utf8();
                    } else {
                        break;
                    }
                }
                while end < len && is_newline(next_char(text, end)) {
                    end += next_char(text, end).len_utf8();
                }
                pieces.push(&text[i..end]);
                i = end;
                continue;
            }
        }

        if !ch.is_whitespace() && !ch.is_alphabetic() && !ch.is_numeric() {
            let mut end = i + ch.len_utf8();
            while end < len {
                let c = next_char(text, end);
                if !c.is_whitespace() && !c.is_alphabetic() && !c.is_numeric() {
                    end += c.len_utf8();
                } else {
                    break;
                }
            }
            while end < len && is_newline(next_char(text, end)) {
                end += next_char(text, end).len_utf8();
            }
            pieces.push(&text[i..end]);
            i = end;
            continue;
        }

        // 5. Whitespace runs: `\s*[\r\n]+`, `\s+(?!\S)`, or `\s+`.
        if ch.is_whitespace() {
            let mut end = i;
            let mut last_nl_end = None;
            while end < len {
                let c = next_char(text, end);
                if c.is_whitespace() {
                    end += c.len_utf8();
                    if is_newline(c) {
                        last_nl_end = Some(end);
                    }
                } else {
                    break;
                }
            }

            if let Some(nl_end) = last_nl_end {
                pieces.push(&text[i..nl_end]);
                i = nl_end;
            } else if end < len && end - i > 1 {
                // Keep the final space attached to the following word (`\s+(?!\S)`).
                let last_ws_start = prev_char_start(text, end);
                pieces.push(&text[i..last_ws_start]);
                i = last_ws_start;
            } else {
                pieces.push(&text[i..end]);
                i = end;
            }
            continue;
        }

        // Fallback single codepoint (e.g., non-ASCII numeric).
        let end = i + ch.len_utf8();
        pieces.push(&text[i..end]);
        i = end;
    }

    pieces
}

#[inline]
fn next_char(text: &str, idx: usize) -> char {
    text[idx..].chars().next().unwrap()
}

#[inline]
fn prev_char_start(text: &str, end: usize) -> usize {
    let mut start = end - 1;
    while start > 0 && !text.is_char_boundary(start) {
        start -= 1;
    }
    start
}

#[inline]
fn is_newline(ch: char) -> bool {
    ch == '\n' || ch == '\r'
}

#[inline]
fn parse_spm_byte_token(tok: &str, token_type: i32) -> Option<u8> {
    if (token_type == 6 || tok.len() == 6)
        && tok.len() == 6
        && tok.starts_with("<0x")
        && tok.ends_with('>')
    {
        return u8::from_str_radix(&tok[3..5], 16).ok();
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;
    use std::path::Path;

    #[test]
    fn gpt2_byte_unicode_is_bijection() {
        let (b2c, c2b) = build_byte_unicode_tables();
        let mut seen = HashSet::new();
        for b in 0u8..=255 {
            let ch = b2c[b as usize];
            assert!(seen.insert(ch), "duplicate mapping for byte {b}");
            assert_eq!(c2b.get(&ch), Some(&b), "inverse mismatch for byte {b}");
        }
        assert_eq!(c2b.len(), 256);
    }

    #[test]
    fn synthetic_bpe_merges_and_special_tokens() {
        let (b2c, _) = build_byte_unicode_tables();
        let mut vocab: Vec<String> = (0u8..=255).map(|b| b2c[b as usize].to_string()).collect();
        let mut types = vec![1i32; 256];

        // Add merged tokens: "he", "ll", "hell", "hello", and special "<|im_start|>".
        for tok in ["he", "ll", "hell", "hello"] {
            vocab.push(tok.to_string());
            types.push(1);
        }
        let spec_id = vocab.len() as u32;
        vocab.push("<|im_start|>".to_string());
        types.push(3);

        let merges = vec![
            "h e".to_string(),
            "l l".to_string(),
            "he ll".to_string(),
            "hell o".to_string(),
        ];

        let tok = Tokenizer::from_parts(vocab, &merges, types, None, Some(spec_id), false, true)
            .unwrap();
        let encoded = tok.encode("<|im_start|>hello", false);
        assert_eq!(encoded[0], spec_id);
        assert_eq!(encoded[1], 259); // "hello"
        assert_eq!(tok.decode(&encoded, false), "<|im_start|>hello");
        assert_eq!(tok.decode(&encoded, true), "hello");
    }

    #[test]
    fn stream_decoder_handles_split_utf8_emoji() {
        let (b2c, _) = build_byte_unicode_tables();
        let vocab: Vec<String> = (0u8..=255).map(|b| b2c[b as usize].to_string()).collect();
        let types = vec![1i32; 256];
        let tok = Tokenizer::from_parts(vocab, &[], types, None, None, false, true).unwrap();

        let emoji = "🦀";
        let bytes = emoji.as_bytes();
        assert_eq!(bytes.len(), 4);

        let mut dec = StreamDecoder::new();
        assert_eq!(dec.push(&tok, bytes[0] as u32, true), "");
        assert_eq!(dec.push(&tok, bytes[1] as u32, true), "");
        assert_eq!(dec.push(&tok, bytes[2] as u32, true), "");
        assert_eq!(dec.push(&tok, bytes[3] as u32, true), "🦀");
        assert_eq!(dec.flush(), "");
    }

    #[test]
    fn image_boundary_tags_encode_as_single_special_tokens() {
        let (b2c, _) = build_byte_unicode_tables();
        let mut vocab: Vec<String> = (0u8..=255).map(|b| b2c[b as usize].to_string()).collect();
        let mut types = vec![1i32; 256];
        let soi_id = vocab.len() as u32;
        vocab.push("<start_of_image>".to_string());
        types.push(3);
        let eoi_id = vocab.len() as u32;
        vocab.push("<end_of_image>".to_string());
        types.push(3);

        let tok = Tokenizer::from_parts(vocab, &[], types, None, None, false, false).unwrap();
        let encoded = tok.encode("<start_of_image><end_of_image>", false);
        assert_eq!(encoded, vec![soi_id, eoi_id]);
        assert!(tok.is_special_token(soi_id));
        assert!(tok.is_special_token(eoi_id));
    }

    #[test]
    fn real_gguf_tokenizer_round_trip() {
        let model_path = Path::new("models/qwen2.5-0.5b-instruct-q4_0.gguf");
        if !model_path.exists() {
            return;
        }
        let gguf = GgufFile::open(model_path).unwrap();
        let tok = Tokenizer::from_gguf(&gguf).unwrap();

        let samples = [
            "Hello, world! This is ferrum-llm.",
            "fn fib(n: u64) -> u64 {\n    let (mut a, mut b) = (0, 1);\n    for _ in 0..n { (a, b) = (b, a + b); }\n    a\n}",
            "{\"id\": 42, \"items\": [\"alpha\", \"beta\", 3.14], \"ok\": true}",
            "   Indented lines\n\n   with blank line\tand tabs! 1234567890",
            "Unicode: café, naïve, 日本語, 🚀🦀✨, don't, I've, we'll!",
            "<|im_start|>system\nYou are helpful.<|im_end|>\n<|im_start|>user\nHi!<|im_end|>\n<|im_start|>assistant\n",
        ];

        for s in samples {
            let ids = tok.encode(s, false);
            assert!(!ids.is_empty());
            let decoded = tok.decode(&ids, false);
            assert_eq!(decoded, s, "round-trip mismatch for sample: {s:?}");
        }
    }

    #[test]
    fn no_duplicate_bos_when_prompt_starts_with_bos() {
        let (b2c, _) = build_byte_unicode_tables();
        let mut vocab: Vec<String> = (0u8..=255).map(|b| b2c[b as usize].to_string()).collect();
        let mut types = vec![1i32; 256];
        let bos_id = vocab.len() as u32;
        vocab.push("<|begin_of_text|>".to_string());
        types.push(3);

        let tok =
            Tokenizer::from_parts(vocab, &[], types, Some(bos_id), None, true, false).unwrap();

        let with_prefix = tok.encode("<|begin_of_text|>hi", true);
        assert_eq!(with_prefix.iter().filter(|&&id| id == bos_id).count(), 1);
        assert_eq!(with_prefix[0], bos_id);

        let without_prefix = tok.encode("hi", true);
        assert_eq!(without_prefix.iter().filter(|&&id| id == bos_id).count(), 1);
        assert_eq!(without_prefix[0], bos_id);
        assert_eq!(with_prefix, without_prefix);
    }

    #[test]
    fn sentencepiece_encode_decode_round_trip() {
        let mut vocab = Vec::new();
        let mut scores = Vec::new();
        let mut types = Vec::new();

        // Add byte fallback tokens <0x00>..<0xFF> with token_type = 6.
        for b in 0u8..=255 {
            vocab.push(format!("<0x{b:02X}>"));
            scores.push(-10.0);
            types.push(6);
        }
        let add = |v: &mut Vec<String>, s: &mut Vec<f32>, t: &mut Vec<i32>, tok: &str, sc: f32, ty: i32| {
            let id = v.len() as u32;
            v.push(tok.to_string());
            s.push(sc);
            t.push(ty);
            id
        };

        let bos = add(&mut vocab, &mut scores, &mut types, "<s>", 0.0, 3);
        let eos = add(&mut vocab, &mut scores, &mut types, "</s>", 0.0, 3);
        add(&mut vocab, &mut scores, &mut types, "\u{2581}", 0.0, 1);
        for ch in ['h', 'e', 'l', 'o', 'w', 'r', 'd', '!'] {
            add(&mut vocab, &mut scores, &mut types, &ch.to_string(), 0.0, 1);
        }
        // Score-priority merges.
        add(&mut vocab, &mut scores, &mut types, "he", 1.0, 1);
        add(&mut vocab, &mut scores, &mut types, "ll", 5.0, 1);
        let tok_hello = add(&mut vocab, &mut scores, &mut types, "\u{2581}hello", 10.0, 1);
        add(&mut vocab, &mut scores, &mut types, "\u{2581}h", 2.0, 1);
        add(&mut vocab, &mut scores, &mut types, "\u{2581}he", 3.0, 1);
        add(&mut vocab, &mut scores, &mut types, "\u{2581}hell", 4.0, 1);
        add(&mut vocab, &mut scores, &mut types, "hell", 6.0, 1);
        let tok_world = add(&mut vocab, &mut scores, &mut types, "\u{2581}world", 8.0, 1);
        add(&mut vocab, &mut scores, &mut types, "\u{2581}w", 1.0, 1);
        add(&mut vocab, &mut scores, &mut types, "\u{2581}wo", 2.0, 1);
        add(&mut vocab, &mut scores, &mut types, "\u{2581}wor", 3.0, 1);
        add(&mut vocab, &mut scores, &mut types, "\u{2581}worl", 4.0, 1);
        add(&mut vocab, &mut scores, &mut types, "wo", 1.0, 1);
        add(&mut vocab, &mut scores, &mut types, "rl", 1.0, 1);
        add(&mut vocab, &mut scores, &mut types, "ld", 1.0, 1);
        add(&mut vocab, &mut scores, &mut types, "or", 1.0, 1);

        let tok = Tokenizer::from_sentencepiece_parts(
            vocab,
            scores,
            types,
            Some(bos),
            Some(eos),
            true,
            true,
        )
        .unwrap();

        let ids = tok.encode("hello world!\n🦀", true);
        assert_eq!(ids[0], bos);
        assert!(ids.contains(&tok_hello));
        assert!(ids.contains(&tok_world));
        // Newline <0x0A> fallback should appear directly as byte ID 10.
        assert!(ids.contains(&10));
        // Decoding without specials should yield leading space (from SentencePiece add_space_prefix) + exact text.
        assert_eq!(tok.decode(&ids, true), " hello world!\n🦀");
        assert_eq!(tok.decode(&ids, false), "<s> hello world!\n🦀");
    }
}
