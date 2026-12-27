use rustc_hash::FxHashMap;

/// A single state in Blumer's online Suffix Automaton.
#[derive(Debug, Clone)]
pub struct State {
    /// Length of the longest string in this equivalence class.
    pub len: usize,
    /// Suffix link pointing to the longest proper suffix in a different equivalence class.
    pub link: Option<usize>,
    /// Earliest ending position (0-based index into `tokens`) of any string in this class.
    pub min_endpos: usize,
    /// Second-most-recent ending position (strictly older than `last_endpos` once revisited),
    /// enabling O(1) recency-biased drafting without walking the suffix link tree.
    pub prev_endpos: usize,
    /// Most recent ending position of this equivalence class.
    pub last_endpos: usize,
    /// Outgoing transitions labeled by token ID.
    pub next: FxHashMap<u32, usize>,
}

/// A draft continuation proposed by the Suffix Automaton.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DraftProposal {
    /// Proposed continuation tokens immediately following `source_endpos`.
    pub tokens: Vec<u32>,
    /// Length of the longest matched suffix in the equivalence class.
    pub match_len: usize,
    /// Earliest ending index in the token history where this suffix occurred.
    pub source_endpos: usize,
}

/// Online Suffix Automaton over `u32` token IDs with O(1) amortized `extend`
/// and O(1) suffix continuation lookup.
///
/// The automaton is append-only (never rolled back): callers must only call
/// `extend` / `extend_slice` with verified/accepted tokens.
#[derive(Debug, Clone)]
pub struct SuffixAutomaton {
    states: Vec<State>,
    tokens: Vec<u32>,
    last: usize,
}

impl Default for SuffixAutomaton {
    fn default() -> Self {
        Self::new()
    }
}

impl SuffixAutomaton {
    /// Create an empty Suffix Automaton containing only the root state (`0`).
    pub fn new() -> Self {
        let root = State {
            len: 0,
            link: None,
            min_endpos: 0,
            prev_endpos: 0,
            last_endpos: 0,
            next: FxHashMap::default(),
        };
        Self {
            states: vec![root],
            tokens: Vec::new(),
            last: 0,
        }
    }

    /// Create an empty Suffix Automaton pre-sized for `expected_tokens`.
    pub fn with_capacity(expected_tokens: usize) -> Self {
        let mut states = Vec::with_capacity(expected_tokens.saturating_mul(2).saturating_add(1));
        states.push(State {
            len: 0,
            link: None,
            min_endpos: 0,
            prev_endpos: 0,
            last_endpos: 0,
            next: FxHashMap::default(),
        });
        Self {
            states,
            tokens: Vec::with_capacity(expected_tokens),
            last: 0,
        }
    }

    /// Append a single verified token to the automaton using Blumer's online algorithm.
    ///
    /// Preserves `min_endpos` on state creation and state cloning without ever
    /// walking the suffix link tree.
    pub fn extend(&mut self, token: u32) {
        let pos = self.tokens.len();
        self.tokens.push(token);

        let cur = self.states.len();
        let cur_len = self.states[self.last].len + 1;
        self.states.push(State {
            len: cur_len,
            link: Some(0),
            min_endpos: pos,
            prev_endpos: pos,
            last_endpos: pos,
            next: FxHashMap::default(),
        });

        let mut p_opt = Some(self.last);
        while let Some(p) = p_opt {
            if self.states[p].next.contains_key(&token) {
                break;
            }
            self.states[p].next.insert(token, cur);
            p_opt = self.states[p].link;
        }

        match p_opt {
            None => {
                self.states[cur].link = Some(0);
            }
            Some(p) => {
                let q = self.states[p].next[&token];
                if self.states[p].len + 1 == self.states[q].len {
                    self.states[cur].link = Some(q);
                    if q != 0 {
                        // O(1) recency tracking: shift previous occurrence before updating `last_endpos`.
                        self.states[q].prev_endpos = self.states[q].last_endpos;
                        self.states[q].last_endpos = pos;
                    }
                } else {
                    let clone_idx = self.states.len();
                    let clone_state = State {
                        len: self.states[p].len + 1,
                        link: self.states[q].link,
                        // CRITICAL: preserve earliest occurrence AND record recency in O(1).
                        min_endpos: self.states[q].min_endpos,
                        prev_endpos: self.states[q].last_endpos,
                        last_endpos: pos,
                        next: self.states[q].next.clone(),
                    };
                    self.states.push(clone_state);

                    let mut r_opt = Some(p);
                    while let Some(r) = r_opt {
                        match self.states[r].next.get(&token).copied() {
                            Some(target) if target == q => {
                                self.states[r].next.insert(token, clone_idx);
                                r_opt = self.states[r].link;
                            }
                            _ => break,
                        }
                    }

                    self.states[q].link = Some(clone_idx);
                    self.states[cur].link = Some(clone_idx);
                }
            }
        }

        self.last = cur;
    }

    /// Append a slice of verified tokens to the automaton in order.
    pub fn extend_slice(&mut self, tokens: &[u32]) {
        for &tok in tokens {
            self.extend(tok);
        }
    }

    /// Zero-allocation suffix continuation lookup returning `(draft_slice, match_len, source_endpos)`.
    pub fn propose_draft_slice(
        &self,
        max_draft_len: usize,
        min_match_len: usize,
    ) -> Option<(&[u32], usize, usize)> {
        if max_draft_len == 0 || self.tokens.is_empty() {
            return None;
        }

        let match_idx = self.states[self.last].link?;
        if match_idx == 0 {
            return None;
        }

        let st = &self.states[match_idx];
        if st.len < min_match_len {
            return None;
        }

        // Prefer the most recent prior occurrence (`prev_endpos`) when valid,
        // falling back to `min_endpos`.
        let source_endpos = if st.prev_endpos + 1 < self.tokens.len() {
            st.prev_endpos
        } else {
            st.min_endpos
        };
        let start = source_endpos + 1;
        if start >= self.tokens.len() {
            return None;
        }

        let end = start.saturating_add(max_draft_len).min(self.tokens.len());
        Some((&self.tokens[start..end], st.len, source_endpos))
    }

    /// Propose up to `max_draft_len` continuation tokens if the current suffix
    /// matches an earlier occurrence of length at least `min_match_len`.
    pub fn propose_draft(&self, max_draft_len: usize, min_match_len: usize) -> Option<DraftProposal> {
        let (slice, match_len, source_endpos) =
            self.propose_draft_slice(max_draft_len, min_match_len)?;
        Some(DraftProposal {
            tokens: slice.to_vec(),
            match_len,
            source_endpos,
        })
    }

    /// Zero-allocation confidence-gated draft lookup returning `(draft_slice, match_len, source_endpos)`:
    /// - match length 0..=1 -> up to 2 tokens
    /// - match length 2..=3 -> up to 4 tokens
    /// - match length 4..=7 -> up to 8 tokens
    /// - match length 8+    -> up to `max_cap` tokens
    pub fn propose_adaptive_draft_slice(
        &self,
        min_match_len: usize,
        max_cap: usize,
    ) -> Option<(&[u32], usize, usize)> {
        if max_cap == 0 || self.tokens.is_empty() {
            return None;
        }

        let match_idx = self.states[self.last].link?;
        if match_idx == 0 {
            return None;
        }

        let match_len = self.states[match_idx].len;
        if match_len < min_match_len {
            return None;
        }

        let target_len = match match_len {
            0..=1 => 2,
            2..=3 => 4,
            4..=7 => 8,
            _ => max_cap,
        }
        .min(max_cap);

        self.propose_draft_slice(target_len, min_match_len)
    }

    /// Propose continuation tokens using confidence-gated draft lengths:
    /// - match length 0..=1 -> up to 2 tokens
    /// - match length 2..=3 -> up to 4 tokens
    /// - match length 4..=7 -> up to 8 tokens
    /// - match length 8+    -> up to `max_cap` tokens
    pub fn propose_adaptive_draft(
        &self,
        min_match_len: usize,
        max_cap: usize,
    ) -> Option<DraftProposal> {
        let (slice, match_len, source_endpos) =
            self.propose_adaptive_draft_slice(min_match_len, max_cap)?;
        Some(DraftProposal {
            tokens: slice.to_vec(),
            match_len,
            source_endpos,
        })
    }

    /// Number of tokens ingested into the automaton.
    #[inline]
    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    /// Returns `true` if no tokens have been ingested.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }

    /// Total number of automaton states (including root state `0`).
    #[inline]
    pub fn num_states(&self) -> usize {
        self.states.len()
    }

    /// Immutable slice of all ingested tokens.
    #[inline]
    pub fn tokens(&self) -> &[u32] {
        &self.tokens
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn repeated_code_sequence_match() {
        let mut sam = SuffixAutomaton::new();
        // Simulated repeated code pattern: `fn foo ( x ) { return x + 1 ; }`
        let pattern = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100];
        let mut stream = Vec::from(pattern);
        stream.extend_from_slice(&[999, 998]); // separator
        stream.extend_from_slice(&pattern[..4]); // repeat prefix `10, 20, 30, 40`

        sam.extend_slice(&stream);

        let proposal = sam.propose_draft(5, 2).expect("expected draft proposal");
        assert_eq!(proposal.match_len, 4);
        assert_eq!(proposal.source_endpos, 3);
        assert_eq!(proposal.tokens, vec![50, 60, 70, 80, 90]);
    }

    #[test]
    fn recency_prefers_latest_occurrence() {
        let mut sam = SuffixAutomaton::new();
        // First occurrence of [10, 20] followed by 30; second followed by 40; third at end.
        sam.extend_slice(&[10, 20, 30, 99, 10, 20, 40, 88, 10, 20]);
        let proposal = sam.propose_draft(4, 2).expect("expected recent match");
        assert_eq!(proposal.match_len, 2);
        assert_eq!(proposal.source_endpos, 5);
        assert_eq!(proposal.tokens, vec![40, 88, 10, 20]);
    }

    #[test]
    fn state_cloning_preserves_min_endpos() {
        let mut sam = SuffixAutomaton::new();
        // `[99, 10, 20, 30, 10, 20]` forces state cloning for `[10, 20]`
        // while keeping `min_endpos == 2` (index of first `20`), proposing `[30, ...]`.
        sam.extend_slice(&[99, 10, 20, 30, 10, 20]);

        let proposal = sam.propose_draft(4, 2).expect("expected cloned state draft");
        assert_eq!(proposal.match_len, 2);
        assert_eq!(proposal.source_endpos, 2);
        assert_eq!(proposal.tokens, vec![30, 10, 20]);
    }

    #[test]
    fn confidence_gate_and_edge_cases() {
        let mut sam = SuffixAutomaton::new();
        assert!(sam.is_empty());
        assert_eq!(sam.num_states(), 1);
        assert_eq!(sam.propose_draft(8, 1), None);
        assert_eq!(sam.propose_adaptive_draft(1, 8), None);

        // Single unique sequence -> link points to root (0).
        sam.extend_slice(&[1, 2, 3, 4, 5]);
        assert_eq!(sam.propose_draft(4, 1), None);

        // Repeat only 2 tokens -> passes min_match_len=2, rejected by min_match_len=3.
        sam.extend_slice(&[6, 1, 2]);
        assert_eq!(sam.propose_draft(0, 1), None);
        assert_eq!(sam.propose_adaptive_draft(1, 0), None);
        assert_eq!(sam.propose_draft(4, 3), None);
        let p = sam.propose_draft(4, 2).expect("expected match of length 2");
        assert_eq!(p.match_len, 2);
        assert_eq!(p.tokens, vec![3, 4, 5, 6]);
    }

    #[test]
    fn adaptive_draft_length_tiers() {
        // Long base sequence so continuation is never truncated by end-of-history.
        let mut base: Vec<u32> = (1..=40).collect();
        base.push(999);

        // Match length 2 -> draft up to 4
        let mut s2 = SuffixAutomaton::new();
        s2.extend_slice(&base);
        s2.extend_slice(&[1, 2]);
        let p2 = s2.propose_adaptive_draft(2, 16).unwrap();
        assert_eq!(p2.match_len, 2);
        assert_eq!(p2.tokens.len(), 4);
        assert_eq!(p2.tokens, vec![3, 4, 5, 6]);

        // Match length 3 -> draft up to 4
        let mut s3 = SuffixAutomaton::new();
        s3.extend_slice(&base);
        s3.extend_slice(&[1, 2, 3]);
        let p3 = s3.propose_adaptive_draft(2, 16).unwrap();
        assert_eq!(p3.match_len, 3);
        assert_eq!(p3.tokens.len(), 4);

        // Match length 4 -> draft up to 8
        let mut s4 = SuffixAutomaton::new();
        s4.extend_slice(&base);
        s4.extend_slice(&[1, 2, 3, 4]);
        let p4 = s4.propose_adaptive_draft(2, 16).unwrap();
        assert_eq!(p4.match_len, 4);
        assert_eq!(p4.tokens.len(), 8);

        // Match length 7 -> draft up to 8
        let mut s7 = SuffixAutomaton::new();
        s7.extend_slice(&base);
        s7.extend_slice(&[1, 2, 3, 4, 5, 6, 7]);
        let p7 = s7.propose_adaptive_draft(2, 16).unwrap();
        assert_eq!(p7.match_len, 7);
        assert_eq!(p7.tokens.len(), 8);

        // Match length 8 -> draft up to max_cap (16)
        let mut s8 = SuffixAutomaton::new();
        s8.extend_slice(&base);
        s8.extend_slice(&[1, 2, 3, 4, 5, 6, 7, 8]);
        let p8 = s8.propose_adaptive_draft(2, 16).unwrap();
        assert_eq!(p8.match_len, 8);
        assert_eq!(p8.tokens.len(), 16);

        // Respects smaller max_cap
        let p8_cap = s8.propose_adaptive_draft(2, 6).unwrap();
        assert_eq!(p8_cap.tokens.len(), 6);

        // Zero-allocation slice API matches allocating API identically.
        let (sl, mlen, endpos) = s8.propose_adaptive_draft_slice(2, 6).unwrap();
        assert_eq!(sl, p8_cap.tokens.as_slice());
        assert_eq!(mlen, p8_cap.match_len);
        assert_eq!(endpos, p8_cap.source_endpos);
    }

    #[test]
    fn state_count_bounded_by_2n() {
        let check_stream = |tokens: &[u32]| {
            let mut sam = SuffixAutomaton::with_capacity(tokens.len());
            for (i, &t) in tokens.iter().enumerate() {
                sam.extend(t);
                let n = i + 1;
                let bound = if n == 1 { 2 } else { 2 * n };
                assert!(
                    sam.num_states() <= bound,
                    "state count {} exceeded bound {} at n={}",
                    sam.num_states(),
                    bound,
                    n
                );
            }
        };

        // Worst-case suffix automaton string: `a b b b ... b` has exactly 2n - 1 states (n >= 2).
        let mut worst = vec![0u32];
        worst.resize(500, 1);
        check_stream(&worst);

        // All identical tokens.
        let identical = vec![42u32; 500];
        check_stream(&identical);

        // Periodic pattern.
        let periodic: Vec<u32> = (0..1000).map(|i| (i % 7) as u32).collect();
        check_stream(&periodic);

        // Deterministic xorshift pseudo-random stream.
        let mut state: u64 = 0xDEAD_BEEF_CAFE_BABE;
        let random: Vec<u32> = (0..2000)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                (state as u32) % 32
            })
            .collect();
        check_stream(&random);
    }
}
