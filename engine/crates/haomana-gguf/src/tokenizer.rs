//! GPT-2 byte-level BPE tokenizer built from GGUF metadata
//! (`tokenizer.ggml.tokens` / `token_type` / `merges`), Qwen-style pre-tokenizer.

use crate::Gguf;
use std::collections::HashMap;

pub struct Tokenizer {
    pub tokens: Vec<String>,
    pub token_types: Vec<i32>,
    token_to_id: HashMap<String, u32>,
    merge_rank: HashMap<(String, String), u32>,
    specials: Vec<(String, u32)>,
    b2u: [char; 256],
    u2b: HashMap<char, u8>,
    pub eos_id: Option<u32>,
    pub bos_id: Option<u32>,
    pub pad_id: Option<u32>,
}

const TT_CONTROL: i32 = 3;
const TT_USER_DEFINED: i32 = 4;

fn build_byte_maps() -> ([char; 256], HashMap<char, u8>) {
    let mut bs = Vec::new();
    for b in 33u32..=126 {
        bs.push(b as u8);
    }
    for b in 161u32..=172 {
        bs.push(b as u8);
    }
    for b in 174u32..=255 {
        bs.push(b as u8);
    }
    let mut cs: Vec<u32> = bs.iter().map(|&b| b as u32).collect();
    let mut n = 0u32;
    for b in 0u32..=255 {
        if !bs.contains(&(b as u8)) {
            bs.push(b as u8);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut b2u = ['\0'; 256];
    let mut u2b = HashMap::new();
    for (&b, &c) in bs.iter().zip(cs.iter()) {
        let ch = char::from_u32(c).unwrap();
        b2u[b as usize] = ch;
        u2b.insert(ch, b);
    }
    (b2u, u2b)
}

fn is_letter(c: char) -> bool {
    c.is_alphabetic()
}
fn is_number(c: char) -> bool {
    c.is_numeric()
}
fn is_nl(c: char) -> bool {
    c == '\n' || c == '\r'
}

impl Tokenizer {
    pub fn from_gguf(g: &Gguf) -> Result<Self, String> {
        let tokens = g.tokenizer_tokens().ok_or("missing tokenizer.ggml.tokens")?;
        let token_types = g
            .tokenizer_token_types()
            .unwrap_or_else(|| vec![1; tokens.len()]);
        let mut token_to_id: HashMap<String, u32> = HashMap::with_capacity(tokens.len());
        for (i, t) in tokens.iter().enumerate() {
            token_to_id.entry(t.clone()).or_insert(i as u32);
        }
        let merges_arr = g
            .metadata("tokenizer.ggml.merges")
            .and_then(|v| v.as_array())
            .ok_or("missing tokenizer.ggml.merges")?;
        let mut merge_rank: HashMap<(String, String), u32> = HashMap::with_capacity(merges_arr.len());
        for (rank, m) in merges_arr.iter().enumerate() {
            if let Some(s) = m.as_str() {
                if let Some((a, b)) = s.split_once(' ') {
                    merge_rank
                        .entry((a.to_string(), b.to_string()))
                        .or_insert(rank as u32);
                }
            }
        }
        let mut specials: Vec<(String, u32)> = Vec::new();
        for (i, t) in tokens.iter().enumerate() {
            let ty = token_types.get(i).copied().unwrap_or(1);
            if ty == TT_CONTROL || ty == TT_USER_DEFINED {
                specials.push((t.clone(), i as u32));
            }
        }
        specials.sort_by(|a, b| b.0.len().cmp(&a.0.len()));
        let (b2u, u2b) = build_byte_maps();
        Ok(Tokenizer {
            tokens,
            token_types,
            token_to_id,
            merge_rank,
            specials,
            b2u,
            u2b,
            eos_id: g.u32("tokenizer.ggml.eos_token_id"),
            bos_id: g.u32("tokenizer.ggml.bos_token_id"),
            pad_id: g.u32("tokenizer.ggml.padding_token_id"),
        })
    }

    /// Byte offset where the next pre-token starting at `start` ends.
    fn pretoken_end(&self, text: &str, start: usize) -> usize {
        let chars: Vec<(usize, char)> = text[start..].char_indices().collect();
        let end_at = |k: usize| -> usize {
            if k < chars.len() {
                start + chars[k].0
            } else {
                text.len()
            }
        };
        let n = chars.len();
        if n == 0 {
            return start;
        }
        // 1. contractions (?i:'s|'t|'re|'ve|'m|'ll|'d)
        if chars[0].1 == '\'' && n >= 2 {
            let c1 = chars[1].1.to_ascii_lowercase();
            if matches!(c1, 's' | 't' | 'm' | 'd') {
                return end_at(2);
            }
            if n >= 3 {
                let c2 = chars[2].1.to_ascii_lowercase();
                if (c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l') {
                    return end_at(3);
                }
            }
        }
        // 2. [^\r\n\p{L}\p{N}]?\p{L}+
        {
            let mut k = 0usize;
            let mut ok = true;
            if !is_letter(chars[0].1) {
                if !is_nl(chars[0].1) && !is_number(chars[0].1) && n >= 2 && is_letter(chars[1].1) {
                    k = 1;
                } else {
                    ok = false;
                }
            }
            if ok && k < n && is_letter(chars[k].1) {
                while k < n && is_letter(chars[k].1) {
                    k += 1;
                }
                return end_at(k);
            }
        }
        // 3. \p{N}
        if is_number(chars[0].1) {
            return end_at(1);
        }
        // 4.  ?[^\s\p{L}\p{N}]+[\r\n]*
        let is_punct = |c: char| !c.is_whitespace() && !is_letter(c) && !is_number(c);
        {
            let mut k = 0usize;
            if chars[0].1 == ' ' && n >= 2 && is_punct(chars[1].1) {
                k = 1;
            }
            if k < n && is_punct(chars[k].1) {
                while k < n && is_punct(chars[k].1) {
                    k += 1;
                }
                while k < n && is_nl(chars[k].1) {
                    k += 1;
                }
                return end_at(k);
            }
        }
        // 5. \s*[\r\n]+  (whitespace run ending with a newline: up to and including the last newline)
        if chars[0].1.is_whitespace() {
            let mut w = 0usize;
            while w < n && chars[w].1.is_whitespace() {
                w += 1;
            }
            let mut last_nl: Option<usize> = None;
            for k in 0..w {
                if is_nl(chars[k].1) {
                    last_nl = Some(k);
                }
            }
            if let Some(p) = last_nl {
                return end_at(p + 1);
            }
            // 6. \s+(?!\S)|\s+
            if w == n {
                return end_at(w);
            }
            if w >= 2 {
                return end_at(w - 1);
            }
            return end_at(1);
        }
        end_at(1)
    }

    fn bpe_piece(&self, piece: &str, out: &mut Vec<u32>) {
        let mut syms: Vec<String> = piece
            .bytes()
            .map(|b| self.b2u[b as usize].to_string())
            .collect();
        loop {
            let mut best: Option<(usize, u32)> = None;
            for i in 0..syms.len().saturating_sub(1) {
                if let Some(&r) = self.merge_rank.get(&(syms[i].clone(), syms[i + 1].clone())) {
                    if best.map(|(_, br)| r < br).unwrap_or(true) {
                        best = Some((i, r));
                    }
                }
            }
            let Some((i, _)) = best else { break };
            let merged = format!("{}{}", syms[i], syms[i + 1]);
            syms.splice(i..i + 2, [merged]);
        }
        for s in syms {
            match self.token_to_id.get(&s) {
                Some(&id) => out.push(id),
                None => {
                    // byte fallback: <0xXX> if present; otherwise try raw bytes
                    if let Some(ch) = s.chars().next() {
                        if let Some(&b) = self.u2b.get(&ch) {
                            let name = format!("<0x{b:02X}>");
                            if let Some(&id) = self.token_to_id.get(&name) {
                                out.push(id);
                                continue;
                            }
                        }
                    }
                    if let Some(&id) = self.token_to_id.get(&s) {
                        out.push(id);
                    }
                }
            }
        }
    }

    /// Plain-text BPE with no special-token recognition. Used for message data
    /// (user/tool text, tool arguments) so text can never inject control tokens,
    /// matching the chat template's `allow_special=false` data encoding.
    pub fn encode_plain(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        let mut i = 0usize;
        while i < text.len() {
            let j = self.pretoken_end(text, i);
            let j = j.max(i + text[i..].chars().next().map(|c| c.len_utf8()).unwrap_or(1));
            self.bpe_piece(&text[i..j], &mut out);
            i = j;
        }
        out
    }

    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        let mut pos = 0usize;
        while pos < text.len() {
            // The next special token (earliest occurrence; longest wins on ties
            // because `specials` is sorted by descending length).
            let mut best: Option<(usize, usize)> = None; // (offset, special index)
            for (si, (sp, _)) in self.specials.iter().enumerate() {
                if sp.is_empty() {
                    continue;
                }
                if let Some(off) = text[pos..].find(sp.as_str()) {
                    if best.map(|(b, _)| off < b).unwrap_or(true) {
                        best = Some((off, si));
                    }
                }
            }
            let end = match best {
                Some((off, _)) => pos + off,
                None => text.len(),
            };
            // BPE on the plain text before the special token.
            out.extend(self.encode_plain(&text[pos..end]));
            match best {
                Some((off, si)) => {
                    let (sp, id) = &self.specials[si];
                    out.push(*id);
                    pos += off + sp.len();
                }
                None => break,
            }
        }
        out
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        let mut bytes: Vec<u8> = Vec::new();
        let mut text = String::new();
        for &id in ids {
            let Some(tok) = self.tokens.get(id as usize) else { continue };
            let ty = self.token_types.get(id as usize).copied().unwrap_or(1);
            if ty == TT_CONTROL || ty == TT_USER_DEFINED {
                if !bytes.is_empty() {
                    text.push_str(&String::from_utf8_lossy(&bytes));
                    bytes.clear();
                }
                text.push_str(tok);
                continue;
            }
            for ch in tok.chars() {
                if let Some(&b) = self.u2b.get(&ch) {
                    bytes.push(b);
                } else {
                    let s = String::from_utf8_lossy(&bytes).to_string();
                    text.push_str(&s);
                    bytes.clear();
                    text.push(ch);
                }
            }
        }
        text.push_str(&String::from_utf8_lossy(&bytes));
        text
    }

    /// Byte-level decode: the token sequence is append-only in raw bytes, so
    /// streaming callers can emit only complete UTF-8 prefixes and buffer an
    /// incomplete multi-byte character until the next token arrives.
    pub fn decode_bytes(&self, ids: &[u32]) -> Vec<u8> {
        let mut out: Vec<u8> = Vec::new();
        let mut pending: Vec<u8> = Vec::new();
        for &id in ids {
            let Some(tok) = self.tokens.get(id as usize) else { continue };
            let ty = self.token_types.get(id as usize).copied().unwrap_or(1);
            if ty == TT_CONTROL || ty == TT_USER_DEFINED {
                if !pending.is_empty() {
                    out.extend_from_slice(String::from_utf8_lossy(&pending).as_bytes());
                    pending.clear();
                }
                out.extend_from_slice(tok.as_bytes());
                continue;
            }
            for ch in tok.chars() {
                if let Some(&b) = self.u2b.get(&ch) {
                    pending.push(b);
                } else {
                    if !pending.is_empty() {
                        out.extend_from_slice(String::from_utf8_lossy(&pending).as_bytes());
                        pending.clear();
                    }
                    let mut buf = [0u8; 4];
                    out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                }
            }
        }
        out.extend_from_slice(&pending);
        out
    }

    pub fn token_text(&self, id: u32) -> Option<&str> {
        self.tokens.get(id as usize).map(|s| s.as_str())
    }

    /// Find a special token id by its literal text (e.g. `<|im_start|>`).
    pub fn special_id(&self, text: &str) -> Option<u32> {
        self.token_to_id.get(text).copied()
    }
}
