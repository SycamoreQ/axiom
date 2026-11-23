use crate::tokenizer::bpe::{Bpe, MergeMode};
use crate::tokenizer::loader::{LoadedTokenizer, Loader, TokenizerError};
use crate::tokenizer::pretokenize::{byte_to_unicode_table, pretokenize};
use crate::tokenizer::vocab::{TokenID, Vocab};
use std::collections::HashMap;
use std::sync::Arc;

pub type Result<T> = std::result::Result<T, TokenizerError>;

pub struct EncodeOptions {
    pub add_bos: bool,
    pub add_eos: bool,
}

impl Default for EncodeOptions {
    fn default() -> Self {
        Self {
            add_bos: false,
            add_eos: false,
        }
    }
}

pub struct Tokenizer {
    vocab: Vocab,
    bpe: Bpe,
    decode_table: HashMap<char, u8>,
    /// SentencePiece-style vocab (GGUF LLaMA-class): tokens carry `▁`
    /// whitespace markers and raw UTF-8 text instead of the GPT-2 byte
    /// mapping (Ġ/Ċ). Encoding and decoding take completely different paths
    /// for the two conventions.
    sentencepiece: bool,
}

impl Tokenizer {
    pub fn from_file(path: &str) -> Result<Self> {
        let loader = Loader {
            file: path.to_string(),
        };
        match loader.load()? {
            LoadedTokenizer::HfVocab(vocab, merges) => {
                let bpe = Bpe::new(vocab.clone(), merges, MergeMode::Rank);
                let decode_table = build_decode_table();
                let sentencepiece = vocab.is_sentencepiece();
                Ok(Self {
                    vocab,
                    bpe,
                    decode_table,
                    sentencepiece,
                })
            }
            LoadedTokenizer::GgufVocab(vocab) => {
                let bpe = Bpe::new(vocab.clone(), vec![], MergeMode::Score);
                let decode_table = build_decode_table();
                let sentencepiece = vocab.is_sentencepiece();
                Ok(Self {
                    vocab,
                    bpe,
                    decode_table,
                    sentencepiece,
                })
            }
        }
    }

    pub fn encode(&self, text: &str, opts: EncodeOptions) -> Vec<TokenID> {
        let mut ids = if self.sentencepiece {
            self.encode_sentencepiece(text)
        } else {
            let pretokens = pretokenize(text, &self.vocab);
            self.bpe.encode(pretokens)
        };

        if opts.add_bos {
            if let Some(bos) = self.vocab.bos_id() {
                ids.insert(0, bos);
            }
        }
        if opts.add_eos {
            if let Some(eos) = self.vocab.eos_id() {
                ids.push(eos);
            }
        }
        ids
    }

    // SentencePiece-style encoding: replace spaces with `▁` (with the SP
    // dummy-prefix convention for a leading word), then greedy
    // longest-match against the vocab over the whole marked string — the
    // llama.cpp approach. Pairwise score merging cannot reach multi-char
    // vocab entries unless every intermediate prefix is itself a vocab
    // entry, which unigram SP vocabs don't guarantee; greedy longest-match
    // is what real SP/llama.cpp decoding does and needs no merges.
    fn encode_sentencepiece(&self, text: &str) -> Vec<TokenID> {
        const SP: char = '\u{2581}';

        let mut marked = String::with_capacity(text.len() + 3);
        if !text.starts_with(' ') && !text.is_empty() {
            marked.push(SP);
        }
        for ch in text.chars() {
            if ch == ' ' {
                marked.push(SP);
            } else {
                marked.push(ch);
            }
        }

        let chars: Vec<char> = marked.chars().collect();
        let mut ids = Vec::new();
        let mut i = 0;
        while i < chars.len() {
            let mut matched: Option<(TokenID, usize)> = None;
            for len in (1..=chars.len() - i).rev() {
                let candidate: String = chars[i..i + len].iter().collect();
                if let Some(id) = self.vocab.token_to_id(&candidate) {
                    matched = Some((id, len));
                    break;
                }
            }
            match matched {
                Some((id, len)) => {
                    ids.push(id);
                    i += len;
                }
                None => {
                    // No vocab entry for this char — byte fallback on its
                    // UTF-8 encoding.
                    let mut buf = [0u8; 4];
                    let enc = chars[i].encode_utf8(&mut buf);
                    for b in enc.as_bytes() {
                        if let Some(id) = self.vocab.token_to_id(&(*b as char).to_string()) {
                            ids.push(id);
                        }
                    }
                    i += 1;
                }
            }
        }
        ids
    }

    pub fn decode(&self, ids: &[TokenID]) -> String {
        if self.sentencepiece {
            // Token strings are raw UTF-8 with `▁` marking spaces — concat
            // and restore spaces. Do NOT run the GPT-2 reverse byte mapping:
            // raw non-ASCII characters would be mangled by it.
            //
            // The dummy-prefix `▁` added by encode_sentencepiece is not a
            // real space (standard SP `add_dummy_prefix` semantics), so
            // strip exactly one leading space after un-escaping.
            let mut out = String::new();
            for &id in ids {
                if self.vocab.is_special(id) {
                    continue;
                }
                if let Some(tok) = self.vocab.id_to_token(id) {
                    out.push_str(tok);
                }
            }
            let unescaped = out.replace('\u{2581}', " ");
            return unescaped
                .strip_prefix(' ')
                .map(|s| s.to_string())
                .unwrap_or(unescaped);
        }

        let mut bytes: Vec<u8> = Vec::new();

        for &id in ids {
            // skip special tokens in decode
            if self.vocab.is_special(id) {
                continue;
            }
            if let Some(token_str) = self.vocab.id_to_token(id) {
                for ch in token_str.chars() {
                    if let Some(&byte) = self.decode_table.get(&ch) {
                        bytes.push(byte);
                    }
                }
            }
        }

        String::from_utf8_lossy(&bytes).into_owned()
    }

    pub fn vocab(&self) -> &Vocab {
        &self.vocab
    }

    pub fn bos_id(&self) -> Option<TokenID> {
        self.vocab.bos_id()
    }

    pub fn eos_id(&self) -> Option<TokenID> {
        self.vocab.eos_id()
    }
}

fn build_decode_table() -> HashMap<char, u8> {
    let forward = byte_to_unicode_table();
    let mut reverse = HashMap::with_capacity(256);
    for (byte, ch) in forward.iter().enumerate() {
        reverse.insert(*ch, byte as u8);
    }
    reverse
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::OnceLock;

    const TOKENIZER_PATH: &str = "testdata/tokenizer.json";

    static TOKENIZER: OnceLock<Tokenizer> = OnceLock::new();

    fn get_tokenizer() -> &'static Tokenizer {
        TOKENIZER
            .get_or_init(|| Tokenizer::from_file(TOKENIZER_PATH).expect("failed to load tokenizer"))
    }

    #[test]
    fn test_encode_basic() {
        let tok = get_tokenizer();
        let expected = if tok.vocab().size() > 130_000 {
            vec![9707, 1879]
        } else {
            vec![9906, 1917]
        };
        assert_eq!(
            tok.encode("Hello world", EncodeOptions::default()),
            expected
        );
    }

    #[test]
    fn test_encode_with_bos() {
        let tok = get_tokenizer();
        let (bos, expected) = if tok.vocab().size() > 130_000 {
            (151644, vec![9707, 1879])
        } else {
            (128000, vec![9906, 1917])
        };
        let ids = tok.encode(
            "Hello world",
            EncodeOptions {
                add_bos: true,
                ..Default::default()
            },
        );
        assert_eq!(ids[0], bos);
        assert_eq!(&ids[1..], &expected[..]);
    }

    #[test]
    fn test_encode_with_eos() {
        let tok = get_tokenizer();
        let (eos, expected) = if tok.vocab().size() > 130_000 {
            (151643, vec![9707, 1879])
        } else {
            (128001, vec![9906, 1917])
        };
        let ids = tok.encode(
            "Hello world",
            EncodeOptions {
                add_eos: true,
                ..Default::default()
            },
        );
        assert_eq!(*ids.last().unwrap(), eos);
        assert_eq!(&ids[..ids.len() - 1], &expected[..]);
    }

    #[test]
    fn test_encode_with_bos_and_eos() {
        let tok = get_tokenizer();
        let (bos, eos, expected) = if tok.vocab().size() > 130_000 {
            (151644, 151643, vec![9707, 1879])
        } else {
            (128000, 128001, vec![9906, 1917])
        };
        let ids = tok.encode(
            "Hello world",
            EncodeOptions {
                add_bos: true,
                add_eos: true,
            },
        );
        assert_eq!(ids[0], bos);
        assert_eq!(*ids.last().unwrap(), eos);
        assert_eq!(&ids[1..ids.len() - 1], &expected[..]);
    }

    #[test]
    fn test_decode_basic() {
        let tok = get_tokenizer();
        let tokens = if tok.vocab().size() > 130_000 {
            vec![9707, 1879]
        } else {
            vec![9906, 1917]
        };
        let decoded = tok.decode(&tokens);
        assert_eq!(decoded, "Hello world");
    }

    #[test]
    fn test_decode_skips_special_tokens() {
        let tok = get_tokenizer();
        let (bos, eos, tokens) = if tok.vocab().size() > 130_000 {
            (151644, 151643, vec![9707, 1879])
        } else {
            (128000, 128001, vec![9906, 1917])
        };
        let mut full = vec![bos];
        full.extend(tokens);
        full.push(eos);
        let decoded = tok.decode(&full);
        assert_eq!(decoded, "Hello world");
    }

    #[test]
    fn test_encode_decode_roundtrip() {
        let tok = get_tokenizer();
        let cases = vec![
            "Hello world",
            "don't you think?",
            "The quick brown fox jumps over the lazy dog",
            "123456789",
        ];
        for s in cases {
            let ids = tok.encode(s, EncodeOptions::default());
            let decoded = tok.decode(&ids);
            assert_eq!(decoded, s, "round-trip failed for {:?}", s);
        }
    }

    #[test]
    fn test_encode_empty() {
        let tok = get_tokenizer();
        let ids = tok.encode("", EncodeOptions::default());
        assert!(ids.is_empty());
    }

    #[test]
    fn test_decode_empty() {
        let tok = get_tokenizer();
        assert_eq!(tok.decode(&[]), "");
    }

    #[test]
    fn test_bos_eos_accessors() {
        let tok = get_tokenizer();
        if tok.vocab().size() > 130_000 {
            assert_eq!(tok.bos_id(), Some(151644));
            assert_eq!(tok.eos_id(), Some(151643));
        } else {
            assert_eq!(tok.bos_id(), Some(128000));
            assert_eq!(tok.eos_id(), Some(128001));
        }
    }

    // --- SentencePiece-style vocab (GGUF LLaMA-class) ---
    // The GPT-2 path maps ' ' → 'Ġ', which never matches `▁xxx` SP entries
    // and decode dropped the `▁` marker entirely. These tests pin the SP
    // detection + encode + decode round-trip.

    fn make_sp_tokenizer() -> Tokenizer {
        // Miniature SentencePiece-style vocab: tokens are raw UTF-8 with `▁`
        // (U+2581) marking spaces, plus unigram scores for score-mode merge.
        let tokens: Vec<String> = [
            "<unk>", "<s>", "</s>", "▁", "h", "e", "l", "o", "w", "r", "d", "▁h", "▁he", "▁hello",
            "▁wor", "▁world", "llo",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        let scores: Vec<f32> = tokens.iter().map(|t| -(t.len() as f32)).collect();
        let vocab = Vocab::new(
            tokens,
            Some(scores),
            vec![("<s>".to_string(), 1), ("</s>".to_string(), 2)],
            Some(1),
            Some(2),
            None,
            Some(0),
        );
        assert!(vocab.is_sentencepiece(), "SP vocab must be detected");

        let bpe = Bpe::new(vocab.clone(), vec![], MergeMode::Score);
        Tokenizer {
            vocab,
            bpe,
            decode_table: build_decode_table(),
            sentencepiece: true,
        }
    }

    #[test]
    fn test_sentencepiece_roundtrip() {
        let tok = make_sp_tokenizer();
        let ids = tok.encode("hello world", EncodeOptions::default());
        assert!(!ids.is_empty());
        let decoded = tok.decode(&ids);
        assert_eq!(decoded, "hello world", "SP round-trip failed: {:?}", ids);
    }

    #[test]
    fn test_sentencepiece_prefers_word_tokens() {
        let tok = make_sp_tokenizer();
        let ids = tok.encode("hello world", EncodeOptions::default());
        // Score-mode merge should reconstruct the longest vocab pieces, not
        // emit single characters.
        let piece = tok.vocab().id_to_token(ids[0]).unwrap().to_string();
        assert_eq!(piece, "▁hello", "expected the merged SP piece, got {:?}", ids);
    }

    #[test]
    fn test_sentencepiece_decode_restores_spaces() {
        let tok = make_sp_tokenizer();
        // Direct decode of [▁hello, ▁world] must restore the space.
        let hello = tok.vocab().token_to_id("▁hello").unwrap();
        let world = tok.vocab().token_to_id("▁world").unwrap();
        assert_eq!(tok.decode(&[hello, world]), "hello world");
        // The `▁` char itself must never be dropped silently.
        assert!(!tok.decode(&[hello, world]).contains('\u{2581}'));
    }
}
