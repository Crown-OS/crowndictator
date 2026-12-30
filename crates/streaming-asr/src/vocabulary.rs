//! SentencePiece pieces by id, read from `vocab.txt` lines of `<piece> <id>`.

use std::path::Path;

use crate::error::AsrError;

const WORD_START: char = '\u{2581}';

pub struct Vocabulary {
    pieces: Vec<Box<str>>,
    word_starts: Vec<bool>,
}

impl Vocabulary {
    pub fn load(path: &Path) -> Result<Self, AsrError> {
        let text = std::fs::read_to_string(path).map_err(|source| AsrError::Io {
            path: path.to_owned(),
            source,
        })?;
        Self::parse(&text)
    }

    /// Loads a SentencePiece vocabulary stored one piece per line (`0..n`),
    /// as shipped by Parakeet ONNX exports.
    pub fn load_lines(path: &Path) -> Result<Self, AsrError> {
        let text = std::fs::read_to_string(path).map_err(|source| AsrError::Io {
            path: path.to_owned(),
            source,
        })?;
        Self::parse_lines(&text)
    }

    fn parse(text: &str) -> Result<Self, AsrError> {
        let mut entries: Vec<(usize, &str)> = text
            .lines()
            .filter_map(|line| {
                let (piece, id) = line.rsplit_once(' ')?;
                Some((id.parse().ok()?, piece))
            })
            .collect();
        entries.sort_unstable_by_key(|&(id, _)| id);
        if entries.is_empty()
            || entries
                .iter()
                .enumerate()
                .any(|(index, &(id, _))| index != id)
        {
            return Err(AsrError::Model("vocab.txt ids are not 0..n".into()));
        }
        Ok(Self::from_ordered_pieces(
            entries.into_iter().map(|(_, piece)| piece),
        ))
    }

    pub(crate) fn parse_lines(text: &str) -> Result<Self, AsrError> {
        let pieces: Vec<&str> = text.lines().filter(|line| !line.is_empty()).collect();
        if pieces.is_empty() {
            return Err(AsrError::Model("vocab.txt has no entries".into()));
        }
        Ok(Self::from_ordered_pieces(pieces))
    }

    fn from_ordered_pieces<'a>(pieces: impl IntoIterator<Item = &'a str>) -> Self {
        let mut word_starts = Vec::new();
        let mut formatted = Vec::new();
        for piece in pieces {
            word_starts.push(piece.starts_with(WORD_START));
            formatted.push(piece.replace(WORD_START, " ").into_boxed_str());
        }
        Self {
            pieces: formatted,
            word_starts,
        }
    }

    pub fn len(&self) -> usize {
        self.pieces.len()
    }

    pub fn piece(&self, token: u32) -> &str {
        self.pieces.get(token as usize).map_or("", |piece| piece)
    }

    pub fn starts_word(&self, token: u32) -> bool {
        self.word_starts
            .get(token as usize)
            .copied()
            .unwrap_or(false)
    }

    pub fn append_text(&self, tokens: &[u32], text: &mut String) {
        for &token in tokens {
            text.push_str(self.piece(token));
        }
    }

    #[cfg(test)]
    pub fn from_pieces(pieces: &[&str]) -> Self {
        let text: String = pieces
            .iter()
            .enumerate()
            .map(|(id, piece)| format!("{piece} {id}\n"))
            .collect();
        Self::parse(&text).unwrap_or_else(|_| Self {
            pieces: Vec::new(),
            word_starts: Vec::new(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn word_start_marks_become_spaces() {
        let vocabulary = Vocabulary::from_pieces(&["▁Hel", "lo", "▁world", ","]);
        let mut text = String::new();
        vocabulary.append_text(&[0, 1, 3, 2], &mut text);
        assert_eq!(text, " Hello, world");
        assert!(vocabulary.starts_word(2));
        assert!(!vocabulary.starts_word(1));
    }

    #[test]
    fn line_vocabulary_parses_ordered_pieces() {
        let vocabulary = Vocabulary::parse_lines("<unk>\n▁hello\nworld\n<EOU>\n<EOB>\n")
            .expect("parse line vocab");
        assert_eq!(vocabulary.len(), 5);
        assert_eq!(vocabulary.piece(0), "<unk>");
        assert_eq!(vocabulary.piece(1), " hello");
        assert!(vocabulary.starts_word(1));
        assert!(!vocabulary.starts_word(2));
        assert_eq!(vocabulary.piece(3), "<EOU>");
        assert_eq!(vocabulary.piece(4), "<EOB>");
    }

    #[test]
    fn empty_vocab_is_rejected() {
        assert!(Vocabulary::parse("").is_err());
        assert!(Vocabulary::parse_lines("\n").is_err());
    }
}
