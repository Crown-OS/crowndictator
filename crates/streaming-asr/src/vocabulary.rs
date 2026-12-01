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

    fn parse(text: &str) -> Result<Self, AsrError> {
        let mut entries: Vec<(usize, &str)> = text
            .lines()
            .filter_map(|line| {
                let (piece, id) = line.rsplit_once(' ')?;
                Some((id.parse().ok()?, piece))
            })
            .collect();
        entries.sort_unstable_by_key(|&(id, _)| id);
        if entries
            .iter()
            .enumerate()
            .any(|(index, &(id, _))| index != id)
        {
            return Err(AsrError::Model("vocab.txt ids are not 0..n".into()));
        }
        let word_starts = entries
            .iter()
            .map(|(_, piece)| piece.starts_with(WORD_START))
            .collect();
        let pieces = entries
            .into_iter()
            .map(|(_, piece)| piece.replace(WORD_START, " ").into_boxed_str())
            .collect();
        Ok(Self {
            pieces,
            word_starts,
        })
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
}
