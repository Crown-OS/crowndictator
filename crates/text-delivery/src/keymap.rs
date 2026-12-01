//! The keymap of the virtual keyboard: one key for each character of the text,
//! as wtype does, so no layout has to contain the character. Key 0 is
//! BackSpace.

/// xkb keycodes start at 8; the protocol sends evdev codes, which are 8 less.
pub const XKB_KEYCODE_OFFSET: u32 = 8;
const HIGHEST_XKB_KEYCODE: usize = 255;
/// The keys of one keymap, BackSpace included: key `index` has the xkb keycode
/// `index + 1 + XKB_KEYCODE_OFFSET`, which must not pass `HIGHEST_XKB_KEYCODE`.
const MAXIMUM_KEYS: usize = HIGHEST_XKB_KEYCODE - XKB_KEYCODE_OFFSET as usize - 1;
/// The distinct characters of a chunk: all keys but BackSpace.
const CHARACTERS_PER_CHUNK: usize = MAXIMUM_KEYS - 1;
pub const BACKSPACE: char = '\u{8}';

pub struct Keymap {
    /// The characters in the keymap; a character's key is its index here.
    keys: Vec<char>,
    /// The keys changed after the compositor last got the keymap.
    changed: bool,
}

impl Keymap {
    #[must_use]
    pub fn new() -> Self {
        Self {
            keys: vec![BACKSPACE],
            changed: true,
        }
    }

    /// Gives every character of `chunk` a key. When the missing characters do
    /// not fit, the keymap starts over with BackSpace and the characters of
    /// `chunk` only. `chunk` comes from [`KeymapChunks`], so it always fits.
    pub fn make_room_for(&mut self, chunk: &str) {
        let mut missing: Vec<char> = Vec::new();
        for character in chunk.chars() {
            if !self.keys.contains(&character) && !missing.contains(&character) {
                missing.push(character);
            }
        }
        if missing.is_empty() {
            return;
        }
        if self.keys.len() + missing.len() > MAXIMUM_KEYS {
            self.keys.truncate(1);
            missing.clear();
            for character in chunk.chars() {
                if !self.keys.contains(&character) && !missing.contains(&character) {
                    missing.push(character);
                }
            }
        }
        self.keys.extend(missing);
        self.changed = true;
    }

    #[must_use]
    pub fn key_of(&self, character: char) -> Option<usize> {
        self.keys.iter().position(|&key| key == character)
    }

    /// The keymap text when the compositor does not have these keys yet.
    #[must_use]
    pub fn pending_upload(&self) -> Option<String> {
        self.changed.then(|| keymap_text(&self.keys))
    }

    /// The compositor got the keymap that [`Self::pending_upload`] gave.
    pub fn uploaded(&mut self) {
        self.changed = false;
    }
}

/// Splits text so that no piece needs more distinct characters than a keymap
/// holds.
pub struct KeymapChunks<'a> {
    rest: &'a str,
}

impl<'a> KeymapChunks<'a> {
    #[must_use]
    pub fn new(text: &'a str) -> Self {
        Self { rest: text }
    }
}

impl<'a> Iterator for KeymapChunks<'a> {
    type Item = &'a str;

    fn next(&mut self) -> Option<&'a str> {
        if self.rest.is_empty() {
            return None;
        }
        let mut seen: Vec<char> = Vec::new();
        let end = self
            .rest
            .char_indices()
            .find(|&(_, character)| {
                if !seen.contains(&character) {
                    seen.push(character);
                }
                seen.len() > CHARACTERS_PER_CHUNK
            })
            .map_or(self.rest.len(), |(index, _)| index);
        let (chunk, rest) = self.rest.split_at(end);
        self.rest = rest;
        Some(chunk)
    }
}

fn keymap_text(keys: &[char]) -> String {
    let mut keycodes = String::new();
    let mut symbols = String::new();
    for (index, &character) in keys.iter().enumerate() {
        let keycode = index as u32 + 1 + XKB_KEYCODE_OFFSET;
        keycodes.push_str(&format!("    <K{keycode}> = {keycode};\n"));
        symbols.push_str(&format!(
            "    key <K{keycode}> {{ [ {} ] }};\n",
            keysym_name(character)
        ));
    }
    let maximum = keys.len() as u32 + 1 + XKB_KEYCODE_OFFSET;
    format!(
        "xkb_keymap {{\n\
         xkb_keycodes \"crowndictator\" {{\n    minimum = {XKB_KEYCODE_OFFSET};\n    maximum = {maximum};\n{keycodes}}};\n\
         xkb_types \"crowndictator\" {{ include \"complete\" }};\n\
         xkb_compatibility \"crowndictator\" {{ include \"complete\" }};\n\
         xkb_symbols \"crowndictator\" {{\n{symbols}}};\n\
         }};\n"
    )
}

fn keysym_name(character: char) -> String {
    match character {
        BACKSPACE => "BackSpace".to_owned(),
        '\n' => "Return".to_owned(),
        '\t' => "Tab".to_owned(),
        _ => format!("U{:04X}", u32::from(character)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn characters(start: u32, count: u32) -> String {
        (start..start + count).filter_map(char::from_u32).collect()
    }

    #[test]
    fn each_character_gets_a_unicode_key() {
        let keymap = keymap_text(&[BACKSPACE, 'a', 'é', '👋']);
        assert!(keymap.contains("key <K9> { [ BackSpace ] };"));
        assert!(keymap.contains("key <K10> { [ U0061 ] };"));
        assert!(keymap.contains("key <K11> { [ U00E9 ] };"));
        assert!(keymap.contains("key <K12> { [ U1F44B ] };"));
        assert!(keymap.contains("maximum = 13;"));
    }

    #[test]
    fn long_text_is_split_to_fit_a_keymap() {
        let text = characters(0x4E00, 600);
        let chunks: Vec<&str> = KeymapChunks::new(&text).collect();
        assert_eq!(chunks.concat(), text);
        assert!(chunks.len() >= 3);
        assert!(
            chunks
                .iter()
                .all(|chunk| chunk.chars().count() <= CHARACTERS_PER_CHUNK)
        );
    }

    #[test]
    fn a_chunk_that_does_not_fit_gets_all_its_characters() {
        let mut keymap = Keymap::new();
        keymap.make_room_for(&characters(0x4E00, CHARACTERS_PER_CHUNK as u32 - 1));
        let chunk = characters(0x5000, 2);
        keymap.make_room_for(&chunk);
        for character in chunk.chars() {
            assert!(keymap.key_of(character).is_some(), "{character} has no key");
        }
        assert_eq!(keymap.key_of(BACKSPACE), Some(0));
    }

    #[test]
    fn a_new_map_of_the_same_size_is_uploaded() {
        let mut keymap = Keymap::new();
        keymap.make_room_for(&characters(0x4E00, CHARACTERS_PER_CHUNK as u32));
        assert!(keymap.pending_upload().is_some());
        keymap.uploaded();
        keymap.make_room_for(&characters(0x5000, CHARACTERS_PER_CHUNK as u32));
        assert!(
            keymap.pending_upload().is_some(),
            "the keys changed although their count did not"
        );
    }

    #[test]
    fn known_characters_need_no_upload() {
        let mut keymap = Keymap::new();
        keymap.make_room_for("hello");
        keymap.uploaded();
        keymap.make_room_for("hole");
        assert!(keymap.pending_upload().is_none());
    }
}
