//! Types any Unicode text through `zwp_virtual_keyboard_v1`, for apps that
//! have no text-input-v3. Each character gets its own key in a keymap made for
//! the text, as wtype does, so no layout has to contain it.

use std::io::Write;
use std::os::fd::AsFd;
use std::time::Instant;

use rustix::fs::{MemfdFlags, memfd_create};
use wayland_client::protocol::wl_keyboard::{KeyState, KeymapFormat};
use wayland_protocols_misc::zwp_virtual_keyboard_v1::client::zwp_virtual_keyboard_v1::ZwpVirtualKeyboardV1;

/// xkb keycodes start at 8; the protocol sends evdev codes, which are 8 less.
const XKB_KEYCODE_OFFSET: u32 = 8;
const HIGHEST_XKB_KEYCODE: usize = 255;
const BACKSPACE: char = '\u{8}';

pub struct VirtualKeyboard {
    keyboard: ZwpVirtualKeyboardV1,
    /// The characters in the keymap; a character's key is its index here.
    keys: Vec<char>,
    uploaded_keys: usize,
    started: Instant,
}

impl VirtualKeyboard {
    #[must_use]
    pub fn new(keyboard: ZwpVirtualKeyboardV1) -> Self {
        Self {
            keyboard,
            keys: vec![BACKSPACE],
            uploaded_keys: 0,
            started: Instant::now(),
        }
    }

    pub fn backspace(&mut self, count: usize) -> std::io::Result<()> {
        self.ensure_keymap(std::iter::empty())?;
        for _ in 0..count {
            self.tap(0);
        }
        Ok(())
    }

    pub fn type_text(&mut self, text: &str) -> std::io::Result<()> {
        for chunk in KeymapChunks::new(text) {
            self.ensure_keymap(chunk.chars())?;
            for character in chunk.chars() {
                if let Some(key) = self.keys.iter().position(|&key| key == character) {
                    self.tap(key);
                }
            }
        }
        Ok(())
    }

    fn tap(&self, key: usize) {
        let time = self.started.elapsed().as_millis() as u32;
        let code = key as u32 + 1;
        self.keyboard.key(time, code, KeyState::Pressed.into());
        self.keyboard.key(time, code, KeyState::Released.into());
    }

    /// Adds the missing characters to the keymap and sends it again when it
    /// changed. A full keymap starts over with only these characters.
    fn ensure_keymap(&mut self, characters: impl Iterator<Item = char>) -> std::io::Result<()> {
        for character in characters {
            if !self.keys.contains(&character) {
                if self.keys.len() + 1 >= HIGHEST_XKB_KEYCODE - XKB_KEYCODE_OFFSET as usize {
                    self.keys.truncate(1);
                }
                self.keys.push(character);
            }
        }
        if self.uploaded_keys == self.keys.len() {
            return Ok(());
        }
        let keymap = keymap_text(&self.keys);
        let file = memfd_create("crowndictator-keymap", MemfdFlags::CLOEXEC)?;
        let mut writer = std::fs::File::from(file);
        writer.write_all(keymap.as_bytes())?;
        writer.write_all(&[0])?;
        self.keyboard.keymap(
            KeymapFormat::XkbV1.into(),
            writer.as_fd(),
            keymap.len() as u32 + 1,
        );
        self.keyboard.modifiers(0, 0, 0, 0);
        self.uploaded_keys = self.keys.len();
        Ok(())
    }
}

/// Splits text so that no piece needs more distinct characters than a keymap
/// holds.
struct KeymapChunks<'a> {
    rest: &'a str,
}

impl<'a> KeymapChunks<'a> {
    fn new(text: &'a str) -> Self {
        Self { rest: text }
    }
}

impl<'a> Iterator for KeymapChunks<'a> {
    type Item = &'a str;

    fn next(&mut self) -> Option<&'a str> {
        if self.rest.is_empty() {
            return None;
        }
        let capacity = HIGHEST_XKB_KEYCODE - XKB_KEYCODE_OFFSET as usize - 2;
        let mut seen: Vec<char> = Vec::new();
        let end = self
            .rest
            .char_indices()
            .find(|&(_, character)| {
                if !seen.contains(&character) {
                    seen.push(character);
                }
                seen.len() > capacity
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
        let text: String = (0..600u32)
            .filter_map(|offset| char::from_u32(0x4E00 + offset))
            .collect();
        let chunks: Vec<&str> = KeymapChunks::new(&text).collect();
        assert_eq!(chunks.concat(), text);
        assert!(chunks.len() >= 3);
        assert!(chunks.iter().all(|chunk| chunk.chars().count() <= 245));
    }
}
