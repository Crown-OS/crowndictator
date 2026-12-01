//! Types any Unicode text through `zwp_virtual_keyboard_v1`, for apps that
//! have no text-input-v3, with a keymap made for the text (see [`Keymap`]).

use std::io::Write;
use std::os::fd::AsFd;
use std::time::Instant;

use rustix::fs::{MemfdFlags, memfd_create};
use wayland_client::protocol::wl_keyboard::{KeyState, KeymapFormat};
use wayland_protocols_misc::zwp_virtual_keyboard_v1::client::zwp_virtual_keyboard_v1::ZwpVirtualKeyboardV1;

use crate::keyboard_edit::{KeyboardTyping, TypingStopped};
use crate::keymap::{Keymap, KeymapChunks};

pub struct VirtualKeyboard {
    keyboard: ZwpVirtualKeyboardV1,
    keymap: Keymap,
    started: Instant,
}

impl VirtualKeyboard {
    #[must_use]
    pub fn new(keyboard: ZwpVirtualKeyboardV1) -> Self {
        Self {
            keyboard,
            keymap: Keymap::new(),
            started: Instant::now(),
        }
    }

    fn tap(&self, key: usize) {
        let time = self.started.elapsed().as_millis() as u32;
        let code = key as u32 + 1;
        self.keyboard.key(time, code, KeyState::Pressed.into());
        self.keyboard.key(time, code, KeyState::Released.into());
    }

    /// Sends the keymap when its keys changed.
    fn upload_keymap(&mut self) -> std::io::Result<()> {
        let Some(keymap) = self.keymap.pending_upload() else {
            return Ok(());
        };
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
        self.keymap.uploaded();
        Ok(())
    }
}

impl KeyboardTyping for VirtualKeyboard {
    fn backspace(&mut self, count: usize) -> std::io::Result<()> {
        if count == 0 {
            return Ok(());
        }
        self.upload_keymap()?;
        for _ in 0..count {
            self.tap(0);
        }
        Ok(())
    }

    fn type_text(&mut self, text: &str) -> Result<(), TypingStopped> {
        let mut typed_bytes = 0;
        for chunk in KeymapChunks::new(text) {
            self.keymap.make_room_for(chunk);
            self.upload_keymap()
                .map_err(|error| TypingStopped { typed_bytes, error })?;
            for character in chunk.chars() {
                if let Some(key) = self.keymap.key_of(character) {
                    self.tap(key);
                }
            }
            typed_bytes += chunk.len();
        }
        Ok(())
    }
}
