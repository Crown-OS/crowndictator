//! crowndictator as the seat's input method for one utterance: settled words
//! are committed, the guess after them is the preedit, which the app shows
//! underlined and replaces in place. No key is pressed, so a held shortcut
//! cannot turn the text into key combinations.
//!
//! The input method is bound when an utterance starts and destroyed when it
//! ends, so an installed IME such as fcitx5 keeps the seat the rest of the
//! time. If the seat already has one, the compositor says `unavailable`; that
//! object is then kept until the process exits, because smithay frees the
//! seat's input method when any input method object is destroyed.

use wayland_client::{Connection, Dispatch, QueueHandle};
use wayland_protocols_misc::zwp_input_method_v2::client::zwp_input_method_v2::{
    Event, ZwpInputMethodV2,
};

use crate::wayland_state::WaylandState;

pub struct InputMethod {
    object: ZwpInputMethodV2,
    active: bool,
    pending_active: bool,
    unavailable: bool,
    done_events: u32,
    character_before_cursor: Option<char>,
    pending_character_before_cursor: Option<char>,
}

impl InputMethod {
    #[must_use]
    pub fn new(object: ZwpInputMethodV2) -> Self {
        Self {
            object,
            active: false,
            pending_active: false,
            unavailable: false,
            done_events: 0,
            character_before_cursor: None,
            pending_character_before_cursor: None,
        }
    }

    /// A text field has focus and accepts text from the input method.
    #[must_use]
    pub fn is_active(&self) -> bool {
        self.active && !self.unavailable
    }

    #[must_use]
    pub fn is_unavailable(&self) -> bool {
        self.unavailable
    }

    /// Dictated text joins the word before the cursor unless a space comes
    /// between them.
    #[must_use]
    pub fn needs_leading_space(&self) -> bool {
        needs_space_after(self.character_before_cursor)
    }

    pub fn show(&self, commit: &str, preedit: &str) {
        if !commit.is_empty() {
            self.object.commit_string(commit.to_owned());
        }
        let cursor = preedit.len() as i32;
        self.object
            .set_preedit_string(preedit.to_owned(), cursor, cursor);
        self.object.commit(self.done_events);
    }

    pub fn destroy(self) {
        self.object.destroy();
    }

    /// Keeps the protocol object alive without its state.
    #[must_use]
    pub fn into_object(self) -> ZwpInputMethodV2 {
        self.object
    }

    fn handle(&mut self, event: Event) {
        match event {
            Event::Activate => {
                self.pending_active = true;
                self.pending_character_before_cursor = None;
            }
            Event::Deactivate => self.pending_active = false,
            Event::SurroundingText { text, cursor, .. } => {
                self.pending_character_before_cursor = text
                    .get(..cursor as usize)
                    .and_then(|before| before.chars().next_back());
            }
            Event::Done => {
                self.done_events = self.done_events.wrapping_add(1);
                self.active = self.pending_active;
                self.character_before_cursor = self.pending_character_before_cursor;
            }
            Event::Unavailable => self.unavailable = true,
            _ => {}
        }
    }
}

fn needs_space_after(character_before_cursor: Option<char>) -> bool {
    character_before_cursor.is_some_and(|character| {
        !character.is_whitespace() && !matches!(character, '(' | '[' | '{' | '"' | '\'')
    })
}

impl Dispatch<ZwpInputMethodV2, ()> for WaylandState {
    fn event(
        state: &mut Self,
        object: &ZwpInputMethodV2,
        event: Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        if let Some(input_method) = state
            .input_method
            .as_mut()
            .filter(|input_method| input_method.object == *object)
        {
            input_method.handle(event);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spacing_follows_the_character_before_the_cursor() {
        let spacing = needs_space_after;
        assert!(spacing(Some('d')));
        assert!(spacing(Some('.')));
        assert!(!spacing(Some(' ')));
        assert!(!spacing(Some('(')));
        assert!(!spacing(None));
    }
}
