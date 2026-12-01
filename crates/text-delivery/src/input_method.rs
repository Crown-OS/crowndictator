//! crowndictator as the seat's input method for one utterance: the text is the
//! preedit while the user speaks, which the app shows underlined and replaces
//! in place, and the end of the utterance commits it. No key is pressed, so a
//! held shortcut cannot turn the text into key combinations.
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
    state: InputMethodState,
}

impl InputMethod {
    #[must_use]
    pub fn new(object: ZwpInputMethodV2) -> Self {
        Self {
            object,
            state: InputMethodState::default(),
        }
    }

    /// The text field that has the input method now, if any.
    #[must_use]
    pub fn active_field(&self) -> Option<Activation> {
        self.state.active_field()
    }

    /// The last text field that the input method got. A field that gets the
    /// input method again later is a new activation.
    #[must_use]
    pub fn last_activation(&self) -> Activation {
        self.state.activation
    }

    #[must_use]
    pub fn is_unavailable(&self) -> bool {
        self.state.unavailable
    }

    /// Dictated text joins the word before the cursor unless a space comes
    /// between them.
    #[must_use]
    pub fn needs_leading_space(&self) -> bool {
        needs_space_after(self.state.character_before_cursor)
    }

    pub fn show(&self, commit: &str, preedit: &str) {
        if !commit.is_empty() {
            self.object.commit_string(commit.to_owned());
        }
        let cursor = preedit.len() as i32;
        self.object
            .set_preedit_string(preedit.to_owned(), cursor, cursor);
        self.object.commit(self.state.done_events);
    }

    pub fn destroy(self) {
        self.object.destroy();
    }

    /// Keeps the protocol object alive without its state.
    #[must_use]
    pub fn into_object(self) -> ZwpInputMethodV2 {
        self.object
    }
}

/// One activation of the input method: a text field that got focus.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Activation(pub(crate) u64);

/// What the compositor said about the input method. Events take effect at
/// `done`.
#[derive(Default)]
struct InputMethodState {
    active: bool,
    pending_active: bool,
    activation: Activation,
    pending_activate: bool,
    unavailable: bool,
    done_events: u32,
    character_before_cursor: Option<char>,
    pending_character_before_cursor: Option<char>,
}

impl InputMethodState {
    fn active_field(&self) -> Option<Activation> {
        (self.active && !self.unavailable).then_some(self.activation)
    }

    fn handle(&mut self, event: Event) {
        match event {
            Event::Activate => {
                self.pending_active = true;
                self.pending_activate = true;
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
                if std::mem::take(&mut self.pending_activate) {
                    self.activation.0 += 1;
                }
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
            input_method.state.handle(event);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn state_after(events: Vec<Event>) -> InputMethodState {
        let mut state = InputMethodState::default();
        for event in events {
            state.handle(event);
        }
        state
    }

    #[test]
    fn a_field_that_gets_focus_is_a_new_activation() {
        let first = state_after(vec![Event::Activate, Event::Done]);
        let first_field = first.active_field();
        assert!(first_field.is_some());

        let second = state_after(vec![
            Event::Activate,
            Event::Done,
            Event::Deactivate,
            Event::Activate,
            Event::Done,
        ]);
        assert!(second.active_field().is_some());
        assert_ne!(
            second.active_field(),
            first_field,
            "focus moved to another field between two dones"
        );
    }

    #[test]
    fn a_state_update_of_the_same_field_keeps_its_activation() {
        let state = state_after(vec![
            Event::Activate,
            Event::Done,
            Event::SurroundingText {
                text: "hi".into(),
                cursor: 2,
                anchor: 2,
            },
            Event::Done,
        ]);
        assert_eq!(state.active_field(), Some(Activation(1)));
    }

    #[test]
    fn a_deactivated_field_has_no_input_method() {
        let state = state_after(vec![
            Event::Activate,
            Event::Done,
            Event::Deactivate,
            Event::Done,
        ]);
        assert_eq!(state.active_field(), None);
    }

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
