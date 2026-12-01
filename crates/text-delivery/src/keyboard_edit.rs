//! Turns the text that the keyboard typed into the latest text, and keeps an
//! exact record of what reached the field when a key cannot be sent.

use crate::text_diff::diff;

/// The keys stopped after the first `typed_bytes` of the text.
#[derive(Debug)]
pub struct TypingStopped {
    pub typed_bytes: usize,
    pub error: std::io::Error,
}

pub trait KeyboardTyping {
    /// Erases `count` characters before the cursor. On an error no key was sent.
    fn backspace(&mut self, count: usize) -> std::io::Result<()>;
    fn type_text(&mut self, text: &str) -> Result<(), TypingStopped>;
}

/// Changes the field from `typed` to `target`. `typed` always says what the
/// field has, also after an error.
pub fn apply_keyboard_edit(
    typed: &mut String,
    target: &str,
    keyboard: &mut impl KeyboardTyping,
) -> std::io::Result<()> {
    let edit = diff(typed, target);
    if edit.is_noop() {
        return Ok(());
    }
    keyboard.backspace(edit.backspaces)?;
    typed.truncate(typed.len() - edit.delete_bytes);
    match keyboard.type_text(edit.insert) {
        Ok(()) => {
            typed.push_str(edit.insert);
            Ok(())
        }
        Err(stopped) => {
            typed.push_str(&edit.insert[..stopped.typed_bytes]);
            Err(stopped.error)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A field that holds what the keys typed. `fail_typing` makes the next
    /// `type_text` stop before it sends a key.
    #[derive(Default)]
    struct FakeField {
        text: String,
        fail_typing: bool,
    }

    impl KeyboardTyping for FakeField {
        fn backspace(&mut self, count: usize) -> std::io::Result<()> {
            for _ in 0..count {
                self.text.pop();
            }
            Ok(())
        }

        fn type_text(&mut self, text: &str) -> Result<(), TypingStopped> {
            if std::mem::take(&mut self.fail_typing) {
                return Err(TypingStopped {
                    typed_bytes: 0,
                    error: std::io::Error::other("no keymap"),
                });
            }
            self.text.push_str(text);
            Ok(())
        }
    }

    #[test]
    fn a_failed_insert_keeps_the_erase_on_record() {
        let mut field = FakeField::default();
        let mut typed = String::new();
        assert!(apply_keyboard_edit(&mut typed, "cat", &mut field).is_ok());

        field.fail_typing = true;
        assert!(apply_keyboard_edit(&mut typed, "car", &mut field).is_err());
        assert_eq!(typed, field.text, "the t was erased before the r failed");

        assert!(apply_keyboard_edit(&mut typed, "can", &mut field).is_ok());
        assert_eq!(field.text, "can");
        assert_eq!(typed, "can");
    }
}
