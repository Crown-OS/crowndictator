//! The Wayland side of one delivery thread, and where each utterance's text
//! goes: the input method when the focused field speaks text-input-v3, the
//! virtual keyboard when it does not, or back to the caller when neither works.
//! When the field loses focus, the rest of the utterance is dropped.

use wayland_client::globals::{GlobalList, GlobalListContents};
use wayland_client::protocol::wl_registry::WlRegistry;
use wayland_client::protocol::wl_seat::WlSeat;
use wayland_client::{Connection, Dispatch, QueueHandle, delegate_noop};
use wayland_protocols_misc::zwp_input_method_v2::client::zwp_input_method_manager_v2::ZwpInputMethodManagerV2;
use wayland_protocols_misc::zwp_input_method_v2::client::zwp_input_method_v2::ZwpInputMethodV2;
use wayland_protocols_misc::zwp_virtual_keyboard_v1::client::zwp_virtual_keyboard_manager_v1::ZwpVirtualKeyboardManagerV1;
use wayland_protocols_misc::zwp_virtual_keyboard_v1::client::zwp_virtual_keyboard_v1::ZwpVirtualKeyboardV1;

use crate::error::DeliveryError;
use crate::input_method::{Activation, InputMethod};
use crate::keyboard_edit::apply_keyboard_edit;
use crate::virtual_keyboard::VirtualKeyboard;
use crate::{DeliveryFailure, Outcome};

/// Whether an edit shows the text while the user speaks, or ends the
/// utterance.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Edit {
    Live,
    Final,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Route {
    /// The field of this activation shows the text.
    InputMethod(Activation),
    /// The keys go to the focused window. The input method's last activation
    /// when the keys started, if an input method is bound.
    Keyboard(Option<Activation>),
    /// Neither protocol reached the focused window when text came. Nothing
    /// went out, so the next text chooses again.
    Nowhere,
    /// The field lost focus while the user spoke.
    FocusLost,
}

#[derive(Default)]
struct Utterance {
    /// `None` until the first text.
    route: Option<Route>,
    /// The cursor follows a word, so the input method puts a space before the
    /// text.
    separator: bool,
    stable: String,
    unstable: String,
    /// What the virtual keyboard has typed.
    typed: String,
}

/// Whether the text needs a route now: the first text, or text while no
/// protocol reached the window. A used route is kept, so no text goes out
/// twice.
fn needs_route(route: Option<Route>, has_text: bool) -> bool {
    has_text && matches!(route, None | Some(Route::Nowhere))
}

/// The text with the separator before it, when there is text.
fn with_separator(separator: bool, text: &str) -> String {
    if separator && !text.is_empty() {
        format!(" {text}")
    } else {
        text.to_owned()
    }
}

/// Whether the field of the input method route still has the input method.
fn input_method_field_kept(started_in: Activation, active_field: Option<Activation>) -> bool {
    active_field == Some(started_in)
}

/// The keys go to whatever has focus, and only the input method tells when
/// focus moves: a text field that gets the input method after the keys
/// started means that focus left the field of the keys. Without an input
/// method there is no such sign, and the keys keep going.
fn keyboard_field_kept(at_start: Option<Activation>, now: Option<Activation>) -> bool {
    match (at_start, now) {
        (Some(at_start), Some(now)) => at_start == now,
        _ => true,
    }
}

pub struct WaylandState {
    seat: WlSeat,
    input_method_manager: Option<ZwpInputMethodManagerV2>,
    virtual_keyboard_manager: Option<ZwpVirtualKeyboardManagerV1>,
    pub(crate) input_method: Option<InputMethod>,
    seat_has_other_input_method: Option<ZwpInputMethodV2>,
    keyboard: Option<VirtualKeyboard>,
    utterance: Option<Utterance>,
    queue: QueueHandle<Self>,
}

impl WaylandState {
    pub fn new(globals: &GlobalList, queue: &QueueHandle<Self>) -> Result<Self, DeliveryError> {
        let seat = globals
            .bind::<WlSeat, _, _>(queue, 1..=1, ())
            .map_err(|_| DeliveryError::NoSeat)?;
        let input_method_manager = globals
            .bind::<ZwpInputMethodManagerV2, _, _>(queue, 1..=1, ())
            .ok();
        let virtual_keyboard_manager = globals
            .bind::<ZwpVirtualKeyboardManagerV1, _, _>(queue, 1..=1, ())
            .ok();
        if input_method_manager.is_none() {
            log::warn!(
                "delivery: the compositor offers no zwp_input_method_v2; text is typed with keys"
            );
        }
        Ok(Self {
            seat,
            input_method_manager,
            virtual_keyboard_manager,
            input_method: None,
            seat_has_other_input_method: None,
            keyboard: None,
            utterance: None,
            queue: queue.clone(),
        })
    }

    pub fn begin(&mut self) {
        self.cancel();
        self.utterance = Some(Utterance::default());
        if self.input_method.is_none()
            && self.seat_has_other_input_method.is_none()
            && let Some(manager) = &self.input_method_manager
        {
            let object = manager.get_input_method(&self.seat, &self.queue, ());
            self.input_method = Some(InputMethod::new(object));
        }
    }

    pub fn update(&mut self, newly_stable: &str, unstable: &str) {
        let Some(utterance) = self.utterance.as_mut() else {
            return;
        };
        utterance.stable.push_str(newly_stable);
        utterance.unstable.clear();
        utterance.unstable.push_str(unstable);
        if let Err(error) = self.deliver(Edit::Live) {
            log::warn!("delivery: typing failed: {error}");
        }
    }

    pub fn finish(&mut self, newly_stable: &str) -> Outcome {
        let Some(utterance) = self.utterance.as_mut() else {
            return Outcome::Delivered;
        };
        utterance.stable.push_str(newly_stable);
        utterance.unstable.clear();
        let delivered = self.deliver(Edit::Final);
        let utterance = self.utterance.take().unwrap_or_default();
        self.release_input_method();
        match (utterance.route, delivered) {
            (_, Err(error)) => {
                log::error!("delivery: the last text was not typed: {error}");
                Outcome::Failed(DeliveryFailure::Typing)
            }
            (Some(Route::Nowhere), Ok(())) => Outcome::NoTextField {
                text: utterance.stable,
            },
            (Some(Route::FocusLost), Ok(())) => Outcome::FocusLost,
            (_, Ok(())) => Outcome::Delivered,
        }
    }

    /// Takes back what the utterance showed, when the field that shows it
    /// still has focus.
    pub fn cancel(&mut self) {
        let Some(mut utterance) = self.utterance.take() else {
            return;
        };
        self.check_focus(&mut utterance);
        match utterance.route {
            Some(Route::InputMethod(_)) => {
                if let Some(input_method) = &self.input_method {
                    input_method.show("", "");
                }
            }
            Some(Route::Keyboard(_)) => {
                if let Some(keyboard) = self.keyboard.as_mut()
                    && let Err(error) = apply_keyboard_edit(&mut utterance.typed, "", keyboard)
                {
                    log::warn!("delivery: could not erase the typed text: {error}");
                }
            }
            _ => {}
        }
        self.release_input_method();
    }

    /// Ends the route when the field it writes to lost focus.
    fn check_focus(&self, utterance: &mut Utterance) {
        let kept = match utterance.route {
            Some(Route::InputMethod(started_in)) => input_method_field_kept(
                started_in,
                self.input_method
                    .as_ref()
                    .and_then(InputMethod::active_field),
            ),
            Some(Route::Keyboard(at_start)) => keyboard_field_kept(
                at_start,
                self.input_method.as_ref().map(InputMethod::last_activation),
            ),
            _ => true,
        };
        if !kept {
            log::warn!(
                "delivery: the text field lost focus; the rest of this utterance is dropped"
            );
            utterance.route = Some(Route::FocusLost);
        }
    }

    /// Shows the utterance in the field. The input method keeps it all in the
    /// preedit until the final edit commits it, so a cancel leaves the field
    /// as it was. An error says that the keyboard could not type the text.
    fn deliver(&mut self, edit: Edit) -> std::io::Result<()> {
        let Some(mut utterance) = self.utterance.take() else {
            return Ok(());
        };
        let delivered = self.deliver_utterance(&mut utterance, edit);
        self.utterance = Some(utterance);
        delivered
    }

    fn deliver_utterance(&mut self, utterance: &mut Utterance, edit: Edit) -> std::io::Result<()> {
        let has_text = !utterance.stable.is_empty() || !utterance.unstable.is_empty();
        if needs_route(utterance.route, has_text) {
            let active_field = self
                .input_method
                .as_ref()
                .and_then(|input_method| Some((input_method, input_method.active_field()?)));
            let route = match active_field {
                Some((input_method, field)) => {
                    utterance.separator = input_method.needs_leading_space();
                    Route::InputMethod(field)
                }
                None if self.virtual_keyboard_manager.is_some() => {
                    Route::Keyboard(self.input_method.as_ref().map(InputMethod::last_activation))
                }
                None => Route::Nowhere,
            };
            if utterance.route != Some(route) {
                log::info!("delivery: text goes {route:?}");
            }
            utterance.route = Some(route);
        }
        self.check_focus(utterance);

        match utterance.route {
            Some(Route::InputMethod(_)) => {
                if let Some(input_method) = &self.input_method {
                    match edit {
                        Edit::Live => input_method.show(
                            "",
                            &with_separator(
                                utterance.separator,
                                &format!("{}{}", utterance.stable, utterance.unstable),
                            ),
                        ),
                        Edit::Final => input_method
                            .show(&with_separator(utterance.separator, &utterance.stable), ""),
                    }
                }
                Ok(())
            }
            Some(Route::Keyboard(_)) => {
                if self.keyboard.is_none()
                    && let Some(manager) = &self.virtual_keyboard_manager
                {
                    let object = manager.create_virtual_keyboard(&self.seat, &self.queue, ());
                    self.keyboard = Some(VirtualKeyboard::new(object));
                }
                let Some(keyboard) = self.keyboard.as_mut() else {
                    return Ok(());
                };
                let target = format!("{}{}", utterance.stable, utterance.unstable);
                apply_keyboard_edit(&mut utterance.typed, &target, keyboard)
            }
            _ => Ok(()),
        }
    }

    fn release_input_method(&mut self) {
        let Some(input_method) = self.input_method.take() else {
            return;
        };
        if input_method.is_unavailable() {
            log::info!(
                "delivery: another input method owns the seat; typing with keys from now on"
            );
            self.seat_has_other_input_method = Some(input_method.into_object());
        } else {
            input_method.destroy();
        }
    }
}

impl Dispatch<WlRegistry, GlobalListContents> for WaylandState {
    fn event(
        _: &mut Self,
        _: &WlRegistry,
        _: <WlRegistry as wayland_client::Proxy>::Event,
        _: &GlobalListContents,
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
    }
}

delegate_noop!(WaylandState: ignore WlSeat);
delegate_noop!(WaylandState: ZwpInputMethodManagerV2);
delegate_noop!(WaylandState: ZwpVirtualKeyboardManagerV1);
delegate_noop!(WaylandState: ZwpVirtualKeyboardV1);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_route_that_reached_nothing_is_chosen_again() {
        assert!(needs_route(None, true));
        assert!(needs_route(Some(Route::Nowhere), true));
        assert!(!needs_route(None, false));
        assert!(!needs_route(Some(Route::Keyboard(None)), true));
        assert!(!needs_route(Some(Route::InputMethod(Activation(1))), true));
    }

    #[test]
    fn the_separator_comes_only_with_words() {
        assert_eq!(with_separator(true, ""), "");
        assert_eq!(with_separator(true, "word"), " word");
        assert_eq!(with_separator(false, "word"), "word");
    }

    #[test]
    fn the_input_method_route_ends_when_another_field_gets_focus() {
        let (field_a, field_b) = (Activation(1), Activation(2));
        assert!(input_method_field_kept(field_a, Some(field_a)));
        assert!(!input_method_field_kept(field_a, Some(field_b)));
        assert!(!input_method_field_kept(field_a, None));
    }

    #[test]
    fn the_keyboard_route_ends_when_a_text_field_gets_focus() {
        assert!(keyboard_field_kept(
            Some(Activation(1)),
            Some(Activation(1))
        ));
        assert!(!keyboard_field_kept(
            Some(Activation(1)),
            Some(Activation(2))
        ));
        assert!(keyboard_field_kept(None, None), "no input method, no sign");
    }
}
