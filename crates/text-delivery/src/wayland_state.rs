//! The Wayland side of one delivery thread, and where each utterance's text
//! goes: the input method when the focused field speaks text-input-v3, the
//! virtual keyboard when it does not, or back to the caller when neither works.

use wayland_client::globals::{GlobalList, GlobalListContents};
use wayland_client::protocol::wl_registry::WlRegistry;
use wayland_client::protocol::wl_seat::WlSeat;
use wayland_client::{Connection, Dispatch, QueueHandle, delegate_noop};
use wayland_protocols_misc::zwp_input_method_v2::client::zwp_input_method_manager_v2::ZwpInputMethodManagerV2;
use wayland_protocols_misc::zwp_input_method_v2::client::zwp_input_method_v2::ZwpInputMethodV2;
use wayland_protocols_misc::zwp_virtual_keyboard_v1::client::zwp_virtual_keyboard_manager_v1::ZwpVirtualKeyboardManagerV1;
use wayland_protocols_misc::zwp_virtual_keyboard_v1::client::zwp_virtual_keyboard_v1::ZwpVirtualKeyboardV1;

use crate::Outcome;
use crate::error::DeliveryError;
use crate::input_method::InputMethod;
use crate::text_diff::diff;
use crate::virtual_keyboard::VirtualKeyboard;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Route {
    /// No text yet, so no reason to choose.
    Undecided,
    InputMethod,
    Keyboard,
    /// Neither protocol reaches the focused window.
    Nowhere,
    /// The field lost focus while the user spoke.
    FocusLost,
}

#[derive(Default)]
struct Utterance {
    route: Option<Route>,
    stable: String,
    /// Bytes of `stable` the input method has committed.
    committed: usize,
    unstable: String,
    /// What the virtual keyboard has typed.
    typed: String,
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
        self.deliver();
    }

    pub fn finish(&mut self, newly_stable: &str) -> Outcome {
        self.update(newly_stable, "");
        let utterance = self.utterance.take().unwrap_or_default();
        self.release_input_method();
        match utterance.route {
            Some(Route::Nowhere) => Outcome::NoTextField {
                text: utterance.stable,
            },
            Some(Route::FocusLost) => Outcome::FocusLost,
            _ => Outcome::Delivered,
        }
    }

    pub fn cancel(&mut self) {
        let Some(utterance) = self.utterance.take() else {
            return;
        };
        match utterance.route {
            Some(Route::InputMethod) => {
                if let Some(input_method) = &self.input_method {
                    input_method.show("", "");
                }
            }
            Some(Route::Keyboard) => {
                if let Some(keyboard) = self.keyboard.as_mut() {
                    let erase = diff(&utterance.typed, "");
                    if let Err(error) = keyboard.backspace(erase.backspaces) {
                        log::warn!("delivery: could not erase the typed text: {error}");
                    }
                }
            }
            _ => {}
        }
        self.release_input_method();
    }

    fn deliver(&mut self) {
        let Some(utterance) = self.utterance.as_mut() else {
            return;
        };
        if utterance.route.is_none()
            && (!utterance.stable.is_empty() || !utterance.unstable.is_empty())
        {
            utterance.route = Some(Route::Undecided);
        }
        if utterance.route == Some(Route::Undecided) {
            let route = match &self.input_method {
                Some(input_method) if input_method.is_active() => {
                    if input_method.needs_leading_space() {
                        utterance.stable.insert(0, ' ');
                    }
                    Route::InputMethod
                }
                _ if self.virtual_keyboard_manager.is_some() => Route::Keyboard,
                _ => Route::Nowhere,
            };
            log::info!("delivery: text goes {route:?}");
            utterance.route = Some(route);
        }

        match utterance.route {
            Some(Route::InputMethod) => match &self.input_method {
                Some(input_method) if input_method.is_active() => {
                    input_method.show(
                        &utterance.stable[utterance.committed..],
                        &utterance.unstable,
                    );
                    utterance.committed = utterance.stable.len();
                }
                _ => {
                    log::warn!(
                        "delivery: the text field lost focus; the rest of this utterance is dropped"
                    );
                    utterance.route = Some(Route::FocusLost);
                }
            },
            Some(Route::Keyboard) => {
                let target = format!("{}{}", utterance.stable, utterance.unstable);
                let edit = diff(&utterance.typed, &target);
                if edit.is_noop() {
                    return;
                }
                if self.keyboard.is_none()
                    && let Some(manager) = &self.virtual_keyboard_manager
                {
                    let object = manager.create_virtual_keyboard(&self.seat, &self.queue, ());
                    self.keyboard = Some(VirtualKeyboard::new(object));
                }
                let Some(keyboard) = self.keyboard.as_mut() else {
                    return;
                };
                let typed = keyboard
                    .backspace(edit.backspaces)
                    .and_then(|()| keyboard.type_text(edit.insert));
                match typed {
                    Ok(()) => utterance.typed = target,
                    Err(error) => log::warn!("delivery: typing failed: {error}"),
                }
            }
            _ => {}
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
