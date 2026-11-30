//! crowndictator — push-to-talk dictation for Wayland.
//!
//! Hold the shortcut and speak: the words appear in the focused text field
//! while you talk, and the last few change in place when the recognizer hears
//! more. Recognition is local, with NVIDIA Nemotron Speech Streaming 0.6B
//! (ONNX Runtime, CUDA when available). A small waveform pill rendered through
//! crownui sits at the bottom of the screen while it listens.
//!
//! The shortcut — along with the switch that turns the whole thing off, which
//! microphone to record from, and whether to use the GPU — comes from
//! `~/.config/crownos/input.ron`, which the settings panel's Input page writes
//! and this daemon follows live. See [`settings`].
//!
//! Debug modes:
//!   crowndictator --demo              cycle overlay states with fake audio
//!   crowndictator --transcribe f.wav  stream a wav file and print each update
//!   crowndictator --cpu               skip CUDA even if available

mod asr;
mod audio;
mod controller;
mod hotkey;
mod inject;
mod settings;
mod state;
mod transcribe_file;
mod util;
mod wav;
mod waveform;

use anyhow::{Context, Result, anyhow};
use util::wake::Wake;

fn main() -> Result<()> {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info")).init();

    let args: Vec<String> = std::env::args().skip(1).collect();
    let force_cpu = args.iter().any(|a| a == "--cpu");
    let demo = args.iter().any(|a| a == "--demo");

    if let Some(i) = args.iter().position(|a| a == "--transcribe") {
        let path = args
            .get(i + 1)
            .ok_or_else(|| anyhow!("--transcribe needs a wav path"))?;
        // One shot, so the backend is decided here and now: the flag, else
        // whatever the user configured for the daemon.
        let prefer_gpu = !force_cpu && settings::load().dictation_gpu;
        return transcribe_file::transcribe(std::path::Path::new(path), prefer_gpu);
    }

    let shared = state::new_shared();
    let wake = Wake::default();
    let start_workers = {
        let shared = shared.clone();
        let wake = wake.clone();
        move || {
            if demo {
                controller::spawn_demo(shared, wake);
            } else {
                // The controller says what it is listening for once it has read
                // `input.ron` — there is no shortcut to name from out here.
                controller::spawn(shared, wake, controller::Options { force_cpu });
            }
        }
    };

    // The overlay is purely decorative: its root takes no pointer input, so
    // clicks pass through the surface.
    crownui::run(
        waveform::overlay(shared, wake, start_workers),
        waveform::app_config(),
    )
    .context("the overlay stopped")
}
