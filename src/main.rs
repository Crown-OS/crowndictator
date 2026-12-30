//! crowndictator — push-to-talk dictation for Wayland.
//!
//! Hold the shortcut and speak: the words appear in the focused text field
//! while you talk, and the last few change in place when the recognizer hears
//! more. Recognition is local, with NVIDIA Nemotron Speech Streaming 0.6B by
//! default or NVIDIA Parakeet Realtime EOU 120M (ONNX Runtime, CUDA when
//! available). A small waveform pill rendered through crownui sits at the bottom
//! of the screen while it listens.
//!
//! The shortcut — along with the switch that turns the whole thing off, which
//! microphone to record from, whether to use the GPU, and which speech model to
//! run — comes from `~/.config/crownos/input.ron`, which the settings panel's
//! Input page writes and this daemon follows live. See [`settings`].
//!
//! Debug modes:
//!   crowndictator --demo                  cycle overlay states with fake audio
//!   crowndictator --transcribe f.wav      stream a wav file and print each update
//!   crowndictator --model nemotron|parakeet  override the configured speech model
//!   crowndictator --cpu                   skip CUDA even if available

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

use std::path::PathBuf;
use std::str::FromStr;

use anyhow::{Context, Result, anyhow};
use streaming_asr::ModelId;
use util::wake::Wake;

#[derive(Debug, Default, PartialEq, Eq)]
struct CliArgs {
    force_cpu: bool,
    demo: bool,
    transcribe: Option<PathBuf>,
    model_override: Option<ModelId>,
}

fn parse_args(args: &[String]) -> Result<CliArgs> {
    let mut parsed = CliArgs::default();
    let mut iter = args.iter();
    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "--cpu" => parsed.force_cpu = true,
            "--demo" => parsed.demo = true,
            "--transcribe" => {
                let path = iter
                    .next()
                    .filter(|value| !value.starts_with("--"))
                    .ok_or_else(|| anyhow!("--transcribe needs a wav path"))?;
                parsed.transcribe = Some(PathBuf::from(path));
            }
            "--model" => {
                let value = iter
                    .next()
                    .ok_or_else(|| anyhow!("--model needs a value (nemotron or parakeet)"))?;
                parsed.model_override = Some(parse_model_arg(value)?);
            }
            other => {
                if let Some(value) = other.strip_prefix("--model=") {
                    parsed.model_override = Some(parse_model_arg(value)?);
                } else {
                    return Err(anyhow!("unknown argument {other:?}"));
                }
            }
        }
    }
    Ok(parsed)
}

fn parse_model_arg(value: &str) -> Result<ModelId> {
    ModelId::from_str(value)
        .map_err(|()| anyhow!("unknown model {value:?}; expected nemotron or parakeet"))
}

fn main() -> Result<()> {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info")).init();

    let raw_args: Vec<String> = std::env::args().skip(1).collect();
    let cli = parse_args(&raw_args)?;

    if let Some(path) = cli.transcribe.as_deref() {
        // One shot, so the model and backend are decided here and now: CLI
        // flags beat whatever the user configured for the daemon.
        let input = settings::load();
        let model = cli
            .model_override
            .unwrap_or_else(|| controller::model_from_config(input.dictation_model));
        let prefer_gpu = !cli.force_cpu && input.dictation_gpu;
        return transcribe_file::transcribe(path, model, prefer_gpu);
    }

    let shared = state::new_shared();
    let wake = Wake::default();
    let start_workers = {
        let shared = shared.clone();
        let wake = wake.clone();
        let force_cpu = cli.force_cpu;
        let model_override = cli.model_override;
        move || {
            if cli.demo {
                controller::spawn_demo(shared, wake);
            } else {
                // The controller says what it is listening for once it has read
                // `input.ron` — there is no shortcut to name from out here.
                controller::spawn(
                    shared,
                    wake,
                    controller::Options {
                        force_cpu,
                        model_override,
                    },
                );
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_model_transcribe_and_cpu_flags_in_any_order() -> Result<()> {
        let args: Vec<String> = ["--model", "parakeet", "--transcribe", "clip.wav", "--cpu"]
            .into_iter()
            .map(String::from)
            .collect();
        assert_eq!(
            parse_args(&args)?,
            CliArgs {
                force_cpu: true,
                demo: false,
                transcribe: Some(PathBuf::from("clip.wav")),
                model_override: Some(ModelId::ParakeetRealtime120M),
            }
        );

        let eq_args: Vec<String> = ["--model=nemotron"].into_iter().map(String::from).collect();
        assert_eq!(
            parse_args(&eq_args)?.model_override,
            Some(ModelId::NemotronSpeech06B)
        );
        Ok(())
    }

    #[test]
    fn rejects_invalid_or_incomplete_cli_flags() {
        let missing_path: Vec<String> = ["--transcribe", "--cpu"]
            .into_iter()
            .map(String::from)
            .collect();
        assert!(parse_args(&missing_path).is_err());

        let bad_model: Vec<String> = ["--model", "whisper"]
            .into_iter()
            .map(String::from)
            .collect();
        assert!(parse_args(&bad_model).is_err());
    }
}
