//! Orchestrates hotkey → audio → live recognition → text, drives the overlay,
//! and follows `input.ron` while it does.
//!
//! # One loop, two kinds of news
//!
//! The controller thread hears about two things: the chord going down or coming
//! up, and the settings changing underneath it. Both arrive on the same channel
//! as an [`Event`], which is what makes "the user switched dictation off while
//! holding the chord" an ordinary sequence of messages rather than a race
//! between two threads. The settings are only ever read here, on this thread,
//! between events — so there is no lock around them and no moment where half of
//! a change has been applied.
//!
//! Each of the four settings lands somewhere different, and when:
//!
//! * the switch and the shortcut go to the hotkey watcher immediately, because
//!   they decide whether events happen at all;
//! * the microphone is read at the start of each recording, because that is the
//!   only moment it means anything;
//! * the backend preference goes to the ASR thread, which picks it up the next
//!   time it loads the model — brought forward by unloading it now.

use std::sync::mpsc;
use std::time::Duration;

use crownos_config::schema::{DictationModel, Input};
use streaming_asr::ModelId;

use text_delivery::{Abandoned, FinishTicket, Outcome};

use crate::asr::{self, AsrCommand, Ended, ModelConfig};
use crate::audio;
use crate::hotkey::{self, HotkeyEvent};
use crate::inject;
use crate::settings;
use crate::state::{Phase, Shared, set_phase};
use crate::util::wake::Wake;

/// Recordings shorter than this are treated as an accidental tap.
const MIN_UTTERANCE: Duration = Duration::from_millis(350);
/// Model is dropped from (V)RAM after this long without dictation.
const IDLE_TTL: Duration = Duration::from_secs(300);
/// Generous: the very first utterance may wait for the model download.
const END_TIMEOUT: Duration = Duration::from_secs(600);

pub struct Options {
    /// `--cpu`: never use the GPU, whatever `input.ron` says.
    ///
    /// A flag beats a preference, because the flag is what somebody typed on
    /// the command line for this run, and a settings file they may not even
    /// have open should not quietly override it.
    pub force_cpu: bool,
    /// `--model <name>`: override `input.ron`'s `dictation_model` for this run.
    pub model_override: Option<ModelId>,
}

/// Everything the controller loop waits on.
enum Event {
    /// The configured chord went down or came back up.
    Hotkey(HotkeyEvent),
    /// `input.ron` changed. Carries the whole section — see [`crate::settings`].
    Settings(Input),
}

pub fn spawn(shared: Shared, ui: Wake, opts: Options) {
    let mut input = settings::load();

    let mut current_config = recognition_config(&input, &opts);
    let asr_tx = asr::spawn(current_config, IDLE_TTL);

    let (tx, rx) = mpsc::channel::<Event>();
    let hotkeys = hotkey::spawn(
        {
            let tx = tx.clone();
            move |event| {
                let _ = tx.send(Event::Hotkey(event));
            }
        },
        input.dictation_hotkey,
        input.dictation_enabled,
    );
    // Held for the life of the thread: dropping it would stop the daemon
    // following the file it is configured by.
    let subscription = settings::watch(move |new| {
        let _ = tx.send(Event::Settings(new));
    });

    announce(&input, current_config.model);
    audio::watch_sources();

    std::thread::Builder::new()
        .name("controller".into())
        .spawn(move || {
            let _subscription = subscription;
            let mut rec: Option<audio::Recording> = None;

            for event in rx {
                match event {
                    Event::Settings(new) => {
                        if new == input {
                            continue;
                        }
                        // The switch and the chord first: they decide whether
                        // there will be any more hotkey events at all, and
                        // switching off mid-utterance comes back around as a
                        // `Released` that stops the recording properly.
                        hotkeys.configure(new.dictation_hotkey, new.dictation_enabled);

                        let next_config = recognition_config(&new, &opts);
                        if next_config != current_config {
                            current_config = next_config;
                            let _ = asr_tx.send(AsrCommand::Configure(next_config));
                        }

                        input = new;
                        announce(&input, current_config.model);
                    }

                    Event::Hotkey(HotkeyEvent::Pressed) => {
                        if rec.is_some() {
                            continue;
                        }
                        let _ = asr_tx.send(AsrCommand::Begin);
                        let audio_tx = asr_tx.clone();
                        let started = audio::start(
                            shared.clone(),
                            input.dictation_microphone.as_deref(),
                            move |samples| {
                                let _ = audio_tx.send(AsrCommand::Audio(samples));
                            },
                        );
                        match started {
                            Ok(r) => {
                                rec = Some(r);
                                set_phase(&shared, Phase::Listening);
                            }
                            Err(e) => {
                                log::error!("audio: {e:#}");
                                let _ = asr_tx.send(AsrCommand::Cancel);
                                set_phase(&shared, Phase::Error);
                            }
                        }
                        ui.wake();
                    }

                    Event::Hotkey(HotkeyEvent::Released) => {
                        let Some(r) = rec.take() else { continue };
                        let length = r.stop();
                        if length < MIN_UTTERANCE {
                            log::debug!("controller: {:.2}s tap ignored", length.as_secs_f32());
                            let _ = asr_tx.send(AsrCommand::Cancel);
                            set_phase(&shared, Phase::Hidden);
                            ui.wake();
                            continue;
                        }
                        set_phase(&shared, Phase::Thinking);
                        ui.wake();
                        set_phase(&shared, finish_utterance(&asr_tx));
                        ui.wake();
                    }
                }
            }
        })
        .expect("spawn controller thread");
}

/// Settles the utterance and types it the old way when no live route reached
/// the focused window.
fn finish_utterance(asr_tx: &mpsc::Sender<AsrCommand>) -> Phase {
    let (reply_tx, reply_rx) = mpsc::channel();
    let ticket = FinishTicket::default();
    let _ = asr_tx.send(AsrCommand::End {
        reply: reply_tx,
        ticket: ticket.clone(),
    });
    match wait_for_end(&reply_rx, &ticket, END_TIMEOUT) {
        Ok(Ended { text, .. }) if text.trim().is_empty() => {
            log::info!("controller: nothing recognized");
            Phase::Hidden
        }
        Ok(Ended { text, outcome }) => {
            log::info!("controller: \"{text}\"");
            match outcome {
                Outcome::Delivered => Phase::Success,
                Outcome::FocusLost => Phase::Error,
                Outcome::Failed(failure) => {
                    log::error!("controller: the text was not delivered ({failure:?})");
                    Phase::Error
                }
                Outcome::NoTextField { text } => match inject::type_text(text.trim()) {
                    Ok(()) => Phase::Success,
                    Err(e) => {
                        log::error!("inject: {e:#}");
                        Phase::Error
                    }
                },
            }
        }
        Err(e) => {
            log::error!("asr: {e:#}");
            Phase::Error
        }
    }
}

/// Waits up to `timeout` for the recognition thread. When the time runs out
/// before the thread starts to deliver the text, the thread takes the
/// utterance back and no text goes out later. When the thread already started,
/// its answer comes soon, because the delivery of the text has its own short
/// limit.
fn wait_for_end(
    reply: &mpsc::Receiver<anyhow::Result<Ended>>,
    ticket: &FinishTicket,
    timeout: Duration,
) -> anyhow::Result<Ended> {
    match reply.recv_timeout(timeout) {
        Ok(ended) => ended,
        Err(mpsc::RecvTimeoutError::Disconnected) => {
            Err(anyhow::anyhow!("the recognition thread stopped"))
        }
        Err(mpsc::RecvTimeoutError::Timeout) => match ticket.abandon() {
            Abandoned::BeforeStart => Err(anyhow::anyhow!(
                "the speech model did not answer in {timeout:?}; the utterance is dropped"
            )),
            Abandoned::AfterStart => reply
                .recv()
                .map_err(|_| anyhow::anyhow!("the recognition thread stopped"))?,
        },
    }
}

/// Maps the persisted config enum into `streaming-asr`'s model selector.
pub fn model_from_config(model: DictationModel) -> ModelId {
    match model {
        DictationModel::NemotronSpeech06B => ModelId::NemotronSpeech06B,
        DictationModel::ParakeetRealtime120M => ModelId::ParakeetRealtime120M,
    }
}

/// Whether the model should be loaded onto the GPU.
fn gpu_wanted(input: &Input, force_cpu: bool) -> bool {
    !force_cpu && input.dictation_gpu
}

fn recognition_config(input: &Input, opts: &Options) -> ModelConfig {
    ModelConfig {
        model: opts
            .model_override
            .unwrap_or_else(|| model_from_config(input.dictation_model)),
        prefer_gpu: gpu_wanted(input, opts.force_cpu),
    }
}

/// Say what the daemon is now doing, so the log answers "why is nothing
/// happening" without anybody opening the config file.
fn announce(input: &Input, active_model: ModelId) {
    if !input.dictation_enabled {
        log::info!("dictation is switched off in input.ron");
    } else if input.dictation_hotkey.is_empty() {
        log::warn!("dictation is on but no shortcut is set in input.ron");
    } else {
        log::info!(
            "hold {} to dictate ({})",
            input.dictation_hotkey,
            active_model.display_name()
        );
    }
}

/// `--demo`: cycle the overlay through its states with synthetic audio so
/// the visuals can be tuned/verified without speaking or loading the model.
pub fn spawn_demo(shared: Shared, ui: Wake) {
    std::thread::Builder::new()
        .name("demo".into())
        .spawn(move || {
            let t0 = std::time::Instant::now();
            loop {
                set_phase(&shared, Phase::Listening);
                ui.wake();
                let until = std::time::Instant::now() + Duration::from_secs(5);
                while std::time::Instant::now() < until {
                    // Syllable-rate bursts under a slower breath envelope, so
                    // the waveform has speech-like peaks and pauses.
                    let t = t0.elapsed().as_secs_f32();
                    let syll = ((t * 7.0).sin() * 0.5 + 0.5).powf(0.6);
                    let breath = ((t * 0.9).sin() * 0.5 + 0.5).powf(2.0);
                    crate::state::push_wave(&shared, (syll * breath * 1.4).min(1.0));
                    std::thread::sleep(Duration::from_millis(21));
                }
                set_phase(&shared, Phase::Thinking);
                ui.wake();
                std::thread::sleep(Duration::from_secs(2));
                set_phase(&shared, Phase::Success);
                ui.wake();
                std::thread::sleep(Duration::from_secs(3));
            }
        })
        .expect("spawn demo thread");
}

#[cfg(test)]
mod tests {
    use super::*;

    const SHORT_TIMEOUT: Duration = Duration::from_millis(50);

    #[test]
    fn a_late_answer_before_the_delivery_drops_the_utterance() {
        let (_reply_tx, reply_rx) = mpsc::channel();
        let ticket = FinishTicket::default();
        assert!(wait_for_end(&reply_rx, &ticket, SHORT_TIMEOUT).is_err());
        assert!(
            !ticket.start(),
            "the recognition thread must not deliver the text now"
        );
    }

    #[test]
    fn a_started_delivery_is_waited_for() -> anyhow::Result<()> {
        let (reply_tx, reply_rx) = mpsc::channel();
        let ticket = FinishTicket::default();
        assert!(ticket.start(), "the recognition thread starts the delivery");
        let recognition = std::thread::spawn(move || {
            std::thread::sleep(SHORT_TIMEOUT * 2);
            let _ = reply_tx.send(Ok(Ended {
                text: "hello".into(),
                outcome: Outcome::Delivered,
            }));
        });
        let ended = wait_for_end(&reply_rx, &ticket, SHORT_TIMEOUT)?;
        assert_eq!(ended.text, "hello");
        recognition
            .join()
            .map_err(|_| anyhow::anyhow!("the recognition thread panicked"))?;
        Ok(())
    }

    /// The flag is the stronger statement of the two.
    #[test]
    fn the_cpu_flag_overrides_the_preference() {
        let on = Input {
            dictation_gpu: true,
            ..Input::default()
        };
        let off = Input {
            dictation_gpu: false,
            ..Input::default()
        };

        assert!(gpu_wanted(&on, false));
        assert!(!gpu_wanted(&off, false));
        assert!(!gpu_wanted(&on, true), "--cpu wins over the setting");
        assert!(!gpu_wanted(&off, true));
    }

    #[test]
    fn recognition_config_honors_model_selection_and_cli_override() {
        let nemotron = Input::default();
        let parakeet = Input {
            dictation_model: DictationModel::ParakeetRealtime120M,
            dictation_gpu: false,
            ..Input::default()
        };

        assert_eq!(
            recognition_config(
                &nemotron,
                &Options {
                    force_cpu: false,
                    model_override: None,
                },
            ),
            ModelConfig {
                model: ModelId::NemotronSpeech06B,
                prefer_gpu: true,
            }
        );
        assert_eq!(
            recognition_config(
                &parakeet,
                &Options {
                    force_cpu: false,
                    model_override: None,
                },
            ),
            ModelConfig {
                model: ModelId::ParakeetRealtime120M,
                prefer_gpu: false,
            }
        );
        assert_eq!(
            recognition_config(
                &nemotron,
                &Options {
                    force_cpu: true,
                    model_override: Some(ModelId::ParakeetRealtime120M),
                },
            ),
            ModelConfig {
                model: ModelId::ParakeetRealtime120M,
                prefer_gpu: false,
            }
        );
    }
}
