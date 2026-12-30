//! The recognition thread: 16 kHz audio in while the chord is held, live text
//! out to the focused field through [`Delivery`].
//!
//! The thread owns the model. It loads it when an utterance starts and drops it
//! (freeing VRAM and RAM) after an idle timeout or when the backend
//! preference changes. A change during an utterance waits until the utterance
//! ends. When the model cannot load at the start, the audio is kept, and the
//! end of the utterance tries the load again and recognizes all of it.

mod live_text;
mod speech_model;
#[cfg(test)]
mod tests;

use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender};
use std::time::Duration;

use anyhow::{Context, Result, anyhow};
use live_text::LiveText;
use speech_model::SpeechModel;
use streaming_asr::{ModelId, StreamingRecognizer};
use text_delivery::{Delivery, FinishTicket, Outcome};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModelConfig {
    pub model: ModelId,
    pub prefer_gpu: bool,
}

pub enum AsrCommand {
    /// Update the desired model or GPU preference; if an utterance is active,
    /// wait until it finishes before dropping a mismatched recognizer.
    Configure(ModelConfig),
    /// A new utterance starts.
    Begin,
    /// More 16 kHz audio of the utterance.
    Audio(Vec<f32>),
    /// The chord came up: settle the text and report where it went. The text
    /// goes out only when `ticket` says that the controller still waits.
    End {
        reply: Sender<Result<Ended>>,
        ticket: FinishTicket,
    },
    /// The press was too short to be speech: take back what was shown.
    Cancel,
}

pub struct Ended {
    pub text: String,
    pub outcome: Outcome,
}

pub fn spawn(initial: ModelConfig, idle_ttl: Duration) -> Sender<AsrCommand> {
    let (commands, receiver) = mpsc::channel();
    let spawned = std::thread::Builder::new()
        .name("asr".into())
        .spawn(move || {
            let delivery = Delivery::connect()
                .inspect_err(|error| {
                    log::warn!("asr: no live text ({error}); text is typed when the chord comes up")
                })
                .ok();
            let load_model = move |config: ModelConfig| {
                StreamingRecognizer::load_model(config.model, config.prefer_gpu)
                    .context("load the speech model")
            };
            Worker::new(initial, load_model, delivery).run(&receiver, idle_ttl);
        });
    if let Err(error) = spawned {
        log::error!("asr: cannot start the recognition thread: {error}");
    }
    commands
}

enum Utterance {
    /// Recognized while the user speaks. `text` is the settled text so far.
    Streaming { text: String },
    /// The model did not load at the start; the audio waits for the end.
    Recording { audio: Vec<f32> },
}

struct Worker<Model, Live, Load> {
    desired: ModelConfig,
    loaded: Option<ModelConfig>,
    load_model: Load,
    recognizer: Option<Model>,
    delivery: Option<Live>,
    utterance: Option<Utterance>,
}

impl<Model, Live, Load> Worker<Model, Live, Load>
where
    Model: SpeechModel,
    Live: LiveText,
    Load: FnMut(ModelConfig) -> Result<Model>,
{
    fn new(desired: ModelConfig, load_model: Load, delivery: Option<Live>) -> Self {
        Self {
            desired,
            loaded: None,
            load_model,
            recognizer: None,
            delivery,
            utterance: None,
        }
    }

    fn run(mut self, commands: &Receiver<AsrCommand>, idle_ttl: Duration) {
        loop {
            let command = if self.utterance.is_some() {
                commands.recv().map_err(|_| RecvTimeoutError::Disconnected)
            } else {
                commands.recv_timeout(idle_ttl)
            };
            match command {
                Ok(command) => self.handle(command),
                Err(RecvTimeoutError::Timeout) => {
                    if self.recognizer.is_some() {
                        self.drop_recognizer();
                        log::info!("asr: idle for {idle_ttl:?}, model unloaded");
                    }
                }
                Err(RecvTimeoutError::Disconnected) => return,
            }
        }
    }

    fn handle(&mut self, command: AsrCommand) {
        match command {
            AsrCommand::Configure(next) => {
                self.desired = next;
                if self.utterance.is_none() {
                    self.sync_loaded_config();
                }
            }
            AsrCommand::Begin => self.begin(),
            AsrCommand::Audio(samples) => self.listen(&samples),
            AsrCommand::End { reply, ticket } => {
                let ended = self.end(&ticket);
                self.sync_loaded_config();
                let _ = reply.send(ended);
            }
            AsrCommand::Cancel => {
                self.cancel();
                self.sync_loaded_config();
            }
        }
    }

    fn drop_recognizer(&mut self) {
        self.recognizer = None;
        self.loaded = None;
    }

    fn sync_loaded_config(&mut self) {
        if self.loaded.is_some_and(|cfg| cfg != self.desired) && self.recognizer.is_some() {
            self.drop_recognizer();
            log::info!(
                "asr: model configuration changed ({}, {}), model unloaded",
                self.desired.model.display_name(),
                if self.desired.prefer_gpu {
                    "prefer GPU"
                } else {
                    "CPU"
                }
            );
        }
    }

    /// Loads the model when needed and starts an utterance in it.
    fn start_recognition(&mut self) -> Result<&mut Model> {
        let config = self.desired;
        if self.loaded != Some(config) {
            self.drop_recognizer();
        }
        let mut recognizer = match self.recognizer.take() {
            Some(recognizer) => recognizer,
            None => (self.load_model)(config)?,
        };
        if let Err(error) = recognizer.begin() {
            self.loaded = None;
            return Err(error.into());
        }
        self.loaded = Some(config);
        Ok(self.recognizer.insert(recognizer))
    }

    fn begin(&mut self) {
        match self.start_recognition() {
            Ok(_) => {
                if let Some(delivery) = &self.delivery {
                    delivery.begin();
                }
                self.utterance = Some(Utterance::Streaming {
                    text: String::new(),
                });
            }
            Err(error) => {
                log::error!("asr: {error:#}; the audio is kept for the end of the utterance");
                self.utterance = Some(Utterance::Recording { audio: Vec::new() });
            }
        }
    }

    fn listen(&mut self, samples: &[f32]) {
        match self.utterance.as_mut() {
            Some(Utterance::Streaming { text }) => {
                let Some(recognizer) = self.recognizer.as_mut() else {
                    return;
                };
                match recognizer.push_audio(samples) {
                    Ok(Some(transcript)) => {
                        text.push_str(transcript.newly_stable);
                        if let Some(delivery) = &self.delivery {
                            delivery.update(transcript.newly_stable, transcript.unstable);
                        }
                    }
                    Ok(None) => {}
                    Err(error) => {
                        log::error!("asr: recognition failed: {error}");
                        self.drop_recognizer();
                        self.cancel();
                    }
                }
            }
            Some(Utterance::Recording { audio }) => audio.extend_from_slice(samples),
            None => {}
        }
    }

    fn end(&mut self, ticket: &FinishTicket) -> Result<Ended> {
        match self.utterance.take() {
            Some(Utterance::Streaming { text }) => self.finish(text, ticket),
            Some(Utterance::Recording { audio }) => self.recognize_recording(&audio, ticket),
            None => Err(anyhow!("no utterance was being recognized")),
        }
    }

    /// The model did not load when the utterance started: loads it now and
    /// recognizes the whole recording.
    fn recognize_recording(&mut self, audio: &[f32], ticket: &FinishTicket) -> Result<Ended> {
        let recognizer = self.start_recognition()?;
        let (newly_stable, unstable) = match recognizer.push_audio(audio) {
            Ok(Some(transcript)) => (
                transcript.newly_stable.to_owned(),
                transcript.unstable.to_owned(),
            ),
            Ok(None) => (String::new(), String::new()),
            Err(error) => {
                self.drop_recognizer();
                return Err(error.into());
            }
        };
        if let Some(delivery) = &self.delivery {
            delivery.begin();
            delivery.update(&newly_stable, &unstable);
        }
        self.finish(newly_stable, ticket)
    }

    fn finish(&mut self, mut text: String, ticket: &FinishTicket) -> Result<Ended> {
        let recognizer = self
            .recognizer
            .as_mut()
            .ok_or_else(|| anyhow!("the speech model is not loaded"))?;
        let newly_stable = match recognizer.finish() {
            Ok(transcript) => transcript.newly_stable.to_owned(),
            Err(error) => {
                self.drop_recognizer();
                if let Some(delivery) = &self.delivery {
                    delivery.cancel();
                }
                return Err(error.into());
            }
        };
        if !ticket.start() {
            if let Some(delivery) = &self.delivery {
                delivery.cancel();
            }
            return Err(anyhow!(
                "the controller stopped waiting; the utterance is taken back"
            ));
        }
        text.push_str(&newly_stable);
        let outcome = match &self.delivery {
            Some(delivery) => delivery.finish(&newly_stable),
            None => Outcome::NoTextField { text: text.clone() },
        };
        Ok(Ended { text, outcome })
    }

    fn cancel(&mut self) {
        if let Some(Utterance::Streaming { .. }) = self.utterance.take()
            && let Some(delivery) = &self.delivery
        {
            delivery.cancel();
        }
    }
}
