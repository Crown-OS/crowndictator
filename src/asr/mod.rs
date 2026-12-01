//! The recognition thread: 16 kHz audio in while the chord is held, live text
//! out to the focused field through [`Delivery`].
//!
//! The thread owns the model. It loads it when an utterance starts and drops it
//! (freeing VRAM and RAM) after an idle timeout or when the backend
//! preference changes.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender};
use std::time::Duration;

use anyhow::{Context, Result, anyhow};
use streaming_asr::StreamingRecognizer;
use text_delivery::{Delivery, Outcome};

pub enum AsrCommand {
    /// Drop the model, so that the next command loads it for the backend the
    /// user chose.
    Unload,
    /// A new utterance starts.
    Begin,
    /// More 16 kHz audio of the utterance.
    Audio(Vec<f32>),
    /// The chord came up: settle the text and report where it went.
    End { reply: Sender<Result<Ended>> },
    /// The press was too short to be speech: take back what was shown.
    Cancel,
}

pub struct Ended {
    pub text: String,
    pub outcome: Outcome,
}

pub fn spawn(prefer_gpu: Arc<AtomicBool>, idle_ttl: Duration) -> Sender<AsrCommand> {
    let (commands, receiver) = mpsc::channel();
    let spawned = std::thread::Builder::new()
        .name("asr".into())
        .spawn(move || Worker::new(prefer_gpu).run(&receiver, idle_ttl));
    if let Err(error) = spawned {
        log::error!("asr: cannot start the recognition thread: {error}");
    }
    commands
}

struct Worker {
    prefer_gpu: Arc<AtomicBool>,
    recognizer: Option<StreamingRecognizer>,
    delivery: Option<Delivery>,
    utterance: Option<String>,
}

impl Worker {
    fn new(prefer_gpu: Arc<AtomicBool>) -> Self {
        let delivery = Delivery::connect()
            .inspect_err(|error| {
                log::warn!("asr: no live text ({error}); text is typed when the chord comes up")
            })
            .ok();
        Self {
            prefer_gpu,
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
                Ok(AsrCommand::Unload) => {
                    if self.recognizer.take().is_some() {
                        log::info!("asr: backend changed, model unloaded");
                    }
                }
                Ok(AsrCommand::Begin) => self.begin(),
                Ok(AsrCommand::Audio(samples)) => self.listen(&samples),
                Ok(AsrCommand::End { reply }) => {
                    let _ = reply.send(self.end());
                }
                Ok(AsrCommand::Cancel) => self.cancel(),
                Err(RecvTimeoutError::Timeout) => {
                    if self.recognizer.take().is_some() {
                        log::info!("asr: idle for {idle_ttl:?}, model unloaded");
                    }
                }
                Err(RecvTimeoutError::Disconnected) => return,
            }
        }
    }

    fn recognizer(&mut self) -> Result<&mut StreamingRecognizer> {
        if self.recognizer.is_none() {
            let recognizer = StreamingRecognizer::load(self.prefer_gpu.load(Ordering::Relaxed))
                .context("load the speech model")?;
            self.recognizer = Some(recognizer);
        }
        self.recognizer
            .as_mut()
            .ok_or_else(|| anyhow!("the speech model is not loaded"))
    }

    fn begin(&mut self) {
        if let Some(delivery) = &self.delivery {
            delivery.begin();
        }
        match self
            .recognizer()
            .and_then(|recognizer| Ok(recognizer.begin()?))
        {
            Ok(()) => self.utterance = Some(String::new()),
            Err(error) => {
                log::error!("asr: {error:#}");
                self.utterance = None;
            }
        }
    }

    fn listen(&mut self, samples: &[f32]) {
        let (Some(text), Some(recognizer)) = (self.utterance.as_mut(), self.recognizer.as_mut())
        else {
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
                self.recognizer = None;
                self.cancel();
            }
        }
    }

    fn end(&mut self) -> Result<Ended> {
        let mut text = self
            .utterance
            .take()
            .ok_or_else(|| anyhow!("no utterance was being recognized"))?;
        let recognizer = self
            .recognizer
            .as_mut()
            .ok_or_else(|| anyhow!("the speech model is not loaded"))?;
        let newly_stable = match recognizer.finish() {
            Ok(transcript) => transcript.newly_stable.to_owned(),
            Err(error) => {
                self.recognizer = None;
                if let Some(delivery) = &self.delivery {
                    delivery.cancel();
                }
                return Err(error.into());
            }
        };
        text.push_str(&newly_stable);
        let outcome = match &self.delivery {
            Some(delivery) => delivery.finish(&newly_stable),
            None => Outcome::NoTextField { text: text.clone() },
        };
        Ok(Ended { text, outcome })
    }

    fn cancel(&mut self) {
        self.utterance = None;
        if let Some(delivery) = &self.delivery {
            delivery.cancel();
        }
    }
}
