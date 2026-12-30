use std::cell::RefCell;
use std::rc::Rc;

use streaming_asr::{AsrError, ModelId, Transcript};

use super::*;

/// What the fake model and the fake live text saw, in order.
type Log = Rc<RefCell<Vec<String>>>;

const DEFAULT_CONFIG: ModelConfig = ModelConfig {
    model: ModelId::NemotronSpeech06B,
    prefer_gpu: true,
};

const PARAKEET_CONFIG: ModelConfig = ModelConfig {
    model: ModelId::ParakeetRealtime120M,
    prefer_gpu: false,
};

fn model_tag(model: ModelId) -> &'static str {
    match model {
        ModelId::NemotronSpeech06B => "nemotron",
        ModelId::ParakeetRealtime120M => "parakeet",
    }
}

/// Settles "<model> " for each batch of audio and "end" at the finish.
struct ScriptedModel {
    model: ModelId,
    log: Log,
    word: &'static str,
}

impl SpeechModel for ScriptedModel {
    fn begin(&mut self) -> Result<(), AsrError> {
        self.log
            .borrow_mut()
            .push(format!("{} begin", model_tag(self.model)));
        Ok(())
    }

    fn push_audio(&mut self, samples: &[f32]) -> Result<Option<Transcript<'_>>, AsrError> {
        self.log
            .borrow_mut()
            .push(format!("{} audio {}", model_tag(self.model), samples.len()));
        self.word = match self.model {
            ModelId::NemotronSpeech06B => "word ",
            ModelId::ParakeetRealtime120M => "lite ",
        };
        Ok(Some(Transcript {
            newly_stable: self.word,
            unstable: "",
        }))
    }

    fn finish(&mut self) -> Result<Transcript<'_>, AsrError> {
        self.log
            .borrow_mut()
            .push(format!("{} finish", model_tag(self.model)));
        Ok(Transcript {
            newly_stable: "end",
            unstable: "",
        })
    }
}

struct RecordedLiveText {
    log: Log,
}

impl LiveText for RecordedLiveText {
    fn begin(&self) {
        self.log.borrow_mut().push("live begin".into());
    }

    fn update(&self, newly_stable: &str, _unstable: &str) {
        self.log
            .borrow_mut()
            .push(format!("live update {newly_stable:?}"));
    }

    fn finish(&self, newly_stable: &str) -> Outcome {
        self.log
            .borrow_mut()
            .push(format!("live finish {newly_stable:?}"));
        Outcome::Delivered
    }

    fn cancel(&self) {
        self.log.borrow_mut().push("live cancel".into());
    }
}

/// A worker whose model load fails `failed_loads` times first. The log also
/// says when and for which config the model loads.
fn worker(
    log: &Log,
    failed_loads: usize,
) -> Worker<ScriptedModel, RecordedLiveText, impl FnMut(ModelConfig) -> Result<ScriptedModel>> {
    let mut failures_left = failed_loads;
    let model_log = log.clone();
    let load = move |config: ModelConfig| {
        if failures_left > 0 {
            failures_left -= 1;
            model_log
                .borrow_mut()
                .push(format!("load {} failed", model_tag(config.model)));
            return Err(anyhow!("the model download failed"));
        }
        model_log
            .borrow_mut()
            .push(format!("load {}", model_tag(config.model)));
        Ok(ScriptedModel {
            model: config.model,
            log: model_log.clone(),
            word: "",
        })
    };
    Worker::new(
        DEFAULT_CONFIG,
        load,
        Some(RecordedLiveText { log: log.clone() }),
    )
}

fn end(
    worker: &mut Worker<
        ScriptedModel,
        RecordedLiveText,
        impl FnMut(ModelConfig) -> Result<ScriptedModel>,
    >,
) -> Result<Ended> {
    end_with(worker, &FinishTicket::default())
}

fn end_with(
    worker: &mut Worker<
        ScriptedModel,
        RecordedLiveText,
        impl FnMut(ModelConfig) -> Result<ScriptedModel>,
    >,
    ticket: &FinishTicket,
) -> Result<Ended> {
    let (reply, ended) = mpsc::channel();
    worker.handle(AsrCommand::End {
        reply,
        ticket: ticket.clone(),
    });
    ended.recv()?
}

#[test]
fn an_end_that_nobody_waits_for_delivers_nothing() {
    let log = Log::default();
    let mut worker = worker(&log, 0);
    worker.handle(AsrCommand::Begin);
    worker.handle(AsrCommand::Audio(vec![0.0; 4]));
    let ticket = FinishTicket::default();
    let _ = ticket.abandon();
    assert!(end_with(&mut worker, &ticket).is_err());
    let log = log.borrow();
    assert!(
        !log.iter().any(|entry| entry.starts_with("live finish")),
        "{log:?}"
    );
    assert_eq!(log.last().map(String::as_str), Some("live cancel"));
}

#[test]
fn a_model_change_while_the_user_speaks_waits_for_the_end() -> Result<()> {
    let log = Log::default();
    let mut worker = worker(&log, 0);
    worker.handle(AsrCommand::Begin);
    worker.handle(AsrCommand::Audio(vec![0.0; 4]));
    worker.handle(AsrCommand::Configure(PARAKEET_CONFIG));
    worker.handle(AsrCommand::Audio(vec![0.0; 4]));
    let ended = end(&mut worker)?;
    assert_eq!(ended.text, "word word end");
    assert!(
        worker.recognizer.is_none(),
        "the previous model is unloaded at the end"
    );

    log.borrow_mut().clear();
    worker.handle(AsrCommand::Begin);
    assert_eq!(
        log.borrow().first().map(String::as_str),
        Some("load parakeet")
    );
    let second = end(&mut worker)?;
    assert_eq!(second.text, "end");
    Ok(())
}

#[test]
fn reverting_a_mid_utterance_config_change_keeps_loaded_model() -> Result<()> {
    let log = Log::default();
    let mut worker = worker(&log, 0);
    worker.handle(AsrCommand::Begin);
    worker.handle(AsrCommand::Configure(PARAKEET_CONFIG));
    worker.handle(AsrCommand::Configure(DEFAULT_CONFIG));
    let ended = end(&mut worker)?;
    assert_eq!(ended.text, "end");
    assert!(worker.recognizer.is_some());
    Ok(())
}

#[test]
fn a_config_change_without_an_utterance_unloads_at_once() -> Result<()> {
    let log = Log::default();
    let mut worker = worker(&log, 0);
    worker.handle(AsrCommand::Begin);
    worker.handle(AsrCommand::Cancel);
    assert!(worker.recognizer.is_some());
    worker.handle(AsrCommand::Configure(PARAKEET_CONFIG));
    assert!(worker.recognizer.is_none());

    worker.handle(AsrCommand::Begin);
    worker.handle(AsrCommand::Audio(vec![0.0; 4]));
    let ended = end(&mut worker)?;
    assert_eq!(ended.text, "lite end");
    Ok(())
}

#[test]
fn live_text_starts_only_when_recognition_starts() {
    let log = Log::default();
    let mut worker = worker(&log, 1);
    worker.handle(AsrCommand::Begin);
    assert!(
        !log.borrow().iter().any(|entry| entry == "live begin"),
        "{:?}",
        log.borrow()
    );
}

#[test]
fn a_failed_first_load_keeps_the_recording_for_the_end() -> Result<()> {
    let log = Log::default();
    let mut worker = worker(&log, 1);
    worker.handle(AsrCommand::Begin);
    worker.handle(AsrCommand::Audio(vec![0.0; 3]));
    worker.handle(AsrCommand::Audio(vec![0.0; 5]));
    let ended = end(&mut worker)?;
    assert_eq!(ended.text, "word end");
    assert_eq!(
        *log.borrow(),
        [
            "load nemotron failed",
            "load nemotron",
            "nemotron begin",
            "nemotron audio 8",
            "live begin",
            "live update \"word \"",
            "nemotron finish",
            "live finish \"end\"",
        ]
    );
    Ok(())
}

#[test]
fn a_model_change_during_buffered_recording_uses_new_model_for_all_audio() -> Result<()> {
    let log = Log::default();
    let mut worker = worker(&log, 1);
    worker.handle(AsrCommand::Begin);
    worker.handle(AsrCommand::Audio(vec![0.0; 3]));
    worker.handle(AsrCommand::Configure(PARAKEET_CONFIG));
    worker.handle(AsrCommand::Audio(vec![0.0; 5]));
    let ended = end(&mut worker)?;
    assert_eq!(ended.text, "lite end");
    assert_eq!(
        *log.borrow(),
        [
            "load nemotron failed",
            "load parakeet",
            "parakeet begin",
            "parakeet audio 8",
            "live begin",
            "live update \"lite \"",
            "parakeet finish",
            "live finish \"end\"",
        ]
    );
    Ok(())
}

#[test]
fn failed_model_load_reports_error_and_recovers_on_next_utterance() -> Result<()> {
    let log = Log::default();
    let mut worker = Worker::new(
        PARAKEET_CONFIG,
        |config: ModelConfig| match config.model {
            ModelId::ParakeetRealtime120M => Err(anyhow!("missing parakeet model files")),
            ModelId::NemotronSpeech06B => {
                log.borrow_mut().push("load nemotron".into());
                Ok(ScriptedModel {
                    model: config.model,
                    log: log.clone(),
                    word: "",
                })
            }
        },
        Some(RecordedLiveText { log: log.clone() }),
    );

    worker.handle(AsrCommand::Begin);
    worker.handle(AsrCommand::Audio(vec![0.0; 4]));
    assert!(end(&mut worker).is_err());

    worker.handle(AsrCommand::Configure(DEFAULT_CONFIG));
    worker.handle(AsrCommand::Begin);
    worker.handle(AsrCommand::Audio(vec![0.0; 6]));
    let recovered = end(&mut worker)?;
    assert_eq!(recovered.text, "word end");
    Ok(())
}

#[test]
fn a_cancel_while_recording_takes_back_nothing() {
    let log = Log::default();
    let mut worker = worker(&log, 1);
    worker.handle(AsrCommand::Begin);
    worker.handle(AsrCommand::Cancel);
    assert!(!log.borrow().iter().any(|entry| entry == "live cancel"));
    assert!(worker.utterance.is_none());
}
