use std::cell::RefCell;
use std::rc::Rc;

use streaming_asr::{AsrError, Transcript};

use super::*;

/// What the fake model and the fake live text saw, in order.
type Log = Rc<RefCell<Vec<String>>>;

/// Settles "word " for each batch of audio and "end" at the finish.
struct ScriptedModel {
    log: Log,
}

impl SpeechModel for ScriptedModel {
    fn begin(&mut self) -> Result<(), AsrError> {
        self.log.borrow_mut().push("model begin".into());
        Ok(())
    }

    fn push_audio(&mut self, samples: &[f32]) -> Result<Option<Transcript<'_>>, AsrError> {
        self.log
            .borrow_mut()
            .push(format!("model audio {}", samples.len()));
        Ok(Some(Transcript {
            newly_stable: "word ",
            unstable: "",
        }))
    }

    fn finish(&mut self) -> Result<Transcript<'_>, AsrError> {
        self.log.borrow_mut().push("model finish".into());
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
/// says when the model loads.
fn worker(
    log: &Log,
    failed_loads: usize,
) -> Worker<ScriptedModel, RecordedLiveText, impl FnMut() -> Result<ScriptedModel>> {
    let mut failures_left = failed_loads;
    let model_log = log.clone();
    let load = move || {
        if failures_left > 0 {
            failures_left -= 1;
            model_log.borrow_mut().push("load failed".into());
            return Err(anyhow!("the model download failed"));
        }
        model_log.borrow_mut().push("load".into());
        Ok(ScriptedModel {
            log: model_log.clone(),
        })
    };
    Worker::new(load, Some(RecordedLiveText { log: log.clone() }))
}

fn end(
    worker: &mut Worker<ScriptedModel, RecordedLiveText, impl FnMut() -> Result<ScriptedModel>>,
) -> Result<Ended> {
    end_with(worker, &FinishTicket::default())
}

fn end_with(
    worker: &mut Worker<ScriptedModel, RecordedLiveText, impl FnMut() -> Result<ScriptedModel>>,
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
fn a_backend_change_while_the_user_speaks_waits_for_the_end() -> Result<()> {
    let log = Log::default();
    let mut worker = worker(&log, 0);
    worker.handle(AsrCommand::Begin);
    worker.handle(AsrCommand::Audio(vec![0.0; 4]));
    worker.handle(AsrCommand::Unload);
    worker.handle(AsrCommand::Audio(vec![0.0; 4]));
    let ended = end(&mut worker)?;
    assert_eq!(ended.text, "word word end");
    assert!(
        worker.recognizer.is_none(),
        "the model is unloaded at the end"
    );

    log.borrow_mut().clear();
    worker.handle(AsrCommand::Begin);
    assert_eq!(log.borrow().first().map(String::as_str), Some("load"));
    Ok(())
}

#[test]
fn a_backend_change_without_an_utterance_unloads_at_once() {
    let log = Log::default();
    let mut worker = worker(&log, 0);
    worker.handle(AsrCommand::Begin);
    worker.handle(AsrCommand::Cancel);
    worker.handle(AsrCommand::Unload);
    assert!(worker.recognizer.is_none());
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
            "load failed",
            "load",
            "model begin",
            "model audio 8",
            "live begin",
            "live update \"word \"",
            "model finish",
            "live finish \"end\"",
        ]
    );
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
