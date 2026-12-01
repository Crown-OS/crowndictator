//! The recognizer as the recognition thread uses it.

use streaming_asr::{AsrError, StreamingRecognizer, Transcript};

pub trait SpeechModel {
    /// Forgets the last utterance.
    fn begin(&mut self) -> Result<(), AsrError>;
    /// Takes 16 kHz audio. Gives a transcript when the text changed.
    fn push_audio(&mut self, samples: &[f32]) -> Result<Option<Transcript<'_>>, AsrError>;
    /// Ends the utterance. All the text it gives is stable.
    fn finish(&mut self) -> Result<Transcript<'_>, AsrError>;
}

impl SpeechModel for StreamingRecognizer {
    fn begin(&mut self) -> Result<(), AsrError> {
        StreamingRecognizer::begin(self)
    }

    fn push_audio(&mut self, samples: &[f32]) -> Result<Option<Transcript<'_>>, AsrError> {
        StreamingRecognizer::push_audio(self, samples)
    }

    fn finish(&mut self) -> Result<Transcript<'_>, AsrError> {
        StreamingRecognizer::finish(self)
    }
}
