//! Speech to text while the user talks, on the device.
//!
//! A cache-aware streaming encoder processes each chunk of audio once. A beam
//! search over its RNN-T decoder gives two kinds of text: words that all beams
//! agree on, which are final, and the best beam's guess after them, which the
//! next chunk can rewrite.

mod beam_search;
mod cache_aware_encoder;
mod error;
mod log_mel;
mod model_config;
mod model_files;
mod onnx_session;
mod onnx_transducer;
mod parakeet_eou;
#[cfg(test)]
mod parity;
mod recognizer;
pub mod utils;
mod vocabulary;

pub use error::AsrError;
pub use model_files::ModelId;
pub use onnx_session::environment;
pub use recognizer::{StreamingRecognizer, Transcript};
pub use utils::decimator::Decimator;

/// The sample rate that [`StreamingRecognizer::push_audio`] takes.
pub const MODEL_SAMPLE_RATE: u32 = 16_000;
