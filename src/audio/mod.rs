//! Microphone capture through the CrownUI audio crate (PipeWire, enhanced by
//! crown-voiced when it runs), and resampling of WAV files to 16 kHz mono.

mod envelope;
mod recording;
mod resample;
mod source_choice;

pub use recording::{Recording, start, watch_sources};
pub use resample::resample_to_16k;
