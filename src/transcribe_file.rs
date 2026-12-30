//! `--transcribe`: streams a WAV file through the recognizer at the chunk
//! size of live audio and prints every update with how long it took.

use std::path::Path;
use std::time::Instant;

use anyhow::Result;
use streaming_asr::{MODEL_SAMPLE_RATE, ModelId, StreamingRecognizer};

use crate::wav;

/// 160 ms, one encoder chunk.
const CHUNK_SAMPLES: usize = MODEL_SAMPLE_RATE as usize * 16 / 100;

pub fn transcribe(path: &Path, model: ModelId, prefer_gpu: bool) -> Result<()> {
    let samples = wav::read_wav_16k(path)?;
    let seconds = samples.len() as f32 / MODEL_SAMPLE_RATE as f32;
    log::info!("loaded {seconds:.1}s of audio");
    let mut recognizer = StreamingRecognizer::load_model(model, prefer_gpu)?;
    log::info!(
        "model: {} ({})",
        model.display_name(),
        if recognizer.uses_gpu() { "CUDA" } else { "CPU" }
    );

    let mut stable = String::new();
    let mut slowest_ms = 0.0f32;
    let started = Instant::now();
    for (index, chunk) in samples.chunks(CHUNK_SAMPLES).enumerate() {
        let chunk_started = Instant::now();
        let update = recognizer.push_audio(chunk)?;
        let chunk_ms = chunk_started.elapsed().as_secs_f32() * 1_000.0;
        slowest_ms = slowest_ms.max(chunk_ms);
        if let Some(transcript) = update {
            stable.push_str(transcript.newly_stable);
            let audio_at = (index * CHUNK_SAMPLES + chunk.len()) as f32 / MODEL_SAMPLE_RATE as f32;
            println!(
                "[{audio_at:6.2}s {chunk_ms:5.1} ms] {stable}\u{1b}[4m{}\u{1b}[0m",
                transcript.unstable
            );
        }
    }
    stable.push_str(recognizer.finish()?.newly_stable);
    let real_time_factor = started.elapsed().as_secs_f32() / seconds;
    log::info!("real-time factor {real_time_factor:.3}, slowest chunk {slowest_ms:.1} ms");
    println!("{stable}");
    Ok(())
}
