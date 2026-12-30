//! Audio in, text out: words that are settled, and the guess after them that
//! the next audio can still change.

use crate::beam_search::BeamSearch;
use crate::cache_aware_encoder::CacheAwareEncoder;
use crate::error::AsrError;
use crate::log_mel::StreamingLogMel;
use crate::model_config::ModelConfig;
use crate::model_files::{ModelFiles, ModelId, Precision};
use crate::onnx_session::{Device, cuda_usable};
use crate::onnx_transducer::OnnxTransducer;
use crate::parakeet_eou::ParakeetEou;
use crate::utils::device_fallback::load_with_cpu_fallback;
use crate::vocabulary::Vocabulary;

const BEAM: usize = 4;
const CPU_ENCODER_THREADS: usize = 4;

/// What changed since the last transcript. `newly_stable` follows the stable
/// text already given and never changes again. `unstable` replaces the
/// previous `unstable` completely.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Transcript<'a> {
    pub newly_stable: &'a str,
    pub unstable: &'a str,
}

enum Backend {
    Nemotron(Box<NemotronRecognizer>),
    ParakeetEou(Box<ParakeetEou>),
}

pub struct StreamingRecognizer {
    model: ModelId,
    backend: Backend,
}

impl StreamingRecognizer {
    /// Loads the default speech model on the GPU when `prefer_gpu` is set and
    /// CUDA starts, else on the CPU.
    pub fn load(prefer_gpu: bool) -> Result<Self, AsrError> {
        Self::load_model(ModelId::default(), prefer_gpu)
    }

    /// Loads the selected speech `model` on the GPU when `prefer_gpu` is set
    /// and CUDA starts, else on the CPU. A GPU that fails while loading or
    /// warming up falls back to the CPU.
    pub fn load_model(model: ModelId, prefer_gpu: bool) -> Result<Self, AsrError> {
        let backend = match model {
            ModelId::NemotronSpeech06B => Backend::Nemotron(Box::new(
                NemotronRecognizer::load_files(prefer_gpu, &ModelFiles::locate()?)?,
            )),
            ModelId::ParakeetRealtime120M => {
                Backend::ParakeetEou(Box::new(ParakeetEou::load(prefer_gpu)?))
            }
        };
        Ok(Self { model, backend })
    }

    /// Loads only the configured directory or local Crowndictator cache for
    /// the default model. A missing export fails before any model hub client is created.
    pub fn load_local(prefer_gpu: bool) -> Result<Self, AsrError> {
        Self::load_local_model(ModelId::default(), prefer_gpu)
    }

    /// Loads `model` strictly from a local directory or Crowndictator model
    /// cache, without creating a Hugging Face Hub client.
    pub fn load_local_model(model: ModelId, prefer_gpu: bool) -> Result<Self, AsrError> {
        let backend = match model {
            ModelId::NemotronSpeech06B => Backend::Nemotron(Box::new(
                NemotronRecognizer::load_files(prefer_gpu, &ModelFiles::local()?)?,
            )),
            ModelId::ParakeetRealtime120M => {
                Backend::ParakeetEou(Box::new(ParakeetEou::load_local(prefer_gpu)?))
            }
        };
        Ok(Self { model, backend })
    }

    #[must_use]
    pub fn model(&self) -> ModelId {
        self.model
    }

    #[must_use]
    pub fn uses_gpu(&self) -> bool {
        match &self.backend {
            Backend::Nemotron(recognizer) => recognizer.uses_gpu(),
            Backend::ParakeetEou(recognizer) => recognizer.uses_gpu(),
        }
    }

    /// Forgets the last utterance.
    pub fn begin(&mut self) -> Result<(), AsrError> {
        match &mut self.backend {
            Backend::Nemotron(recognizer) => recognizer.begin(),
            Backend::ParakeetEou(recognizer) => recognizer.begin(),
        }
    }

    /// Takes 16 kHz audio. Returns a transcript when the text changed.
    pub fn push_audio(&mut self, samples: &[f32]) -> Result<Option<Transcript<'_>>, AsrError> {
        match &mut self.backend {
            Backend::Nemotron(recognizer) => recognizer.push_audio(samples),
            Backend::ParakeetEou(recognizer) => recognizer.push_audio(samples),
        }
    }

    /// Ends the utterance. All the text it gives is stable.
    pub fn finish(&mut self) -> Result<Transcript<'_>, AsrError> {
        match &mut self.backend {
            Backend::Nemotron(recognizer) => recognizer.finish(),
            Backend::ParakeetEou(recognizer) => recognizer.finish(),
        }
    }
}

struct NemotronRecognizer {
    config: ModelConfig,
    log_mel: StreamingLogMel,
    encoder: CacheAwareEncoder,
    transducer: OnnxTransducer,
    search: BeamSearch,
    vocabulary: Vocabulary,
    features: Vec<f32>,
    encoded: Vec<f32>,
    chunks_encoded: usize,
    settled: Vec<u32>,
    newly_stable: String,
    unstable: String,
    previous_unstable: String,
    has_text: bool,
    uses_gpu: bool,
}

impl NemotronRecognizer {
    fn load_files(prefer_gpu: bool, files: &ModelFiles) -> Result<Self, AsrError> {
        let started = std::time::Instant::now();
        let cuda_starts = prefer_gpu && cuda_usable(&files.decoder);
        let recognizer =
            load_with_cpu_fallback(cuda_starts, |device| Self::load_on(files, device))?;
        log::info!(
            "asr: model ready on the {} in {:.1}s",
            if recognizer.uses_gpu { "GPU" } else { "CPU" },
            started.elapsed().as_secs_f32()
        );
        Ok(recognizer)
    }

    /// Loads the encoder for `device` and warms it up.
    fn load_on(files: &ModelFiles, device: Device) -> Result<Self, AsrError> {
        let precision = match device {
            Device::Cuda => Precision::Float16,
            Device::Cpu => Precision::Int8,
        };
        let config = files.config.clone();
        let encoder = CacheAwareEncoder::load(
            &files.encoder(precision)?,
            &config.encoder,
            config.n_mels,
            device,
            CPU_ENCODER_THREADS,
        )?;
        let vocabulary = Vocabulary::load(&files.vocabulary)?;
        if vocabulary.len() != config.vocab_size {
            return Err(AsrError::Model(format!(
                "vocab.txt has {} pieces, config.json says {}",
                vocabulary.len(),
                config.vocab_size
            )));
        }
        let mut recognizer = Self {
            log_mel: StreamingLogMel::new(&config),
            encoder,
            transducer: OnnxTransducer::load(&files.decoder, &files.joint, &config)?,
            search: BeamSearch::new(BEAM, config.max_symbols_per_step),
            vocabulary,
            features: Vec::new(),
            encoded: Vec::new(),
            chunks_encoded: 0,
            settled: Vec::new(),
            newly_stable: String::new(),
            unstable: String::new(),
            previous_unstable: String::new(),
            has_text: false,
            uses_gpu: device == Device::Cuda,
            config,
        };
        recognizer.warm_up()?;
        Ok(recognizer)
    }

    /// Runs both chunk shapes once on silence, so that the first utterance
    /// does not pay for kernel selection on the GPU.
    fn warm_up(&mut self) -> Result<(), AsrError> {
        self.begin()?;
        let mel_frames = self.config.first_chunk_mel_frames + self.config.chunk_mel_frames;
        let silence = vec![0.0; mel_frames * self.config.hop_length + self.config.n_fft];
        self.push_audio(&silence)?;
        self.begin()
    }

    #[must_use]
    fn uses_gpu(&self) -> bool {
        self.uses_gpu
    }

    fn begin(&mut self) -> Result<(), AsrError> {
        self.log_mel.reset();
        self.encoder.reset();
        self.search.reset(&mut self.transducer)?;
        self.features.clear();
        self.chunks_encoded = 0;
        self.newly_stable.clear();
        self.unstable.clear();
        self.previous_unstable.clear();
        self.has_text = false;
        Ok(())
    }

    fn push_audio(&mut self, samples: &[f32]) -> Result<Option<Transcript<'_>>, AsrError> {
        self.log_mel.push(samples, &mut self.features);
        if !self.encode_ready_chunks()? {
            return Ok(None);
        }
        self.collect_text();
        let changed = !self.newly_stable.is_empty() || self.unstable != self.previous_unstable;
        Ok(changed.then(|| self.transcript()))
    }

    fn finish(&mut self) -> Result<Transcript<'_>, AsrError> {
        self.log_mel.finish(&mut self.features);
        let chunk = self.chunk_mel_frames() * self.config.n_mels;
        let partial = self.features.len() % chunk;
        if partial != 0 {
            self.features
                .resize(self.features.len() + chunk - partial, 0.0);
        }
        self.encode_ready_chunks()?;
        self.search.settle_all(&mut self.settled);
        self.collect_text();
        Ok(self.transcript())
    }

    fn transcript(&self) -> Transcript<'_> {
        Transcript {
            newly_stable: &self.newly_stable,
            unstable: &self.unstable,
        }
    }

    fn chunk_mel_frames(&self) -> usize {
        if self.chunks_encoded == 0 {
            self.config.first_chunk_mel_frames
        } else {
            self.config.chunk_mel_frames
        }
    }

    fn encode_ready_chunks(&mut self) -> Result<bool, AsrError> {
        let mut encoded_any = false;
        loop {
            let needed = self.chunk_mel_frames() * self.config.n_mels;
            if self.features.len() < needed {
                return Ok(encoded_any);
            }
            self.encoded.clear();
            let width = self
                .encoder
                .encode(&self.features[..needed], &mut self.encoded)?;
            self.features.drain(..needed);
            self.chunks_encoded += 1;
            for frame in self.encoded.chunks_exact(width) {
                self.search.advance(&mut self.transducer, frame)?;
            }
            encoded_any = true;
        }
    }

    fn collect_text(&mut self) {
        let vocabulary = &self.vocabulary;
        self.search
            .settle(|token| vocabulary.starts_word(token), &mut self.settled);

        self.newly_stable.clear();
        vocabulary.append_text(&self.settled, &mut self.newly_stable);
        self.settled.clear();
        if !self.has_text {
            trim_start_in_place(&mut self.newly_stable);
        }
        self.has_text |= !self.newly_stable.is_empty();

        std::mem::swap(&mut self.unstable, &mut self.previous_unstable);
        self.unstable.clear();
        vocabulary.append_text(self.search.best_tokens(), &mut self.unstable);
        if !self.has_text {
            trim_start_in_place(&mut self.unstable);
        }
    }
}

fn trim_start_in_place(text: &mut String) {
    let leading = text.len() - text.trim_start().len();
    text.drain(..leading);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parity::Fixture;

    const CHUNK_SAMPLES: usize = 2_560;
    const MAXIMUM_WORD_ERROR_RATE: f32 = 0.08;

    fn word_error_rate(hypothesis: &str, reference: &str) -> f32 {
        let normalize = |text: &str| -> Vec<String> {
            text.split_whitespace()
                .map(|word| {
                    word.trim_matches(|c: char| !c.is_alphanumeric())
                        .to_lowercase()
                })
                .filter(|word| !word.is_empty())
                .collect()
        };
        let (hypothesis, reference) = (normalize(hypothesis), normalize(reference));
        let mut previous: Vec<usize> = (0..=hypothesis.len()).collect();
        for (row, reference_word) in reference.iter().enumerate() {
            let mut current = vec![row + 1; hypothesis.len() + 1];
            for (column, hypothesis_word) in hypothesis.iter().enumerate() {
                let substitution =
                    previous[column] + usize::from(reference_word != hypothesis_word);
                current[column + 1] = substitution
                    .min(previous[column + 1] + 1)
                    .min(current[column] + 1);
            }
            previous = current;
        }
        previous[hypothesis.len()] as f32 / reference.len().max(1) as f32
    }

    #[test]
    fn word_error_rate_counts_edits() {
        assert_eq!(word_error_rate("the cat sat", "the cat sat"), 0.0);
        assert!((word_error_rate("the bat sat down", "the cat sat") - 2.0 / 3.0).abs() < 1e-6);
    }

    fn stream_the_reference_clip(prefer_gpu: bool) -> Result<(), AsrError> {
        let Some(fixture) = Fixture::load() else {
            eprintln!("no exported model, skipped");
            return Ok(());
        };
        let mut recognizer = StreamingRecognizer::load(prefer_gpu)?;
        assert_eq!(recognizer.uses_gpu(), prefer_gpu, "CUDA did not start");
        let mut stable = String::new();
        let mut updates = 0;
        let mut slowest = std::time::Duration::ZERO;
        let started = std::time::Instant::now();
        for chunk in fixture.audio.chunks(CHUNK_SAMPLES) {
            let chunk_started = std::time::Instant::now();
            let update = recognizer.push_audio(chunk)?;
            slowest = slowest.max(chunk_started.elapsed());
            if let Some(transcript) = update {
                stable.push_str(transcript.newly_stable);
                updates += 1;
            }
        }
        stable.push_str(recognizer.finish()?.newly_stable);
        let seconds = fixture.audio.len() as f32 / 16_000.0;
        let real_time_factor = started.elapsed().as_secs_f32() / seconds;
        let error_rate = word_error_rate(&stable, &fixture.reference);
        eprintln!(
            "{updates} updates, real-time factor {real_time_factor:.3}, slowest chunk {:.1} ms, WER {error_rate:.3}\n{stable}",
            slowest.as_secs_f32() * 1_000.0
        );
        assert!(
            error_rate <= MAXIMUM_WORD_ERROR_RATE,
            "WER {error_rate} against {:?}",
            fixture.reference
        );
        assert!(real_time_factor < 1.0);
        Ok(())
    }

    #[test]
    fn streams_the_reference_clip() -> Result<(), AsrError> {
        stream_the_reference_clip(false)
    }

    #[test]
    #[ignore = "needs an NVIDIA GPU with CUDA 12 and cuDNN 9"]
    fn streams_the_reference_clip_on_the_gpu() -> Result<(), AsrError> {
        let files = ModelFiles::locate()?;
        crate::onnx_session::open_session(&files.decoder, Device::Cuda, 1)?;
        stream_the_reference_clip(true)
    }
}
