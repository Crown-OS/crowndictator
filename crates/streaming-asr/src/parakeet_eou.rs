//! Streaming adapter for `nvidia/parakeet_realtime_eou_120m-v1` ONNX exports
//! whose self-contained graph runs log-mel extraction, cache-aware FastConformer
//! encoding, and greedy RNN-T decoding with end-of-utterance resets.

use std::borrow::Cow;

use ort::inputs;
use ort::session::{Session, SessionInputValue};
use ort::value::{DynValue, Tensor, TensorRef};

use crate::error::AsrError;
use crate::model_files::{ParakeetFiles, Precision};
use crate::onnx_session::{Device, cuda_provider_usable, open_session};
use crate::recognizer::Transcript;
use crate::utils::device_fallback::load_with_cpu_fallback;
use crate::vocabulary::Vocabulary;

const CHUNK_SAMPLES: usize = 2_560;
const AUDIO_CACHE_LEN: usize = 160;
const MEL_BINS: usize = 128;
const MEL_CACHE_FRAMES: usize = 9;
const CACHE_LAYERS: usize = 17;
const CACHE_TIME_DIM: usize = 70;
const CACHE_HIDDEN_DIM: usize = 512;
const CACHE_CONV_KERNEL: usize = 8;
const PRED_HIDDEN_DIM: usize = 640;

const BLANK_TOKEN_ID: i64 = 1026;
const EOU_TOKEN_ID: i64 = 1024;
const EOB_TOKEN_ID: i64 = 1025;
/// Trailing zero-audio chunks flushed at finish so lookahead and EOU settle.
const TAIL_CHUNKS: usize = 4;
const CPU_THREADS: usize = 4;

const STATE_INPUT_OUTPUT_NAMES: [(&str, &str); 8] = [
    ("audio_cache", "audio_cache_out"),
    ("mel_cache", "mel_cache_out"),
    ("cache_last_channel", "cache_last_channel_out"),
    ("cache_last_time", "cache_last_time_out"),
    ("cache_last_channel_len", "cache_last_channel_len_out"),
    ("pred_h", "pred_h_out"),
    ("pred_c", "pred_c_out"),
    ("last_token", "last_token_out"),
];

pub struct ParakeetEou {
    session: Session,
    vocabulary: Vocabulary,
    initial_states: Vec<DynValue>,
    states: Option<Vec<DynValue>>,
    sample_buffer: Vec<f32>,
    stream: TokenStream,
    uses_gpu: bool,
}

impl ParakeetEou {
    pub fn load(prefer_gpu: bool) -> Result<Self, AsrError> {
        Self::load_files(prefer_gpu, &ParakeetFiles::locate()?)
    }

    pub fn load_local(prefer_gpu: bool) -> Result<Self, AsrError> {
        Self::load_files(prefer_gpu, &ParakeetFiles::local()?)
    }

    fn load_files(prefer_gpu: bool, files: &ParakeetFiles) -> Result<Self, AsrError> {
        let started = std::time::Instant::now();
        let cuda_starts =
            prefer_gpu && files.has_precision(Precision::Float16) && cuda_provider_usable();
        let recognizer =
            load_with_cpu_fallback(cuda_starts, |device| Self::load_on(files, device))?;
        log::info!(
            "asr: Parakeet ready on the {} in {:.1}s",
            if recognizer.uses_gpu { "GPU" } else { "CPU" },
            started.elapsed().as_secs_f32()
        );
        Ok(recognizer)
    }

    fn load_on(files: &ParakeetFiles, device: Device) -> Result<Self, AsrError> {
        let precision = match device {
            Device::Cuda => Precision::Float16,
            Device::Cpu => Precision::Int8,
        };
        let model_path = files.model(precision)?;
        let vocabulary = Vocabulary::load_lines(&files.vocabulary)?;
        let session = open_session(&model_path, device, CPU_THREADS)?;
        let initial_states = build_initial_states()?;
        let mut recognizer = Self {
            session,
            vocabulary,
            initial_states,
            states: None,
            sample_buffer: Vec::with_capacity(CHUNK_SAMPLES * 2),
            stream: TokenStream::default(),
            uses_gpu: device == Device::Cuda,
        };
        recognizer.warm_up()?;
        Ok(recognizer)
    }

    fn warm_up(&mut self) -> Result<(), AsrError> {
        self.begin()?;
        let silence = vec![0.0f32; CHUNK_SAMPLES * 2];
        self.push_audio(&silence)?;
        self.begin()
    }

    #[must_use]
    pub fn uses_gpu(&self) -> bool {
        self.uses_gpu
    }

    pub fn begin(&mut self) -> Result<(), AsrError> {
        self.states = None;
        self.sample_buffer.clear();
        self.stream.reset();
        Ok(())
    }

    pub fn push_audio(&mut self, samples: &[f32]) -> Result<Option<Transcript<'_>>, AsrError> {
        self.sample_buffer.extend_from_slice(samples);
        let mut encoded_any = false;
        while self.sample_buffer.len() >= CHUNK_SAMPLES {
            let chunk: Vec<f32> = self.sample_buffer.drain(..CHUNK_SAMPLES).collect();
            self.encode_chunk(&chunk)?;
            encoded_any = true;
        }
        if !encoded_any {
            return Ok(None);
        }
        let changed = self.stream.flush_words(&self.vocabulary, false);
        Ok(changed.then(|| self.transcript()))
    }

    pub fn finish(&mut self) -> Result<Transcript<'_>, AsrError> {
        if !self.sample_buffer.is_empty() {
            let mut last = std::mem::take(&mut self.sample_buffer);
            last.resize(CHUNK_SAMPLES, 0.0);
            self.encode_chunk(&last)?;
        }
        let silence = [0.0f32; CHUNK_SAMPLES];
        for _ in 0..TAIL_CHUNKS {
            self.encode_chunk(&silence)?;
        }
        self.stream.flush_words(&self.vocabulary, true);
        Ok(self.transcript())
    }

    fn encode_chunk(&mut self, chunk: &[f32]) -> Result<(), AsrError> {
        let state_slice = self.states.as_deref().unwrap_or(&self.initial_states);
        let audio = TensorRef::from_array_view(([CHUNK_SAMPLES], chunk))?;
        let mut feeds: Vec<(Cow<'_, str>, SessionInputValue<'_>)> = inputs!["audio" => audio];
        for ((input_name, _), value) in STATE_INPUT_OUTPUT_NAMES.iter().zip(state_slice) {
            feeds.push((Cow::Borrowed(*input_name), value.into()));
        }

        let mut outputs = self.session.run(feeds)?;
        let reset = {
            let (_, tokens) = outputs["tokens"].try_extract_tensor::<i64>()?;
            let (_, num_tokens) = outputs["num_tokens"].try_extract_tensor::<i64>()?;
            let (_, reset_flag) = outputs["reset"].try_extract_tensor::<i64>()?;
            let count = usize::try_from(num_tokens.first().copied().unwrap_or(0).max(0))
                .unwrap_or(0)
                .min(tokens.len());
            let reset = reset_flag.first().copied().unwrap_or(0) != 0;
            self.stream
                .push_chunk_tokens(&self.vocabulary, &tokens[..count], reset);
            reset
        };

        let next_states: Vec<DynValue> = STATE_INPUT_OUTPUT_NAMES
            .iter()
            .map(|(_, out_name)| {
                outputs.remove(*out_name).ok_or_else(|| {
                    AsrError::Model(format!("Parakeet output {out_name} missing from graph"))
                })
            })
            .collect::<Result<_, _>>()?;
        // If the graph signaled reset, keep the ONNX reset state outputs (unless
        // none were altered) as produced; the exporter clears caches internally.
        let _ = reset;
        self.states = Some(next_states);
        Ok(())
    }

    fn transcript(&self) -> Transcript<'_> {
        Transcript {
            newly_stable: &self.stream.newly_stable,
            unstable: &self.stream.unstable,
        }
    }
}

fn build_initial_states() -> Result<Vec<DynValue>, AsrError> {
    let log_mel_zero = 2.0f32.powi(-24).ln();
    Ok(vec![
        Tensor::from_array(([AUDIO_CACHE_LEN], vec![0.0f32; AUDIO_CACHE_LEN]))?.into_dyn(),
        Tensor::from_array((
            [1usize, MEL_BINS, MEL_CACHE_FRAMES],
            vec![log_mel_zero; MEL_BINS * MEL_CACHE_FRAMES],
        ))?
        .into_dyn(),
        Tensor::from_array((
            [1usize, CACHE_LAYERS, CACHE_TIME_DIM, CACHE_HIDDEN_DIM],
            vec![0.0f32; CACHE_LAYERS * CACHE_TIME_DIM * CACHE_HIDDEN_DIM],
        ))?
        .into_dyn(),
        Tensor::from_array((
            [1usize, CACHE_LAYERS, CACHE_HIDDEN_DIM, CACHE_CONV_KERNEL],
            vec![0.0f32; CACHE_LAYERS * CACHE_HIDDEN_DIM * CACHE_CONV_KERNEL],
        ))?
        .into_dyn(),
        Tensor::from_array(([1usize], vec![0i64]))?.into_dyn(),
        Tensor::from_array(([1usize, PRED_HIDDEN_DIM], vec![0.0f32; PRED_HIDDEN_DIM]))?.into_dyn(),
        Tensor::from_array(([1usize, PRED_HIDDEN_DIM], vec![0.0f32; PRED_HIDDEN_DIM]))?.into_dyn(),
        Tensor::from_array(([1usize], vec![BLANK_TOKEN_ID]))?.into_dyn(),
    ])
}

#[derive(Clone, Copy)]
struct BufferedToken {
    id: u32,
    space_before: bool,
}

#[derive(Default)]
struct TokenStream {
    settled: Vec<BufferedToken>,
    pending: Vec<BufferedToken>,
    pending_space_before_next: bool,
    seen_speech: bool,
    newly_stable: String,
    unstable: String,
    previous_unstable: String,
    has_text: bool,
}

impl TokenStream {
    fn reset(&mut self) {
        self.settled.clear();
        self.pending.clear();
        self.pending_space_before_next = false;
        self.seen_speech = false;
        self.newly_stable.clear();
        self.unstable.clear();
        self.previous_unstable.clear();
        self.has_text = false;
    }

    fn push_chunk_tokens(&mut self, vocabulary: &Vocabulary, tokens: &[i64], reset: bool) {
        for &raw in tokens {
            if raw < 0 || raw == BLANK_TOKEN_ID {
                continue;
            }
            if raw == EOU_TOKEN_ID || raw == EOB_TOKEN_ID {
                self.finish_phrase();
                continue;
            }
            let Ok(id) = u32::try_from(raw) else {
                continue;
            };
            if (id as usize) >= vocabulary.len() {
                continue;
            }
            let piece = vocabulary.piece(id);
            if matches!(piece, "<unk>" | "<EOU>" | "<EOB>") {
                continue;
            }
            let space_before =
                std::mem::take(&mut self.pending_space_before_next) && !vocabulary.starts_word(id);
            self.pending.push(BufferedToken { id, space_before });
            self.seen_speech = true;
        }
        if reset {
            self.finish_phrase();
        }
    }

    fn finish_phrase(&mut self) {
        self.settled.append(&mut self.pending);
        if self.seen_speech {
            self.pending_space_before_next = true;
        }
    }

    fn flush_words(&mut self, vocabulary: &Vocabulary, final_flush: bool) -> bool {
        if final_flush {
            self.settled.append(&mut self.pending);
        } else if let Some(boundary) = (1..self.pending.len()).rev().find(|&index| {
            let token = self.pending[index];
            vocabulary.starts_word(token.id) || token.space_before
        }) {
            self.settled.extend(self.pending.drain(..boundary));
        }

        self.newly_stable.clear();
        for token in self.settled.drain(..) {
            if token.space_before && !self.newly_stable.ends_with(' ') {
                self.newly_stable.push(' ');
            }
            self.newly_stable.push_str(vocabulary.piece(token.id));
        }
        if !self.has_text {
            trim_start_in_place(&mut self.newly_stable);
        }
        self.has_text |= !self.newly_stable.is_empty();

        std::mem::swap(&mut self.unstable, &mut self.previous_unstable);
        self.unstable.clear();
        for &token in &self.pending {
            if token.space_before && !self.unstable.ends_with(' ') {
                self.unstable.push(' ');
            }
            self.unstable.push_str(vocabulary.piece(token.id));
        }
        if !self.has_text {
            trim_start_in_place(&mut self.unstable);
        }

        !self.newly_stable.is_empty() || self.unstable != self.previous_unstable
    }
}

fn trim_start_in_place(text: &mut String) {
    let leading = text.len() - text.trim_start().len();
    text.drain(..leading);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_vocab() -> Result<Vocabulary, AsrError> {
        let mut pieces = vec!["<unk>"; 1026];
        pieces[1] = "▁hel";
        pieces[2] = "lo";
        pieces[3] = "▁wor";
        pieces[4] = "ld";
        pieces[5] = "good";
        pieces[6] = "▁bye";
        pieces[1024] = "<EOU>";
        pieces[1025] = "<EOB>";
        let text = pieces.join("\n");
        Vocabulary::parse_lines(&text)
    }

    #[test]
    fn control_tokens_never_leak_and_word_boundaries_settle_incrementally() -> Result<(), AsrError>
    {
        let vocab = test_vocab()?;
        let mut stream = TokenStream::default();

        // First word plus start of second word: "hello" settles cleanly without leading space,
        // while " wor" remains unstable in preedit.
        stream.push_chunk_tokens(&vocab, &[0, 1, 2, 3], false);
        assert!(stream.flush_words(&vocab, false));
        assert_eq!(stream.newly_stable, "hello");
        assert_eq!(stream.unstable, " wor");

        // Second word finishes and EOU + reset occur: settles " world", strips <EOU>.
        stream.push_chunk_tokens(&vocab, &[4, EOU_TOKEN_ID, EOB_TOKEN_ID], true);
        assert!(stream.flush_words(&vocab, false));
        assert_eq!(stream.newly_stable, " world");
        assert_eq!(stream.unstable, "");

        // Next utterance piece lacks leading ▁ marker after EOU reset: space is preserved.
        stream.push_chunk_tokens(&vocab, &[5, 6], false);
        assert!(stream.flush_words(&vocab, true));
        assert_eq!(stream.newly_stable, " good bye");
        assert_eq!(stream.unstable, "");
        Ok(())
    }

    #[test]
    fn silence_and_leading_control_tokens_produce_empty_text() -> Result<(), AsrError> {
        let vocab = test_vocab()?;
        let mut stream = TokenStream::default();

        stream.push_chunk_tokens(&vocab, &[BLANK_TOKEN_ID, EOU_TOKEN_ID, 0], true);
        assert!(!stream.flush_words(&vocab, false));
        assert!(!stream.flush_words(&vocab, true));
        assert_eq!(stream.newly_stable, "");
        assert_eq!(stream.unstable, "");
        Ok(())
    }

    #[test]
    fn real_parakeet_model_transcribes_when_installed_locally() -> Result<(), AsrError> {
        let Ok(files) = ParakeetFiles::local() else {
            eprintln!("no local Parakeet export, skipped");
            return Ok(());
        };
        let mut recognizer = ParakeetEou::load_files(false, &files)?;
        assert!(!recognizer.uses_gpu());
        // Silence yields empty output and never leaks <EOU> or <unk>.
        let silence = vec![0.0f32; 16_000];
        let _ = recognizer.push_audio(&silence)?;
        let ended = recognizer.finish()?;
        assert!(!ended.newly_stable.contains('<'));
        Ok(())
    }
}
