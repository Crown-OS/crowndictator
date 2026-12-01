//! `config.json` of an exported model: everything the runtime needs to know
//! about the graphs, so no model number is written into the code.

use std::path::Path;

use serde::Deserialize;

use crate::error::AsrError;

#[derive(Debug, Clone, Deserialize)]
pub struct ModelConfig {
    pub sample_rate: u32,
    pub n_fft: usize,
    pub win_length: usize,
    pub hop_length: usize,
    pub n_mels: usize,
    pub preemphasis: f32,
    pub log_guard: f32,
    pub first_chunk_mel_frames: usize,
    pub chunk_mel_frames: usize,
    pub blank_id: u32,
    pub vocab_size: usize,
    pub max_symbols_per_step: usize,
    pub joint_hidden: usize,
    pub encoder: EncoderConfig,
    pub decoder: DecoderConfig,
    pub joint: GraphFile,
}

#[derive(Debug, Clone, Deserialize)]
pub struct EncoderConfig {
    pub file: String,
    pub features_input: String,
    pub encoded_output: String,
    pub states: Vec<StateTensor>,
}

/// One piece of streaming state: an output that comes back as an input.
#[derive(Debug, Clone, Deserialize)]
pub struct StateTensor {
    pub input: String,
    pub output: String,
    pub shape: Vec<i64>,
    pub dtype: StateType,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum StateType {
    Float32,
    Int64,
}

#[derive(Debug, Clone, Deserialize)]
pub struct DecoderConfig {
    pub file: String,
    pub layers: usize,
    pub hidden: usize,
}

#[derive(Debug, Clone, Deserialize)]
pub struct GraphFile {
    pub file: String,
}

impl ModelConfig {
    pub fn load(path: &Path) -> Result<Self, AsrError> {
        let text = std::fs::read_to_string(path).map_err(|source| AsrError::Io {
            path: path.to_owned(),
            source,
        })?;
        serde_json::from_str(&text).map_err(|source| AsrError::Config {
            path: path.to_owned(),
            source,
        })
    }

    #[cfg(test)]
    pub fn for_tests() -> Self {
        Self {
            sample_rate: 16_000,
            n_fft: 512,
            win_length: 400,
            hop_length: 160,
            n_mels: 128,
            preemphasis: 0.97,
            log_guard: 2f32.powi(-24),
            first_chunk_mel_frames: 9,
            chunk_mel_frames: 16,
            blank_id: 4,
            vocab_size: 5,
            max_symbols_per_step: 10,
            joint_hidden: 2,
            encoder: EncoderConfig {
                file: String::new(),
                features_input: String::new(),
                encoded_output: String::new(),
                states: Vec::new(),
            },
            decoder: DecoderConfig {
                file: String::new(),
                layers: 1,
                hidden: 2,
            },
            joint: GraphFile {
                file: String::new(),
            },
        }
    }
}
