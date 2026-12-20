//! Where the exported model is: a local export first, else the Hugging Face
//! hub, downloaded once into its cache.

use std::path::PathBuf;

use hf_hub::api::sync::{Api, ApiRepo};

use crate::error::AsrError;
use crate::model_config::ModelConfig;

pub const MODEL_NAME: &str = "nemotron-speech-streaming-en-0.6b-160ms";
pub const MODEL_REPOSITORY: &str = "Crown-OS/nemotron-speech-streaming-en-0.6b-160ms-onnx";
const MODEL_DIRECTORY_VARIABLE: &str = "CROWNDICTATOR_MODEL_DIR";

/// Which precision of the encoder to load.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Precision {
    /// Half precision for the GPU.
    Float16,
    /// Weight-quantized for the CPU.
    Int8,
}

pub struct ModelFiles {
    pub config: ModelConfig,
    pub decoder: PathBuf,
    pub joint: PathBuf,
    pub vocabulary: PathBuf,
    source: Source,
}

enum Source {
    Directory(PathBuf),
    Hub(Box<ApiRepo>),
}

impl ModelFiles {
    /// Finds everything but the encoder, whose precision depends on whether
    /// CUDA starts, which the small decoder graph is used to find out.
    pub fn locate() -> Result<Self, AsrError> {
        match local_directory() {
            Some(directory) => Self::from_directory(directory),
            None => {
                let repository = Api::new()?.model(MODEL_REPOSITORY.to_owned());
                let config = ModelConfig::load(&repository.get("config.json")?)?;
                Ok(Self {
                    decoder: repository.get(&config.decoder.file)?,
                    joint: repository.get(&config.joint.file)?,
                    vocabulary: repository.get("vocab.txt")?,
                    config,
                    source: Source::Hub(Box::new(repository)),
                })
            }
        }
    }

    pub fn local() -> Result<Self, AsrError> {
        let directory = local_directory().ok_or_else(|| {
            AsrError::Model(
                "no local speech recognition model; install the crowndictator model first".into(),
            )
        })?;
        Self::from_directory(directory)
    }

    fn from_directory(directory: PathBuf) -> Result<Self, AsrError> {
        let config = ModelConfig::load(&directory.join("config.json"))?;
        Ok(Self {
            decoder: directory.join(&config.decoder.file),
            joint: directory.join(&config.joint.file),
            vocabulary: directory.join("vocab.txt"),
            config,
            source: Source::Directory(directory),
        })
    }

    pub fn encoder(&self, precision: Precision) -> Result<PathBuf, AsrError> {
        let file = variant(&self.config.encoder.file, precision);
        match &self.source {
            Source::Directory(directory) => Ok(directory.join(file)),
            Source::Hub(repository) => {
                log::info!(
                    "asr: fetching {file} from {MODEL_REPOSITORY} (once; about 0.6 to 1.2 GB)"
                );
                Ok(repository.get(&file)?)
            }
        }
    }
}

/// `encoder.onnx` becomes `encoder.fp16.onnx` or `encoder.int8.onnx`.
fn variant(file: &str, precision: Precision) -> String {
    let suffix = match precision {
        Precision::Float16 => "fp16",
        Precision::Int8 => "int8",
    };
    match file.strip_suffix(".onnx") {
        Some(stem) => format!("{stem}.{suffix}.onnx"),
        None => file.to_owned(),
    }
}

fn local_directory() -> Option<PathBuf> {
    let directory = std::env::var_os(MODEL_DIRECTORY_VARIABLE)
        .map(PathBuf::from)
        .or_else(|| {
            dirs::cache_dir().map(|cache| cache.join("crowndictator/models").join(MODEL_NAME))
        })?;
    directory.join("config.json").is_file().then_some(directory)
}

#[cfg(test)]
pub fn local_directory_for_tests() -> Option<PathBuf> {
    local_directory()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn variants_keep_the_stem() {
        assert_eq!(
            variant("encoder.onnx", Precision::Int8),
            "encoder.int8.onnx"
        );
        assert_eq!(
            variant("encoder.onnx", Precision::Float16),
            "encoder.fp16.onnx"
        );
    }
}
