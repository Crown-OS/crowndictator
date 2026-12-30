//! Where the exported model is: a local export first, else the Hugging Face
//! hub, downloaded once into its cache.

use std::path::{Path, PathBuf};
use std::str::FromStr;

use hf_hub::api::sync::{Api, ApiRepo};
use hf_hub::{Repo, RepoType};

use crate::error::AsrError;
use crate::model_config::ModelConfig;

pub const MODEL_NAME: &str = "nemotron-speech-streaming-en-0.6b-160ms";
pub const MODEL_REPOSITORY: &str = "Crown-OS/nemotron-speech-streaming-en-0.6b-160ms-onnx";
pub const PARAKEET_MODEL_NAME: &str = "parakeet-realtime-eou-120m";
pub const PARAKEET_MODEL_REPOSITORY: &str = "imbcmdth/parakeet-realtime-eou-120m-onnx";
pub const PARAKEET_MODEL_REVISION: &str = "974110555ac70906cbb1fe9f758cecde790d8645";
const MODEL_DIRECTORY_VARIABLE: &str = "CROWNDICTATOR_MODEL_DIR";

/// Which local speech-to-text model [`crate::StreamingRecognizer`] loads.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ModelId {
    #[default]
    NemotronSpeech06B,
    ParakeetRealtime120M,
}

impl ModelId {
    #[must_use]
    pub const fn cache_dir_name(self) -> &'static str {
        match self {
            Self::NemotronSpeech06B => MODEL_NAME,
            Self::ParakeetRealtime120M => PARAKEET_MODEL_NAME,
        }
    }

    #[must_use]
    pub const fn repository(self) -> &'static str {
        match self {
            Self::NemotronSpeech06B => MODEL_REPOSITORY,
            Self::ParakeetRealtime120M => PARAKEET_MODEL_REPOSITORY,
        }
    }

    #[must_use]
    pub const fn display_name(self) -> &'static str {
        match self {
            Self::NemotronSpeech06B => "Nemotron Speech Streaming 0.6B",
            Self::ParakeetRealtime120M => "Parakeet Realtime EOU 120M",
        }
    }
}

impl FromStr for ModelId {
    type Err = ();

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value.trim() {
            "nemotron" | "nemotron-speech-0.6b" | "NemotronSpeech06B" => {
                Ok(Self::NemotronSpeech06B)
            }
            "parakeet" | "parakeet-realtime-120m" | "ParakeetRealtime120M" => {
                Ok(Self::ParakeetRealtime120M)
            }
            _ => Err(()),
        }
    }
}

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
        match local_directory_for(ModelId::NemotronSpeech06B) {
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
        let directory = local_directory_for(ModelId::NemotronSpeech06B).ok_or_else(|| {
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

pub struct ParakeetFiles {
    pub vocabulary: PathBuf,
    source: Source,
}

impl ParakeetFiles {
    pub fn locate() -> Result<Self, AsrError> {
        match local_directory_for(ModelId::ParakeetRealtime120M) {
            Some(directory) => Self::from_directory(directory),
            None => {
                let repo = Repo::with_revision(
                    PARAKEET_MODEL_REPOSITORY.to_owned(),
                    RepoType::Model,
                    PARAKEET_MODEL_REVISION.to_owned(),
                );
                let repository = Api::new()?.repo(repo);
                Ok(Self {
                    vocabulary: repository.get("vocab.txt")?,
                    source: Source::Hub(Box::new(repository)),
                })
            }
        }
    }

    pub fn local() -> Result<Self, AsrError> {
        let directory = local_directory_for(ModelId::ParakeetRealtime120M).ok_or_else(|| {
            AsrError::Model(
                "no local Parakeet model; download it or set CROWNDICTATOR_MODEL_DIR".into(),
            )
        })?;
        Self::from_directory(directory)
    }

    fn from_directory(directory: PathBuf) -> Result<Self, AsrError> {
        let vocabulary = directory.join("vocab.txt");
        if !vocabulary.is_file() {
            return Err(AsrError::Model(format!("missing {}", vocabulary.display())));
        }
        Ok(Self {
            vocabulary,
            source: Source::Directory(directory),
        })
    }

    pub fn has_precision(&self, precision: Precision) -> bool {
        match &self.source {
            Source::Directory(directory) => directory
                .join(variant("parakeet_realtime_eou_120m.onnx", precision))
                .is_file(),
            Source::Hub(_) => true,
        }
    }

    pub fn model(&self, precision: Precision) -> Result<PathBuf, AsrError> {
        let file = variant("parakeet_realtime_eou_120m.onnx", precision);
        match &self.source {
            Source::Directory(directory) => {
                let path = directory.join(&file);
                if !path.is_file() {
                    return Err(AsrError::Model(format!("missing {}", path.display())));
                }
                Ok(path)
            }
            Source::Hub(repository) => {
                log::info!(
                    "asr: fetching {file} from {PARAKEET_MODEL_REPOSITORY}@{PARAKEET_MODEL_REVISION} (once; about 186 to 241 MB)"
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

fn local_directory_for(model: ModelId) -> Option<PathBuf> {
    if let Some(env_dir) = std::env::var_os(MODEL_DIRECTORY_VARIABLE).map(PathBuf::from) {
        return resolve_directory_in(&env_dir, model);
    }
    let cache_dir = dirs::cache_dir().map(|cache| {
        cache
            .join("crowndictator/models")
            .join(model.cache_dir_name())
    })?;
    has_model_marker(&cache_dir, model).then_some(cache_dir)
}

fn resolve_directory_in(base: &Path, model: ModelId) -> Option<PathBuf> {
    let subdir = base.join(model.cache_dir_name());
    if has_model_marker(&subdir, model) {
        return Some(subdir);
    }
    has_model_marker(base, model).then(|| base.to_path_buf())
}

fn has_model_marker(dir: &Path, model: ModelId) -> bool {
    match model {
        ModelId::NemotronSpeech06B => dir.join("config.json").is_file(),
        ModelId::ParakeetRealtime120M => {
            dir.join("parakeet_realtime_eou_120m.int8.onnx").is_file()
                || dir.join("parakeet_realtime_eou_120m.fp16.onnx").is_file()
                || (dir.join("vocab.txt").is_file() && !dir.join("config.json").is_file())
        }
    }
}

#[cfg(test)]
pub fn local_directory_for_tests() -> Option<PathBuf> {
    local_directory_for(ModelId::NemotronSpeech06B)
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
        assert_eq!(
            variant("parakeet_realtime_eou_120m.onnx", Precision::Int8),
            "parakeet_realtime_eou_120m.int8.onnx"
        );
    }

    #[test]
    fn local_model_directories_stay_isolated_per_model() {
        let root = std::env::temp_dir().join(format!("asr-model-dirs-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let nemotron_dir = root.join(ModelId::NemotronSpeech06B.cache_dir_name());
        let parakeet_dir = root.join(ModelId::ParakeetRealtime120M.cache_dir_name());
        std::fs::create_dir_all(&nemotron_dir).unwrap();
        std::fs::create_dir_all(&parakeet_dir).unwrap();

        std::fs::write(nemotron_dir.join("config.json"), b"{}").unwrap();
        std::fs::write(nemotron_dir.join("vocab.txt"), b"<unk> 0\n").unwrap();
        std::fs::write(parakeet_dir.join("vocab.txt"), b"<unk>\n").unwrap();
        std::fs::write(
            parakeet_dir.join("parakeet_realtime_eou_120m.int8.onnx"),
            b"",
        )
        .unwrap();

        // Multi-model root resolves each model into its own cache directory.
        assert_eq!(
            resolve_directory_in(&root, ModelId::NemotronSpeech06B).as_deref(),
            Some(nemotron_dir.as_path())
        );
        assert_eq!(
            resolve_directory_in(&root, ModelId::ParakeetRealtime120M).as_deref(),
            Some(parakeet_dir.as_path())
        );
        // Flat Nemotron folder must never be mistaken for Parakeet or vice versa.
        assert_eq!(
            resolve_directory_in(&nemotron_dir, ModelId::ParakeetRealtime120M),
            None
        );
        assert_eq!(
            resolve_directory_in(&parakeet_dir, ModelId::NemotronSpeech06B),
            None
        );

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn cli_model_names_parse() {
        assert_eq!(
            ModelId::from_str("nemotron"),
            Ok(ModelId::NemotronSpeech06B)
        );
        assert_eq!(
            ModelId::from_str("parakeet"),
            Ok(ModelId::ParakeetRealtime120M)
        );
        assert!(ModelId::from_str("whisper").is_err());
    }
}
