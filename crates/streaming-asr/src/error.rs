use std::path::PathBuf;

#[derive(Debug, thiserror::Error)]
pub enum AsrError {
    #[error("ONNX Runtime: {0}")]
    Onnx(String),
    #[error("model download: {0}")]
    Download(#[from] hf_hub::api::sync::ApiError),
    #[error("read {path}: {source}")]
    Io {
        path: PathBuf,
        source: std::io::Error,
    },
    #[error("model config {path}: {source}")]
    Config {
        path: PathBuf,
        source: serde_json::Error,
    },
    #[error("model: {0}")]
    Model(String),
}

/// ort errors from session builders carry the builder and are not `Send`, so
/// only their message is kept.
impl<R> From<ort::Error<R>> for AsrError {
    fn from(error: ort::Error<R>) -> Self {
        Self::Onnx(error.to_string())
    }
}
