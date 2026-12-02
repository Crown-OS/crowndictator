use std::path::Path;
use std::sync::LazyLock;

use ort::environment::Environment;
use ort::ep::CUDA;
use ort::session::Session;
use ort::session::builder::GraphOptimizationLevel;

use crate::error::AsrError;

static ENVIRONMENT: LazyLock<Result<Environment, String>> = LazyLock::new(|| {
    ort::init()
        .with_name("crowndictator")
        .build()
        .map_err(|error| error.to_string())
});

/// Where a session runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Device {
    Cpu,
    Cuda,
}

/// The ONNX Runtime environment of the process. ONNX Runtime allows one, so a program that
/// runs more models gives this one to all its sessions.
pub fn environment() -> Result<&'static Environment, AsrError> {
    ENVIRONMENT
        .as_ref()
        .map_err(|error| AsrError::Onnx(error.clone()))
}

pub fn open_session(path: &Path, device: Device, threads: usize) -> Result<Session, AsrError> {
    let mut builder = Session::builder(environment()?)?
        .with_optimization_level(GraphOptimizationLevel::Level3)?
        .with_intra_threads(threads)?;
    if device == Device::Cuda {
        builder = builder.with_execution_providers([CUDA::default().build().error_on_failure()])?;
    }
    Ok(builder.commit_from_file(path)?)
}

/// Whether CUDA can start (driver and cuDNN present), tried on a small graph.
pub fn cuda_usable(probe_graph: &Path) -> bool {
    match open_session(probe_graph, Device::Cuda, 1) {
        Ok(_) => true,
        Err(error) => {
            log::warn!("asr: CUDA unavailable ({error}); using the CPU");
            false
        }
    }
}
