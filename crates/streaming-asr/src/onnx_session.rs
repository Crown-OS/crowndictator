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
    if device == Device::Cuda {
        check_cuda_loader()?;
    }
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
    probe_cuda(|| open_session(probe_graph, Device::Cuda, 1).map(drop))
}

/// Whether the CUDA execution provider can register on this machine, tried
/// without needing a separate graph file on disk first.
pub fn cuda_provider_usable() -> bool {
    probe_cuda(|| {
        check_cuda_loader()?;
        let _builder = Session::builder(environment()?)?
            .with_execution_providers([CUDA::default().build().error_on_failure()])?;
        Ok(())
    })
}

fn probe_cuda(probe: impl FnOnce() -> Result<(), AsrError>) -> bool {
    match probe() {
        Ok(()) => true,
        Err(error) => {
            log::warn!("asr: CUDA unavailable ({error}); using the CPU");
            false
        }
    }
}

/// Checks via `dlopen` whether the ORT CUDA provider and CUDA 13 / cuDNN 9
/// runtime libraries can be loaded before calling into ONNX Runtime's C++ API.
/// Throwing C++ exceptions out of `UpdateCUDAProviderOptions` when those
/// libraries are missing collides with `impeller`'s hidden `std::exception`
/// typeinfo in binaries that link `crownui`.
#[cfg(target_os = "linux")]
fn check_cuda_loader() -> Result<(), AsrError> {
    use std::ffi::{CStr, CString, c_char, c_int, c_void};

    const RTLD_LAZY: c_int = 0x00001;
    const RTLD_LOCAL: c_int = 0x00000;

    unsafe extern "C" {
        fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
        fn dlclose(handle: *mut c_void) -> c_int;
        fn dlerror() -> *const c_char;
    }

    fn probe(name: &str) -> Result<(), String> {
        let c_name = CString::new(name).map_err(|error| error.to_string())?;
        // SAFETY: `c_name` is a valid NUL-terminated string, and any non-null handle
        // returned by `dlopen` is immediately balanced by `dlclose`.
        unsafe {
            let _ = dlerror();
            let handle = dlopen(c_name.as_ptr(), RTLD_LAZY | RTLD_LOCAL);
            if handle.is_null() {
                let err = dlerror();
                let msg = if err.is_null() {
                    format!("failed to load {name}")
                } else {
                    CStr::from_ptr(err).to_string_lossy().into_owned()
                };
                return Err(msg);
            }
            dlclose(handle);
        }
        Ok(())
    }

    let sidecar = std::env::current_exe().ok().and_then(|exe| {
        let path = exe.parent()?.join("libonnxruntime_providers_cuda.so");
        path.is_file().then(|| path.to_string_lossy().into_owned())
    });
    if let Some(path) = sidecar {
        probe(&path).map_err(AsrError::Onnx)?;
    } else if probe("libonnxruntime_providers_cuda.so").is_err() {
        return Err(AsrError::Onnx(
            "CUDA provider (libonnxruntime_providers_cuda.so) is not installed".into(),
        ));
    }

    for lib in ["libcudart.so.13", "libcublasLt.so.13", "libcudnn.so.9"] {
        probe(lib).map_err(AsrError::Onnx)?;
    }
    Ok(())
}

#[cfg(not(target_os = "linux"))]
fn check_cuda_loader() -> Result<(), AsrError> {
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cuda_probe_returns_cleanly_on_this_host() {
        let usable = cuda_provider_usable();
        if !usable {
            assert!(check_cuda_loader().is_err());
        }
    }
}
