//! Runs a model load on the GPU and, when ONNX Runtime fails there, again on
//! the CPU.

use crate::error::AsrError;
use crate::onnx_session::Device;

/// Calls `load` with [`Device::Cuda`] when `use_cuda` is set, and with
/// [`Device::Cpu`] when that call fails in ONNX Runtime, for example because
/// the GPU has too little free memory. Any other error, such as a failed model
/// download, is returned as it is.
pub fn load_with_cpu_fallback<T>(
    use_cuda: bool,
    mut load: impl FnMut(Device) -> Result<T, AsrError>,
) -> Result<T, AsrError> {
    if !use_cuda {
        return load(Device::Cpu);
    }
    match load(Device::Cuda) {
        Err(AsrError::Onnx(message)) => {
            log::warn!("asr: the model does not run on the GPU ({message}); using the CPU");
            load(Device::Cpu)
        }
        loaded => loaded,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_onnx_failure_on_the_gpu_loads_on_the_cpu() {
        let mut devices = Vec::new();
        let loaded = load_with_cpu_fallback(true, |device| {
            devices.push(device);
            match device {
                Device::Cuda => Err(AsrError::Onnx("out of memory".into())),
                Device::Cpu => Ok(device),
            }
        });
        assert!(matches!(loaded, Ok(Device::Cpu)));
        assert_eq!(devices, [Device::Cuda, Device::Cpu]);
    }

    #[test]
    fn a_gpu_load_that_works_is_kept() {
        let mut devices = Vec::new();
        let loaded = load_with_cpu_fallback(true, |device| {
            devices.push(device);
            Ok(device)
        });
        assert!(matches!(loaded, Ok(Device::Cuda)));
        assert_eq!(devices, [Device::Cuda]);
    }

    #[test]
    fn other_errors_are_not_retried() {
        let mut calls = 0;
        let loaded: Result<(), AsrError> = load_with_cpu_fallback(true, |_| {
            calls += 1;
            Err(AsrError::Model("vocab.txt is wrong".into()))
        });
        assert!(matches!(loaded, Err(AsrError::Model(_))));
        assert_eq!(calls, 1);
    }

    #[test]
    fn without_cuda_only_the_cpu_is_tried() {
        let loaded = load_with_cpu_fallback(false, Ok);
        assert!(matches!(loaded, Ok(Device::Cpu)));
    }
}
