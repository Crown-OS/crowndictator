//! The streaming encoder. Its caches live in two sets of buffers on the
//! encoder's device: each chunk reads one set and writes the other, so on the
//! GPU only the features go up and only the encoded frames come down.

use std::borrow::Cow;
use std::path::Path;

use ort::memory::{AllocationDevice, Allocator, AllocatorType, MemoryInfo, MemoryType};
use ort::session::{HasSelectedOutputs, OutputSelector, RunOptions, Session, SessionInputValue};
use ort::value::{DynValue, Tensor, TensorRef};

use crate::error::AsrError;
use crate::model_config::{EncoderConfig, StateTensor, StateType};
use crate::onnx_session::{Device, open_session};

pub struct CacheAwareEncoder {
    session: Session,
    config: EncoderConfig,
    n_mels: usize,
    /// The start state, on the host; ORT moves it to the device once.
    zero_states: Vec<DynValue>,
    /// Chunk `k` writes its caches through `run_options[k % 2]`.
    run_options: [RunOptions<HasSelectedOutputs>; 2],
    /// The caches the next chunk reads, `None` at the start of an utterance.
    states: Option<Vec<DynValue>>,
    chunks: usize,
}

impl CacheAwareEncoder {
    pub fn load(
        path: &Path,
        config: &EncoderConfig,
        n_mels: usize,
        device: Device,
        threads: usize,
    ) -> Result<Self, AsrError> {
        let session = open_session(path, device, threads)?;
        let allocator = Allocator::new(&session, memory_info(device)?)?;
        let run_options = [
            cache_outputs(&allocator, &config.states)?,
            cache_outputs(&allocator, &config.states)?,
        ];
        let zero_states = config
            .states
            .iter()
            .map(|state| {
                let elements = element_count(state);
                Ok(match state.dtype {
                    StateType::Float32 => {
                        Tensor::from_array((state.shape.clone(), vec![0f32; elements]))?.into_dyn()
                    }
                    StateType::Int64 => {
                        Tensor::from_array((state.shape.clone(), vec![0i64; elements]))?.into_dyn()
                    }
                })
            })
            .collect::<Result<_, AsrError>>()?;
        Ok(Self {
            session,
            config: config.clone(),
            n_mels,
            zero_states,
            run_options,
            states: None,
            chunks: 0,
        })
    }

    /// Zero caches: the start of an utterance.
    pub fn reset(&mut self) {
        self.states = None;
        self.chunks = 0;
    }

    /// Encodes rows of features and appends the encoded frames to `encoded`.
    /// Returns the width of one encoded frame.
    pub fn encode(&mut self, features: &[f32], encoded: &mut Vec<f32>) -> Result<usize, AsrError> {
        let frames = features.len() / self.n_mels;
        let states = self.states.as_ref().unwrap_or(&self.zero_states);
        let mut inputs: Vec<(Cow<'_, str>, SessionInputValue<'_>)> =
            Vec::with_capacity(states.len() + 1);
        inputs.push((
            Cow::Borrowed(self.config.features_input.as_str()),
            TensorRef::from_array_view(([1, frames, self.n_mels], features))?.into(),
        ));
        for (state, value) in self.config.states.iter().zip(states) {
            inputs.push((Cow::Borrowed(state.input.as_str()), value.into()));
        }

        let options = &self.run_options[self.chunks % 2];
        let mut outputs = self.session.run_with_options(inputs, options)?;
        let next_states = self
            .config
            .states
            .iter()
            .map(|state| {
                outputs.remove(&state.output).ok_or_else(|| {
                    AsrError::Model(format!("the encoder gave no `{}`", state.output))
                })
            })
            .collect::<Result<Vec<_>, AsrError>>()?;
        let encoded_value = outputs
            .remove(&self.config.encoded_output)
            .ok_or_else(|| AsrError::Model("the encoder gave no encoded frames".into()))?;
        drop(outputs);
        self.states = Some(next_states);
        self.chunks += 1;

        let (shape, values) = encoded_value.try_extract_tensor::<f32>()?;
        let width = match shape[..] {
            [_, _, width] => width.max(1) as usize,
            _ => {
                return Err(AsrError::Model(format!(
                    "encoded frames have shape {shape:?}"
                )));
            }
        };
        encoded.extend_from_slice(values);
        Ok(width)
    }
}

/// Run options that write every cache output into a buffer of its own.
fn cache_outputs(
    allocator: &Allocator,
    states: &[StateTensor],
) -> Result<RunOptions<HasSelectedOutputs>, AsrError> {
    let mut selector = OutputSelector::default();
    for state in states {
        let shape: Vec<i64> = state.shape.clone();
        let buffer = match state.dtype {
            StateType::Float32 => Tensor::<f32>::new(allocator, shape)?.into_dyn(),
            StateType::Int64 => Tensor::<i64>::new(allocator, shape)?.into_dyn(),
        };
        selector = selector.preallocate(&state.output, buffer);
    }
    Ok(RunOptions::new()?.with_outputs(selector))
}

fn element_count(state: &StateTensor) -> usize {
    state.shape.iter().product::<i64>().max(0) as usize
}

fn memory_info(device: Device) -> Result<MemoryInfo<'static>, AsrError> {
    let allocation_device = match device {
        Device::Cpu => AllocationDevice::CPU,
        Device::Cuda => AllocationDevice::CUDA,
    };
    Ok(MemoryInfo::new(
        allocation_device,
        0,
        AllocatorType::Device,
        MemoryType::Default,
    )?)
}
