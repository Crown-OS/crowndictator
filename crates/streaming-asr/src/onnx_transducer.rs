//! The prediction and joint networks as ONNX graphs, run on the CPU: with a
//! batch of a few hypotheses they are too small to repay a trip to the GPU.

use std::path::Path;
use std::rc::Rc;

use ort::inputs;
use ort::session::Session;
use ort::value::TensorRef;

use crate::beam_search::{DecoderState, Transducer};
use crate::error::AsrError;
use crate::model_config::ModelConfig;
use crate::onnx_session::{Device, open_session};

const TOKEN_INPUT: &str = "token";
const HIDDEN_INPUT: &str = "state_h";
const CELL_INPUT: &str = "state_c";
const PREDICTION_OUTPUT: &str = "prediction";
const HIDDEN_OUTPUT: &str = "next_state_h";
const CELL_OUTPUT: &str = "next_state_c";
const ENCODED_INPUT: &str = "encoded";
const PREDICTION_INPUT: &str = "prediction";
const LOG_PROBS_OUTPUT: &str = "log_probs";
const THREADS: usize = 1;

pub struct OnnxTransducer {
    decoder: Session,
    joint: Session,
    blank: u32,
    vocab_size: usize,
    layers: usize,
    hidden: usize,
    joint_hidden: usize,
    tokens: Vec<i64>,
    hidden_batch: Vec<f32>,
    cell_batch: Vec<f32>,
    encoded_batch: Vec<f32>,
    prediction_batch: Vec<f32>,
}

impl OnnxTransducer {
    pub fn load(decoder: &Path, joint: &Path, config: &ModelConfig) -> Result<Self, AsrError> {
        Ok(Self {
            decoder: open_session(decoder, Device::Cpu, THREADS)?,
            joint: open_session(joint, Device::Cpu, THREADS)?,
            blank: config.blank_id,
            vocab_size: config.vocab_size,
            layers: config.decoder.layers,
            hidden: config.decoder.hidden,
            joint_hidden: config.joint_hidden,
            tokens: Vec::new(),
            hidden_batch: Vec::new(),
            cell_batch: Vec::new(),
            encoded_batch: Vec::new(),
            prediction_batch: Vec::new(),
        })
    }

    /// One layer's slice of a hypothesis' recurrent state: hidden states of all
    /// layers first, then cell states.
    fn layer_range(&self, cell: bool, layer: usize) -> std::ops::Range<usize> {
        let start = (usize::from(cell) * self.layers + layer) * self.hidden;
        start..start + self.hidden
    }
}

impl Transducer for OnnxTransducer {
    fn blank(&self) -> u32 {
        self.blank
    }

    fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    fn start_state(&mut self) -> Result<Rc<DecoderState>, AsrError> {
        let silent = DecoderState {
            prediction: Box::new([]),
            recurrent: vec![0.0; 2 * self.layers * self.hidden].into_boxed_slice(),
        };
        let mut states = self.predict(&[(self.blank, &silent)])?;
        states
            .pop()
            .ok_or_else(|| AsrError::Model("the decoder returned no state".into()))
    }

    fn predict(
        &mut self,
        steps: &[(u32, &DecoderState)],
    ) -> Result<Vec<Rc<DecoderState>>, AsrError> {
        let batch = steps.len();
        let (layers, hidden) = (self.layers, self.hidden);
        self.tokens.clear();
        self.tokens
            .extend(steps.iter().map(|&(token, _)| i64::from(token)));
        for buffer in [&mut self.hidden_batch, &mut self.cell_batch] {
            buffer.clear();
            buffer.resize(layers * batch * hidden, 0.0);
        }
        for (row, (_, state)) in steps.iter().enumerate() {
            for layer in 0..layers {
                let target = (layer * batch + row) * hidden;
                let hidden_range = self.layer_range(false, layer);
                let cell_range = self.layer_range(true, layer);
                self.hidden_batch[target..target + hidden]
                    .copy_from_slice(&state.recurrent[hidden_range]);
                self.cell_batch[target..target + hidden]
                    .copy_from_slice(&state.recurrent[cell_range]);
            }
        }

        let outputs = self.decoder.run(inputs![
            TOKEN_INPUT => TensorRef::from_array_view(([batch], &self.tokens[..]))?,
            HIDDEN_INPUT => TensorRef::from_array_view(([layers, batch, hidden], &self.hidden_batch[..]))?,
            CELL_INPUT => TensorRef::from_array_view(([layers, batch, hidden], &self.cell_batch[..]))?,
        ])?;
        let (_, predictions) = outputs[PREDICTION_OUTPUT].try_extract_tensor::<f32>()?;
        let (_, next_hidden) = outputs[HIDDEN_OUTPUT].try_extract_tensor::<f32>()?;
        let (_, next_cell) = outputs[CELL_OUTPUT].try_extract_tensor::<f32>()?;

        let joint_hidden = self.joint_hidden;
        Ok((0..batch)
            .map(|row| {
                let mut recurrent = Vec::with_capacity(2 * layers * hidden);
                for source in [next_hidden, next_cell] {
                    for layer in 0..layers {
                        let start = (layer * batch + row) * hidden;
                        recurrent.extend_from_slice(&source[start..start + hidden]);
                    }
                }
                Rc::new(DecoderState {
                    prediction: predictions[row * joint_hidden..(row + 1) * joint_hidden].into(),
                    recurrent: recurrent.into_boxed_slice(),
                })
            })
            .collect())
    }

    fn joint(
        &mut self,
        frame: &[f32],
        states: &[&DecoderState],
        log_probs: &mut Vec<f32>,
    ) -> Result<(), AsrError> {
        let batch = states.len();
        self.encoded_batch.clear();
        self.prediction_batch.clear();
        for state in states {
            self.encoded_batch.extend_from_slice(frame);
            self.prediction_batch.extend_from_slice(&state.prediction);
        }
        let joint_hidden = self.joint_hidden;
        let outputs = self.joint.run(inputs![
            ENCODED_INPUT => TensorRef::from_array_view(([batch, joint_hidden], &self.encoded_batch[..]))?,
            PREDICTION_INPUT => TensorRef::from_array_view(([batch, joint_hidden], &self.prediction_batch[..]))?,
        ])?;
        let (_, rows) = outputs[LOG_PROBS_OUTPUT].try_extract_tensor::<f32>()?;
        log_probs.clear();
        log_probs.extend_from_slice(rows);
        Ok(())
    }
}
