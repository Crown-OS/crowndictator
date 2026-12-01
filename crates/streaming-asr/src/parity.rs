//! The reference clip that the export script writes next to the model.

use std::path::Path;

pub struct Fixture {
    pub audio: Vec<f32>,
    pub features: Vec<f32>,
    pub reference: String,
}

impl Fixture {
    /// `None` when no exported model is on this machine.
    pub fn load() -> Option<Self> {
        let directory = crate::model_files::local_directory_for_tests()?.join("parity");
        Some(Self {
            audio: read_floats(&directory.join("audio.f32"))?,
            features: read_floats(&directory.join("features.f32"))?,
            reference: std::fs::read_to_string(directory.join("reference.txt")).ok()?,
        })
    }
}

fn read_floats(path: &Path) -> Option<Vec<f32>> {
    let bytes = std::fs::read(path).ok()?;
    let (chunks, _) = bytes.as_chunks::<4>();
    Some(
        chunks
            .iter()
            .map(|&chunk| f32::from_le_bytes(chunk))
            .collect(),
    )
}
