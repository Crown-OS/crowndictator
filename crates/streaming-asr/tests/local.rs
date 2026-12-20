use std::process::Command;
use streaming_asr::{AsrError, StreamingRecognizer};

#[test]
fn offline_missing_or_malformed_export() -> Result<(), Box<dyn std::error::Error>> {
    if let Some(mode) = std::env::var_os("ASR_LOCAL_TEST_MODE") {
        let start = std::time::Instant::now();
        for _ in 0..1000 {
            let result = StreamingRecognizer::load_local(false);
            if mode == "missing" {
                assert!(matches!(result, Err(AsrError::Model(_))));
            } else {
                assert!(matches!(result, Err(AsrError::Config { .. })));
            }
        }
        eprintln!("{mode:?} 1000 refusals {:?}", start.elapsed());
        return Ok(());
    }
    let root = std::env::temp_dir().join(format!("asr-local-{}", std::process::id()));
    std::fs::create_dir(&root)?;
    for mode in ["missing", "malformed"] {
        if mode == "malformed" {
            std::fs::write(root.join("config.json"), b"{")?;
        }
        let result = Command::new(std::env::current_exe()?)
            .arg("--nocapture")
            .env("ASR_LOCAL_TEST_MODE", mode)
            .env("CROWNDICTATOR_MODEL_DIR", &root)
            .env("HF_HOME", root.join("hub"))
            .status()?;
        assert!(result.success());
        assert!(!root.join("hub").exists());
    }
    std::fs::remove_dir_all(root)?;
    Ok(())
}
