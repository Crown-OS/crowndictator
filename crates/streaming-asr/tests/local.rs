use std::process::Command;
use streaming_asr::{AsrError, ModelId, StreamingRecognizer};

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
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir(&root)?;
    for mode in ["missing", "malformed"] {
        if mode == "malformed" {
            std::fs::write(root.join("config.json"), b"{")?;
        }
        let result = Command::new(std::env::current_exe()?)
            .arg("--exact")
            .arg("offline_missing_or_malformed_export")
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

#[test]
fn offline_parakeet_missing_or_malformed_export() -> Result<(), Box<dyn std::error::Error>> {
    if let Some(mode) = std::env::var_os("ASR_LOCAL_PARAKEET_TEST_MODE") {
        let result = StreamingRecognizer::load_local_model(ModelId::ParakeetRealtime120M, false);
        match mode.to_string_lossy().as_ref() {
            "missing" | "missing_vocab" | "empty_vocab" | "nemotron_only" => {
                assert!(
                    matches!(result, Err(AsrError::Model(_))),
                    "unexpected result for {mode:?}: {}",
                    result.err().map(|e| e.to_string()).unwrap_or_default()
                );
            }
            "malformed_onnx" => {
                assert!(
                    matches!(result, Err(AsrError::Onnx(_))),
                    "unexpected result for malformed_onnx: {}",
                    result.err().map(|e| e.to_string()).unwrap_or_default()
                );
            }
            other => panic!("unexpected mode: {other}"),
        }
        return Ok(());
    }

    let root = std::env::temp_dir().join(format!("asr-local-parakeet-{}", std::process::id()));
    for mode in [
        "missing",
        "nemotron_only",
        "missing_vocab",
        "empty_vocab",
        "malformed_onnx",
    ] {
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root)?;
        match mode {
            "missing" => {}
            "nemotron_only" => {
                std::fs::write(root.join("config.json"), b"{}")?;
                std::fs::write(root.join("vocab.txt"), b"<unk> 0\n")?;
            }
            "missing_vocab" => {
                std::fs::write(
                    root.join("parakeet_realtime_eou_120m.int8.onnx"),
                    b"not onnx",
                )?;
            }
            "empty_vocab" => {
                std::fs::write(
                    root.join("parakeet_realtime_eou_120m.int8.onnx"),
                    b"not onnx",
                )?;
                std::fs::write(root.join("vocab.txt"), b"")?;
            }
            "malformed_onnx" => {
                std::fs::write(
                    root.join("parakeet_realtime_eou_120m.int8.onnx"),
                    b"not onnx",
                )?;
                std::fs::write(root.join("vocab.txt"), b"<unk>\n")?;
            }
            _ => unreachable!(),
        }
        let result = Command::new(std::env::current_exe()?)
            .arg("--exact")
            .arg("offline_parakeet_missing_or_malformed_export")
            .arg("--nocapture")
            .env("ASR_LOCAL_PARAKEET_TEST_MODE", mode)
            .env("CROWNDICTATOR_MODEL_DIR", &root)
            .env("HF_HOME", root.join("hub"))
            .status()?;
        assert!(result.success(), "child test failed for {mode}");
        assert!(!root.join("hub").exists(), "hub touched for {mode}");
    }
    let _ = std::fs::remove_dir_all(&root);
    Ok(())
}
