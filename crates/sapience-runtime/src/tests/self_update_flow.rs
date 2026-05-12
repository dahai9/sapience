use std::fs;
use std::path::Path;

use sapience_model::ModelEvent;
use sapience_protocol::{SessionId, ToolCall, ToolCallId, TurnEvent};
use sapience_tools::{ToolRegistry, register_self_modify_tools};
use tempfile::tempdir;

use super::common::{ScriptedModelClient, collect_session_events};
use crate::Runtime;

#[tokio::test]
async fn runtime_self_update_prompt_can_drive_self_modify_patch() {
    let tempdir = tempdir().expect("tempdir should be created");
    write_minimal_sapience_workspace(tempdir.path());

    let patch = "*** Begin Patch\n*** Update File: crates/sapience-runtime/src/lib.rs\n@@\n-pub fn marker() -> &'static str { \"before\" }\n+pub fn marker() -> &'static str { \"after\" }\n*** End Patch\n";
    let model = ScriptedModelClient::new(vec![
        vec![ModelEvent::ToolCallRequested(ToolCall {
            id: ToolCallId("call_self_modify_1".to_owned()),
            tool_name: "self_modify".to_owned(),
            input: serde_json::json!({
                "action": "apply_and_test",
                "patch": patch,
                "run_tests": true,
            }),
        })],
        vec![ModelEvent::Completed("patched".to_owned())],
    ]);
    let mut tools = ToolRegistry::new();
    register_self_modify_tools(&mut tools);
    let runtime = Runtime::new(model, tools, tempdir.path().to_path_buf());
    let session = runtime.start_session(SessionId("self-update-cycle".to_owned()));
    session
        .set_self_update_prompt(Some(
            "Use `self_modify` to patch Sapience source.".to_owned(),
        ))
        .expect("self-update prompt should be set");

    let events = collect_session_events(&session, "implement the active self-update").await;

    assert!(
        matches!(events.last(), Some(TurnEvent::TurnCompleted { output, .. }) if output == "patched")
    );
    assert!(events.iter().any(|event| matches!(
        event,
        TurnEvent::ToolCallFinished { result, .. }
            if result.tool_name == "self_modify"
                && result.success
                && result.metadata["tests_passed"] == true
    )));
    assert!(
        fs::read_to_string(tempdir.path().join("crates/sapience-runtime/src/lib.rs"))
            .expect("patched file should be readable")
            .contains("\"after\"")
    );
}

fn write_minimal_sapience_workspace(root: &Path) {
    fs::create_dir_all(root.join("crates/sapience-runtime/src"))
        .expect("runtime source dir should be created");
    fs::create_dir_all(root.join(".cargo")).expect("cargo config dir should be created");
    fs::write(
        root.join(".cargo/config.toml"),
        "[build]\ntarget-dir = \"target\"\n",
    )
    .expect("cargo config should be written");
    fs::write(
        root.join("Cargo.toml"),
        "[workspace]\nmembers = [\"crates/sapience-runtime\"]\nresolver = \"3\"\n",
    )
    .expect("workspace manifest should be written");
    fs::write(
        root.join("crates/sapience-runtime/Cargo.toml"),
        "[package]\nname = \"sapience-runtime-fixture\"\nversion = \"0.0.0\"\nedition = \"2024\"\n",
    )
    .expect("runtime manifest should be written");
    fs::write(
        root.join("crates/sapience-runtime/src/lib.rs"),
        "pub fn marker() -> &'static str { \"before\" }\n",
    )
    .expect("runtime source file should be written");
}
