use std::fs;
use std::path::Path;

use tempfile::tempdir;

use super::super::SelfModifyTool;
use crate::{Tool, ToolContext};

fn context(root: &Path) -> ToolContext {
    ToolContext::new(root.to_path_buf())
}

#[tokio::test]
async fn read_source_returns_numbered_lines() {
    let tempdir = tempdir().expect("tempdir should be created");
    let root = tempdir.path();
    fs::create_dir_all(root.join("crates/sapience-runtime/src")).expect("dirs should be created");
    fs::write(
        root.join("crates/sapience-runtime/src/lib.rs"),
        "pub fn hello() {}\n",
    )
    .expect("file should be written");

    let result = SelfModifyTool
        .invoke(
            context(root),
            serde_json::json!({
                "action": "read_source",
                "path": "crates/sapience-runtime/src/lib.rs",
            }),
        )
        .await
        .expect("read_source should succeed");

    assert!(result.success);
    assert_eq!(result.output_text, "1: pub fn hello() {}");
}

#[tokio::test]
async fn list_sources_returns_matching_files() {
    let tempdir = tempdir().expect("tempdir should be created");
    let root = tempdir.path();
    fs::create_dir_all(root.join("crates/sapience-runtime/src")).expect("dirs should be created");
    fs::write(
        root.join("crates/sapience-runtime/src/lib.rs"),
        "// runtime",
    )
    .expect("file should be written");
    fs::write(
        root.join("crates/sapience-runtime/src/self_update.rs"),
        "// self update",
    )
    .expect("file should be written");

    let result = SelfModifyTool
        .invoke(
            context(root),
            serde_json::json!({
                "action": "list_sources",
                "directory": "crates/sapience-runtime/src",
                "pattern": "self",
            }),
        )
        .await
        .expect("list_sources should succeed");

    assert!(result.success);
    assert!(result.output_text.contains("self_update.rs"));
    assert!(!result.output_text.contains("lib.rs"));
}

#[tokio::test]
async fn list_sources_searches_all_sapience_dirs_by_default() {
    let tempdir = tempdir().expect("tempdir should be created");
    let root = tempdir.path();
    fs::create_dir_all(root.join("crates/sapience-tools/src")).expect("dirs should be created");
    fs::write(root.join("crates/sapience-tools/src/lib.rs"), "// tools")
        .expect("file should be written");

    let result = SelfModifyTool
        .invoke(
            context(root),
            serde_json::json!({
                "action": "list_sources",
            }),
        )
        .await
        .expect("list_sources should succeed");

    assert!(result.success);
    assert!(result.output_text.contains("lib.rs"));
}

#[tokio::test]
async fn read_source_rejects_nonexistent_file() {
    let tempdir = tempdir().expect("tempdir should be created");

    let error = SelfModifyTool
        .invoke(
            context(tempdir.path()),
            serde_json::json!({
                "action": "read_source",
                "path": "crates/sapience-runtime/src/missing.rs",
            }),
        )
        .await
        .expect_err("missing file should fail");

    assert!(
        error.to_string().contains("does not exist") || error.to_string().contains("not a file")
    );
}

#[tokio::test]
async fn validate_patch_rejects_empty_patch() {
    let tempdir = tempdir().expect("tempdir should be created");

    let error = SelfModifyTool
        .invoke(
            context(tempdir.path()),
            serde_json::json!({
                "action": "validate_patch",
                "patch": "",
            }),
        )
        .await
        .expect_err("empty patch should fail");

    assert!(error.to_string().contains("must not be empty"));
}

#[tokio::test]
async fn apply_and_test_rejects_skipping_tests() {
    let tempdir = tempdir().expect("tempdir should be created");

    let error = SelfModifyTool
        .invoke(
            context(tempdir.path()),
            serde_json::json!({
                "action": "apply_and_test",
                "patch": "*** Begin Patch\n*** Add File: crates/sapience-runtime/src/new.rs\n+pub fn new() {}\n*** End Patch\n",
                "run_tests": false,
            }),
        )
        .await
        .expect_err("self-updates must not skip tests");

    assert!(error.to_string().contains("must run tests"));
}
