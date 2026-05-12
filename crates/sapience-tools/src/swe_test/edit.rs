use std::fs;

use tempfile::tempdir;

use super::super::{EditTool, OpenTool};
use super::common::context;
use crate::Tool;

#[tokio::test]
async fn edit_replaces_line_range_in_current_open_file_and_rerenders() {
    let tempdir = tempdir().expect("tempdir should be created");
    let root = tempdir.path();
    fs::create_dir(root.join("src")).expect("src dir should be created");
    fs::write(root.join("src/lib.rs"), "first\nsecond\nthird\n").expect("file should be written");

    let ctx = context(root);
    OpenTool
        .invoke(ctx.clone(), serde_json::json!({ "path": "src/lib.rs" }))
        .await
        .expect("open should succeed");

    let result = EditTool
        .invoke(
            ctx,
            serde_json::json!({
                "start_line": 2,
                "end_line": 2,
                "replacement": "inserted-a\ninserted-b",
            }),
        )
        .await
        .expect("edit should succeed");

    assert!(result.output_text.contains("2: inserted-a"));
    assert!(result.output_text.contains("3: inserted-b"));
    assert_eq!(
        fs::read_to_string(root.join("src/lib.rs")).expect("edited file should be readable"),
        "first\ninserted-a\ninserted-b\nthird\n"
    );
    assert_eq!(result.metadata["path"], "src/lib.rs");
}

#[tokio::test]
async fn edit_replaces_line_range_in_explicit_path_without_open_file() {
    let tempdir = tempdir().expect("tempdir should be created");
    let root = tempdir.path();
    fs::create_dir(root.join("src")).expect("src dir should be created");
    fs::write(root.join("src/lib.rs"), "first\nsecond\nthird\n").expect("file should be written");

    let result = EditTool
        .invoke(
            context(root),
            serde_json::json!({
                "path": "src/lib.rs",
                "start_line": 2,
                "end_line": 2,
                "replacement": "inserted",
            }),
        )
        .await
        .expect("edit should succeed");

    assert!(result.output_text.contains("2: inserted"));
    assert_eq!(
        fs::read_to_string(root.join("src/lib.rs")).expect("edited file should be readable"),
        "first\ninserted\nthird\n"
    );
    assert_eq!(result.metadata["path"], "src/lib.rs");
}

#[tokio::test]
async fn edit_creates_missing_file_with_insert_range() {
    let tempdir = tempdir().expect("tempdir should be created");
    let root = tempdir.path();

    let result = EditTool
        .invoke(
            context(root),
            serde_json::json!({
                "path": "kmp.py",
                "start_line": 1,
                "end_line": 0,
                "replacement": "def kmp_search(text, pattern):\n    return []\n",
            }),
        )
        .await
        .expect("edit should create the missing file");

    assert!(
        result
            .output_text
            .contains("1: def kmp_search(text, pattern):")
    );
    assert_eq!(
        fs::read_to_string(root.join("kmp.py")).expect("created file should be readable"),
        "def kmp_search(text, pattern):\n    return []\n"
    );
    assert_eq!(result.metadata["path"], "kmp.py");
}

#[tokio::test]
async fn edit_requires_valid_line_range() {
    let tempdir = tempdir().expect("tempdir should be created");
    let root = tempdir.path();
    fs::write(root.join("file.txt"), "only\n").expect("file should be written");

    let ctx = context(root);
    OpenTool
        .invoke(ctx.clone(), serde_json::json!({ "path": "file.txt" }))
        .await
        .expect("open should succeed");

    let error = EditTool
        .invoke(
            ctx,
            serde_json::json!({
                "start_line": 2,
                "end_line": 2,
                "replacement": "nope",
            }),
        )
        .await
        .expect_err("edit should reject out-of-range edits");

    assert!(error.to_string().contains("exceeds file length"));
}
