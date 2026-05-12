use std::fs;

use tempfile::tempdir;

use super::super::{
    FindFileTool, GotoTool, OpenTool, ScrollDownTool, ScrollUpTool, SearchDirTool, SearchFileTool,
};
use super::common::context;
use crate::Tool;

#[tokio::test]
async fn open_then_scroll_preserves_viewer_state() {
    let tempdir = tempdir().expect("tempdir should be created");
    let root = tempdir.path();
    fs::create_dir(root.join("src")).expect("src dir should be created");
    let content = (1..=150)
        .map(|line| format!("line-{line}"))
        .collect::<Vec<_>>()
        .join("\n");
    fs::write(root.join("src/lib.rs"), content).expect("file should be written");

    let ctx = context(root);
    let opened = OpenTool
        .invoke(
            ctx.clone(),
            serde_json::json!({ "path": "src/lib.rs", "line_number": 75 }),
        )
        .await
        .expect("open should succeed");
    assert!(opened.output_text.contains("75: line-75"));
    assert!(
        opened
            .output_text
            .contains("[File: src/lib.rs (150 lines total)]")
    );
    assert_eq!(opened.metadata["start_line"], 25);

    let scrolled = ScrollDownTool
        .invoke(ctx, serde_json::json!({}))
        .await
        .expect("scroll_down should succeed");
    assert!(scrolled.output_text.contains("150: line-150"));
    assert_eq!(scrolled.metadata["start_line"], 51);
}

#[tokio::test]
async fn search_file_defaults_to_current_open_file() {
    let tempdir = tempdir().expect("tempdir should be created");
    let root = tempdir.path();
    fs::create_dir(root.join("src")).expect("src dir should be created");
    fs::write(root.join("src/lib.rs"), "alpha\nbeta alpha\n").expect("file should be written");

    let ctx = context(root);
    OpenTool
        .invoke(ctx.clone(), serde_json::json!({ "path": "src/lib.rs" }))
        .await
        .expect("open should succeed");

    let result = SearchFileTool
        .invoke(ctx, serde_json::json!({ "search_term": "alpha" }))
        .await
        .expect("search_file should succeed");

    assert!(
        result
            .output_text
            .contains("Found 2 matches for \"alpha\" in src/lib.rs:")
    );
    assert!(result.output_text.contains("Line 1:alpha"));
    assert!(result.output_text.contains("Line 2:beta alpha"));
    assert!(!result.output_text.contains("src/lib.rs:1:alpha"));
}

#[tokio::test]
async fn search_dir_defaults_to_current_directory_from_open_file() {
    let tempdir = tempdir().expect("tempdir should be created");
    let root = tempdir.path();
    fs::create_dir_all(root.join("crates/demo/src")).expect("tree should be created");
    fs::write(
        root.join("crates/demo/src/lib.rs"),
        "needle\nneedle again\n",
    )
    .expect("file should be written");
    fs::write(root.join("crates/demo/src/mod.rs"), "needle\n").expect("file should be written");
    fs::write(root.join("README.md"), "needle\n").expect("readme should be written");

    let ctx = context(root);
    OpenTool
        .invoke(
            ctx.clone(),
            serde_json::json!({ "path": "crates/demo/src/lib.rs" }),
        )
        .await
        .expect("open should succeed");

    let result = SearchDirTool
        .invoke(ctx, serde_json::json!({ "search_term": "needle" }))
        .await
        .expect("search_dir should succeed");

    assert!(
        result
            .output_text
            .contains("crates/demo/src/lib.rs (2 matches)")
    );
    assert!(
        result
            .output_text
            .contains("crates/demo/src/mod.rs (1 matches)")
    );
    assert!(!result.output_text.contains("README.md"));
    assert!(!result.output_text.contains(":1:needle"));
    let files = result.metadata["files"]
        .as_array()
        .expect("files should be an array");
    assert_eq!(files.len(), 2);
    assert_eq!(files[0]["path"], "crates/demo/src/lib.rs");
    assert_eq!(files[0]["match_count"], 2);
    assert_eq!(files[1]["path"], "crates/demo/src/mod.rs");
    assert_eq!(files[1]["match_count"], 1);
}

#[tokio::test]
async fn search_dir_does_not_trip_limit_for_many_hits_in_one_file() {
    let tempdir = tempdir().expect("tempdir should be created");
    let root = tempdir.path();
    fs::create_dir(root.join("src")).expect("src dir should be created");
    let repeated = std::iter::repeat_n("needle", 75)
        .collect::<Vec<_>>()
        .join("\n");
    fs::write(root.join("src/lib.rs"), repeated).expect("file should be written");

    let result = SearchDirTool
        .invoke(
            context(root),
            serde_json::json!({ "search_term": "needle", "dir": "src" }),
        )
        .await
        .expect("search_dir should succeed");

    assert_eq!(result.metadata["too_many_matches"], false);
    assert_eq!(result.metadata["match_count"], 75);
    let files = result.metadata["files"]
        .as_array()
        .expect("files should be an array");
    assert_eq!(files.len(), 1);
    assert_eq!(files[0]["path"], "src/lib.rs");
    assert_eq!(files[0]["match_count"], 75);
}

#[tokio::test]
async fn find_file_caps_large_result_sets() {
    let tempdir = tempdir().expect("tempdir should be created");
    let root = tempdir.path();
    for index in 0..55 {
        let dir = root.join(format!("pkg-{index}"));
        fs::create_dir(&dir).expect("dir should be created");
        fs::write(dir.join("target.rs"), "fn main() {}\n").expect("file should be written");
    }

    let result = FindFileTool
        .invoke(
            context(root),
            serde_json::json!({ "file_name": "target.rs", "dir": "." }),
        )
        .await
        .expect("find_file should succeed");

    assert!(result.output_text.contains("Narrow your search"));
    assert_eq!(result.metadata["too_many_matches"], true);
}

#[tokio::test]
async fn goto_and_scroll_up_require_an_open_file() {
    let tempdir = tempdir().expect("tempdir should be created");
    let ctx = context(tempdir.path());

    let goto_error = GotoTool
        .invoke(ctx.clone(), serde_json::json!({ "line_number": 10 }))
        .await
        .expect_err("goto should fail without an open file");
    assert!(goto_error.to_string().contains("open file"));

    let scroll_error = ScrollUpTool
        .invoke(ctx, serde_json::json!({}))
        .await
        .expect_err("scroll_up should fail without an open file");
    assert!(scroll_error.to_string().contains("open file"));
}

#[tokio::test]
async fn goto_centers_requested_line_when_possible() {
    let tempdir = tempdir().expect("tempdir should be created");
    let root = tempdir.path();
    fs::create_dir(root.join("src")).expect("src dir should be created");
    let content = (1..=220)
        .map(|line| format!("line-{line}"))
        .collect::<Vec<_>>()
        .join("\n");
    fs::write(root.join("src/lib.rs"), content).expect("file should be written");

    let ctx = context(root);
    OpenTool
        .invoke(ctx.clone(), serde_json::json!({ "path": "src/lib.rs" }))
        .await
        .expect("open should succeed");

    let result = GotoTool
        .invoke(ctx, serde_json::json!({ "line_number": 150 }))
        .await
        .expect("goto should succeed");

    assert_eq!(result.metadata["start_line"], 100);
    assert!(result.output_text.contains("150: line-150"));
    assert!(result.output_text.contains("(99 lines above)"));
}
