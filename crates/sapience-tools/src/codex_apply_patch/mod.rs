mod action;
mod apply;
mod invocation;
mod parser;
mod seek_sequence;

use anyhow::Result;

use crate::{ToolContext, ToolResult};

pub fn apply_patch_tool(ctx: &ToolContext, input: &str) -> Result<ToolResult> {
    let invocation = invocation::parse_invocation(input)?;
    let hunks = parser::parse_patch_lenient(&invocation.patch)?;
    let action = action::preverify_patch(ctx, invocation, hunks)?;
    let action_metadata = action::action_metadata(&action);
    let changed_files = apply::apply_action(&action)?;
    let rendered_files = changed_files
        .iter()
        .map(apply::AppliedFileChange::summary)
        .collect::<Vec<_>>();

    Ok(ToolResult {
        success: true,
        output_text: format!("Patch applied successfully.\n{}", rendered_files.join("\n")),
        metadata: serde_json::json!({
            "action": action_metadata,
            "changed_files": changed_files,
        }),
    })
}

#[cfg(test)]
mod tests {
    use std::fs;

    use tempfile::tempdir;

    use super::apply_patch_tool;
    use crate::ToolContext;

    #[test]
    fn apply_patch_supports_context_eof_and_fuzzy_matching() {
        let tempdir = tempdir().expect("tempdir should be created");
        let root = tempdir.path();
        fs::create_dir(root.join("src")).expect("src dir should be created");
        fs::write(
            root.join("src/lib.rs"),
            "fn main() {\n    println!(\"old\");   \n}\n",
        )
        .expect("file should be written");

        let patch = r#"*** Begin Patch
*** Update File: src/lib.rs
@@ fn main() {
-    println!(“old”);
+    println!("new");
*** End of File
*** End Patch"#;

        apply_patch_tool(&ToolContext::new(root.to_path_buf()), patch).expect("patch should apply");

        assert_eq!(
            fs::read_to_string(root.join("src/lib.rs")).expect("file should be readable"),
            "fn main() {\n    println!(\"new\");\n}\n"
        );
    }

    #[test]
    fn apply_patch_supports_heredoc_invocation_with_cd() {
        let tempdir = tempdir().expect("tempdir should be created");
        let root = tempdir.path();
        fs::create_dir_all(root.join("crates/demo")).expect("dir should be created");

        let input = r"cd crates/demo && apply_patch <<'PATCH'
*** Begin Patch
*** Add File: src/lib.rs
+pub fn demo() {}
*** End Patch
PATCH";

        let result = apply_patch_tool(&ToolContext::new(root.to_path_buf()), input)
            .expect("patch should apply");

        assert!(result.output_text.contains("add: crates/demo/src/lib.rs"));
        assert_eq!(
            fs::read_to_string(root.join("crates/demo/src/lib.rs"))
                .expect("file should be readable"),
            "pub fn demo() {}\n"
        );
    }

    #[test]
    fn apply_patch_reports_action_metadata_and_diff() {
        let tempdir = tempdir().expect("tempdir should be created");
        let root = tempdir.path();
        fs::write(root.join("lib.rs"), "old\n").expect("file should be written");

        let result = apply_patch_tool(
            &ToolContext::new(root.to_path_buf()),
            "*** Begin Patch\n*** Update File: lib.rs\n@@\n-old\n+new\n*** End Patch",
        )
        .expect("patch should apply");

        let changes = result.metadata["action"]["changes"]
            .as_array()
            .expect("changes should be an array");
        assert_eq!(changes[0]["action"], "update");
        assert_eq!(changes[0]["path"], "lib.rs");
        assert!(
            changes[0]["unified_diff"]
                .as_str()
                .expect("diff should be a string")
                .contains("-old\n+new")
        );
    }
}
