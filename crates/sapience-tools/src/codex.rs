use std::path::Path;

use anyhow::{Result, anyhow, bail};
use async_trait::async_trait;

use crate::codex_apply_patch::apply_patch_tool;
use crate::shared::{
    SearchMatch, build_walker, collect_matches, read_utf8_file, relative_display_path,
    resolve_workspace_path, workspace_root,
};
use crate::{Tool, ToolContext, ToolRegistry, ToolResult, ToolSpec};

/// Lists files within the workspace.
#[derive(Debug, Default)]
pub struct ListFilesTool;

/// Reads a UTF-8 text file from the workspace.
#[derive(Debug, Default)]
pub struct ReadFileTool;

/// Searches literal text within UTF-8 text files in the workspace.
#[derive(Debug, Default)]
pub struct SearchTextTool;

/// Applies a Codex-style file patch within the workspace.
#[derive(Debug, Default)]
pub struct ApplyPatchTool;

#[derive(Debug, serde::Deserialize)]
struct ListFilesInput {
    #[serde(default = "default_path")]
    path: String,
    #[serde(default = "default_recursive")]
    recursive: bool,
    #[serde(default = "default_max_entries_list")]
    max_entries: usize,
}

#[derive(Debug, serde::Deserialize)]
struct ReadFileInput {
    path: String,
}

#[derive(Debug, serde::Deserialize)]
struct SearchTextInput {
    query: String,
    #[serde(default = "default_path")]
    path: String,
    #[serde(default = "default_max_results")]
    max_results: usize,
}

#[derive(Debug, serde::Deserialize)]
struct ApplyPatchInput {
    input: String,
}

fn default_path() -> String {
    ".".to_owned()
}

const fn default_recursive() -> bool {
    true
}

const fn default_max_entries_list() -> usize {
    200
}

const fn default_max_results() -> usize {
    50
}

/// Registers the original Codex-style read-only tools.
pub fn register_codex_read_tools(registry: &mut ToolRegistry) {
    registry.register(ListFilesTool);
    registry.register(ReadFileTool);
    registry.register(SearchTextTool);
}

/// Registers the Codex-style edit tool.
pub fn register_codex_edit_tools(registry: &mut ToolRegistry) {
    registry.register(ApplyPatchTool);
}

#[async_trait]
impl Tool for ListFilesTool {
    fn name(&self) -> &'static str {
        "list_files"
    }

    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: self.name(),
            description: "List files and directories within the workspace.",
            input_schema: serde_json::json!({
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Relative path within the workspace. Defaults to \".\".",
                    },
                    "recursive": {
                        "type": "boolean",
                        "description": "Whether to recurse into subdirectories. Defaults to true.",
                    },
                    "max_entries": {
                        "type": "integer",
                        "minimum": 1,
                        "description": "Maximum number of entries to return. Defaults to 200.",
                    }
                },
                "additionalProperties": false
            }),
        }
    }

    async fn invoke(&self, ctx: ToolContext, input: serde_json::Value) -> Result<ToolResult> {
        let input: ListFilesInput = serde_json::from_value(input)
            .map_err(|error| anyhow!("invalid list_files input: {error}"))?;
        let (resolved_path, relative_path) = resolve_workspace_path(&ctx, &input.path)?;
        if !resolved_path.is_dir() {
            bail!(
                "list_files target is not a directory: {}",
                relative_display_path(&relative_path)
            );
        }

        let workspace_root = workspace_root(&ctx)?;
        let walker = build_walker(&resolved_path, input.recursive);

        let mut entries = Vec::new();
        for entry in walker {
            let entry = entry?;
            let path = entry.path();
            if path == resolved_path {
                continue;
            }

            let relative_entry = path
                .strip_prefix(&workspace_root)
                .map(Path::to_path_buf)
                .map_err(|error| anyhow!(error))?;

            let mut rendered = relative_display_path(&relative_entry);
            if entry
                .file_type()
                .is_some_and(|file_type| file_type.is_dir())
            {
                rendered.push('/');
            }
            entries.push(rendered);

            if entries.len() >= input.max_entries {
                break;
            }
        }

        entries.sort_unstable();
        let output_text = if entries.is_empty() {
            String::new()
        } else {
            entries.join("\n")
        };

        Ok(ToolResult {
            success: true,
            output_text,
            metadata: serde_json::json!({
                "path": relative_display_path(&relative_path),
                "recursive": input.recursive,
                "entries": entries,
                "truncated": entries.len() >= input.max_entries,
            }),
        })
    }
}

#[async_trait]
impl Tool for ReadFileTool {
    fn name(&self) -> &'static str {
        "read_file"
    }

    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: self.name(),
            description: "Read a UTF-8 text file from the workspace.",
            input_schema: serde_json::json!({
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Relative file path within the workspace.",
                    }
                },
                "required": ["path"],
                "additionalProperties": false
            }),
        }
    }

    async fn invoke(&self, ctx: ToolContext, input: serde_json::Value) -> Result<ToolResult> {
        let input: ReadFileInput = serde_json::from_value(input)
            .map_err(|error| anyhow!("invalid read_file input: {error}"))?;
        let (resolved_path, relative_path) = resolve_workspace_path(&ctx, &input.path)?;
        if !resolved_path.is_file() {
            bail!(
                "read_file target is not a file: {}",
                relative_display_path(&relative_path)
            );
        }

        let display_path = relative_display_path(&relative_path);
        let content = read_utf8_file(&resolved_path, &display_path)?;
        let line_count = content.lines().count();
        let output_text = content
            .lines()
            .enumerate()
            .map(|(index, line)| format!("{}: {line}", index + 1))
            .collect::<Vec<_>>()
            .join("\n");

        Ok(ToolResult {
            success: true,
            output_text,
            metadata: serde_json::json!({
                "path": display_path,
                "line_count": line_count,
                "byte_count": content.len(),
            }),
        })
    }
}

#[async_trait]
impl Tool for SearchTextTool {
    fn name(&self) -> &'static str {
        "search_text"
    }

    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: self.name(),
            description: "Search for literal text in UTF-8 workspace files.",
            input_schema: serde_json::json!({
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Literal text to search for.",
                    },
                    "path": {
                        "type": "string",
                        "description": "Relative path within the workspace. Defaults to \".\".",
                    },
                    "max_results": {
                        "type": "integer",
                        "minimum": 1,
                        "description": "Maximum number of matches to return. Defaults to 50.",
                    }
                },
                "required": ["query"],
                "additionalProperties": false
            }),
        }
    }

    async fn invoke(&self, ctx: ToolContext, input: serde_json::Value) -> Result<ToolResult> {
        let input: SearchTextInput = serde_json::from_value(input)
            .map_err(|error| anyhow!("invalid search_text input: {error}"))?;
        if input.query.is_empty() {
            bail!("search_text query must not be empty");
        }

        let (resolved_path, relative_path) = resolve_workspace_path(&ctx, &input.path)?;
        let workspace_root = workspace_root(&ctx)?;
        let mut matches = Vec::<SearchMatch>::new();

        if resolved_path.is_file() {
            collect_matches(
                &workspace_root,
                &resolved_path,
                &input.query,
                input.max_results,
                &mut matches,
            )?;
        } else if resolved_path.is_dir() {
            let walker = build_walker(&resolved_path, true);
            for entry in walker {
                let entry = entry?;
                if !entry
                    .file_type()
                    .is_some_and(|file_type| file_type.is_file())
                {
                    continue;
                }

                collect_matches(
                    &workspace_root,
                    entry.path(),
                    &input.query,
                    input.max_results,
                    &mut matches,
                )?;

                if matches.len() >= input.max_results {
                    break;
                }
            }
        } else {
            bail!(
                "search_text target does not exist: {}",
                relative_display_path(&relative_path)
            );
        }

        let output_text = matches
            .iter()
            .map(|entry| format!("{}:{}:{}", entry.path, entry.line_number, entry.line_text))
            .collect::<Vec<_>>()
            .join("\n");

        Ok(ToolResult {
            success: true,
            output_text,
            metadata: serde_json::json!({
                "path": relative_display_path(&relative_path),
                "query": input.query,
                "matches": matches,
                "truncated": matches.len() >= input.max_results,
            }),
        })
    }
}

#[async_trait]
impl Tool for ApplyPatchTool {
    fn name(&self) -> &'static str {
        "apply_patch"
    }

    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: self.name(),
            description: "Apply a Codex-style multi-file patch inside the workspace.",
            input_schema: serde_json::json!({
                "type": "object",
                "properties": {
                    "input": {
                        "type": "string",
                        "description": "Patch text beginning with *** Begin Patch and ending with *** End Patch.",
                    }
                },
                "required": ["input"],
                "additionalProperties": false
            }),
        }
    }

    async fn invoke(&self, ctx: ToolContext, input: serde_json::Value) -> Result<ToolResult> {
        let input: ApplyPatchInput = serde_json::from_value(input)
            .map_err(|error| anyhow!("invalid apply_patch input: {error}"))?;
        apply_patch_tool(&ctx, &input.input)
    }
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::Path;

    use tempfile::tempdir;

    use super::{ApplyPatchTool, ListFilesTool, ReadFileTool, SearchTextTool};
    use crate::{Tool, ToolContext};

    fn context(root: &Path) -> ToolContext {
        ToolContext::new(root.to_path_buf())
    }

    #[tokio::test]
    async fn list_files_returns_relative_entries_and_respects_gitignore() {
        let tempdir = tempdir().expect("tempdir should be created");
        let root = tempdir.path();
        fs::create_dir(root.join("src")).expect("src dir should be created");
        fs::create_dir(root.join("ignored")).expect("ignored dir should be created");
        fs::write(root.join(".gitignore"), "ignored/\n").expect(".gitignore should be written");
        fs::write(root.join("src/lib.rs"), "pub fn demo() {}\n").expect("file should be written");
        fs::write(root.join("ignored/secret.txt"), "secret\n")
            .expect("ignored file should be written");

        let result = ListFilesTool
            .invoke(context(root), serde_json::json!({}))
            .await
            .expect("list_files should succeed");

        assert!(result.output_text.contains("src/"));
        assert!(result.output_text.contains("src/lib.rs"));
        assert!(!result.output_text.contains("ignored/"));
    }

    #[tokio::test]
    async fn list_files_rejects_workspace_escape() {
        let tempdir = tempdir().expect("tempdir should be created");

        let error = ListFilesTool
            .invoke(
                context(tempdir.path()),
                serde_json::json!({ "path": "../" }),
            )
            .await
            .expect_err("list_files should reject escaping paths");

        assert!(error.to_string().contains("escapes workspace root"));
    }

    #[tokio::test]
    async fn read_file_returns_numbered_lines() {
        let tempdir = tempdir().expect("tempdir should be created");
        let root = tempdir.path();
        fs::create_dir(root.join("src")).expect("src dir should be created");
        fs::write(root.join("src/lib.rs"), "first\nsecond\n").expect("file should be written");

        let result = ReadFileTool
            .invoke(context(root), serde_json::json!({ "path": "src/lib.rs" }))
            .await
            .expect("read_file should succeed");

        assert_eq!(result.output_text, "1: first\n2: second");
        assert_eq!(result.metadata["path"], "src/lib.rs");
        assert_eq!(result.metadata["line_count"], 2);
    }

    #[tokio::test]
    async fn read_file_rejects_directories() {
        let tempdir = tempdir().expect("tempdir should be created");
        let root = tempdir.path();
        fs::create_dir(root.join("src")).expect("src dir should be created");

        let error = ReadFileTool
            .invoke(context(root), serde_json::json!({ "path": "src" }))
            .await
            .expect_err("read_file should reject directories");

        assert!(error.to_string().contains("not a file"));
    }

    #[tokio::test]
    async fn search_text_returns_matches_and_honors_limits() {
        let tempdir = tempdir().expect("tempdir should be created");
        let root = tempdir.path();
        fs::create_dir(root.join("src")).expect("src dir should be created");
        fs::write(root.join("src/lib.rs"), "alpha\nbeta alpha\ngamma alpha\n")
            .expect("file should be written");

        let result = SearchTextTool
            .invoke(
                context(root),
                serde_json::json!({
                    "path": "src",
                    "query": "alpha",
                    "max_results": 2,
                }),
            )
            .await
            .expect("search_text should succeed");

        assert_eq!(
            result.output_text,
            "src/lib.rs:1:alpha\nsrc/lib.rs:2:beta alpha"
        );
        let matches = result.metadata["matches"]
            .as_array()
            .expect("matches should be an array");
        assert_eq!(matches.len(), 2);
        assert_eq!(matches[0]["line_number"], 1);
        assert_eq!(matches[1]["line_number"], 2);
        assert_eq!(result.metadata["truncated"], true);
    }

    #[tokio::test]
    async fn search_text_rejects_workspace_escape() {
        let tempdir = tempdir().expect("tempdir should be created");

        let error = SearchTextTool
            .invoke(
                context(tempdir.path()),
                serde_json::json!({ "path": "../", "query": "alpha" }),
            )
            .await
            .expect_err("search_text should reject escaping paths");

        assert!(error.to_string().contains("escapes workspace root"));
    }

    #[tokio::test]
    async fn apply_patch_adds_updates_moves_and_deletes_files() {
        let tempdir = tempdir().expect("tempdir should be created");
        let root = tempdir.path();
        fs::create_dir(root.join("src")).expect("src dir should be created");
        fs::write(root.join("src/lib.rs"), "alpha\nbeta\ngamma\n")
            .expect("source file should be written");
        fs::write(root.join("obsolete.txt"), "old\n").expect("obsolete file should be written");

        let patch = r"*** Begin Patch
*** Add File: src/new.rs
+pub fn added() {}
*** Update File: src/lib.rs
@@
 alpha
-beta
+beta changed
 gamma
*** Update File: src/new.rs
*** Move to: src/moved.rs
@@
-pub fn added() {}
+pub fn moved() {}
*** Delete File: obsolete.txt
*** End Patch";

        let result = ApplyPatchTool
            .invoke(context(root), serde_json::json!({ "input": patch }))
            .await
            .expect("apply_patch should succeed");

        assert!(result.output_text.contains("add: src/new.rs"));
        assert!(result.output_text.contains("update: src/lib.rs"));
        assert!(
            result
                .output_text
                .contains("move: src/new.rs -> src/moved.rs")
        );
        assert!(result.output_text.contains("delete: obsolete.txt"));
        assert_eq!(
            fs::read_to_string(root.join("src/lib.rs")).expect("updated file should be readable"),
            "alpha\nbeta changed\ngamma\n"
        );
        assert_eq!(
            fs::read_to_string(root.join("src/moved.rs")).expect("moved file should be readable"),
            "pub fn moved() {}\n"
        );
        assert!(!root.join("src/new.rs").exists());
        assert!(!root.join("obsolete.txt").exists());
    }

    #[tokio::test]
    async fn apply_patch_rejects_paths_that_escape_workspace() {
        let tempdir = tempdir().expect("tempdir should be created");
        let patch = r"*** Begin Patch
*** Add File: ../outside.txt
+nope
*** End Patch";

        let error = ApplyPatchTool
            .invoke(
                context(tempdir.path()),
                serde_json::json!({ "input": patch }),
            )
            .await
            .expect_err("apply_patch should reject escaping paths");

        assert!(error.to_string().contains("escapes workspace root"));
    }
}
