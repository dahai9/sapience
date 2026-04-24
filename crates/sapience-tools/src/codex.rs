use std::fs;
use std::path::Path;

use anyhow::{Result, anyhow, bail};
use async_trait::async_trait;

use crate::shared::{
    SearchMatch, build_walker, collect_matches, read_utf8_file, relative_display_path,
    resolve_new_workspace_path, resolve_workspace_path, workspace_root,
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
        let operations = parse_patch(&input.input)?;
        if operations.is_empty() {
            bail!("apply_patch requires at least one file operation");
        }

        let mut changed_files = Vec::new();
        for operation in operations {
            changed_files.push(apply_patch_operation(&ctx, operation)?);
        }

        let rendered_files = changed_files
            .iter()
            .map(|entry| {
                let action = entry["action"].as_str().expect("action should be a string");
                let path = entry["path"].as_str().expect("path should be a string");
                entry["move_to"].as_str().map_or_else(
                    || format!("{action}: {path}"),
                    |move_to| format!("{action}: {path} -> {move_to}"),
                )
            })
            .collect::<Vec<_>>();

        Ok(ToolResult {
            success: true,
            output_text: format!("Patch applied successfully.\n{}", rendered_files.join("\n")),
            metadata: serde_json::json!({
                "changed_files": changed_files,
            }),
        })
    }
}

fn apply_patch_operation(
    ctx: &ToolContext,
    operation: PatchOperation,
) -> Result<serde_json::Value> {
    match operation {
        PatchOperation::Add { path, lines } => apply_add_file(ctx, &path, &lines),
        PatchOperation::Delete { path } => apply_delete_file(ctx, &path),
        PatchOperation::Update {
            path,
            move_to,
            hunks,
        } => apply_update_file(ctx, &path, move_to.as_deref(), &hunks),
    }
}

fn apply_add_file(ctx: &ToolContext, path: &str, lines: &[String]) -> Result<serde_json::Value> {
    let (resolved_path, relative_path) = resolve_new_workspace_path(ctx, path)?;
    if resolved_path.exists() {
        bail!(
            "add file target already exists: {}",
            relative_display_path(&relative_path)
        );
    }
    create_parent_dir(&resolved_path, &relative_path)?;
    fs::write(&resolved_path, render_patch_lines(lines)).map_err(|error| {
        anyhow!(
            "failed to add file {}: {error}",
            relative_display_path(&relative_path)
        )
    })?;

    Ok(serde_json::json!({
        "action": "add",
        "path": relative_display_path(&relative_path),
    }))
}

fn apply_delete_file(ctx: &ToolContext, path: &str) -> Result<serde_json::Value> {
    let (resolved_path, relative_path) = resolve_workspace_path(ctx, path)?;
    if !resolved_path.is_file() {
        bail!(
            "delete file target is not a file: {}",
            relative_display_path(&relative_path)
        );
    }
    fs::remove_file(&resolved_path).map_err(|error| {
        anyhow!(
            "failed to delete file {}: {error}",
            relative_display_path(&relative_path)
        )
    })?;

    Ok(serde_json::json!({
        "action": "delete",
        "path": relative_display_path(&relative_path),
    }))
}

fn apply_update_file(
    ctx: &ToolContext,
    path: &str,
    move_to: Option<&str>,
    hunks: &[PatchHunk],
) -> Result<serde_json::Value> {
    let (resolved_path, relative_path) = resolve_workspace_path(ctx, path)?;
    if !resolved_path.is_file() {
        bail!(
            "update file target is not a file: {}",
            relative_display_path(&relative_path)
        );
    }

    let display_path = relative_display_path(&relative_path);
    let original = read_utf8_file(&resolved_path, &display_path)?;
    let updated = apply_update_hunks(&display_path, &original, hunks)?;

    if let Some(move_to) = move_to {
        return move_updated_file(ctx, &resolved_path, &display_path, move_to, updated);
    }

    fs::write(&resolved_path, updated)
        .map_err(|error| anyhow!("failed to update file {display_path}: {error}"))?;
    Ok(serde_json::json!({
        "action": "update",
        "path": display_path,
    }))
}

fn move_updated_file(
    ctx: &ToolContext,
    source_path: &Path,
    source_display: &str,
    move_to: &str,
    content: String,
) -> Result<serde_json::Value> {
    let (target_path, target_relative) = resolve_new_workspace_path(ctx, move_to)?;
    if target_path.exists() {
        bail!(
            "move target already exists: {}",
            relative_display_path(&target_relative)
        );
    }
    create_parent_dir(&target_path, &target_relative)?;
    fs::write(&target_path, content).map_err(|error| {
        anyhow!(
            "failed to write moved file {}: {error}",
            relative_display_path(&target_relative)
        )
    })?;
    fs::remove_file(source_path)
        .map_err(|error| anyhow!("failed to remove moved source {source_display}: {error}"))?;

    Ok(serde_json::json!({
        "action": "move",
        "path": source_display,
        "move_to": relative_display_path(&target_relative),
    }))
}

fn create_parent_dir(path: &Path, relative_path: &Path) -> Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|error| {
            anyhow!(
                "failed to create parent directory for {}: {error}",
                relative_display_path(relative_path)
            )
        })?;
    }
    Ok(())
}

#[derive(Debug, Eq, PartialEq)]
enum PatchOperation {
    Add {
        path: String,
        lines: Vec<String>,
    },
    Delete {
        path: String,
    },
    Update {
        path: String,
        move_to: Option<String>,
        hunks: Vec<PatchHunk>,
    },
}

#[derive(Debug, Eq, PartialEq)]
struct PatchHunk {
    lines: Vec<PatchLine>,
}

#[derive(Debug, Eq, PartialEq)]
enum PatchLine {
    Context(String),
    Delete(String),
    Add(String),
}

fn parse_patch(input: &str) -> Result<Vec<PatchOperation>> {
    let lines = input.lines().collect::<Vec<_>>();
    if lines.first() != Some(&"*** Begin Patch") {
        bail!("apply_patch input must start with *** Begin Patch");
    }
    if lines.last() != Some(&"*** End Patch") {
        bail!("apply_patch input must end with *** End Patch");
    }

    let mut operations = Vec::new();
    let mut index = 1;
    while index < lines.len() - 1 {
        let line = lines[index];
        if let Some(path) = line.strip_prefix("*** Add File: ") {
            index += 1;
            let mut added_lines = Vec::new();
            while index < lines.len() - 1 && !is_file_operation_header(lines[index]) {
                let Some(content) = lines[index].strip_prefix('+') else {
                    bail!("add file lines must start with +");
                };
                added_lines.push(content.to_owned());
                index += 1;
            }
            operations.push(PatchOperation::Add {
                path: path.to_owned(),
                lines: added_lines,
            });
        } else if let Some(path) = line.strip_prefix("*** Delete File: ") {
            operations.push(PatchOperation::Delete {
                path: path.to_owned(),
            });
            index += 1;
        } else if let Some(path) = line.strip_prefix("*** Update File: ") {
            index += 1;
            let mut move_to = None;
            if index < lines.len() - 1
                && let Some(target) = lines[index].strip_prefix("*** Move to: ")
            {
                move_to = Some(target.to_owned());
                index += 1;
            }

            let mut hunks = Vec::new();
            while index < lines.len() - 1 && !is_file_operation_header(lines[index]) {
                if !lines[index].starts_with("@@") {
                    bail!("update hunks must start with @@");
                }
                index += 1;
                let mut hunk_lines = Vec::new();
                while index < lines.len() - 1
                    && !lines[index].starts_with("@@")
                    && !is_file_operation_header(lines[index])
                {
                    match lines[index] {
                        "*** End of File" => {}
                        hunk_line => {
                            if hunk_line.is_empty() {
                                bail!("update hunk lines must start with space, -, or +");
                            }
                            let (prefix, text) = hunk_line.split_at(1);
                            let patch_line = match prefix {
                                " " => PatchLine::Context(text.to_owned()),
                                "-" => PatchLine::Delete(text.to_owned()),
                                "+" => PatchLine::Add(text.to_owned()),
                                _ => bail!("update hunk lines must start with space, -, or +"),
                            };
                            hunk_lines.push(patch_line);
                        }
                    }
                    index += 1;
                }
                hunks.push(PatchHunk { lines: hunk_lines });
            }

            operations.push(PatchOperation::Update {
                path: path.to_owned(),
                move_to,
                hunks,
            });
        } else {
            bail!("unsupported patch operation: {line}");
        }
    }

    Ok(operations)
}

fn is_file_operation_header(line: &str) -> bool {
    line.starts_with("*** Add File: ")
        || line.starts_with("*** Delete File: ")
        || line.starts_with("*** Update File: ")
}

fn render_patch_lines(lines: &[String]) -> String {
    if lines.is_empty() {
        String::new()
    } else {
        format!("{}\n", lines.join("\n"))
    }
}

fn apply_update_hunks(path: &str, original: &str, hunks: &[PatchHunk]) -> Result<String> {
    let mut lines = split_edit_lines(original);
    let had_final_newline = original.ends_with('\n');
    let mut search_start = 0;

    for hunk in hunks {
        let old_lines = hunk
            .lines
            .iter()
            .filter_map(|line| match line {
                PatchLine::Context(text) | PatchLine::Delete(text) => Some(text.clone()),
                PatchLine::Add(_) => None,
            })
            .collect::<Vec<_>>();
        let new_lines = hunk
            .lines
            .iter()
            .filter_map(|line| match line {
                PatchLine::Context(text) | PatchLine::Add(text) => Some(text.clone()),
                PatchLine::Delete(_) => None,
            })
            .collect::<Vec<_>>();

        let Some(position) = find_subsequence(&lines, &old_lines, search_start) else {
            bail!("failed to locate update hunk in {path}");
        };
        lines.splice(position..position + old_lines.len(), new_lines.clone());
        search_start = position + new_lines.len();
    }

    Ok(join_edit_lines(&lines, had_final_newline))
}

fn split_edit_lines(content: &str) -> Vec<String> {
    if content.is_empty() {
        return Vec::new();
    }

    let mut lines = content
        .split('\n')
        .map(std::borrow::ToOwned::to_owned)
        .collect::<Vec<_>>();
    if content.ends_with('\n') {
        lines.pop();
    }
    lines
}

fn join_edit_lines(lines: &[String], final_newline: bool) -> String {
    let mut content = lines.join("\n");
    if final_newline && !content.is_empty() {
        content.push('\n');
    }
    content
}

fn find_subsequence(lines: &[String], needle: &[String], start: usize) -> Option<usize> {
    if needle.is_empty() {
        return Some(start.min(lines.len()));
    }
    if needle.len() > lines.len() || start > lines.len() - needle.len() {
        return None;
    }

    (start..=lines.len() - needle.len())
        .find(|position| lines[*position..*position + needle.len()] == *needle)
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
