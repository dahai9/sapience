//! Tool definitions and routing for sapience.

use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, anyhow, bail};
use async_trait::async_trait;
use ignore::WalkBuilder;

/// Describes a tool that can be exposed to the runtime.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ToolSpec {
    /// Stable tool name used by the runtime and model.
    pub name: &'static str,
    /// Short human-readable description of the tool.
    pub description: &'static str,
    /// JSON Schema describing the accepted input payload.
    pub input_schema: serde_json::Value,
}

/// Shared execution context for tool calls.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ToolContext {
    /// The root directory that tools are allowed to operate within.
    pub workspace_root: PathBuf,
}

/// Normalized tool execution result.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ToolResult {
    /// Whether the tool invocation succeeded.
    pub success: bool,
    /// Textual output intended for downstream consumption.
    pub output_text: String,
    /// Machine-readable metadata for downstream consumers.
    pub metadata: serde_json::Value,
}

/// Defines the common execution contract for tools.
#[async_trait]
pub trait Tool: Send + Sync {
    /// Returns the stable tool name.
    fn name(&self) -> &'static str;

    /// Returns the tool spec advertised to the runtime.
    fn spec(&self) -> ToolSpec;

    /// Executes the tool against the provided JSON input.
    async fn invoke(&self, ctx: ToolContext, input: serde_json::Value) -> Result<ToolResult>;
}

/// Holds the statically registered tool set for the runtime.
#[derive(Default)]
pub struct ToolRegistry {
    tools: Vec<Box<dyn Tool>>,
}

impl ToolRegistry {
    /// Creates an empty tool registry.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers a tool implementation.
    pub fn register<T>(&mut self, tool: T)
    where
        T: Tool + 'static,
    {
        self.tools.push(Box::new(tool));
    }

    /// Returns the full specs of all registered tools.
    #[must_use]
    pub fn specs(&self) -> Vec<ToolSpec> {
        self.tools.iter().map(|tool| tool.spec()).collect()
    }

    /// Invokes a named tool.
    pub async fn invoke(
        &self,
        name: &str,
        ctx: ToolContext,
        input: serde_json::Value,
    ) -> Result<ToolResult> {
        if let Some(tool) = self.tools.iter().find(|tool| tool.name() == name) {
            return tool.invoke(ctx, input).await;
        }

        bail!("unknown tool: {name}");
    }
}

/// Lists files within the workspace.
#[derive(Debug, Default)]
pub struct ListFilesTool;

/// Reads a UTF-8 text file from the workspace.
#[derive(Debug, Default)]
pub struct ReadFileTool;

/// Searches literal text within UTF-8 text files in the workspace.
#[derive(Debug, Default)]
pub struct SearchTextTool;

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

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
struct SearchMatch {
    path: String,
    line_number: usize,
    line_text: String,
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

fn workspace_root(ctx: &ToolContext) -> Result<PathBuf> {
    ctx.workspace_root.canonicalize().with_context(|| {
        format!(
            "failed to resolve workspace root {}",
            ctx.workspace_root.display()
        )
    })
}

fn resolve_workspace_path(ctx: &ToolContext, raw_path: &str) -> Result<(PathBuf, PathBuf)> {
    let workspace_root = workspace_root(ctx)?;
    let input = if raw_path.trim().is_empty() {
        PathBuf::from(".")
    } else {
        PathBuf::from(raw_path)
    };

    if input.is_absolute() {
        bail!("absolute paths are not allowed: {}", input.display());
    }

    let candidate = workspace_root.join(&input);
    let resolved = candidate
        .canonicalize()
        .with_context(|| format!("path does not exist: {}", input.display()))?;

    if !resolved.starts_with(&workspace_root) {
        bail!("path escapes workspace root: {}", input.display());
    }

    let relative = resolved
        .strip_prefix(&workspace_root)
        .map(Path::to_path_buf)
        .expect("resolved path should stay within workspace root");

    Ok((resolved, relative))
}

fn relative_display_path(relative_path: &Path) -> String {
    if relative_path.as_os_str().is_empty() {
        ".".to_owned()
    } else {
        relative_path.to_string_lossy().replace('\\', "/")
    }
}

fn is_utf8_text_file(path: &Path) -> Option<String> {
    fs::read_to_string(path).ok()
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
        let input: ListFilesInput =
            serde_json::from_value(input).context("invalid list_files input")?;
        let (resolved_path, relative_path) = resolve_workspace_path(&ctx, &input.path)?;
        if !resolved_path.is_dir() {
            bail!(
                "list_files target is not a directory: {}",
                relative_display_path(&relative_path)
            );
        }

        let workspace_root = workspace_root(&ctx)?;
        let mut builder = WalkBuilder::new(&resolved_path);
        builder.hidden(false);
        builder.require_git(false);
        builder.max_depth(if input.recursive { None } else { Some(1) });
        let walker = builder.build();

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
        let input: ReadFileInput =
            serde_json::from_value(input).context("invalid read_file input")?;
        let (resolved_path, relative_path) = resolve_workspace_path(&ctx, &input.path)?;
        if !resolved_path.is_file() {
            bail!(
                "read_file target is not a file: {}",
                relative_display_path(&relative_path)
            );
        }

        let content = fs::read_to_string(&resolved_path).with_context(|| {
            format!(
                "failed to read UTF-8 file {}",
                relative_display_path(&relative_path)
            )
        })?;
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
                "path": relative_display_path(&relative_path),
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
        let input: SearchTextInput =
            serde_json::from_value(input).context("invalid search_text input")?;
        if input.query.is_empty() {
            bail!("search_text query must not be empty");
        }

        let (resolved_path, relative_path) = resolve_workspace_path(&ctx, &input.path)?;
        let workspace_root = workspace_root(&ctx)?;
        let mut matches = Vec::new();

        if resolved_path.is_file() {
            collect_matches(
                &workspace_root,
                &resolved_path,
                &input.query,
                input.max_results,
                &mut matches,
            )?;
        } else if resolved_path.is_dir() {
            let mut builder = WalkBuilder::new(&resolved_path);
            builder.hidden(false);
            builder.require_git(false);
            let walker = builder.build();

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

fn collect_matches(
    workspace_root: &Path,
    file_path: &Path,
    query: &str,
    max_results: usize,
    matches: &mut Vec<SearchMatch>,
) -> Result<()> {
    let Some(content) = is_utf8_text_file(file_path) else {
        return Ok(());
    };

    let relative_path = file_path
        .strip_prefix(workspace_root)
        .map(Path::to_path_buf)
        .map_err(|error| anyhow!(error))?;
    let rendered_path = relative_display_path(&relative_path);

    for (line_index, line) in content.lines().enumerate() {
        if line.contains(query) {
            matches.push(SearchMatch {
                path: rendered_path.clone(),
                line_number: line_index + 1,
                line_text: line.to_owned(),
            });

            if matches.len() >= max_results {
                break;
            }
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::Path;

    use super::{ListFilesTool, ReadFileTool, SearchTextTool, Tool, ToolContext};
    use tempfile::tempdir;

    fn context(root: &Path) -> ToolContext {
        ToolContext {
            workspace_root: root.to_path_buf(),
        }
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
}
