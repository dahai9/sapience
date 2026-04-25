use std::collections::BTreeMap;
use std::ffi::OsStr;
use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Result, anyhow, bail};
use async_trait::async_trait;

use crate::shared::{
    SWE_MAX_MATCHES, SWE_VIEW_WINDOW_SIZE, SearchMatch, build_walker, collect_matches,
    read_utf8_file, relative_display_path, resolve_workspace_path, workspace_root,
};
use crate::{ListFilesTool, OpenFileState, Tool, ToolContext, ToolRegistry, ToolResult, ToolSpec};

/// Finds files by name within the workspace.
#[derive(Debug, Default)]
pub struct FindFileTool;

/// Searches literal text within a single UTF-8 file.
#[derive(Debug, Default)]
pub struct SearchFileTool;

/// Searches literal text across UTF-8 files in a directory tree.
#[derive(Debug, Default)]
pub struct SearchDirTool;

/// Opens a file into the interactive viewer window.
#[derive(Debug, Default)]
pub struct OpenTool;

/// Moves the current viewer window to a specific line.
#[derive(Debug, Default)]
pub struct GotoTool;

/// Moves the viewer window down by one page.
#[derive(Debug, Default)]
pub struct ScrollDownTool;

/// Moves the viewer window up by one page.
#[derive(Debug, Default)]
pub struct ScrollUpTool;

/// Replaces a line range in the currently open file.
#[derive(Debug, Default)]
pub struct EditTool;

#[derive(Debug, serde::Deserialize)]
struct FindFileInput {
    file_name: String,
    #[serde(default)]
    dir: Option<String>,
}

#[derive(Debug, serde::Deserialize)]
struct SearchFileInput {
    search_term: String,
    #[serde(default)]
    file: Option<String>,
}

#[derive(Debug, serde::Deserialize)]
struct SearchDirInput {
    search_term: String,
    #[serde(default)]
    dir: Option<String>,
}

#[derive(Debug, serde::Deserialize)]
struct OpenInput {
    path: String,
    #[serde(default)]
    line_number: Option<usize>,
}

#[derive(Debug, serde::Deserialize)]
struct GotoInput {
    line_number: usize,
}

#[derive(Debug, serde::Deserialize)]
struct EditInput {
    #[serde(default)]
    path: Option<String>,
    start_line: usize,
    end_line: usize,
    replacement: String,
}

/// Registers the SWE-agent-style read-only tools.
pub fn register_swe_read_tools(registry: &mut ToolRegistry) {
    registry.register(FindFileTool);
    registry.register(SearchFileTool);
    registry.register(SearchDirTool);
    registry.register(OpenTool);
    registry.register(GotoTool);
    registry.register(ScrollDownTool);
    registry.register(ScrollUpTool);
    registry.register(ListFilesTool);
}

/// Registers the SWE-agent-style edit tool.
pub fn register_swe_edit_tools(registry: &mut ToolRegistry) {
    registry.register(EditTool);
}

#[async_trait]
impl Tool for FindFileTool {
    fn name(&self) -> &'static str {
        "find_file"
    }

    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: self.name(),
            description: "Find files by name inside a directory. Returns at most 50 matches and asks you to narrow the query if there are more.",
            input_schema: serde_json::json!({
                "type": "object",
                "properties": {
                    "file_name": {
                        "type": "string",
                        "description": "File name or file name fragment to search for.",
                    },
                    "dir": {
                        "type": "string",
                        "description": "Relative directory to search in. Defaults to the current directory.",
                    }
                },
                "required": ["file_name"],
                "additionalProperties": false
            }),
        }
    }

    async fn invoke(&self, ctx: ToolContext, input: serde_json::Value) -> Result<ToolResult> {
        let input: FindFileInput = serde_json::from_value(input)
            .map_err(|error| anyhow!("invalid find_file input: {error}"))?;
        if input.file_name.trim().is_empty() {
            bail!("find_file file_name must not be empty");
        }

        let relative_dir = resolve_directory_arg(&ctx, input.dir.as_deref())?;
        let dir_display = relative_display_path(&relative_dir);
        let (resolved_dir, _) = resolve_workspace_path(&ctx, &dir_display)?;
        if !resolved_dir.is_dir() {
            bail!("find_file target is not a directory: {dir_display}");
        }

        let mut matches = Vec::new();
        for entry in build_walker(&resolved_dir, true) {
            let entry = entry?;
            if !entry
                .file_type()
                .is_some_and(|file_type| file_type.is_file())
            {
                continue;
            }

            let Some(file_name) = entry.path().file_name().and_then(OsStr::to_str) else {
                continue;
            };
            if !file_name.contains(&input.file_name) {
                continue;
            }

            let relative_path = entry
                .path()
                .strip_prefix(workspace_root(&ctx)?)
                .map(Path::to_path_buf)
                .map_err(|error| anyhow!(error))?;
            matches.push(relative_display_path(&relative_path));
            if matches.len() > SWE_MAX_MATCHES {
                break;
            }
        }

        matches.sort_unstable();
        ctx.update_viewer_state(|state| {
            state.current_dir.clone_from(&relative_dir);
        })?;

        Ok(render_path_search_result(
            "find_file",
            &input.file_name,
            &dir_display,
            matches,
        ))
    }
}

#[async_trait]
impl Tool for SearchFileTool {
    fn name(&self) -> &'static str {
        "search_file"
    }

    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: self.name(),
            description: "Search for literal text in one UTF-8 file. If file is omitted, searches the current open file.",
            input_schema: serde_json::json!({
                "type": "object",
                "properties": {
                    "search_term": {
                        "type": "string",
                        "description": "Literal text to search for.",
                    },
                    "file": {
                        "type": "string",
                        "description": "Relative file path. Defaults to the current open file.",
                    }
                },
                "required": ["search_term"],
                "additionalProperties": false
            }),
        }
    }

    async fn invoke(&self, ctx: ToolContext, input: serde_json::Value) -> Result<ToolResult> {
        let input: SearchFileInput = serde_json::from_value(input)
            .map_err(|error| anyhow!("invalid search_file input: {error}"))?;
        if input.search_term.trim().is_empty() {
            bail!("search_file search_term must not be empty");
        }

        let relative_path = if let Some(file) = input.file.as_deref() {
            let (_, relative_path) = resolve_workspace_path(&ctx, file)?;
            relative_path
        } else {
            current_open_file_path(&ctx, "search_file")?
        };
        let file_display = relative_display_path(&relative_path);
        let (resolved_path, _) = resolve_workspace_path(&ctx, &file_display)?;
        if !resolved_path.is_file() {
            bail!("search_file target is not a file: {file_display}");
        }

        let mut matches = Vec::<SearchMatch>::new();
        collect_matches(
            &workspace_root(&ctx)?,
            &resolved_path,
            &input.search_term,
            SWE_MAX_MATCHES + 1,
            &mut matches,
        )?;

        update_directory_from_path(&ctx, &relative_path)?;
        Ok(render_match_result(
            "search_file",
            &input.search_term,
            &file_display,
            matches,
        ))
    }
}

#[async_trait]
impl Tool for SearchDirTool {
    fn name(&self) -> &'static str {
        "search_dir"
    }

    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: self.name(),
            description: "Search for literal text across UTF-8 files in a directory. If dir is omitted, searches the current directory.",
            input_schema: serde_json::json!({
                "type": "object",
                "properties": {
                    "search_term": {
                        "type": "string",
                        "description": "Literal text to search for.",
                    },
                    "dir": {
                        "type": "string",
                        "description": "Relative directory path. Defaults to the current directory.",
                    }
                },
                "required": ["search_term"],
                "additionalProperties": false
            }),
        }
    }

    async fn invoke(&self, ctx: ToolContext, input: serde_json::Value) -> Result<ToolResult> {
        let input: SearchDirInput = serde_json::from_value(input)
            .map_err(|error| anyhow!("invalid search_dir input: {error}"))?;
        if input.search_term.trim().is_empty() {
            bail!("search_dir search_term must not be empty");
        }

        let relative_dir = resolve_directory_arg(&ctx, input.dir.as_deref())?;
        let dir_display = relative_display_path(&relative_dir);
        let (resolved_dir, _) = resolve_workspace_path(&ctx, &dir_display)?;
        if !resolved_dir.is_dir() {
            bail!("search_dir target is not a directory: {dir_display}");
        }

        let workspace_root = workspace_root(&ctx)?;
        let mut files = BTreeMap::<String, usize>::new();
        for entry in build_walker(&resolved_dir, true) {
            let entry = entry?;
            if !entry
                .file_type()
                .is_some_and(|file_type| file_type.is_file())
            {
                continue;
            }

            let mut file_matches = Vec::<SearchMatch>::new();
            collect_matches(
                &workspace_root,
                entry.path(),
                &input.search_term,
                usize::MAX,
                &mut file_matches,
            )?;
            if file_matches.is_empty() {
                continue;
            }

            let path = file_matches[0].path.clone();
            files.insert(path, file_matches.len());
            if files.len() > SWE_MAX_MATCHES {
                break;
            }
        }

        ctx.update_viewer_state(|state| {
            state.current_dir.clone_from(&relative_dir);
        })?;
        Ok(render_dir_match_summary(
            &input.search_term,
            &dir_display,
            files,
        ))
    }
}

#[async_trait]
impl Tool for OpenTool {
    fn name(&self) -> &'static str {
        "open"
    }

    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: self.name(),
            description: "Open a file in the viewer. Shows a 100-line window with line numbers and omitted-context counts.",
            input_schema: serde_json::json!({
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Relative file path to open.",
                    },
                    "line_number": {
                        "type": "integer",
                        "minimum": 1,
                        "description": "Optional 1-based line number that must be visible in the initial window.",
                    }
                },
                "required": ["path"],
                "additionalProperties": false
            }),
        }
    }

    async fn invoke(&self, ctx: ToolContext, input: serde_json::Value) -> Result<ToolResult> {
        let input: OpenInput = serde_json::from_value(input)
            .map_err(|error| anyhow!("invalid open input: {error}"))?;
        let (resolved_path, relative_path) = resolve_workspace_path(&ctx, &input.path)?;
        if !resolved_path.is_file() {
            bail!(
                "open target is not a file: {}",
                relative_display_path(&relative_path)
            );
        }

        let total_lines = read_utf8_file(&resolved_path, &relative_display_path(&relative_path))?
            .lines()
            .count();
        let start_line = window_start_for_line(input.line_number.unwrap_or(1), total_lines);
        ctx.update_viewer_state(|state| {
            state.current_dir = parent_relative_dir(&relative_path);
            state.open_file = Some(OpenFileState {
                relative_path: relative_path.clone(),
                window_start: start_line,
            });
        })?;

        render_open_file(&ctx)
    }
}

#[async_trait]
impl Tool for GotoTool {
    fn name(&self) -> &'static str {
        "goto"
    }

    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: self.name(),
            description: "Move the current viewer window so that the requested 1-based line is visible.",
            input_schema: serde_json::json!({
                "type": "object",
                "properties": {
                    "line_number": {
                        "type": "integer",
                        "minimum": 1,
                        "description": "1-based line number to move to.",
                    }
                },
                "required": ["line_number"],
                "additionalProperties": false
            }),
        }
    }

    async fn invoke(&self, ctx: ToolContext, input: serde_json::Value) -> Result<ToolResult> {
        let input: GotoInput = serde_json::from_value(input)
            .map_err(|error| anyhow!("invalid goto input: {error}"))?;
        let relative_path = current_open_file_path(&ctx, "goto")?;
        let file_display = relative_display_path(&relative_path);
        let (resolved_path, _) = resolve_workspace_path(&ctx, &file_display)?;
        let total_lines = read_utf8_file(&resolved_path, &file_display)?
            .lines()
            .count();
        let target_start = window_start_for_line(input.line_number, total_lines);
        ctx.update_viewer_state(|state| {
            let Some(open_file) = state.open_file.as_mut() else {
                return Err(anyhow!("goto requires an open file"));
            };
            open_file.window_start = target_start;
            Ok(())
        })??;

        render_open_file(&ctx)
    }
}

#[async_trait]
impl Tool for ScrollDownTool {
    fn name(&self) -> &'static str {
        "scroll_down"
    }

    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: self.name(),
            description: "Move the current viewer window down by 100 lines.",
            input_schema: serde_json::json!({
                "type": "object",
                "properties": {},
                "additionalProperties": false
            }),
        }
    }

    async fn invoke(&self, ctx: ToolContext, _input: serde_json::Value) -> Result<ToolResult> {
        ctx.update_viewer_state(|state| {
            let Some(open_file) = state.open_file.as_mut() else {
                return Err(anyhow!("scroll_down requires an open file"));
            };
            open_file.window_start = open_file.window_start.saturating_add(SWE_VIEW_WINDOW_SIZE);
            Ok(())
        })??;

        render_open_file(&ctx)
    }
}

#[async_trait]
impl Tool for ScrollUpTool {
    fn name(&self) -> &'static str {
        "scroll_up"
    }

    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: self.name(),
            description: "Move the current viewer window up by 100 lines.",
            input_schema: serde_json::json!({
                "type": "object",
                "properties": {},
                "additionalProperties": false
            }),
        }
    }

    async fn invoke(&self, ctx: ToolContext, _input: serde_json::Value) -> Result<ToolResult> {
        ctx.update_viewer_state(|state| {
            let Some(open_file) = state.open_file.as_mut() else {
                return Err(anyhow!("scroll_up requires an open file"));
            };
            open_file.window_start = open_file.window_start.saturating_sub(SWE_VIEW_WINDOW_SIZE);
            Ok(())
        })??;

        render_open_file(&ctx)
    }
}

#[async_trait]
impl Tool for EditTool {
    fn name(&self) -> &'static str {
        "edit"
    }

    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: self.name(),
            description: "Replace or insert a 1-based line range in a UTF-8 file, then show the updated viewer window. If path is omitted, edits the currently open file.",
            input_schema: serde_json::json!({
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Relative file path to edit. Defaults to the current open file. Missing files can be created with start_line=1 and end_line=0.",
                    },
                    "start_line": {
                        "type": "integer",
                        "minimum": 1,
                        "description": "First 1-based line to replace, or insertion point when end_line is start_line - 1.",
                    },
                    "end_line": {
                        "type": "integer",
                        "minimum": 0,
                        "description": "Last 1-based line to replace. Use start_line - 1 for pure insertion, for example start_line=1,end_line=0 to create or prepend.",
                    },
                    "replacement": {
                        "type": "string",
                        "description": "Replacement text for the selected line range.",
                    }
                },
                "required": ["start_line", "end_line", "replacement"],
                "additionalProperties": false
            }),
        }
    }

    async fn invoke(&self, ctx: ToolContext, input: serde_json::Value) -> Result<ToolResult> {
        let input: EditInput = serde_json::from_value(input)
            .map_err(|error| anyhow!("invalid edit input: {error}"))?;
        if input.start_line == 0 {
            bail!("edit start_line must be at least 1");
        }
        if input.end_line < input.start_line.saturating_sub(1) {
            bail!("edit end_line must be greater than or equal to start_line - 1");
        }

        let (resolved_path, relative_path, file_existed) =
            resolve_edit_target(&ctx, input.path.as_deref())?;
        let file_display = relative_display_path(&relative_path);
        if file_existed && !resolved_path.is_file() {
            bail!("edit target is not a file: {file_display}");
        }

        let original = if file_existed {
            read_utf8_file(&resolved_path, &file_display)?
        } else {
            String::new()
        };
        let final_newline =
            original.ends_with('\n') || (!file_existed && input.replacement.ends_with('\n'));
        let mut lines = split_edit_lines(&original);
        if !file_existed && (input.start_line != 1 || input.end_line != 0) {
            bail!("edit can only create a missing file with start_line=1 and end_line=0");
        }
        if input.end_line > lines.len() {
            bail!(
                "edit line range {}-{} exceeds file length {}",
                input.start_line,
                input.end_line,
                lines.len()
            );
        }
        let insertion_point = input.end_line + 1 == input.start_line;
        if insertion_point && input.start_line > lines.len() + 1 {
            bail!(
                "edit insertion line {} exceeds file length {}",
                input.start_line,
                lines.len()
            );
        }

        let replacement_lines = split_edit_lines(&input.replacement);
        let start_index = input.start_line - 1;
        lines.splice(start_index..input.end_line, replacement_lines);
        fs::write(&resolved_path, join_edit_lines(&lines, final_newline))
            .map_err(|error| anyhow!("failed to edit file {file_display}: {error}"))?;

        let total_lines = lines.len();
        let start_line = window_start_for_line(input.start_line, total_lines);
        ctx.update_viewer_state(|state| {
            state.current_dir = parent_relative_dir(&relative_path);
            state.open_file = Some(OpenFileState {
                relative_path: relative_path.clone(),
                window_start: start_line,
            });
        })?;

        render_open_file(&ctx)
    }
}

fn resolve_directory_arg(ctx: &ToolContext, dir: Option<&str>) -> Result<PathBuf> {
    if let Some(dir) = dir {
        let (_, relative_path) = resolve_workspace_path(ctx, dir)?;
        if relative_path.as_os_str().is_empty() {
            Ok(PathBuf::from("."))
        } else {
            Ok(relative_path)
        }
    } else {
        Ok(ctx.viewer_state()?.current_dir)
    }
}

fn current_open_file_path(ctx: &ToolContext, tool_name: &str) -> Result<PathBuf> {
    ctx.viewer_state()?
        .open_file
        .map(|open_file| open_file.relative_path)
        .ok_or_else(|| anyhow!("{tool_name} requires a path/file argument or an open file"))
}

fn resolve_edit_target(ctx: &ToolContext, path: Option<&str>) -> Result<(PathBuf, PathBuf, bool)> {
    if let Some(path) = path {
        resolve_existing_or_new_workspace_file(ctx, path)
    } else {
        let relative_path = current_open_file_path(ctx, "edit")?;
        let file_display = relative_display_path(&relative_path);
        let (resolved_path, relative_path) = resolve_workspace_path(ctx, &file_display)?;
        Ok((resolved_path, relative_path, true))
    }
}

fn resolve_existing_or_new_workspace_file(
    ctx: &ToolContext,
    raw_path: &str,
) -> Result<(PathBuf, PathBuf, bool)> {
    match resolve_workspace_path(ctx, raw_path) {
        Ok((resolved_path, relative_path)) => Ok((resolved_path, relative_path, true)),
        Err(existing_error) => resolve_new_workspace_file(ctx, raw_path)
            .map(|(resolved_path, relative_path)| (resolved_path, relative_path, false))
            .map_err(|new_error| anyhow!("{existing_error}; {new_error}")),
    }
}

fn resolve_new_workspace_file(ctx: &ToolContext, raw_path: &str) -> Result<(PathBuf, PathBuf)> {
    if raw_path.trim().is_empty() {
        bail!("edit path must not be empty");
    }

    let workspace_root = workspace_root(ctx)?;
    let input = PathBuf::from(raw_path);
    let candidate = if input.is_absolute() {
        input.clone()
    } else {
        workspace_root.join(&input)
    };
    let Some(file_name) = candidate.file_name() else {
        bail!("edit path must name a file: {}", input.display());
    };
    if file_name == OsStr::new(".") || file_name == OsStr::new("..") {
        bail!("edit path must name a file: {}", input.display());
    }

    let Some(parent) = candidate.parent() else {
        bail!(
            "edit path must have a parent directory: {}",
            input.display()
        );
    };
    let resolved_parent = parent
        .canonicalize()
        .map_err(|error| anyhow!("edit target parent does not exist: {error}"))?;
    if !resolved_parent.starts_with(&workspace_root) {
        bail!("path escapes workspace root: {}", input.display());
    }

    let resolved_path = resolved_parent.join(file_name);
    let relative_path = resolved_path
        .strip_prefix(&workspace_root)
        .map(Path::to_path_buf)
        .map_err(|error| anyhow!(error))?;

    Ok((resolved_path, relative_path))
}

fn update_directory_from_path(ctx: &ToolContext, relative_path: &Path) -> Result<()> {
    let next_dir = parent_relative_dir(relative_path);
    ctx.update_viewer_state(|state| {
        state.current_dir = next_dir;
    })?;
    Ok(())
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

fn parent_relative_dir(relative_path: &Path) -> PathBuf {
    match relative_path.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent.to_path_buf(),
        _ => PathBuf::from("."),
    }
}

fn window_start_for_line(line_number: usize, total_lines: usize) -> usize {
    if total_lines == 0 {
        return 0;
    }

    let target_index = line_number
        .saturating_sub(1)
        .min(total_lines.saturating_sub(1));
    let centered_start = target_index.saturating_sub(SWE_VIEW_WINDOW_SIZE / 2);
    let max_start = total_lines.saturating_sub(SWE_VIEW_WINDOW_SIZE);
    centered_start.min(max_start)
}

fn render_path_search_result(
    tool_name: &str,
    needle: &str,
    scope_display: &str,
    matches: Vec<String>,
) -> ToolResult {
    if matches.len() > SWE_MAX_MATCHES {
        return ToolResult {
            success: true,
            output_text: format!(
                "Found more than {SWE_MAX_MATCHES} matches for \"{needle}\" in {scope_display}. Narrow your search."
            ),
            metadata: serde_json::json!({
                "tool": tool_name,
                "scope": scope_display,
                "needle": needle,
                "match_count": matches.len(),
                "too_many_matches": true,
            }),
        };
    }

    let mut output_lines = vec![format!(
        "Found {} matches for \"{needle}\" in {scope_display}:",
        matches.len()
    )];
    output_lines.extend(matches.iter().map(std::borrow::ToOwned::to_owned));
    output_lines.push(format!(
        "End of matches for \"{needle}\" in {scope_display}"
    ));

    ToolResult {
        success: true,
        output_text: output_lines.join("\n"),
        metadata: serde_json::json!({
            "tool": tool_name,
            "scope": scope_display,
            "needle": needle,
            "match_count": matches.len(),
            "matches": matches,
            "too_many_matches": false,
        }),
    }
}

fn render_match_result(
    tool_name: &str,
    needle: &str,
    scope_display: &str,
    matches: Vec<SearchMatch>,
) -> ToolResult {
    if matches.len() > SWE_MAX_MATCHES {
        return ToolResult {
            success: true,
            output_text: format!(
                "Found more than {SWE_MAX_MATCHES} matches for \"{needle}\" in {scope_display}. Narrow your search."
            ),
            metadata: serde_json::json!({
                "tool": tool_name,
                "scope": scope_display,
                "needle": needle,
                "match_count": matches.len(),
                "too_many_matches": true,
            }),
        };
    }

    let mut output_lines = vec![format!(
        "Found {} matches for \"{needle}\" in {scope_display}:",
        matches.len()
    )];
    output_lines.extend(
        matches
            .iter()
            .map(|entry| format!("Line {}:{}", entry.line_number, entry.line_text)),
    );
    output_lines.push(format!(
        "End of matches for \"{needle}\" in {scope_display}"
    ));

    ToolResult {
        success: true,
        output_text: output_lines.join("\n"),
        metadata: serde_json::json!({
            "tool": tool_name,
            "scope": scope_display,
            "needle": needle,
            "match_count": matches.len(),
            "matches": matches,
            "too_many_matches": false,
        }),
    }
}

fn render_dir_match_summary(
    needle: &str,
    scope_display: &str,
    files: BTreeMap<String, usize>,
) -> ToolResult {
    if files.len() > SWE_MAX_MATCHES {
        return ToolResult {
            success: true,
            output_text: format!(
                "Found matches in more than {SWE_MAX_MATCHES} files for \"{needle}\" in {scope_display}. Narrow your search."
            ),
            metadata: serde_json::json!({
                "tool": "search_dir",
                "scope": scope_display,
                "needle": needle,
                "file_count": files.len(),
                "too_many_matches": true,
            }),
        };
    }

    let total_match_count: usize = files.values().sum();
    let files = files
        .into_iter()
        .map(|(path, match_count)| {
            serde_json::json!({
                "path": path,
                "match_count": match_count,
            })
        })
        .collect::<Vec<_>>();

    let mut output_lines = vec![format!(
        "Found {} matches for \"{needle}\" in {scope_display}:",
        total_match_count
    )];
    output_lines.extend(files.iter().map(|entry| {
        let path = entry["path"].as_str().expect("path should be a string");
        let match_count = entry["match_count"]
            .as_u64()
            .expect("match_count should be an integer");
        format!("{path} ({match_count} matches)")
    }));
    output_lines.push(format!(
        "End of matches for \"{needle}\" in {scope_display}"
    ));

    ToolResult {
        success: true,
        output_text: output_lines.join("\n"),
        metadata: serde_json::json!({
            "tool": "search_dir",
            "scope": scope_display,
            "needle": needle,
            "match_count": total_match_count,
            "files": files,
            "too_many_matches": false,
        }),
    }
}

fn render_open_file(ctx: &ToolContext) -> Result<ToolResult> {
    let viewer_state = ctx.viewer_state()?;
    let open_file = viewer_state
        .open_file
        .ok_or_else(|| anyhow!("file viewer has no open file"))?;
    let file_display = relative_display_path(&open_file.relative_path);
    let (resolved_path, relative_path) = resolve_workspace_path(ctx, &file_display)?;
    if !resolved_path.is_file() {
        bail!("open target is not a file: {file_display}");
    }

    let content = read_utf8_file(&resolved_path, &file_display)?;
    let lines = content.lines().map(str::to_owned).collect::<Vec<_>>();
    let total_lines = lines.len();
    let max_start = total_lines.saturating_sub(SWE_VIEW_WINDOW_SIZE);
    let clamped_start = if total_lines == 0 {
        0
    } else {
        open_file.window_start.min(max_start)
    };
    let end_exclusive = (clamped_start + SWE_VIEW_WINDOW_SIZE).min(total_lines);
    let omitted_before = clamped_start;
    let omitted_after = total_lines.saturating_sub(end_exclusive);

    ctx.update_viewer_state(|state| {
        if let Some(open_file) = state.open_file.as_mut() {
            open_file.window_start = clamped_start;
        }
    })?;

    let mut output_lines = vec![format!(
        "[File: {} ({} lines total)]",
        relative_display_path(&relative_path),
        total_lines
    )];
    if omitted_before > 0 {
        output_lines.push(format!("({omitted_before} lines above)"));
    }
    if total_lines == 0 {
        output_lines.push("(empty file)".to_owned());
    } else {
        output_lines.extend(
            lines[clamped_start..end_exclusive]
                .iter()
                .enumerate()
                .map(|(index, line)| format!("{}: {line}", clamped_start + index + 1)),
        );
    }
    if omitted_after > 0 {
        output_lines.push(format!("({omitted_after} lines below)"));
    }

    Ok(ToolResult {
        success: true,
        output_text: output_lines.join("\n"),
        metadata: serde_json::json!({
            "path": relative_display_path(&relative_path),
            "current_directory": relative_display_path(&viewer_state.current_dir),
            "start_line": if total_lines == 0 { 0 } else { clamped_start + 1 },
            "end_line": end_exclusive,
            "total_lines": total_lines,
            "omitted_before": omitted_before,
            "omitted_after": omitted_after,
        }),
    })
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::Path;

    use tempfile::tempdir;

    use super::{
        EditTool, FindFileTool, GotoTool, OpenTool, ScrollDownTool, ScrollUpTool, SearchDirTool,
        SearchFileTool,
    };
    use crate::{Tool, ToolContext};

    fn context(root: &Path) -> ToolContext {
        ToolContext::new(root.to_path_buf())
    }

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

    #[tokio::test]
    async fn edit_replaces_line_range_in_current_open_file_and_rerenders() {
        let tempdir = tempdir().expect("tempdir should be created");
        let root = tempdir.path();
        fs::create_dir(root.join("src")).expect("src dir should be created");
        fs::write(root.join("src/lib.rs"), "first\nsecond\nthird\n")
            .expect("file should be written");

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
        fs::write(root.join("src/lib.rs"), "first\nsecond\nthird\n")
            .expect("file should be written");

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
}
