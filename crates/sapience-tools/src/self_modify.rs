//! Tool for proposing and applying code modifications to sapience's own source.

use std::collections::BTreeSet;
use std::fs;
use std::path::{Component, Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Result, anyhow, bail};
use async_trait::async_trait;

use crate::sandbox::SandboxRunner;
use crate::shared::{relative_display_path, resolve_workspace_path, workspace_root};
use crate::{Tool, ToolContext, ToolRegistry, ToolResult, ToolSpec};

/// Tool that allows sapience to read and propose patches to its own source code.
///
/// This tool validates patches in an isolated temporary copy before touching the
/// live workspace. If post-apply verification fails, only files named by the
/// patch are restored from pre-apply snapshots.
#[derive(Debug, Default)]
pub struct SelfModifyTool;

/// Registers the self-modification tool.
pub fn register_self_modify_tools(registry: &mut ToolRegistry) {
    registry.register(SelfModifyTool);
}

/// Actions the `self_modify` tool can perform.
#[derive(Debug, serde::Deserialize)]
#[serde(tag = "action", rename_all = "snake_case")]
enum SelfModifyAction {
    /// Read a sapience source file.
    ReadSource {
        /// Relative path within the workspace.
        path: String,
    },
    /// List sapience source files matching a pattern.
    ListSources {
        /// Optional subdirectory to search within (e.g., "crates/sapience-runtime/src").
        #[serde(default)]
        directory: String,
        /// Optional filename pattern to filter by.
        #[serde(default)]
        pattern: String,
    },
    /// Validate a proposed patch compiles without applying it.
    ValidatePatch {
        /// Codex-style patch text.
        patch: String,
    },
    /// Apply a patch and run tests.
    ApplyAndTest {
        /// Codex-style patch text.
        patch: String,
        /// Whether to run `cargo test --workspace` after applying. Must be true.
        #[serde(default = "default_true")]
        run_tests: bool,
    },
}

const fn default_true() -> bool {
    true
}

/// Sapience source directories that the self-modify tool operates on.
const SAPIENCE_SOURCE_DIRS: &[&str] = &[
    "crates/sapience-cli/src",
    "crates/sapience-model/src",
    "crates/sapience-protocol/src",
    "crates/sapience-runtime/src",
    "crates/sapience-tools/src",
    "crates/sapience-tui/src",
];

#[async_trait]
impl Tool for SelfModifyTool {
    fn name(&self) -> &'static str {
        "self_modify"
    }

    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: self.name(),
            description: "Read, validate, and apply code modifications to sapience's own source code. Use 'read_source' to inspect files, 'list_sources' to find relevant modules, 'validate_patch' to check if a patch compiles, and 'apply_and_test' to apply a patch and verify with tests.",
            input_schema: serde_json::json!({
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["read_source", "list_sources", "validate_patch", "apply_and_test"],
                        "description": "The action to perform."
                    },
                    "path": {
                        "type": "string",
                        "description": "Relative path for read_source action."
                    },
                    "directory": {
                        "type": "string",
                        "description": "Subdirectory for list_sources action."
                    },
                    "pattern": {
                        "type": "string",
                        "description": "Filename pattern for list_sources action."
                    },
                    "patch": {
                        "type": "string",
                        "description": "Codex-style patch text for validate_patch or apply_and_test actions."
                    },
                    "run_tests": {
                        "type": "boolean",
                        "description": "Whether to run tests after applying. Defaults to true and cannot be false for self-updates."
                    }
                },
                "required": ["action"],
                "additionalProperties": false
            }),
        }
    }

    async fn invoke(&self, ctx: ToolContext, input: serde_json::Value) -> Result<ToolResult> {
        let action: SelfModifyAction = serde_json::from_value(input)
            .map_err(|error| anyhow!("invalid self_modify input: {error}"))?;

        match action {
            SelfModifyAction::ReadSource { path } => read_source(&ctx, &path),
            SelfModifyAction::ListSources { directory, pattern } => {
                list_sources(&ctx, &directory, &pattern)
            }
            SelfModifyAction::ValidatePatch { patch } => validate_patch(&ctx, &patch),
            SelfModifyAction::ApplyAndTest { patch, run_tests } => {
                apply_and_test(&ctx, &patch, run_tests)
            }
        }
    }
}

fn read_source(ctx: &ToolContext, path: &str) -> Result<ToolResult> {
    let (resolved_path, relative_path) = resolve_workspace_path(ctx, path)?;
    if !resolved_path.is_file() {
        bail!(
            "self_modify read_source target is not a file: {}",
            relative_display_path(&relative_path)
        );
    }

    // Verify it's a sapience source file
    let relative_str = relative_display_path(&relative_path);
    let is_sapience_source = SAPIENCE_SOURCE_DIRS
        .iter()
        .any(|dir| relative_str.starts_with(dir));
    if !is_sapience_source {
        bail!("self_modify can only read sapience source files, not: {relative_str}");
    }

    let content = fs::read_to_string(&resolved_path)
        .map_err(|error| anyhow!("failed to read {relative_str}: {error}"))?;
    let line_count = content.lines().count();
    let numbered = content
        .lines()
        .enumerate()
        .map(|(index, line)| format!("{}: {line}", index + 1))
        .collect::<Vec<_>>()
        .join("\n");

    Ok(ToolResult {
        success: true,
        output_text: numbered,
        metadata: serde_json::json!({
            "path": relative_str,
            "line_count": line_count,
            "byte_count": content.len(),
        }),
    })
}

fn list_sources(ctx: &ToolContext, directory: &str, pattern: &str) -> Result<ToolResult> {
    let root = workspace_root(ctx)?;
    let search_dirs: Vec<PathBuf> = if directory.is_empty() {
        SAPIENCE_SOURCE_DIRS
            .iter()
            .map(|dir| root.join(dir))
            .filter(|path| path.is_dir())
            .collect()
    } else {
        let (resolved, _) = resolve_workspace_path(ctx, directory)?;
        if !resolved.is_dir() {
            bail!("directory does not exist: {directory}");
        }
        vec![resolved]
    };

    let mut entries = Vec::new();
    for dir in &search_dirs {
        let Ok(read_dir) = fs::read_dir(dir) else {
            continue;
        };
        for entry in read_dir.flatten() {
            let file_name = entry.file_name().to_string_lossy().to_string();
            if !pattern.is_empty() && !file_name.contains(pattern) {
                continue;
            }
            let relative = entry
                .path()
                .strip_prefix(&root)
                .map_or_else(|_| file_name.clone(), relative_display_path);
            entries.push(relative);
        }
    }

    entries.sort();
    let output = if entries.is_empty() {
        "no matching files found".to_owned()
    } else {
        entries.join("\n")
    };

    Ok(ToolResult {
        success: true,
        output_text: output,
        metadata: serde_json::json!({
            "directory": directory,
            "pattern": pattern,
            "count": entries.len(),
        }),
    })
}

fn validate_patch(ctx: &ToolContext, patch: &str) -> Result<ToolResult> {
    if patch.trim().is_empty() {
        bail!("self_modify patch must not be empty");
    }

    match validate_patch_in_temp(ctx, patch, false) {
        Ok(output) => Ok(ToolResult {
            success: true,
            output_text: format!("patch validates successfully\n{output}"),
            metadata: serde_json::json!({
                "valid": true,
                "cargo_check": "passed",
                "isolated_workspace": true,
            }),
        }),
        Err(error) => Ok(ToolResult {
            success: false,
            output_text: format!("patch does not validate:\n{error}"),
            metadata: serde_json::json!({
                "valid": false,
                "cargo_check": "failed",
                "isolated_workspace": true,
            }),
        }),
    }
}

fn apply_and_test(ctx: &ToolContext, patch: &str, run_tests: bool) -> Result<ToolResult> {
    if patch.trim().is_empty() {
        bail!("self_modify patch must not be empty");
    }
    if !run_tests {
        bail!("self_modify apply_and_test must run tests for self-updates");
    }

    let target_paths = patch_target_paths(patch)?;
    let validation_output =
        validate_patch_in_temp_with_targets(ctx, patch, &target_paths, run_tests).map_err(
            |error| anyhow!("patch rejected before applying to live workspace: {error}"),
        )?;

    let root = workspace_root(ctx)?;
    let snapshots = snapshot_paths(&root, &target_paths)?;

    if let Err(error) = apply_patch_text(ctx, patch) {
        restore_snapshots(&root, &snapshots)?;
        return Ok(ToolResult {
            success: false,
            output_text: format!("patch application failed; touched files restored:\n{error}"),
            metadata: serde_json::json!({
                "applied": false,
                "rolled_back": true,
            }),
        });
    }

    let check_result = run_command(&root, "cargo", &["check", "--workspace", "--all-targets"]);
    if let Err(error) = check_result {
        restore_snapshots(&root, &snapshots)?;
        return Ok(ToolResult {
            success: false,
            output_text: format!(
                "patch applied but does not compile; touched files restored:\n{error}"
            ),
            metadata: serde_json::json!({
                "applied": true,
                "compiled": false,
                "rolled_back": true,
            }),
        });
    }

    let test_result = run_command(&root, "cargo", &["test", "--workspace"]);
    match test_result {
        Ok(output) => Ok(ToolResult {
            success: true,
            output_text: format!(
                "patch applied, compiles, and tests pass:\n{validation_output}\n{output}"
            ),
            metadata: serde_json::json!({
                "applied": true,
                "compiled": true,
                "tests_passed": true,
            }),
        }),
        Err(error) => {
            restore_snapshots(&root, &snapshots)?;
            Ok(ToolResult {
                success: false,
                output_text: format!(
                    "patch applied but tests failed; touched files restored:\n{error}"
                ),
                metadata: serde_json::json!({
                    "applied": true,
                    "compiled": true,
                    "tests_passed": false,
                    "rolled_back": true,
                }),
            })
        }
    }
}

fn validate_patch_in_temp(ctx: &ToolContext, patch: &str, run_tests: bool) -> Result<String> {
    let target_paths = patch_target_paths(patch)?;
    validate_patch_in_temp_with_targets(ctx, patch, &target_paths, run_tests)
}

fn validate_patch_in_temp_with_targets(
    ctx: &ToolContext,
    patch: &str,
    target_paths: &[PathBuf],
    run_tests: bool,
) -> Result<String> {
    validate_patch_targets(target_paths)?;
    let root = workspace_root(ctx)?;
    let temp_workspace = TempWorkspace::copy_from(&root)?;
    let temp_ctx = ToolContext::new(temp_workspace.path.clone());
    apply_patch_text(&temp_ctx, patch)?;

    let mut output = run_command(
        &temp_workspace.path,
        "cargo",
        &["check", "--workspace", "--all-targets"],
    )?;
    if run_tests {
        output.push_str(&run_command(
            &temp_workspace.path,
            "cargo",
            &["test", "--workspace"],
        )?);
    }
    Ok(output)
}

fn patch_target_paths(patch: &str) -> Result<Vec<PathBuf>> {
    if patch
        .lines()
        .any(|line| line.contains("apply_patch <<") || line.trim_start().starts_with("cd "))
    {
        bail!(
            "self_modify patches must be direct Codex-style patches with workspace-relative paths"
        );
    }

    let mut paths = BTreeSet::new();
    for line in patch.lines() {
        let trimmed = line.trim_start();
        for prefix in [
            "*** Add File:",
            "*** Update File:",
            "*** Delete File:",
            "*** Move to:",
        ] {
            if let Some(raw_path) = trimmed.strip_prefix(prefix) {
                let target_path = parse_patch_path(raw_path.trim())?;
                paths.insert(target_path);
            }
        }
    }
    if paths.is_empty() {
        bail!("self_modify patch does not name any changed files");
    }
    let paths = paths.into_iter().collect::<Vec<_>>();
    validate_patch_targets(&paths)?;
    Ok(paths)
}

fn parse_patch_path(raw_path: &str) -> Result<PathBuf> {
    if raw_path.is_empty() {
        bail!("self_modify patch contains an empty file path");
    }
    let path = PathBuf::from(raw_path);
    if path.is_absolute()
        || path.components().any(|component| {
            matches!(
                component,
                Component::ParentDir | Component::Prefix(_) | Component::RootDir
            )
        })
    {
        bail!("self_modify patch path must stay inside the workspace: {raw_path}");
    }
    Ok(path)
}

fn validate_patch_targets(paths: &[PathBuf]) -> Result<()> {
    for path in paths {
        let is_sapience_source = SAPIENCE_SOURCE_DIRS.iter().any(|dir| path.starts_with(dir));
        if !is_sapience_source {
            bail!(
                "self_modify can only patch sapience source files, not: {}",
                path.display()
            );
        }
    }
    Ok(())
}

#[derive(Debug)]
struct FileSnapshot {
    relative_path: PathBuf,
    content: Option<Vec<u8>>,
}

fn snapshot_paths(root: &Path, paths: &[PathBuf]) -> Result<Vec<FileSnapshot>> {
    paths
        .iter()
        .map(|relative_path| {
            let absolute_path = root.join(relative_path);
            let content = if absolute_path.exists() {
                if absolute_path.is_dir() {
                    bail!(
                        "self_modify patch target is a directory: {}",
                        relative_path.display()
                    );
                }
                Some(fs::read(&absolute_path).map_err(|error| {
                    anyhow!("failed to snapshot {}: {error}", relative_path.display())
                })?)
            } else {
                None
            };
            Ok(FileSnapshot {
                relative_path: relative_path.clone(),
                content,
            })
        })
        .collect()
}

fn restore_snapshots(root: &Path, snapshots: &[FileSnapshot]) -> Result<()> {
    for snapshot in snapshots {
        let absolute_path = root.join(&snapshot.relative_path);
        if let Some(content) = &snapshot.content {
            if let Some(parent) = absolute_path.parent() {
                fs::create_dir_all(parent)
                    .map_err(|error| anyhow!("failed to recreate {}: {error}", parent.display()))?;
            }
            fs::write(&absolute_path, content).map_err(|error| {
                anyhow!(
                    "failed to restore {}: {error}",
                    snapshot.relative_path.display()
                )
            })?;
        } else if absolute_path.is_file() {
            fs::remove_file(&absolute_path).map_err(|error| {
                anyhow!(
                    "failed to remove added file {}: {error}",
                    snapshot.relative_path.display()
                )
            })?;
        }
    }
    Ok(())
}

struct TempWorkspace {
    path: PathBuf,
}

impl TempWorkspace {
    fn copy_from(root: &Path) -> Result<Self> {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|duration| duration.as_nanos())
            .unwrap_or_default();
        let path = std::env::temp_dir().join(format!(
            "sapience-self-modify-{}-{nanos}",
            std::process::id()
        ));
        fs::create_dir(&path)
            .map_err(|error| anyhow!("failed to create temporary workspace: {error}"))?;
        copy_dir_contents(root, &path)?;
        Ok(Self { path })
    }
}

impl Drop for TempWorkspace {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn copy_dir_contents(source: &Path, destination: &Path) -> Result<()> {
    for entry in fs::read_dir(source)
        .map_err(|error| anyhow!("failed to read directory {}: {error}", source.display()))?
    {
        let entry = entry.map_err(|error| anyhow!("failed to read directory entry: {error}"))?;
        let file_name = entry.file_name();
        if should_skip_workspace_copy_entry(&file_name) {
            continue;
        }
        let source_path = entry.path();
        let destination_path = destination.join(&file_name);
        let file_type = entry
            .file_type()
            .map_err(|error| anyhow!("failed to inspect {}: {error}", source_path.display()))?;
        if file_type.is_dir() {
            fs::create_dir(&destination_path).map_err(|error| {
                anyhow!(
                    "failed to create directory {}: {error}",
                    destination_path.display()
                )
            })?;
            copy_dir_contents(&source_path, &destination_path)?;
        } else if file_type.is_file() {
            fs::copy(&source_path, &destination_path).map_err(|error| {
                anyhow!(
                    "failed to copy {} to {}: {error}",
                    source_path.display(),
                    destination_path.display()
                )
            })?;
        }
    }
    Ok(())
}

fn should_skip_workspace_copy_entry(file_name: &std::ffi::OsStr) -> bool {
    matches!(
        file_name.to_str(),
        Some(".git" | ".direnv" | "target" | "result")
    )
}

/// Applies a Codex-style patch text using the `apply_patch` infrastructure.
fn apply_patch_text(ctx: &ToolContext, patch: &str) -> Result<()> {
    crate::codex_apply_patch::apply_patch_tool(ctx, patch).map(|_| ())
}

/// Runs a command in the given directory and returns stdout+stderr.
fn run_command(dir: &Path, program: &str, args: &[&str]) -> Result<String> {
    let mut command_argv = vec![program.to_owned()];
    command_argv.extend(args.iter().map(|arg| (*arg).to_owned()));
    let output = SandboxRunner::strict(dir)?.run_argv(&command_argv, dir, 600_000)?;
    let combined = format!("{}{}", output.stdout, output.stderr);

    if output.success {
        Ok(combined)
    } else {
        bail!(
            "{program} {} exited with {}: {}",
            args.join(" "),
            output.exit_code.map_or_else(
                || {
                    if output.timed_out {
                        "timeout".to_owned()
                    } else {
                        "signal".to_owned()
                    }
                },
                |c| c.to_string()
            ),
            combined
        )
    }
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::Path;

    use tempfile::tempdir;

    use super::SelfModifyTool;
    use crate::{Tool, ToolContext};

    fn context(root: &Path) -> ToolContext {
        ToolContext::new(root.to_path_buf())
    }

    #[tokio::test]
    async fn read_source_returns_numbered_lines() {
        let tempdir = tempdir().expect("tempdir should be created");
        let root = tempdir.path();
        fs::create_dir_all(root.join("crates/sapience-runtime/src"))
            .expect("dirs should be created");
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
        fs::create_dir_all(root.join("crates/sapience-runtime/src"))
            .expect("dirs should be created");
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
            error.to_string().contains("does not exist")
                || error.to_string().contains("not a file")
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
}
