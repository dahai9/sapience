use std::path::{Path, PathBuf};

use anyhow::{Result, anyhow, bail};
use async_trait::async_trait;

use crate::sandbox::{SandboxRunner, executable_from_env_or_path};
use crate::shared::{relative_display_path, resolve_workspace_path, workspace_root};
use crate::{MAX_OUTPUT_BYTES, Tool, ToolContext, ToolRegistry, ToolResult, ToolSpec};

const DEFAULT_TIMEOUT_MS: u64 = 30_000;
const MAX_TIMEOUT_MS: u64 = 600_000;
const SHELL_ENV: &str = "SAPIENCE_SHELL";

/// Executes a non-interactive shell command inside the workspace.
#[derive(Debug, Default)]
pub struct ExecCommandTool;

#[derive(Debug, serde::Deserialize)]
struct ExecCommandInput {
    #[serde(default)]
    cmd: String,
    #[serde(default)]
    workdir: Option<String>,
    #[serde(default)]
    timeout_ms: Option<u64>,
    /// Deprecated: interactive sessions are disabled until a PTY sandbox backend exists.
    #[serde(default)]
    session_id: Option<String>,
    /// Deprecated: interactive sessions are disabled until a PTY sandbox backend exists.
    #[serde(default)]
    yield_time_ms: Option<u64>,
}

/// Registers shell command execution tools.
pub fn register_shell_tools(registry: &mut ToolRegistry) {
    registry.register(ExecCommandTool);
}

#[async_trait]
impl Tool for ExecCommandTool {
    fn name(&self) -> &'static str {
        "exec_command"
    }

    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: self.name(),
            description: "Run a non-interactive shell command inside the workspace through the shared sandbox runner.",
            input_schema: serde_json::json!({
                "type": "object",
                "properties": {
                    "cmd": {
                        "type": "string",
                        "description": "Shell command to execute. Required when starting a new session.",
                    },
                    "workdir": {
                        "type": "string",
                        "description": "Relative directory to run in. Defaults to the workspace root.",
                    },
                    "timeout_ms": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": MAX_TIMEOUT_MS,
                        "description": "Command timeout in milliseconds. Defaults to 30000.",
                    },
                    "session_id": {
                        "type": "string",
                        "description": "Deprecated. Interactive sessions are disabled until Sapience has a sandboxed PTY backend.",
                    },
                    "yield_time_ms": {
                        "type": "integer",
                        "minimum": 0,
                        "maximum": 60000,
                        "description": "Deprecated. Interactive sessions are disabled until Sapience has a sandboxed PTY backend.",
                    }
                },
                "additionalProperties": false
            }),
        }
    }

    async fn invoke(&self, ctx: ToolContext, input: serde_json::Value) -> Result<ToolResult> {
        let input: ExecCommandInput = serde_json::from_value(input)
            .map_err(|error| anyhow!("invalid exec_command input: {error}"))?;

        if input.session_id.is_some() || input.yield_time_ms.is_some() {
            bail!(
                "interactive PTY sessions are disabled until a sandboxed PTY backend is implemented"
            );
        }

        if input.cmd.trim().is_empty() {
            bail!("exec_command cmd must not be empty");
        }

        let (workdir, relative_workdir) = resolve_workdir(&ctx, input.workdir.as_deref())?;
        let workdir_display = relative_display_path(&relative_workdir);

        // One-shot non-interactive execution through the shared sandbox boundary.
        run_oneshot(
            &ctx,
            &input.cmd,
            &workdir,
            &workdir_display,
            input.timeout_ms,
        )
        .await
    }
}

async fn run_oneshot(
    ctx: &ToolContext,
    cmd: &str,
    workdir: &Path,
    workdir_display: &str,
    timeout_ms: Option<u64>,
) -> Result<ToolResult> {
    let timeout_ms = timeout_ms.unwrap_or(DEFAULT_TIMEOUT_MS);
    if timeout_ms == 0 || timeout_ms > MAX_TIMEOUT_MS {
        bail!("exec_command timeout_ms must be between 1 and {MAX_TIMEOUT_MS}");
    }

    let argv = shell_argv(cmd);
    let runner = SandboxRunner::strict(workspace_root(ctx)?)?;
    let result = tokio::task::spawn_blocking({
        let runner = runner.clone();
        let workdir = workdir.to_path_buf();
        move || runner.run_argv(&argv, &workdir, timeout_ms)
    })
    .await
    .map_err(|error| anyhow!("sandbox command task failed: {error}"))??;

    let stdout = strip_osc_sequences(&result.stdout);
    let stderr = strip_osc_sequences(&result.stderr);
    let (stdout, stdout_truncated) = truncate_output(stdout);
    let (stderr, stderr_truncated) = truncate_output(stderr);
    let output_text = if result.timed_out {
        format!("command timed out after {timeout_ms} ms")
    } else {
        render_output(&stdout, &stderr, result.exit_code)
    };

    Ok(ToolResult {
        success: result.success,
        output_text,
        metadata: serde_json::json!({
            "cmd": cmd,
            "workdir": workdir_display,
            "timeout_ms": timeout_ms,
            "timed_out": result.timed_out,
            "exit_code": result.exit_code,
            "stdout": stdout,
            "stderr": stderr,
            "truncated": stdout_truncated || stderr_truncated || result.truncated,
            "sandbox": {
                "workspace_write": result.sandbox_policy.workspace_write,
                "network_disabled": result.sandbox_policy.network_disabled,
                "backend": result.sandbox_backend.as_str(),
            },
        }),
    })
}

fn resolve_workdir(ctx: &ToolContext, workdir: Option<&str>) -> Result<(PathBuf, PathBuf)> {
    if let Some(workdir) = workdir.filter(|value| !value.trim().is_empty()) {
        let (resolved, relative) = resolve_workspace_path(ctx, workdir)?;
        ensure_directory(&resolved, &relative)?;
        return Ok((resolved, relative));
    }

    Ok((workspace_root(ctx)?, PathBuf::new()))
}

fn ensure_directory(path: &Path, relative_path: &Path) -> Result<()> {
    if path.is_dir() {
        Ok(())
    } else {
        bail!(
            "exec_command workdir is not a directory: {}",
            relative_display_path(relative_path)
        )
    }
}

fn shell_argv(cmd: &str) -> Vec<String> {
    #[cfg(windows)]
    {
        vec!["cmd".to_owned(), "/C".to_owned(), cmd.to_owned()]
    }

    #[cfg(not(windows))]
    {
        let shell = executable_from_env_or_path(SHELL_ENV, "sh")
            .map_or_else(|| "sh".to_owned(), |path| path.display().to_string());
        vec![shell, "-lc".to_owned(), cmd.to_owned()]
    }
}

fn truncate_output(text: String) -> (String, bool) {
    if text.len() <= MAX_OUTPUT_BYTES {
        return (text, false);
    }

    let head_budget = MAX_OUTPUT_BYTES / 2;
    let tail_budget = MAX_OUTPUT_BYTES - head_budget;
    let head_end = floor_char_boundary(&text, head_budget);
    let tail_start = ceil_char_boundary(&text, text.len().saturating_sub(tail_budget));
    let omitted_bytes = tail_start.saturating_sub(head_end);

    (
        format!(
            "{}\n[output truncated: omitted {omitted_bytes} bytes]\n{}",
            &text[..head_end],
            &text[tail_start..]
        ),
        true,
    )
}

fn floor_char_boundary(text: &str, mut index: usize) -> usize {
    index = index.min(text.len());
    while !text.is_char_boundary(index) {
        index -= 1;
    }
    index
}

fn ceil_char_boundary(text: &str, mut index: usize) -> usize {
    index = index.min(text.len());
    while index < text.len() && !text.is_char_boundary(index) {
        index += 1;
    }
    index
}

#[allow(clippy::while_let_on_iterator)]
pub fn strip_osc_sequences(text: &str) -> String {
    let mut cleaned = String::with_capacity(text.len());
    let mut chars = text.chars().peekable();

    while let Some(ch) = chars.next() {
        if ch == '\u{1b}' && chars.peek().is_some_and(|next| *next == ']') {
            chars.next();
            while let Some(osc_ch) = chars.next() {
                if osc_ch == '\u{7}' {
                    break;
                }
                if osc_ch == '\u{1b}' && chars.peek().is_some_and(|next| *next == '\\') {
                    chars.next();
                    break;
                }
            }
            continue;
        }

        cleaned.push(ch);
    }

    cleaned
}

fn render_output(stdout: &str, stderr: &str, exit_code: Option<i32>) -> String {
    let mut output = String::new();
    output.push_str(stdout);

    if !stderr.is_empty() {
        if !output.is_empty() && !output.ends_with('\n') {
            output.push('\n');
        }
        output.push_str(stderr);
    }

    if output.is_empty() {
        let status = exit_code.map_or_else(|| "unknown".to_owned(), |code| code.to_string());
        output = format!("command exited with status {status} and no output");
    }

    output
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::Path;

    use tempfile::tempdir;

    use super::ExecCommandTool;
    use crate::{Tool, ToolContext};

    fn context(root: &Path) -> ToolContext {
        ToolContext::new(root.to_path_buf())
    }

    #[test]
    fn exec_command_schema_exposes_direct_properties() {
        let spec = ExecCommandTool.spec();
        let properties = spec
            .input_schema
            .get("properties")
            .expect("schema should expose properties");

        assert!(properties.get("cmd").is_some());
        assert!(properties.get("workdir").is_some());
        assert!(properties.get("properties").is_none());
    }

    #[tokio::test]
    async fn exec_command_runs_in_workspace_root_by_default() {
        let tempdir = tempdir().expect("tempdir should be created");
        fs::write(tempdir.path().join("marker.txt"), "present\n")
            .expect("marker file should be written");

        let result = ExecCommandTool
            .invoke(
                context(tempdir.path()),
                serde_json::json!({ "cmd": "pwd && cat marker.txt" }),
            )
            .await
            .expect("exec_command should run");

        assert!(result.success);
        assert!(result.output_text.contains("present"));
        assert_eq!(result.metadata["workdir"], ".");
        assert_eq!(result.metadata["exit_code"], 0);
        assert_eq!(result.metadata["sandbox"]["workspace_write"], true);
        assert_eq!(result.metadata["sandbox"]["network_disabled"], true);
        assert!(
            result.metadata["sandbox"]["backend"] == "bubblewrap"
                || result.metadata["sandbox"]["backend"] == "local-workspace"
        );
    }

    #[tokio::test]
    async fn exec_command_runs_in_relative_workdir() {
        let tempdir = tempdir().expect("tempdir should be created");
        fs::create_dir(tempdir.path().join("src")).expect("src dir should be created");
        fs::write(tempdir.path().join("src/main.rs"), "fn main() {}\n")
            .expect("file should be written");

        let result = ExecCommandTool
            .invoke(
                context(tempdir.path()),
                serde_json::json!({ "cmd": "ls", "workdir": "src" }),
            )
            .await
            .expect("exec_command should run");

        assert!(result.success);
        assert_eq!(result.output_text, "main.rs\n");
        assert_eq!(result.metadata["workdir"], "src");
    }

    #[tokio::test]
    async fn exec_command_reports_non_zero_exit_status() {
        let tempdir = tempdir().expect("tempdir should be created");

        let result = ExecCommandTool
            .invoke(
                context(tempdir.path()),
                serde_json::json!({ "cmd": "printf 'bad' >&2; exit 7" }),
            )
            .await
            .expect("exec_command should return command failure as a result");

        assert!(!result.success);
        assert_eq!(result.output_text, "bad");
        assert_eq!(result.metadata["exit_code"], 7);
        assert_eq!(result.metadata["stderr"], "bad");
    }

    #[tokio::test]
    async fn exec_command_rejects_workdir_escape() {
        let workspace = tempdir().expect("workspace tempdir should be created");
        let outside = tempdir().expect("outside tempdir should be created");

        let error = ExecCommandTool
            .invoke(
                context(workspace.path()),
                serde_json::json!({
                    "cmd": "pwd",
                    "workdir": outside.path().display().to_string(),
                }),
            )
            .await
            .expect_err("outside workdir should be rejected");

        assert!(error.to_string().contains("escapes workspace root"));
    }

    #[tokio::test]
    async fn exec_command_rejects_interactive_sessions_until_sandboxed_pty_exists() {
        let tempdir = tempdir().expect("tempdir should be created");

        let error = ExecCommandTool
            .invoke(
                context(tempdir.path()),
                serde_json::json!({ "cmd": "cat", "yield_time_ms": 1 }),
            )
            .await
            .expect_err("interactive sessions should be disabled");

        assert!(error.to_string().contains("sandboxed PTY backend"));
    }

    #[tokio::test]
    async fn exec_command_times_out() {
        let tempdir = tempdir().expect("tempdir should be created");

        let result = ExecCommandTool
            .invoke(
                context(tempdir.path()),
                serde_json::json!({ "cmd": "sleep 1", "timeout_ms": 1 }),
            )
            .await
            .expect("exec_command should return a timeout result");

        assert!(!result.success);
        assert_eq!(result.output_text, "command timed out after 1 ms");
        assert_eq!(result.metadata["timed_out"], true);
    }

    #[tokio::test]
    async fn exec_command_preserves_head_and_tail_when_output_is_truncated() {
        let tempdir = tempdir().expect("tempdir should be created");

        let result = ExecCommandTool
            .invoke(
                context(tempdir.path()),
                serde_json::json!({
                    "cmd": "printf 'START'; yes middle | head -c 25000; printf 'END'",
                }),
            )
            .await
            .expect("exec_command should run");

        assert!(result.success);
        assert_eq!(result.metadata["truncated"], true);
        assert!(result.output_text.starts_with("START"));
        assert!(result.output_text.contains("[output truncated: omitted"));
        assert!(result.output_text.ends_with("END"));
    }

    #[test]
    fn truncates_output_on_utf8_boundaries() {
        let text = format!(
            "START{}END",
            std::iter::repeat_n("读", super::MAX_OUTPUT_BYTES).collect::<String>()
        );

        let (truncated, was_truncated) = super::truncate_output(text);

        assert!(was_truncated);
        assert!(truncated.starts_with("START"));
        assert!(truncated.ends_with("END"));
        assert!(truncated.contains("[output truncated: omitted"));
    }

    #[test]
    fn strips_terminal_title_sequences_from_output() {
        assert_eq!(
            super::strip_osc_sequences("\u{1b}]0;\u{7}bad\u{1b}]1;ignored\u{1b}\\"),
            "bad"
        );
    }
}
