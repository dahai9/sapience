use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::Duration;

use anyhow::{Result, anyhow, bail};
use async_trait::async_trait;
use tokio::process::Command;
use tokio::time::timeout;

use crate::shared::{relative_display_path, resolve_workspace_path, workspace_root};
use crate::{MAX_OUTPUT_BYTES, Tool, ToolContext, ToolRegistry, ToolResult, ToolSpec};

const DEFAULT_TIMEOUT_MS: u64 = 30_000;
const MAX_TIMEOUT_MS: u64 = 600_000;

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
    /// If set, read more output from an existing session instead of starting a new command.
    #[serde(default)]
    session_id: Option<String>,
    /// If set, start an interactive PTY session and return after this many ms.
    #[serde(default)]
    yield_time_ms: Option<u64>,
}

/// Registers shell command execution tools.
pub fn register_shell_tools(registry: &mut ToolRegistry) {
    registry.register(ExecCommandTool);
    registry.register(WriteStdinTool);
}

/// Sends input to an interactive shell session and returns the output.
#[derive(Debug, Default)]
pub struct WriteStdinTool;

#[derive(Debug, serde::Deserialize)]
struct WriteStdinInput {
    session_id: String,
    input: String,
    #[serde(default)]
    yield_time_ms: Option<u64>,
}

#[async_trait]
impl Tool for WriteStdinTool {
    fn name(&self) -> &'static str {
        "write_stdin"
    }

    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: self.name(),
            description: "Write input to an interactive shell session and return the output. Use exec_command with yield_time_ms first to start a session.",
            input_schema: serde_json::json!({
                "type": "object",
                "properties": {
                    "session_id": {
                        "type": "string",
                        "description": "The session ID returned by exec_command.",
                    },
                    "input": {
                        "type": "string",
                        "description": "Text to write to the session's stdin. A newline is appended automatically if not present.",
                    },
                    "yield_time_ms": {
                        "type": "integer",
                        "minimum": 0,
                        "maximum": 60000,
                        "description": "How long to wait (ms) for output after writing. Defaults to 2000.",
                    }
                },
                "required": ["session_id", "input"],
                "additionalProperties": false
            }),
        }
    }

    async fn invoke(&self, ctx: ToolContext, input: serde_json::Value) -> Result<ToolResult> {
        let input: WriteStdinInput = serde_json::from_value(input)
            .map_err(|error| anyhow!("invalid write_stdin input: {error}"))?;

        if input.session_id.trim().is_empty() {
            bail!("write_stdin session_id must not be empty");
        }

        let yield_ms = input.yield_time_ms.unwrap_or(2_000).min(60_000);

        let write_ctx = ctx.clone();
        let write_session_id = input.session_id.clone();
        let write_input = input.input.clone();
        tokio::task::spawn_blocking(move || {
            write_ctx
                .process_store()?
                .write_input(&write_session_id, &write_input)
        })
        .await
        .map_err(|error| anyhow!("write_stdin blocking task failed: {error}"))??;

        tokio::time::sleep(Duration::from_millis(yield_ms)).await;

        let (text, still_running, exit_code) =
            ctx.process_store()?.read_output(&input.session_id)?;
        let success = exit_code.is_none_or(|code| code == 0);

        Ok(ToolResult {
            success,
            output_text: if text.is_empty() && !still_running {
                format!(
                    "session {} exited with no additional output",
                    input.session_id
                )
            } else {
                text
            },
            metadata: serde_json::json!({
                "session_id": input.session_id,
                "still_running": still_running,
                "exit_code": exit_code,
            }),
        })
    }
}

#[async_trait]
impl Tool for ExecCommandTool {
    fn name(&self) -> &'static str {
        "exec_command"
    }

    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: self.name(),
            description: "Run a shell command inside the workspace. Without yield_time_ms, runs to completion (non-interactive). With yield_time_ms, starts a PTY-backed interactive session and returns a session_id for follow-up input via write_stdin.",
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
                        "description": "An existing session ID to read more output from. Mutually exclusive with cmd.",
                    },
                    "yield_time_ms": {
                        "type": "integer",
                        "minimum": 0,
                        "maximum": 60000,
                        "description": "How long to wait (ms) before returning partial output from a PTY session. Omit for non-interactive mode.",
                    }
                },
                "additionalProperties": false
            }),
        }
    }

    async fn invoke(&self, ctx: ToolContext, input: serde_json::Value) -> Result<ToolResult> {
        let input: ExecCommandInput = serde_json::from_value(input)
            .map_err(|error| anyhow!("invalid exec_command input: {error}"))?;

        // Path A: read more output from an existing session.
        if let Some(session_id) = &input.session_id {
            if !input.cmd.is_empty() {
                bail!("session_id and cmd are mutually exclusive");
            }
            let (text, still_running, exit_code) = ctx.process_store()?.read_output(session_id)?;
            let success = exit_code.is_none_or(|code| code == 0);
            return Ok(ToolResult {
                success,
                output_text: if text.is_empty() && !still_running {
                    format!("session {session_id} exited with no additional output")
                } else {
                    text
                },
                metadata: serde_json::json!({
                    "session_id": session_id,
                    "still_running": still_running,
                    "exit_code": exit_code,
                }),
            });
        }

        if input.cmd.trim().is_empty() {
            bail!("exec_command cmd must not be empty");
        }

        let (workdir, relative_workdir) = resolve_workdir(&ctx, input.workdir.as_deref())?;
        let workdir_display = relative_display_path(&relative_workdir);

        // Path B: start an interactive PTY session.
        if let Some(yield_ms) = input.yield_time_ms {
            let session_id = ctx
                .process_store()?
                .spawn(&input.cmd, &workdir.to_string_lossy())?;

            let yield_duration = Duration::from_millis(yield_ms.min(60_000));
            tokio::time::sleep(yield_duration).await;

            let (text, still_running, exit_code) = ctx.process_store()?.read_output(&session_id)?;
            let success = exit_code.is_none_or(|code| code == 0);
            return Ok(ToolResult {
                success,
                output_text: if text.is_empty() && still_running {
                    format!("session {session_id} started, waiting for output...")
                } else {
                    text
                },
                metadata: serde_json::json!({
                    "cmd": input.cmd,
                    "workdir": workdir_display,
                    "session_id": session_id,
                    "still_running": still_running,
                    "exit_code": exit_code,
                }),
            });
        }

        // Path C: one-shot non-interactive execution (original behavior).
        run_oneshot(&input.cmd, &workdir, &workdir_display, input.timeout_ms).await
    }
}

async fn run_oneshot(
    cmd: &str,
    workdir: &Path,
    workdir_display: &str,
    timeout_ms: Option<u64>,
) -> Result<ToolResult> {
    let timeout_ms = timeout_ms.unwrap_or(DEFAULT_TIMEOUT_MS);
    if timeout_ms == 0 || timeout_ms > MAX_TIMEOUT_MS {
        bail!("exec_command timeout_ms must be between 1 and {MAX_TIMEOUT_MS}");
    }

    let mut command = shell_command(cmd);
    command
        .current_dir(workdir)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);

    let result = match timeout(Duration::from_millis(timeout_ms), command.output()).await {
        Ok(output) => output?,
        Err(_) => {
            return Ok(ToolResult {
                success: false,
                output_text: format!("command timed out after {timeout_ms} ms"),
                metadata: serde_json::json!({
                    "cmd": cmd,
                    "workdir": workdir_display,
                    "timeout_ms": timeout_ms,
                    "timed_out": true,
                    "exit_code": null,
                    "stdout": "",
                    "stderr": "",
                    "truncated": false,
                }),
            });
        }
    };

    let stdout = strip_osc_sequences(&String::from_utf8_lossy(&result.stdout));
    let stderr = strip_osc_sequences(&String::from_utf8_lossy(&result.stderr));
    let (stdout, stdout_truncated) = truncate_output(stdout);
    let (stderr, stderr_truncated) = truncate_output(stderr);
    let output_text = render_output(&stdout, &stderr, result.status.code());

    Ok(ToolResult {
        success: result.status.success(),
        output_text,
        metadata: serde_json::json!({
            "cmd": cmd,
            "workdir": workdir_display,
            "timeout_ms": timeout_ms,
            "timed_out": false,
            "exit_code": result.status.code(),
            "stdout": stdout,
            "stderr": stderr,
            "truncated": stdout_truncated || stderr_truncated,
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

fn shell_command(cmd: &str) -> Command {
    #[cfg(windows)]
    {
        let mut command = Command::new("cmd");
        command.arg("/C").arg(cmd);
        command
    }

    #[cfg(not(windows))]
    {
        let mut command = Command::new("/bin/sh");
        command.arg("-lc").arg(cmd);
        command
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
pub fn strip_ansi_sequences(text: &str) -> String {
    let mut cleaned = String::with_capacity(text.len());
    let mut chars = text.chars().peekable();

    while let Some(ch) = chars.next() {
        if ch == '\u{1b}' {
            // CSI sequences: ESC [ ... final_byte
            if chars.peek().is_some_and(|next| *next == '[') {
                chars.next();
                while let Some(csi_ch) = chars.next() {
                    if csi_ch.is_ascii_alphabetic() || csi_ch == '@' || csi_ch == '`' {
                        break;
                    }
                }
                continue;
            }
            // OSC sequences: ESC ] ... BEL or ESC ] ... ESC \
            if chars.peek().is_some_and(|next| *next == ']') {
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
        }
        cleaned.push(ch);
    }

    cleaned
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
