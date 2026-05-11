//! Shared sandbox-aware command runner primitives.

use std::env;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::OnceLock;
use std::thread;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};

use crate::MAX_OUTPUT_BYTES;

/// Environment variable used to pin the bubblewrap executable.
pub const BWRAP_ENV: &str = "SAPIENCE_BWRAP";
/// Environment variable used to pin the shell used for bubblewrap capability probing.
pub const SANDBOX_PROBE_SHELL_ENV: &str = "SAPIENCE_SANDBOX_PROBE_SHELL";

/// The sandbox policy Sapience applies before starting a command.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SandboxPolicy {
    /// Command must run with a working directory inside the workspace.
    pub workspace_write: bool,
    /// Network is denied by policy. The current local backend records this and future OS backends
    /// must enforce it.
    pub network_disabled: bool,
}

/// Runtime backend that enforced the sandbox boundary.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SandboxBackend {
    /// Bubblewrap namespace sandbox: workspace write bind, private home/tmp, read-only system
    /// paths, and network namespace isolation.
    Bubblewrap,
    /// Local workspace boundary: confined workdir, stdin disabled, timeout enforced. This is the
    /// fallback backend used when bubblewrap is unavailable in the current host environment.
    LocalWorkspace,
}

impl SandboxBackend {
    /// Stable backend identifier for metadata and audit logs.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Bubblewrap => "bubblewrap",
            Self::LocalWorkspace => "local-workspace",
        }
    }
}

impl SandboxPolicy {
    /// Codex-style default for local work: workspace writes allowed, network disabled.
    pub const WORKSPACE_WRITE_NO_NETWORK: Self = Self {
        workspace_write: true,
        network_disabled: true,
    };
}

/// Structured result from one sandboxed command attempt.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SandboxedCommandOutput {
    /// Whether the process exited successfully and did not time out.
    pub success: bool,
    /// Exit code when available.
    pub exit_code: Option<i32>,
    /// Whether the runner killed the command after timeout.
    pub timed_out: bool,
    /// Captured stdout, truncated to the shared output budget.
    pub stdout: String,
    /// Captured stderr, truncated to the shared output budget.
    pub stderr: String,
    /// Whether stdout or stderr was truncated.
    pub truncated: bool,
    /// Process duration in milliseconds.
    pub duration_ms: u128,
    /// Sandbox policy applied by the runner.
    pub sandbox_policy: SandboxPolicy,
    /// Backend that enforced the sandbox policy.
    pub sandbox_backend: SandboxBackend,
}

/// Runs non-interactive commands through the current Sapience sandbox boundary.
#[derive(Clone, Debug)]
pub struct SandboxRunner {
    workspace_root: PathBuf,
    policy: SandboxPolicy,
    backend: SandboxBackend,
    bubblewrap_path: Option<PathBuf>,
    allow_local_fallback: bool,
}

impl SandboxRunner {
    /// Creates a runner confined to an existing workspace root.
    pub fn new(workspace_root: impl Into<std::path::PathBuf>) -> Result<Self> {
        let workspace_root = workspace_root
            .into()
            .canonicalize()
            .with_context(|| "failed to canonicalize sandbox workspace root".to_owned())?;
        if !workspace_root.is_dir() {
            bail!(
                "sandbox workspace root is not a directory: {}",
                workspace_root.display()
            );
        }
        let bubblewrap_path = usable_bubblewrap_path();
        let backend = if bubblewrap_path.is_some() {
            SandboxBackend::Bubblewrap
        } else {
            SandboxBackend::LocalWorkspace
        };
        Ok(Self {
            workspace_root,
            policy: SandboxPolicy::WORKSPACE_WRITE_NO_NETWORK,
            backend,
            bubblewrap_path,
            allow_local_fallback: true,
        })
    }

    /// Creates a runner that requires an OS sandbox backend which can enforce the full policy.
    ///
    /// Use this for self-update verification and rollback paths where recording a network-disabled
    /// policy is not enough; commands must actually run in the sandbox.
    pub fn strict(workspace_root: impl Into<PathBuf>) -> Result<Self> {
        let runner = Self::new(workspace_root)?;
        if runner.backend != SandboxBackend::Bubblewrap {
            bail!(
                "strict sandbox requires usable bubblewrap; local workspace fallback cannot enforce network isolation"
            );
        }
        Ok(Self {
            allow_local_fallback: false,
            ..runner
        })
    }

    /// Creates a runner that uses only the local workspace boundary. This is intended for
    /// deterministic tests and explicit fallback paths, not for production self-update commands.
    pub fn local_workspace(workspace_root: impl Into<PathBuf>) -> Result<Self> {
        let mut runner = Self::new(workspace_root)?;
        runner.backend = SandboxBackend::LocalWorkspace;
        runner.bubblewrap_path = None;
        runner.allow_local_fallback = true;
        Ok(runner)
    }

    /// Returns the policy this runner applies.
    #[must_use]
    pub const fn policy(&self) -> SandboxPolicy {
        self.policy
    }

    /// Returns the backend currently used by this runner.
    #[must_use]
    pub const fn backend(&self) -> SandboxBackend {
        self.backend
    }

    /// Executes an argv command in a workspace-contained directory.
    pub fn run_argv(
        &self,
        argv: &[String],
        workdir: &Path,
        timeout_ms: u64,
    ) -> Result<SandboxedCommandOutput> {
        if argv.is_empty() {
            bail!("sandbox command argv must not be empty");
        }
        let workdir = self.ensure_workdir(workdir)?;
        let (program, command_args, backend) = self.command_for_backend(argv, &workdir);

        let start = Instant::now();
        let mut child = Command::new(&program)
            .args(&command_args)
            .current_dir(&workdir)
            .env("HOME", "/tmp/sapience-home")
            .env("TMPDIR", "/tmp")
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .with_context(|| {
                format!(
                    "failed to spawn {} sandbox command `{}`",
                    backend.as_str(),
                    argv.join(" ")
                )
            })?;

        let timeout = Duration::from_millis(timeout_ms.max(1));
        let mut timed_out = false;
        loop {
            if child
                .try_wait()
                .with_context(|| format!("failed to poll sandbox command `{}`", argv.join(" ")))?
                .is_some()
            {
                break;
            }
            if start.elapsed() >= timeout {
                timed_out = true;
                let _ = child.kill();
                break;
            }
            thread::sleep(Duration::from_millis(10));
        }

        let output = child
            .wait_with_output()
            .with_context(|| format!("failed to collect sandbox command `{}`", argv.join(" ")))?;
        let stdout = String::from_utf8_lossy(&output.stdout).to_string();
        let stderr = String::from_utf8_lossy(&output.stderr).to_string();
        let (stdout, stdout_truncated) = truncate_output(stdout);
        let (stderr, stderr_truncated) = truncate_output(stderr);
        let sandbox_output = SandboxedCommandOutput {
            success: output.status.success() && !timed_out,
            exit_code: output.status.code(),
            timed_out,
            stdout,
            stderr,
            truncated: stdout_truncated || stderr_truncated,
            duration_ms: start.elapsed().as_millis(),
            sandbox_policy: self.policy,
            sandbox_backend: backend,
        };

        if self.allow_local_fallback
            && matches!(backend, SandboxBackend::Bubblewrap)
            && bubblewrap_environment_failed(&sandbox_output)
        {
            let fallback = Self {
                workspace_root: self.workspace_root.clone(),
                policy: self.policy,
                backend: SandboxBackend::LocalWorkspace,
                bubblewrap_path: None,
                allow_local_fallback: true,
            };
            return fallback.run_argv(argv, &workdir, timeout_ms);
        }

        Ok(sandbox_output)
    }

    fn command_for_backend(
        &self,
        argv: &[String],
        workdir: &Path,
    ) -> (PathBuf, Vec<String>, SandboxBackend) {
        let argv = normalize_command_argv(argv);
        if let (SandboxBackend::Bubblewrap, Some(bwrap)) = (self.backend, &self.bubblewrap_path) {
            return (
                bwrap.clone(),
                self.bubblewrap_args(&argv, workdir),
                SandboxBackend::Bubblewrap,
            );
        }

        (
            PathBuf::from(&argv[0]),
            argv[1..].to_vec(),
            SandboxBackend::LocalWorkspace,
        )
    }

    fn bubblewrap_args(&self, argv: &[String], workdir: &Path) -> Vec<String> {
        let mut bwrap_args = vec![
            "--unshare-net".to_owned(),
            "--die-with-parent".to_owned(),
            "--new-session".to_owned(),
            "--proc".to_owned(),
            "/proc".to_owned(),
            "--dev".to_owned(),
            "/dev".to_owned(),
            "--tmpfs".to_owned(),
            "/tmp".to_owned(),
            "--dir".to_owned(),
            "/tmp/sapience-home".to_owned(),
        ];

        push_existing_ro_bind(&mut bwrap_args, "/nix");
        push_existing_ro_bind(&mut bwrap_args, "/bin");
        push_existing_ro_bind(&mut bwrap_args, "/usr");
        push_existing_ro_bind(&mut bwrap_args, "/lib");
        push_existing_ro_bind(&mut bwrap_args, "/lib64");
        push_existing_ro_bind(&mut bwrap_args, "/run/current-system");
        push_existing_ro_bind(&mut bwrap_args, "/etc/profiles");
        push_existing_ro_bind(&mut bwrap_args, "/run/wrappers");
        push_existing_ro_bind(&mut bwrap_args, "/etc/ssl");
        for program in argv {
            if let Some(parent) = Path::new(program).parent() {
                push_existing_ro_bind(&mut bwrap_args, parent.display().to_string());
            }
            if let Ok(real_program) = Path::new(program).canonicalize()
                && let Some(parent) = real_program.parent()
            {
                push_existing_ro_bind(&mut bwrap_args, parent.display().to_string());
            }
        }

        push_existing_ro_bind(
            &mut bwrap_args,
            env::var("CARGO_HOME").unwrap_or_else(|_| {
                env::var("HOME")
                    .map(|home| format!("{home}/.cargo"))
                    .unwrap_or_default()
            }),
        );
        push_existing_ro_bind(&mut bwrap_args, env::var("RUSTUP_HOME").unwrap_or_default());

        bwrap_args.push("--bind".to_owned());
        bwrap_args.push(self.workspace_root.display().to_string());
        bwrap_args.push(self.workspace_root.display().to_string());
        bwrap_args.push("--chdir".to_owned());
        bwrap_args.push(workdir.display().to_string());
        bwrap_args.push("--setenv".to_owned());
        bwrap_args.push("HOME".to_owned());
        bwrap_args.push("/tmp/sapience-home".to_owned());
        bwrap_args.push("--setenv".to_owned());
        bwrap_args.push("TMPDIR".to_owned());
        bwrap_args.push("/tmp".to_owned());
        if let Ok(path) = env::var("PATH") {
            bwrap_args.push("--setenv".to_owned());
            bwrap_args.push("PATH".to_owned());
            bwrap_args.push(path);
        }
        bwrap_args.push("--".to_owned());
        bwrap_args.extend(argv.iter().cloned());
        bwrap_args
    }

    fn ensure_workdir(&self, workdir: &Path) -> Result<PathBuf> {
        let workdir = workdir.canonicalize().with_context(|| {
            format!(
                "failed to canonicalize sandbox workdir {}",
                workdir.display()
            )
        })?;
        if !workdir.starts_with(&self.workspace_root) {
            bail!("sandbox workdir escapes workspace: {}", workdir.display());
        }
        if !workdir.is_dir() {
            bail!("sandbox workdir is not a directory: {}", workdir.display());
        }
        Ok(workdir)
    }
}

fn push_existing_ro_bind(args: &mut Vec<String>, path: impl AsRef<str>) {
    let path = path.as_ref();
    if !path.is_empty() && Path::new(path).exists() {
        args.push("--ro-bind".to_owned());
        args.push(path.to_owned());
        args.push(path.to_owned());
    }
}

fn find_executable(name: &str) -> Option<PathBuf> {
    let candidate = Path::new(name);
    if candidate.is_absolute() && is_executable(candidate) {
        return Some(candidate.to_path_buf());
    }

    let path = env::var_os("PATH")?;
    env::split_paths(&path)
        .map(|dir| dir.join(name))
        .find(|candidate| is_executable(candidate))
}

/// Resolves an executable from `PATH`.
#[must_use]
pub fn executable_from_path(name: &str) -> Option<PathBuf> {
    find_executable(name)
}

/// Resolves an executable path from an environment variable first, then from `PATH`.
#[must_use]
pub fn executable_from_env_or_path(env_name: &str, fallback_name: &str) -> Option<PathBuf> {
    executable_from_override_or_path(env::var_os(env_name).as_deref(), fallback_name)
}

fn executable_from_override_or_path(
    override_value: Option<&std::ffi::OsStr>,
    fallback_name: &str,
) -> Option<PathBuf> {
    if let Some(value) = override_value.filter(|value| !value.is_empty()) {
        let path = PathBuf::from(value);
        if is_executable(&path) {
            return Some(path);
        }
    }
    find_executable(fallback_name)
}

fn is_executable(path: &Path) -> bool {
    path.is_file()
}

fn normalize_command_argv(argv: &[String]) -> Vec<String> {
    let Some((command_path, remaining_args)) = argv.split_first() else {
        return Vec::new();
    };
    let resolved_command_path = resolve_command_program(command_path);

    let mut normalized = Vec::with_capacity(argv.len());
    normalized.push(
        resolved_command_path
            .map_or_else(|| command_path.clone(), |path| path.display().to_string()),
    );
    normalized.extend(remaining_args.iter().cloned());
    normalized
}

fn resolve_command_program(program: &str) -> Option<PathBuf> {
    let candidate = Path::new(program);
    let resolved = if candidate.components().count() == 1 {
        executable_from_path(program)?
    } else {
        candidate.to_path_buf()
    };

    Some(canonicalize_parent_keeping_filename(&resolved))
}

fn canonicalize_parent_keeping_filename(path: &Path) -> PathBuf {
    let Some(file_name) = path.file_name() else {
        return path.to_path_buf();
    };
    let Some(parent) = path.parent() else {
        return path.to_path_buf();
    };
    parent.canonicalize().map_or_else(
        |_| path.to_path_buf(),
        |canonical_parent| canonical_parent.join(file_name),
    )
}

fn usable_bubblewrap_path() -> Option<PathBuf> {
    static BWRAP: OnceLock<Option<PathBuf>> = OnceLock::new();
    BWRAP
        .get_or_init(|| {
            let bwrap = executable_from_env_or_path(BWRAP_ENV, "bwrap")?;
            if probe_bubblewrap(&bwrap) {
                Some(bwrap)
            } else {
                None
            }
        })
        .clone()
}

fn probe_bubblewrap(bwrap: &Path) -> bool {
    let Some(shell) = executable_from_env_or_path(SANDBOX_PROBE_SHELL_ENV, "sh") else {
        return false;
    };
    let mut probe_args = vec![
        "--unshare-net".to_owned(),
        "--die-with-parent".to_owned(),
        "--proc".to_owned(),
        "/proc".to_owned(),
        "--dev".to_owned(),
        "/dev".to_owned(),
        "--tmpfs".to_owned(),
        "/tmp".to_owned(),
    ];
    push_existing_ro_bind(&mut probe_args, "/nix");
    push_existing_ro_bind(&mut probe_args, "/bin");
    if let Some(parent) = shell.parent() {
        push_existing_ro_bind(&mut probe_args, parent.display().to_string());
    }
    if let Ok(real_shell) = shell.canonicalize()
        && let Some(parent) = real_shell.parent()
    {
        push_existing_ro_bind(&mut probe_args, parent.display().to_string());
    }
    probe_args.push("--".to_owned());
    probe_args.push(shell.display().to_string());
    probe_args.push("-c".to_owned());
    probe_args.push("exit 0".to_owned());

    Command::new(bwrap)
        .args(probe_args)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|status| status.success())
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

fn bubblewrap_environment_failed(output: &SandboxedCommandOutput) -> bool {
    if output.success || !matches!(output.sandbox_backend, SandboxBackend::Bubblewrap) {
        return false;
    }

    let stderr = output.stderr.to_ascii_lowercase();
    stderr.contains("bwrap:")
        && (stderr.contains("can't mkdir")
            || stderr.contains("no such file or directory")
            || stderr.contains("permission denied")
            || stderr.contains("failed to create"))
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

#[cfg(test)]
mod tests {
    use std::fs;

    use tempfile::tempdir;

    use super::{SandboxBackend, SandboxPolicy, SandboxRunner, executable_from_override_or_path};

    #[test]
    fn runner_executes_inside_workspace_with_policy_metadata() {
        let tempdir = tempdir().expect("tempdir should be created");
        let runner =
            SandboxRunner::local_workspace(tempdir.path()).expect("runner should be created");

        let output = runner
            .run_argv(
                &["sh".to_owned(), "-c".to_owned(), "printf ok".to_owned()],
                tempdir.path(),
                30_000,
            )
            .expect("command should run");

        assert!(output.success);
        assert_eq!(output.stdout, "ok");
        assert_eq!(
            output.sandbox_policy,
            SandboxPolicy::WORKSPACE_WRITE_NO_NETWORK
        );
        assert_eq!(output.sandbox_backend, SandboxBackend::LocalWorkspace);
        assert_eq!(output.sandbox_backend.as_str(), "local-workspace");
        assert!(output.sandbox_policy.network_disabled);
    }

    #[test]
    fn runner_rejects_workdir_escape() {
        let tempdir = tempdir().expect("tempdir should be created");
        let runner =
            SandboxRunner::local_workspace(tempdir.path()).expect("runner should be created");
        let outside = tempdir.path().parent().expect("tempdir has parent");

        let error = runner
            .run_argv(&["pwd".to_owned()], outside, 30_000)
            .expect_err("outside workdir should be rejected");

        assert!(error.to_string().contains("escapes workspace"));
    }

    #[test]
    fn runner_truncates_large_output() {
        let tempdir = tempdir().expect("tempdir should be created");
        let script = tempdir.path().join("large.sh");
        fs::write(
            &script,
            "i=0\nwhile [ $i -lt 30000 ]; do printf x; i=$((i + 1)); done\n",
        )
        .expect("script should be written");
        let runner =
            SandboxRunner::local_workspace(tempdir.path()).expect("runner should be created");

        let output = runner
            .run_argv(
                &["sh".to_owned(), "large.sh".to_owned()],
                tempdir.path(),
                30_000,
            )
            .expect("command should run");

        assert!(output.success);
        assert!(output.truncated);
        assert!(output.stdout.contains("[output truncated"));
    }

    #[test]
    fn bubblewrap_backend_wraps_command_with_workspace_and_network_policy() {
        let tempdir = tempdir().expect("tempdir should be created");
        let mut runner = SandboxRunner::new(tempdir.path()).expect("runner should be created");
        runner.backend = SandboxBackend::Bubblewrap;
        runner.bubblewrap_path = Some("/usr/bin/bwrap".into());

        let (program, args, backend) = runner.command_for_backend(
            &["sh".to_owned(), "-c".to_owned(), "printf ok".to_owned()],
            tempdir.path(),
        );

        assert_eq!(program, std::path::PathBuf::from("/usr/bin/bwrap"));
        assert_eq!(backend, SandboxBackend::Bubblewrap);
        assert!(args.iter().any(|arg| arg == "--unshare-net"));
        assert!(args.iter().any(|arg| arg == "--tmpfs"));
        assert!(args.iter().any(|arg| arg == "/tmp"));
        assert!(args.iter().any(|arg| arg == "--bind"));
        assert!(args.windows(3).any(|window| {
            window[0] == "--setenv" && window[1] == "HOME" && window[2] == "/tmp/sapience-home"
        }));
        assert!(args.last().is_some_and(|arg| arg == "printf ok"));
    }

    #[test]
    fn strict_runner_requires_policy_enforcing_backend() {
        let tempdir = tempdir().expect("tempdir should be created");
        let default_runner = SandboxRunner::new(tempdir.path()).expect("runner should be created");
        let strict_runner = SandboxRunner::strict(tempdir.path());

        if default_runner.backend() == SandboxBackend::Bubblewrap {
            let strict_runner = strict_runner.expect("strict runner should use bubblewrap");
            assert_eq!(strict_runner.backend(), SandboxBackend::Bubblewrap);
        } else {
            let error = strict_runner.expect_err("strict runner should reject local fallback");
            assert!(error.to_string().contains("strict sandbox requires"));
        }
    }

    #[test]
    fn executable_override_can_pin_binary_paths() {
        let tempdir = tempdir().expect("tempdir should be created");
        let binary = tempdir.path().join("bwrap");
        fs::write(&binary, "").expect("binary placeholder should be written");

        let resolved = executable_from_override_or_path(Some(binary.as_os_str()), "missing-bwrap")
            .expect("override path should resolve");

        assert_eq!(resolved, binary);
    }

    #[test]
    fn bubblewrap_backend_rejects_writes_outside_workspace_when_available() {
        let workspace = tempdir().expect("workspace tempdir should be created");
        let outside = tempdir().expect("outside tempdir should be created");
        let runner = SandboxRunner::new(workspace.path()).expect("runner should be created");
        if runner.backend() != SandboxBackend::Bubblewrap {
            return;
        }
        let outside_file = outside.path().join("escape.txt");

        let output = runner
            .run_argv(
                &[
                    "sh".to_owned(),
                    "-c".to_owned(),
                    format!("printf escape > {}", outside_file.display()),
                ],
                workspace.path(),
                30_000,
            )
            .expect("sandbox command should run");

        assert!(!output.success);
        assert!(!outside_file.exists());
        assert_eq!(output.sandbox_backend, SandboxBackend::Bubblewrap);
    }
}
