//! Command-line entrypoint for the sapience bootstrap runtime.

use std::env;
use std::fs;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, bail};
use crossterm::cursor::MoveLeft;
use crossterm::event::{self, Event, KeyCode, KeyEvent, KeyModifiers};
use crossterm::terminal::{Clear, ClearType, disable_raw_mode, enable_raw_mode};
use sapience_model::{AnthropicModelClient, ModelClient, OpenAiModelClient};
use sapience_protocol::{SessionId, TurnEvent, UserInput};
use sapience_runtime::{
    RunningTurn, Runtime, RuntimeOptions, RuntimeSession,
    self_update::{
        CandidateUpdateCommand, CommandPlan, ExternalSweBenchHarnessPlan, FeatureRequest,
        IdleSelfUpdateMode, IdleSelfUpdatePolicy, IdleSelfUpdateScheduler, IdleSelfUpdateSource,
        IdleSelfUpdateTick, IdleSelfUpdateTickReport, IdleSelfUpdateTickStatus,
        SelfUpdateCommitPolicy, SelfUpdateExecutionOptions, SelfUpdateExecutor,
        SelfUpdateOrchestrator, SelfUpdateOrchestratorOptions, SelfUpdateOrchestratorReport,
        SelfUpdatePlanner, SelfUpdateRollbackPolicy, SelfUpdateRunOptions, SelfUpdateRunner,
        UpdateProposal, render_changelog, render_execution_changelog,
    },
};
use sapience_tools::{
    ToolRegistry, register_codex_edit_tools, register_codex_read_tools, register_self_modify_tools,
    register_shell_tools, register_swe_edit_tools, register_swe_read_tools,
    sandbox::{SandboxRunner, executable_from_env_or_path},
};
use tokio_stream::{StreamExt, wrappers::ReceiverStream};
use unicode_width::UnicodeWidthChar;

mod config;

use crate::config::{AppConfig, ModelProvider, Toolset};

const GIT_ENV: &str = "SAPIENCE_GIT";
const ENV_ENV: &str = "SAPIENCE_ENV";

#[tokio::main]
async fn main() -> Result<()> {
    let cli_args = parse_cli_args(env::args().skip(1))?;
    validate_cli_args(&cli_args)?;
    if has_self_update_command(&cli_args) {
        return Box::pin(run_self_update_command(&cli_args)).await;
    }
    if cli_args.swe_bench_instances.is_some() {
        return run_swe_bench_batch(&cli_args).await;
    }

    let prompt = load_cli_prompt(&cli_args)?;
    let workspace_root = resolve_workspace_root(cli_args.workspace.clone())?;
    if cli_args.swe_bench_reset_worktree {
        let Some(instance_path) = &cli_args.swe_bench_instance else {
            bail!("--swe-bench-reset-worktree requires --swe-bench-instance");
        };
        let instance = load_swe_bench_instance(instance_path)?;
        reset_swe_bench_worktree(&workspace_root, &instance)?;
    }
    if cli_args.require_clean_worktree {
        ensure_clean_worktree(&workspace_root)?;
    }
    let runtime = build_runtime(workspace_root.clone(), cli_args.max_model_iterations)?;

    if prompt.trim().is_empty() {
        if cli_args.output_format == OutputFormat::Json {
            bail!("--json requires a non-empty prompt");
        }
        if cli_args.swe_bench_prediction.is_some() {
            bail!("--swe-bench-prediction requires a non-empty prompt");
        }
        run_interactive(runtime, workspace_root).await
    } else {
        run_single_turn(&runtime, prompt, cli_args.output_format).await?;
        if let Some(prediction_path) = &cli_args.swe_bench_prediction {
            write_swe_bench_prediction(&workspace_root, &cli_args, prediction_path)?;
        }
        Ok(())
    }
}

fn build_runtime(
    workspace_root: PathBuf,
    max_model_iterations: Option<usize>,
) -> Result<Runtime<Box<dyn ModelClient>>> {
    let config = AppConfig::load()?;
    let tool_registry = build_tool_registry(config.tools.toolset);
    let base_instruction = config.runtime.resolve_base_instruction()?;
    let request_log_path = config.runtime.resolve_request_log_path()?;
    let model_client: Box<dyn ModelClient> = match config
        .model
        .provider
        .expect("validated config should always contain a provider")
    {
        ModelProvider::OpenAi => Box::new(OpenAiModelClient::new(config.openai.resolve())?),
        ModelProvider::Anthropic => {
            Box::new(AnthropicModelClient::new(config.anthropic.resolve())?)
        }
    };

    Ok(Runtime::new_with_options(
        model_client,
        tool_registry,
        workspace_root,
        RuntimeOptions {
            base_instruction,
            request_log_path,
            max_model_iterations: max_model_iterations.or(config.runtime.max_model_iterations),
        },
    ))
}

fn build_tool_registry(toolset: Toolset) -> ToolRegistry {
    let mut tool_registry = ToolRegistry::new();
    match toolset {
        Toolset::Codex => {
            register_codex_read_tools(&mut tool_registry);
            register_codex_edit_tools(&mut tool_registry);
        }
        Toolset::Swe => {
            register_swe_read_tools(&mut tool_registry);
            register_swe_edit_tools(&mut tool_registry);
        }
    }
    register_shell_tools(&mut tool_registry);
    register_self_modify_tools(&mut tool_registry);
    tool_registry
}

#[derive(Debug, Eq, PartialEq)]
struct CliArgs {
    workspace: Option<PathBuf>,
    prompt_file: Option<PathBuf>,
    swe_bench_instance: Option<PathBuf>,
    swe_bench_instances: Option<PathBuf>,
    swe_bench_workspace_root: Option<PathBuf>,
    swe_bench_prediction: Option<PathBuf>,
    swe_bench_report: Option<PathBuf>,
    swe_bench_reset_worktree: bool,
    require_clean_worktree: bool,
    self_update: SelfUpdateCli,
    max_model_iterations: Option<usize>,
    output_format: OutputFormat,
    prompt: String,
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
struct SelfUpdateCli {
    source: SelfUpdateSource,
    mode: SelfUpdateMode,
    include_swe_smoke: bool,
    external_swe_bench: Option<ExternalSweBenchConfig>,
    rollback_policy: SelfUpdateRollbackPolicy,
    commit_policy: SelfUpdateCommitPolicy,
    candidate_commands: Vec<String>,
    changelog_path: Option<PathBuf>,
    max_candidate_attempts: usize,
    idle_seconds: u64,
    idle_min_seconds: u64,
    idle_runs_in_window: u32,
    idle_max_runs_per_window: u32,
    idle_watch_interval_seconds: u64,
    idle_watch_max_ticks: Option<u32>,
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
struct ExternalSweBenchConfig {
    name: Option<String>,
    baseline_command: Option<String>,
    candidate_command: Option<String>,
    artifact_dir: Option<PathBuf>,
    baseline_report_path: Option<PathBuf>,
    candidate_report_path: Option<PathBuf>,
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
enum SelfUpdateSource {
    #[default]
    Off,
    FeatureRequest,
    History,
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
enum SelfUpdateMode {
    #[default]
    Plan,
    ExecuteVerification,
    RunCycle,
    IdleCheck,
    IdleWatch,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct IdleWatchState {
    observed_idle_seconds: u64,
    runs_started_in_window: u32,
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
enum OutputFormat {
    #[default]
    Human,
    Json,
}

fn parse_cli_args(args: impl IntoIterator<Item = String>) -> Result<CliArgs> {
    let mut args = args.into_iter().peekable();
    let mut workspace = None;
    let mut prompt_file = None;
    let mut swe_bench_instance = None;
    let mut swe_bench_instances = None;
    let mut swe_bench_workspace_root = None;
    let mut swe_bench_prediction = None;
    let mut swe_bench_report = None;
    let mut swe_bench_reset_worktree = false;
    let mut require_clean_worktree = false;
    let mut self_update = SelfUpdateCli::default();
    let mut max_model_iterations = None;
    let mut output_format = OutputFormat::Human;
    let mut prompt_args = Vec::new();

    while let Some(arg) = args.next() {
        if arg == "--" {
            prompt_args.extend(args);
            break;
        }

        if let Some(path) = parse_path_flag(&arg, "--workspace", &mut args)? {
            workspace = Some(path);
            continue;
        }

        if let Some(path) = parse_path_flag(&arg, "--prompt-file", &mut args)? {
            prompt_file = Some(path);
            continue;
        }

        if let Some(path) = parse_path_flag(&arg, "--swe-bench-instance", &mut args)? {
            swe_bench_instance = Some(path);
            continue;
        }

        if let Some(path) = parse_path_flag(&arg, "--swe-bench-instances", &mut args)? {
            swe_bench_instances = Some(path);
            continue;
        }

        if let Some(path) = parse_path_flag(&arg, "--swe-bench-workspace-root", &mut args)? {
            swe_bench_workspace_root = Some(path);
            continue;
        }

        if let Some(path) = parse_path_flag(&arg, "--swe-bench-prediction", &mut args)? {
            swe_bench_prediction = Some(path);
            continue;
        }

        if let Some(path) = parse_path_flag(&arg, "--swe-bench-report", &mut args)? {
            swe_bench_report = Some(path);
            continue;
        }

        if parse_self_update_value_flag(&arg, &mut args, &mut self_update)? {
            continue;
        }

        if arg == "--swe-bench-reset-worktree" {
            swe_bench_reset_worktree = true;
            continue;
        }

        if arg == "--require-clean-worktree" {
            require_clean_worktree = true;
            continue;
        }

        if parse_self_update_flag(&arg, &mut self_update) {
            continue;
        }

        if let Some(value) = parse_value_flag(&arg, "--max-model-iterations", &mut args)? {
            max_model_iterations = Some(parse_max_model_iterations(&value)?);
            continue;
        }

        if arg == "--json" {
            output_format = OutputFormat::Json;
            continue;
        }

        if let Some(value) = parse_value_flag(&arg, "--output", &mut args)? {
            output_format = parse_output_format(&value)?;
            continue;
        }

        prompt_args.push(arg);
        prompt_args.extend(args);
        break;
    }

    Ok(CliArgs {
        workspace,
        prompt_file,
        swe_bench_instance,
        swe_bench_instances,
        swe_bench_workspace_root,
        swe_bench_prediction,
        swe_bench_report,
        swe_bench_reset_worktree,
        require_clean_worktree,
        self_update,
        max_model_iterations,
        output_format,
        prompt: prompt_from_args(prompt_args),
    })
}

fn parse_self_update_flag(arg: &str, self_update: &mut SelfUpdateCli) -> bool {
    match arg {
        "--self-update-plan" => {
            self_update.source = SelfUpdateSource::FeatureRequest;
            true
        }
        "--self-update-run" => {
            self_update.source = SelfUpdateSource::FeatureRequest;
            self_update.mode = SelfUpdateMode::RunCycle;
            true
        }
        "--self-update-idle-check" => {
            self_update.source = SelfUpdateSource::History;
            self_update.mode = SelfUpdateMode::IdleCheck;
            true
        }
        "--self-update-idle-watch" => {
            self_update.source = SelfUpdateSource::History;
            self_update.mode = SelfUpdateMode::IdleWatch;
            true
        }
        "--self-update-from-history" => {
            self_update.source = SelfUpdateSource::History;
            true
        }
        "--self-update-execute-verification" => {
            self_update.mode = SelfUpdateMode::ExecuteVerification;
            true
        }
        "--self-update-include-swe-smoke" => {
            self_update.include_swe_smoke = true;
            true
        }
        "--self-update-rollback-on-reject" => {
            self_update.rollback_policy = SelfUpdateRollbackPolicy::Execute;
            true
        }
        "--self-update-commit-on-accept" => {
            self_update.commit_policy = SelfUpdateCommitPolicy::Commit;
            true
        }
        _ => false,
    }
}

fn parse_self_update_value_flag(
    arg: &str,
    args: &mut impl Iterator<Item = String>,
    self_update: &mut SelfUpdateCli,
) -> Result<bool> {
    if let Some(command) = parse_value_flag(arg, "--self-update-candidate-command", args)? {
        self_update.candidate_commands.push(command);
        return Ok(true);
    }
    if let Some(path) = parse_path_flag(arg, "--self-update-changelog", args)? {
        self_update.changelog_path = Some(path);
        return Ok(true);
    }
    if let Some(value) = parse_value_flag(arg, "--self-update-max-candidate-attempts", args)? {
        self_update.max_candidate_attempts =
            parse_nonzero_usize_flag("--self-update-max-candidate-attempts", &value)?;
        return Ok(true);
    }
    if let Some(value) = parse_value_flag(arg, "--self-update-idle-seconds", args)? {
        self_update.idle_seconds = parse_u64_flag("--self-update-idle-seconds", &value)?;
        return Ok(true);
    }
    if let Some(value) = parse_value_flag(arg, "--self-update-idle-min-seconds", args)? {
        self_update.idle_min_seconds = parse_u64_flag("--self-update-idle-min-seconds", &value)?;
        return Ok(true);
    }
    if let Some(value) = parse_value_flag(arg, "--self-update-idle-runs-in-window", args)? {
        self_update.idle_runs_in_window =
            parse_u32_flag("--self-update-idle-runs-in-window", &value)?;
        return Ok(true);
    }
    if let Some(value) = parse_value_flag(arg, "--self-update-idle-max-runs", args)? {
        self_update.idle_max_runs_per_window =
            parse_u32_flag("--self-update-idle-max-runs", &value)?;
        return Ok(true);
    }
    if let Some(value) = parse_value_flag(arg, "--self-update-idle-watch-interval", args)? {
        self_update.idle_watch_interval_seconds =
            parse_u64_flag("--self-update-idle-watch-interval", &value)?;
        return Ok(true);
    }
    if let Some(value) = parse_value_flag(arg, "--self-update-idle-watch-max-ticks", args)? {
        self_update.idle_watch_max_ticks = Some(parse_u32_flag(
            "--self-update-idle-watch-max-ticks",
            &value,
        )?);
        return Ok(true);
    }
    if let Some(value) = parse_value_flag(arg, "--self-update-external-swe-bench-name", args)? {
        self_update
            .external_swe_bench
            .get_or_insert_with(Default::default)
            .name = Some(value);
        return Ok(true);
    }
    if let Some(value) = parse_value_flag(
        arg,
        "--self-update-external-swe-bench-baseline-command",
        args,
    )? {
        self_update
            .external_swe_bench
            .get_or_insert_with(Default::default)
            .baseline_command = Some(value);
        return Ok(true);
    }
    if let Some(value) = parse_value_flag(
        arg,
        "--self-update-external-swe-bench-candidate-command",
        args,
    )? {
        self_update
            .external_swe_bench
            .get_or_insert_with(Default::default)
            .candidate_command = Some(value);
        return Ok(true);
    }
    if let Some(path) = parse_path_flag(arg, "--self-update-external-swe-bench-artifact-dir", args)?
    {
        self_update
            .external_swe_bench
            .get_or_insert_with(Default::default)
            .artifact_dir = Some(path);
        return Ok(true);
    }
    if let Some(path) = parse_path_flag(
        arg,
        "--self-update-external-swe-bench-baseline-report",
        args,
    )? {
        self_update
            .external_swe_bench
            .get_or_insert_with(Default::default)
            .baseline_report_path = Some(path);
        return Ok(true);
    }
    if let Some(path) = parse_path_flag(
        arg,
        "--self-update-external-swe-bench-candidate-report",
        args,
    )? {
        self_update
            .external_swe_bench
            .get_or_insert_with(Default::default)
            .candidate_report_path = Some(path);
        return Ok(true);
    }
    Ok(false)
}

fn validate_cli_args(args: &CliArgs) -> Result<()> {
    validate_self_update_cli_args(args)?;
    validate_swe_bench_cli_args(args)?;
    Ok(())
}

fn validate_self_update_cli_args(args: &CliArgs) -> Result<()> {
    if has_self_update_command(args) && has_swe_bench_flags(args) {
        bail!("--self-update-plan cannot be combined with SWE-bench flags");
    }

    validate_self_update_idle_flags(args)?;
    validate_self_update_candidate_flags(args)
}

fn validate_self_update_idle_flags(args: &CliArgs) -> Result<()> {
    if has_self_update_idle_policy_flags(args)
        && !matches!(
            args.self_update.mode,
            SelfUpdateMode::IdleCheck | SelfUpdateMode::IdleWatch
        )
    {
        bail!(
            "self-update idle policy flags require --self-update-idle-check or --self-update-idle-watch"
        );
    }
    Ok(())
}

fn validate_self_update_candidate_flags(args: &CliArgs) -> Result<()> {
    let candidate_run_mode = is_self_update_candidate_run_mode(args);

    if args.self_update.include_swe_smoke
        && !matches!(args.self_update.mode, SelfUpdateMode::ExecuteVerification)
        && !candidate_run_mode
    {
        bail!(
            "--self-update-include-swe-smoke requires --self-update-execute-verification, --self-update-run, or --self-update-idle-check with --self-update-candidate-command"
        );
    }
    if !args.self_update.candidate_commands.is_empty()
        && !matches!(
            args.self_update.mode,
            SelfUpdateMode::RunCycle | SelfUpdateMode::IdleCheck | SelfUpdateMode::IdleWatch
        )
    {
        bail!(
            "--self-update-candidate-command requires --self-update-run or --self-update-idle-check"
        );
    }
    if args.self_update.changelog_path.is_some() && !candidate_run_mode {
        bail!(
            "--self-update-changelog requires --self-update-run or --self-update-idle-check with --self-update-candidate-command"
        );
    }
    if args.self_update.max_candidate_attempts != 0 && !candidate_run_mode {
        bail!(
            "--self-update-max-candidate-attempts requires --self-update-run or --self-update-idle-check with --self-update-candidate-command"
        );
    }
    if args.self_update.rollback_policy == SelfUpdateRollbackPolicy::Execute && !candidate_run_mode
    {
        bail!(
            "--self-update-rollback-on-reject requires --self-update-run or --self-update-idle-check with --self-update-candidate-command"
        );
    }
    if args.self_update.commit_policy == SelfUpdateCommitPolicy::Commit && !candidate_run_mode {
        bail!(
            "--self-update-commit-on-accept requires --self-update-run or --self-update-idle-check with --self-update-candidate-command"
        );
    }
    validate_self_update_external_swe_bench_flags(args, candidate_run_mode)?;
    Ok(())
}

fn validate_self_update_external_swe_bench_flags(
    args: &CliArgs,
    candidate_run_mode: bool,
) -> Result<()> {
    let config = &args.self_update.external_swe_bench;
    let Some(config) = config.as_ref() else {
        return Ok(());
    };
    if !candidate_run_mode {
        bail!(
            "--self-update-external-swe-bench-* requires --self-update-run or --self-update-idle-check with --self-update-candidate-command"
        );
    }
    if config.name.is_none()
        || config.baseline_command.is_none()
        || config.candidate_command.is_none()
        || config.artifact_dir.is_none()
    {
        bail!(
            "--self-update-external-swe-bench-* requires name, baseline-command, candidate-command, and artifact-dir"
        );
    }
    if config.baseline_report_path.is_some() != config.candidate_report_path.is_some() {
        bail!(
            "--self-update-external-swe-bench official report mode requires both baseline-report and candidate-report"
        );
    }
    Ok(())
}

fn validate_swe_bench_cli_args(args: &CliArgs) -> Result<()> {
    if args.swe_bench_prediction.is_some()
        && args.swe_bench_instance.is_none()
        && args.swe_bench_instances.is_none()
    {
        bail!("--swe-bench-prediction requires --swe-bench-instance or --swe-bench-instances");
    }

    if args.swe_bench_instances.is_some() {
        if args.workspace.is_some() {
            bail!("--swe-bench-instances uses --swe-bench-workspace-root, not --workspace");
        }
        if args.swe_bench_instance.is_some() {
            bail!(
                "choose only one SWE-bench source: --swe-bench-instance or --swe-bench-instances"
            );
        }
        if args.prompt_file.is_some() || !args.prompt.trim().is_empty() {
            bail!(
                "--swe-bench-instances cannot be combined with an inline prompt or --prompt-file"
            );
        }
        if args.swe_bench_workspace_root.is_none() {
            bail!("--swe-bench-instances requires --swe-bench-workspace-root");
        }
        if args.swe_bench_prediction.is_none() {
            bail!("--swe-bench-instances requires --swe-bench-prediction");
        }
    } else {
        if args.swe_bench_workspace_root.is_some() {
            bail!("--swe-bench-workspace-root requires --swe-bench-instances");
        }
        if args.swe_bench_report.is_some() {
            bail!("--swe-bench-report requires --swe-bench-instances");
        }
        if args.swe_bench_reset_worktree && args.swe_bench_instance.is_none() {
            bail!(
                "--swe-bench-reset-worktree requires --swe-bench-instance or --swe-bench-instances"
            );
        }
    }
    Ok(())
}

const fn has_swe_bench_flags(args: &CliArgs) -> bool {
    args.swe_bench_instance.is_some()
        || args.swe_bench_instances.is_some()
        || args.swe_bench_workspace_root.is_some()
        || args.swe_bench_prediction.is_some()
        || args.swe_bench_report.is_some()
        || args.swe_bench_reset_worktree
}

const fn has_self_update_command(args: &CliArgs) -> bool {
    !matches!(args.self_update.source, SelfUpdateSource::Off)
        || !matches!(args.self_update.mode, SelfUpdateMode::Plan)
        || args.self_update.include_swe_smoke
        || matches!(
            args.self_update.rollback_policy,
            SelfUpdateRollbackPolicy::Execute
        )
        || matches!(
            args.self_update.commit_policy,
            SelfUpdateCommitPolicy::Commit
        )
        || !args.self_update.candidate_commands.is_empty()
        || args.self_update.changelog_path.is_some()
        || args.self_update.max_candidate_attempts != 0
        || args.self_update.idle_seconds != 0
        || args.self_update.idle_min_seconds != 0
        || args.self_update.idle_runs_in_window != 0
        || args.self_update.idle_max_runs_per_window != 0
}

const fn is_self_update_candidate_run_mode(args: &CliArgs) -> bool {
    matches!(args.self_update.mode, SelfUpdateMode::RunCycle)
        || (matches!(
            args.self_update.mode,
            SelfUpdateMode::IdleCheck | SelfUpdateMode::IdleWatch
        ) && !args.self_update.candidate_commands.is_empty())
}

const fn has_self_update_idle_policy_flags(args: &CliArgs) -> bool {
    args.self_update.idle_seconds != 0
        || args.self_update.idle_min_seconds != 0
        || args.self_update.idle_runs_in_window != 0
        || args.self_update.idle_max_runs_per_window != 0
        || args.self_update.idle_watch_interval_seconds != 0
        || args.self_update.idle_watch_max_ticks.is_some()
}

fn parse_path_flag(
    arg: &str,
    flag: &str,
    args: &mut impl Iterator<Item = String>,
) -> Result<Option<PathBuf>> {
    parse_value_flag(arg, flag, args).map(|value| value.map(PathBuf::from))
}

fn parse_value_flag(
    arg: &str,
    flag: &str,
    args: &mut impl Iterator<Item = String>,
) -> Result<Option<String>> {
    let inline_prefix = format!("{flag}=");
    if let Some(value) = arg.strip_prefix(&inline_prefix) {
        if value.is_empty() {
            bail!("{flag} requires a value");
        }
        return Ok(Some(value.to_owned()));
    }

    if arg != flag {
        return Ok(None);
    }

    let Some(value) = args.next() else {
        bail!("{flag} requires a value");
    };
    if value.is_empty() {
        bail!("{flag} requires a value");
    }
    Ok(Some(value))
}

fn parse_max_model_iterations(value: &str) -> Result<usize> {
    let parsed = value
        .parse::<usize>()
        .with_context(|| format!("invalid --max-model-iterations value: {value}"))?;
    if parsed == 0 {
        bail!("--max-model-iterations must be greater than 0");
    }
    Ok(parsed)
}

fn parse_u64_flag(flag: &str, value: &str) -> Result<u64> {
    value
        .parse::<u64>()
        .with_context(|| format!("invalid {flag} value: {value}"))
}

fn parse_u32_flag(flag: &str, value: &str) -> Result<u32> {
    value
        .parse::<u32>()
        .with_context(|| format!("invalid {flag} value: {value}"))
}

fn parse_nonzero_usize_flag(flag: &str, value: &str) -> Result<usize> {
    let parsed = value
        .parse::<usize>()
        .with_context(|| format!("invalid {flag} value: {value}"))?;
    if parsed == 0 {
        bail!("{flag} must be greater than 0");
    }
    Ok(parsed)
}

fn parse_output_format(value: &str) -> Result<OutputFormat> {
    match value {
        "human" => Ok(OutputFormat::Human),
        "json" | "jsonl" => Ok(OutputFormat::Json),
        "" => bail!("--output requires a value"),
        other => bail!("unsupported output format: {other}"),
    }
}

fn load_cli_prompt(args: &CliArgs) -> Result<String> {
    let inline_prompt = args.prompt.trim();
    let source_count = usize::from(!inline_prompt.is_empty())
        + usize::from(args.prompt_file.is_some())
        + usize::from(args.swe_bench_instance.is_some());
    if source_count > 1 {
        bail!(
            "choose only one prompt source: inline prompt, --prompt-file, or --swe-bench-instance"
        );
    }

    if let Some(prompt_file) = &args.prompt_file {
        return fs::read_to_string(prompt_file)
            .with_context(|| format!("failed to read prompt file {}", prompt_file.display()));
    }

    let Some(instance_path) = &args.swe_bench_instance else {
        return Ok(args.prompt.clone());
    };

    let instance = load_swe_bench_instance(instance_path)?;
    render_swe_bench_prompt(&instance)
}

async fn run_self_update_command(args: &CliArgs) -> Result<()> {
    let request = load_cli_prompt(args)?;
    let trimmed_request = request.trim();
    if trimmed_request.is_empty() {
        bail!("self-update commands require an inline prompt or --prompt-file");
    }

    let workspace_root = resolve_workspace_root(args.workspace.clone())?;
    if matches!(args.self_update.mode, SelfUpdateMode::IdleCheck) {
        return Box::pin(run_self_update_idle_check(
            args,
            workspace_root,
            trimmed_request,
        ))
        .await;
    }
    if matches!(args.self_update.mode, SelfUpdateMode::IdleWatch) {
        return Box::pin(run_self_update_idle_watch(
            args,
            workspace_root,
            trimmed_request,
        ))
        .await;
    }

    let planner = SelfUpdatePlanner::for_workspace(workspace_root.clone());
    let proposal = if matches!(args.self_update.source, SelfUpdateSource::History) {
        planner.propose_from_history(trimmed_request.lines())
    } else {
        planner.propose_feature(FeatureRequest::new(trimmed_request.to_owned()))
    };

    if matches!(args.self_update.mode, SelfUpdateMode::RunCycle) {
        return run_self_update_cycle(args, workspace_root, trimmed_request).await;
    }

    if matches!(args.self_update.mode, SelfUpdateMode::ExecuteVerification) {
        let report = SelfUpdateExecutor::for_workspace(workspace_root)?.execute_verification(
            &proposal,
            SelfUpdateExecutionOptions {
                run_swe_smoke: args.self_update.include_swe_smoke,
                ..SelfUpdateExecutionOptions::default()
            },
        )?;
        let git_trace = sapience_runtime::self_update::SelfUpdateGitTrace {
            baseline_ref: String::new(),
            final_ref: String::new(),
            accepted_commit: None,
            changelog_path: None,
        };
        let changelog = render_execution_changelog(&proposal, &report, &git_trace);
        match args.output_format {
            OutputFormat::Human => {
                println!("{changelog}");
            }
            OutputFormat::Json => {
                serde_json::to_writer_pretty(
                    io::stdout(),
                    &serde_json::json!({
                        "proposal": proposal,
                        "report": report,
                        "changelog": changelog,
                    }),
                )?;
                println!();
            }
        }
        return Ok(());
    }

    match args.output_format {
        OutputFormat::Human => {
            println!("{}", render_changelog(&proposal, None));
            println!("\n{}", proposal.implementation_prompt);
        }
        OutputFormat::Json => {
            serde_json::to_writer_pretty(io::stdout(), &proposal)?;
            println!();
        }
    }
    Ok(())
}

async fn run_self_update_cycle(
    args: &CliArgs,
    workspace_root: PathBuf,
    request: &str,
) -> Result<()> {
    let candidate_commands = build_self_update_candidate_commands(args);
    if candidate_commands.is_empty() {
        return run_model_self_update_cycle(args, workspace_root, request).await;
    }

    let changelog_path = args
        .self_update
        .changelog_path
        .clone()
        .unwrap_or_else(|| "docs/self-update-changelog.md".into());
    let commit_message = "self-update-accepted-change".to_owned();
    let options = SelfUpdateOrchestratorOptions {
        candidate_commands,
        run_swe_smoke: true,
        external_swe_bench: build_self_update_external_swe_bench(args),
        commit_on_accept: args.self_update.commit_policy == SelfUpdateCommitPolicy::Commit,
        rollback_on_reject: args.self_update.rollback_policy == SelfUpdateRollbackPolicy::Execute,
        changelog_path,
        attempt_ledger_path: "docs/self-update-attempts.jsonl".into(),
        commit_message: Some(commit_message),
        max_candidate_attempts: args.self_update.max_candidate_attempts.max(1),
        ..SelfUpdateOrchestratorOptions::default()
    };
    let orchestrator = SelfUpdateOrchestrator::for_workspace(&workspace_root)?;
    let orchestrated = if matches!(args.self_update.source, SelfUpdateSource::History) {
        orchestrator.evolve_from_history(request, options)?
    } else {
        orchestrator.evolve_from_request(FeatureRequest::new(request.to_owned()), options)?
    };
    let report = orchestrated
        .run_report
        .context("orchestrated self-update did not produce a run report")?;

    match args.output_format {
        OutputFormat::Human => println!("{}", report.summary),
        OutputFormat::Json => {
            serde_json::to_writer_pretty(io::stdout(), &report)?;
            println!();
        }
    }
    Ok(())
}

async fn run_model_self_update_cycle(
    args: &CliArgs,
    workspace_root: PathBuf,
    request: &str,
) -> Result<()> {
    let planner = SelfUpdatePlanner::for_workspace(workspace_root.clone());
    let proposal = if matches!(args.self_update.source, SelfUpdateSource::History) {
        planner.propose_from_history(request.lines())
    } else {
        planner.propose_feature(FeatureRequest::new(request.to_owned()))
    };
    let runtime = build_runtime(workspace_root.clone(), args.max_model_iterations)?;
    let session = runtime.start_session(SessionId("self-update-cycle".to_owned()));
    session.set_goal_plan(Some(proposal.goal_plan.clone()))?;
    session.set_self_update_prompt(Some(proposal.implementation_prompt.clone()))?;

    let orchestrated =
        run_model_self_update_for_proposal(args, workspace_root, proposal, session).await?;
    let report = orchestrated
        .run_report
        .as_ref()
        .context("model self-update did not produce a run report")?;

    match args.output_format {
        OutputFormat::Human => println!("{}", report.summary),
        OutputFormat::Json => {
            serde_json::to_writer_pretty(io::stdout(), &orchestrated)?;
            println!();
        }
    }
    Ok(())
}

async fn run_model_self_update_for_proposal(
    args: &CliArgs,
    workspace_root: PathBuf,
    proposal: UpdateProposal,
    session: RuntimeSession<Box<dyn ModelClient>>,
) -> Result<SelfUpdateOrchestratorReport> {
    run_model_self_update_for_proposal_with_options(
        workspace_root,
        proposal,
        session,
        build_model_self_update_options(args),
    )
    .await
}

async fn run_model_self_update_for_proposal_with_options(
    workspace_root: PathBuf,
    proposal: UpdateProposal,
    session: RuntimeSession<Box<dyn ModelClient>>,
    options: SelfUpdateOrchestratorOptions,
) -> Result<SelfUpdateOrchestratorReport> {
    let implementation_prompt = proposal.implementation_prompt.clone();
    SelfUpdateRunner::for_workspace(&workspace_root)?
        .run_proposal_with_async_candidate_hook_attempts(proposal, options, |_| {
            let implementation_prompt = implementation_prompt.clone();
            async {
                let outcome = run_session_turn_silent(&session, implementation_prompt).await?;
                Ok(vec![candidate_turn_result(outcome)])
            }
        })
        .await
}

fn build_model_self_update_options(args: &CliArgs) -> SelfUpdateOrchestratorOptions {
    SelfUpdateOrchestratorOptions {
        candidate_commands: Vec::new(),
        external_swe_bench: build_self_update_external_swe_bench(args),
        run_swe_smoke: true,
        rollback_on_reject: args.self_update.rollback_policy == SelfUpdateRollbackPolicy::Execute,
        commit_on_accept: args.self_update.commit_policy == SelfUpdateCommitPolicy::Commit,
        changelog_path: args
            .self_update
            .changelog_path
            .clone()
            .unwrap_or_else(|| "docs/self-update-changelog.md".into()),
        attempt_ledger_path: "docs/self-update-attempts.jsonl".into(),
        commit_message: Some("self-update-accepted-change".to_owned()),
        max_candidate_attempts: args.self_update.max_candidate_attempts.max(1),
        ..SelfUpdateOrchestratorOptions::default()
    }
}

fn build_self_update_external_swe_bench(args: &CliArgs) -> Option<ExternalSweBenchHarnessPlan> {
    let config = args.self_update.external_swe_bench.as_ref()?;
    let name = config.name.as_ref()?;
    let baseline_command = config.baseline_command.as_ref()?;
    let candidate_command = config.candidate_command.as_ref()?;
    let artifact_dir = config.artifact_dir.as_ref()?;

    let mut plan = ExternalSweBenchHarnessPlan::new(
        name.clone(),
        CommandPlan::exec(
            format!("{name} baseline external SWE-bench"),
            baseline_command.clone(),
            600_000,
        ),
        CommandPlan::exec(
            format!("{name} candidate external SWE-bench"),
            candidate_command.clone(),
            600_000,
        ),
    )
    .with_artifact_dir(artifact_dir.clone());
    if let (Some(baseline_report), Some(candidate_report)) =
        (&config.baseline_report_path, &config.candidate_report_path)
    {
        plan = plan.with_official_report_paths(baseline_report.clone(), candidate_report.clone());
    }
    Some(plan)
}

async fn run_self_update_idle_check(
    args: &CliArgs,
    workspace_root: PathBuf,
    history: &str,
) -> Result<()> {
    let report = Box::pin(run_self_update_idle_tick(
        args,
        &workspace_root,
        history,
        args.self_update.idle_seconds,
        args.self_update.idle_runs_in_window,
    ))
    .await?;

    match args.output_format {
        OutputFormat::Human => {
            println!("{}", report.summary);
            if let Some(goal_plan) = &report.goal_plan {
                println!("active goals: {}", goal_plan.active_goals.len());
                println!("rationale: {}", goal_plan.rationale);
            }
        }
        OutputFormat::Json => {
            serde_json::to_writer_pretty(io::stdout(), &report)?;
            println!();
        }
    }
    Ok(())
}

async fn run_self_update_idle_watch(
    args: &CliArgs,
    workspace_root: PathBuf,
    history: &str,
) -> Result<()> {
    let interval_seconds = args.self_update.idle_watch_interval_seconds.max(1);
    let max_ticks = args.self_update.idle_watch_max_ticks;
    let mut tick_count = 0_u32;
    let mut watch_state = IdleWatchState {
        observed_idle_seconds: args.self_update.idle_seconds,
        runs_started_in_window: args.self_update.idle_runs_in_window,
    };
    loop {
        tick_count = tick_count.saturating_add(1);
        let (idle_seconds, runs_started_in_window) =
            next_idle_watch_tick(&mut watch_state, interval_seconds);
        let report = Box::pin(run_self_update_idle_tick(
            args,
            &workspace_root,
            history,
            idle_seconds,
            runs_started_in_window,
        ))
        .await?;
        match args.output_format {
            OutputFormat::Human => println!("idle watch tick {tick_count}: {}", report.summary),
            OutputFormat::Json => {
                serde_json::to_writer_pretty(
                    io::stdout(),
                    &serde_json::json!({
                        "tick": tick_count,
                        "report": report,
                    }),
                )?;
                println!();
            }
        }
        if matches!(
            report.status,
            IdleSelfUpdateTickStatus::Proposed | IdleSelfUpdateTickStatus::Ran
        ) {
            record_idle_watch_update_started(&mut watch_state);
        }
        if max_ticks.is_some_and(|limit| tick_count >= limit) {
            break;
        }
        tokio::time::sleep(Duration::from_secs(interval_seconds)).await;
    }
    Ok(())
}

async fn run_self_update_idle_tick(
    args: &CliArgs,
    workspace_root: &Path,
    history: &str,
    idle_seconds: u64,
    runs_started_in_window: u32,
) -> Result<IdleSelfUpdateTickReport> {
    let candidate_commands = build_self_update_candidate_commands(args);
    if candidate_commands.is_empty() {
        return Box::pin(run_model_idle_self_update_tick(
            args,
            workspace_root,
            history,
            idle_seconds,
            runs_started_in_window,
        ))
        .await;
    }
    let policy = IdleSelfUpdatePolicy {
        enabled: true,
        min_idle_seconds: args.self_update.idle_min_seconds,
        require_clean_worktree: args.require_clean_worktree,
        max_runs_per_window: args.self_update.idle_max_runs_per_window,
    };
    IdleSelfUpdateScheduler::for_workspace(workspace_root, policy)?.tick(IdleSelfUpdateTick {
        idle_seconds,
        runs_started_in_window,
        source: IdleSelfUpdateSource::History(history.to_owned()),
        mode: IdleSelfUpdateMode::Run(Box::new(SelfUpdateRunOptions {
            candidate_commands,
            verification_override: None,
            external_swe_bench: build_self_update_external_swe_bench(args),
            verification: SelfUpdateExecutionOptions {
                run_swe_smoke: true,
                ..SelfUpdateExecutionOptions::default()
            },
            rollback_policy: args.self_update.rollback_policy,
            commit_policy: args.self_update.commit_policy,
            changelog_path: args
                .self_update
                .changelog_path
                .clone()
                .unwrap_or_else(|| "docs/self-update-changelog.md".into()),
            commit_message: "self-update-accepted-change".to_owned(),
            max_candidate_attempts: args.self_update.max_candidate_attempts.max(1),
        })),
    })
}

async fn run_model_idle_self_update_tick(
    args: &CliArgs,
    workspace_root: &Path,
    history: &str,
    idle_seconds: u64,
    runs_started_in_window: u32,
) -> Result<IdleSelfUpdateTickReport> {
    Box::pin(run_model_idle_self_update_tick_inner(
        args,
        workspace_root,
        history,
        idle_seconds,
        runs_started_in_window,
        |_, workspace_root| async move {
            let runtime = build_runtime(workspace_root, args.max_model_iterations)?;
            let session = runtime.start_session(SessionId("idle-self-update-cycle".to_owned()));
            Ok((session, build_model_self_update_options(args)))
        },
    ))
    .await
}

#[cfg(test)]
async fn run_model_idle_self_update_tick_with_runtime(
    args: &CliArgs,
    workspace_root: &Path,
    history: &str,
    idle_seconds: u64,
    runs_started_in_window: u32,
    session: RuntimeSession<Box<dyn ModelClient>>,
    options: SelfUpdateOrchestratorOptions,
) -> Result<IdleSelfUpdateTickReport> {
    Box::pin(run_model_idle_self_update_tick_inner(
        args,
        workspace_root,
        history,
        idle_seconds,
        runs_started_in_window,
        |_, _| async { Ok((session, options)) },
    ))
    .await
}

async fn run_model_idle_self_update_tick_inner<F, Fut>(
    args: &CliArgs,
    workspace_root: &Path,
    history: &str,
    idle_seconds: u64,
    runs_started_in_window: u32,
    build_candidate_runtime: F,
) -> Result<IdleSelfUpdateTickReport>
where
    F: FnOnce(UpdateProposal, PathBuf) -> Fut,
    Fut: std::future::Future<
            Output = Result<(
                RuntimeSession<Box<dyn ModelClient>>,
                SelfUpdateOrchestratorOptions,
            )>,
        >,
{
    let policy = IdleSelfUpdatePolicy {
        enabled: true,
        min_idle_seconds: args.self_update.idle_min_seconds,
        require_clean_worktree: args.require_clean_worktree,
        max_runs_per_window: args.self_update.idle_max_runs_per_window,
    };
    let mut report = IdleSelfUpdateScheduler::for_workspace(workspace_root, policy)?.tick(
        IdleSelfUpdateTick {
            idle_seconds,
            runs_started_in_window,
            source: IdleSelfUpdateSource::History(history.to_owned()),
            mode: IdleSelfUpdateMode::ProposalOnly,
        },
    )?;
    if report.status != IdleSelfUpdateTickStatus::Proposed {
        return Ok(report);
    }

    let proposal = report
        .proposal
        .clone()
        .context("idle self-update proposed without proposal details")?;
    let (session, options) =
        build_candidate_runtime(proposal.clone(), workspace_root.to_path_buf()).await?;
    session.set_goal_plan(Some(proposal.goal_plan.clone()))?;
    session.set_self_update_prompt(Some(proposal.implementation_prompt.clone()))?;

    let orchestrated = run_model_self_update_for_proposal_with_options(
        workspace_root.to_path_buf(),
        proposal,
        session,
        options,
    )
    .await?;
    let run_report = orchestrated
        .run_report
        .context("idle model self-update did not produce a run report")?;
    report.status = IdleSelfUpdateTickStatus::Ran;
    report.summary = orchestrated.summary;
    report.goal_plan = Some(run_report.proposal.goal_plan.clone());
    report.run_report = Some(run_report);
    Ok(report)
}

const fn next_idle_watch_tick(state: &mut IdleWatchState, interval_seconds: u64) -> (u64, u32) {
    state.observed_idle_seconds = state.observed_idle_seconds.saturating_add(interval_seconds);
    (state.observed_idle_seconds, state.runs_started_in_window)
}

const fn record_idle_watch_update_started(state: &mut IdleWatchState) {
    state.runs_started_in_window = state.runs_started_in_window.saturating_add(1);
    state.observed_idle_seconds = 0;
}

fn build_self_update_candidate_commands(args: &CliArgs) -> Vec<CandidateUpdateCommand> {
    args.self_update
        .candidate_commands
        .iter()
        .map(|command| {
            CandidateUpdateCommand::new(CommandPlan::exec(
                "candidate update command",
                command.clone(),
                600_000,
            ))
        })
        .collect()
}

fn load_swe_bench_instance(path: &Path) -> Result<serde_json::Value> {
    let raw = fs::read_to_string(path)
        .with_context(|| format!("failed to read SWE-bench instance {}", path.display()))?;
    serde_json::from_str::<serde_json::Value>(&raw)
        .with_context(|| format!("failed to parse SWE-bench instance JSON {}", path.display()))
}

fn load_swe_bench_instances(path: &Path) -> Result<Vec<serde_json::Value>> {
    let raw = fs::read_to_string(path)
        .with_context(|| format!("failed to read SWE-bench instances {}", path.display()))?;
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        bail!("SWE-bench instances file is empty: {}", path.display());
    }

    let instances = if trimmed.starts_with('[') {
        serde_json::from_str::<Vec<serde_json::Value>>(trimmed).with_context(|| {
            format!(
                "failed to parse SWE-bench instances JSON array {}",
                path.display()
            )
        })?
    } else {
        raw.lines()
            .enumerate()
            .filter_map(|(index, line)| {
                let line = line.trim();
                (!line.is_empty()).then_some((index + 1, line))
            })
            .map(|(line_number, line)| {
                serde_json::from_str::<serde_json::Value>(line).with_context(|| {
                    format!(
                        "failed to parse SWE-bench JSONL instance {}:{}",
                        path.display(),
                        line_number
                    )
                })
            })
            .collect::<Result<Vec<_>>>()?
    };

    if instances.is_empty() {
        bail!(
            "SWE-bench instances file contains no instances: {}",
            path.display()
        );
    }
    Ok(instances)
}

fn render_swe_bench_prompt(instance: &serde_json::Value) -> Result<String> {
    let Some(instance) = instance.as_object() else {
        bail!("SWE-bench instance JSON must be an object");
    };

    let instance_id =
        optional_json_string(instance, "instance_id")?.unwrap_or("<unknown-instance>");
    let repo = optional_json_string(instance, "repo")?.unwrap_or("<unknown-repo>");
    let base_commit =
        optional_json_string(instance, "base_commit")?.unwrap_or("<unknown-base-commit>");
    let problem_statement = required_json_string(instance, "problem_statement")?;
    let hints_text = optional_json_string(instance, "hints_text")?;
    let test_patch = optional_json_string(instance, "test_patch")?;

    let mut sections = vec![
        "# SWE-bench Verified Repair Task".to_owned(),
        String::new(),
        format!("Instance: {instance_id}"),
        format!("Repository: {repo}"),
        format!("Base commit: {base_commit}"),
        String::new(),
        "You are working in a checked-out repository for this instance. Fix the bug described below.".to_owned(),
        "Do not edit tests unless the task explicitly requires it. Prefer the smallest correct source change.".to_owned(),
        "Inspect the code, reproduce the issue when possible, edit the implementation, and run targeted tests.".to_owned(),
        "Finish with a concise summary of the change and the validation performed.".to_owned(),
        String::new(),
        "## Problem Statement".to_owned(),
        String::new(),
        problem_statement.trim().to_owned(),
    ];

    if let Some(hints_text) = hints_text.filter(|text| !text.trim().is_empty()) {
        sections.extend([
            String::new(),
            "## Hints".to_owned(),
            String::new(),
            hints_text.trim().to_owned(),
        ]);
    }

    if let Some(test_patch) = test_patch.filter(|text| !text.trim().is_empty()) {
        sections.extend([
            String::new(),
            "## Test Patch Reference".to_owned(),
            String::new(),
            "The benchmark verifier may apply or use this patch. Treat it as a testing reference, not as implementation code to copy blindly.".to_owned(),
            "If you temporarily apply these tests locally, remove test-only changes before finishing so the final prediction contains only the implementation fix.".to_owned(),
            String::new(),
            "```diff".to_owned(),
            test_patch.trim().to_owned(),
            "```".to_owned(),
        ]);
    }

    sections.extend([
        String::new(),
        "## Expected Workflow".to_owned(),
        String::new(),
        "1. Inspect relevant files before editing.".to_owned(),
        "2. Reproduce or localize the failure with the narrowest practical command.".to_owned(),
        "3. Patch the source code.".to_owned(),
        "4. Run targeted tests, then broader tests if practical.".to_owned(),
        "5. Stop when the repository is fixed or a concrete blocker is found.".to_owned(),
    ]);

    Ok(format!("{}\n", sections.join("\n")))
}

async fn run_swe_bench_batch(args: &CliArgs) -> Result<()> {
    let Some(instances_path) = &args.swe_bench_instances else {
        bail!("--swe-bench-instances is required");
    };
    let Some(workspace_root) = &args.swe_bench_workspace_root else {
        bail!("--swe-bench-workspace-root is required");
    };
    let Some(prediction_path) = &args.swe_bench_prediction else {
        bail!("--swe-bench-prediction is required");
    };

    let workspace_root = resolve_existing_dir(workspace_root)?;
    let instances = load_swe_bench_instances(instances_path)?;
    let mut failures = Vec::new();

    for (index, instance) in instances.iter().enumerate() {
        let instance_id = swe_bench_instance_id(instance)?;
        print_batch_status(
            args.output_format,
            &format!(
                "SWE-bench instance {}/{}: {}",
                index + 1,
                instances.len(),
                instance_id
            ),
        )?;

        let result = run_swe_bench_batch_instance(
            args,
            instance,
            &workspace_root,
            prediction_path,
            args.output_format,
        )
        .await;

        match result {
            Ok(workspace) => {
                append_swe_bench_report(
                    args.swe_bench_report.as_deref(),
                    instance_id,
                    "completed",
                    &workspace,
                    None,
                )?;
            }
            Err(error) => {
                let message = error.to_string();
                let workspace = resolve_swe_bench_instance_workspace(instance, &workspace_root)
                    .unwrap_or_else(|_| workspace_root.join(instance_id));
                append_swe_bench_report(
                    args.swe_bench_report.as_deref(),
                    instance_id,
                    "failed",
                    &workspace,
                    Some(&message),
                )?;
                failures.push(format!("{instance_id}: {message}"));
            }
        }
    }

    if failures.is_empty() {
        Ok(())
    } else {
        bail!(
            "{} SWE-bench instance(s) failed:\n{}",
            failures.len(),
            failures.join("\n")
        )
    }
}

async fn run_swe_bench_batch_instance(
    args: &CliArgs,
    instance: &serde_json::Value,
    workspace_root: &Path,
    prediction_path: &Path,
    output_format: OutputFormat,
) -> Result<PathBuf> {
    let workspace = resolve_swe_bench_instance_workspace(instance, workspace_root)?;
    if args.swe_bench_reset_worktree {
        reset_swe_bench_worktree(&workspace, instance)?;
    }
    if args.require_clean_worktree {
        ensure_clean_worktree(&workspace)?;
    }

    let prompt = render_swe_bench_prompt(instance)?;
    let runtime = build_runtime(workspace.clone(), args.max_model_iterations)?;
    run_single_turn(&runtime, prompt, output_format).await?;
    write_swe_bench_prediction_for_instance(&workspace, instance, prediction_path)?;
    Ok(workspace)
}

fn print_batch_status(output_format: OutputFormat, message: &str) -> Result<()> {
    match output_format {
        OutputFormat::Human => {
            println!("{message}");
            Ok(())
        }
        OutputFormat::Json => {
            writeln!(io::stderr(), "{message}")?;
            Ok(())
        }
    }
}

fn write_swe_bench_prediction(
    workspace_root: &Path,
    args: &CliArgs,
    prediction_path: &Path,
) -> Result<()> {
    let Some(instance_path) = &args.swe_bench_instance else {
        bail!("--swe-bench-prediction requires --swe-bench-instance");
    };
    let instance = load_swe_bench_instance(instance_path)?;
    write_swe_bench_prediction_for_instance(workspace_root, &instance, prediction_path)
}

fn write_swe_bench_prediction_for_instance(
    workspace_root: &Path,
    instance: &serde_json::Value,
    prediction_path: &Path,
) -> Result<()> {
    let Some(instance) = instance.as_object() else {
        bail!("SWE-bench instance JSON must be an object");
    };
    let instance_id = required_json_string(instance, "instance_id")?;
    let model_patch = collect_git_diff_for_prediction(workspace_root)?;
    let prediction = serde_json::json!({
        "instance_id": instance_id,
        "model_name_or_path": "sapience",
        "model_patch": model_patch,
    });

    if let Some(parent) = prediction_path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
    {
        fs::create_dir_all(parent).with_context(|| {
            format!(
                "failed to create prediction output directory {}",
                parent.display()
            )
        })?;
    }

    let mut file = fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(prediction_path)
        .with_context(|| {
            format!(
                "failed to open SWE-bench prediction output {}",
                prediction_path.display()
            )
        })?;
    serde_json::to_writer(&mut file, &prediction)?;
    writeln!(file)?;
    Ok(())
}

fn append_swe_bench_report(
    report_path: Option<&Path>,
    instance_id: &str,
    status: &str,
    workspace: &Path,
    error: Option<&str>,
) -> Result<()> {
    let Some(report_path) = report_path else {
        return Ok(());
    };

    if let Some(parent) = report_path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
    {
        fs::create_dir_all(parent).with_context(|| {
            format!(
                "failed to create SWE-bench report directory {}",
                parent.display()
            )
        })?;
    }

    let report = serde_json::json!({
        "instance_id": instance_id,
        "status": status,
        "workspace": workspace.display().to_string(),
        "error": error,
    });
    let mut file = fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(report_path)
        .with_context(|| {
            format!(
                "failed to open SWE-bench report output {}",
                report_path.display()
            )
        })?;
    serde_json::to_writer(&mut file, &report)?;
    writeln!(file)?;
    Ok(())
}

fn swe_bench_instance_id(instance: &serde_json::Value) -> Result<&str> {
    let Some(instance) = instance.as_object() else {
        bail!("SWE-bench instance JSON must be an object");
    };
    required_json_string(instance, "instance_id")
}

fn resolve_swe_bench_instance_workspace(
    instance: &serde_json::Value,
    workspace_root: &Path,
) -> Result<PathBuf> {
    let Some(instance) = instance.as_object() else {
        bail!("SWE-bench instance JSON must be an object");
    };
    let instance_id = required_json_string(instance, "instance_id")?;
    let workspace = optional_json_string(instance, "workspace")?
        .map_or_else(|| workspace_root.join(instance_id), PathBuf::from);
    let workspace = if workspace.is_absolute() {
        workspace
    } else {
        workspace_root.join(workspace)
    };
    resolve_existing_dir(&workspace)
}

fn reset_swe_bench_worktree(workspace: &Path, instance: &serde_json::Value) -> Result<()> {
    let Some(instance) = instance.as_object() else {
        bail!("SWE-bench instance JSON must be an object");
    };
    let base_commit = required_json_string(instance, "base_commit")?;

    git_output_with_status(workspace, &["reset", "--hard", base_commit], None)?;
    git_output_with_status(workspace, &["clean", "-fd"], None)?;
    Ok(())
}

fn collect_git_diff_for_prediction(workspace_root: &Path) -> Result<String> {
    let mut diff =
        git_output_with_status(workspace_root, &["diff", "--binary", "--no-ext-diff"], None)?;
    let untracked = git_output(
        workspace_root,
        &["ls-files", "--others", "--exclude-standard", "-z"],
        None,
    )?;
    let temp_empty_file = std::env::temp_dir().join(format!(
        "sapience-empty-diff-{}-{}",
        std::process::id(),
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |duration| duration.as_nanos())
    ));
    fs::File::create(&temp_empty_file).with_context(|| {
        format!(
            "failed to create temporary empty file for prediction diff {}",
            temp_empty_file.display()
        )
    })?;
    for path in untracked.split('\0').filter(|path| !path.trim().is_empty()) {
        let untracked_diff = git_output_allowing_diff_exit(
            workspace_root,
            &[
                "diff",
                "--binary",
                "--no-ext-diff",
                "--no-index",
                "--",
                temp_empty_file.to_string_lossy().as_ref(),
                path,
            ],
            None,
        )?;
        let untracked_diff = rewrite_untracked_diff_headers(&untracked_diff, path);
        if !untracked_diff.is_empty() {
            if !diff.ends_with('\n') && !diff.is_empty() {
                diff.push('\n');
            }
            diff.push_str(&untracked_diff);
            if !diff.ends_with('\n') {
                diff.push('\n');
            }
        }
    }
    let _ = fs::remove_file(&temp_empty_file);
    Ok(diff)
}

fn rewrite_untracked_diff_headers(diff: &str, path: &str) -> String {
    let mut lines = diff.lines();
    let Some(first_line) = lines.next() else {
        return String::new();
    };
    let Some(second_line) = lines.next() else {
        return diff.to_owned();
    };
    let mut rewritten = String::new();
    rewritten.push_str("diff --git a/");
    rewritten.push_str(path);
    rewritten.push_str(" b/");
    rewritten.push_str(path);
    rewritten.push('\n');
    rewritten.push_str(&first_line.replacen("diff --git", "index", 1));
    rewritten.push('\n');
    rewritten.push_str("--- a/");
    rewritten.push_str(path);
    rewritten.push('\n');
    rewritten.push_str("+++ b/");
    rewritten.push_str(path);
    rewritten.push('\n');
    for line in lines {
        rewritten.push_str(line);
        rewritten.push('\n');
    }
    if !second_line.is_empty()
        && !second_line.starts_with("--- ")
        && !second_line.starts_with("+++")
    {
        rewritten.push_str(second_line);
        rewritten.push('\n');
    }
    rewritten
}

fn git_output(
    workspace_root: &std::path::Path,
    args: &[&str],
    envs: Option<&[(&str, &str)]>,
) -> Result<String> {
    let output = git_output_with_status(workspace_root, args, envs)?;
    Ok(output)
}

fn git_output_allowing_diff_exit(
    workspace_root: &std::path::Path,
    args: &[&str],
    envs: Option<&[(&str, &str)]>,
) -> Result<String> {
    let command = git_sandbox_command(args, envs);
    let output = SandboxRunner::strict(workspace_root)?
        .run_argv(&command, workspace_root, 600_000)
        .with_context(|| {
            format!(
                "failed to execute sandboxed git {} in {}",
                args.join(" "),
                workspace_root.display()
            )
        })?;
    if output.success || output.exit_code == Some(1) {
        Ok(output.stdout)
    } else {
        bail!(
            "git {} failed with status {}: {}",
            args.join(" "),
            output
                .exit_code
                .map_or_else(|| "unknown".to_owned(), |code| code.to_string()),
            output.stderr
        )
    }
}

fn git_output_with_status(
    workspace_root: &std::path::Path,
    args: &[&str],
    envs: Option<&[(&str, &str)]>,
) -> Result<String> {
    let command = git_sandbox_command(args, envs);
    let output = SandboxRunner::strict(workspace_root)?
        .run_argv(&command, workspace_root, 600_000)
        .with_context(|| {
            format!(
                "failed to execute sandboxed git {} in {}",
                args.join(" "),
                workspace_root.display()
            )
        })?;
    if !output.success {
        bail!(
            "git {} failed with status {}: {}",
            args.join(" "),
            output
                .exit_code
                .map_or_else(|| "unknown".to_owned(), |code| code.to_string()),
            output.stderr
        );
    }
    Ok(output.stdout)
}

fn git_sandbox_command(args: &[&str], envs: Option<&[(&str, &str)]>) -> Vec<String> {
    git_sandbox_command_with_binaries(
        args,
        envs,
        executable_from_env_or_path(ENV_ENV, "env")
            .map(|path| path.display().to_string())
            .as_deref(),
        executable_from_env_or_path(GIT_ENV, "git")
            .map(|path| path.display().to_string())
            .as_deref(),
    )
}

fn git_sandbox_command_with_binaries(
    args: &[&str],
    envs: Option<&[(&str, &str)]>,
    env_binary: Option<&str>,
    git_binary: Option<&str>,
) -> Vec<String> {
    let mut command = Vec::new();
    if let Some(envs) = envs {
        command.push(binary_from_override_or_name(env_binary, "env"));
        for (key, value) in envs {
            command.push(format!("{key}={value}"));
        }
    }
    command.push(binary_from_override_or_name(git_binary, "git"));
    command.extend(args.iter().map(|arg| (*arg).to_owned()));
    command
}

fn binary_from_override_or_name(override_value: Option<&str>, fallback_name: &str) -> String {
    override_value
        .filter(|value| !value.trim().is_empty())
        .map_or_else(|| fallback_name.to_owned(), str::to_owned)
}

fn required_json_string<'a>(
    instance: &'a serde_json::Map<String, serde_json::Value>,
    name: &str,
) -> Result<&'a str> {
    let Some(value) = optional_json_string(instance, name)? else {
        bail!("SWE-bench instance field {name:?} must be a non-empty string");
    };
    if value.trim().is_empty() {
        bail!("SWE-bench instance field {name:?} must be a non-empty string");
    }
    Ok(value)
}

fn optional_json_string<'a>(
    instance: &'a serde_json::Map<String, serde_json::Value>,
    name: &str,
) -> Result<Option<&'a str>> {
    match instance.get(name) {
        None | Some(serde_json::Value::Null) => Ok(None),
        Some(serde_json::Value::String(value)) => Ok(Some(value)),
        Some(_) => bail!("SWE-bench instance field {name:?} must be a string when present"),
    }
}

fn resolve_existing_dir(path: &Path) -> Result<PathBuf> {
    let path = if path.is_absolute() {
        path.to_path_buf()
    } else {
        env::current_dir()?.join(path)
    };
    let path = path
        .canonicalize()
        .with_context(|| format!("failed to resolve directory {}", path.display()))?;
    if !path.is_dir() {
        bail!("path is not a directory: {}", path.display());
    }
    Ok(path)
}

fn resolve_workspace_root(workspace: Option<PathBuf>) -> Result<PathBuf> {
    let workspace = workspace.map_or_else(env::current_dir, Ok)?;
    resolve_existing_dir(&workspace)
}

fn ensure_clean_worktree(workspace_root: &Path) -> Result<()> {
    let status = git_output_with_status(
        workspace_root,
        &["status", "--porcelain=v1", "--untracked-files=all"],
        None,
    )?;
    if status.trim().is_empty() {
        return Ok(());
    }

    bail!("workspace has uncommitted changes:\n{status}");
}

async fn run_single_turn(
    runtime: &Runtime<Box<dyn ModelClient>>,
    prompt: String,
    output_format: OutputFormat,
) -> Result<()> {
    let events = runtime.run_turn(SessionId("local-session".to_owned()), UserInput { prompt })?;
    print_turn_events(events, output_format).await
}

#[allow(clippy::too_many_lines)]
async fn run_interactive(
    runtime: Runtime<Box<dyn ModelClient>>,
    workspace_root: PathBuf,
) -> Result<()> {
    let session = runtime.start_session(SessionId("local-session".to_owned()));
    let mut ctrl_c_state = CtrlCState::default();
    let mut current_goal_plan: Option<sapience_runtime::self_update::GoalPlan> = None;
    let mut history_lines: Vec<String> = Vec::new();
    let idle_policy = IdleSelfUpdatePolicy {
        enabled: true,
        min_idle_seconds: 30,
        require_clean_worktree: false,
        max_runs_per_window: 1,
    };
    let mut idle_runs_in_window: u32 = 0;
    let mut last_idle_check = std::time::Instant::now();
    println!(
        "sapience interactive mode. Commands: /clear, /quit, /self-update, /goals. During a turn: Esc or Ctrl-C interrupts; Ctrl-C twice quits."
    );

    loop {
        print!("sapience> ");
        io::stdout().flush()?;

        // Use poll-based input with 1s timeout for idle detection
        let action = if crossterm::event::poll(Duration::from_secs(1))? {
            read_repl_action(&mut ctrl_c_state)?
        } else {
            // No input for 1 second — check idle threshold
            let idle_secs = last_idle_check.elapsed().as_secs();
            if idle_policy.enabled
                && idle_secs >= idle_policy.min_idle_seconds
                && idle_runs_in_window < idle_policy.max_runs_per_window
            {
                idle_runs_in_window += 1;
                last_idle_check = std::time::Instant::now();
                match run_idle_self_update(
                    &workspace_root,
                    runtime.request_log_path(),
                    &history_lines,
                ) {
                    Ok(report) => {
                        if report.status == IdleSelfUpdateTickStatus::Proposed {
                            println!("\n[idle self-update] {}", report.summary);
                            if let Some(proposal) = &report.proposal {
                                println!("  title: {}", proposal.title);
                                println!("  rationale: {}", proposal.rationale);
                                session.set_self_update_prompt(Some(
                                    proposal.implementation_prompt.clone(),
                                ))?;
                            }
                            if let Some(goal_plan) = &report.goal_plan {
                                current_goal_plan = Some(goal_plan.clone());
                                session.set_goal_plan(Some(goal_plan.clone()))?;
                                println!(
                                    "  active goals: {}",
                                    goal_plan
                                        .active_goals
                                        .iter()
                                        .map(|g| g.description.as_str())
                                        .collect::<Vec<_>>()
                                        .join(", ")
                                );
                            }
                            if let Some(proposal) = report.proposal.clone() {
                                println!("  running candidate implementation turn");
                                let run_report = run_idle_candidate_turn(
                                    &session,
                                    &workspace_root,
                                    proposal,
                                    &mut ctrl_c_state,
                                )
                                .await?;
                                println!("  update status: {:?}", run_report.status);
                                if let Some(changelog_path) = &run_report.git_trace.changelog_path {
                                    println!("  changelog: {changelog_path}");
                                }
                            }
                        } else if report.status == IdleSelfUpdateTickStatus::Ran {
                            println!("\n[idle self-update] {}", report.summary);
                            if let Some(run_report) = &report.run_report {
                                println!("  status: {:?}", run_report.status);
                                current_goal_plan = Some(run_report.proposal.goal_plan.clone());
                                session
                                    .set_goal_plan(Some(run_report.proposal.goal_plan.clone()))?;
                                session.set_self_update_prompt(Some(
                                    run_report.proposal.implementation_prompt.clone(),
                                ))?;
                            }
                        }
                    }
                    Err(err) => {
                        eprintln!("[idle self-update error] {err}");
                    }
                }
            }
            ReplAction::Empty
        };

        match action {
            ReplAction::Empty => {}
            ReplAction::Clear => {
                ctrl_c_state.reset();
                session.clear()?;
                current_goal_plan = None;
                println!("session context cleared");
            }
            ReplAction::Exit => return Ok(()),
            ReplAction::SelfUpdate => {
                ctrl_c_state.reset();
                last_idle_check = std::time::Instant::now();
                match run_self_update_from_repl(
                    &workspace_root,
                    runtime.request_log_path(),
                    &history_lines,
                ) {
                    Ok(report) => {
                        println!("\n{}", report.summary);
                        if let Some(goal_plan) = &report.goal_plan {
                            current_goal_plan = Some(goal_plan.clone());
                            session.set_goal_plan(Some(goal_plan.clone()))?;
                            println!("Active goals:");
                            for goal in &goal_plan.active_goals {
                                println!("  [{:?}] {}", goal.priority, goal.description);
                            }
                            if !goal_plan.next_steps.is_empty() {
                                println!("Next steps:");
                                for step in &goal_plan.next_steps {
                                    println!("  - {step}");
                                }
                            }
                        }
                        if let Some(proposal) = &report.proposal {
                            session.set_self_update_prompt(Some(
                                proposal.implementation_prompt.clone(),
                            ))?;
                            println!("Implementation prompt queued for the next turn.");
                        }
                        if let Some(run_report) = &report.run_report {
                            println!("Update status: {:?}", run_report.status);
                            if let Some(changelog_path) = &run_report.git_trace.changelog_path {
                                println!("Changelog: {changelog_path}");
                            }
                            session.set_goal_plan(Some(run_report.proposal.goal_plan.clone()))?;
                        }
                    }
                    Err(err) => {
                        eprintln!("self-update error: {err}");
                    }
                }
            }
            ReplAction::Goals => {
                if let Some(goal_plan) = &current_goal_plan {
                    println!("\nCurrent goal plan:");
                    println!("  Active goals:");
                    for goal in &goal_plan.active_goals {
                        println!(
                            "    [{:?}] [{:?}] {}",
                            goal.priority, goal.status, goal.description
                        );
                    }
                    if !goal_plan.retained_goals.is_empty() {
                        println!("  Retained goals:");
                        for goal in &goal_plan.retained_goals {
                            println!("    [{:?}] {}", goal.priority, goal.description);
                        }
                    }
                    if !goal_plan.retired_goals.is_empty() {
                        println!("  Retired goals:");
                        for goal in &goal_plan.retired_goals {
                            println!("    {}", goal.description);
                        }
                    }
                    if !goal_plan.next_steps.is_empty() {
                        println!("  Next steps:");
                        for step in &goal_plan.next_steps {
                            println!("    - {step}");
                        }
                    }
                    println!("  Rationale: {}", goal_plan.rationale);
                } else {
                    println!("No active goal plan. Run /self-update to generate one.");
                }
            }
            ReplAction::Prompt(prompt) => {
                ctrl_c_state.reset();
                last_idle_check = std::time::Instant::now();
                idle_runs_in_window = 0;
                history_lines.push(format!("user: {prompt}"));
                if run_session_turn(&session, prompt, &mut ctrl_c_state).await? == TurnOutcome::Quit
                {
                    return Ok(());
                }
            }
        }
    }
}

fn run_idle_self_update(
    workspace_root: &Path,
    request_log_path: Option<PathBuf>,
    history_lines: &[String],
) -> Result<IdleSelfUpdateTickReport> {
    let history_text = enrich_history_with_request_log(request_log_path, history_lines.join("\n"))?;
    let scheduler =
        IdleSelfUpdateScheduler::for_workspace(workspace_root, IdleSelfUpdatePolicy::default())?;
    let tick = IdleSelfUpdateTick {
        idle_seconds: 30,
        runs_started_in_window: 0,
        source: IdleSelfUpdateSource::History(history_text),
        mode: IdleSelfUpdateMode::ProposalOnly,
    };
    scheduler.tick(tick)
}

fn run_self_update_from_repl(
    workspace_root: &Path,
    request_log_path: Option<PathBuf>,
    history_lines: &[String],
) -> Result<IdleSelfUpdateTickReport> {
    let history_text = enrich_history_with_request_log(request_log_path, history_lines.join("\n"))?;
    let scheduler =
        IdleSelfUpdateScheduler::for_workspace(workspace_root, IdleSelfUpdatePolicy::default())?;
    let tick = IdleSelfUpdateTick {
        idle_seconds: 0,
        runs_started_in_window: 0,
        source: IdleSelfUpdateSource::History(history_text),
        mode: IdleSelfUpdateMode::ProposalOnly,
    };
    scheduler.tick(tick)
}

fn enrich_history_with_request_log(
    request_log_path: Option<PathBuf>,
    history_text: String,
) -> Result<String> {
    let Some(request_log_path) = request_log_path else {
        return Ok(history_text);
    };
    let Ok(request_log_text) = fs::read_to_string(&request_log_path) else {
        return Ok(history_text);
    };

    let mut extracted_lines = Vec::new();
    for entry in request_log_text.split("\n\n") {
        let trimmed = entry.trim();
        if trimmed.is_empty() {
            continue;
        }
        let Ok(value) = serde_json::from_str::<serde_json::Value>(trimmed) else {
            continue;
        };
        let Some(messages) = value
            .get("messages")
            .and_then(|messages| messages.as_array())
        else {
            continue;
        };
        for message in messages {
            let Some(content) = message.get("content").and_then(|content| content.as_str()) else {
                continue;
            };
            extracted_lines.extend(
                content
                    .lines()
                    .map(str::trim)
                    .filter(|line| !line.is_empty())
                    .map(str::to_owned),
            );
        }
    }

    if extracted_lines.is_empty() {
        return Ok(history_text);
    }

    let mut combined = history_text;
    if !combined.trim().is_empty() {
        combined.push('\n');
    }
    combined.push_str(&extracted_lines.join("\n"));
    Ok(combined)
}

async fn run_idle_candidate_turn(
    session: &RuntimeSession<Box<dyn ModelClient>>,
    workspace_root: &Path,
    proposal: sapience_runtime::self_update::UpdateProposal,
    ctrl_c_state: &mut CtrlCState,
) -> Result<sapience_runtime::self_update::SelfUpdateRunReport> {
    let runner = SelfUpdateRunner::for_workspace(workspace_root)?;
    let implementation_prompt = proposal.implementation_prompt.clone();
    runner
        .run_proposal_with_async_candidate_hook(
            proposal,
            SelfUpdateRunOptions {
                rollback_policy: SelfUpdateRollbackPolicy::Execute,
                commit_policy: SelfUpdateCommitPolicy::Commit,
                verification: SelfUpdateExecutionOptions {
                    run_swe_smoke: true,
                    ..SelfUpdateExecutionOptions::default()
                },
                changelog_path: "docs/self-update-changelog.md".into(),
                commit_message: "self-update-accepted-change".to_owned(),
                ..SelfUpdateRunOptions::default()
            },
            || async {
                let outcome =
                    run_session_turn(session, implementation_prompt, ctrl_c_state).await?;
                Ok(vec![candidate_turn_result(outcome)])
            },
        )
        .await
}

fn candidate_turn_result(
    outcome: TurnOutcome,
) -> sapience_runtime::self_update::CommandExecutionResult {
    let success = matches!(outcome, TurnOutcome::Completed);
    sapience_runtime::self_update::CommandExecutionResult {
        label: "model self-update implementation turn".to_owned(),
        cmd: "sapience runtime turn".to_owned(),
        workdir: ".".to_owned(),
        success,
        exit_code: if success { Some(0) } else { Some(1) },
        timed_out: false,
        sandbox: sapience_runtime::self_update::SandboxExecutionMetadata {
            backend: "model-turn".to_owned(),
            workspace_write: true,
            network_disabled: true,
        },
        stdout: format!("{outcome:?}"),
        stderr: String::new(),
        score: None,
        duration_ms: 0,
    }
}

async fn run_session_turn(
    session: &RuntimeSession<Box<dyn ModelClient>>,
    prompt: String,
    ctrl_c_state: &mut CtrlCState,
) -> Result<TurnOutcome> {
    let turn = session.run_turn_controlled(UserInput { prompt })?;
    print_running_turn(turn, ctrl_c_state).await
}

async fn run_session_turn_silent(
    session: &RuntimeSession<Box<dyn ModelClient>>,
    prompt: String,
) -> Result<TurnOutcome> {
    let mut events = session.run_turn(UserInput { prompt })?;
    let mut failure_message = None;
    while let Some(event) = events.next().await {
        if let TurnEvent::TurnFailed { message, .. } = event {
            failure_message = Some(message);
        }
    }
    if let Some(message) = failure_message {
        bail!("turn failed: {message}");
    }
    Ok(TurnOutcome::Completed)
}

async fn print_turn_events(
    events: ReceiverStream<TurnEvent>,
    output_format: OutputFormat,
) -> Result<()> {
    match output_format {
        OutputFormat::Human => print_human_turn_events(events).await,
        OutputFormat::Json => print_json_turn_events(events).await,
    }
}

async fn print_human_turn_events(mut events: ReceiverStream<TurnEvent>) -> Result<()> {
    let mut printer = EventPrinter::default();
    while let Some(event) = events.next().await {
        printer.print(event)?;
    }
    printer.finish()?;
    if let Some(message) = printer.failure_message() {
        bail!("turn failed: {message}");
    }

    Ok(())
}

async fn print_json_turn_events(mut events: ReceiverStream<TurnEvent>) -> Result<()> {
    let mut failure_message = None;
    let mut stdout = io::stdout();

    while let Some(event) = events.next().await {
        if let TurnEvent::TurnFailed { message, .. } = &event {
            failure_message = Some(message.clone());
        }
        serde_json::to_writer(&mut stdout, &event)?;
        writeln!(stdout)?;
    }
    stdout.flush()?;

    if let Some(message) = failure_message {
        bail!("turn failed: {message}");
    }

    Ok(())
}

fn prompt_from_args(args: impl IntoIterator<Item = String>) -> String {
    args.into_iter().collect::<Vec<_>>().join(" ")
}

#[derive(Debug, Eq, PartialEq)]
enum ReplAction {
    Empty,
    Clear,
    Exit,
    SelfUpdate,
    Goals,
    Prompt(String),
}

fn parse_repl_action(input: &str) -> ReplAction {
    let trimmed = input.trim();
    match trimmed {
        "" => ReplAction::Empty,
        "/clear" => ReplAction::Clear,
        "/quit" => ReplAction::Exit,
        "/self-update" => ReplAction::SelfUpdate,
        "/goals" => ReplAction::Goals,
        prompt => ReplAction::Prompt(prompt.to_owned()),
    }
}

fn read_repl_action(ctrl_c_state: &mut CtrlCState) -> Result<ReplAction> {
    let raw_mode = RawModeGuard::enable()?;
    let mut input = String::new();

    loop {
        let Event::Key(key) = event::read()? else {
            continue;
        };

        if is_ctrl_c(key) {
            if ctrl_c_state.consume_second_press() {
                drop(raw_mode);
                println!();
                return Ok(ReplAction::Exit);
            }

            drop(raw_mode);
            println!();
            println!("press Ctrl-C again to quit, or use /quit");
            return Ok(ReplAction::Empty);
        }

        match key.code {
            KeyCode::Enter => {
                drop(raw_mode);
                println!();
                return Ok(parse_repl_action(&input));
            }
            KeyCode::Esc => {
                input.clear();
                drop(raw_mode);
                println!();
                return Ok(ReplAction::Empty);
            }
            KeyCode::Backspace => {
                erase_last_input_char(&mut input)?;
            }
            KeyCode::Char(ch) => {
                if !key
                    .modifiers
                    .intersects(KeyModifiers::CONTROL | KeyModifiers::ALT)
                {
                    input.push(ch);
                    print!("{ch}");
                    io::stdout().flush()?;
                }
            }
            _ => {}
        }
    }
}

fn erase_last_input_char(input: &mut String) -> Result<()> {
    let Some(deleted) = input.pop() else {
        return Ok(());
    };

    let width = char_display_width(deleted);
    let mut stdout = io::stdout();
    crossterm::execute!(stdout, MoveLeft(width), Clear(ClearType::UntilNewLine))?;
    stdout.flush()?;
    Ok(())
}

fn char_display_width(ch: char) -> u16 {
    u16::try_from(UnicodeWidthChar::width(ch).unwrap_or(0).max(1))
        .expect("single-character display width should fit in u16")
}

async fn print_running_turn(
    mut turn: RunningTurn,
    ctrl_c_state: &mut CtrlCState,
) -> Result<TurnOutcome> {
    let mut raw_mode = RawModeGuard::enable()?;
    let mut printer = EventPrinter::default();

    loop {
        if let Some(control) = poll_turn_control(ctrl_c_state)? {
            turn.abort();
            let _cooked_mode = raw_mode.suspend()?;
            printer.finish()?;
            match control {
                TurnControl::Interrupt => {
                    println!("interrupted");
                    return Ok(TurnOutcome::Interrupted);
                }
                TurnControl::Quit => return Ok(TurnOutcome::Quit),
            }
        }

        match tokio::time::timeout(Duration::from_millis(50), turn.events_mut().next()).await {
            Ok(Some(event)) => {
                let _cooked_mode = raw_mode.suspend()?;
                printer.print(event)?;
            }
            Ok(None) => {
                let _cooked_mode = raw_mode.suspend()?;
                printer.finish()?;
                return Ok(TurnOutcome::Completed);
            }
            Err(_) => {}
        }
    }
}

fn poll_turn_control(ctrl_c_state: &mut CtrlCState) -> Result<Option<TurnControl>> {
    while event::poll(Duration::from_millis(0))? {
        let Event::Key(key) = event::read()? else {
            continue;
        };

        if is_ctrl_c(key) {
            if ctrl_c_state.consume_second_press() {
                return Ok(Some(TurnControl::Quit));
            }
            return Ok(Some(TurnControl::Interrupt));
        }

        if key.code == KeyCode::Esc {
            ctrl_c_state.reset();
            return Ok(Some(TurnControl::Interrupt));
        }
    }

    Ok(None)
}

fn is_ctrl_c(key: KeyEvent) -> bool {
    key.code == KeyCode::Char('c') && key.modifiers.contains(KeyModifiers::CONTROL)
}

#[derive(Debug, Default)]
struct CtrlCState {
    pending_exit: bool,
}

impl CtrlCState {
    const fn reset(&mut self) {
        self.pending_exit = false;
    }

    const fn consume_second_press(&mut self) -> bool {
        if self.pending_exit {
            return true;
        }

        self.pending_exit = true;
        false
    }
}

#[derive(Debug, Eq, PartialEq)]
enum TurnControl {
    Interrupt,
    Quit,
}

#[derive(Debug, Eq, PartialEq)]
enum TurnOutcome {
    Completed,
    Interrupted,
    Quit,
}

struct RawModeGuard {
    enabled: bool,
}

impl RawModeGuard {
    fn enable() -> Result<Self> {
        enable_raw_mode()?;
        Ok(Self { enabled: true })
    }

    fn suspend(&mut self) -> Result<RawModeSuspend<'_>> {
        if self.enabled {
            disable_raw_mode()?;
            self.enabled = false;
        }

        Ok(RawModeSuspend { guard: self })
    }
}

impl Drop for RawModeGuard {
    fn drop(&mut self) {
        if self.enabled {
            let _ = disable_raw_mode();
        }
    }
}

struct RawModeSuspend<'a> {
    guard: &'a mut RawModeGuard,
}

impl Drop for RawModeSuspend<'_> {
    fn drop(&mut self) {
        if !self.guard.enabled && enable_raw_mode().is_ok() {
            self.guard.enabled = true;
        }
    }
}

#[derive(Default)]
struct EventPrinter {
    streaming_text: bool,
    saw_text_delta: bool,
    turn_failure: Option<String>,
}

impl EventPrinter {
    fn print(&mut self, event: TurnEvent) -> Result<()> {
        match event {
            TurnEvent::TurnStarted {
                session_id,
                turn_id,
                input,
            } => {
                self.finish()?;
                println!(
                    "turn started: session={} turn={} prompt={}",
                    session_id.0, turn_id.0, input.prompt
                );
            }
            TurnEvent::PromptBuilt {
                turn_id,
                message_count,
                available_tool_count,
                project_instruction_path,
            } => {
                self.finish()?;
                let instruction_source =
                    project_instruction_path.unwrap_or_else(|| "<none>".to_owned());
                println!(
                    "prompt built [{}]: messages={} tools={} instructions={instruction_source}",
                    turn_id.0, message_count, available_tool_count
                );
            }
            TurnEvent::MessageDelta { turn_id, delta } => {
                if !self.streaming_text {
                    print!("assistant [{}]: ", turn_id.0);
                    self.streaming_text = true;
                    self.saw_text_delta = true;
                }
                print!("{delta}");
                io::stdout().flush()?;
            }
            TurnEvent::ToolCallRequested { turn_id, call } => {
                self.finish()?;
                println!(
                    "tool requested [{}]: {} {} input={}",
                    turn_id.0, call.id.0, call.tool_name, call.input
                );
            }
            TurnEvent::ToolCallStarted { turn_id, call } => {
                self.finish()?;
                println!(
                    "tool started [{}]: {} {}",
                    turn_id.0, call.id.0, call.tool_name
                );
            }
            TurnEvent::ToolCallFinished { turn_id, result } => {
                self.finish()?;
                println!(
                    "tool finished [{}]: {} {} success={}",
                    turn_id.0, result.tool_call_id.0, result.tool_name, result.success
                );
            }
            TurnEvent::TurnCompleted { turn_id, output } => {
                self.finish()?;
                if self.saw_text_delta {
                    println!("completed [{}]", turn_id.0);
                } else {
                    println!("completed [{}]: {output}", turn_id.0);
                }
            }
            TurnEvent::TurnFailed { turn_id, message } => {
                self.finish()?;
                println!("failed [{}]: {message}", turn_id.0);
                self.turn_failure = Some(message);
            }
        }

        Ok(())
    }

    fn finish(&mut self) -> Result<()> {
        if self.streaming_text {
            println!();
            io::stdout().flush()?;
            self.streaming_text = false;
        }

        Ok(())
    }

    fn failure_message(&self) -> Option<&str> {
        self.turn_failure.as_deref()
    }
}

#[cfg(test)]
mod tests {
    use std::collections::VecDeque;
    use std::fs;
    use std::path::PathBuf;
    use std::process::Command;
    use std::sync::Mutex;

    use super::{
        CliArgs, EventPrinter, OutputFormat, ReplAction, SelfUpdateCli, SelfUpdateCommitPolicy,
        SelfUpdateMode, SelfUpdateRollbackPolicy, SelfUpdateSource, binary_from_override_or_name,
        build_self_update_external_swe_bench, build_tool_registry, char_display_width,
        collect_git_diff_for_prediction, ensure_clean_worktree, git_sandbox_command_with_binaries,
        load_cli_prompt, load_swe_bench_instances, parse_cli_args, parse_repl_action,
        prompt_from_args, resolve_swe_bench_instance_workspace, resolve_workspace_root,
        run_model_idle_self_update_tick_with_runtime, validate_cli_args,
        write_swe_bench_prediction,
    };
    use crate::config::Toolset;
    use anyhow::{Result, anyhow};
    use async_trait::async_trait;
    use sapience_model::{ModelClient, ModelEvent, ModelRequest};
    use sapience_protocol::{SessionId, ToolCall, ToolCallId, TurnEvent, TurnId};
    use sapience_runtime::{
        Runtime, RuntimeOptions,
        self_update::{
            CommandPlan, ExternalSweBenchHarnessPlan, IdleSelfUpdateTickStatus,
            SelfUpdateOrchestratorOptions, SelfUpdateRunStatus, VerificationPipeline,
        },
    };
    use sapience_tools::{ToolRegistry, register_self_modify_tools};
    use tempfile::tempdir;
    use tokio::sync::mpsc;
    use tokio_stream::wrappers::ReceiverStream;

    #[derive(Debug)]
    struct ScriptedModelClient {
        streams: Mutex<VecDeque<Vec<ModelEvent>>>,
    }

    impl ScriptedModelClient {
        fn new(streams: Vec<Vec<ModelEvent>>) -> Self {
            Self {
                streams: Mutex::new(VecDeque::from(streams)),
            }
        }
    }

    #[async_trait]
    impl ModelClient for ScriptedModelClient {
        async fn stream(&self, _request: ModelRequest) -> Result<ReceiverStream<ModelEvent>> {
            let events = self
                .streams
                .lock()
                .expect("streams lock should be available")
                .pop_front()
                .ok_or_else(|| anyhow!("no more scripted model streams"))?;
            let (sender, receiver) = mpsc::channel(8);
            for event in events {
                sender
                    .send(event)
                    .await
                    .expect("model event receiver should stay open");
            }
            drop(sender);
            Ok(ReceiverStream::new(receiver))
        }
    }

    #[test]
    fn prompt_from_args_joins_all_cli_words() {
        let prompt = prompt_from_args(
            ["explore", "the", "workspace,tell", "me", "the", "spec"]
                .into_iter()
                .map(str::to_owned),
        );

        assert_eq!(prompt, "explore the workspace,tell me the spec");
    }

    #[test]
    fn parse_cli_args_accepts_workspace_before_prompt() {
        let args = parse_cli_args(
            ["--workspace", "repo", "explore", "the", "workspace"]
                .into_iter()
                .map(str::to_owned),
        )
        .expect("args should parse");

        assert_eq!(
            args,
            CliArgs {
                workspace: Some("repo".into()),
                prompt_file: None,
                swe_bench_instance: None,
                swe_bench_instances: None,
                swe_bench_workspace_root: None,
                swe_bench_prediction: None,
                swe_bench_report: None,
                swe_bench_reset_worktree: false,
                require_clean_worktree: false,
                self_update: SelfUpdateCli::default(),
                max_model_iterations: None,
                output_format: OutputFormat::Human,
                prompt: "explore the workspace".to_owned(),
            }
        );
    }

    #[test]
    fn parse_cli_args_accepts_equals_workspace_and_separator() {
        let args = parse_cli_args(
            ["--workspace=repo", "--", "--workspace", "is", "prompt"]
                .into_iter()
                .map(str::to_owned),
        )
        .expect("args should parse");

        assert_eq!(
            args,
            CliArgs {
                workspace: Some("repo".into()),
                prompt_file: None,
                swe_bench_instance: None,
                swe_bench_instances: None,
                swe_bench_workspace_root: None,
                swe_bench_prediction: None,
                swe_bench_report: None,
                swe_bench_reset_worktree: false,
                require_clean_worktree: false,
                self_update: SelfUpdateCli::default(),
                max_model_iterations: None,
                output_format: OutputFormat::Human,
                prompt: "--workspace is prompt".to_owned(),
            }
        );
    }

    #[test]
    fn parse_cli_args_keeps_workspace_like_text_after_prompt_starts() {
        let args = parse_cli_args(
            ["explain", "--workspace", "flag"]
                .into_iter()
                .map(str::to_owned),
        )
        .expect("args should parse");

        assert_eq!(
            args,
            CliArgs {
                workspace: None,
                prompt_file: None,
                swe_bench_instance: None,
                swe_bench_instances: None,
                swe_bench_workspace_root: None,
                swe_bench_prediction: None,
                swe_bench_report: None,
                swe_bench_reset_worktree: false,
                require_clean_worktree: false,
                self_update: SelfUpdateCli::default(),
                max_model_iterations: None,
                output_format: OutputFormat::Human,
                prompt: "explain --workspace flag".to_owned(),
            }
        );
    }

    #[test]
    fn parse_cli_args_accepts_json_output_before_prompt() {
        let args = parse_cli_args(
            ["--json", "--workspace=repo", "fix", "tests"]
                .into_iter()
                .map(str::to_owned),
        )
        .expect("args should parse");

        assert_eq!(
            args,
            CliArgs {
                workspace: Some("repo".into()),
                prompt_file: None,
                swe_bench_instance: None,
                swe_bench_instances: None,
                swe_bench_workspace_root: None,
                swe_bench_prediction: None,
                swe_bench_report: None,
                swe_bench_reset_worktree: false,
                require_clean_worktree: false,
                self_update: SelfUpdateCli::default(),
                max_model_iterations: None,
                output_format: OutputFormat::Json,
                prompt: "fix tests".to_owned(),
            }
        );
    }

    #[test]
    fn parse_cli_args_accepts_output_jsonl_alias() {
        let args = parse_cli_args(
            ["--output", "jsonl", "fix", "tests"]
                .into_iter()
                .map(str::to_owned),
        )
        .expect("args should parse");

        assert_eq!(
            args,
            CliArgs {
                workspace: None,
                prompt_file: None,
                swe_bench_instance: None,
                swe_bench_instances: None,
                swe_bench_workspace_root: None,
                swe_bench_prediction: None,
                swe_bench_report: None,
                swe_bench_reset_worktree: false,
                require_clean_worktree: false,
                self_update: SelfUpdateCli::default(),
                max_model_iterations: None,
                output_format: OutputFormat::Json,
                prompt: "fix tests".to_owned(),
            }
        );
    }

    #[test]
    fn parse_cli_args_accepts_self_update_plan() {
        let args = parse_cli_args(
            [
                "--self-update-plan",
                "--json",
                "--workspace=repo",
                "add",
                "better",
                "planning",
            ]
            .into_iter()
            .map(str::to_owned),
        )
        .expect("args should parse");

        assert_eq!(
            args,
            CliArgs {
                workspace: Some("repo".into()),
                prompt_file: None,
                swe_bench_instance: None,
                swe_bench_instances: None,
                swe_bench_workspace_root: None,
                swe_bench_prediction: None,
                swe_bench_report: None,
                swe_bench_reset_worktree: false,
                require_clean_worktree: false,
                self_update: SelfUpdateCli {
                    source: SelfUpdateSource::FeatureRequest,
                    mode: SelfUpdateMode::Plan,
                    include_swe_smoke: false,
                    external_swe_bench: None,
                    rollback_policy: SelfUpdateRollbackPolicy::PreviewOnly,
                    commit_policy: SelfUpdateCommitPolicy::NoCommit,
                    candidate_commands: Vec::new(),
                    changelog_path: None,
                    max_candidate_attempts: 0,
                    idle_seconds: 0,
                    idle_min_seconds: 0,
                    idle_runs_in_window: 0,
                    idle_max_runs_per_window: 0,
                    idle_watch_interval_seconds: 0,
                    idle_watch_max_ticks: None,
                },
                max_model_iterations: None,
                output_format: OutputFormat::Json,
                prompt: "add better planning".to_owned(),
            }
        );
        validate_cli_args(&args).expect("self-update args should validate");
    }

    #[test]
    fn validate_cli_args_rejects_self_update_with_swe_bench_flags() {
        let args = parse_cli_args(
            [
                "--self-update-plan",
                "--swe-bench-instance=instance.json",
                "add",
                "better",
                "planning",
            ]
            .into_iter()
            .map(str::to_owned),
        )
        .expect("args should parse");

        let error =
            validate_cli_args(&args).expect_err("self-update and SWE-bench should conflict");

        assert!(error.to_string().contains("cannot be combined"));
    }

    #[test]
    fn parse_cli_args_accepts_history_verification_report_mode() {
        let args = parse_cli_args(
            [
                "--self-update-from-history",
                "--self-update-execute-verification",
                "--self-update-include-swe-smoke",
                "--json",
                "tool",
                "failed",
                "in",
                "sandbox",
            ]
            .into_iter()
            .map(str::to_owned),
        )
        .expect("args should parse");

        assert_eq!(args.self_update.source, SelfUpdateSource::History);
        assert_eq!(args.self_update.mode, SelfUpdateMode::ExecuteVerification);
        assert!(args.self_update.include_swe_smoke);
        assert_eq!(args.output_format, OutputFormat::Json);
        assert_eq!(args.prompt, "tool failed in sandbox");
        validate_cli_args(&args).expect("self-update report args should validate");
    }

    #[test]
    fn parse_cli_args_accepts_idle_check_policy_and_candidate_run() {
        let args = parse_cli_args(
            [
                "--self-update-idle-check",
                "--self-update-idle-seconds=300",
                "--self-update-idle-min-seconds",
                "60",
                "--self-update-idle-runs-in-window=0",
                "--self-update-idle-max-runs",
                "1",
                "--self-update-candidate-command",
                "sh apply.sh",
                "--self-update-max-candidate-attempts",
                "2",
                "--self-update-rollback-on-reject",
                "--json",
                "tool",
                "failed",
            ]
            .into_iter()
            .map(str::to_owned),
        )
        .expect("args should parse");

        assert_eq!(args.self_update.source, SelfUpdateSource::History);
        assert_eq!(args.self_update.mode, SelfUpdateMode::IdleCheck);
        assert_eq!(args.self_update.idle_seconds, 300);
        assert_eq!(args.self_update.idle_min_seconds, 60);
        assert_eq!(args.self_update.idle_runs_in_window, 0);
        assert_eq!(args.self_update.idle_max_runs_per_window, 1);
        assert_eq!(
            args.self_update.candidate_commands,
            vec!["sh apply.sh".to_owned()]
        );
        assert_eq!(args.self_update.max_candidate_attempts, 2);
        assert_eq!(
            args.self_update.rollback_policy,
            SelfUpdateRollbackPolicy::Execute
        );
        assert_eq!(args.output_format, OutputFormat::Json);
        assert_eq!(args.prompt, "tool failed");
        validate_cli_args(&args).expect("idle check run args should validate");
    }

    #[test]
    fn parse_cli_args_accepts_idle_watch_policy() {
        let args = parse_cli_args(
            [
                "--self-update-idle-watch",
                "--self-update-idle-watch-interval=5",
                "--self-update-idle-watch-max-ticks",
                "2",
                "--self-update-idle-min-seconds=1",
                "--self-update-candidate-command",
                "sh apply.sh",
                "tool",
                "failed",
            ]
            .into_iter()
            .map(str::to_owned),
        )
        .expect("args should parse");

        assert_eq!(args.self_update.source, SelfUpdateSource::History);
        assert_eq!(args.self_update.mode, SelfUpdateMode::IdleWatch);
        assert_eq!(args.self_update.idle_watch_interval_seconds, 5);
        assert_eq!(args.self_update.idle_watch_max_ticks, Some(2));
        assert_eq!(args.self_update.idle_min_seconds, 1);
        assert_eq!(args.self_update.candidate_commands, vec!["sh apply.sh"]);
        validate_cli_args(&args).expect("idle watch args should validate");
    }

    #[test]
    fn idle_watch_state_accumulates_idle_and_counts_started_updates() {
        let mut state = super::IdleWatchState {
            observed_idle_seconds: 10,
            runs_started_in_window: 1,
        };

        assert_eq!(super::next_idle_watch_tick(&mut state, 5), (15, 1));
        assert_eq!(super::next_idle_watch_tick(&mut state, 5), (20, 1));

        super::record_idle_watch_update_started(&mut state);
        assert_eq!(
            state,
            super::IdleWatchState {
                observed_idle_seconds: 0,
                runs_started_in_window: 2,
            }
        );
        assert_eq!(super::next_idle_watch_tick(&mut state, 5), (5, 2));
    }

    #[test]
    fn validate_cli_args_allows_idle_check_without_candidate_as_proposal_only() {
        let args = parse_cli_args(
            [
                "--self-update-idle-check",
                "--self-update-idle-seconds=120",
                "prompt",
                "history",
                "不好用",
            ]
            .into_iter()
            .map(str::to_owned),
        )
        .expect("args should parse");

        assert_eq!(args.self_update.mode, SelfUpdateMode::IdleCheck);
        assert!(args.self_update.candidate_commands.is_empty());
        validate_cli_args(&args).expect("idle proposal check should validate");
    }

    #[test]
    fn enrich_history_with_request_log_appends_logged_messages() {
        let tempdir = tempdir().expect("tempdir should be created");
        let request_log = tempdir.path().join("requests.jsonl");
        fs::write(
            &request_log,
            serde_json::json!({
                "session_id": "s-1",
                "turn_id": "t-1",
                "message_count": 2,
                "messages": [
                    {"role": "user", "content": "tool failed in sandbox"},
                    {"role": "assistant", "content": "please inspect history"}
                ]
            })
            .to_string(),
        )
        .expect("request log should be written");

        let history = super::enrich_history_with_request_log(
            Some(request_log),
            "manual idle note".to_owned(),
        )
        .expect("history should enrich");

        assert!(history.contains("manual idle note"));
        assert!(history.contains("tool failed in sandbox"));
        assert!(history.contains("please inspect history"));
    }

    #[tokio::test]
    async fn idle_check_without_candidate_command_runs_model_self_update_turn() {
        let tempdir = tempdir().expect("tempdir should be created");
        write_minimal_sapience_workspace(tempdir.path());
        init_git_repo(tempdir.path());
        run_git(tempdir.path(), &["add", "."]);
        run_git(tempdir.path(), &["commit", "-m", "baseline"]);

        let patch = "*** Begin Patch\n*** Update File: crates/sapience-runtime/src/lib.rs\n@@\n-pub fn marker() -> &'static str { \"before\" }\n+pub fn marker() -> &'static str { \"after\" }\n*** End Patch\n";
        let mut tools = ToolRegistry::new();
        register_self_modify_tools(&mut tools);
        let runtime = Runtime::new_with_options(
            Box::new(ScriptedModelClient::new(vec![
                vec![ModelEvent::ToolCallRequested(ToolCall {
                    id: ToolCallId("idle_self_modify_1".to_owned()),
                    tool_name: "self_modify".to_owned(),
                    input: serde_json::json!({
                        "action": "apply_and_test",
                        "patch": patch,
                        "run_tests": true,
                    }),
                })],
                vec![ModelEvent::Completed("patched from idle".to_owned())],
            ])) as Box<dyn ModelClient>,
            tools,
            tempdir.path().to_path_buf(),
            RuntimeOptions {
                base_instruction: None,
                request_log_path: None,
                max_model_iterations: Some(4),
            },
        );
        let session = runtime.start_session(SessionId("idle-self-update-test".to_owned()));

        let args = parse_cli_args(
            [
                "--workspace",
                tempdir.path().to_str().expect("temp path should be utf-8"),
                "--self-update-idle-check",
                "--self-update-idle-seconds=60",
                "--self-update-idle-min-seconds=1",
                "--self-update-rollback-on-reject",
                "用户觉得 runtime tool 失败 不好用",
            ]
            .into_iter()
            .map(str::to_owned),
        )
        .expect("idle args should parse");
        let options = SelfUpdateOrchestratorOptions {
            run_swe_smoke: false,
            rollback_on_reject: true,
            commit_on_accept: false,
            changelog_path: "docs/idle-self-update.md".into(),
            attempt_ledger_path: "docs/idle-self-update-attempts.jsonl".into(),
            verification_override: Some(minimal_verification_pipeline()),
            ..SelfUpdateOrchestratorOptions::default()
        };

        let report = Box::pin(run_model_idle_self_update_tick_with_runtime(
            &args,
            tempdir.path(),
            &args.prompt,
            args.self_update.idle_seconds,
            args.self_update.idle_runs_in_window,
            session,
            options,
        ))
        .await
        .expect("idle model self-update should run");

        assert_eq!(report.status, IdleSelfUpdateTickStatus::Ran);
        let run_report = report
            .run_report
            .as_ref()
            .expect("idle tick should include run report");
        assert_eq!(
            run_report.status,
            SelfUpdateRunStatus::Accepted,
            "{run_report:#?}"
        );
        assert!(run_report.candidate_update_results.iter().any(|result| {
            result.label == "model self-update implementation turn" && result.success
        }));
        assert!(
            fs::read_to_string(tempdir.path().join("crates/sapience-runtime/src/lib.rs"))
                .expect("patched source should be readable")
                .contains("\"after\"")
        );
        assert!(
            fs::read_to_string(tempdir.path().join("docs/idle-self-update.md"))
                .expect("changelog should be readable")
                .contains("model self-update implementation turn")
        );
        let ledger =
            fs::read_to_string(tempdir.path().join("docs/idle-self-update-attempts.jsonl"))
                .expect("attempt ledger should be readable");
        assert!(ledger.contains("\"attempt\":1"));
    }

    #[test]
    fn validate_cli_args_rejects_idle_policy_flags_without_idle_check() {
        let args = parse_cli_args(
            [
                "--self-update-idle-seconds=120",
                "--self-update-plan",
                "fix",
            ]
            .into_iter()
            .map(str::to_owned),
        )
        .expect("args should parse");

        let error =
            validate_cli_args(&args).expect_err("idle policy flags should require idle mode");

        assert!(
            error
                .to_string()
                .contains("idle policy flags require --self-update-idle-check")
        );
    }

    #[test]
    fn parse_cli_args_accepts_self_update_run_with_candidate_and_policies() {
        let args = parse_cli_args(
            [
                "--self-update-run",
                "--self-update-candidate-command",
                "sh apply.sh",
                "--self-update-rollback-on-reject",
                "--self-update-commit-on-accept",
                "--self-update-max-candidate-attempts=3",
                "--self-update-changelog=docs/update.md",
                "--json",
                "add",
                "self",
                "update",
                "runner",
            ]
            .into_iter()
            .map(str::to_owned),
        )
        .expect("args should parse");

        assert_eq!(args.self_update.source, SelfUpdateSource::FeatureRequest);
        assert_eq!(args.self_update.mode, SelfUpdateMode::RunCycle);
        assert_eq!(
            args.self_update.candidate_commands,
            vec!["sh apply.sh".to_owned()]
        );
        assert_eq!(
            args.self_update.rollback_policy,
            SelfUpdateRollbackPolicy::Execute
        );
        assert_eq!(
            args.self_update.commit_policy,
            SelfUpdateCommitPolicy::Commit
        );
        assert_eq!(args.self_update.max_candidate_attempts, 3);
        assert_eq!(
            args.self_update.changelog_path,
            Some("docs/update.md".into())
        );
        assert_eq!(args.output_format, OutputFormat::Json);
        assert_eq!(args.prompt, "add self update runner");
        validate_cli_args(&args).expect("self-update run args should validate");
    }

    #[test]
    fn parse_cli_args_accepts_self_update_external_swe_bench() {
        let args = parse_cli_args(
            [
                "--self-update-run",
                "--self-update-candidate-command",
                "sh apply.sh",
                "--self-update-external-swe-bench-name",
                "local-swe",
                "--self-update-external-swe-bench-baseline-command",
                "sh baseline_swe.sh",
                "--self-update-external-swe-bench-candidate-command",
                "sh candidate_swe.sh",
                "--self-update-external-swe-bench-artifact-dir",
                ".sapience/swe",
                "--self-update-external-swe-bench-baseline-report",
                ".sapience/swe/baseline.json",
                "--self-update-external-swe-bench-candidate-report",
                ".sapience/swe/candidate.json",
                "add",
                "self",
                "update",
                "runner",
            ]
            .into_iter()
            .map(str::to_owned),
        )
        .expect("args should parse");

        assert_eq!(args.self_update.mode, SelfUpdateMode::RunCycle);
        assert_eq!(
            args.self_update.external_swe_bench,
            Some(super::ExternalSweBenchConfig {
                name: Some("local-swe".to_owned()),
                baseline_command: Some("sh baseline_swe.sh".to_owned()),
                candidate_command: Some("sh candidate_swe.sh".to_owned()),
                artifact_dir: Some(".sapience/swe".into()),
                baseline_report_path: Some(".sapience/swe/baseline.json".into()),
                candidate_report_path: Some(".sapience/swe/candidate.json".into()),
            })
        );
        validate_cli_args(&args).expect("external SWE-bench args should validate");
        let plan = build_self_update_external_swe_bench(&args)
            .expect("external SWE-bench plan should build");
        let official_report = plan
            .official_report
            .expect("official report paths should be configured");
        assert_eq!(
            official_report.baseline_report_path,
            PathBuf::from(".sapience/swe/baseline.json")
        );
        assert_eq!(
            official_report.candidate_report_path,
            PathBuf::from(".sapience/swe/candidate.json")
        );
    }

    #[test]
    fn validate_cli_args_rejects_incomplete_self_update_external_swe_bench() {
        let args = parse_cli_args(
            [
                "--self-update-run",
                "--self-update-candidate-command",
                "sh apply.sh",
                "--self-update-external-swe-bench-name",
                "local-swe",
                "add",
                "self",
                "update",
                "runner",
            ]
            .into_iter()
            .map(str::to_owned),
        )
        .expect("args should parse");

        let error =
            validate_cli_args(&args).expect_err("incomplete external SWE-bench should fail");
        assert!(error.to_string().contains("requires name"));
    }

    #[test]
    fn validate_cli_args_rejects_partial_external_swe_bench_report_paths() {
        let args = parse_cli_args(
            [
                "--self-update-run",
                "--self-update-candidate-command",
                "sh apply.sh",
                "--self-update-external-swe-bench-name",
                "local-swe",
                "--self-update-external-swe-bench-baseline-command",
                "sh baseline_swe.sh",
                "--self-update-external-swe-bench-candidate-command",
                "sh candidate_swe.sh",
                "--self-update-external-swe-bench-artifact-dir",
                ".sapience/swe",
                "--self-update-external-swe-bench-baseline-report",
                ".sapience/swe/baseline.json",
                "add",
                "self",
                "update",
                "runner",
            ]
            .into_iter()
            .map(str::to_owned),
        )
        .expect("args should parse");

        let error =
            validate_cli_args(&args).expect_err("partial official SWE-bench reports should fail");
        assert!(error.to_string().contains("requires both"));
    }

    #[test]
    fn validate_cli_args_rejects_zero_self_update_attempts() {
        let error = parse_cli_args(
            [
                "--self-update-run",
                "--self-update-candidate-command",
                "sh apply.sh",
                "--self-update-max-candidate-attempts=0",
                "add",
                "runner",
            ]
            .into_iter()
            .map(str::to_owned),
        )
        .expect_err("zero attempts should fail during parsing");

        assert!(
            error
                .to_string()
                .contains("--self-update-max-candidate-attempts must be greater than 0")
        );
    }

    #[test]
    fn validate_cli_args_rejects_self_update_attempts_without_candidate_run() {
        let args = parse_cli_args(
            [
                "--self-update-plan",
                "--self-update-max-candidate-attempts=2",
                "add",
                "runner",
            ]
            .into_iter()
            .map(str::to_owned),
        )
        .expect("args should parse");

        let error =
            validate_cli_args(&args).expect_err("attempt count should require candidate run");

        assert!(
            error
                .to_string()
                .contains("--self-update-max-candidate-attempts requires --self-update-run")
        );
    }

    #[test]
    fn validate_cli_args_allows_self_update_run_without_candidate_commands() {
        let args = parse_cli_args(
            [
                "--self-update-run",
                "--self-update-rollback-on-reject",
                "--self-update-commit-on-accept",
                "--self-update-max-candidate-attempts=2",
                "--self-update-changelog=docs/model-update.md",
                "add",
                "runner",
            ]
            .into_iter()
            .map(str::to_owned),
        )
        .expect("args should parse");

        assert_eq!(args.self_update.mode, SelfUpdateMode::RunCycle);
        assert!(args.self_update.candidate_commands.is_empty());
        assert_eq!(
            args.self_update.rollback_policy,
            SelfUpdateRollbackPolicy::Execute
        );
        assert_eq!(
            args.self_update.commit_policy,
            SelfUpdateCommitPolicy::Commit
        );
        assert_eq!(args.self_update.max_candidate_attempts, 2);
        assert_eq!(
            args.self_update.changelog_path,
            Some("docs/model-update.md".into())
        );
        validate_cli_args(&args).expect("run without candidate command should use model turn");
    }

    #[test]
    fn validate_cli_args_rejects_candidate_command_without_run_cycle() {
        let args = parse_cli_args(
            [
                "--self-update-plan",
                "--self-update-candidate-command",
                "sh apply.sh",
                "add",
                "runner",
            ]
            .into_iter()
            .map(str::to_owned),
        )
        .expect("args should parse");

        let error = validate_cli_args(&args).expect_err("candidate command should require run");

        assert!(
            error
                .to_string()
                .contains("--self-update-candidate-command requires --self-update-run")
        );
    }

    #[test]
    fn validate_cli_args_rejects_run_policies_without_run_cycle() {
        let rollback_args = parse_cli_args(
            [
                "--self-update-plan",
                "--self-update-rollback-on-reject",
                "add",
                "runner",
            ]
            .into_iter()
            .map(str::to_owned),
        )
        .expect("args should parse");
        let rollback_error =
            validate_cli_args(&rollback_args).expect_err("rollback should require run");
        assert!(
            rollback_error
                .to_string()
                .contains("--self-update-rollback-on-reject requires --self-update-run")
        );

        let commit_args = parse_cli_args(
            [
                "--self-update-plan",
                "--self-update-commit-on-accept",
                "add",
                "runner",
            ]
            .into_iter()
            .map(str::to_owned),
        )
        .expect("args should parse");
        let commit_error = validate_cli_args(&commit_args).expect_err("commit should require run");
        assert!(
            commit_error
                .to_string()
                .contains("--self-update-commit-on-accept requires --self-update-run")
        );
    }

    #[test]
    fn validate_cli_args_rejects_changelog_without_run_cycle() {
        let args = parse_cli_args(
            [
                "--self-update-plan",
                "--self-update-changelog",
                "docs/update.md",
                "add",
                "runner",
            ]
            .into_iter()
            .map(str::to_owned),
        )
        .expect("args should parse");

        let error = validate_cli_args(&args).expect_err("changelog should require run");

        assert!(
            error
                .to_string()
                .contains("--self-update-changelog requires --self-update-run")
        );
    }

    #[test]
    fn validate_cli_args_rejects_swe_smoke_without_verification() {
        let args = parse_cli_args(
            ["--self-update-include-swe-smoke", "add", "verification"]
                .into_iter()
                .map(str::to_owned),
        )
        .expect("args should parse");

        let error = validate_cli_args(&args).expect_err("swe smoke should require verification");

        assert!(
            error
                .to_string()
                .contains("--self-update-include-swe-smoke requires")
        );
    }

    #[test]
    fn parse_cli_args_keeps_json_like_text_after_prompt_starts() {
        let args = parse_cli_args(["explain", "--json"].into_iter().map(str::to_owned))
            .expect("args should parse");

        assert_eq!(
            args,
            CliArgs {
                workspace: None,
                prompt_file: None,
                swe_bench_instance: None,
                swe_bench_instances: None,
                swe_bench_workspace_root: None,
                swe_bench_prediction: None,
                swe_bench_report: None,
                swe_bench_reset_worktree: false,
                require_clean_worktree: false,
                self_update: SelfUpdateCli::default(),
                max_model_iterations: None,
                output_format: OutputFormat::Human,
                prompt: "explain --json".to_owned(),
            }
        );
    }

    #[test]
    fn parse_cli_args_accepts_prompt_file_and_iteration_override() {
        let args = parse_cli_args(
            [
                "--prompt-file=task.md",
                "--max-model-iterations",
                "256",
                "--json",
            ]
            .into_iter()
            .map(str::to_owned),
        )
        .expect("args should parse");

        assert_eq!(
            args,
            CliArgs {
                workspace: None,
                prompt_file: Some("task.md".into()),
                swe_bench_instance: None,
                swe_bench_instances: None,
                swe_bench_workspace_root: None,
                swe_bench_prediction: None,
                swe_bench_report: None,
                swe_bench_reset_worktree: false,
                require_clean_worktree: false,
                self_update: SelfUpdateCli::default(),
                max_model_iterations: Some(256),
                output_format: OutputFormat::Json,
                prompt: String::new(),
            }
        );
    }

    #[test]
    fn parse_cli_args_accepts_swe_bench_instance() {
        let args = parse_cli_args(
            [
                "--swe-bench-instance=instance.json",
                "--swe-bench-prediction",
                "predictions.jsonl",
                "--require-clean-worktree",
                "--json",
            ]
            .into_iter()
            .map(str::to_owned),
        )
        .expect("args should parse");

        assert_eq!(
            args,
            CliArgs {
                workspace: None,
                prompt_file: None,
                swe_bench_instance: Some("instance.json".into()),
                swe_bench_instances: None,
                swe_bench_workspace_root: None,
                swe_bench_prediction: Some("predictions.jsonl".into()),
                swe_bench_report: None,
                swe_bench_reset_worktree: false,
                require_clean_worktree: true,
                self_update: SelfUpdateCli::default(),
                max_model_iterations: None,
                output_format: OutputFormat::Json,
                prompt: String::new(),
            }
        );
    }

    #[test]
    fn parse_cli_args_accepts_swe_bench_batch() {
        let args = parse_cli_args(
            [
                "--swe-bench-instances=verified.jsonl",
                "--swe-bench-workspace-root",
                "workspaces",
                "--swe-bench-prediction",
                "predictions.jsonl",
                "--swe-bench-report=report.jsonl",
                "--swe-bench-reset-worktree",
                "--max-model-iterations=256",
                "--json",
            ]
            .into_iter()
            .map(str::to_owned),
        )
        .expect("args should parse");

        assert_eq!(
            args,
            CliArgs {
                workspace: None,
                prompt_file: None,
                swe_bench_instance: None,
                swe_bench_instances: Some("verified.jsonl".into()),
                swe_bench_workspace_root: Some("workspaces".into()),
                swe_bench_prediction: Some("predictions.jsonl".into()),
                swe_bench_report: Some("report.jsonl".into()),
                swe_bench_reset_worktree: true,
                require_clean_worktree: false,
                self_update: SelfUpdateCli::default(),
                max_model_iterations: Some(256),
                output_format: OutputFormat::Json,
                prompt: String::new(),
            }
        );
        validate_cli_args(&args).expect("batch args should validate");
    }

    #[test]
    fn parse_cli_args_keeps_prompt_file_like_text_after_prompt_starts() {
        let args = parse_cli_args(
            ["explain", "--prompt-file=task.md"]
                .into_iter()
                .map(str::to_owned),
        )
        .expect("args should parse");

        assert_eq!(
            args,
            CliArgs {
                workspace: None,
                prompt_file: None,
                swe_bench_instance: None,
                swe_bench_instances: None,
                swe_bench_workspace_root: None,
                swe_bench_prediction: None,
                swe_bench_report: None,
                swe_bench_reset_worktree: false,
                require_clean_worktree: false,
                self_update: SelfUpdateCli::default(),
                max_model_iterations: None,
                output_format: OutputFormat::Human,
                prompt: "explain --prompt-file=task.md".to_owned(),
            }
        );
    }

    #[test]
    fn parse_cli_args_rejects_zero_iteration_override() {
        let error = parse_cli_args(
            ["--max-model-iterations=0", "fix", "tests"]
                .into_iter()
                .map(str::to_owned),
        )
        .expect_err("zero iteration override should fail");

        assert!(error.to_string().contains("greater than 0"));
    }

    #[test]
    fn parse_cli_args_rejects_unknown_output_format() {
        let error = parse_cli_args(
            ["--output=xml", "fix", "tests"]
                .into_iter()
                .map(str::to_owned),
        )
        .expect_err("unknown output should fail");

        assert!(error.to_string().contains("unsupported output format"));
    }

    #[test]
    fn validate_cli_args_rejects_prediction_without_instance() {
        let args = parse_cli_args(
            ["--swe-bench-prediction=predictions.jsonl", "fix", "tests"]
                .into_iter()
                .map(str::to_owned),
        )
        .expect("args should parse");

        let error = validate_cli_args(&args).expect_err("prediction without instance should fail");

        assert!(
            error
                .to_string()
                .contains("--swe-bench-prediction requires --swe-bench-instance")
        );
    }

    #[test]
    fn validate_cli_args_rejects_incomplete_swe_bench_batch() {
        let args = parse_cli_args(std::iter::once(
            "--swe-bench-instances=verified.jsonl".to_owned(),
        ))
        .expect("args should parse");

        let error = validate_cli_args(&args).expect_err("workspace root should be required");

        assert!(
            error
                .to_string()
                .contains("--swe-bench-instances requires --swe-bench-workspace-root")
        );
    }

    #[test]
    fn validate_cli_args_rejects_reset_without_swe_bench_source() {
        let args = parse_cli_args(
            ["--swe-bench-reset-worktree", "fix", "tests"]
                .into_iter()
                .map(str::to_owned),
        )
        .expect("args should parse");

        let error = validate_cli_args(&args).expect_err("SWE-bench source should be required");

        assert!(
            error
                .to_string()
                .contains("--swe-bench-reset-worktree requires")
        );
    }

    #[test]
    fn load_cli_prompt_reads_prompt_file() {
        let tempdir = tempdir().expect("tempdir should be created");
        let prompt_file = tempdir.path().join("task.md");
        fs::write(&prompt_file, "Fix the regression.\n").expect("prompt file should be written");

        let prompt = load_cli_prompt(&CliArgs {
            workspace: None,
            prompt_file: Some(prompt_file),
            swe_bench_instance: None,
            swe_bench_instances: None,
            swe_bench_workspace_root: None,
            swe_bench_prediction: None,
            swe_bench_report: None,
            swe_bench_reset_worktree: false,
            require_clean_worktree: false,
            self_update: SelfUpdateCli::default(),
            max_model_iterations: None,
            output_format: OutputFormat::Json,
            prompt: String::new(),
        })
        .expect("prompt should load");

        assert_eq!(prompt, "Fix the regression.\n");
    }

    #[test]
    fn load_cli_prompt_renders_swe_bench_instance() {
        let tempdir = tempdir().expect("tempdir should be created");
        let instance_file = tempdir.path().join("instance.json");
        fs::write(
            &instance_file,
            serde_json::json!({
                "instance_id": "demo__repo-123",
                "repo": "demo/repo",
                "base_commit": "abc123",
                "problem_statement": "Fix the parser crash.",
                "hints_text": "Look at parse_value.",
                "test_patch": "diff --git a/test.py b/test.py\n+assert fixed",
            })
            .to_string(),
        )
        .expect("instance file should be written");

        let prompt = load_cli_prompt(&CliArgs {
            workspace: None,
            prompt_file: None,
            swe_bench_instance: Some(instance_file),
            swe_bench_instances: None,
            swe_bench_workspace_root: None,
            swe_bench_prediction: None,
            swe_bench_report: None,
            swe_bench_reset_worktree: false,
            require_clean_worktree: false,
            self_update: SelfUpdateCli::default(),
            max_model_iterations: None,
            output_format: OutputFormat::Json,
            prompt: String::new(),
        })
        .expect("SWE-bench prompt should render");

        assert!(prompt.contains("# SWE-bench Verified Repair Task"));
        assert!(prompt.contains("Instance: demo__repo-123"));
        assert!(prompt.contains("Repository: demo/repo"));
        assert!(prompt.contains("Base commit: abc123"));
        assert!(prompt.contains("Fix the parser crash."));
        assert!(prompt.contains("Look at parse_value."));
        assert!(prompt.contains("```diff"));
    }

    #[test]
    fn load_swe_bench_instances_accepts_jsonl_and_arrays() {
        let tempdir = tempdir().expect("tempdir should be created");
        let jsonl_path = tempdir.path().join("instances.jsonl");
        fs::write(
            &jsonl_path,
            [
                serde_json::json!({
                    "instance_id": "demo__repo-1",
                    "problem_statement": "Fix one.",
                })
                .to_string(),
                serde_json::json!({
                    "instance_id": "demo__repo-2",
                    "problem_statement": "Fix two.",
                })
                .to_string(),
            ]
            .join("\n"),
        )
        .expect("jsonl file should be written");

        let instances =
            load_swe_bench_instances(&jsonl_path).expect("jsonl instances should parse");

        assert_eq!(instances.len(), 2);
        assert_eq!(instances[0]["instance_id"], "demo__repo-1");

        let array_path = tempdir.path().join("instances.json");
        fs::write(
            &array_path,
            serde_json::json!([
                {
                    "instance_id": "demo__repo-3",
                    "problem_statement": "Fix three.",
                }
            ])
            .to_string(),
        )
        .expect("array file should be written");

        let instances =
            load_swe_bench_instances(&array_path).expect("array instances should parse");

        assert_eq!(instances.len(), 1);
        assert_eq!(instances[0]["instance_id"], "demo__repo-3");
    }

    #[test]
    fn resolve_swe_bench_instance_workspace_uses_root_and_overrides() {
        let tempdir = tempdir().expect("tempdir should be created");
        let default_workspace = tempdir.path().join("demo__repo-123");
        fs::create_dir(&default_workspace).expect("default workspace should be created");
        let instance = serde_json::json!({
            "instance_id": "demo__repo-123",
            "problem_statement": "Fix it.",
        });

        let resolved = resolve_swe_bench_instance_workspace(&instance, tempdir.path())
            .expect("workspace should resolve");

        assert_eq!(resolved, default_workspace.canonicalize().unwrap());

        let override_workspace = tempdir.path().join("custom");
        fs::create_dir(&override_workspace).expect("override workspace should be created");
        let instance = serde_json::json!({
            "instance_id": "demo__repo-456",
            "workspace": "custom",
            "problem_statement": "Fix it.",
        });

        let resolved = resolve_swe_bench_instance_workspace(&instance, tempdir.path())
            .expect("override workspace should resolve");

        assert_eq!(resolved, override_workspace.canonicalize().unwrap());
    }

    #[test]
    fn load_cli_prompt_rejects_mixed_prompt_sources() {
        let error = load_cli_prompt(&CliArgs {
            workspace: None,
            prompt_file: Some("task.md".into()),
            swe_bench_instance: None,
            swe_bench_instances: None,
            swe_bench_workspace_root: None,
            swe_bench_prediction: None,
            swe_bench_report: None,
            swe_bench_reset_worktree: false,
            require_clean_worktree: false,
            self_update: SelfUpdateCli::default(),
            max_model_iterations: None,
            output_format: OutputFormat::Human,
            prompt: "inline task".to_owned(),
        })
        .expect_err("mixed prompt sources should fail");

        assert!(error.to_string().contains("choose only one prompt source"));
    }

    #[test]
    fn collect_git_diff_for_prediction_includes_untracked_files() {
        let tempdir = tempdir().expect("tempdir should be created");
        init_git_repo(tempdir.path());
        fs::write(tempdir.path().join("tracked.txt"), "before\n")
            .expect("tracked fixture should be written");
        run_git(tempdir.path(), &["add", "tracked.txt"]);
        run_git(tempdir.path(), &["commit", "-m", "base"]);
        fs::write(tempdir.path().join("tracked.txt"), "after\n")
            .expect("tracked fixture should be modified");
        fs::write(tempdir.path().join("new.txt"), "new file\n")
            .expect("new fixture should be written");

        let diff =
            collect_git_diff_for_prediction(tempdir.path()).expect("diff should be collected");

        assert!(diff.contains("diff --git a/tracked.txt b/tracked.txt"));
        assert!(diff.contains("-before"));
        assert!(diff.contains("+after"));
        assert!(diff.contains("diff --git a/new.txt b/new.txt"));
        assert!(diff.contains("+new file"));
    }

    #[test]
    fn write_swe_bench_prediction_appends_jsonl_patch() {
        let tempdir = tempdir().expect("tempdir should be created");
        init_git_repo(tempdir.path());
        fs::write(tempdir.path().join("bug.py"), "bad = True\n")
            .expect("fixture should be written");
        run_git(tempdir.path(), &["add", "bug.py"]);
        run_git(tempdir.path(), &["commit", "-m", "base"]);
        fs::write(tempdir.path().join("bug.py"), "bad = False\n")
            .expect("fixture should be modified");
        let instance_path = tempdir.path().join("instance.json");
        fs::write(
            &instance_path,
            serde_json::json!({
                "instance_id": "demo__repo-456",
                "problem_statement": "Fix it.",
            })
            .to_string(),
        )
        .expect("instance file should be written");
        let prediction_path = tempdir.path().join("predictions.jsonl");
        let args = CliArgs {
            workspace: None,
            prompt_file: None,
            swe_bench_instance: Some(instance_path),
            swe_bench_instances: None,
            swe_bench_workspace_root: None,
            swe_bench_prediction: Some(prediction_path.clone()),
            swe_bench_report: None,
            swe_bench_reset_worktree: false,
            require_clean_worktree: false,
            self_update: SelfUpdateCli::default(),
            max_model_iterations: None,
            output_format: OutputFormat::Json,
            prompt: String::new(),
        };

        write_swe_bench_prediction(tempdir.path(), &args, &prediction_path)
            .expect("prediction should be written");

        let raw = fs::read_to_string(prediction_path).expect("prediction should be readable");
        let prediction: serde_json::Value =
            serde_json::from_str(raw.trim()).expect("prediction should be JSON");
        assert_eq!(prediction["instance_id"], "demo__repo-456");
        assert_eq!(prediction["model_name_or_path"], "sapience");
        assert!(
            prediction["model_patch"]
                .as_str()
                .expect("patch should be a string")
                .contains("+bad = False")
        );
    }

    #[test]
    fn ensure_clean_worktree_accepts_clean_repo() {
        let tempdir = tempdir().expect("tempdir should be created");
        init_git_repo(tempdir.path());
        fs::write(tempdir.path().join("tracked.txt"), "clean\n")
            .expect("fixture should be written");
        run_git(tempdir.path(), &["add", "tracked.txt"]);
        run_git(tempdir.path(), &["commit", "-m", "base"]);

        ensure_clean_worktree(tempdir.path()).expect("clean repo should pass");
    }

    #[test]
    fn ensure_clean_worktree_rejects_modified_and_untracked_files() {
        let tempdir = tempdir().expect("tempdir should be created");
        init_git_repo(tempdir.path());
        fs::write(tempdir.path().join("tracked.txt"), "before\n")
            .expect("fixture should be written");
        run_git(tempdir.path(), &["add", "tracked.txt"]);
        run_git(tempdir.path(), &["commit", "-m", "base"]);
        fs::write(tempdir.path().join("tracked.txt"), "after\n")
            .expect("fixture should be modified");
        fs::write(tempdir.path().join("new.txt"), "new file\n")
            .expect("new fixture should be written");

        let error = ensure_clean_worktree(tempdir.path()).expect_err("dirty repo should fail");
        let message = error.to_string();
        assert!(message.contains("workspace has uncommitted changes"));
        assert!(message.contains("tracked.txt"));
        assert!(message.contains("new.txt"));
    }

    #[test]
    fn resolve_workspace_root_canonicalizes_configured_directory() {
        let tempdir = tempdir().expect("tempdir should be created");

        let workspace = resolve_workspace_root(Some(tempdir.path().to_path_buf()))
            .expect("workspace should resolve");

        assert_eq!(
            workspace,
            tempdir
                .path()
                .canonicalize()
                .expect("tempdir should canonicalize")
        );
    }

    fn init_git_repo(path: &std::path::Path) {
        run_git(path, &["init"]);
        run_git(path, &["config", "user.email", "sapience@example.invalid"]);
        run_git(path, &["config", "user.name", "Sapience Test"]);
    }

    fn run_git(path: &std::path::Path, args: &[&str]) {
        let output = Command::new("git")
            .arg("-C")
            .arg(path)
            .args(args)
            .output()
            .expect("git should run");
        assert!(
            output.status.success(),
            "git {} failed: {}",
            args.join(" "),
            String::from_utf8_lossy(&output.stderr)
        );
    }

    fn write_minimal_sapience_workspace(root: &std::path::Path) {
        fs::create_dir_all(root.join("crates/sapience-runtime/src"))
            .expect("runtime source dir should be created");
        fs::create_dir_all(root.join(".cargo")).expect("cargo config dir should be created");
        fs::write(
            root.join(".cargo/config.toml"),
            "[build]\ntarget-dir = \"target\"\n",
        )
        .expect("cargo config should be written");
        fs::write(
            root.join("Cargo.toml"),
            "[workspace]\nmembers = [\"crates/sapience-runtime\"]\nresolver = \"3\"\n",
        )
        .expect("workspace manifest should be written");
        fs::write(
            root.join("crates/sapience-runtime/Cargo.toml"),
            "[package]\nname = \"sapience-runtime-fixture\"\nversion = \"0.0.0\"\nedition = \"2024\"\n",
        )
        .expect("runtime manifest should be written");
        fs::write(
            root.join("crates/sapience-runtime/src/lib.rs"),
            "pub fn marker() -> &'static str { \"before\" }\n",
        )
        .expect("runtime source should be written");
        write_script(root.join("baseline_score.sh"), "printf 'score=1\\n'\n");
        write_script(root.join("candidate_score.sh"), "printf 'score=2\\n'\n");
        write_script(root.join("swe_smoke_score.sh"), "printf 'score=2\\n'\n");
        write_script(
            root.join("external_swe.sh"),
            "if [ \"$1\" = baseline ]; then printf 'score=1\\n'; else printf 'score=2\\n'; fi\n",
        );
        write_official_swe_bench_report(root.join("baseline-official.json"), 2, 2, 1);
        write_official_swe_bench_report(root.join("candidate-official.json"), 2, 2, 2);
        make_executable(&root.join("baseline_score.sh"));
        make_executable(&root.join("candidate_score.sh"));
        make_executable(&root.join("swe_smoke_score.sh"));
        make_executable(&root.join("external_swe.sh"));
    }

    fn minimal_verification_pipeline() -> VerificationPipeline {
        VerificationPipeline {
            baseline_commands: vec![CommandPlan::exec(
                "baseline SWE score",
                "sh baseline_score.sh",
                30_000,
            )],
            candidate_commands: vec![CommandPlan::exec(
                "candidate SWE score",
                "sh candidate_score.sh",
                30_000,
            )],
            swe_smoke_command: CommandPlan::exec(
                "candidate SWE smoke benchmark",
                "sh swe_smoke_score.sh",
                30_000,
            ),
            external_swe_bench: Some(
                ExternalSweBenchHarnessPlan::new(
                    "local swe bench",
                    CommandPlan::exec(
                        "external SWE-bench baseline",
                        "sh external_swe.sh baseline",
                        30_000,
                    ),
                    CommandPlan::exec(
                        "external SWE-bench candidate",
                        "sh external_swe.sh candidate",
                        30_000,
                    ),
                )
                .with_official_report_paths(
                    "baseline-official.json".into(),
                    "candidate-official.json".into(),
                ),
            ),
            acceptance_rule: "candidate must keep verification passing".to_owned(),
        }
    }

    fn write_official_swe_bench_report(
        path: impl AsRef<std::path::Path>,
        submitted_instances: usize,
        completed_instances: usize,
        resolved_instances: usize,
    ) {
        let report = serde_json::json!({
            "total_instances": submitted_instances,
            "submitted_instances": submitted_instances,
            "completed_instances": completed_instances,
            "resolved_instances": resolved_instances,
            "unresolved_instances": submitted_instances.saturating_sub(resolved_instances),
            "empty_patch_instances": 0,
            "error_instances": submitted_instances.saturating_sub(completed_instances),
            "schema_version": 2,
        });
        let text = serde_json::to_string_pretty(&report).expect("report should encode");
        fs::write(path, text).expect("official SWE-bench report should be written");
    }

    fn write_script(path: impl AsRef<std::path::Path>, content: &str) {
        fs::write(path, content).expect("script should be written");
    }

    #[cfg(unix)]
    fn make_executable(path: &std::path::Path) {
        use std::os::unix::fs::PermissionsExt;

        let mut permissions = fs::metadata(path)
            .expect("script should exist")
            .permissions();
        permissions.set_mode(0o755);
        fs::set_permissions(path, permissions).expect("script should be executable");
    }

    #[cfg(not(unix))]
    fn make_executable(_path: &std::path::Path) {}

    #[test]
    fn parse_repl_action_recognizes_commands() {
        assert_eq!(parse_repl_action(""), ReplAction::Empty);
        assert_eq!(parse_repl_action("  /clear  "), ReplAction::Clear);
        assert_eq!(parse_repl_action("/quit"), ReplAction::Exit);
        assert_eq!(
            parse_repl_action("clear"),
            ReplAction::Prompt("clear".to_owned())
        );
        assert_eq!(
            parse_repl_action("quit"),
            ReplAction::Prompt("quit".to_owned())
        );
        assert_eq!(
            parse_repl_action("explain this repo"),
            ReplAction::Prompt("explain this repo".to_owned())
        );
    }

    #[test]
    fn char_display_width_handles_ascii_and_cjk() {
        assert_eq!(char_display_width('a'), 1);
        assert_eq!(char_display_width('你'), 2);
    }

    #[test]
    fn event_printer_tracks_failed_turns_for_batch_exit_status() {
        let mut printer = EventPrinter::default();

        printer
            .print(TurnEvent::TurnFailed {
                turn_id: TurnId("turn-1".to_owned()),
                message: "model exhausted iteration budget".to_owned(),
            })
            .expect("failure event should print");

        assert_eq!(
            printer.failure_message(),
            Some("model exhausted iteration budget")
        );
    }

    #[test]
    fn tool_registry_uses_codex_toolset_when_configured() {
        let registry = build_tool_registry(Toolset::Codex);
        let names = registry
            .specs()
            .into_iter()
            .map(|spec| spec.name)
            .collect::<Vec<_>>();

        assert_eq!(
            names,
            vec![
                "list_files",
                "read_file",
                "search_text",
                "apply_patch",
                "exec_command",
                "self_modify"
            ]
        );
    }

    #[test]
    fn tool_registry_uses_swe_toolset_when_configured() {
        let registry = build_tool_registry(Toolset::Swe);
        let names = registry
            .specs()
            .into_iter()
            .map(|spec| spec.name)
            .collect::<Vec<_>>();

        assert_eq!(
            names,
            vec![
                "find_file",
                "search_file",
                "search_dir",
                "open",
                "goto",
                "scroll_down",
                "scroll_up",
                "list_files",
                "edit",
                "exec_command",
                "self_modify"
            ]
        );
    }

    #[test]
    fn sandbox_binary_helpers_accept_env_style_overrides() {
        assert_eq!(
            binary_from_override_or_name(Some("/nix/store/git/bin/git"), "git"),
            "/nix/store/git/bin/git"
        );
        assert_eq!(binary_from_override_or_name(Some("  "), "git"), "git");
        assert_eq!(binary_from_override_or_name(None, "env"), "env");
    }

    #[test]
    fn git_sandbox_command_uses_pinned_env_and_git_binaries() {
        let command = git_sandbox_command_with_binaries(
            &["status", "--short"],
            Some(&[("GIT_INDEX_FILE", "/tmp/index")]),
            Some("/nix/store/coreutils/bin/env"),
            Some("/nix/store/git/bin/git"),
        );

        assert_eq!(
            command,
            vec![
                "/nix/store/coreutils/bin/env",
                "GIT_INDEX_FILE=/tmp/index",
                "/nix/store/git/bin/git",
                "status",
                "--short"
            ]
        );
    }
}
