//! Command-line entrypoint for the sapience bootstrap runtime.

use std::env;
use std::fs;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, bail};
use crossterm::cursor::MoveLeft;
use crossterm::event::{self, Event, KeyCode, KeyEvent, KeyModifiers};
use crossterm::terminal::{Clear, ClearType, disable_raw_mode, enable_raw_mode};
use sapience_model::{AnthropicModelClient, ModelClient, OpenAiModelClient};
use sapience_protocol::{SessionId, TurnEvent, UserInput};
use sapience_runtime::{RunningTurn, Runtime, RuntimeOptions, RuntimeSession};
use sapience_tools::{
    ToolRegistry, register_codex_edit_tools, register_codex_read_tools, register_shell_tools,
    register_swe_edit_tools, register_swe_read_tools,
};
use tokio_stream::{StreamExt, wrappers::ReceiverStream};
use unicode_width::UnicodeWidthChar;

mod config;

use crate::config::{AppConfig, ModelProvider, Toolset};

#[tokio::main]
async fn main() -> Result<()> {
    let cli_args = parse_cli_args(env::args().skip(1))?;
    validate_cli_args(&cli_args)?;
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
        run_interactive(runtime).await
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
            base_instruction: Some(base_instruction),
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
    max_model_iterations: Option<usize>,
    output_format: OutputFormat,
    prompt: String,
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

        if arg == "--swe-bench-reset-worktree" {
            swe_bench_reset_worktree = true;
            continue;
        }

        if arg == "--require-clean-worktree" {
            require_clean_worktree = true;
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
        max_model_iterations,
        output_format,
        prompt: prompt_from_args(prompt_args),
    })
}

fn validate_cli_args(args: &CliArgs) -> Result<()> {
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
    let git_dir = git_output(workspace_root, &["rev-parse", "--git-dir"], None)?;
    let git_dir = PathBuf::from(git_dir.trim());
    let index_path = if git_dir.is_absolute() {
        git_dir.join("index")
    } else {
        workspace_root.join(git_dir).join("index")
    };
    let unique_suffix = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |duration| duration.as_nanos());
    let temp_index_parent = index_path
        .parent()
        .unwrap_or_else(|| std::path::Path::new("."));
    let temp_index = temp_index_parent.join(format!(
        "sapience-prediction-index-{}-{unique_suffix}",
        std::process::id()
    ));

    match fs::copy(&index_path, &temp_index) {
        Ok(_) => {}
        Err(error) if error.kind() == io::ErrorKind::NotFound => {
            fs::File::create(&temp_index).with_context(|| {
                format!(
                    "failed to create temporary git index {}",
                    temp_index.display()
                )
            })?;
        }
        Err(error) => {
            return Err(error).with_context(|| {
                format!(
                    "failed to copy git index {} to {}",
                    index_path.display(),
                    temp_index.display()
                )
            });
        }
    }

    let temp_index_value = temp_index.display().to_string();
    let envs = [("GIT_INDEX_FILE", temp_index_value.as_str())];
    let result = (|| {
        git_output_with_status(workspace_root, &["add", "-N", "--", "."], Some(&envs))?;
        git_output_with_status(
            workspace_root,
            &["diff", "--binary", "--no-ext-diff"],
            Some(&envs),
        )
    })();

    let _ = fs::remove_file(temp_index.with_extension("lock"));
    let _ = fs::remove_file(&temp_index);
    result
}

fn git_output(
    workspace_root: &std::path::Path,
    args: &[&str],
    envs: Option<&[(&str, &str)]>,
) -> Result<String> {
    let output = git_output_with_status(workspace_root, args, envs)?;
    Ok(output)
}

fn git_output_with_status(
    workspace_root: &std::path::Path,
    args: &[&str],
    envs: Option<&[(&str, &str)]>,
) -> Result<String> {
    let mut command = Command::new("git");
    command.arg("-C").arg(workspace_root);
    command.args(args);
    if let Some(envs) = envs {
        for (key, value) in envs {
            command.env(key, value);
        }
    }
    let output = command.output().with_context(|| {
        format!(
            "failed to execute git {} in {}",
            args.join(" "),
            workspace_root.display()
        )
    })?;
    if !output.status.success() {
        bail!(
            "git {} failed with status {}: {}",
            args.join(" "),
            output.status,
            String::from_utf8_lossy(&output.stderr)
        );
    }
    Ok(String::from_utf8_lossy(&output.stdout).into_owned())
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

async fn run_interactive(runtime: Runtime<Box<dyn ModelClient>>) -> Result<()> {
    let session = runtime.start_session(SessionId("local-session".to_owned()));
    let mut ctrl_c_state = CtrlCState::default();
    println!(
        "sapience interactive mode. Commands: /clear, /quit. During a turn: Esc or Ctrl-C interrupts; Ctrl-C twice quits."
    );

    loop {
        print!("sapience> ");
        io::stdout().flush()?;

        match read_repl_action(&mut ctrl_c_state)? {
            ReplAction::Empty => {}
            ReplAction::Clear => {
                ctrl_c_state.reset();
                session.clear()?;
                println!("session context cleared");
            }
            ReplAction::Exit => return Ok(()),
            ReplAction::Prompt(prompt) => {
                ctrl_c_state.reset();
                if run_session_turn(&session, prompt, &mut ctrl_c_state).await? == TurnOutcome::Quit
                {
                    return Ok(());
                }
            }
        }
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
    Prompt(String),
}

fn parse_repl_action(input: &str) -> ReplAction {
    let trimmed = input.trim();
    match trimmed {
        "" => ReplAction::Empty,
        "/clear" => ReplAction::Clear,
        "/quit" => ReplAction::Exit,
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
    use std::fs;
    use std::process::Command;

    use super::{
        CliArgs, EventPrinter, OutputFormat, ReplAction, build_tool_registry, char_display_width,
        collect_git_diff_for_prediction, ensure_clean_worktree, load_cli_prompt,
        load_swe_bench_instances, parse_cli_args, parse_repl_action, prompt_from_args,
        resolve_swe_bench_instance_workspace, resolve_workspace_root, validate_cli_args,
        write_swe_bench_prediction,
    };
    use crate::config::Toolset;
    use sapience_protocol::{TurnEvent, TurnId};
    use tempfile::tempdir;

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
                max_model_iterations: None,
                output_format: OutputFormat::Json,
                prompt: "fix tests".to_owned(),
            }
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
                "write_stdin"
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
                "write_stdin"
            ]
        );
    }
}
