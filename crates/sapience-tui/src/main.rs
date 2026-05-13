//! Sapience TUI -- terminal user interface for the sapience coding agent.

mod app;
mod config;
mod event;
mod render;
mod widgets;

use std::env;
use std::fs;
use std::io::{self, Stdout, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use anyhow::{Context, Result};
use app::{App, AppState, ChatMessage, MessageRole};
use crossterm::event::{
    DisableMouseCapture, EnableMouseCapture, Event, KeyCode, KeyModifiers, MouseEventKind,
};
use crossterm::execute;
use crossterm::terminal::{
    EnterAlternateScreen, LeaveAlternateScreen, disable_raw_mode, enable_raw_mode,
};
use ratatui::Terminal;
use ratatui::backend::CrosstermBackend;
use sapience_protocol::{SessionId, UserInput};
use sapience_runtime::self_update::{
    CommandExecutionResult, FeatureRequest, IdleSelfUpdateMode, IdleSelfUpdatePolicy,
    IdleSelfUpdateScheduler, IdleSelfUpdateSource, IdleSelfUpdateTick, IdleSelfUpdateTickReport,
    IdleSelfUpdateTickStatus, SandboxExecutionMetadata, SelfUpdateExecutionOptions,
    SelfUpdateExecutor, SelfUpdateOrchestrator, SelfUpdateOrchestratorReport, SelfUpdateRunner,
    UpdateProposal,
};
use tokio::sync::{mpsc, watch};
use tokio::task::JoinHandle;
use tokio_stream::StreamExt;

use crate::event::{SelfUpdateTaskOutcome, TuiEvent, TurnForwarder, spawn_turn_forwarder};

type Tui = Terminal<CrosstermBackend<Stdout>>;
type ModelRuntime = sapience_runtime::Runtime<Box<dyn sapience_model::ModelClient>>;
type ModelSession = sapience_runtime::RuntimeSession<Box<dyn sapience_model::ModelClient>>;

#[derive(Debug, Eq, PartialEq)]
enum TuiCommand {
    Clear,
    Goals,
    Help,
    Quit,
    SelfUpdate(SelfUpdateCommand),
    SelfUpdateSettings(SelfUpdateSettingsCommand),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum SelfUpdateCommand {
    Plan,
    Run,
    Verify,
    Status,
    Cancel,
    IdleCheck,
    IdleWatch,
    IdleStop,
    Changelog,
    Attempts,
    SweBench,
}

#[derive(Clone, Debug, Eq, PartialEq)]
enum SelfUpdateSettingsCommand {
    Show,
    SetRunSweSmoke(bool),
    SetRollbackOnReject(bool),
    SetCommitOnAccept(bool),
    SetAutoIdleWatch(bool),
    SetCandidateMode(config::SelfUpdateCandidateMode),
    AddCandidateCommand(String),
    RemoveCandidateCommand(usize),
    ClearCandidateCommands,
    SetMaxCandidateAttempts(usize),
    SetIdleWatchIntervalSeconds(u64),
    SetIdleMinSeconds(u64),
    SetIdleMaxRunsPerWindow(u32),
    SetRequireCleanWorktree(bool),
    SetChangelogPath(PathBuf),
    SetAttemptLedgerPath(PathBuf),
    SetExternalSweBenchName(String),
    SetExternalSweBenchBaselineCommand(String),
    SetExternalSweBenchCandidateCommand(String),
    SetExternalSweBenchArtifactDir(PathBuf),
    SetExternalSweBenchBaselineReport(Option<PathBuf>),
    SetExternalSweBenchCandidateReport(Option<PathBuf>),
    ClearExternalSweBench,
}

enum OptionalPathSetting {
    Clear,
    Set(PathBuf),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum SelfUpdateTaskKind {
    Run,
    Verify,
    IdleWatch,
}

struct TuiSelfUpdateTask {
    id: u64,
    cancel_tx: watch::Sender<bool>,
    join_handle: JoinHandle<()>,
    abort_on_cancel: bool,
    cancel_requested: bool,
    kind: SelfUpdateTaskKind,
}

impl TuiSelfUpdateTask {
    fn cancel(&mut self) {
        self.cancel_requested = true;
        let _ = self.cancel_tx.send(true);
        if self.abort_on_cancel {
            self.join_handle.abort();
        }
    }
}

#[derive(Clone, Copy)]
struct TuiRuntimeContext<'a> {
    runtime: &'a Arc<ModelRuntime>,
    session: &'a ModelSession,
    workspace_root: &'a Path,
}

struct TuiTaskContext<'a> {
    active_forwarder: &'a mut Option<TurnForwarder>,
    next_forwarder_id: &'a mut u64,
    active_self_update_task: &'a mut Option<TuiSelfUpdateTask>,
    next_self_update_task_id: &'a mut u64,
    self_update_config: &'a mut config::SelfUpdateFileConfig,
}

struct SelfUpdateCommandContext<'a> {
    runtime: &'a Arc<ModelRuntime>,
    session: &'a ModelSession,
    workspace_root: &'a Path,
    active_task: &'a mut Option<TuiSelfUpdateTask>,
    next_task_id: &'a mut u64,
    config: &'a config::SelfUpdateFileConfig,
}

#[derive(Clone, Copy)]
struct TuiIdleWatchState {
    observed_idle_seconds: u64,
    runs_started_in_window: u32,
}

enum TuiIdleWatchStep {
    Report(IdleSelfUpdateTickReport),
    Run(SelfUpdateOrchestratorReport),
}

struct TuiIdleWatchTaskInput {
    task_id: u64,
    tx: mpsc::Sender<TuiEvent>,
    runtime: Arc<ModelRuntime>,
    workspace_root: PathBuf,
    history_text: String,
    interval_seconds: u64,
    self_update_config: config::SelfUpdateFileConfig,
    cancel_rx: watch::Receiver<bool>,
}

#[tokio::main]
async fn main() -> Result<()> {
    let args = parse_args()?;

    if !args.prompt.is_empty() {
        return run_single_turn(args).await;
    }

    let mut terminal = init_terminal()?;
    install_panic_hook();
    let result = run_tui(&mut terminal, args).await;
    restore_terminal(&mut terminal)?;
    result
}

struct Args {
    workspace: Option<PathBuf>,
    prompt: String,
    max_model_iterations: Option<usize>,
}

fn parse_args() -> Result<Args> {
    let mut workspace = None;
    let mut prompt_parts = Vec::new();
    let mut max_model_iterations = None;
    let mut args = env::args().skip(1);

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--workspace" => {
                workspace = Some(PathBuf::from(
                    args.next().context("--workspace requires a value")?,
                ));
            }
            "--max-model-iterations" => {
                let val = args
                    .next()
                    .context("--max-model-iterations requires a value")?;
                max_model_iterations = Some(
                    val.parse::<usize>()
                        .context("--max-model-iterations must be a positive integer")?,
                );
            }
            _ => prompt_parts.push(arg),
        }
    }

    Ok(Args {
        workspace,
        prompt: prompt_parts.join(" "),
        max_model_iterations,
    })
}

async fn run_single_turn(args: Args) -> Result<()> {
    let workspace_root = resolve_workspace_root(args.workspace)?;
    let runtime = config::build_runtime(workspace_root, args.max_model_iterations)?;
    let session_id = SessionId("tui-single".to_owned());
    let mut stream = runtime.run_turn(
        session_id,
        UserInput {
            prompt: args.prompt,
        },
    )?;

    while let Some(event) = stream.next().await {
        match event {
            sapience_protocol::TurnEvent::MessageDelta { delta, .. } => {
                print!("{delta}");
                io::stdout().flush().ok();
            }
            sapience_protocol::TurnEvent::TurnCompleted { output, .. } => {
                if !output.is_empty() {
                    println!();
                }
            }
            sapience_protocol::TurnEvent::TurnFailed { message, .. } => {
                eprintln!("error: {message}");
                std::process::exit(1);
            }
            _ => {}
        }
    }
    Ok(())
}

async fn run_tui(terminal: &mut Tui, args: Args) -> Result<()> {
    let workspace_root = resolve_workspace_root(args.workspace)?;
    let mut self_update_config = config::AppConfig::load()?.self_update;
    let runtime = Arc::new(config::build_runtime(
        workspace_root.clone(),
        args.max_model_iterations,
    )?);
    let session = runtime.start_session(SessionId("tui-session".to_owned()));

    let (event_tx, mut event_rx) = mpsc::channel::<TuiEvent>(64);
    let app_tx = event_tx.clone();

    // Keep blocking terminal input off the async runtime workers.
    let input_tx = event_tx.clone();
    tokio::task::spawn_blocking(move || {
        loop {
            if matches!(crossterm::event::poll(Duration::from_millis(100)), Ok(true))
                && let Ok(ev) = crossterm::event::read()
                && input_tx.blocking_send(TuiEvent::Input(ev)).is_err()
            {
                break;
            }
            if input_tx.blocking_send(TuiEvent::Tick).is_err() {
                break;
            }
        }
    });

    let mut app = App::new(app_tx);
    let mut active_forwarder: Option<TurnForwarder> = None;
    let mut next_forwarder_id = 1u64;
    let mut active_self_update_task: Option<TuiSelfUpdateTask> = None;
    let mut next_self_update_task_id = 1u64;

    maybe_start_tui_auto_idle_watch(
        &mut app,
        &runtime,
        &workspace_root,
        &mut active_self_update_task,
        &mut next_self_update_task_id,
        &self_update_config,
    );

    terminal.draw(|frame| render::draw(frame, &app))?;

    while let Some(tui_event) = event_rx.recv().await {
        let runtime_context = TuiRuntimeContext {
            runtime: &runtime,
            session: &session,
            workspace_root: &workspace_root,
        };
        let mut task_context = TuiTaskContext {
            active_forwarder: &mut active_forwarder,
            next_forwarder_id: &mut next_forwarder_id,
            active_self_update_task: &mut active_self_update_task,
            next_self_update_task_id: &mut next_self_update_task_id,
            self_update_config: &mut self_update_config,
        };
        if handle_tui_event(&mut app, tui_event, runtime_context, &mut task_context)? {
            return Ok(());
        }

        while let Ok(tui_event) = event_rx.try_recv() {
            let runtime_context = TuiRuntimeContext {
                runtime: &runtime,
                session: &session,
                workspace_root: &workspace_root,
            };
            let mut task_context = TuiTaskContext {
                active_forwarder: &mut active_forwarder,
                next_forwarder_id: &mut next_forwarder_id,
                active_self_update_task: &mut active_self_update_task,
                next_self_update_task_id: &mut next_self_update_task_id,
                self_update_config: &mut self_update_config,
            };
            if handle_tui_event(&mut app, tui_event, runtime_context, &mut task_context)? {
                return Ok(());
            }
        }

        terminal.draw(|frame| render::draw(frame, &app))?;

        if app.should_quit {
            return Ok(());
        }
    }

    Ok(())
}

fn handle_tui_event(
    app: &mut App,
    tui_event: TuiEvent,
    runtime_context: TuiRuntimeContext<'_>,
    task_context: &mut TuiTaskContext<'_>,
) -> Result<bool> {
    match tui_event {
        TuiEvent::Input(ev) => {
            if handle_input(app, &ev, runtime_context, task_context)? {
                return Ok(true);
            }
        }
        TuiEvent::TurnEvent {
            forwarder_id,
            event,
        } => {
            if task_context
                .active_forwarder
                .as_ref()
                .is_some_and(|forwarder| forwarder.id() == forwarder_id)
            {
                app.handle_turn_event(event);
            }
        }
        TuiEvent::Tick => {
            app.tick();
        }
        TuiEvent::TurnStreamClosed { forwarder_id } => {
            if task_context
                .active_forwarder
                .as_ref()
                .is_some_and(|forwarder| forwarder.id() == forwarder_id)
            {
                *task_context.active_forwarder = None;
                if matches!(app.state, AppState::Busy) {
                    app.state = AppState::Idle;
                }
                maybe_start_tui_auto_idle_watch(
                    app,
                    runtime_context.runtime,
                    runtime_context.workspace_root,
                    task_context.active_self_update_task,
                    task_context.next_self_update_task_id,
                    task_context.self_update_config,
                );
            }
        }
        TuiEvent::SelfUpdateTaskFinished { task_id, outcome } => {
            if let Some(task) = task_context
                .active_self_update_task
                .as_ref()
                .filter(|task| task.id == task_id)
            {
                let cancel_requested = task.cancel_requested;
                *task_context.active_self_update_task = None;
                if cancel_requested {
                    app.mark_self_update_cancelled();
                } else {
                    match *outcome {
                        Ok(SelfUpdateTaskOutcome::Verification { proposal, report }) => {
                            app.set_self_update_verification_report(*proposal, *report);
                        }
                        Ok(SelfUpdateTaskOutcome::Run(report)) => {
                            app.set_self_update_run_report(*report);
                        }
                        Ok(SelfUpdateTaskOutcome::IdleWatchStopped) => {
                            app.mark_self_update_cancelled();
                        }
                        Err(message) => {
                            app.set_self_update_failed(message);
                        }
                    }
                }
                if !cancel_requested {
                    maybe_start_tui_auto_idle_watch(
                        app,
                        runtime_context.runtime,
                        runtime_context.workspace_root,
                        task_context.active_self_update_task,
                        task_context.next_self_update_task_id,
                        task_context.self_update_config,
                    );
                }
            }
        }
        TuiEvent::SelfUpdateIdleTick {
            task_id,
            tick,
            report,
        } => {
            if task_context
                .active_self_update_task
                .as_ref()
                .is_some_and(|task| task.id == task_id)
            {
                app.set_self_update_idle_report(tick, *report);
            }
        }
    }

    Ok(false)
}

/// Returns `true` if the app should exit.
fn handle_input(
    app: &mut App,
    event: &Event,
    runtime_context: TuiRuntimeContext<'_>,
    task_context: &mut TuiTaskContext<'_>,
) -> Result<bool> {
    let Event::Key(key) = event else {
        handle_mouse_input(app, event);
        return Ok(false);
    };

    match key.code {
        KeyCode::Char('d') if key.modifiers.contains(KeyModifiers::CONTROL) => {
            if app.input_buffer.is_empty() {
                app.should_quit = true;
                return Ok(true);
            }
        }
        KeyCode::Char('c') if key.modifiers.contains(KeyModifiers::CONTROL) => {
            if matches!(app.state, AppState::Busy) {
                cancel_active_turn(app, task_context.active_forwarder);
            } else if app.input_buffer.is_empty() {
                app.should_quit = true;
                return Ok(true);
            }
        }
        KeyCode::Esc if matches!(app.state, AppState::Busy) => {
            cancel_active_turn(app, task_context.active_forwarder);
        }
        KeyCode::Char('a') if key.modifiers.contains(KeyModifiers::CONTROL) => {
            app.move_input_cursor_home();
        }
        KeyCode::Char('e') if key.modifiers.contains(KeyModifiers::CONTROL) => {
            app.move_input_cursor_end();
        }
        KeyCode::Char('u') if key.modifiers.contains(KeyModifiers::CONTROL) => {
            app.clear_input_before_cursor();
        }
        KeyCode::Char('k') if key.modifiers.contains(KeyModifiers::CONTROL) => {
            app.clear_input_after_cursor();
        }
        KeyCode::Enter if key.modifiers.contains(KeyModifiers::ALT) => {
            app.insert_input_newline();
        }
        KeyCode::Enter => {
            if matches!(app.state, AppState::Idle)
                && task_context.active_forwarder.is_none()
                && !app.input_buffer.is_empty()
            {
                stop_tui_idle_watch(task_context.active_self_update_task);
                if handle_tui_command(
                    app,
                    runtime_context.runtime,
                    runtime_context.session,
                    runtime_context.workspace_root,
                    task_context.active_self_update_task,
                    task_context.next_self_update_task_id,
                    task_context.self_update_config,
                )? {
                    return Ok(true);
                }
                if !app.input_buffer.is_empty() {
                    submit_prompt(
                        app,
                        runtime_context.session,
                        task_context.active_forwarder,
                        task_context.next_forwarder_id,
                    )?;
                }
            }
        }
        KeyCode::Char(c) if !key.modifiers.contains(KeyModifiers::CONTROL) => {
            app.insert_input_char(c);
        }
        KeyCode::Backspace => {
            app.backspace_input_char();
        }
        KeyCode::Delete => {
            app.delete_input_char();
        }
        KeyCode::Left => {
            app.move_input_cursor_left();
        }
        KeyCode::Right => {
            app.move_input_cursor_right();
        }
        KeyCode::Up => {
            app.recall_previous_input();
        }
        KeyCode::Down => {
            app.recall_next_input();
        }
        KeyCode::Home => {
            app.move_input_cursor_home();
        }
        KeyCode::End => {
            app.move_input_cursor_end();
        }
        KeyCode::PageUp => {
            app.scroll_chat_up(10);
        }
        KeyCode::PageDown => {
            app.scroll_chat_down(10);
        }
        _ => {}
    }

    Ok(false)
}

const fn handle_mouse_input(app: &mut App, event: &Event) {
    if let Event::Mouse(mouse) = event {
        match mouse.kind {
            MouseEventKind::ScrollUp => app.scroll_chat_up(3),
            MouseEventKind::ScrollDown => app.scroll_chat_down(3),
            _ => {}
        }
    }
}

fn handle_tui_command(
    app: &mut App,
    runtime: &Arc<ModelRuntime>,
    session: &ModelSession,
    workspace_root: &Path,
    active_self_update_task: &mut Option<TuiSelfUpdateTask>,
    next_self_update_task_id: &mut u64,
    self_update_config: &mut config::SelfUpdateFileConfig,
) -> Result<bool> {
    match parse_tui_command(&app.input_buffer) {
        Some(TuiCommand::Clear) => {
            clear_command_input(app);
            session.clear()?;
            app.clear_session_view();
            Ok(false)
        }
        Some(TuiCommand::Goals) => {
            clear_command_input(app);
            app.show_goals();
            Ok(false)
        }
        Some(TuiCommand::Help) => {
            clear_command_input(app);
            app.show_help();
            Ok(false)
        }
        Some(TuiCommand::Quit) => {
            clear_command_input(app);
            app.should_quit = true;
            Ok(true)
        }
        Some(TuiCommand::SelfUpdate(command)) => {
            let context = SelfUpdateCommandContext {
                runtime,
                session,
                workspace_root,
                active_task: active_self_update_task,
                next_task_id: next_self_update_task_id,
                config: self_update_config,
            };
            handle_self_update_command(app, command, context)
        }
        Some(TuiCommand::SelfUpdateSettings(command)) => {
            clear_command_input(app);
            handle_self_update_settings_command(app, command, self_update_config);
            Ok(false)
        }
        None => Ok(false),
    }
}

fn clear_command_input(app: &mut App) {
    app.input_buffer.clear();
    app.move_input_cursor_home();
}

fn handle_self_update_command(
    app: &mut App,
    command: SelfUpdateCommand,
    context: SelfUpdateCommandContext<'_>,
) -> Result<bool> {
    let request_log_path = context.runtime.request_log_path();
    clear_command_input(app);
    match command {
        SelfUpdateCommand::Plan => {
            plan_tui_self_update(
                app,
                context.session,
                context.workspace_root,
                request_log_path,
            )?;
        }
        SelfUpdateCommand::Run => start_tui_self_update_run(
            app,
            context.runtime,
            context.session,
            context.workspace_root,
            context.active_task,
            context.next_task_id,
            context.config,
        )?,
        SelfUpdateCommand::Verify => start_tui_self_update_verify(
            app,
            context.session,
            context.workspace_root,
            context.active_task,
            context.next_task_id,
            context.config,
            request_log_path,
        )?,
        SelfUpdateCommand::Status => app.show_self_update_status(),
        SelfUpdateCommand::Cancel | SelfUpdateCommand::IdleStop => {
            cancel_self_update_task(app, context.active_task);
        }
        SelfUpdateCommand::IdleCheck => {
            run_tui_self_update_idle_check(
                app,
                context.workspace_root,
                context.config,
                request_log_path,
            )?;
        }
        SelfUpdateCommand::IdleWatch => start_tui_self_update_idle_watch(
            app,
            context.runtime,
            context.workspace_root,
            context.active_task,
            context.next_task_id,
            context.config,
            request_log_path,
        ),
        SelfUpdateCommand::Changelog => {
            show_tui_self_update_changelog(app, context.workspace_root, context.config);
        }
        SelfUpdateCommand::Attempts => {
            show_tui_self_update_attempts(app, context.workspace_root, context.config);
        }
        SelfUpdateCommand::SweBench => show_tui_external_swe_bench(app, context.config),
    }
    Ok(false)
}

fn parse_tui_command(input: &str) -> Option<TuiCommand> {
    let trimmed = input.trim();
    match trimmed {
        "/clear" => Some(TuiCommand::Clear),
        "/goals" => Some(TuiCommand::Goals),
        "/help" => Some(TuiCommand::Help),
        "/quit" => Some(TuiCommand::Quit),
        _ if trimmed.starts_with("/settings self-update") => {
            parse_self_update_settings_command(trimmed).map(TuiCommand::SelfUpdateSettings)
        }
        _ => parse_self_update_command(trimmed).map(TuiCommand::SelfUpdate),
    }
}

fn parse_self_update_settings_command(input: &str) -> Option<SelfUpdateSettingsCommand> {
    let rest = input.strip_prefix("/settings self-update")?.trim();
    if rest.is_empty() {
        return Some(SelfUpdateSettingsCommand::Show);
    }
    let (name, value) = split_first_setting(rest)?;
    match name {
        "swe-smoke" => parse_on_off(value).map(SelfUpdateSettingsCommand::SetRunSweSmoke),
        "rollback" => parse_on_off(value).map(SelfUpdateSettingsCommand::SetRollbackOnReject),
        "commit" => parse_on_off(value).map(SelfUpdateSettingsCommand::SetCommitOnAccept),
        "auto-idle" => parse_on_off(value).map(SelfUpdateSettingsCommand::SetAutoIdleWatch),
        "clean-worktree" => {
            parse_on_off(value).map(SelfUpdateSettingsCommand::SetRequireCleanWorktree)
        }
        "candidate-mode" => match value {
            "model" => Some(SelfUpdateSettingsCommand::SetCandidateMode(
                config::SelfUpdateCandidateMode::Model,
            )),
            "commands" => Some(SelfUpdateSettingsCommand::SetCandidateMode(
                config::SelfUpdateCandidateMode::Commands,
            )),
            _ => None,
        },
        "candidate-command" => parse_candidate_command_setting(value),
        "max-attempts" => value
            .parse::<usize>()
            .ok()
            .map(SelfUpdateSettingsCommand::SetMaxCandidateAttempts),
        "idle-interval" => value
            .parse::<u64>()
            .ok()
            .map(SelfUpdateSettingsCommand::SetIdleWatchIntervalSeconds),
        "idle-min-seconds" => value
            .parse::<u64>()
            .ok()
            .map(SelfUpdateSettingsCommand::SetIdleMinSeconds),
        "idle-max-runs" => value
            .parse::<u32>()
            .ok()
            .map(SelfUpdateSettingsCommand::SetIdleMaxRunsPerWindow),
        "changelog-path" => {
            parse_path_setting(value).map(SelfUpdateSettingsCommand::SetChangelogPath)
        }
        "attempt-ledger-path" => {
            parse_path_setting(value).map(SelfUpdateSettingsCommand::SetAttemptLedgerPath)
        }
        "external-swe-bench" => parse_external_swe_bench_setting(value),
        _ => None,
    }
}

fn split_first_setting(input: &str) -> Option<(&str, &str)> {
    let input = input.trim();
    if input.is_empty() {
        return None;
    }
    match input.split_once(char::is_whitespace) {
        Some((name, value)) => Some((name, value.trim())),
        None => Some((input, "")),
    }
}

fn parse_candidate_command_setting(input: &str) -> Option<SelfUpdateSettingsCommand> {
    let (action, value) = split_first_setting(input)?;
    match action {
        "add" => non_empty_setting_value(value)
            .map(str::to_owned)
            .map(SelfUpdateSettingsCommand::AddCandidateCommand),
        "remove" => value
            .parse::<usize>()
            .ok()
            .map(SelfUpdateSettingsCommand::RemoveCandidateCommand),
        "clear" if value.is_empty() => Some(SelfUpdateSettingsCommand::ClearCandidateCommands),
        _ => None,
    }
}

fn parse_external_swe_bench_setting(input: &str) -> Option<SelfUpdateSettingsCommand> {
    let (field, value) = split_first_setting(input)?;
    match field {
        "name" => non_empty_setting_value(value)
            .map(str::to_owned)
            .map(SelfUpdateSettingsCommand::SetExternalSweBenchName),
        "baseline-command" => non_empty_setting_value(value)
            .map(str::to_owned)
            .map(SelfUpdateSettingsCommand::SetExternalSweBenchBaselineCommand),
        "candidate-command" => non_empty_setting_value(value)
            .map(str::to_owned)
            .map(SelfUpdateSettingsCommand::SetExternalSweBenchCandidateCommand),
        "artifact-dir" => {
            parse_path_setting(value).map(SelfUpdateSettingsCommand::SetExternalSweBenchArtifactDir)
        }
        "baseline-report" => parse_optional_path_setting(value).map(|setting| {
            SelfUpdateSettingsCommand::SetExternalSweBenchBaselineReport(setting.into_option())
        }),
        "candidate-report" => parse_optional_path_setting(value).map(|setting| {
            SelfUpdateSettingsCommand::SetExternalSweBenchCandidateReport(setting.into_option())
        }),
        "clear" if value.is_empty() => Some(SelfUpdateSettingsCommand::ClearExternalSweBench),
        _ => None,
    }
}

fn non_empty_setting_value(value: &str) -> Option<&str> {
    let value = value.trim();
    (!value.is_empty()).then_some(value)
}

fn parse_path_setting(value: &str) -> Option<PathBuf> {
    non_empty_setting_value(value).map(PathBuf::from)
}

fn parse_optional_path_setting(value: &str) -> Option<OptionalPathSetting> {
    let value = non_empty_setting_value(value)?;
    if matches!(value, "off" | "none" | "clear") {
        Some(OptionalPathSetting::Clear)
    } else {
        Some(OptionalPathSetting::Set(PathBuf::from(value)))
    }
}

impl OptionalPathSetting {
    fn into_option(self) -> Option<PathBuf> {
        match self {
            Self::Clear => None,
            Self::Set(path) => Some(path),
        }
    }
}

const fn parse_on_off(value: &str) -> Option<bool> {
    match value.as_bytes() {
        b"on" | b"true" => Some(true),
        b"off" | b"false" => Some(false),
        _ => None,
    }
}

fn parse_self_update_command(input: &str) -> Option<SelfUpdateCommand> {
    match input {
        "/self-update" | "/self-update plan" => Some(SelfUpdateCommand::Plan),
        "/self-update run" => Some(SelfUpdateCommand::Run),
        "/self-update verify" => Some(SelfUpdateCommand::Verify),
        "/self-update status" => Some(SelfUpdateCommand::Status),
        "/self-update cancel" => Some(SelfUpdateCommand::Cancel),
        "/self-update idle-check" => Some(SelfUpdateCommand::IdleCheck),
        "/self-update idle-watch" => Some(SelfUpdateCommand::IdleWatch),
        "/self-update idle-stop" => Some(SelfUpdateCommand::IdleStop),
        "/self-update changelog" => Some(SelfUpdateCommand::Changelog),
        "/self-update attempts" => Some(SelfUpdateCommand::Attempts),
        "/self-update swe-bench" => Some(SelfUpdateCommand::SweBench),
        _ => None,
    }
}

fn plan_tui_self_update(
    app: &mut App,
    session: &ModelSession,
    workspace_root: &Path,
    request_log_path: Option<PathBuf>,
) -> Result<Option<UpdateProposal>> {
    let history_text = tui_self_update_history(app, request_log_path);
    if history_text.trim().is_empty() {
        app.show_notice("No conversation history yet. Send a prompt, then run /self-update plan.");
        return Ok(None);
    }

    let scheduler =
        IdleSelfUpdateScheduler::for_workspace(workspace_root, IdleSelfUpdatePolicy::default())?;
    let report = scheduler.tick(IdleSelfUpdateTick {
        idle_seconds: 0,
        runs_started_in_window: 0,
        source: IdleSelfUpdateSource::History(history_text),
        mode: IdleSelfUpdateMode::ProposalOnly,
    })?;

    match report.status {
        IdleSelfUpdateTickStatus::Proposed => {
            let Some(proposal) = report.proposal else {
                app.show_notice("Self-update proposed no implementation details.");
                return Ok(None);
            };
            session.set_self_update_prompt(Some(proposal.implementation_prompt.clone()))?;
            if let Some(goal_plan) = report.goal_plan {
                session.set_goal_plan(Some(goal_plan))?;
            }
            app.set_self_update_proposal(proposal.clone());
            Ok(Some(proposal))
        }
        IdleSelfUpdateTickStatus::Skipped | IdleSelfUpdateTickStatus::Ran => {
            app.show_notice(report.summary);
            Ok(None)
        }
    }
}

fn start_tui_self_update_run(
    app: &mut App,
    runtime: &Arc<ModelRuntime>,
    session: &ModelSession,
    workspace_root: &Path,
    active_self_update_task: &mut Option<TuiSelfUpdateTask>,
    next_self_update_task_id: &mut u64,
    self_update_config: &config::SelfUpdateFileConfig,
) -> Result<()> {
    if active_self_update_task.is_some() {
        app.show_notice("A self-update task is already running. Use /self-update status or /self-update cancel.");
        return Ok(());
    }
    let Some(proposal) = active_or_new_tui_self_update_proposal(
        app,
        session,
        workspace_root,
        runtime.request_log_path(),
    )?
    else {
        return Ok(());
    };

    let task_id = *next_self_update_task_id;
    *next_self_update_task_id = next_self_update_task_id.saturating_add(1);
    let (cancel_tx, cancel_rx) = watch::channel(false);
    let tx = app.event_tx.clone();
    let runtime = Arc::clone(runtime);
    let workspace_root = workspace_root.to_path_buf();
    let self_update_config = self_update_config.clone();
    app.mark_self_update_running(task_id);
    let join_handle = tokio::spawn(async move {
        let outcome = run_tui_self_update_for_proposal(
            runtime,
            workspace_root,
            proposal,
            cancel_rx,
            self_update_config,
        )
        .await
        .map(|report| SelfUpdateTaskOutcome::Run(Box::new(report)))
        .map_err(|error| format!("{error:#}"));
        let _ = tx
            .send(TuiEvent::SelfUpdateTaskFinished {
                task_id,
                outcome: Box::new(outcome),
            })
            .await;
    });
    *active_self_update_task = Some(TuiSelfUpdateTask {
        id: task_id,
        cancel_tx,
        join_handle,
        abort_on_cancel: false,
        cancel_requested: false,
        kind: SelfUpdateTaskKind::Run,
    });
    Ok(())
}

fn start_tui_self_update_verify(
    app: &mut App,
    session: &ModelSession,
    workspace_root: &Path,
    active_self_update_task: &mut Option<TuiSelfUpdateTask>,
    next_self_update_task_id: &mut u64,
    self_update_config: &config::SelfUpdateFileConfig,
    request_log_path: Option<PathBuf>,
) -> Result<()> {
    if active_self_update_task.is_some() {
        app.show_notice("A self-update task is already running. Use /self-update status or /self-update cancel.");
        return Ok(());
    }
    let Some(proposal) =
        active_or_new_tui_self_update_proposal(app, session, workspace_root, request_log_path)?
    else {
        return Ok(());
    };

    let task_id = *next_self_update_task_id;
    *next_self_update_task_id = next_self_update_task_id.saturating_add(1);
    let (cancel_tx, _cancel_rx) = watch::channel(false);
    let tx = app.event_tx.clone();
    let workspace_root = workspace_root.to_path_buf();
    let self_update_config = self_update_config.clone();
    app.mark_self_update_verifying(task_id);
    let join_handle = tokio::spawn(async move {
        let outcome = tokio::task::spawn_blocking(move || {
            let proposal = proposal_with_external_swe_bench(proposal, &self_update_config);
            let report = SelfUpdateExecutor::for_workspace(workspace_root)?.execute_verification(
                &proposal,
                SelfUpdateExecutionOptions {
                    run_swe_smoke: self_update_config.run_swe_smoke,
                    ..SelfUpdateExecutionOptions::default()
                },
            )?;
            Ok::<_, anyhow::Error>(SelfUpdateTaskOutcome::Verification {
                proposal: Box::new(proposal),
                report: Box::new(report),
            })
        })
        .await
        .map_err(|error| format!("self-update verification task failed: {error}"))
        .and_then(|result| result.map_err(|error| format!("{error:#}")));
        let _ = tx
            .send(TuiEvent::SelfUpdateTaskFinished {
                task_id,
                outcome: Box::new(outcome),
            })
            .await;
    });
    *active_self_update_task = Some(TuiSelfUpdateTask {
        id: task_id,
        cancel_tx,
        join_handle,
        abort_on_cancel: true,
        cancel_requested: false,
        kind: SelfUpdateTaskKind::Verify,
    });
    Ok(())
}

fn run_tui_self_update_idle_check(
    app: &mut App,
    workspace_root: &Path,
    self_update_config: &config::SelfUpdateFileConfig,
    request_log_path: Option<PathBuf>,
) -> Result<()> {
    let history_text = tui_self_update_history(app, request_log_path);
    if history_text.trim().is_empty() {
        app.show_notice(
            "No conversation history yet. Send a prompt, then run /self-update idle-check.",
        );
        return Ok(());
    }
    let report = run_tui_idle_proposal_tick(
        workspace_root,
        history_text,
        self_update_policy_from_config(self_update_config),
        self_update_config.idle_min_seconds,
        0,
    )?;
    app.set_self_update_idle_report(1, report);
    Ok(())
}

fn start_tui_self_update_idle_watch(
    app: &mut App,
    runtime: &Arc<ModelRuntime>,
    workspace_root: &Path,
    active_self_update_task: &mut Option<TuiSelfUpdateTask>,
    next_self_update_task_id: &mut u64,
    self_update_config: &config::SelfUpdateFileConfig,
    request_log_path: Option<PathBuf>,
) {
    if active_self_update_task.is_some() {
        app.show_notice(
            "A self-update task is already running. Use /self-update status or /self-update idle-stop.",
        );
        return;
    }
    let history_text = tui_self_update_history(app, request_log_path);
    if history_text.trim().is_empty() {
        app.show_notice(
            "No conversation history yet. Send a prompt, then run /self-update idle-watch.",
        );
        return;
    }

    let task_id = *next_self_update_task_id;
    *next_self_update_task_id = next_self_update_task_id.saturating_add(1);
    let (cancel_tx, cancel_rx) = watch::channel(false);
    let tx = app.event_tx.clone();
    let runtime = Arc::clone(runtime);
    let workspace_root = workspace_root.to_path_buf();
    let interval_seconds = self_update_config.idle_watch_interval_seconds;
    let self_update_config = self_update_config.clone();
    app.mark_self_update_idle_watching(task_id);
    let join_handle = spawn_tui_idle_watch_task(TuiIdleWatchTaskInput {
        task_id,
        tx,
        runtime,
        workspace_root,
        history_text,
        interval_seconds,
        self_update_config,
        cancel_rx,
    });
    *active_self_update_task = Some(TuiSelfUpdateTask {
        id: task_id,
        cancel_tx,
        join_handle,
        abort_on_cancel: false,
        cancel_requested: false,
        kind: SelfUpdateTaskKind::IdleWatch,
    });
}

fn run_tui_idle_proposal_tick(
    workspace_root: &Path,
    history_text: String,
    policy: IdleSelfUpdatePolicy,
    idle_seconds: u64,
    runs_started_in_window: u32,
) -> Result<IdleSelfUpdateTickReport> {
    let scheduler = IdleSelfUpdateScheduler::for_workspace(workspace_root, policy)?;
    scheduler.tick(IdleSelfUpdateTick {
        idle_seconds,
        runs_started_in_window,
        source: IdleSelfUpdateSource::History(history_text),
        mode: IdleSelfUpdateMode::ProposalOnly,
    })
}

const fn self_update_policy_from_config(
    self_update_config: &config::SelfUpdateFileConfig,
) -> IdleSelfUpdatePolicy {
    IdleSelfUpdatePolicy {
        enabled: true,
        min_idle_seconds: self_update_config.idle_min_seconds,
        require_clean_worktree: self_update_config.require_clean_worktree,
        max_runs_per_window: self_update_config.idle_max_runs_per_window,
    }
}

const fn next_tui_idle_watch_tick(
    state: &mut TuiIdleWatchState,
    interval_seconds: u64,
) -> (u64, u32) {
    state.observed_idle_seconds = state.observed_idle_seconds.saturating_add(interval_seconds);
    (state.observed_idle_seconds, state.runs_started_in_window)
}

const fn record_tui_idle_watch_update_started(state: &mut TuiIdleWatchState) {
    state.runs_started_in_window = state.runs_started_in_window.saturating_add(1);
    state.observed_idle_seconds = 0;
}

fn stop_tui_idle_watch(active_self_update_task: &mut Option<TuiSelfUpdateTask>) {
    if active_self_update_task
        .as_ref()
        .is_some_and(|task| task.kind == SelfUpdateTaskKind::IdleWatch)
    {
        if let Some(task) = active_self_update_task.as_mut() {
            task.cancel();
        }
        *active_self_update_task = None;
    }
}

fn maybe_start_tui_auto_idle_watch(
    app: &mut App,
    runtime: &Arc<ModelRuntime>,
    workspace_root: &Path,
    active_self_update_task: &mut Option<TuiSelfUpdateTask>,
    next_self_update_task_id: &mut u64,
    self_update_config: &config::SelfUpdateFileConfig,
) {
    if !should_auto_start_tui_idle_watch(
        app,
        self_update_config,
        runtime.request_log_path(),
        active_self_update_task.is_some(),
    ) {
        return;
    }
    start_tui_self_update_idle_watch(
        app,
        runtime,
        workspace_root,
        active_self_update_task,
        next_self_update_task_id,
        self_update_config,
        runtime.request_log_path(),
    );
}

fn should_auto_start_tui_idle_watch(
    app: &App,
    self_update_config: &config::SelfUpdateFileConfig,
    request_log_path: Option<PathBuf>,
    has_active_self_update_task: bool,
) -> bool {
    self_update_config.auto_idle_watch
        && matches!(app.state, AppState::Idle)
        && !has_active_self_update_task
        && !tui_self_update_history(app, request_log_path)
            .trim()
            .is_empty()
}

async fn run_tui_idle_watch_step(
    runtime: Arc<ModelRuntime>,
    workspace_root: &Path,
    history_text: String,
    idle_seconds: u64,
    runs_started_in_window: u32,
    self_update_config: config::SelfUpdateFileConfig,
    cancel_rx: watch::Receiver<bool>,
) -> Result<TuiIdleWatchStep> {
    let policy = self_update_policy_from_config(&self_update_config);
    let report = run_tui_idle_proposal_tick(
        workspace_root,
        history_text.clone(),
        policy,
        idle_seconds,
        runs_started_in_window,
    )?;
    if report.status != IdleSelfUpdateTickStatus::Proposed {
        return Ok(TuiIdleWatchStep::Report(report));
    }

    if self_update_config.candidate_mode == config::SelfUpdateCandidateMode::Commands {
        let workspace_root = workspace_root.to_path_buf();
        let orchestrator_options = self_update_config.orchestrator_options();
        let run_report = tokio::task::spawn_blocking(move || {
            SelfUpdateOrchestrator::for_workspace(&workspace_root)?
                .evolve_from_history(&history_text, orchestrator_options)
        })
        .await
        .context("tui idle-watch candidate command task failed")??;
        return Ok(TuiIdleWatchStep::Run(run_report));
    }

    let proposal = report
        .proposal
        .context("idle-watch proposed without proposal details")?;
    let run_report = Box::pin(run_tui_self_update_for_proposal(
        runtime,
        workspace_root.to_path_buf(),
        proposal,
        cancel_rx,
        self_update_config,
    ))
    .await?;
    Ok(TuiIdleWatchStep::Run(run_report))
}

fn spawn_tui_idle_watch_task(input: TuiIdleWatchTaskInput) -> JoinHandle<()> {
    tokio::spawn(async move {
        let TuiIdleWatchTaskInput {
            task_id,
            tx,
            runtime,
            workspace_root,
            history_text,
            interval_seconds,
            self_update_config,
            mut cancel_rx,
        } = input;
        let mut tick = 0_u32;
        let mut watch_state = TuiIdleWatchState {
            observed_idle_seconds: 0,
            runs_started_in_window: 0,
        };
        loop {
            if *cancel_rx.borrow() {
                break;
            }
            tick = tick.saturating_add(1);
            let (idle_seconds, runs_started_in_window) =
                next_tui_idle_watch_tick(&mut watch_state, interval_seconds);
            let step = Box::pin(run_tui_idle_watch_step(
                Arc::clone(&runtime),
                &workspace_root,
                history_text.clone(),
                idle_seconds,
                runs_started_in_window,
                self_update_config.clone(),
                cancel_rx.clone(),
            ))
            .await;
            match step {
                Ok(TuiIdleWatchStep::Report(report)) => {
                    let status = report.status;
                    if tx
                        .send(TuiEvent::SelfUpdateIdleTick {
                            task_id,
                            tick,
                            report: Box::new(report),
                        })
                        .await
                        .is_err()
                    {
                        return;
                    }
                    if matches!(
                        status,
                        IdleSelfUpdateTickStatus::Proposed | IdleSelfUpdateTickStatus::Ran
                    ) {
                        record_tui_idle_watch_update_started(&mut watch_state);
                    }
                }
                Ok(TuiIdleWatchStep::Run(report)) => {
                    let _ = tx
                        .send(TuiEvent::SelfUpdateTaskFinished {
                            task_id,
                            outcome: Box::new(Ok(SelfUpdateTaskOutcome::Run(Box::new(report)))),
                        })
                        .await;
                    return;
                }
                Err(error) => {
                    let _ = tx
                        .send(TuiEvent::SelfUpdateTaskFinished {
                            task_id,
                            outcome: Box::new(Err(format!("{error:#}"))),
                        })
                        .await;
                    return;
                }
            }

            tokio::select! {
                changed = cancel_rx.changed() => {
                    if changed.is_err() || *cancel_rx.borrow() {
                        break;
                    }
                }
                () = tokio::time::sleep(Duration::from_secs(interval_seconds)) => {}
            }
        }
        let _ = tx
            .send(TuiEvent::SelfUpdateTaskFinished {
                task_id,
                outcome: Box::new(Ok(SelfUpdateTaskOutcome::IdleWatchStopped)),
            })
            .await;
    })
}

fn show_tui_self_update_settings(app: &mut App, self_update_config: &config::SelfUpdateFileConfig) {
    let options = self_update_config.orchestrator_options();
    let lines = [
        "Self-update settings".to_owned(),
        format!("candidate_mode: {:?}", self_update_config.candidate_mode),
        format!("auto_idle_watch: {}", self_update_config.auto_idle_watch),
        format!(
            "candidate_commands: {}",
            self_update_config.candidate_commands.len()
        ),
        format!("run_swe_smoke: {}", options.run_swe_smoke),
        format!("rollback_on_reject: {}", options.rollback_on_reject),
        format!("commit_on_accept: {}", options.commit_on_accept),
        format!("max_candidate_attempts: {}", options.max_candidate_attempts),
        format!(
            "changelog_path: {}",
            self_update_config.changelog_path.display()
        ),
        format!(
            "attempt_ledger_path: {}",
            self_update_config.attempt_ledger_path.display()
        ),
        format!(
            "idle_watch_interval_seconds: {}",
            self_update_config.idle_watch_interval_seconds
        ),
        format!("idle_min_seconds: {}", self_update_config.idle_min_seconds),
        format!(
            "idle_max_runs_per_window: {}",
            self_update_config.idle_max_runs_per_window
        ),
        format!(
            "require_clean_worktree: {}",
            self_update_config.require_clean_worktree
        ),
        format!(
            "external_swe_bench: {}",
            self_update_config
                .external_swe_bench
                .name
                .as_deref()
                .unwrap_or("off")
        ),
    ];
    app.show_notice(lines.join("\n"));
}

fn handle_self_update_settings_command(
    app: &mut App,
    command: SelfUpdateSettingsCommand,
    self_update_config: &mut config::SelfUpdateFileConfig,
) {
    if handle_tui_candidate_settings_command(app, &command, self_update_config)
        || handle_tui_idle_settings_command(app, &command, self_update_config)
        || handle_tui_external_swe_bench_settings_command(&command, self_update_config)
    {
        show_tui_self_update_settings(app, self_update_config);
        return;
    }

    match command {
        SelfUpdateSettingsCommand::Show => {}
        SelfUpdateSettingsCommand::SetRunSweSmoke(enabled) => {
            self_update_config.run_swe_smoke = enabled;
        }
        SelfUpdateSettingsCommand::SetRollbackOnReject(enabled) => {
            self_update_config.rollback_on_reject = enabled;
        }
        SelfUpdateSettingsCommand::SetCommitOnAccept(enabled) => {
            self_update_config.commit_on_accept = enabled;
        }
        SelfUpdateSettingsCommand::SetAutoIdleWatch(enabled) => {
            self_update_config.auto_idle_watch = enabled;
        }
        SelfUpdateSettingsCommand::SetMaxCandidateAttempts(attempts) => {
            if attempts == 0 {
                app.show_notice("max-attempts must be greater than 0.");
                return;
            }
            self_update_config.max_candidate_attempts = attempts;
        }
        SelfUpdateSettingsCommand::SetChangelogPath(path) => {
            if path.as_os_str().is_empty() {
                app.show_notice("changelog-path must not be empty.");
                return;
            }
            self_update_config.changelog_path = path;
        }
        SelfUpdateSettingsCommand::SetAttemptLedgerPath(path) => {
            if path.as_os_str().is_empty() {
                app.show_notice("attempt-ledger-path must not be empty.");
                return;
            }
            self_update_config.attempt_ledger_path = path;
        }
        SelfUpdateSettingsCommand::SetCandidateMode(_)
        | SelfUpdateSettingsCommand::AddCandidateCommand(_)
        | SelfUpdateSettingsCommand::RemoveCandidateCommand(_)
        | SelfUpdateSettingsCommand::ClearCandidateCommands
        | SelfUpdateSettingsCommand::SetIdleWatchIntervalSeconds(_)
        | SelfUpdateSettingsCommand::SetIdleMinSeconds(_)
        | SelfUpdateSettingsCommand::SetIdleMaxRunsPerWindow(_)
        | SelfUpdateSettingsCommand::SetRequireCleanWorktree(_)
        | SelfUpdateSettingsCommand::SetExternalSweBenchName(_)
        | SelfUpdateSettingsCommand::SetExternalSweBenchBaselineCommand(_)
        | SelfUpdateSettingsCommand::SetExternalSweBenchCandidateCommand(_)
        | SelfUpdateSettingsCommand::SetExternalSweBenchArtifactDir(_)
        | SelfUpdateSettingsCommand::SetExternalSweBenchBaselineReport(_)
        | SelfUpdateSettingsCommand::SetExternalSweBenchCandidateReport(_)
        | SelfUpdateSettingsCommand::ClearExternalSweBench => unreachable!(),
    }
    show_tui_self_update_settings(app, self_update_config);
}

fn handle_tui_candidate_settings_command(
    app: &mut App,
    command: &SelfUpdateSettingsCommand,
    self_update_config: &mut config::SelfUpdateFileConfig,
) -> bool {
    match command {
        SelfUpdateSettingsCommand::SetCandidateMode(mode) => {
            if *mode == config::SelfUpdateCandidateMode::Commands
                && self_update_config.candidate_commands.is_empty()
            {
                app.show_notice(
                    "Cannot switch candidate-mode to commands: self_update.candidate_commands is empty.",
                );
                return true;
            }
            self_update_config.candidate_mode = *mode;
            true
        }
        SelfUpdateSettingsCommand::AddCandidateCommand(command) => {
            self_update_config.candidate_commands.push(command.clone());
            true
        }
        SelfUpdateSettingsCommand::RemoveCandidateCommand(index) => {
            let Some(slot) = index.checked_sub(1) else {
                app.show_notice("candidate-command remove uses a 1-based index.");
                return true;
            };
            if slot >= self_update_config.candidate_commands.len() {
                app.show_notice("candidate-command index is out of range.");
                return true;
            }
            self_update_config.candidate_commands.remove(slot);
            if self_update_config.candidate_commands.is_empty()
                && self_update_config.candidate_mode == config::SelfUpdateCandidateMode::Commands
            {
                self_update_config.candidate_mode = config::SelfUpdateCandidateMode::Model;
            }
            true
        }
        SelfUpdateSettingsCommand::ClearCandidateCommands => {
            self_update_config.candidate_commands.clear();
            if self_update_config.candidate_mode == config::SelfUpdateCandidateMode::Commands {
                self_update_config.candidate_mode = config::SelfUpdateCandidateMode::Model;
            }
            true
        }
        _ => false,
    }
}

fn handle_tui_idle_settings_command(
    app: &mut App,
    command: &SelfUpdateSettingsCommand,
    self_update_config: &mut config::SelfUpdateFileConfig,
) -> bool {
    match command {
        SelfUpdateSettingsCommand::SetIdleWatchIntervalSeconds(seconds) => {
            if *seconds == 0 {
                app.show_notice("idle-interval must be greater than 0.");
                return true;
            }
            self_update_config.idle_watch_interval_seconds = *seconds;
            true
        }
        SelfUpdateSettingsCommand::SetIdleMinSeconds(seconds) => {
            if *seconds == 0 {
                app.show_notice("idle-min-seconds must be greater than 0.");
                return true;
            }
            self_update_config.idle_min_seconds = *seconds;
            true
        }
        SelfUpdateSettingsCommand::SetIdleMaxRunsPerWindow(runs) => {
            if *runs == 0 {
                app.show_notice("idle-max-runs must be greater than 0.");
                return true;
            }
            self_update_config.idle_max_runs_per_window = *runs;
            true
        }
        SelfUpdateSettingsCommand::SetRequireCleanWorktree(enabled) => {
            self_update_config.require_clean_worktree = *enabled;
            true
        }
        _ => false,
    }
}

fn handle_tui_external_swe_bench_settings_command(
    command: &SelfUpdateSettingsCommand,
    self_update_config: &mut config::SelfUpdateFileConfig,
) -> bool {
    match command {
        SelfUpdateSettingsCommand::SetExternalSweBenchName(name) => {
            self_update_config.external_swe_bench.name = Some(name.clone());
            true
        }
        SelfUpdateSettingsCommand::SetExternalSweBenchBaselineCommand(command) => {
            self_update_config.external_swe_bench.baseline_command = Some(command.clone());
            true
        }
        SelfUpdateSettingsCommand::SetExternalSweBenchCandidateCommand(command) => {
            self_update_config.external_swe_bench.candidate_command = Some(command.clone());
            true
        }
        SelfUpdateSettingsCommand::SetExternalSweBenchArtifactDir(path) => {
            self_update_config.external_swe_bench.artifact_dir = Some(path.clone());
            true
        }
        SelfUpdateSettingsCommand::SetExternalSweBenchBaselineReport(path) => {
            self_update_config
                .external_swe_bench
                .baseline_report_path
                .clone_from(path);
            true
        }
        SelfUpdateSettingsCommand::SetExternalSweBenchCandidateReport(path) => {
            self_update_config
                .external_swe_bench
                .candidate_report_path
                .clone_from(path);
            true
        }
        SelfUpdateSettingsCommand::ClearExternalSweBench => {
            self_update_config.external_swe_bench = config::ExternalSweBenchFileConfig::default();
            true
        }
        _ => false,
    }
}

fn show_tui_external_swe_bench(app: &mut App, self_update_config: &config::SelfUpdateFileConfig) {
    let external = &self_update_config.external_swe_bench;
    let Some(name) = external.name.as_deref() else {
        app.show_notice(
            "External SWE-bench is not configured. Set self_update.external_swe_bench in ~/.minicodex/config.toml.",
        );
        return;
    };
    let mut lines = vec![
        "External SWE-bench".to_owned(),
        format!("name: {name}"),
        format!(
            "baseline_command: {}",
            external.baseline_command.as_deref().unwrap_or("<missing>")
        ),
        format!(
            "candidate_command: {}",
            external.candidate_command.as_deref().unwrap_or("<missing>")
        ),
        format!(
            "artifact_dir: {}",
            external
                .artifact_dir
                .as_ref()
                .map_or_else(|| "<missing>".to_owned(), |path| path.display().to_string())
        ),
    ];
    if let (Some(baseline), Some(candidate)) = (
        &external.baseline_report_path,
        &external.candidate_report_path,
    ) {
        lines.push(format!("baseline_report_path: {}", baseline.display()));
        lines.push(format!("candidate_report_path: {}", candidate.display()));
    }
    app.show_notice(lines.join("\n"));
}

fn show_tui_self_update_changelog(
    app: &mut App,
    workspace_root: &Path,
    self_update_config: &config::SelfUpdateFileConfig,
) {
    let path = workspace_root.join(&self_update_config.changelog_path);
    match fs::read_to_string(&path) {
        Ok(content) => {
            let preview = compact_file_preview(&content, 40);
            if preview.is_empty() {
                app.show_notice(format!(
                    "Self-update changelog is empty: {}",
                    path.display()
                ));
            } else {
                app.show_notice(format!(
                    "Self-update changelog: {}\n{}",
                    path.display(),
                    preview
                ));
            }
        }
        Err(error) if error.kind() == io::ErrorKind::NotFound => {
            app.show_notice(format!("No self-update changelog yet: {}", path.display()));
        }
        Err(error) => {
            app.show_notice(format!(
                "Failed to read self-update changelog {}: {error}",
                path.display()
            ));
        }
    }
}

fn show_tui_self_update_attempts(
    app: &mut App,
    workspace_root: &Path,
    self_update_config: &config::SelfUpdateFileConfig,
) {
    let path = workspace_root.join(&self_update_config.attempt_ledger_path);
    match fs::read_to_string(&path) {
        Ok(content) => {
            let lines = content
                .lines()
                .map(str::trim)
                .filter(|line| !line.is_empty())
                .collect::<Vec<_>>();
            if lines.is_empty() {
                app.show_notice(format!(
                    "Self-update attempt ledger is empty: {}",
                    path.display()
                ));
            } else {
                let start = lines.len().saturating_sub(5);
                app.show_notice(format!(
                    "Self-update attempts: {}\n{}",
                    path.display(),
                    lines[start..].join("\n")
                ));
            }
        }
        Err(error) if error.kind() == io::ErrorKind::NotFound => {
            app.show_notice(format!(
                "No self-update attempt ledger yet: {}",
                path.display()
            ));
        }
        Err(error) => {
            app.show_notice(format!(
                "Failed to read self-update attempt ledger {}: {error}",
                path.display()
            ));
        }
    }
}

fn compact_file_preview(content: &str, max_lines: usize) -> String {
    content
        .lines()
        .map(str::trim_end)
        .filter(|line| !line.trim().is_empty())
        .take(max_lines)
        .collect::<Vec<_>>()
        .join("\n")
}

fn cancel_self_update_task(app: &mut App, active_self_update_task: &mut Option<TuiSelfUpdateTask>) {
    if let Some(task) = active_self_update_task.as_mut() {
        task.cancel();
        app.mark_self_update_cancelled();
        if task.abort_on_cancel {
            *active_self_update_task = None;
        }
    } else {
        app.show_notice("No active self-update task to cancel.");
    }
}

fn active_or_new_tui_self_update_proposal(
    app: &mut App,
    session: &ModelSession,
    workspace_root: &Path,
    request_log_path: Option<PathBuf>,
) -> Result<Option<UpdateProposal>> {
    if let Some(proposal) = app.self_update.proposal.clone() {
        session.set_goal_plan(Some(proposal.goal_plan.clone()))?;
        session.set_self_update_prompt(Some(proposal.implementation_prompt.clone()))?;
        return Ok(Some(proposal));
    }
    plan_tui_self_update(app, session, workspace_root, request_log_path)
}

async fn run_tui_self_update_for_proposal(
    _runtime: Arc<ModelRuntime>,
    workspace_root: PathBuf,
    proposal: UpdateProposal,
    cancel_rx: watch::Receiver<bool>,
    self_update_config: config::SelfUpdateFileConfig,
) -> Result<sapience_runtime::self_update::SelfUpdateOrchestratorReport> {
    if self_update_config.candidate_mode == config::SelfUpdateCandidateMode::Commands {
        return tokio::task::spawn_blocking(move || {
            let request = FeatureRequest::new(proposal.title);
            SelfUpdateOrchestrator::for_workspace(&workspace_root)?
                .evolve_from_request(request, self_update_config.orchestrator_options())
        })
        .await
        .context("configured self-update candidate command task failed")?;
    }

    let runner = SelfUpdateRunner::for_workspace(workspace_root.clone())?;
    let proposal = proposal_with_external_swe_bench(proposal, &self_update_config);
    let goal_plan = proposal.goal_plan.clone();
    let proposal_id = proposal.id.clone();
    let implementation_prompt = proposal.implementation_prompt.clone();
    runner
        .run_proposal_with_async_candidate_hook_attempts(
            proposal,
            self_update_config.orchestrator_options(),
            |attempt_workspace, attempt| {
                let prompt = if attempt == 1 {
                    implementation_prompt.clone()
                } else {
                    format!(
                        "{implementation_prompt}\n\nPrevious self-update attempt was rejected. Inspect the verification feedback and make the smallest corrected patch for attempt {attempt}."
                    )
                };
                let goal_plan = goal_plan.clone();
                let proposal_id = proposal_id.clone();
                let mut cancel_rx = cancel_rx.clone();
                async move {
                    let runtime = config::build_runtime(attempt_workspace, None)?;
                    let session =
                        runtime.start_session(SessionId(format!("tui-self-update-{proposal_id}")));
                    session.set_goal_plan(Some(goal_plan))?;
                    session.set_self_update_prompt(Some(prompt.clone()))?;
                    let outcome =
                        run_tui_session_turn_silent(&session, prompt, &mut cancel_rx).await?;
                    Ok(vec![candidate_turn_result(outcome)])
                }
            },
        )
        .await
}

fn proposal_with_external_swe_bench(
    mut proposal: UpdateProposal,
    self_update_config: &config::SelfUpdateFileConfig,
) -> UpdateProposal {
    if let Some(plan) = self_update_config.external_swe_bench.plan() {
        proposal.verification.external_swe_bench = Some(plan);
    }
    proposal
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum TuiTurnOutcome {
    Completed,
    Interrupted,
}

async fn run_tui_session_turn_silent(
    session: &ModelSession,
    prompt: String,
    cancel_rx: &mut watch::Receiver<bool>,
) -> Result<TuiTurnOutcome> {
    if *cancel_rx.borrow() {
        return Ok(TuiTurnOutcome::Interrupted);
    }
    let mut turn = session.run_turn_controlled(UserInput { prompt })?;
    let abort_handle = turn.abort_handle();
    let mut failure_message = None;
    loop {
        tokio::select! {
            event = turn.events_mut().next() => {
                let Some(event) = event else {
                    break;
                };
                if let sapience_protocol::TurnEvent::TurnFailed { message, .. } = event {
                    failure_message = Some(message);
                }
            }
            changed = cancel_rx.changed() => {
                if changed.is_ok() && *cancel_rx.borrow() {
                    abort_handle.abort();
                    return Ok(TuiTurnOutcome::Interrupted);
                }
            }
        }
    }
    if let Some(message) = failure_message {
        anyhow::bail!("turn failed: {message}");
    }
    Ok(TuiTurnOutcome::Completed)
}

fn candidate_turn_result(outcome: TuiTurnOutcome) -> CommandExecutionResult {
    let success = matches!(outcome, TuiTurnOutcome::Completed);
    CommandExecutionResult {
        label: "model self-update implementation turn".to_owned(),
        cmd: "sapience runtime turn".to_owned(),
        workdir: ".".to_owned(),
        success,
        exit_code: if success { Some(0) } else { Some(1) },
        timed_out: false,
        sandbox: SandboxExecutionMetadata {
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

fn tui_history_text(app: &App) -> String {
    let mut lines = Vec::new();
    for message in &app.messages {
        let content = compact_history_content(&message.content);
        if content.is_empty() {
            continue;
        }
        match &message.role {
            MessageRole::User => lines.push(format!("user: {content}")),
            MessageRole::Assistant => lines.push(format!("assistant: {content}")),
            MessageRole::ToolCall { name } => {
                lines.push(format!("tool requested {name}: {content}"));
            }
            MessageRole::ToolResult { name, success } => {
                lines.push(format!("tool result {name} success={success}: {content}"));
            }
        }
    }
    let streaming = compact_history_content(&app.current_streaming_text);
    if !streaming.is_empty() {
        lines.push(format!("assistant: {streaming}"));
    }
    lines.join("\n")
}

fn tui_self_update_history(app: &App, request_log_path: Option<PathBuf>) -> String {
    enrich_tui_history_with_request_log(request_log_path, tui_history_text(app))
}

fn compact_history_content(content: &str) -> String {
    content
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .take(6)
        .collect::<Vec<_>>()
        .join(" ")
}

fn enrich_tui_history_with_request_log(
    request_log_path: Option<PathBuf>,
    history_text: String,
) -> String {
    let Some(request_log_path) = request_log_path else {
        return history_text;
    };
    let Ok(request_log_text) = fs::read_to_string(&request_log_path) else {
        return history_text;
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
        return history_text;
    }

    let mut combined = history_text;
    if !combined.trim().is_empty() {
        combined.push('\n');
    }
    combined.push_str(&extracted_lines.join("\n"));
    combined
}

fn cancel_active_turn(app: &mut App, active_forwarder: &mut Option<TurnForwarder>) {
    if let Some(forwarder) = active_forwarder.take() {
        forwarder.abort();
    }
    app.interrupt_turn();
}

fn submit_prompt(
    app: &mut App,
    session: &sapience_runtime::RuntimeSession<Box<dyn sapience_model::ModelClient>>,
    active_forwarder: &mut Option<TurnForwarder>,
    next_forwarder_id: &mut u64,
) -> Result<()> {
    let prompt = std::mem::take(&mut app.input_buffer);
    app.record_input_history(&prompt);
    app.move_input_cursor_home();
    app.messages.push(ChatMessage {
        role: MessageRole::User,
        content: prompt.clone(),
        timestamp: std::time::Instant::now(),
        tool_call_id: None,
        tool_input: None,
        tool_result: None,
    });
    app.scroll_offset = 0;
    app.auto_scroll = true;

    let turn = session.run_turn_controlled(UserInput { prompt })?;
    let tx = app.event_tx.clone();
    let forwarder_id = *next_forwarder_id;
    *next_forwarder_id = next_forwarder_id.saturating_add(1);
    *active_forwarder = Some(spawn_turn_forwarder(forwarder_id, turn, tx));
    Ok(())
}

fn resolve_workspace_root(path: Option<PathBuf>) -> Result<PathBuf> {
    match path {
        Some(p) => Ok(std::fs::canonicalize(&p)
            .with_context(|| format!("workspace path does not exist: {}", p.display()))?),
        None => std::env::current_dir().context("failed to get current directory"),
    }
}

fn init_terminal() -> Result<Tui> {
    enable_raw_mode().context("failed to enable raw mode")?;
    let mut stdout = io::stdout();
    execute!(stdout, EnterAlternateScreen, EnableMouseCapture)
        .context("failed to enter alternate screen")?;
    let backend = CrosstermBackend::new(stdout);
    Terminal::new(backend).context("failed to create terminal")
}

fn restore_terminal(terminal: &mut Tui) -> Result<()> {
    disable_raw_mode().context("failed to disable raw mode")?;
    execute!(
        terminal.backend_mut(),
        DisableMouseCapture,
        LeaveAlternateScreen
    )
    .context("failed to leave alternate screen")?;
    terminal.show_cursor().context("failed to show cursor")?;
    Ok(())
}

fn install_panic_hook() {
    let original_hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |panic_info| {
        let _ = disable_raw_mode();
        let _ = execute!(io::stdout(), DisableMouseCapture, LeaveAlternateScreen);
        original_hook(panic_info);
    }));
}

#[cfg(test)]
mod tests {
    use std::fs;

    use super::{
        ChatMessage, MessageRole, SelfUpdateCommand, SelfUpdateSettingsCommand, TuiCommand,
        TuiIdleWatchState, compact_history_content, enrich_tui_history_with_request_log,
        next_tui_idle_watch_tick, parse_tui_command, record_tui_idle_watch_update_started,
        run_tui_idle_proposal_tick, self_update_policy_from_config,
        should_auto_start_tui_idle_watch, tui_history_text,
    };
    use sapience_runtime::self_update::IdleSelfUpdateTickStatus;
    use tempfile::tempdir;
    use tokio::sync::mpsc;

    use crate::{app::App, config};

    #[test]
    fn parse_tui_command_accepts_help_clear_and_quit() {
        assert_eq!(parse_tui_command("/help"), Some(TuiCommand::Help));
        assert_eq!(parse_tui_command("  /help  "), Some(TuiCommand::Help));
        assert_eq!(parse_tui_command("/clear"), Some(TuiCommand::Clear));
        assert_eq!(parse_tui_command("  /clear  "), Some(TuiCommand::Clear));
        assert_eq!(parse_tui_command("/goals"), Some(TuiCommand::Goals));
        assert_eq!(parse_tui_command("/quit"), Some(TuiCommand::Quit));
        assert_eq!(parse_tui_command("/help now"), None);
        assert_eq!(parse_tui_command("/clear now"), None);
        assert_eq!(parse_tui_command("explain /clear"), None);
    }

    #[test]
    fn parse_tui_command_accepts_self_update_commands() {
        assert_eq!(
            parse_tui_command("/self-update"),
            Some(TuiCommand::SelfUpdate(SelfUpdateCommand::Plan))
        );
        assert_eq!(
            parse_tui_command("/self-update plan"),
            Some(TuiCommand::SelfUpdate(SelfUpdateCommand::Plan))
        );
        assert_eq!(
            parse_tui_command("/self-update run"),
            Some(TuiCommand::SelfUpdate(SelfUpdateCommand::Run))
        );
        assert_eq!(
            parse_tui_command("/self-update verify"),
            Some(TuiCommand::SelfUpdate(SelfUpdateCommand::Verify))
        );
        assert_eq!(
            parse_tui_command("/self-update status"),
            Some(TuiCommand::SelfUpdate(SelfUpdateCommand::Status))
        );
        assert_eq!(
            parse_tui_command("/self-update cancel"),
            Some(TuiCommand::SelfUpdate(SelfUpdateCommand::Cancel))
        );
        assert_eq!(
            parse_tui_command("/self-update idle-check"),
            Some(TuiCommand::SelfUpdate(SelfUpdateCommand::IdleCheck))
        );
        assert_eq!(
            parse_tui_command("/self-update idle-watch"),
            Some(TuiCommand::SelfUpdate(SelfUpdateCommand::IdleWatch))
        );
        assert_eq!(
            parse_tui_command("/self-update idle-stop"),
            Some(TuiCommand::SelfUpdate(SelfUpdateCommand::IdleStop))
        );
        assert_eq!(
            parse_tui_command("/self-update changelog"),
            Some(TuiCommand::SelfUpdate(SelfUpdateCommand::Changelog))
        );
        assert_eq!(
            parse_tui_command("/self-update attempts"),
            Some(TuiCommand::SelfUpdate(SelfUpdateCommand::Attempts))
        );
        assert_eq!(
            parse_tui_command("/self-update swe-bench"),
            Some(TuiCommand::SelfUpdate(SelfUpdateCommand::SweBench))
        );
        assert_eq!(parse_tui_command("/self-update now"), None);
    }

    #[test]
    fn parse_tui_command_accepts_self_update_settings_commands() {
        assert_eq!(
            parse_tui_command("/settings self-update"),
            Some(TuiCommand::SelfUpdateSettings(
                SelfUpdateSettingsCommand::Show
            ))
        );
        assert_eq!(
            parse_tui_command("/settings self-update swe-smoke off"),
            Some(TuiCommand::SelfUpdateSettings(
                SelfUpdateSettingsCommand::SetRunSweSmoke(false)
            ))
        );
        assert_eq!(
            parse_tui_command("/settings self-update rollback on"),
            Some(TuiCommand::SelfUpdateSettings(
                SelfUpdateSettingsCommand::SetRollbackOnReject(true)
            ))
        );
        assert_eq!(
            parse_tui_command("/settings self-update commit on"),
            Some(TuiCommand::SelfUpdateSettings(
                SelfUpdateSettingsCommand::SetCommitOnAccept(true)
            ))
        );
        assert_eq!(
            parse_tui_command("/settings self-update auto-idle on"),
            Some(TuiCommand::SelfUpdateSettings(
                SelfUpdateSettingsCommand::SetAutoIdleWatch(true)
            ))
        );
        assert_eq!(
            parse_tui_command("/settings self-update candidate-mode commands"),
            Some(TuiCommand::SelfUpdateSettings(
                SelfUpdateSettingsCommand::SetCandidateMode(
                    crate::config::SelfUpdateCandidateMode::Commands
                )
            ))
        );
        assert_eq!(
            parse_tui_command("/settings self-update max-attempts 3"),
            Some(TuiCommand::SelfUpdateSettings(
                SelfUpdateSettingsCommand::SetMaxCandidateAttempts(3)
            ))
        );
        assert_eq!(
            parse_tui_command("/settings self-update idle-interval 10"),
            Some(TuiCommand::SelfUpdateSettings(
                SelfUpdateSettingsCommand::SetIdleWatchIntervalSeconds(10)
            ))
        );
        assert_eq!(
            parse_tui_command("/settings self-update idle-min-seconds 30"),
            Some(TuiCommand::SelfUpdateSettings(
                SelfUpdateSettingsCommand::SetIdleMinSeconds(30)
            ))
        );
        assert_eq!(
            parse_tui_command("/settings self-update idle-max-runs 2"),
            Some(TuiCommand::SelfUpdateSettings(
                SelfUpdateSettingsCommand::SetIdleMaxRunsPerWindow(2)
            ))
        );
        assert_eq!(
            parse_tui_command("/settings self-update clean-worktree on"),
            Some(TuiCommand::SelfUpdateSettings(
                SelfUpdateSettingsCommand::SetRequireCleanWorktree(true)
            ))
        );
    }

    #[test]
    fn parse_tui_command_accepts_candidate_command_settings() {
        assert_eq!(
            parse_tui_command("/settings self-update candidate-command add sh apply.sh"),
            Some(TuiCommand::SelfUpdateSettings(
                SelfUpdateSettingsCommand::AddCandidateCommand("sh apply.sh".to_owned())
            ))
        );
        assert_eq!(
            parse_tui_command("/settings self-update candidate-command remove 2"),
            Some(TuiCommand::SelfUpdateSettings(
                SelfUpdateSettingsCommand::RemoveCandidateCommand(2)
            ))
        );
        assert_eq!(
            parse_tui_command("/settings self-update candidate-command clear"),
            Some(TuiCommand::SelfUpdateSettings(
                SelfUpdateSettingsCommand::ClearCandidateCommands
            ))
        );
        assert_eq!(
            parse_tui_command("/settings self-update changelog-path logs/self-update.md"),
            Some(TuiCommand::SelfUpdateSettings(
                SelfUpdateSettingsCommand::SetChangelogPath("logs/self-update.md".into())
            ))
        );
        assert_eq!(
            parse_tui_command("/settings self-update attempt-ledger-path logs/attempts.jsonl"),
            Some(TuiCommand::SelfUpdateSettings(
                SelfUpdateSettingsCommand::SetAttemptLedgerPath("logs/attempts.jsonl".into())
            ))
        );
    }

    #[test]
    fn parse_tui_command_accepts_external_swe_bench_settings() {
        assert_eq!(
            parse_tui_command("/settings self-update external-swe-bench name local"),
            Some(TuiCommand::SelfUpdateSettings(
                SelfUpdateSettingsCommand::SetExternalSweBenchName("local".to_owned())
            ))
        );
        assert_eq!(
            parse_tui_command(
                "/settings self-update external-swe-bench baseline-command sh base.sh"
            ),
            Some(TuiCommand::SelfUpdateSettings(
                SelfUpdateSettingsCommand::SetExternalSweBenchBaselineCommand(
                    "sh base.sh".to_owned()
                )
            ))
        );
        assert_eq!(
            parse_tui_command(
                "/settings self-update external-swe-bench candidate-command sh cand.sh"
            ),
            Some(TuiCommand::SelfUpdateSettings(
                SelfUpdateSettingsCommand::SetExternalSweBenchCandidateCommand(
                    "sh cand.sh".to_owned()
                )
            ))
        );
        assert_eq!(
            parse_tui_command("/settings self-update external-swe-bench artifact-dir reports"),
            Some(TuiCommand::SelfUpdateSettings(
                SelfUpdateSettingsCommand::SetExternalSweBenchArtifactDir("reports".into())
            ))
        );
        assert_eq!(
            parse_tui_command("/settings self-update external-swe-bench baseline-report off"),
            Some(TuiCommand::SelfUpdateSettings(
                SelfUpdateSettingsCommand::SetExternalSweBenchBaselineReport(None)
            ))
        );
        assert_eq!(
            parse_tui_command(
                "/settings self-update external-swe-bench candidate-report cand.json"
            ),
            Some(TuiCommand::SelfUpdateSettings(
                SelfUpdateSettingsCommand::SetExternalSweBenchCandidateReport(Some(
                    "cand.json".into()
                ))
            ))
        );
    }

    #[test]
    fn tui_history_text_includes_user_assistant_and_tool_lines() {
        let (tx, _rx) = mpsc::channel(1);
        let mut app = App::new(tx);
        app.messages.push(ChatMessage {
            role: MessageRole::User,
            content: "tool failed in sandbox".to_owned(),
            timestamp: std::time::Instant::now(),
            tool_call_id: None,
            tool_input: None,
            tool_result: None,
        });
        app.messages.push(ChatMessage {
            role: MessageRole::Assistant,
            content: "I will inspect it".to_owned(),
            timestamp: std::time::Instant::now(),
            tool_call_id: None,
            tool_input: None,
            tool_result: None,
        });

        let history = tui_history_text(&app);

        assert!(history.contains("user: tool failed in sandbox"));
        assert!(history.contains("assistant: I will inspect it"));
    }

    #[test]
    fn compact_history_content_limits_multiline_content() {
        let compact = compact_history_content("a\nb\nc\nd\ne\nf\ng\nh");

        assert_eq!(compact, "a b c d e f");
    }

    #[test]
    fn compact_file_preview_skips_blank_lines_and_limits_output() {
        let preview = super::compact_file_preview("a\n\nb\nc\nd", 3);

        assert_eq!(preview, "a\nb\nc");
    }

    #[test]
    fn tui_idle_watch_state_tracks_idle_time_and_resets_after_update() {
        let mut state = TuiIdleWatchState {
            observed_idle_seconds: 0,
            runs_started_in_window: 0,
        };

        assert_eq!(next_tui_idle_watch_tick(&mut state, 10), (10, 0));
        assert_eq!(next_tui_idle_watch_tick(&mut state, 10), (20, 0));

        record_tui_idle_watch_update_started(&mut state);

        assert_eq!(state.observed_idle_seconds, 0);
        assert_eq!(state.runs_started_in_window, 1);
    }

    #[test]
    fn tui_idle_proposal_tick_respects_idle_policy() {
        let tempdir = tempdir().expect("tempdir should be created");
        let self_update_config = config::SelfUpdateFileConfig {
            idle_min_seconds: 60,
            ..config::SelfUpdateFileConfig::default()
        };
        let policy = self_update_policy_from_config(&self_update_config);
        let history = "user: tool failed in sandbox".to_owned();

        let skipped =
            run_tui_idle_proposal_tick(tempdir.path(), history.clone(), policy.clone(), 30, 0)
                .expect("idle tick should run");
        assert_eq!(skipped.status, IdleSelfUpdateTickStatus::Skipped);

        let proposed = run_tui_idle_proposal_tick(tempdir.path(), history, policy, 60, 0)
            .expect("idle tick should run");
        assert_eq!(proposed.status, IdleSelfUpdateTickStatus::Proposed);
    }

    #[test]
    fn auto_idle_watch_requires_toggle_idle_state_and_history() {
        let (tx, _rx) = mpsc::channel(1);
        let mut app = App::new(tx);
        let enabled_config = config::SelfUpdateFileConfig {
            auto_idle_watch: true,
            ..config::SelfUpdateFileConfig::default()
        };

        assert!(!should_auto_start_tui_idle_watch(
            &app,
            &enabled_config,
            None,
            false
        ));

        app.messages.push(ChatMessage {
            role: MessageRole::User,
            content: "tool failed in sandbox".to_owned(),
            timestamp: std::time::Instant::now(),
            tool_call_id: None,
            tool_input: None,
            tool_result: None,
        });

        assert!(should_auto_start_tui_idle_watch(
            &app,
            &enabled_config,
            None,
            false
        ));
        assert!(!should_auto_start_tui_idle_watch(
            &app,
            &enabled_config,
            None,
            true
        ));

        let disabled_config = config::SelfUpdateFileConfig::default();
        assert!(!should_auto_start_tui_idle_watch(
            &app,
            &disabled_config,
            None,
            false
        ));
    }

    #[test]
    fn tui_history_can_include_request_log_messages() {
        let tempdir = tempdir().expect("tempdir should be created");
        let request_log = tempdir.path().join("requests.jsonl");
        fs::write(
            &request_log,
            serde_json::json!({
                "messages": [
                    {"role": "user", "content": "tool failed in sandbox"},
                    {"role": "assistant", "content": "please inspect history"}
                ]
            })
            .to_string(),
        )
        .expect("request log should be written");

        let history =
            enrich_tui_history_with_request_log(Some(request_log), "manual tui note".to_owned());

        assert!(history.contains("manual tui note"));
        assert!(history.contains("tool failed in sandbox"));
        assert!(history.contains("please inspect history"));
    }
}
