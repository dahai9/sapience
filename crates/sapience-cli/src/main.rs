//! Command-line entrypoint for the sapience bootstrap runtime.

use std::env;
use std::io::{self, Write};
use std::path::PathBuf;
use std::time::Duration;

use anyhow::{Context, Result, bail};
use crossterm::cursor::MoveLeft;
use crossterm::event::{self, Event, KeyCode, KeyEvent, KeyModifiers};
use crossterm::terminal::{Clear, ClearType, disable_raw_mode, enable_raw_mode};
use sapience_model::{ModelClient, OpenAiModelClient};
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
    let prompt = cli_args.prompt;
    let workspace_root = resolve_workspace_root(cli_args.workspace)?;
    let runtime = build_runtime(workspace_root)?;

    if prompt.trim().is_empty() {
        run_interactive(runtime).await
    } else {
        run_single_turn(&runtime, prompt).await
    }
}

fn build_runtime(workspace_root: PathBuf) -> Result<Runtime<Box<dyn ModelClient>>> {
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
    };

    Ok(Runtime::new_with_options(
        model_client,
        tool_registry,
        workspace_root,
        RuntimeOptions {
            base_instruction: Some(base_instruction),
            request_log_path,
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
    prompt: String,
}

fn parse_cli_args(args: impl IntoIterator<Item = String>) -> Result<CliArgs> {
    let mut args = args.into_iter().peekable();
    let mut workspace = None;
    let mut prompt_args = Vec::new();

    while let Some(arg) = args.next() {
        if arg == "--" {
            prompt_args.extend(args);
            break;
        }

        if let Some(value) = arg.strip_prefix("--workspace=") {
            if value.is_empty() {
                bail!("--workspace requires a path");
            }
            workspace = Some(PathBuf::from(value));
            continue;
        }

        if arg == "--workspace" {
            let Some(value) = args.next() else {
                bail!("--workspace requires a path");
            };
            if value.is_empty() {
                bail!("--workspace requires a path");
            }
            workspace = Some(PathBuf::from(value));
            continue;
        }

        prompt_args.push(arg);
        prompt_args.extend(args);
        break;
    }

    Ok(CliArgs {
        workspace,
        prompt: prompt_from_args(prompt_args),
    })
}

fn resolve_workspace_root(workspace: Option<PathBuf>) -> Result<PathBuf> {
    let workspace = workspace.map_or_else(env::current_dir, Ok)?;
    let workspace = if workspace.is_absolute() {
        workspace
    } else {
        env::current_dir()?.join(workspace)
    };
    let workspace = workspace.canonicalize().with_context(|| {
        format!(
            "failed to resolve workspace directory {}",
            workspace.display()
        )
    })?;
    if !workspace.is_dir() {
        bail!("workspace is not a directory: {}", workspace.display());
    }
    Ok(workspace)
}

async fn run_single_turn(runtime: &Runtime<Box<dyn ModelClient>>, prompt: String) -> Result<()> {
    let events = runtime.run_turn(SessionId("local-session".to_owned()), UserInput { prompt })?;
    print_turn_events(events).await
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

async fn print_turn_events(mut events: ReceiverStream<TurnEvent>) -> Result<()> {
    let mut printer = EventPrinter::default();
    while let Some(event) = events.next().await {
        printer.print(event)?;
    }
    printer.finish()?;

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
}

#[cfg(test)]
mod tests {
    use super::{
        CliArgs, ReplAction, build_tool_registry, char_display_width, parse_cli_args,
        parse_repl_action, prompt_from_args, resolve_workspace_root,
    };
    use crate::config::Toolset;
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
                prompt: "explain --workspace flag".to_owned(),
            }
        );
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
                "exec_command"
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
                "exec_command"
            ]
        );
    }
}
