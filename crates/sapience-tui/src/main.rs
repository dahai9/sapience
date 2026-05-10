//! Sapience TUI -- terminal user interface for the sapience coding agent.

mod app;
mod config;
mod event;
mod render;
mod widgets;

use std::env;
use std::io::{self, Stdout, Write};
use std::path::PathBuf;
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
use tokio::sync::mpsc;
use tokio_stream::StreamExt;

use crate::event::{TuiEvent, TurnForwarder, spawn_turn_forwarder};

type Tui = Terminal<CrosstermBackend<Stdout>>;

#[derive(Debug, Eq, PartialEq)]
enum TuiCommand {
    Clear,
    Help,
    Quit,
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
    let runtime = config::build_runtime(workspace_root, args.max_model_iterations)?;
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

    terminal.draw(|frame| render::draw(frame, &app))?;

    while let Some(tui_event) = event_rx.recv().await {
        if handle_tui_event(
            &mut app,
            tui_event,
            &session,
            &mut active_forwarder,
            &mut next_forwarder_id,
        )? {
            return Ok(());
        }

        while let Ok(tui_event) = event_rx.try_recv() {
            if handle_tui_event(
                &mut app,
                tui_event,
                &session,
                &mut active_forwarder,
                &mut next_forwarder_id,
            )? {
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
    session: &sapience_runtime::RuntimeSession<Box<dyn sapience_model::ModelClient>>,
    active_forwarder: &mut Option<TurnForwarder>,
    next_forwarder_id: &mut u64,
) -> Result<bool> {
    match tui_event {
        TuiEvent::Input(ev) => {
            if handle_input(app, &ev, session, active_forwarder, next_forwarder_id)? {
                return Ok(true);
            }
        }
        TuiEvent::TurnEvent {
            forwarder_id,
            event,
        } => {
            if active_forwarder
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
            if active_forwarder
                .as_ref()
                .is_some_and(|forwarder| forwarder.id() == forwarder_id)
            {
                *active_forwarder = None;
                if matches!(app.state, AppState::Busy) {
                    app.state = AppState::Idle;
                }
            }
        }
    }

    Ok(false)
}

/// Returns `true` if the app should exit.
fn handle_input(
    app: &mut App,
    event: &Event,
    session: &sapience_runtime::RuntimeSession<Box<dyn sapience_model::ModelClient>>,
    active_forwarder: &mut Option<TurnForwarder>,
    next_forwarder_id: &mut u64,
) -> Result<bool> {
    let Event::Key(key) = event else {
        if let Event::Mouse(mouse) = event {
            match mouse.kind {
                MouseEventKind::ScrollUp => app.scroll_chat_up(3),
                MouseEventKind::ScrollDown => app.scroll_chat_down(3),
                _ => {}
            }
        }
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
                cancel_active_turn(app, active_forwarder);
            } else if app.input_buffer.is_empty() {
                app.should_quit = true;
                return Ok(true);
            }
        }
        KeyCode::Esc if matches!(app.state, AppState::Busy) => {
            cancel_active_turn(app, active_forwarder);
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
                && active_forwarder.is_none()
                && !app.input_buffer.is_empty()
            {
                if handle_tui_command(app, session)? {
                    return Ok(true);
                }
                if !app.input_buffer.is_empty() {
                    submit_prompt(app, session, active_forwarder, next_forwarder_id)?;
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

fn handle_tui_command(
    app: &mut App,
    session: &sapience_runtime::RuntimeSession<Box<dyn sapience_model::ModelClient>>,
) -> Result<bool> {
    match parse_tui_command(&app.input_buffer) {
        Some(TuiCommand::Clear) => {
            session.clear()?;
            app.input_buffer.clear();
            app.move_input_cursor_home();
            app.clear_session_view();
            Ok(false)
        }
        Some(TuiCommand::Help) => {
            app.input_buffer.clear();
            app.move_input_cursor_home();
            app.show_help();
            Ok(false)
        }
        Some(TuiCommand::Quit) => {
            app.input_buffer.clear();
            app.move_input_cursor_home();
            app.should_quit = true;
            Ok(true)
        }
        None => Ok(false),
    }
}

fn parse_tui_command(input: &str) -> Option<TuiCommand> {
    match input.trim() {
        "/clear" => Some(TuiCommand::Clear),
        "/help" => Some(TuiCommand::Help),
        "/quit" => Some(TuiCommand::Quit),
        _ => None,
    }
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
    use super::{TuiCommand, parse_tui_command};

    #[test]
    fn parse_tui_command_accepts_help_clear_and_quit() {
        assert_eq!(parse_tui_command("/help"), Some(TuiCommand::Help));
        assert_eq!(parse_tui_command("  /help  "), Some(TuiCommand::Help));
        assert_eq!(parse_tui_command("/clear"), Some(TuiCommand::Clear));
        assert_eq!(parse_tui_command("  /clear  "), Some(TuiCommand::Clear));
        assert_eq!(parse_tui_command("/quit"), Some(TuiCommand::Quit));
        assert_eq!(parse_tui_command("/help now"), None);
        assert_eq!(parse_tui_command("/clear now"), None);
        assert_eq!(parse_tui_command("explain /clear"), None);
    }
}
