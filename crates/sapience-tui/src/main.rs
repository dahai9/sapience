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
use crossterm::event::{Event, KeyCode, KeyModifiers};
use crossterm::execute;
use crossterm::terminal::{
    EnterAlternateScreen, LeaveAlternateScreen, disable_raw_mode, enable_raw_mode,
};
use ratatui::Terminal;
use ratatui::backend::CrosstermBackend;
use sapience_protocol::{SessionId, UserInput};
use tokio::sync::mpsc;
use tokio_stream::StreamExt;

use crate::event::{TuiEvent, spawn_turn_forwarder};

type Tui = Terminal<CrosstermBackend<Stdout>>;

#[tokio::main]
async fn main() -> Result<()> {
    let args = parse_args()?;

    if !args.prompt.is_empty() {
        return run_single_turn(args).await;
    }

    let mut terminal = init_terminal()?;
    install_panic_hook();
    let result = run_tui(&mut terminal, args);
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

fn run_tui(terminal: &mut Tui, args: Args) -> Result<()> {
    let workspace_root = resolve_workspace_root(args.workspace)?;
    let runtime = config::build_runtime(workspace_root, args.max_model_iterations)?;
    let session = runtime.start_session(SessionId("tui-session".to_owned()));

    let (event_tx, mut event_rx) = mpsc::channel::<TuiEvent>(64);
    let app_tx = event_tx.clone();

    // Spawn a task to poll crossterm events and forward them.
    let input_tx = event_tx.clone();
    let tick_tx = event_tx;
    tokio::spawn(async move {
        loop {
            if crossterm::event::poll(Duration::ZERO).unwrap_or(false)
                && let Ok(ev) = crossterm::event::read()
                && input_tx.send(TuiEvent::Input(ev)).await.is_err()
            {
                break;
            }
            if tick_tx.send(TuiEvent::Tick).await.is_err() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
    });

    let mut app = App::new(app_tx);

    loop {
        // Drain all available events.
        while let Ok(tui_event) = event_rx.try_recv() {
            match tui_event {
                TuiEvent::Input(ev) => {
                    if handle_input(&mut app, &ev, &session)? {
                        return Ok(());
                    }
                }
                TuiEvent::TurnEvent(turn_event) => {
                    app.handle_turn_event(turn_event);
                }
                TuiEvent::Tick => {
                    app.tick();
                }
                TuiEvent::TurnStreamClosed => {
                    if matches!(app.state, AppState::Busy) {
                        app.state = AppState::Idle;
                    }
                }
            }
        }

        terminal.draw(|frame| render::draw(frame, &app))?;

        if app.should_quit {
            return Ok(());
        }
    }
}

/// Returns `true` if the app should exit.
fn handle_input(
    app: &mut App,
    event: &Event,
    session: &sapience_runtime::RuntimeSession<Box<dyn sapience_model::ModelClient>>,
) -> Result<bool> {
    let Event::Key(key) = event else {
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
                // TODO: abort running turn
                app.state = AppState::Idle;
            } else if app.input_buffer.is_empty() {
                app.should_quit = true;
                return Ok(true);
            }
        }
        KeyCode::Enter => {
            if matches!(app.state, AppState::Idle) && !app.input_buffer.is_empty() {
                let prompt = std::mem::take(&mut app.input_buffer);
                app.input_cursor = 0;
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
                spawn_turn_forwarder(turn, tx);
            }
        }
        KeyCode::Char(c) if !key.modifiers.contains(KeyModifiers::CONTROL) => {
            app.input_buffer.insert(app.input_cursor, c);
            app.input_cursor += 1;
        }
        KeyCode::Backspace => {
            if app.input_cursor > 0 {
                app.input_cursor -= 1;
                app.input_buffer.remove(app.input_cursor);
            }
        }
        KeyCode::Delete => {
            if app.input_cursor < app.input_buffer.len() {
                app.input_buffer.remove(app.input_cursor);
            }
        }
        KeyCode::Left => {
            app.input_cursor = app.input_cursor.saturating_sub(1);
        }
        KeyCode::Right => {
            if app.input_cursor < app.input_buffer.len() {
                app.input_cursor += 1;
            }
        }
        KeyCode::Home => {
            app.input_cursor = 0;
        }
        KeyCode::End => {
            app.input_cursor = app.input_buffer.len();
        }
        KeyCode::PageUp => {
            app.scroll_offset += 10;
            app.auto_scroll = false;
        }
        KeyCode::PageDown => {
            app.scroll_offset = app.scroll_offset.saturating_sub(10);
            if app.scroll_offset == 0 {
                app.auto_scroll = true;
            }
        }
        _ => {}
    }

    Ok(false)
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
    execute!(stdout, EnterAlternateScreen).context("failed to enter alternate screen")?;
    let backend = CrosstermBackend::new(stdout);
    Terminal::new(backend).context("failed to create terminal")
}

fn restore_terminal(terminal: &mut Tui) -> Result<()> {
    disable_raw_mode().context("failed to disable raw mode")?;
    execute!(terminal.backend_mut(), LeaveAlternateScreen)
        .context("failed to leave alternate screen")?;
    terminal.show_cursor().context("failed to show cursor")?;
    Ok(())
}

fn install_panic_hook() {
    let original_hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |panic_info| {
        let _ = disable_raw_mode();
        let _ = execute!(io::stdout(), LeaveAlternateScreen);
        original_hook(panic_info);
    }));
}
