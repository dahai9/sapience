//! Command-line entrypoint for the sapience bootstrap runtime.

use std::env;
use std::io::{self, Write};
use std::path::PathBuf;

use anyhow::Result;
use sapience_model::{ModelClient, OpenAiModelClient};
use sapience_protocol::{SessionId, TurnEvent, UserInput};
use sapience_runtime::{Runtime, RuntimeSession};
use sapience_tools::{ListFilesTool, ToolRegistry, register_swe_read_tools};
use tokio_stream::{StreamExt, wrappers::ReceiverStream};

mod config;

use crate::config::{AppConfig, ModelProvider};

#[tokio::main]
async fn main() -> Result<()> {
    let prompt = prompt_from_args(env::args().skip(1));
    let workspace_root = env::current_dir()?;
    let runtime = build_runtime(workspace_root)?;

    if prompt.trim().is_empty() {
        run_interactive(runtime).await
    } else {
        run_single_turn(&runtime, prompt).await
    }
}

fn build_runtime(workspace_root: PathBuf) -> Result<Runtime<Box<dyn ModelClient>>> {
    let config = AppConfig::load()?;
    let mut tool_registry = ToolRegistry::new();
    tool_registry.register(ListFilesTool);
    register_swe_read_tools(&mut tool_registry);
    let model_client: Box<dyn ModelClient> = match config
        .model
        .provider
        .expect("validated config should always contain a provider")
    {
        ModelProvider::OpenAi => Box::new(OpenAiModelClient::new(config.openai.resolve())?),
    };

    Ok(Runtime::new(model_client, tool_registry, workspace_root))
}

async fn run_single_turn(runtime: &Runtime<Box<dyn ModelClient>>, prompt: String) -> Result<()> {
    let events = runtime.run_turn(SessionId("local-session".to_owned()), UserInput { prompt })?;
    print_turn_events(events).await
}

async fn run_interactive(runtime: Runtime<Box<dyn ModelClient>>) -> Result<()> {
    let session = runtime.start_session(SessionId("local-session".to_owned()));
    println!("sapience interactive mode. Commands: clear, /clear, exit, quit.");

    loop {
        print!("sapience> ");
        io::stdout().flush()?;

        let mut line = String::new();
        if io::stdin().read_line(&mut line)? == 0 {
            println!();
            return Ok(());
        }

        match parse_repl_action(&line) {
            ReplAction::Empty => {}
            ReplAction::Clear => {
                session.clear()?;
                println!("session context cleared");
            }
            ReplAction::Exit => return Ok(()),
            ReplAction::Prompt(prompt) => {
                run_session_turn(&session, prompt).await?;
            }
        }
    }
}

async fn run_session_turn(
    session: &RuntimeSession<Box<dyn ModelClient>>,
    prompt: String,
) -> Result<()> {
    let events = session.run_turn(UserInput { prompt })?;
    print_turn_events(events).await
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
        "clear" | "/clear" => ReplAction::Clear,
        "exit" | "/exit" | "quit" | "/quit" => ReplAction::Exit,
        prompt => ReplAction::Prompt(prompt.to_owned()),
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
    use super::{ReplAction, parse_repl_action, prompt_from_args};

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
    fn parse_repl_action_recognizes_commands() {
        assert_eq!(parse_repl_action(""), ReplAction::Empty);
        assert_eq!(parse_repl_action("  /clear  "), ReplAction::Clear);
        assert_eq!(parse_repl_action("clear"), ReplAction::Clear);
        assert_eq!(parse_repl_action("quit"), ReplAction::Exit);
        assert_eq!(
            parse_repl_action("explain this repo"),
            ReplAction::Prompt("explain this repo".to_owned())
        );
    }
}
