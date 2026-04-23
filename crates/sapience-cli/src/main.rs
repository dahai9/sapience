//! Command-line entrypoint for the sapience bootstrap runtime.

use std::env;

use anyhow::{Result, bail};
use sapience_model::{ModelClient, OpenAiModelClient};
use sapience_protocol::{SessionId, TurnEvent, UserInput};
use sapience_runtime::Runtime;
use sapience_tools::{ListFilesTool, ToolRegistry, register_swe_read_tools};
use tokio_stream::StreamExt;

mod config;

use crate::config::{AppConfig, ModelProvider};

#[tokio::main]
async fn main() -> Result<()> {
    let prompt = prompt_from_args(env::args().skip(1));
    if prompt.trim().is_empty() {
        bail!("usage: cargo run -p sapience-cli -- \"describe the task\"");
    }

    let workspace_root = env::current_dir()?;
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
    let runtime = Runtime::new(model_client, tool_registry, workspace_root);
    let mut events =
        runtime.run_turn(SessionId("local-session".to_owned()), UserInput { prompt })?;

    while let Some(event) = events.next().await {
        match event {
            TurnEvent::TurnStarted {
                session_id,
                turn_id,
                input,
            } => {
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
                let instruction_source =
                    project_instruction_path.unwrap_or_else(|| "<none>".to_owned());
                println!(
                    "prompt built [{}]: messages={} tools={} instructions={instruction_source}",
                    turn_id.0, message_count, available_tool_count
                );
            }
            TurnEvent::MessageDelta { turn_id, delta } => {
                println!("delta [{}]: {delta}", turn_id.0);
            }
            TurnEvent::ToolCallRequested { turn_id, call } => {
                println!(
                    "tool requested [{}]: {} {} input={}",
                    turn_id.0, call.id.0, call.tool_name, call.input
                );
            }
            TurnEvent::ToolCallStarted { turn_id, call } => {
                println!(
                    "tool started [{}]: {} {}",
                    turn_id.0, call.id.0, call.tool_name
                );
            }
            TurnEvent::ToolCallFinished { turn_id, result } => {
                println!(
                    "tool finished [{}]: {} {} success={}",
                    turn_id.0, result.tool_call_id.0, result.tool_name, result.success
                );
            }
            TurnEvent::TurnCompleted { turn_id, output } => {
                println!("completed [{}]: {output}", turn_id.0);
            }
            TurnEvent::TurnFailed { turn_id, message } => {
                println!("failed [{}]: {message}", turn_id.0);
            }
        }
    }

    Ok(())
}

fn prompt_from_args(args: impl IntoIterator<Item = String>) -> String {
    args.into_iter().collect::<Vec<_>>().join(" ")
}

#[cfg(test)]
mod tests {
    use super::prompt_from_args;

    #[test]
    fn prompt_from_args_joins_all_cli_words() {
        let prompt = prompt_from_args(
            ["explore", "the", "workspace,tell", "me", "the", "spec"]
                .into_iter()
                .map(str::to_owned),
        );

        assert_eq!(prompt, "explore the workspace,tell me the spec");
    }
}
