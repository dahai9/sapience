//! Command-line entrypoint for the sapience bootstrap runtime.

use std::env;

use anyhow::{Result, bail};
use sapience_model::EchoModelClient;
use sapience_protocol::{SessionId, TurnEvent, UserInput};
use sapience_runtime::Runtime;
use sapience_tools::ToolRegistry;
use tokio_stream::StreamExt;

#[tokio::main]
async fn main() -> Result<()> {
    let prompt = env::args().nth(1).unwrap_or_default();
    if prompt.trim().is_empty() {
        bail!("usage: cargo run -p sapience-cli -- \"describe the task\"");
    }

    let workspace_root = env::current_dir()?;
    let runtime = Runtime::new(EchoModelClient, ToolRegistry::new(), workspace_root);
    let mut events = runtime
        .run_turn(SessionId("local-session".to_owned()), UserInput { prompt })
        .await?;

    while let Some(event) = events.next().await {
        match event {
            TurnEvent::TurnStarted { session_id } => {
                println!("turn started: {}", session_id.0);
            }
            TurnEvent::MessageDelta { delta } => {
                println!("delta: {delta}");
            }
            TurnEvent::TurnCompleted { output } => {
                println!("completed: {output}");
            }
        }
    }

    Ok(())
}
