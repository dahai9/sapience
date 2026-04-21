//! Model client abstractions for sapience.

use anyhow::Result;
use async_trait::async_trait;
use sapience_protocol::UserInput;

/// A request sent to the model layer for a single turn.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ModelRequest {
    /// The user input associated with the current turn.
    pub input: UserInput,
}

/// Events emitted by the model layer.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ModelEvent {
    /// A streamed text delta.
    MessageDelta(String),
    /// The final aggregated output.
    Completed(String),
}

/// Streams model output for a runtime turn.
#[async_trait]
pub trait ModelClient: Send + Sync {
    /// Executes a model request and returns streamed events in order.
    async fn stream(&self, request: ModelRequest) -> Result<Vec<ModelEvent>>;
}

/// A bootstrap model client that simply echoes the user prompt.
#[derive(Debug, Default)]
pub struct EchoModelClient;

#[async_trait]
impl ModelClient for EchoModelClient {
    async fn stream(&self, request: ModelRequest) -> Result<Vec<ModelEvent>> {
        let output = format!("sapience bootstrap reply: {}", request.input.prompt);
        Ok(vec![
            ModelEvent::MessageDelta(output.clone()),
            ModelEvent::Completed(output),
        ])
    }
}
