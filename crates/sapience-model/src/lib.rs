//! Model client abstractions for sapience.

use anyhow::Result;
use async_trait::async_trait;
use sapience_protocol::{ToolCall, ToolCallResult};
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;

/// A request sent to the model layer for a single turn iteration.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ModelRequest {
    /// The ordered message history for the current turn.
    pub messages: Vec<ModelMessage>,
    /// The tools currently available to the model.
    pub available_tools: Vec<ModelToolSpec>,
}

/// A normalized message passed into the model layer.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ModelMessage {
    /// A system instruction message.
    System(String),
    /// A user instruction message.
    User(String),
    /// A tool result made available for the next model iteration.
    ToolResult(ToolCallResult),
}

/// A tool specification exposed to the model layer.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ModelToolSpec {
    /// The stable tool name.
    pub name: String,
    /// A short description of the tool.
    pub description: String,
}

/// Events emitted by the model layer.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ModelEvent {
    /// A streamed text delta.
    MessageDelta(String),
    /// A structured tool call request. This terminates the current model stream.
    ToolCallRequested(ToolCall),
    /// The final aggregated output. This terminates the current model stream.
    Completed(String),
    /// A terminal model failure. This terminates the current model stream.
    Failed(String),
}

/// Streams model output for a runtime turn.
#[async_trait]
pub trait ModelClient: Send + Sync {
    /// Executes a model request and returns streamed events in order.
    async fn stream(&self, request: ModelRequest) -> Result<ReceiverStream<ModelEvent>>;
}

/// A bootstrap model client that simply echoes the latest user prompt.
#[derive(Debug, Default)]
pub struct EchoModelClient;

#[async_trait]
impl ModelClient for EchoModelClient {
    async fn stream(&self, request: ModelRequest) -> Result<ReceiverStream<ModelEvent>> {
        let output = request
            .messages
            .iter()
            .rev()
            .find_map(|message| match message {
                ModelMessage::User(prompt) => Some(format!("sapience bootstrap reply: {prompt}")),
                ModelMessage::System(_) | ModelMessage::ToolResult(_) => None,
            })
            .unwrap_or_else(|| "sapience bootstrap reply:".to_owned());

        let (sender, receiver) = mpsc::channel(4);
        sender
            .send(ModelEvent::MessageDelta(output.clone()))
            .await
            .expect("model event channel should be open while streaming");
        sender
            .send(ModelEvent::Completed(output))
            .await
            .expect("model event channel should be open while streaming");
        drop(sender);

        Ok(ReceiverStream::new(receiver))
    }
}
