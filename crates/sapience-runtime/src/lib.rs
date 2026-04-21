//! Runtime orchestration for sapience turns.

use std::path::PathBuf;

use anyhow::Result;
use sapience_model::{ModelClient, ModelEvent, ModelRequest};
use sapience_protocol::{SessionId, TurnEvent, UserInput};
use sapience_tools::ToolRegistry;
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;

/// Coordinates model execution and tool access for a single local runtime.
pub struct Runtime<M> {
    model_client: M,
    tool_registry: ToolRegistry,
    workspace_root: PathBuf,
}

impl<M> Runtime<M>
where
    M: ModelClient + Send + Sync + 'static,
{
    /// Creates a runtime instance rooted in a specific workspace.
    #[must_use]
    pub const fn new(
        model_client: M,
        tool_registry: ToolRegistry,
        workspace_root: PathBuf,
    ) -> Self {
        Self {
            model_client,
            tool_registry,
            workspace_root,
        }
    }

    /// Runs a single turn and returns a stream of runtime events.
    pub async fn run_turn(
        &self,
        session_id: SessionId,
        input: UserInput,
    ) -> Result<ReceiverStream<TurnEvent>> {
        let request = ModelRequest {
            input: input.clone(),
        };
        let model_events = self.model_client.stream(request).await?;
        let (sender, receiver) = mpsc::channel(16);

        sender
            .send(TurnEvent::TurnStarted {
                session_id: session_id.clone(),
            })
            .await
            .expect("turn channel should be open while streaming");

        let _tool_names = self.tool_registry.tool_names();
        let _workspace_root = self.workspace_root.clone();

        for model_event in model_events {
            match model_event {
                ModelEvent::MessageDelta(delta) => {
                    sender
                        .send(TurnEvent::MessageDelta { delta })
                        .await
                        .expect("turn channel should be open while streaming");
                }
                ModelEvent::Completed(output) => {
                    sender
                        .send(TurnEvent::TurnCompleted { output })
                        .await
                        .expect("turn channel should be open while streaming");
                }
            }
        }

        drop(sender);
        Ok(ReceiverStream::new(receiver))
    }
}
