use std::collections::VecDeque;
use std::sync::Mutex;

use anyhow::{Result, anyhow};
use async_trait::async_trait;
use sapience_model::{ModelClient, ModelEvent, ModelRequest};
use sapience_protocol::{SessionId, TurnEvent, UserInput};
use tokio::sync::mpsc;
use tokio_stream::{StreamExt, wrappers::ReceiverStream};

use crate::Runtime;

#[derive(Debug)]
pub(super) struct ScriptedModelClient {
    streams: Mutex<VecDeque<Vec<ModelEvent>>>,
    requests: Mutex<Vec<ModelRequest>>,
}

impl ScriptedModelClient {
    pub(super) fn new(streams: Vec<Vec<ModelEvent>>) -> Self {
        Self {
            streams: Mutex::new(VecDeque::from(streams)),
            requests: Mutex::new(Vec::new()),
        }
    }

    pub(super) fn requests(&self) -> Vec<ModelRequest> {
        self.requests
            .lock()
            .expect("requests lock should be available")
            .clone()
    }
}

#[async_trait]
impl ModelClient for ScriptedModelClient {
    async fn stream(&self, request: ModelRequest) -> Result<ReceiverStream<ModelEvent>> {
        self.requests
            .lock()
            .expect("requests lock should be available")
            .push(request);

        let events = self
            .streams
            .lock()
            .expect("streams lock should be available")
            .pop_front()
            .ok_or_else(|| anyhow!("no more scripted model streams"))?;
        let (sender, receiver) = mpsc::channel(8);
        for event in events {
            sender
                .send(event)
                .await
                .expect("model event receiver should stay open");
        }
        drop(sender);

        Ok(ReceiverStream::new(receiver))
    }
}

pub(super) async fn collect_events<M>(runtime: &Runtime<M>) -> Vec<TurnEvent>
where
    M: ModelClient + Send + Sync + 'static,
{
    let mut stream = runtime
        .run_turn(
            SessionId("local-session".to_owned()),
            UserInput {
                prompt: "inspect project".to_owned(),
            },
        )
        .expect("turn should start");
    let mut events = Vec::new();
    while let Some(event) = stream.next().await {
        events.push(event);
    }
    events
}

pub(super) async fn collect_session_events<M>(
    session: &crate::RuntimeSession<M>,
    prompt: &str,
) -> Vec<TurnEvent>
where
    M: ModelClient + Send + Sync + 'static,
{
    let mut stream = session
        .run_turn(UserInput {
            prompt: prompt.to_owned(),
        })
        .expect("turn should start");
    let mut events = Vec::new();
    while let Some(event) = stream.next().await {
        events.push(event);
    }
    events
}
