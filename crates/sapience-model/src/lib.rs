//! Model client abstractions for sapience.

use std::env;
use std::time::Duration;

use anyhow::{Context, Result, anyhow, bail};
use async_trait::async_trait;
use reqwest::StatusCode;
use sapience_protocol::{ToolCall, ToolCallId, ToolCallResult};
use serde::Deserialize;
use tokio::sync::mpsc;
use tokio::time::sleep;
use tokio_stream::wrappers::ReceiverStream;

const OPENAI_RETRY_DELAYS_SECS: [u64; 5] = [2, 4, 8, 16, 32];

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
    /// An assistant message produced earlier in the turn.
    Assistant(String),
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
    /// JSON Schema for the tool input payload.
    pub input_schema: serde_json::Value,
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

#[async_trait]
impl<T> ModelClient for Box<T>
where
    T: ModelClient + ?Sized,
{
    async fn stream(&self, request: ModelRequest) -> Result<ReceiverStream<ModelEvent>> {
        (**self).stream(request).await
    }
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
                ModelMessage::System(_)
                | ModelMessage::Assistant(_)
                | ModelMessage::ToolResult(_) => None,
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

/// Runtime configuration for the `OpenAI` provider.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct OpenAiConfig {
    /// `OpenAI` API key.
    pub api_key: String,
    /// Model identifier passed to the Responses API.
    pub model: String,
    /// Base URL for OpenAI-compatible endpoints.
    pub base_url: String,
}

impl OpenAiConfig {
    /// Creates the default provider configuration.
    #[must_use]
    pub fn with_defaults() -> Self {
        Self {
            api_key: String::new(),
            model: "gpt-5.4-mini".to_owned(),
            base_url: "https://api.openai.com/v1".to_owned(),
        }
    }

    /// Loads provider configuration from the process environment.
    pub fn from_env() -> Result<Self> {
        let mut config = Self::with_defaults();
        config.apply_env_overrides()?;
        config.validate()?;
        Ok(config)
    }

    /// Applies supported environment variable overrides in place.
    pub fn apply_env_overrides(&mut self) -> Result<()> {
        if let Ok(api_key) = env::var("OPENAI_API_KEY") {
            self.api_key = api_key;
        }

        if let Ok(model) = env::var("OPENAI_MODEL") {
            self.model = model;
        }

        if let Ok(base_url) = env::var("OPENAI_BASE_URL") {
            self.base_url = base_url;
        }

        Ok(())
    }

    /// Validates that the resolved provider configuration is usable.
    pub fn validate(&self) -> Result<()> {
        if self.api_key.trim().is_empty() {
            bail!("OPENAI_API_KEY must not be empty");
        }

        if self.model.trim().is_empty() {
            bail!("OPENAI_MODEL must not be empty");
        }

        if self.base_url.trim().is_empty() {
            bail!("OPENAI_BASE_URL must not be empty");
        }

        Ok(())
    }
}

/// A real model client backed by the `OpenAI` Responses API.
#[derive(Clone, Debug)]
pub struct OpenAiModelClient {
    http_client: reqwest::Client,
    config: OpenAiConfig,
}

impl OpenAiModelClient {
    /// Creates an `OpenAI` client from explicit configuration.
    pub fn new(config: OpenAiConfig) -> Result<Self> {
        let http_client = reqwest::Client::builder()
            .build()
            .context("failed to build OpenAI HTTP client")?;

        Ok(Self {
            http_client,
            config,
        })
    }

    fn endpoint_url(&self) -> String {
        format!("{}/responses", self.config.base_url.trim_end_matches('/'))
    }

    fn build_request_body(&self, request: ModelRequest) -> serde_json::Value {
        let tools = request
            .available_tools
            .into_iter()
            .map(|tool| {
                serde_json::json!({
                    "type": "function",
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.input_schema,
                    "strict": true,
                })
            })
            .collect::<Vec<_>>();

        serde_json::json!({
            "model": self.config.model,
            "input": request
                .messages
                .into_iter()
                .map(model_message_to_openai_input)
                .collect::<Vec<_>>(),
            "tools": tools,
            "parallel_tool_calls": false,
        })
    }

    async fn execute_request_once(
        &self,
        body: &serde_json::Value,
    ) -> std::result::Result<String, OpenAiRequestError> {
        let response = self
            .http_client
            .post(self.endpoint_url())
            .bearer_auth(&self.config.api_key)
            .json(body)
            .send()
            .await
            .map_err(|error| {
                OpenAiRequestError::new(
                    format!("failed to call OpenAI Responses API: {error}"),
                    is_retryable_request_error(&error),
                )
            })?;

        let status = response.status();
        let body_text = response.text().await.map_err(|error| {
            OpenAiRequestError::new(
                format!("failed to read OpenAI Responses API body: {error}"),
                error.is_timeout() || error.is_body(),
            )
        })?;

        if !status.is_success() {
            return Err(OpenAiRequestError::new(
                format!("OpenAI Responses API returned {status}: {body_text}"),
                is_retryable_status(status),
            ));
        }

        Ok(body_text)
    }

    async fn execute_request_with_retry(&self, body: &serde_json::Value) -> Result<String> {
        let mut attempt_count: usize = 0;

        loop {
            attempt_count += 1;

            match self.execute_request_once(body).await {
                Ok(body_text) => return Ok(body_text),
                Err(error) => {
                    let Some(delay_secs) = OPENAI_RETRY_DELAYS_SECS
                        .get(attempt_count.saturating_sub(1))
                        .copied()
                    else {
                        return Err(error.into_anyhow(attempt_count));
                    };

                    if !error.retryable {
                        return Err(error.into_anyhow(attempt_count));
                    }

                    sleep(Duration::from_secs(delay_secs)).await;
                }
            }
        }
    }
}

#[async_trait]
impl ModelClient for OpenAiModelClient {
    async fn stream(&self, request: ModelRequest) -> Result<ReceiverStream<ModelEvent>> {
        let body = self.build_request_body(request);
        let body_text = self.execute_request_with_retry(&body).await?;

        let response: OpenAiResponse = serde_json::from_str(&body_text)
            .context("failed to parse OpenAI Responses API body")?;
        let events = response_to_model_events(response)?;
        let (sender, receiver) = mpsc::channel(events.len().max(1));
        for event in events {
            sender
                .send(event)
                .await
                .expect("model event channel should be open while streaming");
        }
        drop(sender);

        Ok(ReceiverStream::new(receiver))
    }
}

#[derive(Debug)]
struct OpenAiRequestError {
    message: String,
    retryable: bool,
}

impl OpenAiRequestError {
    const fn new(message: String, retryable: bool) -> Self {
        Self { message, retryable }
    }

    fn into_anyhow(self, attempt_count: usize) -> anyhow::Error {
        if self.retryable && attempt_count > 1 {
            anyhow!("{} after {attempt_count} attempts", self.message)
        } else {
            anyhow!(self.message)
        }
    }
}

const fn is_retryable_status(status: StatusCode) -> bool {
    matches!(
        status,
        StatusCode::REQUEST_TIMEOUT
            | StatusCode::TOO_MANY_REQUESTS
            | StatusCode::INTERNAL_SERVER_ERROR
            | StatusCode::BAD_GATEWAY
            | StatusCode::SERVICE_UNAVAILABLE
            | StatusCode::GATEWAY_TIMEOUT
    )
}

fn is_retryable_request_error(error: &reqwest::Error) -> bool {
    error.is_timeout() || error.is_connect() || error.is_body()
}

fn model_message_to_openai_input(message: ModelMessage) -> serde_json::Value {
    match message {
        ModelMessage::System(text) => serde_json::json!({
            "role": "system",
            "content": text,
        }),
        ModelMessage::User(text) => serde_json::json!({
            "role": "user",
            "content": text,
        }),
        ModelMessage::Assistant(text) => serde_json::json!({
            "role": "assistant",
            "content": text,
        }),
        ModelMessage::ToolResult(result) => serde_json::json!({
            "type": "function_call_output",
            "call_id": result.tool_call_id.0,
            "output": result.output_text,
        }),
    }
}

fn response_to_model_events(response: OpenAiResponse) -> Result<Vec<ModelEvent>> {
    let mut events = Vec::new();
    let mut aggregated_output = String::new();

    for item in &response.output {
        match item {
            OpenAiOutputItem::FunctionCall {
                call_id,
                name,
                arguments,
            } => {
                let arguments = serde_json::from_str(arguments)
                    .with_context(|| format!("failed to parse OpenAI tool arguments for {name}"))?;
                events.push(ModelEvent::ToolCallRequested(ToolCall {
                    id: ToolCallId(call_id.clone()),
                    tool_name: name.clone(),
                    input: arguments,
                }));
                return Ok(events);
            }
            OpenAiOutputItem::Message { content } => {
                let Some(text) = extract_message_text(content) else {
                    continue;
                };
                aggregated_output.push_str(&text);
                events.push(ModelEvent::MessageDelta(text));
            }
            OpenAiOutputItem::Other => {}
        }
    }

    if !aggregated_output.is_empty() {
        events.push(ModelEvent::Completed(aggregated_output));
        return Ok(events);
    }

    if let Some(output_text) = response
        .output_text
        .as_deref()
        .filter(|text| !text.is_empty())
        .map(str::to_owned)
    {
        return Ok(vec![
            ModelEvent::MessageDelta(output_text.clone()),
            ModelEvent::Completed(output_text),
        ]);
    }

    Ok(vec![ModelEvent::Failed(response.empty_output_message())])
}

fn extract_message_text(content: &[OpenAiMessageContent]) -> Option<String> {
    let text = content
        .iter()
        .filter_map(|entry| match entry {
            OpenAiMessageContent::OutputText { text } => Some(text.as_str()),
            OpenAiMessageContent::Other => None,
        })
        .collect::<Vec<_>>()
        .join("");

    if text.is_empty() { None } else { Some(text) }
}

#[derive(Debug, Deserialize)]
struct OpenAiResponse {
    #[serde(default)]
    status: Option<String>,
    #[serde(default)]
    output_text: Option<String>,
    #[serde(default)]
    output: Vec<OpenAiOutputItem>,
    #[serde(default)]
    error: Option<serde_json::Value>,
    #[serde(default)]
    incomplete_details: Option<serde_json::Value>,
}

impl OpenAiResponse {
    fn empty_output_message(&self) -> String {
        use std::fmt::Write as _;

        let status = self.status.as_deref().unwrap_or("unknown");
        let mut message =
            format!("OpenAI response did not contain text or tool calls (status={status})");

        if let Some(error) = &self.error
            && !error.is_null()
        {
            write!(&mut message, " error={error}").expect("writing to String should not fail");
        }

        if let Some(incomplete_details) = &self.incomplete_details
            && !incomplete_details.is_null()
        {
            write!(&mut message, " incomplete_details={incomplete_details}")
                .expect("writing to String should not fail");
        }

        message
    }
}

#[derive(Debug, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum OpenAiOutputItem {
    FunctionCall {
        call_id: String,
        name: String,
        arguments: String,
    },
    Message {
        #[serde(default)]
        content: Vec<OpenAiMessageContent>,
    },
    #[serde(other)]
    Other,
}

#[derive(Debug, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum OpenAiMessageContent {
    OutputText {
        text: String,
    },
    #[serde(other)]
    Other,
}

#[cfg(test)]
mod tests {
    use super::{
        ModelEvent, ModelMessage, ModelRequest, ModelToolSpec, OpenAiConfig, OpenAiModelClient,
        OpenAiRequestError, OpenAiResponse, is_retryable_status, model_message_to_openai_input,
        response_to_model_events,
    };
    use reqwest::StatusCode;
    use sapience_protocol::{ToolCallId, ToolCallResult};

    #[test]
    fn openai_request_body_uses_function_tools_and_outputs() {
        let client = OpenAiModelClient::new(OpenAiConfig {
            api_key: "test-key".to_owned(),
            model: "gpt-5.4-mini".to_owned(),
            base_url: "https://api.openai.com/v1".to_owned(),
        })
        .expect("client should build");
        let body = client.build_request_body(ModelRequest {
            messages: vec![
                ModelMessage::System("You are a coding agent.".to_owned()),
                ModelMessage::User("Read src/lib.rs".to_owned()),
            ],
            available_tools: vec![ModelToolSpec {
                name: "read_file".to_owned(),
                description: "Read a file".to_owned(),
                input_schema: serde_json::json!({
                    "type": "object",
                    "properties": {
                        "path": { "type": "string" }
                    },
                    "required": ["path"],
                    "additionalProperties": false
                }),
            }],
        });

        assert_eq!(body["model"], "gpt-5.4-mini");
        assert_eq!(body["parallel_tool_calls"], false);
        assert_eq!(body["tools"][0]["type"], "function");
        assert_eq!(body["tools"][0]["name"], "read_file");
        assert_eq!(body["input"][0]["role"], "system");
        assert_eq!(body["input"][1]["role"], "user");
    }

    #[test]
    fn openai_followup_request_preserves_full_message_history() {
        let client = OpenAiModelClient::new(OpenAiConfig {
            api_key: "test-key".to_owned(),
            model: "gpt-5.4-mini".to_owned(),
            base_url: "https://api.openai.com/v1".to_owned(),
        })
        .expect("client should build");

        let body = client.build_request_body(ModelRequest {
            messages: vec![
                ModelMessage::System("You are a coding agent.".to_owned()),
                ModelMessage::User("Read src/lib.rs".to_owned()),
                ModelMessage::Assistant("I'll inspect the file first.".to_owned()),
                ModelMessage::ToolResult(ToolCallResult {
                    tool_call_id: ToolCallId("call_123".to_owned()),
                    tool_name: "read_file".to_owned(),
                    success: true,
                    output_text: "1: fn main() {}".to_owned(),
                    metadata: serde_json::json!({ "path": "src/lib.rs" }),
                }),
            ],
            available_tools: vec![ModelToolSpec {
                name: "read_file".to_owned(),
                description: "Read a file".to_owned(),
                input_schema: serde_json::json!({
                    "type": "object",
                    "properties": {
                        "path": { "type": "string" }
                    },
                    "required": ["path"],
                    "additionalProperties": false
                }),
            }],
        });

        assert_eq!(body.get("previous_response_id"), None);
        assert_eq!(body["input"][0]["role"], "system");
        assert_eq!(body["input"][1]["role"], "user");
        assert_eq!(body["input"][2]["role"], "assistant");
        assert_eq!(body["input"][2]["content"], "I'll inspect the file first.");
        assert_eq!(body["input"][3]["type"], "function_call_output");
        assert_eq!(body["input"][3]["call_id"], "call_123");
        assert_eq!(body["input"][3]["output"], "1: fn main() {}");
        assert_eq!(
            body["input"]
                .as_array()
                .expect("input should be an array")
                .len(),
            4
        );
    }

    #[test]
    fn response_parses_function_calls() {
        let response: OpenAiResponse = serde_json::from_value(serde_json::json!({
            "id": "resp_456",
            "output": [
                {
                    "type": "function_call",
                    "call_id": "call_456",
                    "name": "search_text",
                    "arguments": "{\"query\":\"Runtime\",\"path\":\"crates\"}"
                }
            ]
        }))
        .expect("response should deserialize");

        let events = response_to_model_events(response).expect("response should parse");
        assert_eq!(
            events,
            vec![ModelEvent::ToolCallRequested(sapience_protocol::ToolCall {
                id: sapience_protocol::ToolCallId("call_456".to_owned()),
                tool_name: "search_text".to_owned(),
                input: serde_json::json!({
                    "query": "Runtime",
                    "path": "crates",
                }),
            })]
        );
    }

    #[test]
    fn response_preserves_text_before_function_calls() {
        let response: OpenAiResponse = serde_json::from_value(serde_json::json!({
            "id": "resp_456",
            "output": [
                {
                    "type": "message",
                    "content": [
                        {
                            "type": "output_text",
                            "text": "I will inspect the runtime first."
                        }
                    ]
                },
                {
                    "type": "function_call",
                    "call_id": "call_456",
                    "name": "search_text",
                    "arguments": "{\"query\":\"Runtime\",\"path\":\"crates\"}"
                }
            ]
        }))
        .expect("response should deserialize");

        let events = response_to_model_events(response).expect("response should parse");
        assert_eq!(
            events,
            vec![
                ModelEvent::MessageDelta("I will inspect the runtime first.".to_owned()),
                ModelEvent::ToolCallRequested(sapience_protocol::ToolCall {
                    id: sapience_protocol::ToolCallId("call_456".to_owned()),
                    tool_name: "search_text".to_owned(),
                    input: serde_json::json!({
                        "query": "Runtime",
                        "path": "crates",
                    }),
                }),
            ]
        );
    }

    #[test]
    fn response_parses_output_text() {
        let response: OpenAiResponse = serde_json::from_value(serde_json::json!({
            "id": "resp_789",
            "output_text": "Finished reading the file."
        }))
        .expect("response should deserialize");

        let events = response_to_model_events(response).expect("response should parse");
        assert_eq!(
            events,
            vec![
                ModelEvent::MessageDelta("Finished reading the file.".to_owned()),
                ModelEvent::Completed("Finished reading the file.".to_owned()),
            ]
        );
    }

    #[test]
    fn response_reports_empty_output_as_model_failure() {
        let response: OpenAiResponse = serde_json::from_value(serde_json::json!({
            "id": "resp_empty",
            "status": "completed",
            "output": [],
            "error": null,
            "incomplete_details": null
        }))
        .expect("response should deserialize");

        let events = response_to_model_events(response).expect("response should parse");
        assert_eq!(
            events,
            vec![ModelEvent::Failed(
                "OpenAI response did not contain text or tool calls (status=completed)".to_owned()
            )]
        );
    }

    #[test]
    fn tool_results_map_to_function_call_output_items() {
        let input = model_message_to_openai_input(ModelMessage::ToolResult(ToolCallResult {
            tool_call_id: ToolCallId("call_999".to_owned()),
            tool_name: "search_text".to_owned(),
            success: true,
            output_text: "src/lib.rs:1:mod runtime;".to_owned(),
            metadata: serde_json::json!({ "matches": 1 }),
        }));

        assert_eq!(input["type"], "function_call_output");
        assert_eq!(input["call_id"], "call_999");
        assert_eq!(input["output"], "src/lib.rs:1:mod runtime;");
    }

    #[test]
    fn retryable_statuses_match_transient_failures() {
        assert!(is_retryable_status(StatusCode::REQUEST_TIMEOUT));
        assert!(is_retryable_status(StatusCode::TOO_MANY_REQUESTS));
        assert!(is_retryable_status(StatusCode::INTERNAL_SERVER_ERROR));
        assert!(is_retryable_status(StatusCode::BAD_GATEWAY));
        assert!(is_retryable_status(StatusCode::SERVICE_UNAVAILABLE));
        assert!(is_retryable_status(StatusCode::GATEWAY_TIMEOUT));
        assert!(!is_retryable_status(StatusCode::BAD_REQUEST));
        assert!(!is_retryable_status(StatusCode::UNAUTHORIZED));
    }

    #[test]
    fn retryable_errors_report_attempt_count_when_exhausted() {
        let error = OpenAiRequestError::new(
            "OpenAI Responses API returned 504 Gateway Timeout".to_owned(),
            true,
        )
        .into_anyhow(6);

        assert_eq!(
            error.to_string(),
            "OpenAI Responses API returned 504 Gateway Timeout after 6 attempts"
        );
    }
}
