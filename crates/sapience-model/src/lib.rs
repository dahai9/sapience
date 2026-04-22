//! Model client abstractions for sapience.

use std::collections::HashMap;
use std::env;
use std::sync::{Arc, Mutex};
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
    response_ids_by_call_id: Arc<Mutex<HashMap<String, String>>>,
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
            response_ids_by_call_id: Arc::new(Mutex::new(HashMap::new())),
        })
    }

    fn endpoint_url(&self) -> String {
        format!("{}/responses", self.config.base_url.trim_end_matches('/'))
    }

    fn build_request_body(&self, request: ModelRequest) -> Result<serde_json::Value> {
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

        let latest_tool_result = request
            .messages
            .iter()
            .rev()
            .find_map(|message| match message {
                ModelMessage::ToolResult(result) => Some(result.clone()),
                ModelMessage::System(_) | ModelMessage::User(_) => None,
            });

        if let Some(result) = latest_tool_result {
            let previous_response_id = self
                .response_ids_by_call_id
                .lock()
                .expect("response id map should be available")
                .get(&result.tool_call_id.0)
                .cloned()
                .ok_or_else(|| {
                    anyhow!(
                        "missing OpenAI previous_response_id for tool call {}",
                        result.tool_call_id.0
                    )
                })?;

            return Ok(serde_json::json!({
                "model": self.config.model,
                "input": [model_message_to_openai_input(ModelMessage::ToolResult(result))],
                "tools": tools,
                "parallel_tool_calls": false,
                "previous_response_id": previous_response_id,
            }));
        }

        Ok(serde_json::json!({
            "model": self.config.model,
            "input": request
                .messages
                .into_iter()
                .map(model_message_to_openai_input)
                .collect::<Vec<_>>(),
            "tools": tools,
            "parallel_tool_calls": false,
        }))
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
        let body = self.build_request_body(request)?;
        let body_text = self.execute_request_with_retry(&body).await?;

        let response: OpenAiResponse = serde_json::from_str(&body_text)
            .context("failed to parse OpenAI Responses API body")?;
        if let Some(function_call) = first_function_call(&response)? {
            self.response_ids_by_call_id
                .lock()
                .expect("response id map should be available")
                .insert(function_call.id.0, response.id.clone());
        }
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
        ModelMessage::ToolResult(result) => serde_json::json!({
            "type": "function_call_output",
            "call_id": result.tool_call_id.0,
            "output": result.output_text,
        }),
    }
}

fn response_to_model_events(response: OpenAiResponse) -> Result<Vec<ModelEvent>> {
    if let Some(function_call) = first_function_call(&response)? {
        return Ok(vec![ModelEvent::ToolCallRequested(function_call)]);
    }

    let output_text = response
        .output_text
        .filter(|text| !text.is_empty())
        .or_else(|| extract_output_text(&response.output))
        .ok_or_else(|| anyhow!("OpenAI response did not contain text or tool calls"))?;

    Ok(vec![
        ModelEvent::MessageDelta(output_text.clone()),
        ModelEvent::Completed(output_text),
    ])
}

fn first_function_call(response: &OpenAiResponse) -> Result<Option<ToolCall>> {
    response
        .output
        .iter()
        .find_map(|item| match item {
            OpenAiOutputItem::FunctionCall {
                call_id,
                name,
                arguments,
            } => Some((call_id.as_str(), name.as_str(), arguments.as_str())),
            OpenAiOutputItem::Message { .. } | OpenAiOutputItem::Other => None,
        })
        .map(|(call_id, name, arguments)| {
            let arguments = serde_json::from_str(arguments)
                .with_context(|| format!("failed to parse OpenAI tool arguments for {name}"))?;
            Ok(ToolCall {
                id: ToolCallId(call_id.to_owned()),
                tool_name: name.to_owned(),
                input: arguments,
            })
        })
        .transpose()
}

fn extract_output_text(output: &[OpenAiOutputItem]) -> Option<String> {
    let text_fragments = output
        .iter()
        .flat_map(|item| match item {
            OpenAiOutputItem::Message { content } => content
                .iter()
                .filter_map(|entry| match entry {
                    OpenAiMessageContent::OutputText { text } => Some(text.clone()),
                    OpenAiMessageContent::Other => None,
                })
                .collect::<Vec<_>>(),
            OpenAiOutputItem::FunctionCall { .. } | OpenAiOutputItem::Other => Vec::new(),
        })
        .collect::<Vec<_>>();

    if text_fragments.is_empty() {
        None
    } else {
        Some(text_fragments.join(""))
    }
}

#[derive(Debug, Deserialize)]
struct OpenAiResponse {
    id: String,
    #[serde(default)]
    output_text: Option<String>,
    #[serde(default)]
    output: Vec<OpenAiOutputItem>,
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
        let body = client
            .build_request_body(ModelRequest {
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
            })
            .expect("request body should build");

        assert_eq!(body["model"], "gpt-5.4-mini");
        assert_eq!(body["parallel_tool_calls"], false);
        assert_eq!(body["tools"][0]["type"], "function");
        assert_eq!(body["tools"][0]["name"], "read_file");
        assert_eq!(body["input"][0]["role"], "system");
        assert_eq!(body["input"][1]["role"], "user");
    }

    #[test]
    fn openai_followup_request_uses_previous_response_id() {
        let client = OpenAiModelClient::new(OpenAiConfig {
            api_key: "test-key".to_owned(),
            model: "gpt-5.4-mini".to_owned(),
            base_url: "https://api.openai.com/v1".to_owned(),
        })
        .expect("client should build");
        client
            .response_ids_by_call_id
            .lock()
            .expect("response id map should be available")
            .insert("call_123".to_owned(), "resp_123".to_owned());

        let body = client
            .build_request_body(ModelRequest {
                messages: vec![
                    ModelMessage::User("Read src/lib.rs".to_owned()),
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
            })
            .expect("request body should build");

        assert_eq!(body["previous_response_id"], "resp_123");
        assert_eq!(body["input"][0]["type"], "function_call_output");
        assert_eq!(body["input"][0]["call_id"], "call_123");
        assert_eq!(body["input"][0]["output"], "1: fn main() {}");
        assert_eq!(
            body["input"]
                .as_array()
                .expect("input should be an array")
                .len(),
            1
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
