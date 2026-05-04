//! Model client abstractions for sapience.

use std::collections::BTreeMap;
use std::env;
use std::time::Duration;

use anyhow::{Context, Result, anyhow, bail};
use async_trait::async_trait;
use reqwest::{Response, StatusCode};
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
    /// Previous Responses API response to continue from, when available.
    pub previous_response_id: Option<String>,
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
    /// A tool call produced by the model and returned as context for the next iteration.
    ToolCall(ToolCall),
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
    /// A provider response id that can be used to continue a tool loop.
    ResponseCreated(String),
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
                | ModelMessage::ToolCall(_)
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
    /// Optional reasoning effort for reasoning-capable models.
    pub reasoning_effort: Option<String>,
    /// Optional text verbosity for GPT-5 series models.
    pub text_verbosity: Option<String>,
}

impl OpenAiConfig {
    /// Creates the default provider configuration.
    #[must_use]
    pub fn with_defaults() -> Self {
        Self {
            api_key: String::new(),
            model: "gpt-5.4-mini".to_owned(),
            base_url: "https://api.openai.com/v1".to_owned(),
            reasoning_effort: None,
            text_verbosity: None,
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

        if let Ok(reasoning_effort) = env::var("OPENAI_REASONING_EFFORT") {
            self.reasoning_effort = Some(reasoning_effort);
        }

        if let Ok(text_verbosity) = env::var("OPENAI_TEXT_VERBOSITY") {
            self.text_verbosity = Some(text_verbosity);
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

        if let Some(reasoning_effort) = &self.reasoning_effort {
            validate_enum(
                "OPENAI_REASONING_EFFORT",
                reasoning_effort,
                &["none", "low", "medium", "high", "xhigh"],
            )?;
        }

        if let Some(text_verbosity) = &self.text_verbosity {
            validate_enum(
                "OPENAI_TEXT_VERBOSITY",
                text_verbosity,
                &["low", "medium", "high"],
            )?;
        }

        Ok(())
    }
}

fn validate_enum(name: &str, value: &str, allowed: &[&str]) -> Result<()> {
    if value.trim().is_empty() {
        bail!("{name} must not be empty");
    }
    if allowed.contains(&value) {
        return Ok(());
    }

    bail!("{name} must be one of: {}", allowed.join(", "))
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

        let mut body = serde_json::json!({
            "model": self.config.model,
            "input": request
                .messages
                .into_iter()
                .map(model_message_to_openai_input)
                .collect::<Vec<_>>(),
            "tools": tools,
            "parallel_tool_calls": false,
            "stream": true,
        });

        if let Some(previous_response_id) = request.previous_response_id {
            body["previous_response_id"] = serde_json::Value::String(previous_response_id);
        }

        if let Some(reasoning_effort) = &self.config.reasoning_effort {
            body["reasoning"] = serde_json::json!({
                "effort": reasoning_effort,
            });
        }

        if let Some(text_verbosity) = &self.config.text_verbosity {
            body["text"] = serde_json::json!({
                "verbosity": text_verbosity,
            });
        }

        body
    }

    async fn execute_stream_request_once(
        &self,
        body: &serde_json::Value,
    ) -> std::result::Result<Response, OpenAiRequestError> {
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

        if !status.is_success() {
            let body_text = response.text().await.map_err(|error| {
                OpenAiRequestError::new(
                    format!("failed to read OpenAI Responses API error body: {error}"),
                    error.is_timeout() || error.is_body(),
                )
            })?;

            return Err(OpenAiRequestError::new(
                format!("OpenAI Responses API returned {status}: {body_text}"),
                is_retryable_status(status),
            ));
        }

        Ok(response)
    }

    async fn execute_stream_request_with_retry(
        &self,
        body: &serde_json::Value,
    ) -> Result<Response> {
        let mut attempt_count: usize = 0;

        loop {
            attempt_count += 1;

            match self.execute_stream_request_once(body).await {
                Ok(response) => return Ok(response),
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
        let response = self.execute_stream_request_with_retry(&body).await?;

        let (sender, receiver) = mpsc::channel(16);
        tokio::spawn(async move {
            if let Err(error) = stream_openai_response(response, sender.clone()).await {
                let _ = sender.send(ModelEvent::Failed(error.to_string())).await;
            }
        });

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
        ModelMessage::ToolCall(call) => serde_json::json!({
            "type": "function_call",
            "call_id": call.id.0,
            "name": call.tool_name,
            "arguments": serde_json::to_string(&call.input)
                .expect("tool call input should serialize"),
            "status": "completed",
        }),
        ModelMessage::ToolResult(result) => serde_json::json!({
            "type": "function_call_output",
            "call_id": result.tool_call_id.0,
            "output": result.output_text,
        }),
    }
}

async fn stream_openai_response(
    mut response: Response,
    sender: mpsc::Sender<ModelEvent>,
) -> Result<()> {
    let mut buffer = Vec::new();
    let mut state = OpenAiStreamState::default();

    while let Some(chunk) = response
        .chunk()
        .await
        .context("failed to read OpenAI Responses API stream")?
    {
        buffer.extend_from_slice(&chunk);
        if process_sse_buffer(&mut buffer, &mut state, &sender).await? {
            return Ok(());
        }
    }

    if !buffer.is_empty() {
        let event = std::mem::take(&mut buffer);
        if process_sse_event_bytes(&event, &mut state, &sender).await? {
            return Ok(());
        }
    }

    if state.terminal_seen {
        Ok(())
    } else {
        bail!("OpenAI streaming response ended before a terminal event")
    }
}

async fn process_sse_buffer(
    buffer: &mut Vec<u8>,
    state: &mut OpenAiStreamState,
    sender: &mpsc::Sender<ModelEvent>,
) -> Result<bool> {
    while let Some(event) = take_sse_event(buffer) {
        if process_sse_event_bytes(&event, state, sender).await? {
            return Ok(true);
        }
    }

    Ok(false)
}

async fn process_sse_event_bytes(
    event: &[u8],
    state: &mut OpenAiStreamState,
    sender: &mpsc::Sender<ModelEvent>,
) -> Result<bool> {
    let Some(sse_event) = parse_sse_event(event)? else {
        return Ok(false);
    };

    let action = state.handle_event(&sse_event)?;
    let should_stop = matches!(action, OpenAiStreamAction::Stop(_));
    let events = match action {
        OpenAiStreamAction::Continue(events) | OpenAiStreamAction::Stop(events) => events,
    };

    for event in events {
        if sender.send(event).await.is_err() {
            return Ok(true);
        }
    }

    Ok(should_stop)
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

#[derive(Debug, Default)]
struct OpenAiStreamState {
    output_text: String,
    completed_output_text: Option<String>,
    function_calls: BTreeMap<usize, PendingFunctionCall>,
    terminal_seen: bool,
}

impl OpenAiStreamState {
    fn handle_event(&mut self, event: &SseEvent) -> Result<OpenAiStreamAction> {
        let payload: serde_json::Value = serde_json::from_str(&event.data)
            .with_context(|| format!("failed to parse OpenAI stream event data: {}", event.data))?;
        let event_type = payload
            .get("type")
            .and_then(serde_json::Value::as_str)
            .or(event.event.as_deref())
            .unwrap_or("unknown");

        match event_type {
            "response.created" => Ok(Self::handle_response_created(&payload)),
            "response.output_text.delta" => Ok(self.handle_output_text_delta(&payload)),
            "response.output_text.done" => {
                self.completed_output_text = string_field(&payload, "text");
                Ok(OpenAiStreamAction::Continue(Vec::new()))
            }
            "response.output_item.added" => {
                self.record_function_call_item(&payload);
                Ok(OpenAiStreamAction::Continue(Vec::new()))
            }
            "response.function_call_arguments.delta" => {
                self.record_function_call_arguments_delta(&payload);
                Ok(OpenAiStreamAction::Continue(Vec::new()))
            }
            "response.function_call_arguments.done" => self.handle_function_call_done(&payload),
            "response.output_item.done" => self.handle_output_item_done(&payload),
            "response.completed" => self.handle_response_completed(&payload),
            "response.failed" | "response.incomplete" => Ok(self.handle_response_failure(&payload)),
            "error" => Ok(OpenAiStreamAction::Stop(vec![ModelEvent::Failed(
                stream_error_message(&payload),
            )])),
            _ => Ok(OpenAiStreamAction::Continue(Vec::new())),
        }
    }

    fn handle_response_created(payload: &serde_json::Value) -> OpenAiStreamAction {
        let Some(response_id) = response_id_from_payload(payload) else {
            return OpenAiStreamAction::Continue(Vec::new());
        };

        OpenAiStreamAction::Continue(vec![ModelEvent::ResponseCreated(response_id)])
    }

    fn handle_output_text_delta(&mut self, payload: &serde_json::Value) -> OpenAiStreamAction {
        let Some(delta) = string_field(payload, "delta").filter(|delta| !delta.is_empty()) else {
            return OpenAiStreamAction::Continue(Vec::new());
        };

        self.output_text.push_str(&delta);
        OpenAiStreamAction::Continue(vec![ModelEvent::MessageDelta(delta)])
    }

    fn record_function_call_item(&mut self, payload: &serde_json::Value) {
        let Some(item) = payload
            .get("item")
            .filter(|item| is_function_call_item(item))
        else {
            return;
        };
        let Some(output_index) = output_index(payload) else {
            return;
        };

        self.function_calls
            .entry(output_index)
            .or_default()
            .merge_item(item);
    }

    fn record_function_call_arguments_delta(&mut self, payload: &serde_json::Value) {
        let Some(output_index) = output_index(payload) else {
            return;
        };
        let Some(delta) = string_field(payload, "delta") else {
            return;
        };

        self.function_calls
            .entry(output_index)
            .or_default()
            .arguments
            .push_str(&delta);
    }

    fn handle_function_call_done(
        &mut self,
        payload: &serde_json::Value,
    ) -> Result<OpenAiStreamAction> {
        self.terminal_seen = true;
        let output_index = output_index(payload).unwrap_or_default();
        let mut function_call = self
            .function_calls
            .remove(&output_index)
            .unwrap_or_default();

        if let Some(item) = payload.get("item") {
            function_call.merge_item(item);
        } else {
            function_call.merge_payload(payload);
        }

        Ok(OpenAiStreamAction::Stop(vec![
            function_call.into_model_event()?,
        ]))
    }

    fn handle_output_item_done(
        &mut self,
        payload: &serde_json::Value,
    ) -> Result<OpenAiStreamAction> {
        let Some(item) = payload
            .get("item")
            .filter(|item| is_function_call_item(item))
        else {
            return Ok(OpenAiStreamAction::Continue(Vec::new()));
        };
        let output_index = output_index(payload).unwrap_or_default();
        let mut function_call = self
            .function_calls
            .remove(&output_index)
            .unwrap_or_default();
        function_call.merge_item(item);
        self.terminal_seen = true;

        Ok(OpenAiStreamAction::Stop(vec![
            function_call.into_model_event()?,
        ]))
    }

    fn handle_response_completed(
        &mut self,
        payload: &serde_json::Value,
    ) -> Result<OpenAiStreamAction> {
        self.terminal_seen = true;

        if !self.output_text.is_empty() {
            return Ok(OpenAiStreamAction::Stop(vec![ModelEvent::Completed(
                self.output_text.clone(),
            )]));
        }

        if let Some(text) = self
            .completed_output_text
            .as_ref()
            .filter(|text| !text.is_empty())
        {
            return Ok(OpenAiStreamAction::Stop(vec![
                ModelEvent::MessageDelta(text.clone()),
                ModelEvent::Completed(text.clone()),
            ]));
        }

        if let Some(response) = payload.get("response") {
            let response = serde_json::from_value(response.clone())
                .context("failed to parse completed OpenAI stream response")?;
            return Ok(OpenAiStreamAction::Stop(response_to_model_events(
                response,
            )?));
        }

        Ok(OpenAiStreamAction::Stop(vec![ModelEvent::Failed(
            "OpenAI stream completed without text or tool calls".to_owned(),
        )]))
    }

    fn handle_response_failure(&mut self, payload: &serde_json::Value) -> OpenAiStreamAction {
        self.terminal_seen = true;

        let message = payload
            .get("response")
            .and_then(|response| serde_json::from_value::<OpenAiResponse>(response.clone()).ok())
            .map_or_else(
                || stream_error_message(payload),
                |response| response.empty_output_message(),
            );

        OpenAiStreamAction::Stop(vec![ModelEvent::Failed(message)])
    }
}

#[derive(Debug)]
enum OpenAiStreamAction {
    Continue(Vec<ModelEvent>),
    Stop(Vec<ModelEvent>),
}

#[derive(Debug, Default)]
struct PendingFunctionCall {
    call_id: Option<String>,
    name: Option<String>,
    arguments: String,
}

impl PendingFunctionCall {
    fn merge_item(&mut self, item: &serde_json::Value) {
        if self.call_id.is_none() {
            self.call_id = string_field(item, "call_id").or_else(|| string_field(item, "id"));
        }
        if self.name.is_none() {
            self.name = string_field(item, "name");
        }
        if self.arguments.is_empty()
            && let Some(arguments) = string_field(item, "arguments")
        {
            self.arguments = arguments;
        }
    }

    fn merge_payload(&mut self, payload: &serde_json::Value) {
        if self.call_id.is_none() {
            self.call_id = string_field(payload, "call_id")
                .or_else(|| string_field(payload, "item_id"))
                .or_else(|| string_field(payload, "id"));
        }
        if self.name.is_none() {
            self.name = string_field(payload, "name");
        }
        if self.arguments.is_empty()
            && let Some(arguments) = string_field(payload, "arguments")
        {
            self.arguments = arguments;
        }
    }

    fn into_model_event(self) -> Result<ModelEvent> {
        let call_id = self
            .call_id
            .filter(|call_id| !call_id.is_empty())
            .context("OpenAI function call stream did not include a call id")?;
        let name = self
            .name
            .filter(|name| !name.is_empty())
            .context("OpenAI function call stream did not include a function name")?;
        let arguments = if self.arguments.is_empty() {
            "{}"
        } else {
            self.arguments.as_str()
        };
        let input = serde_json::from_str(arguments)
            .with_context(|| format!("failed to parse OpenAI tool arguments for {name}"))?;

        Ok(ModelEvent::ToolCallRequested(ToolCall {
            id: ToolCallId(call_id),
            tool_name: name,
            input,
        }))
    }
}

#[derive(Debug, Eq, PartialEq)]
struct SseEvent {
    event: Option<String>,
    data: String,
}

fn take_sse_event(buffer: &mut Vec<u8>) -> Option<Vec<u8>> {
    let (start, end) = sse_delimiter(buffer)?;
    let event = buffer[..start].to_vec();
    buffer.drain(..end);
    Some(event)
}

fn sse_delimiter(buffer: &[u8]) -> Option<(usize, usize)> {
    let lf = find_subslice(buffer, b"\n\n").map(|start| (start, start + 2));
    let crlf = find_subslice(buffer, b"\r\n\r\n").map(|start| (start, start + 4));

    match (lf, crlf) {
        (Some(lf), Some(crlf)) => Some(if lf.0 < crlf.0 { lf } else { crlf }),
        (Some(lf), None) => Some(lf),
        (None, Some(crlf)) => Some(crlf),
        (None, None) => None,
    }
}

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack
        .windows(needle.len())
        .position(|window| window == needle)
}

fn parse_sse_event(event: &[u8]) -> Result<Option<SseEvent>> {
    let event = std::str::from_utf8(event).context("failed to decode OpenAI SSE event")?;
    let mut event_name = None;
    let mut data_lines = Vec::new();

    for line in event.lines() {
        if line.is_empty() || line.starts_with(':') {
            continue;
        }

        if let Some(value) = line.strip_prefix("event:") {
            event_name = Some(trim_sse_value(value).to_owned());
        } else if let Some(value) = line.strip_prefix("data:") {
            data_lines.push(trim_sse_value(value));
        }
    }

    if data_lines.is_empty() {
        return Ok(None);
    }

    let data = data_lines.join("\n");
    if data == "[DONE]" {
        return Ok(None);
    }

    Ok(Some(SseEvent {
        event: event_name,
        data,
    }))
}

fn trim_sse_value(value: &str) -> &str {
    value.strip_prefix(' ').unwrap_or(value)
}

fn string_field(value: &serde_json::Value, field: &str) -> Option<String> {
    value
        .get(field)
        .and_then(serde_json::Value::as_str)
        .map(str::to_owned)
}

fn output_index(value: &serde_json::Value) -> Option<usize> {
    value
        .get("output_index")
        .and_then(serde_json::Value::as_u64)
        .and_then(|index| usize::try_from(index).ok())
}

fn response_id_from_payload(value: &serde_json::Value) -> Option<String> {
    value
        .get("response")
        .and_then(|response| response.get("id"))
        .and_then(serde_json::Value::as_str)
        .map(str::to_owned)
}

fn is_function_call_item(item: &serde_json::Value) -> bool {
    item.get("type")
        .and_then(serde_json::Value::as_str)
        .is_some_and(|item_type| item_type == "function_call")
}

fn stream_error_message(payload: &serde_json::Value) -> String {
    if let Some(message) = payload
        .get("error")
        .and_then(|error| error.get("message"))
        .and_then(serde_json::Value::as_str)
    {
        return message.to_owned();
    }

    payload
        .get("message")
        .and_then(serde_json::Value::as_str)
        .map_or_else(|| format!("OpenAI stream failed: {payload}"), str::to_owned)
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
        OpenAiRequestError, OpenAiResponse, OpenAiStreamAction, OpenAiStreamState,
        is_retryable_status, model_message_to_openai_input, parse_sse_event,
        response_to_model_events, take_sse_event,
    };
    use reqwest::StatusCode;
    use sapience_protocol::{ToolCall, ToolCallId, ToolCallResult};

    fn model_events_from_sse_text(input: &str) -> Vec<ModelEvent> {
        let mut buffer = input.as_bytes().to_vec();
        let mut state = OpenAiStreamState::default();
        let mut events = Vec::new();

        while let Some(event) = take_sse_event(&mut buffer) {
            let Some(event) = parse_sse_event(&event).expect("SSE event should parse") else {
                continue;
            };
            let action = state
                .handle_event(&event)
                .expect("OpenAI stream event should parse");
            let should_stop = matches!(action, OpenAiStreamAction::Stop(_));
            match action {
                OpenAiStreamAction::Continue(new_events) | OpenAiStreamAction::Stop(new_events) => {
                    events.extend(new_events);
                }
            }
            if should_stop {
                break;
            }
        }

        events
    }

    #[test]
    fn openai_request_body_uses_function_tools_and_outputs() {
        let client = OpenAiModelClient::new(OpenAiConfig {
            api_key: "test-key".to_owned(),
            model: "gpt-5.4-mini".to_owned(),
            base_url: "https://api.openai.com/v1".to_owned(),
            ..OpenAiConfig::with_defaults()
        })
        .expect("client should build");
        let body = client.build_request_body(ModelRequest {
            messages: vec![
                ModelMessage::System("You are a coding agent.".to_owned()),
                ModelMessage::User("Read src/lib.rs".to_owned()),
            ],
            previous_response_id: None,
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
        assert_eq!(body["stream"], true);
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
            ..OpenAiConfig::with_defaults()
        })
        .expect("client should build");

        let body = client.build_request_body(ModelRequest {
            messages: vec![
                ModelMessage::System("You are a coding agent.".to_owned()),
                ModelMessage::User("Read src/lib.rs".to_owned()),
                ModelMessage::Assistant("I'll inspect the file first.".to_owned()),
                ModelMessage::ToolCall(ToolCall {
                    id: ToolCallId("call_123".to_owned()),
                    tool_name: "read_file".to_owned(),
                    input: serde_json::json!({ "path": "src/lib.rs" }),
                }),
                ModelMessage::ToolResult(ToolCallResult {
                    tool_call_id: ToolCallId("call_123".to_owned()),
                    tool_name: "read_file".to_owned(),
                    success: true,
                    output_text: "1: fn main() {}".to_owned(),
                    metadata: serde_json::json!({ "path": "src/lib.rs" }),
                }),
            ],
            previous_response_id: None,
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
        assert_eq!(body["input"][3]["type"], "function_call");
        assert_eq!(body["input"][3]["call_id"], "call_123");
        assert_eq!(body["input"][3]["name"], "read_file");
        assert_eq!(body["input"][3]["arguments"], r#"{"path":"src/lib.rs"}"#);
        assert_eq!(body["input"][4]["type"], "function_call_output");
        assert_eq!(body["input"][4]["call_id"], "call_123");
        assert_eq!(body["input"][4]["output"], "1: fn main() {}");
        assert_eq!(
            body["input"]
                .as_array()
                .expect("input should be an array")
                .len(),
            5
        );
    }

    #[test]
    fn openai_request_body_can_continue_previous_response() {
        let client = OpenAiModelClient::new(OpenAiConfig {
            api_key: "test-key".to_owned(),
            model: "gpt-5.4-mini".to_owned(),
            base_url: "https://api.openai.com/v1".to_owned(),
            ..OpenAiConfig::with_defaults()
        })
        .expect("client should build");

        let body = client.build_request_body(ModelRequest {
            messages: vec![ModelMessage::ToolResult(ToolCallResult {
                tool_call_id: ToolCallId("call_123".to_owned()),
                tool_name: "read_file".to_owned(),
                success: true,
                output_text: "1: fn main() {}".to_owned(),
                metadata: serde_json::json!({ "path": "src/lib.rs" }),
            })],
            previous_response_id: Some("resp_123".to_owned()),
            available_tools: Vec::new(),
        });

        assert_eq!(body["previous_response_id"], "resp_123");
        assert_eq!(
            body["input"]
                .as_array()
                .expect("input should be an array")
                .len(),
            1
        );
        assert_eq!(body["input"][0]["type"], "function_call_output");
    }

    #[test]
    fn openai_request_body_includes_reasoning_and_verbosity_when_configured() {
        let client = OpenAiModelClient::new(OpenAiConfig {
            api_key: "test-key".to_owned(),
            model: "gpt-5.5".to_owned(),
            base_url: "https://api.openai.com/v1".to_owned(),
            reasoning_effort: Some("xhigh".to_owned()),
            text_verbosity: Some("low".to_owned()),
        })
        .expect("client should build");

        let body = client.build_request_body(ModelRequest {
            messages: vec![ModelMessage::User("fix the bug".to_owned())],
            previous_response_id: None,
            available_tools: Vec::new(),
        });

        assert_eq!(body["reasoning"]["effort"], "xhigh");
        assert_eq!(body["text"]["verbosity"], "low");
    }

    #[test]
    fn openai_config_rejects_invalid_reasoning_and_verbosity() {
        let invalid_reasoning = OpenAiConfig {
            api_key: "test-key".to_owned(),
            model: "gpt-5.5".to_owned(),
            base_url: "https://api.openai.com/v1".to_owned(),
            reasoning_effort: Some("maximum".to_owned()),
            text_verbosity: None,
        };
        assert!(
            invalid_reasoning
                .validate()
                .expect_err("invalid reasoning effort should fail")
                .to_string()
                .contains("OPENAI_REASONING_EFFORT")
        );

        let invalid_verbosity = OpenAiConfig {
            api_key: "test-key".to_owned(),
            model: "gpt-5.5".to_owned(),
            base_url: "https://api.openai.com/v1".to_owned(),
            reasoning_effort: None,
            text_verbosity: Some("chatty".to_owned()),
        };
        assert!(
            invalid_verbosity
                .validate()
                .expect_err("invalid verbosity should fail")
                .to_string()
                .contains("OPENAI_TEXT_VERBOSITY")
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
    fn stream_events_parse_text_deltas() {
        let events = model_events_from_sse_text(
            r#"event: response.output_text.delta
data: {"type":"response.output_text.delta","delta":"Hi"}

event: response.output_text.delta
data: {"type":"response.output_text.delta","delta":" there"}

event: response.completed
data: {"type":"response.completed","response":{"status":"completed","output":[]}}

"#,
        );

        assert_eq!(
            events,
            vec![
                ModelEvent::MessageDelta("Hi".to_owned()),
                ModelEvent::MessageDelta(" there".to_owned()),
                ModelEvent::Completed("Hi there".to_owned()),
            ]
        );
    }

    #[test]
    fn stream_events_parse_response_created_id() {
        let events = model_events_from_sse_text(
            r#"event: response.created
data: {"type":"response.created","response":{"id":"resp_123","status":"in_progress"}}

event: response.output_text.delta
data: {"type":"response.output_text.delta","delta":"Hi"}

event: response.completed
data: {"type":"response.completed","response":{"status":"completed","output":[]}}

"#,
        );

        assert_eq!(
            events,
            vec![
                ModelEvent::ResponseCreated("resp_123".to_owned()),
                ModelEvent::MessageDelta("Hi".to_owned()),
                ModelEvent::Completed("Hi".to_owned()),
            ]
        );
    }

    #[test]
    fn stream_events_parse_function_call_arguments() {
        let events = model_events_from_sse_text(
            r#"event: response.output_item.added
data: {"type":"response.output_item.added","output_index":0,"item":{"id":"fc_123","type":"function_call","call_id":"call_123","name":"open","arguments":""}}

event: response.function_call_arguments.delta
data: {"type":"response.function_call_arguments.delta","output_index":0,"delta":"{\"path\""}

event: response.function_call_arguments.delta
data: {"type":"response.function_call_arguments.delta","output_index":0,"delta":":\"src/lib.rs\"}"}

event: response.function_call_arguments.done
data: {"type":"response.function_call_arguments.done","output_index":0,"item":{"id":"fc_123","type":"function_call","call_id":"call_123","name":"open","arguments":"{\"path\":\"src/lib.rs\"}"}}

"#,
        );

        assert_eq!(
            events,
            vec![ModelEvent::ToolCallRequested(sapience_protocol::ToolCall {
                id: sapience_protocol::ToolCallId("call_123".to_owned()),
                tool_name: "open".to_owned(),
                input: serde_json::json!({
                    "path": "src/lib.rs",
                }),
            })]
        );
    }

    #[test]
    fn stream_events_fall_back_to_completed_response_output() {
        let events = model_events_from_sse_text(
            r#"event: response.completed
data: {"type":"response.completed","response":{"status":"completed","output_text":"Final answer."}}

"#,
        );

        assert_eq!(
            events,
            vec![
                ModelEvent::MessageDelta("Final answer.".to_owned()),
                ModelEvent::Completed("Final answer.".to_owned()),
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
