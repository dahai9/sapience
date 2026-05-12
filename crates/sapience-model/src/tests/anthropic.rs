use super::super::{
    AnthropicConfig, AnthropicModelClient, AnthropicRequestError, AnthropicStreamAction,
    AnthropicStreamState, ModelEvent, ModelMessage, ModelRequest, ModelToolSpec, parse_sse_event,
    take_sse_event,
};
use sapience_protocol::{ToolCall, ToolCallId, ToolCallResult};

fn anthropic_model_events_from_sse_text(input: &str) -> Vec<ModelEvent> {
    let mut buffer = input.as_bytes().to_vec();
    let mut state = AnthropicStreamState::default();
    let mut events = Vec::new();

    while let Some(event) = take_sse_event(&mut buffer) {
        let Some(event) = parse_sse_event(&event).expect("SSE event should parse") else {
            continue;
        };
        let action = state
            .handle_event(&event)
            .expect("Anthropic stream event should parse");
        let should_stop = matches!(action, AnthropicStreamAction::Stop(_));
        match action {
            AnthropicStreamAction::Continue(new_events)
            | AnthropicStreamAction::Stop(new_events) => {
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
fn anthropic_request_body_maps_system_and_messages() {
    let client = AnthropicModelClient::new(AnthropicConfig {
        api_key: "test-key".to_owned(),
        model: "claude-sonnet-4-20250514".to_owned(),
        base_url: "https://api.anthropic.com".to_owned(),
        max_tokens: 4096,
    })
    .expect("client should build");

    let body = client.build_request_body(ModelRequest {
        messages: vec![
            ModelMessage::System("You are a coding agent.".to_owned()),
            ModelMessage::User("Read src/lib.rs".to_owned()),
            ModelMessage::Assistant("I'll inspect the file.".to_owned()),
        ],
        previous_response_id: None,
        available_tools: vec![ModelToolSpec {
            name: "read_file".to_owned(),
            description: "Read a file".to_owned(),
            input_schema: serde_json::json!({
                "type": "object",
                "properties": { "path": { "type": "string" } },
                "required": ["path"],
            }),
        }],
    });

    assert_eq!(body["model"], "claude-sonnet-4-20250514");
    assert_eq!(body["max_tokens"], 4096);
    assert_eq!(body["stream"], true);
    assert_eq!(body["system"][0]["type"], "text");
    assert_eq!(body["system"][0]["text"], "You are a coding agent.");
    assert_eq!(body["messages"][0]["role"], "user");
    assert_eq!(body["messages"][0]["content"], "Read src/lib.rs");
    assert_eq!(body["messages"][1]["role"], "assistant");
    assert_eq!(body["messages"][1]["content"], "I'll inspect the file.");
    assert_eq!(body["tools"][0]["name"], "read_file");
    assert!(body["tools"][0]["input_schema"].is_object());
}

#[test]
fn anthropic_request_body_maps_tool_calls_and_results() {
    let client = AnthropicModelClient::new(AnthropicConfig {
        api_key: "test-key".to_owned(),
        model: "claude-sonnet-4-20250514".to_owned(),
        base_url: "https://api.anthropic.com".to_owned(),
        max_tokens: 4096,
    })
    .expect("client should build");

    let body = client.build_request_body(ModelRequest {
        messages: vec![
            ModelMessage::ToolCall(ToolCall {
                id: ToolCallId("toolu_abc".to_owned()),
                tool_name: "read_file".to_owned(),
                input: serde_json::json!({ "path": "src/lib.rs" }),
            }),
            ModelMessage::ToolResult(ToolCallResult {
                tool_call_id: ToolCallId("toolu_abc".to_owned()),
                tool_name: "read_file".to_owned(),
                success: true,
                output_text: "1: fn main() {}".to_owned(),
                metadata: serde_json::json!({}),
            }),
        ],
        previous_response_id: None,
        available_tools: Vec::new(),
    });

    assert_eq!(body["messages"][0]["role"], "assistant");
    assert_eq!(body["messages"][0]["content"][0]["type"], "tool_use");
    assert_eq!(body["messages"][0]["content"][0]["id"], "toolu_abc");
    assert_eq!(body["messages"][0]["content"][0]["name"], "read_file");
    assert_eq!(
        body["messages"][0]["content"][0]["input"]["path"],
        "src/lib.rs"
    );
    assert_eq!(body["messages"][1]["role"], "user");
    assert_eq!(body["messages"][1]["content"][0]["type"], "tool_result");
    assert_eq!(
        body["messages"][1]["content"][0]["tool_use_id"],
        "toolu_abc"
    );
    assert_eq!(
        body["messages"][1]["content"][0]["content"],
        "1: fn main() {}"
    );
}

#[test]
fn anthropic_request_body_omits_system_when_absent() {
    let client = AnthropicModelClient::new(AnthropicConfig {
        api_key: "test-key".to_owned(),
        model: "claude-sonnet-4-20250514".to_owned(),
        base_url: "https://api.anthropic.com".to_owned(),
        max_tokens: 4096,
    })
    .expect("client should build");

    let body = client.build_request_body(ModelRequest {
        messages: vec![ModelMessage::User("hello".to_owned())],
        previous_response_id: None,
        available_tools: Vec::new(),
    });

    assert!(body.get("system").is_none());
    assert!(body.get("tools").is_none());
}

#[test]
fn anthropic_stream_events_parse_text_deltas() {
    let events = anthropic_model_events_from_sse_text(
        r#"event: message_start
data: {"type":"message_start","message":{"id":"msg_123","type":"message","role":"assistant","model":"claude-sonnet-4-20250514","content":[],"stop_reason":null,"stop_sequence":null}}

event: content_block_start
data: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}

event: content_block_delta
data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Hello"}}

event: content_block_delta
data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":" world"}}

event: content_block_stop
data: {"type":"content_block_stop","index":0}

event: message_delta
data: {"type":"message_delta","delta":{"stop_reason":"end_turn","stop_sequence":null}}

event: message_stop
data: {"type":"message_stop"}

"#,
    );

    assert_eq!(
        events,
        vec![
            ModelEvent::MessageDelta("Hello".to_owned()),
            ModelEvent::MessageDelta(" world".to_owned()),
            ModelEvent::Completed("Hello world".to_owned()),
        ]
    );
}

#[test]
fn anthropic_stream_events_report_max_tokens_as_failure() {
    let events = anthropic_model_events_from_sse_text(
        r#"event: content_block_start
data: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}

event: content_block_delta
data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Partial"}}

event: message_delta
data: {"type":"message_delta","delta":{"stop_reason":"max_tokens","stop_sequence":null}}

event: message_stop
data: {"type":"message_stop"}

"#,
    );

    assert_eq!(
        events,
        vec![
            ModelEvent::MessageDelta("Partial".to_owned()),
            ModelEvent::Failed(
                "Anthropic response stopped because max_tokens was reached before the turn completed"
                    .to_owned()
            ),
        ]
    );
}

#[test]
fn anthropic_stream_events_parse_tool_use() {
    let events = anthropic_model_events_from_sse_text(
        r#"event: message_start
data: {"type":"message_start","message":{"id":"msg_456","type":"message","role":"assistant","model":"claude-sonnet-4-20250514","content":[],"stop_reason":null,"stop_sequence":null}}

event: content_block_start
data: {"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"toolu_abc","name":"read_file","input":{}}}

event: content_block_delta
data: {"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":"{\"path\":"}}

event: content_block_delta
data: {"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":"\"src/lib.rs\"}"}}

event: content_block_stop
data: {"type":"content_block_stop","index":0}

"#,
    );

    assert_eq!(
        events,
        vec![ModelEvent::ToolCallRequested(ToolCall {
            id: ToolCallId("toolu_abc".to_owned()),
            tool_name: "read_file".to_owned(),
            input: serde_json::json!({ "path": "src/lib.rs" }),
        }),]
    );
}

#[test]
fn anthropic_stream_events_parse_error() {
    let events = anthropic_model_events_from_sse_text(
        r#"event: error
data: {"type":"error","error":{"type":"overloaded_error","message":"Overloaded"}}

"#,
    );

    assert_eq!(events, vec![ModelEvent::Failed("Overloaded".to_owned())]);
}

#[test]
fn anthropic_config_validates_required_fields() {
    let empty_key = AnthropicConfig {
        api_key: String::new(),
        model: "claude-sonnet-4-20250514".to_owned(),
        base_url: "https://api.anthropic.com".to_owned(),
        max_tokens: 4096,
    };
    assert!(
        empty_key
            .validate()
            .expect_err("empty key should fail")
            .to_string()
            .contains("ANTHROPIC_API_KEY")
    );

    let empty_model = AnthropicConfig {
        api_key: "sk-key".to_owned(),
        model: String::new(),
        base_url: "https://api.anthropic.com".to_owned(),
        max_tokens: 4096,
    };
    assert!(
        empty_model
            .validate()
            .expect_err("empty model should fail")
            .to_string()
            .contains("ANTHROPIC_MODEL")
    );
}

#[test]
fn anthropic_retryable_errors_report_attempt_count() {
    let error = AnthropicRequestError::new(
        "Anthropic Messages API returned 504 Gateway Timeout".to_owned(),
        true,
    )
    .into_anyhow(6);

    assert_eq!(
        error.to_string(),
        "Anthropic Messages API returned 504 Gateway Timeout after 6 attempts"
    );
}
