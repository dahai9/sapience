use super::super::{
    ModelEvent, ModelMessage, ModelRequest, ModelToolSpec, OpenAiConfig, OpenAiModelClient,
    OpenAiRequestError, OpenAiResponse, OpenAiStreamAction, OpenAiStreamState, is_retryable_status,
    model_message_to_openai_input, parse_sse_event, response_to_model_events, take_sse_event,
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
