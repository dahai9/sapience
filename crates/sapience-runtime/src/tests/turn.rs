use std::fs;
use std::sync::Mutex;

use anyhow::{Result, anyhow};
use async_trait::async_trait;
use sapience_model::{ModelClient, ModelEvent, ModelMessage, ModelRequest};
use sapience_protocol::{ToolCall, ToolCallId, TurnEvent};
use sapience_tools::{ReadFileTool, ToolRegistry};
use tempfile::tempdir;
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;

use super::common::{ScriptedModelClient, collect_events};
use crate::{Runtime, RuntimeOptions};

#[derive(Debug)]
struct FailingSecondStreamModelClient {
    requests: Mutex<Vec<ModelRequest>>,
}

#[async_trait]
impl ModelClient for FailingSecondStreamModelClient {
    async fn stream(&self, request: ModelRequest) -> Result<ReceiverStream<ModelEvent>> {
        let request_count = {
            let mut requests = self
                .requests
                .lock()
                .expect("requests lock should be available");
            requests.push(request);
            requests.len()
        };

        if request_count == 1 {
            let (sender, receiver) = mpsc::channel(8);
            sender
                .send(ModelEvent::ToolCallRequested(ToolCall {
                    id: ToolCallId("call_openai_1".to_owned()),
                    tool_name: "read_file".to_owned(),
                    input: serde_json::json!({ "path": "notes.txt" }),
                }))
                .await
                .expect("model event receiver should stay open");
            drop(sender);
            Ok(ReceiverStream::new(receiver))
        } else {
            Err(anyhow!("simulated provider failure"))
        }
    }
}

#[tokio::test]
async fn runtime_streams_message_only_turns() {
    let tempdir = tempdir().expect("tempdir should be created");
    let runtime = Runtime::new(
        ScriptedModelClient::new(vec![vec![
            ModelEvent::MessageDelta("thinking".to_owned()),
            ModelEvent::Completed("done".to_owned()),
        ]]),
        ToolRegistry::new(),
        tempdir.path().to_path_buf(),
    );

    let events = collect_events(&runtime).await;

    assert!(matches!(events[0], TurnEvent::TurnStarted { .. }));
    assert_eq!(
        events[1],
        TurnEvent::PromptBuilt {
            turn_id: sapience_protocol::TurnId("turn-1".to_owned()),
            message_count: 2,
            available_tool_count: 0,
            project_instruction_path: None,
        }
    );
    assert_eq!(
        events[2],
        TurnEvent::MessageDelta {
            turn_id: sapience_protocol::TurnId("turn-1".to_owned()),
            delta: "thinking".to_owned(),
        }
    );
    assert_eq!(
        events[3],
        TurnEvent::TurnCompleted {
            turn_id: sapience_protocol::TurnId("turn-1".to_owned()),
            output: "done".to_owned(),
        }
    );
}

#[tokio::test]
async fn runtime_handles_single_tool_turns() {
    let tempdir = tempdir().expect("tempdir should be created");
    fs::write(tempdir.path().join("notes.txt"), "hello\nworld\n")
        .expect("fixture should be written");
    let model = ScriptedModelClient::new(vec![
        vec![ModelEvent::ToolCallRequested(ToolCall {
            id: ToolCallId("call_openai_1".to_owned()),
            tool_name: "read_file".to_owned(),
            input: serde_json::json!({ "path": "notes.txt" }),
        })],
        vec![ModelEvent::Completed("summarized".to_owned())],
    ]);
    let mut tools = ToolRegistry::new();
    tools.register(ReadFileTool);
    let runtime = Runtime::new(model, tools, tempdir.path().to_path_buf());

    let events = collect_events(&runtime).await;

    assert!(matches!(events[0], TurnEvent::TurnStarted { .. }));
    assert_eq!(
        events[1],
        TurnEvent::PromptBuilt {
            turn_id: sapience_protocol::TurnId("turn-1".to_owned()),
            message_count: 2,
            available_tool_count: 1,
            project_instruction_path: None,
        }
    );
    assert_eq!(
        events[2],
        TurnEvent::ToolCallRequested {
            turn_id: sapience_protocol::TurnId("turn-1".to_owned()),
            call: ToolCall {
                id: ToolCallId("call_openai_1".to_owned()),
                tool_name: "read_file".to_owned(),
                input: serde_json::json!({ "path": "notes.txt" }),
            },
        }
    );
    assert!(matches!(events[3], TurnEvent::ToolCallStarted { .. }));
    assert!(matches!(events[4], TurnEvent::ToolCallFinished { .. }));
    assert_eq!(
        events[5],
        TurnEvent::PromptBuilt {
            turn_id: sapience_protocol::TurnId("turn-1".to_owned()),
            message_count: 4,
            available_tool_count: 1,
            project_instruction_path: None,
        }
    );
    assert_eq!(
        events[6],
        TurnEvent::TurnCompleted {
            turn_id: sapience_protocol::TurnId("turn-1".to_owned()),
            output: "summarized".to_owned(),
        }
    );

    let requests = runtime.model_client.requests();
    assert_eq!(requests.len(), 2);
    assert!(matches!(
        requests[0].messages.as_slice(),
        [ModelMessage::System(_), ModelMessage::User(prompt)] if prompt == "inspect project"
    ));
    assert!(matches!(
        requests[1].messages.as_slice(),
        [
            ModelMessage::System(_),
            ModelMessage::User(_),
            ModelMessage::ToolCall(call),
            ModelMessage::ToolResult(result),
        ] if call.tool_name == "read_file"
                && call.id.0 == "call_openai_1"
                && call.input == serde_json::json!({ "path": "notes.txt" })
                && result.tool_name == "read_file"
                && result.tool_call_id.0 == "call_openai_1"
                && result.output_text == "1: hello\n2: world"
    ));
}

#[tokio::test]
async fn runtime_logs_each_model_request_when_configured() {
    let tempdir = tempdir().expect("tempdir should be created");
    let log_path = tempdir.path().join("requests.jsonl");
    fs::write(tempdir.path().join("notes.txt"), "hello\nworld\n")
        .expect("fixture should be written");
    let model = ScriptedModelClient::new(vec![
        vec![ModelEvent::ToolCallRequested(ToolCall {
            id: ToolCallId("call_openai_1".to_owned()),
            tool_name: "read_file".to_owned(),
            input: serde_json::json!({ "path": "notes.txt" }),
        })],
        vec![ModelEvent::Completed("summarized".to_owned())],
    ]);
    let mut tools = ToolRegistry::new();
    tools.register(ReadFileTool);
    let runtime = Runtime::new_with_options(
        model,
        tools,
        tempdir.path().to_path_buf(),
        RuntimeOptions {
            base_instruction: None,
            request_log_path: Some(log_path.clone()),
            max_model_iterations: None,
        },
    );

    let _ = collect_events(&runtime).await;

    let log = fs::read_to_string(log_path).expect("request log should be written");
    let entries = log
        .split("\n\n")
        .filter(|entry| !entry.trim().is_empty())
        .map(|entry| serde_json::from_str::<serde_json::Value>(entry).expect("valid json"))
        .collect::<Vec<_>>();
    assert_eq!(entries.len(), 2);
    assert_eq!(entries[0]["turn_id"], "turn-1");
    assert_eq!(entries[0]["messages"][1]["role"], "user");
    assert_eq!(entries[0]["messages"][1]["content"], "inspect project");
    assert_eq!(entries[1]["message_count"], 4);
    assert_eq!(entries[1]["messages"][2]["type"], "function_call");
    assert_eq!(entries[1]["messages"][3]["type"], "function_call_output");
    assert_eq!(entries[1]["messages"][3]["content"], "1: hello\n2: world");
}

#[tokio::test]
async fn runtime_continues_tool_loop_with_previous_response_id() {
    let tempdir = tempdir().expect("tempdir should be created");
    fs::write(tempdir.path().join("notes.txt"), "hello\nworld\n")
        .expect("fixture should be written");
    let model = ScriptedModelClient::new(vec![
        vec![
            ModelEvent::ResponseCreated("resp_123".to_owned()),
            ModelEvent::ToolCallRequested(ToolCall {
                id: ToolCallId("call_openai_1".to_owned()),
                tool_name: "read_file".to_owned(),
                input: serde_json::json!({ "path": "notes.txt" }),
            }),
        ],
        vec![ModelEvent::Completed("summarized".to_owned())],
    ]);
    let mut tools = ToolRegistry::new();
    tools.register(ReadFileTool);
    let runtime = Runtime::new(model, tools, tempdir.path().to_path_buf());

    let events = collect_events(&runtime).await;

    assert_eq!(
        events[5],
        TurnEvent::PromptBuilt {
            turn_id: sapience_protocol::TurnId("turn-1".to_owned()),
            message_count: 1,
            available_tool_count: 1,
            project_instruction_path: None,
        }
    );

    let requests = runtime.model_client.requests();
    assert_eq!(requests.len(), 2);
    assert_eq!(
        requests[1].previous_response_id.as_deref(),
        Some("resp_123")
    );
    assert!(matches!(
        requests[1].messages.as_slice(),
        [ModelMessage::ToolResult(result)]
            if result.tool_name == "read_file"
                && result.tool_call_id.0 == "call_openai_1"
                && result.output_text == "1: hello\n2: world"
    ));
}

#[tokio::test]
async fn runtime_fails_when_model_iteration_limit_is_exceeded() {
    let tempdir = tempdir().expect("tempdir should be created");
    fs::write(tempdir.path().join("notes.txt"), "hello\nworld\n")
        .expect("fixture should be written");
    let model = ScriptedModelClient::new(vec![
        vec![ModelEvent::ToolCallRequested(ToolCall {
            id: ToolCallId("call_openai_1".to_owned()),
            tool_name: "read_file".to_owned(),
            input: serde_json::json!({ "path": "notes.txt" }),
        })],
        vec![ModelEvent::Completed("should not be requested".to_owned())],
    ]);
    let mut tools = ToolRegistry::new();
    tools.register(ReadFileTool);
    let runtime = Runtime::new_with_options(
        model,
        tools,
        tempdir.path().to_path_buf(),
        RuntimeOptions {
            base_instruction: None,
            request_log_path: None,
            max_model_iterations: Some(1),
        },
    );

    let events = collect_events(&runtime).await;

    assert!(matches!(
        events.last(),
        Some(TurnEvent::TurnFailed { message, .. })
            if message == "maximum model iterations exceeded after 1 requests"
    ));
    assert_eq!(runtime.model_client.requests().len(), 1);
}

#[tokio::test]
async fn runtime_preserves_assistant_messages_before_tool_calls() {
    let tempdir = tempdir().expect("tempdir should be created");
    fs::write(tempdir.path().join("notes.txt"), "hello\nworld\n")
        .expect("fixture should be written");
    let model = ScriptedModelClient::new(vec![
        vec![
            ModelEvent::MessageDelta("I'll read the file first.".to_owned()),
            ModelEvent::ToolCallRequested(ToolCall {
                id: ToolCallId("call_openai_1".to_owned()),
                tool_name: "read_file".to_owned(),
                input: serde_json::json!({ "path": "notes.txt" }),
            }),
        ],
        vec![ModelEvent::Completed("summarized".to_owned())],
    ]);
    let mut tools = ToolRegistry::new();
    tools.register(ReadFileTool);
    let runtime = Runtime::new(model, tools, tempdir.path().to_path_buf());

    let events = collect_events(&runtime).await;

    assert!(matches!(events[0], TurnEvent::TurnStarted { .. }));
    assert_eq!(
        events[1],
        TurnEvent::PromptBuilt {
            turn_id: sapience_protocol::TurnId("turn-1".to_owned()),
            message_count: 2,
            available_tool_count: 1,
            project_instruction_path: None,
        }
    );
    assert_eq!(
        events[2],
        TurnEvent::MessageDelta {
            turn_id: sapience_protocol::TurnId("turn-1".to_owned()),
            delta: "I'll read the file first.".to_owned(),
        }
    );
    assert!(matches!(events[3], TurnEvent::ToolCallRequested { .. }));
    assert!(matches!(events[4], TurnEvent::ToolCallStarted { .. }));
    assert!(matches!(events[5], TurnEvent::ToolCallFinished { .. }));
    assert_eq!(
        events[6],
        TurnEvent::PromptBuilt {
            turn_id: sapience_protocol::TurnId("turn-1".to_owned()),
            message_count: 5,
            available_tool_count: 1,
            project_instruction_path: None,
        }
    );
    assert!(matches!(events[7], TurnEvent::TurnCompleted { .. }));

    let requests = runtime.model_client.requests();
    assert_eq!(requests.len(), 2);
    assert!(matches!(
        requests[1].messages.as_slice(),
        [
            ModelMessage::System(_),
            ModelMessage::User(_),
            ModelMessage::Assistant(assistant),
            ModelMessage::ToolCall(call),
            ModelMessage::ToolResult(result)
        ] if assistant == "I'll read the file first."
            && call.tool_name == "read_file"
            && call.id.0 == "call_openai_1"
            && call.input == serde_json::json!({ "path": "notes.txt" })
            && result.tool_name == "read_file"
            && result.tool_call_id.0 == "call_openai_1"
            && result.output_text == "1: hello\n2: world"
    ));
}

#[tokio::test]
async fn runtime_returns_tool_errors_to_model() {
    let tempdir = tempdir().expect("tempdir should be created");
    let model = ScriptedModelClient::new(vec![
        vec![ModelEvent::ToolCallRequested(ToolCall {
            id: ToolCallId("call_openai_1".to_owned()),
            tool_name: "read_file".to_owned(),
            input: serde_json::json!({ "path": "missing.txt" }),
        })],
        vec![ModelEvent::Completed("recovered".to_owned())],
    ]);
    let mut tools = ToolRegistry::new();
    tools.register(ReadFileTool);
    let runtime = Runtime::new(model, tools, tempdir.path().to_path_buf());

    let events = collect_events(&runtime).await;

    assert!(matches!(events[0], TurnEvent::TurnStarted { .. }));
    assert!(matches!(events[1], TurnEvent::PromptBuilt { .. }));
    assert!(matches!(events[2], TurnEvent::ToolCallRequested { .. }));
    assert!(matches!(events[3], TurnEvent::ToolCallStarted { .. }));
    assert!(matches!(
        &events[4],
        TurnEvent::ToolCallFinished { result, .. }
            if !result.success
                && result.tool_name == "read_file"
                && result.output_text.contains("path does not exist")
    ));
    assert!(matches!(events[5], TurnEvent::PromptBuilt { .. }));
    assert_eq!(
        events[6],
        TurnEvent::TurnCompleted {
            turn_id: sapience_protocol::TurnId("turn-1".to_owned()),
            output: "recovered".to_owned(),
        }
    );

    let requests = runtime.model_client.requests();
    assert_eq!(requests.len(), 2);
    assert!(matches!(
        requests[1].messages.as_slice(),
        [
            ModelMessage::System(_),
            ModelMessage::User(_),
            ModelMessage::ToolCall(call),
            ModelMessage::ToolResult(result),
        ] if call.tool_name == "read_file"
            && call.id.0 == "call_openai_1"
            && call.input == serde_json::json!({ "path": "missing.txt" })
            && result.tool_name == "read_file"
            && result.tool_call_id.0 == "call_openai_1"
            && !result.success
            && result.output_text.contains("path does not exist")
    ));
}

#[tokio::test]
async fn runtime_fails_on_malformed_model_streams() {
    let tempdir = tempdir().expect("tempdir should be created");
    let runtime = Runtime::new(
        ScriptedModelClient::new(vec![vec![ModelEvent::MessageDelta("partial".to_owned())]]),
        ToolRegistry::new(),
        tempdir.path().to_path_buf(),
    );

    let events = collect_events(&runtime).await;

    assert!(matches!(events[0], TurnEvent::TurnStarted { .. }));
    assert!(matches!(events[1], TurnEvent::PromptBuilt { .. }));
    assert_eq!(
        events[2],
        TurnEvent::MessageDelta {
            turn_id: sapience_protocol::TurnId("turn-1".to_owned()),
            delta: "partial".to_owned(),
        }
    );
    assert_eq!(
        events[3],
        TurnEvent::TurnFailed {
            turn_id: sapience_protocol::TurnId("turn-1".to_owned()),
            message: "model stream ended without a terminal event".to_owned(),
        }
    );
}

#[tokio::test]
async fn runtime_reports_internal_model_errors() {
    let tempdir = tempdir().expect("tempdir should be created");
    fs::write(tempdir.path().join("notes.txt"), "hello\nworld\n")
        .expect("fixture should be written");

    let mut tools = ToolRegistry::new();
    tools.register(ReadFileTool);
    let runtime = Runtime::new(
        FailingSecondStreamModelClient {
            requests: Mutex::new(Vec::new()),
        },
        tools,
        tempdir.path().to_path_buf(),
    );

    let events = collect_events(&runtime).await;

    assert!(matches!(events[0], TurnEvent::TurnStarted { .. }));
    assert!(matches!(events[1], TurnEvent::PromptBuilt { .. }));
    assert!(matches!(events[2], TurnEvent::ToolCallRequested { .. }));
    assert!(matches!(events[3], TurnEvent::ToolCallStarted { .. }));
    assert!(matches!(events[4], TurnEvent::ToolCallFinished { .. }));
    assert!(matches!(events[5], TurnEvent::PromptBuilt { .. }));
    assert_eq!(
        events[6],
        TurnEvent::TurnFailed {
            turn_id: sapience_protocol::TurnId("turn-1".to_owned()),
            message: "runtime error: simulated provider failure".to_owned(),
        }
    );
}
