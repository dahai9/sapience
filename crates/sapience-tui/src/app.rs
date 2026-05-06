//! Application state for the TUI.

use std::time::Instant;

use sapience_protocol::{ToolCallResult, TurnEvent};
use tokio::sync::mpsc;

use crate::event::TuiEvent;

/// Application state machine.
#[derive(Debug)]
pub enum AppState {
    /// Waiting for user input.
    Idle,
    /// Model is streaming text or executing a tool.
    Busy,
}

/// A single message in the conversation.
#[derive(Debug)]
#[allow(dead_code)]
pub struct ChatMessage {
    /// Who sent the message.
    pub role: MessageRole,
    /// Message content.
    pub content: String,
    /// When the message was created.
    pub timestamp: Instant,
    /// Tool call id for tool messages.
    pub tool_call_id: Option<String>,
    /// Structured tool input for tool messages.
    pub tool_input: Option<serde_json::Value>,
    /// Structured tool result for tool messages.
    pub tool_result: Option<ToolCallResult>,
}

/// Role of a chat message.
#[derive(Debug)]
#[allow(dead_code)]
pub enum MessageRole {
    /// User prompt.
    User,
    /// Assistant response.
    Assistant,
    /// Tool call request.
    ToolCall { name: String },
    /// Tool call result.
    ToolResult { name: String, success: bool },
}

/// An active tool call being tracked.
#[derive(Debug)]
#[allow(dead_code)]
pub struct ToolCallEntry {
    /// Tool name.
    pub name: String,
    /// Tool call ID.
    pub call_id: String,
    /// When the tool call started.
    pub started_at: Instant,
}

/// The main application struct holding all TUI state.
pub struct App {
    /// Current application state.
    pub state: AppState,
    /// Conversation history for rendering.
    pub messages: Vec<ChatMessage>,
    /// Text being streamed from the model.
    pub current_streaming_text: String,
    /// Active tool calls.
    pub active_tool_calls: Vec<ToolCallEntry>,
    /// User input buffer.
    pub input_buffer: String,
    /// Cursor position in input buffer.
    pub input_cursor: usize,
    /// Scroll offset (lines from bottom).
    pub scroll_offset: usize,
    /// Whether auto-scroll is enabled.
    pub auto_scroll: bool,
    /// Channel sender to forward events to the runtime task.
    pub event_tx: mpsc::Sender<TuiEvent>,
    /// Whether the app should quit.
    pub should_quit: bool,
    /// Tick counter for animations.
    pub tick_count: u64,
    /// Last error message to display.
    pub error_message: Option<String>,
    /// Name of the currently running tool, if any.
    pub active_tool_name: Option<String>,
}

impl App {
    /// Creates a new `App` with the given event channel sender.
    pub const fn new(event_tx: mpsc::Sender<TuiEvent>) -> Self {
        Self {
            state: AppState::Idle,
            messages: Vec::new(),
            current_streaming_text: String::new(),
            active_tool_calls: Vec::new(),
            input_buffer: String::new(),
            input_cursor: 0,
            scroll_offset: 0,
            auto_scroll: true,
            event_tx,
            should_quit: false,
            tick_count: 0,
            error_message: None,
            active_tool_name: None,
        }
    }

    /// Handles a tick event (animations).
    pub const fn tick(&mut self) {
        self.tick_count += 1;
    }

    /// Handles a runtime `TurnEvent`.
    pub fn handle_turn_event(&mut self, event: TurnEvent) {
        match event {
            TurnEvent::TurnStarted { .. } => {
                self.state = AppState::Busy;
                self.error_message = None;
            }
            TurnEvent::MessageDelta { delta, .. } => {
                self.current_streaming_text.push_str(&delta);
                if self.auto_scroll {
                    self.scroll_offset = 0;
                }
            }
            TurnEvent::ToolCallRequested { call, .. } => {
                // Flush any streaming text before tool call.
                if !self.current_streaming_text.is_empty() {
                    self.messages.push(ChatMessage {
                        role: MessageRole::Assistant,
                        content: std::mem::take(&mut self.current_streaming_text),
                        timestamp: Instant::now(),
                        tool_call_id: None,
                        tool_input: None,
                        tool_result: None,
                    });
                }
                self.active_tool_calls.push(ToolCallEntry {
                    name: call.tool_name.clone(),
                    call_id: call.id.0.clone(),
                    started_at: Instant::now(),
                });
                self.active_tool_name = Some(call.tool_name.clone());
                self.messages.push(ChatMessage {
                    role: MessageRole::ToolCall {
                        name: call.tool_name.clone(),
                    },
                    content: serde_json::to_string_pretty(&call.input).unwrap_or_default(),
                    timestamp: Instant::now(),
                    tool_call_id: Some(call.id.0),
                    tool_input: Some(call.input),
                    tool_result: None,
                });
            }
            TurnEvent::ToolCallStarted { .. } | TurnEvent::PromptBuilt { .. } => {}
            TurnEvent::ToolCallFinished { result, .. } => {
                self.active_tool_calls
                    .retain(|tc| tc.call_id != result.tool_call_id.0);
                self.active_tool_name = None;
                if let Some(message) =
                    self.messages.iter_mut().rev().find(|message| {
                        message.tool_call_id.as_deref() == Some(&result.tool_call_id.0)
                    })
                {
                    message.tool_result = Some(result);
                } else {
                    self.messages.push(ChatMessage {
                        role: MessageRole::ToolResult {
                            name: result.tool_name.clone(),
                            success: result.success,
                        },
                        content: result.output_text.clone(),
                        timestamp: Instant::now(),
                        tool_call_id: Some(result.tool_call_id.0.clone()),
                        tool_input: None,
                        tool_result: Some(result),
                    });
                }
            }
            TurnEvent::TurnCompleted { .. } => {
                if !self.current_streaming_text.is_empty() {
                    self.messages.push(ChatMessage {
                        role: MessageRole::Assistant,
                        content: std::mem::take(&mut self.current_streaming_text),
                        timestamp: Instant::now(),
                        tool_call_id: None,
                        tool_input: None,
                        tool_result: None,
                    });
                }
                self.state = AppState::Idle;
            }
            TurnEvent::TurnFailed { message, .. } => {
                if !self.current_streaming_text.is_empty() {
                    self.messages.push(ChatMessage {
                        role: MessageRole::Assistant,
                        content: std::mem::take(&mut self.current_streaming_text),
                        timestamp: Instant::now(),
                        tool_call_id: None,
                        tool_input: None,
                        tool_result: None,
                    });
                }
                self.error_message = Some(message);
                self.state = AppState::Idle;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use sapience_protocol::{ToolCall, ToolCallId, ToolCallResult, TurnEvent, TurnId};
    use tokio::sync::mpsc;

    use super::{App, MessageRole};

    #[test]
    fn tool_result_updates_existing_tool_call_message() {
        let (tx, _rx) = mpsc::channel(1);
        let mut app = App::new(tx);

        app.handle_turn_event(TurnEvent::ToolCallRequested {
            turn_id: TurnId("turn-1".to_owned()),
            call: ToolCall {
                id: ToolCallId("call-1".to_owned()),
                tool_name: "exec_command".to_owned(),
                input: serde_json::json!({ "cmd": "cargo test" }),
            },
        });
        app.handle_turn_event(TurnEvent::ToolCallFinished {
            turn_id: TurnId("turn-1".to_owned()),
            result: ToolCallResult {
                tool_call_id: ToolCallId("call-1".to_owned()),
                tool_name: "exec_command".to_owned(),
                success: true,
                output_text: "ok\n".to_owned(),
                metadata: serde_json::json!({ "exit_code": 0 }),
            },
        });

        assert_eq!(app.messages.len(), 1);
        assert!(matches!(
            app.messages[0].role,
            MessageRole::ToolCall { ref name } if name == "exec_command"
        ));
        assert!(app.messages[0].tool_input.is_some());
        assert!(app.messages[0].tool_result.is_some());
    }
}
