//! Shared protocol types used across the sapience workspace.

use serde::{Deserialize, Serialize};

/// Identifies a session within the local runtime.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct SessionId(pub String);

/// Identifies a turn within a session.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct TurnId(pub String);

/// Identifies a tool call within a single turn.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct ToolCallId(pub String);

/// Represents raw user input for a single turn.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct UserInput {
    /// The task text supplied by the user.
    pub prompt: String,
}

/// A structured tool invocation emitted by the model layer.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct ToolCall {
    /// Stable tool call identifier for this turn.
    pub id: ToolCallId,
    /// Stable tool name to invoke.
    pub tool_name: String,
    /// Structured tool input payload.
    pub input: serde_json::Value,
}

/// A normalized tool result passed between runtime and model layers.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct ToolCallResult {
    /// The identifier of the corresponding tool call.
    pub tool_call_id: ToolCallId,
    /// The stable tool name that was invoked.
    pub tool_name: String,
    /// Whether the tool invocation succeeded.
    pub success: bool,
    /// Human-readable output text.
    pub output_text: String,
    /// Machine-readable metadata for downstream consumers.
    pub metadata: serde_json::Value,
}

/// A single event emitted while a turn is running.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum TurnEvent {
    /// Indicates that a turn has started.
    TurnStarted {
        /// The active session identifier.
        session_id: SessionId,
        /// The active turn identifier.
        turn_id: TurnId,
        /// The user input being processed.
        input: UserInput,
    },
    /// Emits a delta from the model.
    MessageDelta {
        /// The active turn identifier.
        turn_id: TurnId,
        /// The text fragment produced by the model.
        delta: String,
    },
    /// Indicates that the model requested a tool call.
    ToolCallRequested {
        /// The active turn identifier.
        turn_id: TurnId,
        /// The structured tool call payload.
        call: ToolCall,
    },
    /// Indicates that a tool call has started.
    ToolCallStarted {
        /// The active turn identifier.
        turn_id: TurnId,
        /// The structured tool call payload.
        call: ToolCall,
    },
    /// Indicates that a tool call finished.
    ToolCallFinished {
        /// The active turn identifier.
        turn_id: TurnId,
        /// The normalized tool result payload.
        result: ToolCallResult,
    },
    /// Indicates that the turn completed successfully.
    TurnCompleted {
        /// The active turn identifier.
        turn_id: TurnId,
        /// The final assistant message.
        output: String,
    },
    /// Indicates that the turn failed.
    TurnFailed {
        /// The active turn identifier.
        turn_id: TurnId,
        /// A human-readable failure message.
        message: String,
    },
}

#[cfg(test)]
mod tests {
    use super::{SessionId, ToolCall, ToolCallId, ToolCallResult, TurnEvent, TurnId, UserInput};

    #[test]
    fn tool_call_round_trips_through_serde() {
        let call = ToolCall {
            id: ToolCallId("call-1".to_owned()),
            tool_name: "read_file".to_owned(),
            input: serde_json::json!({ "path": "src/lib.rs" }),
        };

        let serialized = serde_json::to_string(&call).expect("tool call should serialize");
        let deserialized: ToolCall =
            serde_json::from_str(&serialized).expect("tool call should deserialize");

        assert_eq!(deserialized, call);
    }

    #[test]
    fn turn_event_round_trips_through_serde() {
        let event = TurnEvent::ToolCallFinished {
            turn_id: TurnId("turn-3".to_owned()),
            result: ToolCallResult {
                tool_call_id: ToolCallId("call-2".to_owned()),
                tool_name: "search_text".to_owned(),
                success: true,
                output_text: "src/lib.rs:7:pub struct Runtime".to_owned(),
                metadata: serde_json::json!({
                    "matches": [
                        {
                            "path": "src/lib.rs",
                            "line_number": 7,
                            "line_text": "pub struct Runtime",
                        }
                    ]
                }),
            },
        };

        let serialized = serde_json::to_string(&event).expect("turn event should serialize");
        let deserialized: TurnEvent =
            serde_json::from_str(&serialized).expect("turn event should deserialize");

        assert_eq!(deserialized, event);
    }

    #[test]
    fn turn_started_exposes_structured_fields() {
        let event = TurnEvent::TurnStarted {
            session_id: SessionId("local-session".to_owned()),
            turn_id: TurnId("turn-1".to_owned()),
            input: UserInput {
                prompt: "inspect the repo".to_owned(),
            },
        };

        match event {
            TurnEvent::TurnStarted {
                session_id,
                turn_id,
                input,
            } => {
                assert_eq!(session_id.0, "local-session");
                assert_eq!(turn_id.0, "turn-1");
                assert_eq!(input.prompt, "inspect the repo");
            }
            _ => panic!("expected turn started event"),
        }
    }
}
