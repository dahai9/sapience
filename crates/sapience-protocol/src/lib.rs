//! Shared protocol types used across the sapience workspace.

use serde::{Deserialize, Serialize};

/// Identifies a session within the local runtime.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct SessionId(pub String);

/// Represents raw user input for a single turn.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct UserInput {
    /// The task text supplied by the user.
    pub prompt: String,
}

/// A single event emitted while a turn is running.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum TurnEvent {
    /// Indicates that a turn has started.
    TurnStarted {
        /// The active session identifier.
        session_id: SessionId,
    },
    /// Emits a delta from the model.
    MessageDelta {
        /// The text fragment produced by the model.
        delta: String,
    },
    /// Indicates that the turn completed successfully.
    TurnCompleted {
        /// The final assistant message.
        output: String,
    },
}
