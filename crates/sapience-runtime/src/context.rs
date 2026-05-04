use std::fs;
use std::path::{Path, PathBuf};

use anyhow::Result;
use sapience_model::{ModelMessage, ModelRequest, ModelToolSpec};

use crate::DEFAULT_SYSTEM_PROMPT;

/// A fully assembled prompt ready to send to the model layer.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PromptBundle {
    /// The normalized model request built for the next iteration.
    pub request: ModelRequest,
    /// The number of messages included in the request.
    pub message_count: usize,
    /// The number of tools exposed to the model.
    pub available_tool_count: usize,
    /// Relative path to project instructions that were included, if any.
    pub project_instruction_path: Option<String>,
}

/// Builds the effective prompt for a single model request inside a turn.
pub trait ContextManager: Send + Sync {
    /// Builds the next prompt from the current turn conversation and available tools.
    fn build_prompt(
        &self,
        conversation_messages: &[ModelMessage],
        available_tools: &[ModelToolSpec],
        previous_response_id: Option<&str>,
    ) -> Result<PromptBundle>;
}

/// The default context builder for a single-workspace MVP runtime.
#[derive(Clone, Debug)]
pub struct DefaultContextManager {
    workspace_root: PathBuf,
    base_instruction: String,
}

impl DefaultContextManager {
    /// Creates a context manager rooted in a specific workspace.
    #[must_use]
    pub fn new(workspace_root: PathBuf) -> Self {
        Self::with_base_instruction(workspace_root, DEFAULT_SYSTEM_PROMPT.to_owned())
    }

    /// Creates a context manager with an explicit base system instruction.
    #[must_use]
    pub const fn with_base_instruction(workspace_root: PathBuf, base_instruction: String) -> Self {
        Self {
            workspace_root,
            base_instruction,
        }
    }

    fn project_instruction_file(&self) -> PathBuf {
        self.workspace_root.join("AGENTS.md")
    }

    fn load_project_instructions(&self) -> Option<(String, String)> {
        let path = self.project_instruction_file();
        if !path.exists() {
            return None;
        }

        let Ok(raw) = fs::read_to_string(&path) else {
            return None;
        };
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return None;
        }

        Some((
            relative_path_string(&path, &self.workspace_root),
            trimmed.to_owned(),
        ))
    }
}

impl ContextManager for DefaultContextManager {
    fn build_prompt(
        &self,
        conversation_messages: &[ModelMessage],
        available_tools: &[ModelToolSpec],
        previous_response_id: Option<&str>,
    ) -> Result<PromptBundle> {
        let project_instructions = previous_response_id
            .is_none()
            .then(|| self.load_project_instructions())
            .flatten();
        let messages = if previous_response_id.is_some() {
            conversation_messages.to_vec()
        } else {
            let system_message = build_system_message(
                &self.base_instruction,
                project_instructions
                    .as_ref()
                    .map(|(_, instructions)| instructions.as_str()),
            );

            let mut messages = Vec::with_capacity(conversation_messages.len() + 1);
            messages.push(ModelMessage::System(system_message));
            messages.extend_from_slice(conversation_messages);
            messages
        };

        Ok(PromptBundle {
            request: ModelRequest {
                messages: messages.clone(),
                available_tools: available_tools.to_vec(),
                previous_response_id: previous_response_id.map(str::to_owned),
            },
            message_count: messages.len(),
            available_tool_count: available_tools.len(),
            project_instruction_path: project_instructions.map(|(path, _)| path),
        })
    }
}

fn build_system_message(base_instruction: &str, project_instructions: Option<&str>) -> String {
    project_instructions.map_or_else(
        || base_instruction.to_owned(),
        |instructions| {
            format!("{base_instruction}\n\nRepository instructions from AGENTS.md:\n{instructions}")
        },
    )
}

fn relative_path_string(path: &Path, workspace_root: &Path) -> String {
    path.strip_prefix(workspace_root)
        .unwrap_or(path)
        .display()
        .to_string()
}

#[cfg(test)]
mod tests {
    use std::fs;

    use sapience_model::{ModelMessage, ModelToolSpec};
    use tempfile::tempdir;

    use super::{ContextManager, DefaultContextManager};
    use crate::DEFAULT_SYSTEM_PROMPT;

    #[test]
    fn build_prompt_includes_agents_in_system_message() {
        let tempdir = tempdir().expect("tempdir should be created");
        fs::write(
            tempdir.path().join("AGENTS.md"),
            "# Repo Rules\nAlways inspect before editing.\n",
        )
        .expect("agents file should be written");
        let manager = DefaultContextManager::new(tempdir.path().to_path_buf());

        let bundle = manager
            .build_prompt(
                &[ModelMessage::User("inspect the repo".to_owned())],
                &[ModelToolSpec {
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
                None,
            )
            .expect("prompt should build");

        assert_eq!(bundle.message_count, 2);
        assert_eq!(bundle.available_tool_count, 1);
        assert_eq!(
            bundle.project_instruction_path.as_deref(),
            Some("AGENTS.md")
        );
        match &bundle.request.messages[0] {
            ModelMessage::System(text) => {
                assert!(text.contains(DEFAULT_SYSTEM_PROMPT));
                assert!(text.contains("Repository instructions from AGENTS.md"));
                assert!(text.contains("Always inspect before editing."));
            }
            other => panic!("expected system message, got {other:?}"),
        }
    }

    #[test]
    fn build_prompt_falls_back_to_default_system_prompt() {
        let tempdir = tempdir().expect("tempdir should be created");
        let manager = DefaultContextManager::new(tempdir.path().to_path_buf());

        let bundle = manager
            .build_prompt(
                &[ModelMessage::User("inspect the repo".to_owned())],
                &[],
                None,
            )
            .expect("prompt should build");

        assert_eq!(bundle.project_instruction_path, None);
        match &bundle.request.messages[0] {
            ModelMessage::System(text) => assert_eq!(text, DEFAULT_SYSTEM_PROMPT),
            other => panic!("expected system message, got {other:?}"),
        }
    }

    #[test]
    fn build_prompt_uses_configured_base_instruction() {
        let tempdir = tempdir().expect("tempdir should be created");
        let manager = DefaultContextManager::with_base_instruction(
            tempdir.path().to_path_buf(),
            "Configured base instruction.".to_owned(),
        );

        let bundle = manager
            .build_prompt(
                &[ModelMessage::User("inspect the repo".to_owned())],
                &[],
                None,
            )
            .expect("prompt should build");

        match &bundle.request.messages[0] {
            ModelMessage::System(text) => assert_eq!(text, "Configured base instruction."),
            other => panic!("expected system message, got {other:?}"),
        }
    }

    #[test]
    fn build_prompt_ignores_unreadable_agents_source() {
        let tempdir = tempdir().expect("tempdir should be created");
        fs::create_dir(tempdir.path().join("AGENTS.md"))
            .expect("directory fixture should be created");
        let manager = DefaultContextManager::new(tempdir.path().to_path_buf());

        let bundle = manager
            .build_prompt(
                &[ModelMessage::User("inspect the repo".to_owned())],
                &[],
                None,
            )
            .expect("prompt should still build");

        assert_eq!(bundle.project_instruction_path, None);
        match &bundle.request.messages[0] {
            ModelMessage::System(text) => assert_eq!(text, DEFAULT_SYSTEM_PROMPT),
            other => panic!("expected system message, got {other:?}"),
        }
    }

    #[test]
    fn build_prompt_with_previous_response_id_sends_incremental_messages_only() {
        let tempdir = tempdir().expect("tempdir should be created");
        fs::write(
            tempdir.path().join("AGENTS.md"),
            "# Repo Rules\nAlways inspect before editing.\n",
        )
        .expect("agents file should be written");
        let manager = DefaultContextManager::new(tempdir.path().to_path_buf());

        let bundle = manager
            .build_prompt(
                &[ModelMessage::ToolResult(
                    sapience_protocol::ToolCallResult {
                        tool_call_id: sapience_protocol::ToolCallId("call-1".to_owned()),
                        tool_name: "read_file".to_owned(),
                        success: true,
                        output_text: "1: hello".to_owned(),
                        metadata: serde_json::json!({}),
                    },
                )],
                &[],
                Some("resp_123"),
            )
            .expect("prompt should build");

        assert_eq!(bundle.message_count, 1);
        assert_eq!(bundle.project_instruction_path, None);
        assert_eq!(
            bundle.request.previous_response_id.as_deref(),
            Some("resp_123")
        );
        assert!(matches!(
            bundle.request.messages.as_slice(),
            [ModelMessage::ToolResult(result)]
                if result.tool_call_id.0 == "call-1" && result.output_text == "1: hello"
        ));
    }
}
