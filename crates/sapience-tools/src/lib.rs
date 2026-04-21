//! Tool definitions and routing for sapience.

use std::path::PathBuf;

use anyhow::{Result, bail};
use async_trait::async_trait;

/// Describes a tool that can be exposed to the runtime.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ToolSpec {
    /// Stable tool name used by the runtime and model.
    pub name: &'static str,
    /// Short human-readable description of the tool.
    pub description: &'static str,
}

/// Shared execution context for tool calls.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ToolContext {
    /// The root directory that tools are allowed to operate within.
    pub workspace_root: PathBuf,
}

/// Normalized tool execution result.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ToolResult {
    /// Whether the tool invocation succeeded.
    pub success: bool,
    /// Textual output intended for downstream consumption.
    pub output_text: String,
}

/// Defines the common execution contract for tools.
#[async_trait]
pub trait Tool: Send + Sync {
    /// Returns the stable tool name.
    fn name(&self) -> &'static str;

    /// Returns the tool spec advertised to the runtime.
    fn spec(&self) -> ToolSpec;

    /// Executes the tool against the provided JSON input.
    async fn invoke(&self, ctx: ToolContext, input: serde_json::Value) -> Result<ToolResult>;
}

/// Holds the statically registered tool set for the runtime.
#[derive(Default)]
pub struct ToolRegistry {
    tools: Vec<Box<dyn Tool>>,
}

impl ToolRegistry {
    /// Creates an empty tool registry.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers a tool implementation.
    pub fn register<T>(&mut self, tool: T)
    where
        T: Tool + 'static,
    {
        self.tools.push(Box::new(tool));
    }

    /// Returns the names of all registered tools.
    #[must_use]
    pub fn tool_names(&self) -> Vec<&'static str> {
        self.tools.iter().map(|tool| tool.name()).collect()
    }

    /// Invokes a named tool.
    pub async fn invoke(
        &self,
        name: &str,
        ctx: ToolContext,
        input: serde_json::Value,
    ) -> Result<ToolResult> {
        if let Some(tool) = self.tools.iter().find(|tool| tool.name() == name) {
            return tool.invoke(ctx, input).await;
        }

        bail!("unknown tool: {name}");
    }
}
