//! Tool definitions and routing for sapience.

mod codex;
mod codex_apply_patch;
/// PTY-backed interactive shell session management.
pub mod process_store;
pub mod self_modify;
mod shared;
mod shell;
mod swe;

use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use anyhow::{Result, anyhow, bail};
use async_trait::async_trait;

pub(crate) const MAX_OUTPUT_BYTES: usize = 20_000;

pub use codex::{
    ApplyPatchTool, ListFilesTool, ReadFileTool, SearchTextTool, register_codex_edit_tools,
    register_codex_read_tools,
};
pub use self_modify::{SelfModifyTool, register_self_modify_tools};
pub use shell::{ExecCommandTool, WriteStdinTool, register_shell_tools};
pub use swe::{
    EditTool, FindFileTool, GotoTool, OpenTool, ScrollDownTool, ScrollUpTool, SearchDirTool,
    SearchFileTool, register_swe_edit_tools, register_swe_read_tools,
};

/// Describes a tool that can be exposed to the runtime.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ToolSpec {
    /// Stable tool name used by the runtime and model.
    pub name: &'static str,
    /// Short human-readable description of the tool.
    pub description: &'static str,
    /// JSON Schema describing the accepted input payload.
    pub input_schema: serde_json::Value,
}

#[derive(Clone, Debug)]
struct ToolSession {
    viewer_state: Arc<Mutex<ViewerState>>,
    process_store: Arc<Mutex<process_store::ProcessStore>>,
}

impl Default for ToolSession {
    fn default() -> Self {
        Self {
            viewer_state: Arc::new(Mutex::new(ViewerState::default())),
            process_store: Arc::new(Mutex::new(process_store::ProcessStore::new())),
        }
    }
}

#[derive(Clone, Debug)]
struct ViewerState {
    current_dir: PathBuf,
    open_file: Option<OpenFileState>,
}

impl Default for ViewerState {
    fn default() -> Self {
        Self {
            current_dir: PathBuf::from("."),
            open_file: None,
        }
    }
}

#[derive(Clone, Debug)]
struct OpenFileState {
    relative_path: PathBuf,
    window_start: usize,
}

/// Shared execution context for tool calls.
#[derive(Clone, Debug)]
pub struct ToolContext {
    /// The root directory that tools are allowed to operate within.
    pub workspace_root: PathBuf,
    session: ToolSession,
}

impl ToolContext {
    /// Creates a fresh tool context for a runtime turn.
    #[must_use]
    pub fn new(workspace_root: PathBuf) -> Self {
        Self {
            workspace_root,
            session: ToolSession::default(),
        }
    }

    fn viewer_state(&self) -> Result<ViewerState> {
        self.session
            .viewer_state
            .lock()
            .map(|state| state.clone())
            .map_err(|_| anyhow!("tool viewer state is poisoned"))
    }

    fn update_viewer_state<R>(&self, update: impl FnOnce(&mut ViewerState) -> R) -> Result<R> {
        self.session
            .viewer_state
            .lock()
            .map(|mut state| update(&mut state))
            .map_err(|_| anyhow!("tool viewer state is poisoned"))
    }

    /// Returns a mutable guard to the process store for interactive shell sessions.
    pub fn process_store(&self) -> Result<std::sync::MutexGuard<'_, process_store::ProcessStore>> {
        self.session
            .process_store
            .lock()
            .map_err(|_| anyhow!("process store is poisoned"))
    }
}

/// Normalized tool execution result.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ToolResult {
    /// Whether the tool invocation succeeded.
    pub success: bool,
    /// Textual output intended for downstream consumption.
    pub output_text: String,
    /// Machine-readable metadata for downstream consumers.
    pub metadata: serde_json::Value,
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

    /// Returns the full specs of all registered tools.
    #[must_use]
    pub fn specs(&self) -> Vec<ToolSpec> {
        self.tools.iter().map(|tool| tool.spec()).collect()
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
