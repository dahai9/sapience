//! Runtime orchestration for sapience turns.

mod context;
pub mod history_analyzer;
pub mod self_update;

use std::fmt::Write as _;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::Path;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use anyhow::{Result, anyhow};
use sapience_model::{ModelClient, ModelEvent, ModelMessage, ModelRequest, ModelToolSpec};
use sapience_protocol::{
    SessionId, ToolCall, ToolCallId, ToolCallResult, TurnEvent, TurnId, UserInput,
};
use sapience_tools::{ToolContext, ToolRegistry};
use tokio::sync::mpsc;
use tokio::task::AbortHandle;
use tokio_stream::{StreamExt, wrappers::ReceiverStream};

use crate::self_update::GoalPlan;

pub use context::{ContextManager, DefaultContextManager, PromptBundle};

pub(crate) const DEFAULT_SYSTEM_PROMPT: &str = include_str!("../prompt/prompt5.5.md");
const DEFAULT_MAX_MODEL_ITERATIONS: usize = 128;

/// Coordinates model execution and tool access for a single local runtime.
pub struct Runtime<M> {
    model_client: Arc<M>,
    tool_registry: Arc<ToolRegistry>,
    workspace_root: PathBuf,
    base_instruction: String,
    request_log_path: Option<PathBuf>,
    max_model_iterations: usize,
    next_turn_ordinal: AtomicU64,
}

/// Optional runtime behavior toggles.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct RuntimeOptions {
    /// Base system instruction used before workspace-specific instructions.
    pub base_instruction: Option<String>,
    /// File that receives one pretty-printed normalized model request per API call.
    pub request_log_path: Option<PathBuf>,
    /// Maximum model requests allowed in a single turn.
    pub max_model_iterations: Option<usize>,
}

impl<M> Runtime<M>
where
    M: ModelClient + Send + Sync + 'static,
{
    /// Creates a runtime instance rooted in a specific workspace.
    #[must_use]
    pub fn new(model_client: M, tool_registry: ToolRegistry, workspace_root: PathBuf) -> Self {
        Self::new_with_options(
            model_client,
            tool_registry,
            workspace_root,
            RuntimeOptions::default(),
        )
    }

    /// Creates a runtime instance with explicit runtime options.
    #[must_use]
    pub fn new_with_options(
        model_client: M,
        tool_registry: ToolRegistry,
        workspace_root: PathBuf,
        options: RuntimeOptions,
    ) -> Self {
        Self {
            model_client: Arc::new(model_client),
            tool_registry: Arc::new(tool_registry),
            workspace_root,
            base_instruction: options
                .base_instruction
                .unwrap_or_else(|| DEFAULT_SYSTEM_PROMPT.to_owned()),
            request_log_path: options.request_log_path,
            max_model_iterations: options
                .max_model_iterations
                .unwrap_or(DEFAULT_MAX_MODEL_ITERATIONS),
            next_turn_ordinal: AtomicU64::new(1),
        }
    }

    /// Starts a stateful local session that can run multiple turns.
    #[must_use]
    pub fn start_session(&self, session_id: SessionId) -> RuntimeSession<M> {
        RuntimeSession::new(
            Arc::clone(&self.model_client),
            Arc::clone(&self.tool_registry),
            self.workspace_root.clone(),
            self.base_instruction.clone(),
            self.request_log_path.clone(),
            self.max_model_iterations,
            session_id,
        )
    }

    /// Returns the configured request log path, if any.
    #[must_use]
    pub fn request_log_path(&self) -> Option<PathBuf> {
        self.request_log_path.clone()
    }

    /// Runs a single turn and returns a stream of runtime events.
    pub fn run_turn(
        &self,
        session_id: SessionId,
        input: UserInput,
    ) -> Result<ReceiverStream<TurnEvent>> {
        Ok(self.run_turn_controlled(session_id, input)?.into_events())
    }

    /// Runs a single turn and returns both event stream and cancellation handle.
    pub fn run_turn_controlled(
        &self,
        session_id: SessionId,
        input: UserInput,
    ) -> Result<RunningTurn> {
        let turn_id = TurnId(format!(
            "turn-{}",
            self.next_turn_ordinal.fetch_add(1, Ordering::Relaxed)
        ));
        let conversation_messages = vec![ModelMessage::User(input.prompt.clone())];
        let (sender, receiver) = mpsc::channel(32);
        let active_turn = ActiveTurn::new(ActiveTurnInit {
            model_client: Arc::clone(&self.model_client),
            tool_registry: Arc::clone(&self.tool_registry),
            workspace_root: self.workspace_root.clone(),
            base_instruction: self.base_instruction.clone(),
            goal_plan: None,
            self_update_prompt: None,
            session_id,
            turn_id,
            input,
            conversation_messages,
            tool_context: ToolContext::new(self.workspace_root.clone()),
            session_state: None,
            request_log_path: self.request_log_path.clone(),
            max_model_iterations: self.max_model_iterations,
            event_sender: sender,
        });

        Ok(spawn_active_turn(active_turn, receiver))
    }
}

/// A running turn with a stream of events and an abort handle.
pub struct RunningTurn {
    events: ReceiverStream<TurnEvent>,
    abort_handle: AbortHandle,
}

impl RunningTurn {
    /// Returns a mutable event stream for this turn.
    pub const fn events_mut(&mut self) -> &mut ReceiverStream<TurnEvent> {
        &mut self.events
    }

    /// Aborts the in-flight turn task.
    pub fn abort(&self) {
        self.abort_handle.abort();
    }

    /// Returns a handle that can abort the in-flight turn.
    #[must_use]
    pub fn abort_handle(&self) -> AbortHandle {
        self.abort_handle.clone()
    }

    /// Consumes the handle and returns only the event stream.
    #[must_use]
    pub fn into_events(self) -> ReceiverStream<TurnEvent> {
        self.events
    }
}

fn spawn_active_turn<M>(
    mut active_turn: ActiveTurn<M>,
    receiver: mpsc::Receiver<TurnEvent>,
) -> RunningTurn
where
    M: ModelClient + Send + Sync + 'static,
{
    let join_handle = tokio::spawn(async move {
        if let Err(error) = active_turn.run().await {
            let _ = active_turn
                .send_turn_failed(format!("runtime error: {error}"))
                .await;
        }
    });
    let abort_handle = join_handle.abort_handle();

    RunningTurn {
        events: ReceiverStream::new(receiver),
        abort_handle,
    }
}

/// A stateful runtime session for interactive multi-turn CLI use.
pub struct RuntimeSession<M> {
    model_client: Arc<M>,
    tool_registry: Arc<ToolRegistry>,
    workspace_root: PathBuf,
    base_instruction: String,
    request_log_path: Option<PathBuf>,
    max_model_iterations: usize,
    session_id: SessionId,
    next_turn_ordinal: AtomicU64,
    state: Arc<Mutex<RuntimeSessionState>>,
}

impl<M> RuntimeSession<M>
where
    M: ModelClient + Send + Sync + 'static,
{
    fn new(
        model_client: Arc<M>,
        tool_registry: Arc<ToolRegistry>,
        workspace_root: PathBuf,
        base_instruction: String,
        request_log_path: Option<PathBuf>,
        max_model_iterations: usize,
        session_id: SessionId,
    ) -> Self {
        Self {
            model_client,
            tool_registry,
            workspace_root: workspace_root.clone(),
            base_instruction,
            request_log_path,
            max_model_iterations,
            session_id,
            next_turn_ordinal: AtomicU64::new(1),
            state: Arc::new(Mutex::new(RuntimeSessionState::new(workspace_root))),
        }
    }

    /// Clears persisted conversation and tool viewer state for the session.
    pub fn clear(&self) -> Result<()> {
        {
            let mut state = self
                .state
                .lock()
                .map_err(|_| anyhow!("runtime session state is poisoned"))?;
            *state = RuntimeSessionState::new(self.workspace_root.clone());
        }
        Ok(())
    }

    /// Updates the active goal plan used to enrich future prompts.
    pub fn set_goal_plan(&self, goal_plan: Option<GoalPlan>) -> Result<()> {
        self.state
            .lock()
            .map_err(|_| anyhow!("runtime session state is poisoned"))?
            .goal_plan = goal_plan;
        Ok(())
    }

    /// Updates the implementation prompt used to execute the active self-update plan.
    pub fn set_self_update_prompt(&self, prompt: Option<String>) -> Result<()> {
        self.state
            .lock()
            .map_err(|_| anyhow!("runtime session state is poisoned"))?
            .self_update_prompt = prompt;
        Ok(())
    }

    /// Runs one turn using the session's persisted conversation state.
    pub fn run_turn(&self, input: UserInput) -> Result<ReceiverStream<TurnEvent>> {
        Ok(self.run_turn_controlled(input)?.into_events())
    }

    /// Runs one turn with a cancellation handle.
    pub fn run_turn_controlled(&self, input: UserInput) -> Result<RunningTurn> {
        let turn_id = TurnId(format!(
            "turn-{}",
            self.next_turn_ordinal.fetch_add(1, Ordering::Relaxed)
        ));
        let (conversation_messages, tool_context, goal_plan, self_update_prompt) = {
            let state = self
                .state
                .lock()
                .map_err(|_| anyhow!("runtime session state is poisoned"))?;
            let mut conversation_messages = state.conversation_messages.clone();
            conversation_messages.push(ModelMessage::User(input.prompt.clone()));
            (
                conversation_messages,
                state.tool_context.clone(),
                state.goal_plan.clone(),
                state.self_update_prompt.clone(),
            )
        };

        let (sender, receiver) = mpsc::channel(32);
        let active_turn = ActiveTurn::new(ActiveTurnInit {
            model_client: Arc::clone(&self.model_client),
            tool_registry: Arc::clone(&self.tool_registry),
            workspace_root: self.workspace_root.clone(),
            base_instruction: self.base_instruction.clone(),
            goal_plan,
            self_update_prompt,
            session_id: self.session_id.clone(),
            turn_id,
            input,
            conversation_messages,
            tool_context,
            session_state: Some(Arc::clone(&self.state)),
            request_log_path: self.request_log_path.clone(),
            max_model_iterations: self.max_model_iterations,
            event_sender: sender,
        });

        Ok(spawn_active_turn(active_turn, receiver))
    }
}

struct RuntimeSessionState {
    conversation_messages: Vec<ModelMessage>,
    tool_context: ToolContext,
    goal_plan: Option<GoalPlan>,
    self_update_prompt: Option<String>,
}

impl RuntimeSessionState {
    fn new(workspace_root: PathBuf) -> Self {
        Self {
            conversation_messages: Vec::new(),
            tool_context: ToolContext::new(workspace_root),
            goal_plan: None,
            self_update_prompt: None,
        }
    }
}

struct ActiveTurn<M> {
    model_client: Arc<M>,
    tool_registry: Arc<ToolRegistry>,
    session_id: SessionId,
    turn_id: TurnId,
    input: UserInput,
    conversation_messages: Vec<ModelMessage>,
    available_tools: Vec<ModelToolSpec>,
    context_manager: DefaultContextManager,
    tool_context: ToolContext,
    previous_response_id: Option<String>,
    incremental_model_messages: Vec<ModelMessage>,
    next_call_ordinal: u64,
    session_state: Option<Arc<Mutex<RuntimeSessionState>>>,
    request_log_path: Option<PathBuf>,
    max_model_iterations: usize,
    event_sender: mpsc::Sender<TurnEvent>,
}

struct ActiveTurnInit<M> {
    model_client: Arc<M>,
    tool_registry: Arc<ToolRegistry>,
    workspace_root: PathBuf,
    base_instruction: String,
    goal_plan: Option<GoalPlan>,
    self_update_prompt: Option<String>,
    session_id: SessionId,
    turn_id: TurnId,
    input: UserInput,
    conversation_messages: Vec<ModelMessage>,
    tool_context: ToolContext,
    session_state: Option<Arc<Mutex<RuntimeSessionState>>>,
    request_log_path: Option<PathBuf>,
    max_model_iterations: usize,
    event_sender: mpsc::Sender<TurnEvent>,
}

impl<M> ActiveTurn<M>
where
    M: ModelClient + Send + Sync + 'static,
{
    fn new(init: ActiveTurnInit<M>) -> Self {
        let available_tools = init
            .tool_registry
            .specs()
            .into_iter()
            .map(|spec| ModelToolSpec {
                name: spec.name.to_owned(),
                description: spec.description.to_owned(),
                input_schema: spec.input_schema,
            })
            .collect();
        let context_manager = DefaultContextManager::with_base_instruction(
            init.workspace_root,
            self_update_aware_base_instruction(
                &init.base_instruction,
                init.goal_plan.as_ref(),
                init.self_update_prompt.as_deref(),
            ),
        );

        Self {
            model_client: init.model_client,
            tool_registry: init.tool_registry,
            session_id: init.session_id,
            turn_id: init.turn_id,
            input: init.input,
            conversation_messages: init.conversation_messages,
            available_tools,
            context_manager,
            tool_context: init.tool_context,
            previous_response_id: None,
            incremental_model_messages: Vec::new(),
            next_call_ordinal: 1,
            session_state: init.session_state,
            request_log_path: init.request_log_path,
            max_model_iterations: init.max_model_iterations,
            event_sender: init.event_sender,
        }
    }

    async fn run(&mut self) -> Result<()> {
        self.send_event(TurnEvent::TurnStarted {
            session_id: self.session_id.clone(),
            turn_id: self.turn_id.clone(),
            input: self.input.clone(),
        })
        .await?;

        let mut model_iteration_count = 0usize;
        loop {
            model_iteration_count += 1;
            if model_iteration_count > self.max_model_iterations {
                self.send_event(TurnEvent::TurnFailed {
                    turn_id: self.turn_id.clone(),
                    message: format!(
                        "maximum model iterations exceeded after {} requests",
                        self.max_model_iterations
                    ),
                })
                .await?;
                return Ok(());
            }

            let (request_messages, previous_response_id) =
                if let Some(previous_response_id) = self.previous_response_id.as_deref() {
                    (
                        self.incremental_model_messages.as_slice(),
                        Some(previous_response_id),
                    )
                } else {
                    (self.conversation_messages.as_slice(), None)
                };
            let prompt = self.context_manager.build_prompt(
                request_messages,
                &self.available_tools,
                previous_response_id,
            )?;
            self.send_event(TurnEvent::PromptBuilt {
                turn_id: self.turn_id.clone(),
                message_count: prompt.message_count,
                available_tool_count: prompt.available_tool_count,
                project_instruction_path: prompt.project_instruction_path.clone(),
            })
            .await?;
            let request = prompt.request;
            self.log_request(&request)?;
            let mut model_stream = self.model_client.stream(request).await?;
            let mut assistant_output = String::new();
            let mut saw_terminal_event = false;

            while let Some(model_event) = model_stream.next().await {
                match model_event {
                    ModelEvent::ResponseCreated(response_id) => {
                        self.previous_response_id = Some(response_id);
                    }
                    ModelEvent::MessageDelta(delta) => {
                        assistant_output.push_str(&delta);
                        self.send_event(TurnEvent::MessageDelta {
                            turn_id: self.turn_id.clone(),
                            delta,
                        })
                        .await?;
                    }
                    ModelEvent::ToolCallRequested(call) => {
                        saw_terminal_event = true;
                        self.record_assistant_message(&mut assistant_output);
                        self.handle_tool_call(call).await?;
                        break;
                    }
                    ModelEvent::Completed(output) => {
                        self.commit_session_messages(&output)?;
                        self.send_event(TurnEvent::TurnCompleted {
                            turn_id: self.turn_id.clone(),
                            output,
                        })
                        .await?;
                        return Ok(());
                    }
                    ModelEvent::Failed(message) => {
                        self.send_event(TurnEvent::TurnFailed {
                            turn_id: self.turn_id.clone(),
                            message,
                        })
                        .await?;
                        return Ok(());
                    }
                }
            }

            if !saw_terminal_event {
                self.send_event(TurnEvent::TurnFailed {
                    turn_id: self.turn_id.clone(),
                    message: "model stream ended without a terminal event".to_owned(),
                })
                .await?;
                return Ok(());
            }
        }
    }

    fn record_assistant_message(&mut self, assistant_output: &mut String) {
        if assistant_output.trim().is_empty() {
            assistant_output.clear();
            return;
        }

        self.conversation_messages
            .push(ModelMessage::Assistant(std::mem::take(assistant_output)));
    }

    fn log_request(&self, request: &ModelRequest) -> Result<()> {
        let Some(path) = &self.request_log_path else {
            return Ok(());
        };

        append_request_log(path, &self.session_id, &self.turn_id, request)
    }

    async fn handle_tool_call(&mut self, call: ToolCall) -> Result<()> {
        let call_id = if call.id.0.trim().is_empty() {
            let generated = ToolCallId(format!("call-{}", self.next_call_ordinal));
            self.next_call_ordinal += 1;
            generated
        } else {
            call.id
        };
        let call = ToolCall {
            id: call_id,
            tool_name: call.tool_name,
            input: call.input,
        };

        self.send_event(TurnEvent::ToolCallRequested {
            turn_id: self.turn_id.clone(),
            call: call.clone(),
        })
        .await?;
        self.send_event(TurnEvent::ToolCallStarted {
            turn_id: self.turn_id.clone(),
            call: call.clone(),
        })
        .await?;
        self.conversation_messages
            .push(ModelMessage::ToolCall(call.clone()));

        let result = match self
            .tool_registry
            .invoke(
                &call.tool_name,
                self.tool_context.clone(),
                call.input.clone(),
            )
            .await
        {
            Ok(tool_result) => ToolCallResult {
                tool_call_id: call.id.clone(),
                tool_name: call.tool_name.clone(),
                success: tool_result.success,
                output_text: tool_result.output_text,
                metadata: tool_result.metadata,
            },
            Err(error) => {
                let message = error.to_string();
                ToolCallResult {
                    tool_call_id: call.id.clone(),
                    tool_name: call.tool_name.clone(),
                    success: false,
                    output_text: message.clone(),
                    metadata: serde_json::json!({
                        "error": message,
                    }),
                }
            }
        };

        self.send_event(TurnEvent::ToolCallFinished {
            turn_id: self.turn_id.clone(),
            result: result.clone(),
        })
        .await?;
        self.conversation_messages
            .push(ModelMessage::ToolResult(result.clone()));
        if self.previous_response_id.is_some() {
            self.incremental_model_messages = vec![ModelMessage::ToolResult(result)];
        }

        Ok(())
    }

    fn commit_session_messages(&self, output: &str) -> Result<()> {
        let Some(session_state) = &self.session_state else {
            return Ok(());
        };

        let mut conversation_messages = self
            .conversation_messages
            .iter()
            .filter_map(|message| match message {
                ModelMessage::User(text) => Some(ModelMessage::User(text.clone())),
                ModelMessage::Assistant(text) => Some(ModelMessage::Assistant(text.clone())),
                ModelMessage::System(_)
                | ModelMessage::ToolCall(_)
                | ModelMessage::ToolResult(_) => None,
            })
            .collect::<Vec<_>>();

        if !output.trim().is_empty() {
            conversation_messages.push(ModelMessage::Assistant(output.to_owned()));
        }

        {
            let mut state = session_state
                .lock()
                .map_err(|_| anyhow!("runtime session state is poisoned"))?;
            state.conversation_messages = conversation_messages;
        }
        Ok(())
    }

    async fn send_turn_failed(&self, message: String) -> Result<()> {
        self.send_event(TurnEvent::TurnFailed {
            turn_id: self.turn_id.clone(),
            message,
        })
        .await
    }

    async fn send_event(&self, event: TurnEvent) -> Result<()> {
        self.event_sender
            .send(event)
            .await
            .map_err(|error| anyhow!("failed to deliver turn event: {error}"))
    }
}

fn append_request_log(
    path: &Path,
    session_id: &SessionId,
    turn_id: &TurnId,
    request: &ModelRequest,
) -> Result<()> {
    if let Some(parent) = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
    {
        fs::create_dir_all(parent)?;
    }

    let entry = serde_json::json!({
        "session_id": session_id.0,
        "turn_id": turn_id.0,
        "message_count": request.messages.len(),
        "previous_response_id": request.previous_response_id.as_deref(),
        "available_tools": request
            .available_tools
            .iter()
            .map(|tool| tool.name.as_str())
            .collect::<Vec<_>>(),
        "messages": request
            .messages
            .iter()
            .map(model_message_to_log_value)
            .collect::<Vec<_>>(),
    });

    let should_separate_entries = fs::metadata(path).is_ok_and(|metadata| metadata.len() > 0);
    let mut file = OpenOptions::new().create(true).append(true).open(path)?;
    if should_separate_entries {
        writeln!(file)?;
    }
    serde_json::to_writer_pretty(&mut file, &entry)?;
    writeln!(file)?;
    Ok(())
}

fn self_update_aware_base_instruction(
    base_instruction: &str,
    goal_plan: Option<&GoalPlan>,
    self_update_prompt: Option<&str>,
) -> String {
    if goal_plan.is_none() && self_update_prompt.is_none() {
        return base_instruction.to_owned();
    }

    let mut instruction = base_instruction.to_owned();
    if let Some(goal_plan) = goal_plan {
        instruction.push_str("\n\nActive goals from the current self-update plan:\n");
        for goal in &goal_plan.active_goals {
            let _ = writeln!(
                instruction,
                "- [{}] {:?}: {}",
                goal.id, goal.priority, goal.description
            );
        }
        instruction.push_str(
            "\nSelf-update execution guidance:\n\
             - When an active goal requires changing Sapience source, inspect the relevant modules and use the `self_modify` tool to validate or apply patches inside Sapience source directories.\n\
             - Preserve the verification gates from the current self-update plan: baseline comparison, candidate checks, SWE smoke non-regression, changelog traceability, and rollback on regression.\n",
        );
        if !goal_plan.next_steps.is_empty() {
            instruction.push_str("\nNext steps:\n");
            for step in &goal_plan.next_steps {
                let _ = writeln!(instruction, "- {step}");
            }
        }
        let _ = writeln!(instruction, "\nGoal rationale: {}", goal_plan.rationale);
    }
    if let Some(prompt) = self_update_prompt.filter(|prompt| !prompt.trim().is_empty()) {
        instruction.push_str("\nActive self-update implementation task:\n");
        instruction.push_str(prompt.trim());
        instruction.push('\n');
    }
    instruction
}

fn model_message_to_log_value(message: &ModelMessage) -> serde_json::Value {
    match message {
        ModelMessage::System(content) => serde_json::json!({
            "role": "system",
            "content": content,
        }),
        ModelMessage::User(content) => serde_json::json!({
            "role": "user",
            "content": content,
        }),
        ModelMessage::Assistant(content) => serde_json::json!({
            "role": "assistant",
            "content": content,
        }),
        ModelMessage::ToolCall(call) => serde_json::json!({
            "type": "function_call",
            "call_id": call.id.0,
            "name": call.tool_name,
            "content": call.input,
        }),
        ModelMessage::ToolResult(result) => serde_json::json!({
            "type": "function_call_output",
            "call_id": result.tool_call_id.0,
            "name": result.tool_name,
            "success": result.success,
            "content": result.output_text,
        }),
    }
}

#[cfg(test)]
mod tests;
