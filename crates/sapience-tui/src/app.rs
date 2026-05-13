//! Application state for the TUI.

use std::time::{Duration, Instant};

use sapience_protocol::{ToolCallResult, TurnEvent};
use sapience_runtime::self_update::{
    GoalPlan, IdleSelfUpdateTickReport, IdleSelfUpdateTickStatus, SelfUpdateExecutionReport,
    SelfUpdateOrchestratorReport, SelfUpdateOrchestratorStatus, UpdateProposal,
};
use tokio::sync::mpsc;

use crate::event::TuiEvent;

const MAX_INPUT_HISTORY: usize = 100;
const HELP_NOTICE: &str = "Commands: /help, /clear, /quit, /self-update plan|run|verify|status|cancel|idle-check|idle-watch|idle-stop|changelog|attempts|swe-bench, /settings self-update, /goals\nInput: Enter sends, Alt-Enter adds a line, Up/Down history\nEditing: Ctrl-A/E move, Ctrl-U/K clear, Backspace/Delete edit\nRuntime: Ctrl-C or Esc interrupts a running turn\nScroll: mouse wheel or PageUp/PageDown";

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

/// User-visible phase of the TUI self-update workflow.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SelfUpdatePhase {
    /// No proposal has been created yet.
    Idle,
    /// A proposal and goal plan are ready.
    Planned,
    /// A background model candidate run is active.
    Running,
    /// A verification-only task is active.
    Verifying,
    /// Verification-only task finished.
    Verified,
    /// Idle watch is polling conversation history for update signals.
    IdleWatching,
    /// Full run accepted the candidate.
    Accepted,
    /// Full run rejected the candidate.
    Rejected,
    /// User requested cancellation.
    Cancelled,
    /// Task failed before producing a report.
    Failed,
}

impl SelfUpdatePhase {
    /// Compact label for the status bar and status notice.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Idle => "idle",
            Self::Planned => "planned",
            Self::Running => "running",
            Self::Verifying => "verifying",
            Self::Verified => "verified",
            Self::IdleWatching => "idle-watch",
            Self::Accepted => "accepted",
            Self::Rejected => "rejected",
            Self::Cancelled => "cancelled",
            Self::Failed => "failed",
        }
    }
}

/// TUI-local self-update state.
#[derive(Debug)]
pub struct SelfUpdateViewState {
    /// Current workflow phase.
    pub phase: SelfUpdatePhase,
    /// Latest proposal generated from TUI history.
    pub proposal: Option<UpdateProposal>,
    /// Latest goal plan surfaced to the user.
    pub goal_plan: Option<GoalPlan>,
    /// Latest verification-only report.
    pub verification_report: Option<SelfUpdateExecutionReport>,
    /// Latest full run report.
    pub run_report: Option<SelfUpdateOrchestratorReport>,
    /// Latest idle scheduler report.
    pub idle_report: Option<IdleSelfUpdateTickReport>,
    /// Number of idle watch ticks observed.
    pub idle_watch_ticks: u32,
    /// Active background task id.
    pub active_task_id: Option<u64>,
    /// Last task error.
    pub last_error: Option<String>,
}

impl SelfUpdateViewState {
    /// Creates an empty self-update view state.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            phase: SelfUpdatePhase::Idle,
            proposal: None,
            goal_plan: None,
            verification_report: None,
            run_report: None,
            idle_report: None,
            idle_watch_ticks: 0,
            active_task_id: None,
            last_error: None,
        }
    }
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
    /// Submitted prompts available for keyboard recall.
    pub input_history: Vec<String>,
    /// Current index into input history when browsing with Up/Down.
    pub input_history_index: Option<usize>,
    /// Draft input restored after browsing past the newest history item.
    pub input_history_draft: String,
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
    /// Last non-error status message to display.
    pub notice_message: Option<String>,
    /// Last error message to display.
    pub error_message: Option<String>,
    /// Name of the currently running tool, if any.
    pub active_tool_name: Option<String>,
    /// Current self-update goal plan surfaced in the TUI.
    pub current_goal_plan: Option<GoalPlan>,
    /// Self-update workflow state surfaced in the TUI.
    pub self_update: SelfUpdateViewState,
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
            input_history: Vec::new(),
            input_history_index: None,
            input_history_draft: String::new(),
            scroll_offset: 0,
            auto_scroll: true,
            event_tx,
            should_quit: false,
            tick_count: 0,
            notice_message: None,
            error_message: None,
            active_tool_name: None,
            current_goal_plan: None,
            self_update: SelfUpdateViewState::new(),
        }
    }

    /// Handles a tick event (animations).
    pub const fn tick(&mut self) {
        self.tick_count += 1;
    }

    /// Inserts a character at the current input cursor.
    pub fn insert_input_char(&mut self, ch: char) {
        self.stop_browsing_input_history();
        self.clamp_input_cursor_to_char_boundary();
        self.input_buffer.insert(self.input_cursor, ch);
        self.input_cursor += ch.len_utf8();
    }

    /// Inserts a newline at the current input cursor.
    pub fn insert_input_newline(&mut self) {
        self.insert_input_char('\n');
    }

    /// Deletes the character before the current input cursor.
    pub fn backspace_input_char(&mut self) {
        self.stop_browsing_input_history();
        self.clamp_input_cursor_to_char_boundary();
        if self.input_cursor == 0 {
            return;
        }
        if let Some((start, _)) = self.input_buffer[..self.input_cursor]
            .char_indices()
            .next_back()
        {
            self.input_buffer.drain(start..self.input_cursor);
            self.input_cursor = start;
        }
    }

    /// Deletes the character at the current input cursor.
    pub fn delete_input_char(&mut self) {
        self.stop_browsing_input_history();
        self.clamp_input_cursor_to_char_boundary();
        if self.input_cursor >= self.input_buffer.len() {
            return;
        }
        let end = self.next_input_char_boundary();
        self.input_buffer.drain(self.input_cursor..end);
    }

    /// Moves the input cursor left by one character.
    pub fn move_input_cursor_left(&mut self) {
        self.clamp_input_cursor_to_char_boundary();
        if self.input_cursor == 0 {
            return;
        }
        if let Some((start, _)) = self.input_buffer[..self.input_cursor]
            .char_indices()
            .next_back()
        {
            self.input_cursor = start;
        }
    }

    /// Moves the input cursor right by one character.
    pub fn move_input_cursor_right(&mut self) {
        self.clamp_input_cursor_to_char_boundary();
        if self.input_cursor < self.input_buffer.len() {
            self.input_cursor = self.next_input_char_boundary();
        }
    }

    /// Moves the input cursor to the beginning of the buffer.
    pub const fn move_input_cursor_home(&mut self) {
        self.input_cursor = 0;
    }

    /// Moves the input cursor to the end of the buffer.
    pub const fn move_input_cursor_end(&mut self) {
        self.input_cursor = self.input_buffer.len();
    }

    /// Deletes input before the cursor.
    pub fn clear_input_before_cursor(&mut self) {
        self.stop_browsing_input_history();
        self.clamp_input_cursor_to_char_boundary();
        self.input_buffer.drain(..self.input_cursor);
        self.input_cursor = 0;
    }

    /// Deletes input after the cursor.
    pub fn clear_input_after_cursor(&mut self) {
        self.stop_browsing_input_history();
        self.clamp_input_cursor_to_char_boundary();
        self.input_buffer.drain(self.input_cursor..);
    }

    /// Scrolls the chat view up by a number of rendered lines.
    pub const fn scroll_chat_up(&mut self, lines: usize) {
        self.scroll_offset = self.scroll_offset.saturating_add(lines);
        self.auto_scroll = false;
    }

    /// Scrolls the chat view down by a number of rendered lines.
    pub const fn scroll_chat_down(&mut self, lines: usize) {
        self.scroll_offset = self.scroll_offset.saturating_sub(lines);
        if self.scroll_offset == 0 {
            self.auto_scroll = true;
        }
    }

    /// Returns elapsed runtime for the currently active tool, if any.
    pub fn active_tool_elapsed(&self) -> Option<Duration> {
        let active_name = self.active_tool_name.as_deref()?;
        self.active_tool_calls
            .iter()
            .rev()
            .find(|call| call.name == active_name)
            .map(|call| call.started_at.elapsed())
    }

    /// Marks the current turn interrupted and returns to idle.
    pub fn interrupt_turn(&mut self) {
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
        self.active_tool_calls.clear();
        self.active_tool_name = None;
        self.state = AppState::Idle;
        self.error_message = Some("Turn interrupted".to_owned());
        self.scroll_offset = 0;
        self.auto_scroll = true;
    }

    /// Clears conversation state after the runtime session is cleared.
    pub fn clear_session_view(&mut self) {
        self.messages.clear();
        self.current_streaming_text.clear();
        self.active_tool_calls.clear();
        self.active_tool_name = None;
        self.state = AppState::Idle;
        self.scroll_offset = 0;
        self.auto_scroll = true;
        self.error_message = None;
        self.notice_message = Some("Session cleared".to_owned());
        self.current_goal_plan = None;
        self.self_update = SelfUpdateViewState::new();
    }

    /// Shows TUI help without changing conversation state.
    pub fn show_help(&mut self) {
        self.error_message = None;
        self.notice_message = Some(HELP_NOTICE.to_owned());
        self.scroll_offset = 0;
        self.auto_scroll = true;
    }

    /// Shows a non-error notice without changing conversation state.
    pub fn show_notice(&mut self, notice: impl Into<String>) {
        self.error_message = None;
        self.notice_message = Some(notice.into());
        self.scroll_offset = 0;
        self.auto_scroll = true;
    }

    /// Stores a full self-update proposal and displays its status.
    pub fn set_self_update_proposal(&mut self, proposal: UpdateProposal) {
        self.current_goal_plan = Some(proposal.goal_plan.clone());
        self.self_update.phase = SelfUpdatePhase::Planned;
        self.self_update.goal_plan = Some(proposal.goal_plan.clone());
        self.self_update.proposal = Some(proposal);
        self.self_update.verification_report = None;
        self.self_update.run_report = None;
        self.self_update.idle_report = None;
        self.self_update.active_task_id = None;
        self.self_update.last_error = None;
        self.show_self_update_status();
    }

    /// Marks a background self-update run as active.
    pub fn mark_self_update_running(&mut self, task_id: u64) {
        self.self_update.phase = SelfUpdatePhase::Running;
        self.self_update.active_task_id = Some(task_id);
        self.self_update.last_error = None;
        self.show_self_update_status();
    }

    /// Marks a background verification task as active.
    pub fn mark_self_update_verifying(&mut self, task_id: u64) {
        self.self_update.phase = SelfUpdatePhase::Verifying;
        self.self_update.active_task_id = Some(task_id);
        self.self_update.last_error = None;
        self.show_self_update_status();
    }

    /// Marks a background idle watch as active.
    pub fn mark_self_update_idle_watching(&mut self, task_id: u64) {
        self.self_update.phase = SelfUpdatePhase::IdleWatching;
        self.self_update.active_task_id = Some(task_id);
        self.self_update.idle_watch_ticks = 0;
        self.self_update.last_error = None;
        self.show_self_update_status();
    }

    /// Marks the active self-update task as cancel-requested.
    pub fn mark_self_update_cancelled(&mut self) {
        self.self_update.phase = SelfUpdatePhase::Cancelled;
        self.self_update.active_task_id = None;
        self.self_update.last_error = Some("Cancellation requested".to_owned());
        self.show_self_update_status();
    }

    /// Stores a verification-only report and displays it.
    pub fn set_self_update_verification_report(
        &mut self,
        proposal: UpdateProposal,
        report: SelfUpdateExecutionReport,
    ) {
        self.current_goal_plan = Some(proposal.goal_plan.clone());
        self.self_update.phase = SelfUpdatePhase::Verified;
        self.self_update.goal_plan = Some(proposal.goal_plan.clone());
        self.self_update.proposal = Some(proposal);
        self.self_update.verification_report = Some(report);
        self.self_update.active_task_id = None;
        self.self_update.last_error = None;
        self.show_self_update_status();
    }

    /// Stores a full run report and displays it.
    pub fn set_self_update_run_report(&mut self, report: SelfUpdateOrchestratorReport) {
        if let Some(run_report) = &report.run_report {
            self.current_goal_plan = Some(run_report.proposal.goal_plan.clone());
            self.self_update.goal_plan = Some(run_report.proposal.goal_plan.clone());
            self.self_update.proposal = Some(run_report.proposal.clone());
        } else if let Some(proposal) = &report.analysis.proposal {
            self.current_goal_plan = Some(proposal.goal_plan.clone());
            self.self_update.goal_plan = Some(proposal.goal_plan.clone());
            self.self_update.proposal = Some(proposal.clone());
        }
        self.self_update.phase = match report.status {
            SelfUpdateOrchestratorStatus::Accepted => SelfUpdatePhase::Accepted,
            SelfUpdateOrchestratorStatus::Rejected | SelfUpdateOrchestratorStatus::NoSignals => {
                SelfUpdatePhase::Rejected
            }
            SelfUpdateOrchestratorStatus::Failed => SelfUpdatePhase::Failed,
            SelfUpdateOrchestratorStatus::ProposedOnly => SelfUpdatePhase::Planned,
        };
        self.self_update.verification_report = report
            .run_report
            .as_ref()
            .map(|run| run.verification_report.clone());
        self.self_update.run_report = Some(report);
        self.self_update.active_task_id = None;
        self.self_update.last_error = None;
        self.show_self_update_status();
    }

    /// Stores a self-update task error and displays it.
    pub fn set_self_update_failed(&mut self, error: impl Into<String>) {
        self.self_update.phase = SelfUpdatePhase::Failed;
        self.self_update.active_task_id = None;
        self.self_update.last_error = Some(error.into());
        self.show_self_update_status();
    }

    /// Stores the latest idle tick report and displays it.
    pub fn set_self_update_idle_report(&mut self, tick: u32, report: IdleSelfUpdateTickReport) {
        if let Some(proposal) = &report.proposal {
            self.current_goal_plan = Some(proposal.goal_plan.clone());
            self.self_update.goal_plan = Some(proposal.goal_plan.clone());
            self.self_update.proposal = Some(proposal.clone());
        }
        self.self_update.phase = if report.status == IdleSelfUpdateTickStatus::Proposed
            && self.self_update.active_task_id.is_none()
        {
            SelfUpdatePhase::Planned
        } else {
            SelfUpdatePhase::IdleWatching
        };
        self.self_update.idle_watch_ticks = tick;
        self.self_update.idle_report = Some(report);
        self.self_update.last_error = None;
        self.show_self_update_status();
    }

    /// Shows the current goal plan if one has been generated.
    pub fn show_goals(&mut self) {
        let Some(goal_plan) = self
            .self_update
            .goal_plan
            .as_ref()
            .or(self.current_goal_plan.as_ref())
        else {
            self.show_notice("No active goal plan. Run /self-update after a conversation signal.");
            return;
        };
        self.show_notice(render_goal_plan_notice("Current goal plan", goal_plan));
    }

    /// Shows the current self-update workflow status.
    pub fn show_self_update_status(&mut self) {
        self.show_notice(render_self_update_status(&self.self_update));
    }

    /// Records a submitted prompt for later keyboard recall.
    pub fn record_input_history(&mut self, prompt: &str) {
        if prompt.trim().is_empty() {
            return;
        }
        if self.input_history.last().is_none_or(|last| last != prompt) {
            self.input_history.push(prompt.to_owned());
            if self.input_history.len() > MAX_INPUT_HISTORY {
                self.input_history.remove(0);
            }
        }
        self.input_history_index = None;
        self.input_history_draft.clear();
    }

    /// Recalls the previous submitted prompt into the input buffer.
    pub fn recall_previous_input(&mut self) {
        if self.input_history.is_empty() {
            return;
        }
        let index = if let Some(index) = self.input_history_index {
            index.saturating_sub(1)
        } else {
            self.input_history_draft.clone_from(&self.input_buffer);
            self.input_history.len().saturating_sub(1)
        };
        self.input_history_index = Some(index);
        self.input_buffer.clone_from(&self.input_history[index]);
        self.move_input_cursor_end();
    }

    /// Recalls the next submitted prompt, or restores the draft after newest history.
    pub fn recall_next_input(&mut self) {
        let Some(index) = self.input_history_index else {
            return;
        };
        let next_index = index + 1;
        if next_index < self.input_history.len() {
            self.input_history_index = Some(next_index);
            self.input_buffer
                .clone_from(&self.input_history[next_index]);
        } else {
            self.input_history_index = None;
            self.input_buffer = std::mem::take(&mut self.input_history_draft);
        }
        self.move_input_cursor_end();
    }

    fn stop_browsing_input_history(&mut self) {
        if self.input_history_index.is_some() {
            self.input_history_index = None;
            self.input_history_draft.clear();
        }
    }

    fn clamp_input_cursor_to_char_boundary(&mut self) {
        self.input_cursor = self.input_cursor.min(self.input_buffer.len());
        while !self.input_buffer.is_char_boundary(self.input_cursor) {
            self.input_cursor -= 1;
        }
    }

    fn next_input_char_boundary(&self) -> usize {
        self.input_buffer[self.input_cursor..]
            .char_indices()
            .nth(1)
            .map_or(self.input_buffer.len(), |(offset, _)| {
                self.input_cursor + offset
            })
    }

    /// Handles a runtime `TurnEvent`.
    pub fn handle_turn_event(&mut self, event: TurnEvent) {
        match event {
            TurnEvent::TurnStarted { .. } => {
                self.state = AppState::Busy;
                self.error_message = None;
                self.notice_message = None;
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
            TurnEvent::ToolCallFinished { result, .. } => self.handle_tool_call_finished(result),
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
                self.notice_message = None;
                self.state = AppState::Idle;
            }
        }
    }

    fn handle_tool_call_finished(&mut self, mut result: ToolCallResult) {
        let elapsed = self
            .active_tool_calls
            .iter()
            .find(|tc| tc.call_id == result.tool_call_id.0)
            .map(|tc| tc.started_at.elapsed());
        if let Some(elapsed) = elapsed {
            attach_tool_elapsed_metadata(&mut result, elapsed);
        }
        self.active_tool_calls
            .retain(|tc| tc.call_id != result.tool_call_id.0);
        self.active_tool_name = None;
        if let Some(message) = self
            .messages
            .iter_mut()
            .rev()
            .find(|message| message.tool_call_id.as_deref() == Some(&result.tool_call_id.0))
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
}

fn render_goal_plan_notice(title: &str, goal_plan: &GoalPlan) -> String {
    let mut lines = vec![title.to_owned()];
    append_goal_plan_summary(&mut lines, goal_plan);
    lines.join("\n")
}

fn render_self_update_status(state: &SelfUpdateViewState) -> String {
    let mut lines = vec![format!("Self-update: {}", state.phase.label())];
    if let Some(task_id) = state.active_task_id {
        lines.push(format!("Task: #{task_id}"));
    }
    if let Some(error) = &state.last_error {
        lines.push(format!("Last error: {error}"));
    }
    if state.idle_watch_ticks > 0 {
        lines.push(format!("Idle watch ticks: {}", state.idle_watch_ticks));
    }
    if let Some(proposal) = &state.proposal {
        lines.push(format!("Proposal: {} ({})", proposal.title, proposal.id));
        lines.push(format!("Kind: {:?}", proposal.kind));
        if !proposal.target_modules.is_empty() {
            lines.push(format!(
                "Targets: {}",
                proposal
                    .target_modules
                    .iter()
                    .take(5)
                    .cloned()
                    .collect::<Vec<_>>()
                    .join(", ")
            ));
        }
        if !proposal.implementation_steps.is_empty() {
            lines.push("Implementation steps:".to_owned());
            lines.extend(
                proposal
                    .implementation_steps
                    .iter()
                    .take(4)
                    .map(|step| format!("- {step}")),
            );
        }
    }
    if let Some(goal_plan) = &state.goal_plan {
        append_goal_plan_summary(&mut lines, goal_plan);
    }
    if let Some(report) = &state.verification_report {
        append_execution_report_summary(&mut lines, report);
    }
    if let Some(report) = &state.idle_report {
        lines.push(format!(
            "Idle tick: {:?} - {}",
            report.status, report.summary
        ));
        if !report.skipped_reasons.is_empty() {
            lines.push(format!("Idle skip reasons: {:?}", report.skipped_reasons));
        }
    }
    if let Some(report) = &state.run_report {
        append_run_report_summary(&mut lines, report);
    }
    lines.join("\n")
}

fn append_goal_plan_summary(lines: &mut Vec<String>, goal_plan: &GoalPlan) {
    lines.push(format!("Rationale: {}", goal_plan.rationale));
    if !goal_plan.active_goals.is_empty() {
        lines.push("Active goals:".to_owned());
        lines.extend(goal_plan.active_goals.iter().take(5).map(|goal| {
            format!(
                "- [{:?}] [{:?}] {}",
                goal.priority, goal.status, goal.description
            )
        }));
    }
    if !goal_plan.next_steps.is_empty() {
        lines.push("Next steps:".to_owned());
        lines.extend(
            goal_plan
                .next_steps
                .iter()
                .take(5)
                .map(|step| format!("- {step}")),
        );
    }
}

fn append_execution_report_summary(lines: &mut Vec<String>, report: &SelfUpdateExecutionReport) {
    lines.push(format!("Verification: {}", report.summary));
    lines.push(format!(
        "Comparison: accepted={} reason={}",
        report.comparison.accepted, report.comparison.reason
    ));
    lines.push(format!(
        "SWE-bench gate: evaluated={} accepted={} baseline={:?} candidate={:?}",
        report.swe_bench_gate.evaluated,
        report.swe_bench_gate.accepted,
        report.swe_bench_gate.baseline_score,
        report.swe_bench_gate.candidate_score
    ));
    lines.push(format!(
        "Commands: baseline={} candidate={} rollback-preview={}",
        report.baseline_results.len(),
        report.candidate_results.len(),
        report.rollback_preview.len()
    ));
}

fn append_run_report_summary(lines: &mut Vec<String>, report: &SelfUpdateOrchestratorReport) {
    lines.push(format!("Run: {:?} - {}", report.status, report.summary));
    lines.push(format!(
        "Attempts: {}/{}",
        report.attempt_count, report.max_candidate_attempts
    ));
    if let Some(run_report) = &report.run_report {
        lines.push(format!(
            "Runner: {:?} - {}",
            run_report.status, run_report.summary
        ));
        if let Some(changelog_path) = &run_report.git_trace.changelog_path {
            lines.push(format!("Changelog: {changelog_path}"));
        }
        if let Some(commit) = &run_report.git_trace.accepted_commit {
            lines.push(format!("Accepted commit: {commit}"));
        } else {
            lines.push("Accepted commit: none".to_owned());
        }
        if let Some(commit) = &run_report.git_trace.attempt_commit {
            lines.push(format!("Attempt commit: {commit}"));
        }
        if let Some(workspace) = &run_report.git_trace.attempt_workspace {
            lines.push(format!("Attempt workspace: {workspace}"));
        }
        lines.push(format!(
            "Rollback commands: {} | Commit commands: {}",
            run_report.rollback_results.len(),
            run_report.commit_results.len()
        ));
    }
    if !report.attempts.is_empty() {
        lines.push("Recent attempts:".to_owned());
        lines.extend(report.attempts.iter().rev().take(3).map(|attempt| {
            format!(
                "- #{}/{} {:?}: {}",
                attempt.attempt, report.max_candidate_attempts, attempt.status, attempt.summary
            )
        }));
    }
}

fn attach_tool_elapsed_metadata(result: &mut ToolCallResult, elapsed: Duration) {
    let elapsed_ms = u64::try_from(elapsed.as_millis()).unwrap_or(u64::MAX);
    if let Some(metadata) = result.metadata.as_object_mut() {
        metadata.insert(
            "elapsed_ms".to_owned(),
            serde_json::Value::Number(elapsed_ms.into()),
        );
    } else {
        result.metadata = serde_json::json!({ "elapsed_ms": elapsed_ms });
    }
}

#[cfg(test)]
mod tests {
    use sapience_protocol::{ToolCall, ToolCallId, ToolCallResult, TurnEvent, TurnId};
    use tokio::sync::mpsc;

    use sapience_runtime::self_update::{GoalItem, GoalPlan, GoalPriority, GoalStatus};

    use super::{App, AppState, ChatMessage, MessageRole};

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
        app.active_tool_calls[0].started_at = std::time::Instant::now()
            .checked_sub(std::time::Duration::from_millis(1_234))
            .expect("test elapsed duration should be valid");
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
        let result = app.messages[0]
            .tool_result
            .as_ref()
            .expect("tool result should be attached to the call message");
        assert!(
            result.metadata["elapsed_ms"]
                .as_u64()
                .is_some_and(|ms| ms >= 1_000)
        );
    }

    #[test]
    fn unicode_input_editing_keeps_cursor_on_char_boundaries() {
        let (tx, _rx) = mpsc::channel(1);
        let mut app = App::new(tx);

        app.insert_input_char('你');
        app.insert_input_char('好');
        app.move_input_cursor_left();
        app.insert_input_char('，');
        app.backspace_input_char();
        app.move_input_cursor_right();
        app.backspace_input_char();

        assert_eq!(app.input_buffer, "你");
        assert!(app.input_buffer.is_char_boundary(app.input_cursor));
        assert_eq!(app.input_cursor, "你".len());
    }

    #[test]
    fn input_newline_inserts_multiline_prompt_at_cursor() {
        let (tx, _rx) = mpsc::channel(1);
        let mut app = App::new(tx);

        app.insert_input_char('a');
        app.insert_input_char('b');
        app.move_input_cursor_left();
        app.insert_input_newline();

        assert_eq!(app.input_buffer, "a\nb");
        assert_eq!(app.input_cursor, "a\n".len());
    }

    #[test]
    fn delete_input_char_removes_full_unicode_scalar() {
        let (tx, _rx) = mpsc::channel(1);
        let mut app = App::new(tx);

        app.insert_input_char('a');
        app.insert_input_char('你');
        app.insert_input_char('b');
        app.move_input_cursor_left();
        app.move_input_cursor_left();
        app.delete_input_char();

        assert_eq!(app.input_buffer, "ab");
        assert_eq!(app.input_cursor, 1);
    }

    #[test]
    fn chat_scroll_helpers_toggle_auto_scroll() {
        let (tx, _rx) = mpsc::channel(1);
        let mut app = App::new(tx);

        app.scroll_chat_up(10);
        assert_eq!(app.scroll_offset, 10);
        assert!(!app.auto_scroll);

        app.scroll_chat_down(4);
        assert_eq!(app.scroll_offset, 6);
        assert!(!app.auto_scroll);

        app.scroll_chat_down(10);
        assert_eq!(app.scroll_offset, 0);
        assert!(app.auto_scroll);
    }

    #[test]
    fn active_tool_elapsed_uses_matching_active_tool_call() {
        let (tx, _rx) = mpsc::channel(1);
        let mut app = App::new(tx);
        app.active_tool_name = Some("exec_command".to_owned());
        app.active_tool_calls.push(super::ToolCallEntry {
            name: "other".to_owned(),
            call_id: "call-other".to_owned(),
            started_at: std::time::Instant::now(),
        });
        app.active_tool_calls.push(super::ToolCallEntry {
            name: "exec_command".to_owned(),
            call_id: "call-1".to_owned(),
            started_at: std::time::Instant::now()
                .checked_sub(std::time::Duration::from_millis(1_234))
                .expect("test elapsed duration should be valid"),
        });

        assert!(
            app.active_tool_elapsed()
                .is_some_and(|elapsed| { elapsed >= std::time::Duration::from_millis(1_000) })
        );
    }

    #[test]
    fn input_history_recalls_prompts_and_restores_draft() {
        let (tx, _rx) = mpsc::channel(1);
        let mut app = App::new(tx);

        app.record_input_history("first");
        app.record_input_history("second");
        app.insert_input_char('草');
        app.insert_input_char('稿');

        app.recall_previous_input();
        assert_eq!(app.input_buffer, "second");
        assert_eq!(app.input_cursor, "second".len());

        app.recall_previous_input();
        assert_eq!(app.input_buffer, "first");

        app.recall_next_input();
        assert_eq!(app.input_buffer, "second");

        app.recall_next_input();
        assert_eq!(app.input_buffer, "草稿");
        assert!(app.input_history_index.is_none());
        assert_eq!(app.input_cursor, "草稿".len());
    }

    #[test]
    fn input_history_skips_blank_prompts_and_adjacent_duplicates() {
        let (tx, _rx) = mpsc::channel(1);
        let mut app = App::new(tx);

        app.record_input_history("   ");
        app.record_input_history("repeat");
        app.record_input_history("repeat");
        app.record_input_history("other");
        app.record_input_history("repeat");

        assert_eq!(
            app.input_history,
            vec!["repeat".to_owned(), "other".to_owned(), "repeat".to_owned()]
        );
    }

    #[test]
    fn editing_recalled_input_exits_history_browsing() {
        let (tx, _rx) = mpsc::channel(1);
        let mut app = App::new(tx);

        app.record_input_history("previous");
        app.recall_previous_input();
        app.insert_input_char('!');

        assert!(app.input_history_index.is_none());
        assert_eq!(app.input_buffer, "previous!");
    }

    #[test]
    fn readline_clear_helpers_preserve_unicode_boundaries() {
        let (tx, _rx) = mpsc::channel(1);
        let mut app = App::new(tx);

        app.insert_input_char('你');
        app.insert_input_char('好');
        app.insert_input_char('a');
        app.move_input_cursor_left();
        app.clear_input_before_cursor();

        assert_eq!(app.input_buffer, "a");
        assert_eq!(app.input_cursor, 0);

        app.insert_input_char('中');
        app.insert_input_char('文');
        app.clear_input_after_cursor();

        assert_eq!(app.input_buffer, "中文");
        assert!(app.input_buffer.is_char_boundary(app.input_cursor));
    }

    #[test]
    fn interrupt_turn_flushes_partial_text_and_returns_to_idle() {
        let (tx, _rx) = mpsc::channel(1);
        let mut app = App::new(tx);
        app.state = AppState::Busy;
        app.active_tool_name = Some("exec_command".to_owned());
        app.active_tool_calls.push(super::ToolCallEntry {
            name: "exec_command".to_owned(),
            call_id: "call-1".to_owned(),
            started_at: std::time::Instant::now(),
        });
        app.current_streaming_text = "partial".to_owned();

        app.interrupt_turn();

        assert!(matches!(app.state, AppState::Idle));
        assert_eq!(app.active_tool_calls.len(), 0);
        assert!(app.active_tool_name.is_none());
        assert_eq!(app.current_streaming_text, "");
        assert_eq!(app.messages.len(), 1);
        assert!(matches!(app.messages[0].role, MessageRole::Assistant));
        assert_eq!(app.messages[0].content, "partial");
        assert_eq!(app.error_message.as_deref(), Some("Turn interrupted"));
        assert!(app.auto_scroll);
    }

    #[test]
    fn clear_session_view_resets_conversation_but_keeps_prompt_history() {
        let (tx, _rx) = mpsc::channel(1);
        let mut app = App::new(tx);
        app.record_input_history("remember this");
        app.messages.push(ChatMessage {
            role: MessageRole::User,
            content: "hello".to_owned(),
            timestamp: std::time::Instant::now(),
            tool_call_id: None,
            tool_input: None,
            tool_result: None,
        });
        app.current_streaming_text = "partial".to_owned();
        app.active_tool_name = Some("exec_command".to_owned());
        app.error_message = Some("old error".to_owned());
        app.state = AppState::Busy;

        app.clear_session_view();

        assert!(app.messages.is_empty());
        assert_eq!(app.current_streaming_text, "");
        assert!(app.active_tool_name.is_none());
        assert!(matches!(app.state, AppState::Idle));
        assert_eq!(app.notice_message.as_deref(), Some("Session cleared"));
        assert!(app.error_message.is_none());
        assert_eq!(app.input_history, vec!["remember this".to_owned()]);
    }

    #[test]
    fn show_help_sets_notice_without_clearing_conversation() {
        let (tx, _rx) = mpsc::channel(1);
        let mut app = App::new(tx);
        app.messages.push(ChatMessage {
            role: MessageRole::User,
            content: "hello".to_owned(),
            timestamp: std::time::Instant::now(),
            tool_call_id: None,
            tool_input: None,
            tool_result: None,
        });
        app.error_message = Some("old error".to_owned());

        app.show_help();

        assert_eq!(app.messages.len(), 1);
        assert!(
            app.notice_message.as_deref().is_some_and(|notice| {
                notice.contains("/clear") && notice.contains("Alt-Enter")
            })
        );
        assert!(app.error_message.is_none());
        assert!(app.auto_scroll);
    }

    #[test]
    fn show_goals_renders_current_self_update_plan() {
        let (tx, _rx) = mpsc::channel(1);
        let mut app = App::new(tx);

        let goal_plan = GoalPlan {
            active_goals: vec![GoalItem {
                id: "goal-1".to_owned(),
                description: "Fix flaky tool output".to_owned(),
                priority: GoalPriority::Required,
                status: GoalStatus::Active,
            }],
            retained_goals: Vec::new(),
            retired_goals: Vec::new(),
            rationale: "Tool failures appeared in history.".to_owned(),
            next_steps: vec!["Inspect sapience-tools".to_owned()],
        };
        app.current_goal_plan = Some(goal_plan.clone());
        app.self_update.goal_plan = Some(goal_plan);

        app.show_goals();

        let notice = app
            .notice_message
            .as_deref()
            .expect("goal notice should be shown");
        assert!(notice.contains("Current goal plan"));
        assert!(notice.contains("Fix flaky tool output"));
        assert!(notice.contains("Inspect sapience-tools"));
    }
}
