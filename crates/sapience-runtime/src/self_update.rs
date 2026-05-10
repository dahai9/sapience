//! Planning primitives for traceable Sapience self-update proposals.

use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, anyhow, bail};
use serde::{Deserialize, Serialize};

use crate::history_analyzer::analyze_history_text;

const DEFAULT_SWE_SMOKE_COMMAND: &str = "just swe-smoke";
const DEFAULT_CHANGELOG_PATH: &str = "docs/self-update-changelog.md";
const MAX_COMMAND_OUTPUT_BYTES: usize = 20_000;

/// Observed signal category used to locate weak modules.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum RuntimeSignalKind {
    /// A user described friction, confusion, or missing ergonomics.
    UserFriction,
    /// A tool call failed or returned unusable output.
    ToolFailure,
    /// A test, benchmark, or smoke command failed.
    TestFailure,
    /// Runtime loop behavior looked inefficient or brittle.
    RuntimeLoop,
    /// General module maintainability concern.
    ModuleQuality,
}

/// Severity for a runtime or history signal.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Serialize, Deserialize)]
pub enum SignalSeverity {
    /// Informational signal.
    Low,
    /// Work should be planned soon.
    Medium,
    /// Work is blocking correctness or usability.
    High,
}

/// A normalized signal mined from conversation history, runtime events, or tests.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct RuntimeSignal {
    /// Module or crate that appears to need improvement.
    pub module: String,
    /// Signal category.
    pub kind: RuntimeSignalKind,
    /// Signal severity.
    pub severity: SignalSeverity,
    /// Short problem summary.
    pub summary: String,
    /// Concrete snippets, event names, or command output that justify the signal.
    pub evidence: Vec<String>,
}

/// A user-requested feature that should be translated into an update proposal.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct FeatureRequest {
    /// The requested capability.
    pub request: String,
    /// User-visible conditions that should hold after implementation.
    pub acceptance_criteria: Vec<String>,
    /// Candidate modules to inspect or edit first.
    pub target_modules: Vec<String>,
}

impl FeatureRequest {
    /// Creates a request with no predeclared criteria or target modules.
    #[must_use]
    pub fn new(request: impl Into<String>) -> Self {
        Self {
            request: request.into(),
            acceptance_criteria: Vec::new(),
            target_modules: Vec::new(),
        }
    }
}

/// Priority assigned to a goal-driven planning item.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum GoalPriority {
    /// Required for accepting the update.
    Required,
    /// Important but subordinate to required safety gates.
    High,
    /// Useful follow-up or investigation work.
    Normal,
}

/// Status assigned to a planning goal.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum GoalStatus {
    /// Goal is currently active.
    Active,
    /// Goal is blocked by a missing signal, failing command, or user decision.
    Blocked,
    /// Goal has already been satisfied by the current state.
    Satisfied,
}

/// A goal that can be adjusted as request and runtime state change.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct GoalItem {
    /// Stable local identifier.
    pub id: String,
    /// Human-readable goal.
    pub description: String,
    /// Goal priority.
    pub priority: GoalPriority,
    /// Current status.
    pub status: GoalStatus,
}

/// Goal adaptation output for a request plus observed system state.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct GoalPlan {
    /// Goals that should drive the next update attempt.
    pub active_goals: Vec<GoalItem>,
    /// Goals retained from prior state.
    pub retained_goals: Vec<GoalItem>,
    /// Goals retired because they are already satisfied or no longer relevant.
    pub retired_goals: Vec<GoalItem>,
    /// Why this goal set was selected.
    pub rationale: String,
    /// Ordered next actions.
    pub next_steps: Vec<String>,
}

/// A command that must be executed through Sapience's sandbox-aware shell tool.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct CommandPlan {
    /// Purpose of the command.
    pub label: String,
    /// Model-visible tool that should execute the command.
    pub tool_name: String,
    /// Shell command payload for `exec_command`.
    pub cmd: String,
    /// Workspace-relative working directory.
    pub workdir: String,
    /// Timeout in milliseconds.
    pub timeout_ms: u64,
    /// Whether the command is expected to run under the normal sandbox policy.
    pub sandbox_required: bool,
}

/// A candidate update hook command run before verification.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct CandidateUpdateCommand {
    /// Safe workspace-confined command to execute.
    pub command: CommandPlan,
}

impl CandidateUpdateCommand {
    /// Creates a candidate update command that uses the existing command plan type.
    #[must_use]
    pub const fn new(command: CommandPlan) -> Self {
        Self { command }
    }
}

impl CommandPlan {
    /// Creates a command plan that uses the existing `exec_command` tool.
    #[must_use]
    pub fn exec(label: impl Into<String>, cmd: impl Into<String>, timeout_ms: u64) -> Self {
        Self {
            label: label.into(),
            tool_name: "exec_command".to_owned(),
            cmd: cmd.into(),
            workdir: ".".to_owned(),
            timeout_ms,
            sandbox_required: true,
        }
    }
}

/// Baseline-vs-candidate verification contract for a proposed update.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct VerificationPipeline {
    /// Commands to run before applying the candidate change.
    pub baseline_commands: Vec<CommandPlan>,
    /// Commands to run after applying the candidate change.
    pub candidate_commands: Vec<CommandPlan>,
    /// SWE smoke benchmark hook for non-regression.
    pub swe_smoke_command: CommandPlan,
    /// Rule used to accept or reject the candidate.
    pub acceptance_rule: String,
}

/// Git traceability plan for the proposal.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct GitTracePlan {
    /// Command that captures the baseline revision.
    pub baseline_ref_command: CommandPlan,
    /// Suggested candidate branch name.
    pub candidate_branch: String,
    /// Changelog file to update for this proposal.
    pub changelog_path: String,
    /// Commit message template for the accepted update.
    pub commit_message_template: String,
}

/// Rollback procedure used when candidate verification loses to baseline.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct RollbackPlan {
    /// Condition that triggers rollback.
    pub trigger: String,
    /// Commands to restore the baseline state.
    pub commands: Vec<CommandPlan>,
}

/// Proposal source.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum UpdateProposalKind {
    /// Proposal was derived from observed weak-module signals.
    Improvement,
    /// Proposal was derived from a direct user feature request.
    Feature,
}

/// A traceable candidate update that Sapience can execute in later turns.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct UpdateProposal {
    /// Stable proposal identifier.
    pub id: String,
    /// Proposal source.
    pub kind: UpdateProposalKind,
    /// Short title.
    pub title: String,
    /// Why this update is worth attempting.
    pub rationale: String,
    /// Modules that should be inspected or changed first.
    pub target_modules: Vec<String>,
    /// Goal-driven plan for this proposal.
    pub goal_plan: GoalPlan,
    /// Ordered implementation steps.
    pub implementation_steps: Vec<String>,
    /// Baseline/candidate verification pipeline.
    pub verification: VerificationPipeline,
    /// Rollback plan if candidate verification regresses.
    pub rollback: RollbackPlan,
    /// Git traceability requirements.
    pub git: GitTracePlan,
    /// Markdown changelog body for this proposal.
    pub changelog: String,
}

/// One verification result from a baseline or candidate run.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct VerificationRunResult {
    /// Run label.
    pub label: String,
    /// Whether the run succeeded.
    pub success: bool,
    /// Optional numeric score, where larger is better.
    pub score: Option<f64>,
    /// Short command output summary.
    pub output_summary: String,
}

/// Result from executing one planned command.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CommandExecutionResult {
    /// Command label from the plan.
    pub label: String,
    /// Original command text.
    pub cmd: String,
    /// Workspace-relative working directory.
    pub workdir: String,
    /// Whether the command exited successfully.
    pub success: bool,
    /// Process exit code, if available.
    pub exit_code: Option<i32>,
    /// Whether the command timed out.
    pub timed_out: bool,
    /// Captured stdout, truncated for report safety.
    pub stdout: String,
    /// Captured stderr, truncated for report safety.
    pub stderr: String,
    /// Parsed numeric score from output, if present.
    pub score: Option<f64>,
    /// Runtime duration in milliseconds.
    pub duration_ms: u128,
}

/// Controls how much of a proposal verification plan should run.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct SelfUpdateExecutionOptions {
    /// Which baseline/candidate phases to run.
    pub verification_scope: VerificationScope,
    /// Run the SWE smoke benchmark command.
    pub run_swe_smoke: bool,
    /// How rollback should be represented in the report.
    pub rollback_mode: RollbackMode,
}

/// Baseline/candidate phases selected for execution.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum VerificationScope {
    /// Run baseline and candidate commands.
    BaselineAndCandidate,
    /// Run only baseline commands.
    BaselineOnly,
    /// Run only candidate commands.
    CandidateOnly,
}

impl VerificationScope {
    const fn runs_baseline(self) -> bool {
        matches!(self, Self::BaselineAndCandidate | Self::BaselineOnly)
    }

    const fn runs_candidate(self) -> bool {
        matches!(self, Self::BaselineAndCandidate | Self::CandidateOnly)
    }
}

/// Rollback reporting policy. Rollback commands are never executed automatically.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum RollbackMode {
    /// Include rollback commands as an explicit preview when verification rejects a candidate.
    Preview,
    /// Omit rollback commands from the report.
    Suppress,
}

impl Default for SelfUpdateExecutionOptions {
    fn default() -> Self {
        Self {
            verification_scope: VerificationScope::BaselineAndCandidate,
            run_swe_smoke: false,
            rollback_mode: RollbackMode::Preview,
        }
    }
}

/// Full report from executing proposal verification.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SelfUpdateExecutionReport {
    /// Proposal identifier.
    pub proposal_id: String,
    /// Baseline command results.
    pub baseline_results: Vec<CommandExecutionResult>,
    /// Candidate command results.
    pub candidate_results: Vec<CommandExecutionResult>,
    /// Optional SWE smoke result.
    pub swe_smoke_result: Option<CommandExecutionResult>,
    /// Structured benchmark scores parsed from command output.
    pub scorecard: VerificationScorecard,
    /// Baseline-vs-candidate comparison.
    pub comparison: VerificationComparison,
    /// Rollback commands that were only previewed, not executed.
    pub rollback_preview: Vec<CommandPlan>,
    /// Report-level summary.
    pub summary: String,
}

/// Input source for one self-update cycle.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum SelfUpdateRunSource {
    /// Build a proposal from a direct feature request.
    FeatureRequest(FeatureRequest),
    /// Build a proposal from conversation/history/runtime text.
    History(String),
}

/// Rollback policy for rejected self-update cycles.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub enum SelfUpdateRollbackPolicy {
    /// Do not run rollback; include a preview only.
    #[default]
    PreviewOnly,
    /// Run non-interactive git rollback commands against the captured baseline.
    Execute,
}

/// Commit policy for accepted self-update cycles.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub enum SelfUpdateCommitPolicy {
    /// Do not create a commit.
    #[default]
    NoCommit,
    /// Stage all workspace changes and commit with the configured message.
    Commit,
}

/// Options for a complete self-update cycle.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct SelfUpdateRunOptions {
    /// Candidate code-update commands to run after baseline capture.
    pub candidate_commands: Vec<CandidateUpdateCommand>,
    /// Optional verification override, useful for local dry runs and tests.
    pub verification_override: Option<VerificationPipeline>,
    /// Verification execution options.
    pub verification: SelfUpdateExecutionOptions,
    /// Rejected-change rollback behavior.
    pub rollback_policy: SelfUpdateRollbackPolicy,
    /// Accepted-change commit behavior.
    pub commit_policy: SelfUpdateCommitPolicy,
    /// Workspace-relative changelog path for accepted updates.
    pub changelog_path: PathBuf,
    /// Commit message used when commit policy is enabled.
    pub commit_message: String,
}

impl Default for SelfUpdateRunOptions {
    fn default() -> Self {
        Self {
            candidate_commands: Vec::new(),
            verification_override: None,
            verification: SelfUpdateExecutionOptions::default(),
            rollback_policy: SelfUpdateRollbackPolicy::PreviewOnly,
            commit_policy: SelfUpdateCommitPolicy::NoCommit,
            changelog_path: PathBuf::from(DEFAULT_CHANGELOG_PATH),
            commit_message: "self-update-accepted-change".to_owned(),
        }
    }
}

/// Final state for a self-update cycle.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum SelfUpdateRunStatus {
    /// Candidate verification accepted the update.
    Accepted,
    /// Candidate verification rejected the update and rollback was only previewed.
    RejectedPreviewRollback,
    /// Candidate verification rejected the update and rollback was executed.
    RejectedRolledBack,
}

/// Git metadata captured during a self-update cycle.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct SelfUpdateGitTrace {
    /// Baseline commit before candidate commands.
    pub baseline_ref: String,
    /// Final commit after accept/rollback.
    pub final_ref: String,
    /// Commit created by this run, if commit policy was enabled and accepted.
    pub accepted_commit: Option<String>,
    /// Changelog path written for accepted updates.
    pub changelog_path: Option<String>,
}

/// Full report for a complete self-update cycle.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SelfUpdateRunReport {
    /// Proposal generated for this run.
    pub proposal: UpdateProposal,
    /// Candidate update command results.
    pub candidate_update_results: Vec<CommandExecutionResult>,
    /// Verification report.
    pub verification_report: SelfUpdateExecutionReport,
    /// Rollback command results when rollback was explicitly enabled.
    pub rollback_results: Vec<CommandExecutionResult>,
    /// Commit command results when commit was explicitly enabled.
    pub commit_results: Vec<CommandExecutionResult>,
    /// Git trace metadata.
    pub git_trace: SelfUpdateGitTrace,
    /// Final cycle status.
    pub status: SelfUpdateRunStatus,
    /// Human-readable summary.
    pub summary: String,
}

/// Policy gates for one deterministic idle self-update check.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct IdleSelfUpdatePolicy {
    /// Whether idle self-update checks are allowed at all.
    pub enabled: bool,
    /// Minimum observed idle duration before considering a proposal.
    pub min_idle_seconds: u64,
    /// Require a clean git worktree before proposing or running an idle update.
    pub require_clean_worktree: bool,
    /// Maximum number of idle update runs allowed in the current caller-defined window.
    pub max_runs_per_window: u32,
}

impl Default for IdleSelfUpdatePolicy {
    fn default() -> Self {
        Self {
            enabled: true,
            min_idle_seconds: 0,
            require_clean_worktree: false,
            max_runs_per_window: 1,
        }
    }
}

/// Input source for an idle self-update tick.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum IdleSelfUpdateSource {
    /// Conversation or runtime history text to mine for weak-module signals.
    History(String),
    /// Already-normalized runtime signals.
    Signals(Vec<RuntimeSignal>),
}

/// Whether an idle tick should only propose or should execute a supplied candidate.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum IdleSelfUpdateMode {
    /// Return a proposal and adapted goals without mutating the workspace.
    ProposalOnly,
    /// Run a complete self-update cycle with explicitly supplied candidate commands.
    Run(Box<SelfUpdateRunOptions>),
}

/// One deterministic idle scheduler input.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct IdleSelfUpdateTick {
    /// How long Sapience has been idle, as observed by the caller.
    pub idle_seconds: u64,
    /// Number of idle self-update runs already started in the caller-defined window.
    pub runs_started_in_window: u32,
    /// History or runtime state used to adapt goals.
    pub source: IdleSelfUpdateSource,
    /// Proposal-only or explicit run mode.
    pub mode: IdleSelfUpdateMode,
}

/// Reason an idle self-update tick did not produce or run a proposal.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum IdleSelfUpdateSkipReason {
    /// Policy disabled idle updates.
    Disabled,
    /// The observed idle duration is below policy.
    NotIdleLongEnough {
        /// Observed idle duration.
        idle_seconds: u64,
        /// Required idle duration.
        min_idle_seconds: u64,
    },
    /// The caller-defined run window is already exhausted.
    RunLimitReached {
        /// Runs already started in the window.
        runs_started_in_window: u32,
        /// Maximum allowed runs in the window.
        max_runs_per_window: u32,
    },
    /// Policy required a clean worktree but git status reported changes.
    DirtyWorktree {
        /// Short git status output.
        status: String,
    },
    /// History/signal input did not contain an actionable self-improvement signal.
    NoActionableHistorySignals,
}

/// Final state for an idle self-update tick.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum IdleSelfUpdateTickStatus {
    /// No proposal or run occurred.
    Skipped,
    /// A proposal was produced without mutating the workspace.
    Proposed,
    /// A complete self-update cycle was run.
    Ran,
}

/// Output from one idle self-update tick.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct IdleSelfUpdateTickReport {
    /// Tick status.
    pub status: IdleSelfUpdateTickStatus,
    /// Skip reasons when status is skipped.
    pub skipped_reasons: Vec<IdleSelfUpdateSkipReason>,
    /// Idle proposal, when one was produced.
    pub proposal: Option<UpdateProposal>,
    /// Goal adaptation extracted from the proposal or system state.
    pub goal_plan: Option<GoalPlan>,
    /// Complete runner report when mode executed a candidate.
    pub run_report: Option<SelfUpdateRunReport>,
    /// Human-readable summary.
    pub summary: String,
}

/// Candidate-vs-baseline comparison result.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct VerificationComparison {
    /// Whether the candidate should be kept.
    pub accepted: bool,
    /// Human-readable decision reason.
    pub reason: String,
    /// Baseline score used in the decision.
    pub baseline_score: Option<f64>,
    /// Candidate score used in the decision.
    pub candidate_score: Option<f64>,
}

/// Verification phase that produced a benchmark score.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum BenchmarkPhase {
    /// Score came from baseline verification before candidate updates.
    Baseline,
    /// Score came from candidate verification after candidate updates.
    Candidate,
    /// Score came from the optional SWE smoke gate.
    SweSmoke,
}

/// One parsed benchmark score from a verification command.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BenchmarkScore {
    /// Normalized benchmark name used for baseline/candidate matching.
    pub name: String,
    /// Verification phase that produced this score.
    pub phase: BenchmarkPhase,
    /// Original command label.
    pub label: String,
    /// Original command text.
    pub cmd: String,
    /// Parsed numeric score.
    pub score: f64,
}

/// Structured scorecard for A/B benchmark comparison.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct VerificationScorecard {
    /// Scores parsed from baseline verification commands.
    pub baseline_scores: Vec<BenchmarkScore>,
    /// Scores parsed from candidate verification commands.
    pub candidate_scores: Vec<BenchmarkScore>,
    /// Score parsed from the baseline SWE smoke command.
    pub baseline_swe_smoke_score: Option<BenchmarkScore>,
    /// Score parsed from the candidate SWE smoke command.
    pub candidate_swe_smoke_score: Option<BenchmarkScore>,
}

/// Builds self-update proposals without executing repository mutations itself.
#[derive(Clone, Debug)]
pub struct SelfUpdatePlanner {
    workspace_root: PathBuf,
    swe_smoke_command: String,
}

/// Executes self-update verification plans with workspace-root confinement.
#[derive(Clone, Debug)]
pub struct SelfUpdateExecutor {
    workspace_root: PathBuf,
}

/// Runs a complete self-update cycle.
#[derive(Clone, Debug)]
pub struct SelfUpdateRunner {
    planner: SelfUpdatePlanner,
    executor: SelfUpdateExecutor,
}

/// Deterministic idle self-update scheduler primitive.
#[derive(Clone, Debug)]
pub struct IdleSelfUpdateScheduler {
    policy: IdleSelfUpdatePolicy,
    planner: SelfUpdatePlanner,
    executor: SelfUpdateExecutor,
    runner: SelfUpdateRunner,
}

impl SelfUpdateRunner {
    /// Creates a self-update runner for a workspace.
    pub fn for_workspace(workspace_root: impl Into<PathBuf>) -> Result<Self> {
        let workspace_root = workspace_root.into();
        Ok(Self {
            planner: SelfUpdatePlanner::for_workspace(workspace_root.clone()),
            executor: SelfUpdateExecutor::for_workspace(workspace_root)?,
        })
    }

    /// Runs one self-update cycle from proposal creation through verification and finalization.
    pub fn run(
        &self,
        source: SelfUpdateRunSource,
        options: SelfUpdateRunOptions,
    ) -> Result<SelfUpdateRunReport> {
        let proposal = self.proposal_from_source(source);
        self.run_proposal(proposal, options)
    }

    /// Runs one self-update cycle for an already-adapted proposal.
    #[allow(clippy::too_many_lines)]
    pub fn run_proposal(
        &self,
        mut proposal: UpdateProposal,
        options: SelfUpdateRunOptions,
    ) -> Result<SelfUpdateRunReport> {
        if let Some(verification) = options.verification_override.clone() {
            proposal.verification = verification;
            proposal.changelog = render_changelog_body(
                &proposal.id,
                proposal.kind,
                &proposal.title,
                &proposal.rationale,
                &proposal.target_modules,
                &proposal.verification,
            );
        }
        let baseline_ref = self.git_ref()?;
        let baseline_report = self.executor.execute_verification(
            &proposal,
            SelfUpdateExecutionOptions {
                verification_scope: VerificationScope::BaselineOnly,
                run_swe_smoke: true,
                rollback_mode: RollbackMode::Suppress,
            },
        )?;
        let candidate_update_results = self.run_candidate_updates(&options.candidate_commands)?;
        let candidate_report = self.executor.execute_verification(
            &proposal,
            SelfUpdateExecutionOptions {
                verification_scope: VerificationScope::CandidateOnly,
                run_swe_smoke: true,
                rollback_mode: options.verification.rollback_mode,
            },
        )?;
        let mut verification_report = merge_execution_reports(
            &proposal,
            baseline_report,
            candidate_report,
            options.verification.rollback_mode,
        );
        if candidate_update_results
            .iter()
            .any(|result| !result.success)
        {
            reject_for_failed_candidate_hook(&mut verification_report, &proposal.id);
        }
        let mut rollback_results = Vec::new();
        let mut commit_results = Vec::new();
        let mut accepted_commit = None;

        let status = if verification_report.comparison.accepted {
            SelfUpdateRunStatus::Accepted
        } else if options.rollback_policy == SelfUpdateRollbackPolicy::Execute {
            rollback_results = self.rollback_to_baseline(&baseline_ref)?;
            SelfUpdateRunStatus::RejectedRolledBack
        } else {
            SelfUpdateRunStatus::RejectedPreviewRollback
        };

        let final_ref = self.git_ref()?;
        let git_trace_preview = SelfUpdateGitTrace {
            baseline_ref: baseline_ref.clone(),
            final_ref,
            accepted_commit: accepted_commit.clone(),
            changelog_path: None,
        };
        let changelog =
            render_execution_changelog(&proposal, &verification_report, &git_trace_preview);
        let written_path = self.write_changelog(&options.changelog_path, &changelog)?;
        let changelog_path = Some(relative_or_display(
            &written_path,
            &self.executor.workspace_root,
        ));
        if status == SelfUpdateRunStatus::Accepted
            && options.commit_policy == SelfUpdateCommitPolicy::Commit
        {
            commit_results = self.commit_accepted_change(&options.commit_message)?;
            accepted_commit = Some(self.git_ref()?);
        }
        let final_ref = self.git_ref()?;
        let summary = match status {
            SelfUpdateRunStatus::Accepted => {
                format!("accepted proposal {} and wrote changelog", proposal.id)
            }
            SelfUpdateRunStatus::RejectedPreviewRollback => {
                format!(
                    "rejected proposal {} without destructive rollback and wrote changelog",
                    proposal.id
                )
            }
            SelfUpdateRunStatus::RejectedRolledBack => {
                format!(
                    "rejected proposal {} and rolled back to baseline with changelog",
                    proposal.id
                )
            }
        };

        Ok(SelfUpdateRunReport {
            proposal,
            candidate_update_results,
            verification_report,
            rollback_results,
            commit_results,
            git_trace: SelfUpdateGitTrace {
                baseline_ref,
                final_ref,
                accepted_commit,
                changelog_path,
            },
            status,
            summary,
        })
    }

    /// Builds a proposal from idle/history text without running candidate commands.
    #[must_use]
    pub fn analyze_idle_history(&self, history: &str) -> UpdateProposal {
        self.planner.propose_from_history(history.lines())
    }

    fn proposal_from_source(&self, source: SelfUpdateRunSource) -> UpdateProposal {
        match source {
            SelfUpdateRunSource::FeatureRequest(request) => self.planner.propose_feature(request),
            SelfUpdateRunSource::History(history) => {
                self.planner.propose_from_history(history.lines())
            }
        }
    }

    fn run_candidate_updates(
        &self,
        commands: &[CandidateUpdateCommand],
    ) -> Result<Vec<CommandExecutionResult>> {
        commands
            .iter()
            .map(|command| self.executor.run_command(&command.command))
            .collect()
    }

    fn rollback_to_baseline(&self, baseline_ref: &str) -> Result<Vec<CommandExecutionResult>> {
        Ok(vec![
            self.executor.run_argv(
                "rollback tracked files",
                &["git", "reset", "--hard", baseline_ref],
                30_000,
            )?,
            self.executor
                .run_argv("rollback untracked files", &["git", "clean", "-fd"], 30_000)?,
        ])
    }

    fn commit_accepted_change(&self, message: &str) -> Result<Vec<CommandExecutionResult>> {
        if message.trim().is_empty() {
            bail!("self-update commit message must not be empty");
        }
        Ok(vec![
            self.executor
                .run_argv("stage accepted update", &["git", "add", "-A"], 30_000)?,
            self.executor.run_argv(
                "commit accepted update",
                &["git", "commit", "-m", message],
                30_000,
            )?,
        ])
    }

    fn git_ref(&self) -> Result<String> {
        let result = self.executor.run_command(&CommandPlan::exec(
            "capture git ref",
            "git rev-parse HEAD",
            30_000,
        ))?;
        if !result.success {
            bail!("failed to capture git ref: {}", output_summary(&result));
        }
        Ok(result.stdout.trim().to_owned())
    }

    fn write_changelog(&self, path: &PathBuf, changelog: &str) -> Result<PathBuf> {
        let path = self.executor.resolve_workspace_file(path)?;
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).with_context(|| {
                format!("failed to create changelog directory {}", parent.display())
            })?;
        }
        fs::write(&path, changelog)
            .with_context(|| format!("failed to write changelog {}", path.display()))?;
        Ok(path)
    }
}

impl IdleSelfUpdateScheduler {
    /// Creates an idle scheduler for a workspace and explicit policy.
    pub fn for_workspace(
        workspace_root: impl Into<PathBuf>,
        policy: IdleSelfUpdatePolicy,
    ) -> Result<Self> {
        let workspace_root = workspace_root.into();
        Ok(Self {
            policy,
            planner: SelfUpdatePlanner::for_workspace(workspace_root.clone()),
            executor: SelfUpdateExecutor::for_workspace(workspace_root.clone())?,
            runner: SelfUpdateRunner::for_workspace(workspace_root)?,
        })
    }

    /// Runs one deterministic idle scheduler tick.
    pub fn tick(&self, tick: IdleSelfUpdateTick) -> Result<IdleSelfUpdateTickReport> {
        let skipped_reasons = self.policy_skip_reasons(&tick)?;
        if !skipped_reasons.is_empty() {
            return Ok(idle_skipped_report(skipped_reasons));
        }

        let Some(proposal) = self.proposal_from_idle_source(&tick.source) else {
            return Ok(idle_skipped_report(vec![
                IdleSelfUpdateSkipReason::NoActionableHistorySignals,
            ]));
        };
        let goal_plan = Some(proposal.goal_plan.clone());

        match tick.mode {
            IdleSelfUpdateMode::ProposalOnly => Ok(IdleSelfUpdateTickReport {
                status: IdleSelfUpdateTickStatus::Proposed,
                skipped_reasons: Vec::new(),
                proposal: Some(proposal.clone()),
                goal_plan,
                run_report: None,
                summary: format!(
                    "idle self-update proposed {} with {} active goal(s)",
                    proposal.id,
                    proposal.goal_plan.active_goals.len()
                ),
            }),
            IdleSelfUpdateMode::Run(options) => {
                let run_report = self.runner.run_proposal(proposal.clone(), *options)?;
                Ok(IdleSelfUpdateTickReport {
                    status: IdleSelfUpdateTickStatus::Ran,
                    skipped_reasons: Vec::new(),
                    proposal: Some(proposal),
                    goal_plan,
                    summary: format!("idle self-update ran: {}", run_report.summary),
                    run_report: Some(run_report),
                })
            }
        }
    }

    fn policy_skip_reasons(
        &self,
        tick: &IdleSelfUpdateTick,
    ) -> Result<Vec<IdleSelfUpdateSkipReason>> {
        let mut reasons = Vec::new();
        if !self.policy.enabled {
            reasons.push(IdleSelfUpdateSkipReason::Disabled);
        }
        if tick.idle_seconds < self.policy.min_idle_seconds {
            reasons.push(IdleSelfUpdateSkipReason::NotIdleLongEnough {
                idle_seconds: tick.idle_seconds,
                min_idle_seconds: self.policy.min_idle_seconds,
            });
        }
        if self.policy.max_runs_per_window > 0
            && tick.runs_started_in_window >= self.policy.max_runs_per_window
        {
            reasons.push(IdleSelfUpdateSkipReason::RunLimitReached {
                runs_started_in_window: tick.runs_started_in_window,
                max_runs_per_window: self.policy.max_runs_per_window,
            });
        }
        if self.policy.require_clean_worktree
            && let Some(status) = self.worktree_status()?
        {
            reasons.push(IdleSelfUpdateSkipReason::DirtyWorktree { status });
        }
        Ok(reasons)
    }

    fn proposal_from_idle_source(&self, source: &IdleSelfUpdateSource) -> Option<UpdateProposal> {
        match source {
            IdleSelfUpdateSource::History(history) => {
                let signals = history
                    .lines()
                    .filter_map(signal_from_history_line)
                    .collect::<Vec<_>>();
                (!signals.is_empty()).then(|| self.planner.propose_from_signals(&signals))
            }
            IdleSelfUpdateSource::Signals(signals) => {
                (!signals.is_empty()).then(|| self.planner.propose_from_signals(signals))
            }
        }
    }

    fn worktree_status(&self) -> Result<Option<String>> {
        let result = self.executor.run_command(&CommandPlan::exec(
            "idle worktree status",
            "git status --short",
            30_000,
        ))?;
        if !result.success {
            bail!(
                "failed to inspect idle self-update worktree: {}",
                output_summary(&result)
            );
        }
        let status = result.stdout.trim().to_owned();
        Ok((!status.is_empty()).then_some(status))
    }
}

impl SelfUpdateExecutor {
    /// Creates an executor rooted at an existing workspace.
    pub fn for_workspace(workspace_root: impl Into<PathBuf>) -> Result<Self> {
        let workspace_root = workspace_root.into();
        let workspace_root = workspace_root.canonicalize().with_context(|| {
            format!(
                "failed to canonicalize self-update workspace {}",
                workspace_root.display()
            )
        })?;
        if !workspace_root.is_dir() {
            bail!(
                "self-update workspace is not a directory: {}",
                workspace_root.display()
            );
        }
        Ok(Self { workspace_root })
    }

    /// Executes the selected verification plan for a proposal.
    pub fn execute_verification(
        &self,
        proposal: &UpdateProposal,
        options: SelfUpdateExecutionOptions,
    ) -> Result<SelfUpdateExecutionReport> {
        let baseline_results = if options.verification_scope.runs_baseline() {
            let baseline_commands = proposal
                .verification
                .baseline_commands
                .iter()
                .filter(|command| {
                    !is_swe_smoke_command(command, &proposal.verification.swe_smoke_command)
                })
                .cloned()
                .collect::<Vec<_>>();
            self.run_commands(&baseline_commands)?
        } else {
            Vec::new()
        };
        let candidate_results = if options.verification_scope.runs_candidate() {
            let candidate_commands = proposal
                .verification
                .candidate_commands
                .iter()
                .filter(|command| {
                    !is_swe_smoke_command(command, &proposal.verification.swe_smoke_command)
                })
                .cloned()
                .collect::<Vec<_>>();
            self.run_commands(&candidate_commands)?
        } else {
            Vec::new()
        };
        let swe_smoke_result = if options.run_swe_smoke {
            let result = self.run_command(&proposal.verification.swe_smoke_command)?;
            Some(result)
        } else {
            None
        };
        let baseline = aggregate_execution_results("baseline verification", &baseline_results);
        let candidate = aggregate_execution_results("candidate verification", &candidate_results);
        let comparison = compare_verification(&baseline, &candidate);
        let rollback_preview =
            if options.rollback_mode == RollbackMode::Preview && !comparison.accepted {
                proposal.rollback.commands.clone()
            } else {
                Vec::new()
            };
        let summary = if comparison.accepted {
            format!(
                "proposal {} accepted by verification: {}",
                proposal.id, comparison.reason
            )
        } else {
            format!(
                "proposal {} rejected by verification: {}",
                proposal.id, comparison.reason
            )
        };

        Ok(SelfUpdateExecutionReport {
            proposal_id: proposal.id.clone(),
            scorecard: build_scorecard(
                &baseline_results,
                &candidate_results,
                if options.verification_scope.runs_baseline() {
                    swe_smoke_result.as_ref()
                } else {
                    None
                },
                if options.verification_scope.runs_candidate() {
                    swe_smoke_result.as_ref()
                } else {
                    None
                },
            ),
            baseline_results,
            candidate_results,
            swe_smoke_result,
            comparison,
            rollback_preview,
            summary,
        })
    }

    fn run_commands(&self, commands: &[CommandPlan]) -> Result<Vec<CommandExecutionResult>> {
        commands
            .iter()
            .map(|command| self.run_command(command))
            .collect()
    }

    fn run_command(&self, command: &CommandPlan) -> Result<CommandExecutionResult> {
        if command.tool_name != "exec_command" {
            bail!(
                "self-update executor only supports exec_command plans, got {}",
                command.tool_name
            );
        }
        let workdir = self.resolve_workdir(&command.workdir)?;
        let argv = parse_safe_command(&command.cmd)?;
        self.run_argv_in_workdir(
            &command.label,
            &argv,
            &command.cmd,
            &workdir,
            command.timeout_ms,
        )
    }

    fn run_argv(
        &self,
        label: &str,
        argv: &[&str],
        timeout_ms: u64,
    ) -> Result<CommandExecutionResult> {
        if argv.is_empty() {
            bail!("self-update argv command must not be empty");
        }
        let argv = argv.iter().map(|arg| (*arg).to_owned()).collect::<Vec<_>>();
        let workdir = self.resolve_workdir(".")?;
        let cmd = display_argv(&argv);
        self.run_argv_in_workdir(label, &argv, &cmd, &workdir, timeout_ms)
    }

    fn run_argv_in_workdir(
        &self,
        label: &str,
        argv: &[String],
        cmd: &str,
        workdir: &std::path::Path,
        timeout_ms: u64,
    ) -> Result<CommandExecutionResult> {
        let program = argv
            .first()
            .ok_or_else(|| anyhow!("self-update command must not be empty"))?;
        let command_args = &argv[1..];
        let start = Instant::now();
        let mut child = Command::new(program)
            .args(command_args)
            .current_dir(workdir)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .with_context(|| format!("failed to spawn self-update command `{cmd}`"))?;

        let timeout = Duration::from_millis(timeout_ms.max(1));
        let mut timed_out = false;
        loop {
            if child
                .try_wait()
                .with_context(|| format!("failed to poll self-update command `{cmd}`"))?
                .is_some()
            {
                break;
            }
            if start.elapsed() >= timeout {
                timed_out = true;
                let _ = child.kill();
                break;
            }
            thread::sleep(Duration::from_millis(10));
        }

        let output = child
            .wait_with_output()
            .with_context(|| format!("failed to collect self-update command `{cmd}`"))?;
        let stdout = String::from_utf8_lossy(&output.stdout).to_string();
        let stderr = String::from_utf8_lossy(&output.stderr).to_string();
        let (stdout, _) = truncate_output(stdout);
        let (stderr, _) = truncate_output(stderr);
        let score = parse_score(&stdout).or_else(|| parse_score(&stderr));

        Ok(CommandExecutionResult {
            label: label.to_owned(),
            cmd: cmd.to_owned(),
            workdir: relative_or_display(workdir, &self.workspace_root),
            success: output.status.success() && !timed_out,
            exit_code: output.status.code(),
            timed_out,
            stdout,
            stderr,
            score,
            duration_ms: start.elapsed().as_millis(),
        })
    }

    fn resolve_workdir(&self, workdir: &str) -> Result<PathBuf> {
        let relative = workdir.trim();
        if relative.is_empty() {
            bail!("self-update command workdir must not be empty");
        }
        let candidate = if PathBuf::from(relative).is_absolute() {
            PathBuf::from(relative)
        } else {
            self.workspace_root.join(relative)
        };
        let candidate = candidate.canonicalize().with_context(|| {
            format!(
                "failed to canonicalize self-update command workdir {}",
                candidate.display()
            )
        })?;
        if !candidate.starts_with(&self.workspace_root) {
            bail!(
                "self-update command workdir escapes workspace: {}",
                candidate.display()
            );
        }
        if !candidate.is_dir() {
            bail!(
                "self-update command workdir is not a directory: {}",
                candidate.display()
            );
        }
        Ok(candidate)
    }

    fn resolve_workspace_file(&self, path: &PathBuf) -> Result<PathBuf> {
        let candidate = if path.is_absolute() {
            path.clone()
        } else {
            self.workspace_root.join(path)
        };
        let parent = candidate
            .parent()
            .ok_or_else(|| anyhow!("self-update file path has no parent"))?;
        let parent = if parent.exists() {
            parent.canonicalize().with_context(|| {
                format!(
                    "failed to canonicalize self-update file parent {}",
                    parent.display()
                )
            })?
        } else {
            let nearest = nearest_existing_parent(parent)?;
            let nearest = nearest.canonicalize().with_context(|| {
                format!(
                    "failed to canonicalize self-update nearest parent {}",
                    nearest.display()
                )
            })?;
            if !nearest.starts_with(&self.workspace_root) {
                bail!(
                    "self-update file path escapes workspace: {}",
                    candidate.display()
                );
            }
            return Ok(candidate);
        };
        if !parent.starts_with(&self.workspace_root) {
            bail!(
                "self-update file path escapes workspace: {}",
                candidate.display()
            );
        }
        Ok(candidate)
    }
}

impl SelfUpdatePlanner {
    /// Creates a planner for a workspace using the default SWE smoke hook.
    #[must_use]
    pub fn for_workspace(workspace_root: impl Into<PathBuf>) -> Self {
        Self {
            workspace_root: workspace_root.into(),
            swe_smoke_command: DEFAULT_SWE_SMOKE_COMMAND.to_owned(),
        }
    }

    /// Overrides the SWE smoke command. Useful for tests and custom workspaces.
    #[must_use]
    pub fn with_swe_smoke_command(mut self, command: impl Into<String>) -> Self {
        self.swe_smoke_command = command.into();
        self
    }

    /// Produces a proposal from runtime/history signals.
    #[must_use]
    pub fn propose_from_signals(&self, signals: &[RuntimeSignal]) -> UpdateProposal {
        let selected = select_highest_priority_signal(signals);
        let (title, rationale, targets) = selected.map_or_else(
            || {
                (
                    "Improve weak Sapience module from latest history".to_owned(),
                    "No high-confidence signal was supplied, so start with a narrow history and runtime-event inspection before editing.".to_owned(),
                    vec!["crates/sapience-runtime".to_owned()],
                )
            },
            |signal| {
                (
                    format!("Improve {}", signal.module),
                    format!("{} Evidence: {}", signal.summary, signal.evidence.join("; ")),
                    vec![signal.module.clone()],
                )
            },
        );
        let id = proposal_id("improve", &title);
        let goal_plan = self.goal_plan_for_update(&title, &targets, signals);
        let implementation_steps = vec![
            "Inspect the target module and adjacent tests before editing.".to_owned(),
            "Add or update the smallest failing test that captures the weak behavior.".to_owned(),
            "Patch the implementation through the configured edit tools only.".to_owned(),
            "Run candidate verification and compare it with the captured baseline.".to_owned(),
            "Keep the change only when all gates pass and the SWE smoke score does not regress."
                .to_owned(),
        ];

        self.build_proposal(ProposalParts {
            id,
            kind: UpdateProposalKind::Improvement,
            title,
            rationale,
            target_modules: targets,
            goal_plan,
            implementation_steps,
        })
    }

    /// Mines simple weak-module signals from conversation or runtime history text.
    #[must_use]
    pub fn propose_from_history<'a>(
        &self,
        history_lines: impl IntoIterator<Item = &'a str>,
    ) -> UpdateProposal {
        let signals = history_lines
            .into_iter()
            .filter_map(signal_from_history_line)
            .collect::<Vec<_>>();
        self.propose_from_signals(&signals)
    }

    /// Produces a proposal from a direct user feature request.
    #[must_use]
    pub fn propose_feature(&self, request: FeatureRequest) -> UpdateProposal {
        let targets = if request.target_modules.is_empty() {
            infer_target_modules(&request.request)
        } else {
            request.target_modules.clone()
        };
        let title = title_from_request(&request.request);
        let id = proposal_id("feature", &title);
        let goals = request
            .acceptance_criteria
            .iter()
            .enumerate()
            .map(|(index, criterion)| GoalItem {
                id: format!("acceptance-{}", index + 1),
                description: criterion.clone(),
                priority: GoalPriority::Required,
                status: GoalStatus::Active,
            })
            .collect::<Vec<_>>();
        let goal_plan = self.goal_plan_for_request(&request.request, goals);
        let mut implementation_steps = vec![
            "Map the request to existing crate boundaries and public contracts.".to_owned(),
            "Write focused tests for the requested behavior before implementation.".to_owned(),
            "Implement the feature in the inferred target modules using existing patterns."
                .to_owned(),
            "Generate or update the proposal changelog with the reason, diff summary, and test results."
                .to_owned(),
        ];
        implementation_steps.extend(
            request
                .acceptance_criteria
                .iter()
                .map(|criterion| format!("Verify acceptance criterion: {criterion}")),
        );

        self.build_proposal(ProposalParts {
            id,
            kind: UpdateProposalKind::Feature,
            title,
            rationale: request.request,
            target_modules: targets,
            goal_plan,
            implementation_steps,
        })
    }

    /// Adapts goals from a direct request plus newly supplied required goals.
    #[must_use]
    pub fn goal_plan_for_request(&self, request: &str, required_goals: Vec<GoalItem>) -> GoalPlan {
        let mut active_goals = vec![
            GoalItem {
                id: "understand-request".to_owned(),
                description: format!("Translate the user request into concrete code changes: {request}"),
                priority: GoalPriority::Required,
                status: GoalStatus::Active,
            },
            GoalItem {
                id: "preserve-quality-gates".to_owned(),
                description: "Keep fmt, check, clippy, test, deny, and SWE smoke at least as good as baseline.".to_owned(),
                priority: GoalPriority::Required,
                status: GoalStatus::Active,
            },
        ];
        active_goals.extend(required_goals);

        GoalPlan {
            active_goals,
            retained_goals: Vec::new(),
            retired_goals: Vec::new(),
            rationale:
                "Active goals are derived from the current user request and mandatory safety gates."
                    .to_owned(),
            next_steps: vec![
                "Capture baseline git revision and verification output.".to_owned(),
                "Implement the smallest candidate change that satisfies active goals.".to_owned(),
                "Compare candidate verification with baseline and rollback on regression."
                    .to_owned(),
            ],
        }
    }

    fn goal_plan_for_update(
        &self,
        title: &str,
        target_modules: &[String],
        signals: &[RuntimeSignal],
    ) -> GoalPlan {
        let signal_goals = signals
            .iter()
            .take(3)
            .enumerate()
            .map(|(index, signal)| GoalItem {
                id: format!("signal-{}", index + 1),
                description: format!("Improve {}: {}", signal.module, signal.summary),
                priority: match signal.severity {
                    SignalSeverity::High => GoalPriority::Required,
                    SignalSeverity::Medium => GoalPriority::High,
                    SignalSeverity::Low => GoalPriority::Normal,
                },
                status: GoalStatus::Active,
            })
            .collect::<Vec<_>>();
        let module_list = target_modules.join(", ");
        let mut plan = self.goal_plan_for_request(title, signal_goals);
        plan.rationale =
            format!("Goals were adjusted toward observed weak modules: {module_list}.");
        plan
    }

    fn build_proposal(&self, parts: ProposalParts) -> UpdateProposal {
        let verification = self.verification_pipeline();
        let rollback = Self::rollback_plan();
        let git = self.git_trace_plan(&parts.id, &parts.title);
        let changelog = render_changelog_body(
            &parts.id,
            parts.kind,
            &parts.title,
            &parts.rationale,
            &parts.target_modules,
            &verification,
        );

        UpdateProposal {
            id: parts.id,
            kind: parts.kind,
            title: parts.title,
            rationale: parts.rationale,
            target_modules: parts.target_modules,
            goal_plan: parts.goal_plan,
            implementation_steps: parts.implementation_steps,
            verification,
            rollback,
            git,
            changelog,
        }
    }

    fn verification_pipeline(&self) -> VerificationPipeline {
        VerificationPipeline {
            baseline_commands: vec![
                CommandPlan::exec("record baseline revision", "git rev-parse HEAD", 30_000),
                CommandPlan::exec("baseline workspace status", "git status --short", 30_000),
                CommandPlan::exec("baseline tests", "cargo test --workspace", 600_000),
                CommandPlan::exec(
                    "baseline SWE smoke benchmark",
                    self.swe_smoke_command.clone(),
                    600_000,
                ),
            ],
            candidate_commands: vec![
                CommandPlan::exec("candidate fmt check", "cargo fmt --all --check", 120_000),
                CommandPlan::exec(
                    "candidate check",
                    "cargo check --workspace --all-targets",
                    600_000,
                ),
                CommandPlan::exec(
                    "candidate clippy",
                    "cargo clippy --workspace --all-targets -- -D warnings",
                    600_000,
                ),
                CommandPlan::exec("candidate tests", "cargo test --workspace", 600_000),
                CommandPlan::exec("candidate dependency policy", "cargo deny check", 600_000),
            ],
            swe_smoke_command: CommandPlan::exec(
                "candidate SWE smoke benchmark",
                self.swe_smoke_command.clone(),
                600_000,
            ),
            acceptance_rule: "Accept only if candidate commands succeed, SWE smoke succeeds, and any numeric candidate score is >= the baseline score.".to_owned(),
        }
    }

    fn rollback_plan() -> RollbackPlan {
        RollbackPlan {
            trigger: "Any candidate verification failure, lower SWE smoke score, or newly observed bug relative to baseline.".to_owned(),
            commands: vec![
                CommandPlan::exec("restore tracked files", "git reset --hard BASELINE_REF", 30_000),
                CommandPlan::exec("remove untracked candidate files", "git clean -fd", 30_000),
            ],
        }
    }

    fn git_trace_plan(&self, proposal_id: &str, title: &str) -> GitTracePlan {
        GitTracePlan {
            baseline_ref_command: CommandPlan::exec(
                "capture baseline ref",
                "git rev-parse HEAD",
                30_000,
            ),
            candidate_branch: format!("sapience-self-update/{proposal_id}"),
            changelog_path: self
                .workspace_root
                .join(DEFAULT_CHANGELOG_PATH)
                .display()
                .to_string(),
            commit_message_template: format!("feat(self-update): {}", sentence_slug(title)),
        }
    }
}

struct ProposalParts {
    id: String,
    kind: UpdateProposalKind,
    title: String,
    rationale: String,
    target_modules: Vec<String>,
    goal_plan: GoalPlan,
    implementation_steps: Vec<String>,
}

/// Compares a candidate verification run against a baseline run.
#[must_use]
pub fn compare_verification(
    baseline: &VerificationRunResult,
    candidate: &VerificationRunResult,
) -> VerificationComparison {
    if !baseline.success {
        return VerificationComparison {
            accepted: false,
            reason: format!(
                "baseline '{}' failed; cannot compare candidate",
                baseline.label
            ),
            baseline_score: baseline.score,
            candidate_score: candidate.score,
        };
    }

    if !candidate.success {
        return VerificationComparison {
            accepted: false,
            reason: format!("candidate '{}' failed", candidate.label),
            baseline_score: baseline.score,
            candidate_score: candidate.score,
        };
    }

    match (baseline.score, candidate.score) {
        (Some(base), Some(next)) if next < base => VerificationComparison {
            accepted: false,
            reason: format!("candidate score {next} regressed below baseline {base}"),
            baseline_score: baseline.score,
            candidate_score: candidate.score,
        },
        _ => VerificationComparison {
            accepted: true,
            reason: "candidate passed required gates without score regression".to_owned(),
            baseline_score: baseline.score,
            candidate_score: candidate.score,
        },
    }
}

/// Renders an update changelog with optional verification comparison results.
#[must_use]
pub fn render_changelog(
    proposal: &UpdateProposal,
    comparison: Option<&VerificationComparison>,
) -> String {
    let mut changelog = proposal.changelog.clone();
    if let Some(comparison) = comparison {
        changelog.push_str("\n## Verification Decision\n\n");
        writeln!(changelog, "- Accepted: {}", comparison.accepted)
            .expect("writing to String should not fail");
        writeln!(changelog, "- Reason: {}", comparison.reason)
            .expect("writing to String should not fail");
        writeln!(
            changelog,
            "- Scores: baseline={:?}, candidate={:?}",
            comparison.baseline_score, comparison.candidate_score
        )
        .expect("writing to String should not fail");
    }
    changelog
}

/// Renders a changelog that includes actual command results from execution.
#[must_use]
pub fn render_execution_changelog(
    proposal: &UpdateProposal,
    report: &SelfUpdateExecutionReport,
    git_trace: &SelfUpdateGitTrace,
) -> String {
    let mut changelog = render_changelog(proposal, Some(&report.comparison));
    changelog.push_str("\n## Execution Report\n\n");
    writeln!(changelog, "- Summary: {}", report.summary)
        .expect("writing to String should not fail");
    render_command_result_section(&mut changelog, "Baseline Results", &report.baseline_results);
    render_command_result_section(
        &mut changelog,
        "Candidate Results",
        &report.candidate_results,
    );
    if let Some(result) = &report.swe_smoke_result {
        render_command_result_section(
            &mut changelog,
            "SWE Smoke Result",
            std::slice::from_ref(result),
        );
    }
    render_scorecard_section(&mut changelog, &report.scorecard);
    if !report.rollback_preview.is_empty() {
        changelog.push_str("\n## Rollback Preview\n\n");
        changelog.push_str("Rollback commands were not executed automatically.\n\n");
        for command in &report.rollback_preview {
            writeln!(changelog, "- {}: `{}`", command.label, command.cmd)
                .expect("writing to String should not fail");
        }
    }
    changelog.push_str("\n## Git Trace\n\n");
    writeln!(
        changelog,
        "- Baseline ref: `{}`",
        short_hash(&git_trace.baseline_ref)
    )
    .expect("writing to String should not fail");
    writeln!(
        changelog,
        "- Final ref: `{}`",
        short_hash(&git_trace.final_ref)
    )
    .expect("writing to String should not fail");
    if let Some(accepted) = &git_trace.accepted_commit {
        writeln!(changelog, "- Accepted commit: `{}`", short_hash(accepted))
            .expect("writing to String should not fail");
    }
    if let Some(path) = &git_trace.changelog_path {
        writeln!(changelog, "- Changelog path: `{path}`")
            .expect("writing to String should not fail");
    }
    changelog
}

fn render_scorecard_section(changelog: &mut String, scorecard: &VerificationScorecard) {
    changelog.push_str("\n## Benchmark Scorecard\n\n");
    if scorecard.baseline_scores.is_empty()
        && scorecard.candidate_scores.is_empty()
        && scorecard.baseline_swe_smoke_score.is_none()
        && scorecard.candidate_swe_smoke_score.is_none()
    {
        changelog.push_str("- No numeric benchmark scores were reported.\n");
        return;
    }

    for score in &scorecard.baseline_scores {
        writeln!(
            changelog,
            "- baseline {}: score={} (`{}`)",
            score.name, score.score, score.cmd
        )
        .expect("writing to String should not fail");
    }
    for score in &scorecard.candidate_scores {
        writeln!(
            changelog,
            "- candidate {}: score={} (`{}`)",
            score.name, score.score, score.cmd
        )
        .expect("writing to String should not fail");
    }
    if let Some(score) = &scorecard.baseline_swe_smoke_score {
        writeln!(
            changelog,
            "- baseline swe smoke {}: score={} (`{}`)",
            score.name, score.score, score.cmd
        )
        .expect("writing to String should not fail");
    }
    if let Some(score) = &scorecard.candidate_swe_smoke_score {
        writeln!(
            changelog,
            "- candidate swe smoke {}: score={} (`{}`)",
            score.name, score.score, score.cmd
        )
        .expect("writing to String should not fail");
    }
}

fn short_hash(hash: &str) -> &str {
    if hash.len() > 12 { &hash[..12] } else { hash }
}

fn render_command_result_section(
    changelog: &mut String,
    title: &str,
    results: &[CommandExecutionResult],
) {
    changelog.push_str("\n## ");
    changelog.push_str(title);
    changelog.push_str("\n\n");
    if results.is_empty() {
        changelog.push_str("- Not run.\n");
        return;
    }

    for result in results {
        writeln!(
            changelog,
            "- {}: success={}, exit={:?}, timed_out={}, score={:?}, duration_ms={}",
            result.label,
            result.success,
            result.exit_code,
            result.timed_out,
            result.score,
            result.duration_ms
        )
        .expect("writing to String should not fail");
        let summary = output_summary(result);
        if !summary.is_empty() {
            writeln!(changelog, "  Output: {}", summary.replace('\n', " "))
                .expect("writing to String should not fail");
        }
    }
}

fn aggregate_execution_results(
    label: &str,
    results: &[CommandExecutionResult],
) -> VerificationRunResult {
    let success = !results.is_empty() && results.iter().all(|result| result.success);
    let scores = results
        .iter()
        .filter_map(|result| result.score)
        .collect::<Vec<_>>();
    let score = (!scores.is_empty()).then(|| scores.iter().sum());
    let output_summary = results
        .iter()
        .map(|result| {
            format!(
                "{} success={} score={:?}",
                result.label, result.success, result.score
            )
        })
        .collect::<Vec<_>>()
        .join("; ");

    VerificationRunResult {
        label: label.to_owned(),
        success,
        score,
        output_summary,
    }
}

fn build_scorecard(
    baseline_results: &[CommandExecutionResult],
    candidate_results: &[CommandExecutionResult],
    baseline_swe_smoke_result: Option<&CommandExecutionResult>,
    candidate_swe_smoke_result: Option<&CommandExecutionResult>,
) -> VerificationScorecard {
    VerificationScorecard {
        baseline_scores: collect_benchmark_scores(BenchmarkPhase::Baseline, baseline_results),
        candidate_scores: collect_benchmark_scores(BenchmarkPhase::Candidate, candidate_results),
        baseline_swe_smoke_score: baseline_swe_smoke_result
            .and_then(|result| benchmark_score_from_result(BenchmarkPhase::Baseline, result)),
        candidate_swe_smoke_score: candidate_swe_smoke_result
            .and_then(|result| benchmark_score_from_result(BenchmarkPhase::Candidate, result)),
    }
}

fn collect_benchmark_scores(
    phase: BenchmarkPhase,
    results: &[CommandExecutionResult],
) -> Vec<BenchmarkScore> {
    results
        .iter()
        .filter_map(|result| benchmark_score_from_result(phase, result))
        .collect()
}

fn benchmark_score_from_result(
    phase: BenchmarkPhase,
    result: &CommandExecutionResult,
) -> Option<BenchmarkScore> {
    Some(BenchmarkScore {
        name: benchmark_name(&result.label),
        phase,
        label: result.label.clone(),
        cmd: result.cmd.clone(),
        score: result.score?,
    })
}

fn compare_swe_smoke_scores(
    baseline: Option<&BenchmarkScore>,
    candidate: Option<&BenchmarkScore>,
) -> VerificationComparison {
    let Some(baseline) = baseline else {
        return VerificationComparison {
            accepted: false,
            reason: "baseline SWE smoke score was missing".to_owned(),
            baseline_score: None,
            candidate_score: candidate.map(|score| score.score),
        };
    };
    let Some(candidate) = candidate else {
        return VerificationComparison {
            accepted: false,
            reason: "candidate SWE smoke score was missing".to_owned(),
            baseline_score: Some(baseline.score),
            candidate_score: None,
        };
    };

    if candidate.score < baseline.score {
        VerificationComparison {
            accepted: false,
            reason: format!(
                "candidate SWE smoke score {} regressed below baseline {}",
                candidate.score, baseline.score
            ),
            baseline_score: Some(baseline.score),
            candidate_score: Some(candidate.score),
        }
    } else {
        VerificationComparison {
            accepted: true,
            reason: format!(
                "candidate SWE smoke score {} is not below baseline {}",
                candidate.score, baseline.score
            ),
            baseline_score: Some(baseline.score),
            candidate_score: Some(candidate.score),
        }
    }
}

fn benchmark_name(label: &str) -> String {
    let lower = label.to_ascii_lowercase();
    if lower.contains("swe") {
        "swe".to_owned()
    } else {
        lower
            .split_whitespace()
            .filter(|token| !matches!(*token, "baseline" | "candidate" | "score" | "benchmark"))
            .collect::<Vec<_>>()
            .join("-")
    }
}

fn merge_execution_reports(
    proposal: &UpdateProposal,
    baseline_report: SelfUpdateExecutionReport,
    candidate_report: SelfUpdateExecutionReport,
    rollback_mode: RollbackMode,
) -> SelfUpdateExecutionReport {
    let baseline =
        aggregate_execution_results("baseline verification", &baseline_report.baseline_results);
    let candidate = aggregate_execution_results(
        "candidate verification",
        &candidate_report.candidate_results,
    );
    let comparison = compare_verification(&baseline, &candidate);
    let swe_smoke_comparison = compare_swe_smoke_scores(
        baseline_report.scorecard.baseline_swe_smoke_score.as_ref(),
        candidate_report
            .scorecard
            .candidate_swe_smoke_score
            .as_ref(),
    );
    let comparison = if swe_smoke_comparison.accepted {
        comparison
    } else {
        VerificationComparison {
            accepted: false,
            reason: format!("{}; {}", comparison.reason, swe_smoke_comparison.reason),
            baseline_score: comparison.baseline_score,
            candidate_score: comparison.candidate_score,
        }
    };
    let rollback_preview = if rollback_mode == RollbackMode::Preview && !comparison.accepted {
        proposal.rollback.commands.clone()
    } else {
        Vec::new()
    };
    let summary = if comparison.accepted {
        format!(
            "proposal {} accepted by verification: {}",
            proposal.id, comparison.reason
        )
    } else {
        format!(
            "proposal {} rejected by verification: {}",
            proposal.id, comparison.reason
        )
    };

    SelfUpdateExecutionReport {
        proposal_id: proposal.id.clone(),
        scorecard: build_scorecard(
            &baseline_report.baseline_results,
            &candidate_report.candidate_results,
            baseline_report.swe_smoke_result.as_ref(),
            candidate_report.swe_smoke_result.as_ref(),
        ),
        baseline_results: baseline_report.baseline_results,
        candidate_results: candidate_report.candidate_results,
        swe_smoke_result: candidate_report.swe_smoke_result,
        comparison,
        rollback_preview,
        summary,
    }
}

fn reject_for_failed_candidate_hook(
    verification_report: &mut SelfUpdateExecutionReport,
    proposal_id: &str,
) {
    verification_report.comparison = VerificationComparison {
        accepted: false,
        reason: "candidate update hook failed".to_owned(),
        baseline_score: verification_report.comparison.baseline_score,
        candidate_score: verification_report.comparison.candidate_score,
    };
    verification_report.summary =
        format!("proposal {proposal_id} rejected: candidate update hook failed");
}

fn idle_skipped_report(skipped_reasons: Vec<IdleSelfUpdateSkipReason>) -> IdleSelfUpdateTickReport {
    IdleSelfUpdateTickReport {
        status: IdleSelfUpdateTickStatus::Skipped,
        summary: format!(
            "idle self-update skipped: {}",
            skipped_reasons
                .iter()
                .map(idle_skip_reason_summary)
                .collect::<Vec<_>>()
                .join("; ")
        ),
        skipped_reasons,
        proposal: None,
        goal_plan: None,
        run_report: None,
    }
}

fn idle_skip_reason_summary(reason: &IdleSelfUpdateSkipReason) -> String {
    match reason {
        IdleSelfUpdateSkipReason::Disabled => "disabled by policy".to_owned(),
        IdleSelfUpdateSkipReason::NotIdleLongEnough {
            idle_seconds,
            min_idle_seconds,
        } => format!("idle for {idle_seconds}s but policy requires {min_idle_seconds}s"),
        IdleSelfUpdateSkipReason::RunLimitReached {
            runs_started_in_window,
            max_runs_per_window,
        } => format!("run window exhausted ({runs_started_in_window}/{max_runs_per_window})"),
        IdleSelfUpdateSkipReason::DirtyWorktree { status } => {
            format!("worktree is dirty: {}", status.replace('\n', "; "))
        }
        IdleSelfUpdateSkipReason::NoActionableHistorySignals => {
            "no actionable history signals".to_owned()
        }
    }
}

fn is_swe_smoke_command(command: &CommandPlan, swe_smoke_command: &CommandPlan) -> bool {
    command.cmd == swe_smoke_command.cmd || command.label.to_ascii_lowercase().contains("swe smoke")
}

fn parse_safe_command(cmd: &str) -> Result<Vec<String>> {
    let trimmed = cmd.trim();
    if trimmed.is_empty() {
        bail!("self-update command must not be empty");
    }
    if contains_shell_syntax(trimmed) {
        bail!("self-update command contains unsupported shell syntax: {cmd}");
    }
    let argv = trimmed
        .split_whitespace()
        .map(str::to_owned)
        .collect::<Vec<_>>();
    if argv.is_empty() {
        bail!("self-update command must not be empty");
    }
    Ok(argv)
}

fn display_argv(argv: &[String]) -> String {
    argv.iter()
        .map(|arg| {
            if arg
                .chars()
                .all(|ch| ch.is_ascii_alphanumeric() || matches!(ch, '-' | '_' | '.' | '/'))
            {
                arg.clone()
            } else {
                format!("'{}'", arg.replace('\'', "'\\''"))
            }
        })
        .collect::<Vec<_>>()
        .join(" ")
}

fn contains_shell_syntax(cmd: &str) -> bool {
    const UNSUPPORTED: [&str; 14] = [
        "&&", "||", "|", ";", ">", "<", "`", "$(", "${", "\n", "\r", "*", "?", "~",
    ];
    cmd.contains('"') || cmd.contains('\'') || UNSUPPORTED.iter().any(|token| cmd.contains(token))
}

fn parse_score(text: &str) -> Option<f64> {
    let marker = "score=";
    let start = text.find(marker)? + marker.len();
    let score_text = text[start..]
        .chars()
        .take_while(|ch| ch.is_ascii_digit() || matches!(ch, '.' | '-' | '+'))
        .collect::<String>();
    score_text.parse::<f64>().ok()
}

fn truncate_output(text: String) -> (String, bool) {
    if text.len() <= MAX_COMMAND_OUTPUT_BYTES {
        return (text, false);
    }

    let head_budget = MAX_COMMAND_OUTPUT_BYTES / 2;
    let tail_budget = MAX_COMMAND_OUTPUT_BYTES - head_budget;
    let head_end = floor_char_boundary(&text, head_budget);
    let tail_start = ceil_char_boundary(&text, text.len().saturating_sub(tail_budget));
    let omitted_bytes = tail_start.saturating_sub(head_end);

    (
        format!(
            "{}\n[output truncated: omitted {omitted_bytes} bytes]\n{}",
            &text[..head_end],
            &text[tail_start..]
        ),
        true,
    )
}

fn floor_char_boundary(text: &str, mut index: usize) -> usize {
    index = index.min(text.len());
    while !text.is_char_boundary(index) {
        index -= 1;
    }
    index
}

fn ceil_char_boundary(text: &str, mut index: usize) -> usize {
    index = index.min(text.len());
    while index < text.len() && !text.is_char_boundary(index) {
        index += 1;
    }
    index
}

fn output_summary(result: &CommandExecutionResult) -> String {
    let output = if result.stdout.trim().is_empty() {
        result.stderr.trim()
    } else {
        result.stdout.trim()
    };
    output.lines().take(3).collect::<Vec<_>>().join(" ")
}

fn nearest_existing_parent(path: &std::path::Path) -> Result<PathBuf> {
    let mut current = path;
    loop {
        if current.exists() {
            return Ok(current.to_path_buf());
        }
        current = current
            .parent()
            .ok_or_else(|| anyhow!("self-update path has no existing parent"))?;
    }
}

fn relative_or_display(path: &std::path::Path, root: &std::path::Path) -> String {
    let relative = path.strip_prefix(root).unwrap_or(path);
    if relative.as_os_str().is_empty() {
        ".".to_owned()
    } else {
        relative.display().to_string()
    }
}

fn render_changelog_body(
    id: &str,
    kind: UpdateProposalKind,
    title: &str,
    rationale: &str,
    target_modules: &[String],
    verification: &VerificationPipeline,
) -> String {
    let targets = if target_modules.is_empty() {
        "None inferred".to_owned()
    } else {
        target_modules.join(", ")
    };
    let baseline = verification
        .baseline_commands
        .iter()
        .map(|command| format!("- {}: `{}`", command.label, command.cmd))
        .collect::<Vec<_>>()
        .join("\n");
    let candidate = verification
        .candidate_commands
        .iter()
        .map(|command| format!("- {}: `{}`", command.label, command.cmd))
        .collect::<Vec<_>>()
        .join("\n");

    format!(
        "# Self Update Proposal: {title}\n\n\
         - ID: {id}\n\
         - Kind: {kind:?}\n\
         - Target modules: {targets}\n\n\
         ## Reason\n\n{rationale}\n\n\
         ## Baseline Verification\n\n{baseline}\n\n\
         ## Candidate Verification\n\n{candidate}\n\
         - SWE smoke: `{}`\n\n\
         ## Acceptance Rule\n\n{}\n",
        verification.swe_smoke_command.cmd, verification.acceptance_rule
    )
}

fn select_highest_priority_signal(signals: &[RuntimeSignal]) -> Option<&RuntimeSignal> {
    signals.iter().max_by_key(|signal| signal.severity)
}

fn signal_from_history_line(line: &str) -> Option<RuntimeSignal> {
    let trimmed = line.trim();
    if trimmed.is_empty() {
        return None;
    }
    let lower = trimmed.to_ascii_lowercase();
    let (kind, severity) = if lower.contains("swe") && lower.contains("fail") {
        (RuntimeSignalKind::TestFailure, SignalSeverity::High)
    } else if lower.contains("error") || lower.contains("failed") || trimmed.contains("失败") {
        (RuntimeSignalKind::ToolFailure, SignalSeverity::High)
    } else if lower.contains("slow") || trimmed.contains("慢") || trimmed.contains("卡") {
        (RuntimeSignalKind::RuntimeLoop, SignalSeverity::Medium)
    } else if trimmed.contains("不好用") || lower.contains("confusing") {
        (RuntimeSignalKind::UserFriction, SignalSeverity::Medium)
    } else {
        return None;
    };

    Some(RuntimeSignal {
        module: infer_single_module(trimmed),
        kind,
        severity,
        summary: trimmed.to_owned(),
        evidence: vec![trimmed.to_owned()],
    })
}

fn infer_target_modules(request: &str) -> Vec<String> {
    let lower = request.to_ascii_lowercase();
    let mut modules = Vec::new();
    if lower.contains("tool") || lower.contains("sandbox") || request.contains("命令") {
        modules.push("crates/sapience-tools".to_owned());
    }
    if lower.contains("prompt") || lower.contains("history") || request.contains("历史") {
        modules.push("crates/sapience-runtime".to_owned());
    }
    if lower.contains("cli") || lower.contains("command") || request.contains("命令行") {
        modules.push("crates/sapience-cli".to_owned());
    }
    if lower.contains("tui") || request.contains("界面") {
        modules.push("crates/sapience-tui".to_owned());
    }
    if modules.is_empty() {
        modules.push("crates/sapience-runtime".to_owned());
    }
    modules
}

fn infer_single_module(text: &str) -> String {
    infer_target_modules(text)
        .into_iter()
        .next()
        .unwrap_or_else(|| "crates/sapience-runtime".to_owned())
}

fn title_from_request(request: &str) -> String {
    let cleaned = request
        .split_whitespace()
        .take(12)
        .collect::<Vec<_>>()
        .join(" ");
    if cleaned.is_empty() {
        "Implement requested Sapience feature".to_owned()
    } else {
        format!("Implement {cleaned}")
    }
}

fn proposal_id(prefix: &str, title: &str) -> String {
    let slug = sentence_slug(title);
    if slug.is_empty() {
        prefix.to_owned()
    } else {
        format!("{prefix}-{slug}")
    }
}

fn sentence_slug(text: &str) -> String {
    text.chars()
        .map(|ch| {
            if ch.is_ascii_alphanumeric() {
                ch.to_ascii_lowercase()
            } else {
                '-'
            }
        })
        .collect::<String>()
        .split('-')
        .filter(|part| !part.is_empty())
        .take(10)
        .collect::<Vec<_>>()
        .join("-")
}

// ============================================================================
// SelfUpdateOrchestrator: ties together signal analysis, proposal, execution
// ============================================================================

/// Status of an orchestrated self-update cycle.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum SelfUpdateOrchestratorStatus {
    /// No actionable signals found in the input.
    NoSignals,
    /// Proposal generated but not executed (analysis-only mode).
    ProposedOnly,
    /// Full evolution cycle completed and accepted.
    Accepted,
    /// Full evolution cycle completed but candidate was rejected.
    Rejected,
    /// Evolution cycle failed with an error.
    Failed,
}

/// Options for a full orchestration cycle.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct SelfUpdateOrchestratorOptions {
    /// Whether to include SWE smoke benchmark in verification.
    pub run_swe_smoke: bool,
    /// Whether to git-commit accepted changes.
    pub commit_on_accept: bool,
    /// Whether to git-rollback rejected changes.
    pub rollback_on_reject: bool,
    /// Workspace-relative changelog path.
    pub changelog_path: PathBuf,
    /// Maximum number of candidate attempts before giving up.
    pub max_candidate_attempts: usize,
}

impl Default for SelfUpdateOrchestratorOptions {
    fn default() -> Self {
        Self {
            run_swe_smoke: false,
            commit_on_accept: true,
            rollback_on_reject: true,
            changelog_path: PathBuf::from(DEFAULT_CHANGELOG_PATH),
            max_candidate_attempts: 1,
        }
    }
}

/// Analysis result from the orchestrator's signal-mine + propose phase.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct SelfUpdateOrchestratorAnalysis {
    /// Runtime signals extracted from the input.
    pub signals: Vec<RuntimeSignal>,
    /// Generated update proposal, if signals were actionable.
    pub proposal: Option<UpdateProposal>,
    /// Goal plan derived from signals, if available.
    pub goal_plan: Option<GoalPlan>,
    /// Reasons why no proposal was generated (when applicable).
    pub skipped_reasons: Vec<String>,
}

/// Full report from an orchestrated self-update cycle.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SelfUpdateOrchestratorReport {
    /// Analysis phase results.
    pub analysis: SelfUpdateOrchestratorAnalysis,
    /// Full run report from the `SelfUpdateRunner`, if a cycle was executed.
    pub run_report: Option<SelfUpdateRunReport>,
    /// Final orchestrator status.
    pub status: SelfUpdateOrchestratorStatus,
    /// Human-readable summary.
    pub summary: String,
}

/// Orchestrates the full self-evolution pipeline:
/// signal mining -> goal adaptation -> proposal generation -> verification -> commit/rollback.
pub struct SelfUpdateOrchestrator {
    workspace: PathBuf,
}

impl SelfUpdateOrchestrator {
    /// Creates an orchestrator for the given workspace.
    pub fn for_workspace(workspace: &Path) -> Result<Self> {
        if !workspace.is_dir() {
            bail!(
                "orchestrator workspace does not exist: {}",
                workspace.display()
            );
        }
        Ok(Self {
            workspace: workspace.to_path_buf(),
        })
    }

    /// Analyze history text for signals and generate a proposal without mutating the workspace.
    pub fn analyze(&self, history_text: &str) -> Result<SelfUpdateOrchestratorAnalysis> {
        let signals = analyze_history_text(history_text);
        if signals.is_empty() {
            return Ok(SelfUpdateOrchestratorAnalysis {
                signals,
                proposal: None,
                goal_plan: None,
                skipped_reasons: vec!["no actionable signals found in history".to_owned()],
            });
        }

        let planner = SelfUpdatePlanner::for_workspace(&self.workspace);
        let proposal = planner.propose_from_signals(&signals);
        let goal_plan = Some(proposal.goal_plan.clone());

        Ok(SelfUpdateOrchestratorAnalysis {
            signals,
            proposal: Some(proposal),
            goal_plan,
            skipped_reasons: Vec::new(),
        })
    }

    /// Run the full evolution cycle from conversation history text.
    pub fn evolve_from_history(
        &self,
        history_text: &str,
        options: SelfUpdateOrchestratorOptions,
    ) -> Result<SelfUpdateOrchestratorReport> {
        let analysis = self.analyze(history_text)?;
        if analysis.proposal.is_none() {
            return Ok(SelfUpdateOrchestratorReport {
                analysis,
                run_report: None,
                status: SelfUpdateOrchestratorStatus::NoSignals,
                summary: "no actionable signals found; no evolution attempted".to_owned(),
            });
        }

        self.run_evolution(analysis, options)
    }

    /// Run the full evolution cycle from a user feature request.
    pub fn evolve_from_request(
        &self,
        request: FeatureRequest,
        options: SelfUpdateOrchestratorOptions,
    ) -> Result<SelfUpdateOrchestratorReport> {
        let planner = SelfUpdatePlanner::for_workspace(&self.workspace);
        let proposal = planner.propose_feature(request);
        let goal_plan = Some(proposal.goal_plan.clone());
        let analysis = SelfUpdateOrchestratorAnalysis {
            signals: Vec::new(),
            proposal: Some(proposal),
            goal_plan,
            skipped_reasons: Vec::new(),
        };

        self.run_evolution(analysis, options)
    }

    fn run_evolution(
        &self,
        analysis: SelfUpdateOrchestratorAnalysis,
        options: SelfUpdateOrchestratorOptions,
    ) -> Result<SelfUpdateOrchestratorReport> {
        let proposal = analysis
            .proposal
            .as_ref()
            .expect("proposal must exist for run_evolution");

        let runner = SelfUpdateRunner::for_workspace(&self.workspace)?;
        let run_options = SelfUpdateRunOptions {
            verification: SelfUpdateExecutionOptions {
                run_swe_smoke: options.run_swe_smoke,
                ..SelfUpdateExecutionOptions::default()
            },
            rollback_policy: if options.rollback_on_reject {
                SelfUpdateRollbackPolicy::Execute
            } else {
                SelfUpdateRollbackPolicy::PreviewOnly
            },
            commit_policy: if options.commit_on_accept {
                SelfUpdateCommitPolicy::Commit
            } else {
                SelfUpdateCommitPolicy::NoCommit
            },
            changelog_path: options.changelog_path,
            commit_message: format!("self-update: {}", proposal.title),
            ..SelfUpdateRunOptions::default()
        };

        let signal_summary = analysis
            .signals
            .iter()
            .map(|s| s.summary.as_str())
            .collect::<Vec<_>>()
            .join("; ");

        let run_report = runner.run(
            SelfUpdateRunSource::History(format!(
                "orchestrated evolution from signals: {signal_summary}"
            )),
            run_options,
        )?;

        let status = match run_report.status {
            SelfUpdateRunStatus::Accepted => SelfUpdateOrchestratorStatus::Accepted,
            SelfUpdateRunStatus::RejectedPreviewRollback
            | SelfUpdateRunStatus::RejectedRolledBack => SelfUpdateOrchestratorStatus::Rejected,
        };

        let summary = format!(
            "evolution cycle: {} | signals: {} | status: {:?} | {}",
            proposal.title,
            analysis.signals.len(),
            status,
            run_report.summary
        );

        Ok(SelfUpdateOrchestratorReport {
            analysis,
            run_report: Some(run_report),
            status,
            summary,
        })
    }
}
#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::Path;
    use std::process::Command;

    use super::{
        CommandPlan, FeatureRequest, GoalPriority, IdleSelfUpdateMode, IdleSelfUpdatePolicy,
        IdleSelfUpdateScheduler, IdleSelfUpdateSkipReason, IdleSelfUpdateSource,
        IdleSelfUpdateTick, IdleSelfUpdateTickStatus, RuntimeSignal, RuntimeSignalKind,
        SelfUpdateCommitPolicy, SelfUpdateExecutionOptions, SelfUpdateExecutor, SelfUpdateGitTrace,
        SelfUpdatePlanner, SelfUpdateRollbackPolicy, SelfUpdateRunOptions, SelfUpdateRunSource,
        SelfUpdateRunStatus, SelfUpdateRunner, SignalSeverity, VerificationPipeline,
        VerificationRunResult, compare_verification, render_changelog, render_execution_changelog,
    };
    use tempfile::tempdir;

    #[test]
    fn feature_request_becomes_traceable_update_proposal() {
        let planner = SelfUpdatePlanner::for_workspace("/workspace/sapience");
        let proposal = planner.propose_feature(FeatureRequest {
            request: "Add a CLI command that plans self updates from user feature requests"
                .to_owned(),
            acceptance_criteria: vec!["CLI prints JSON when --json is set".to_owned()],
            target_modules: vec!["crates/sapience-cli".to_owned()],
        });

        assert_eq!(
            proposal.id,
            "feature-implement-add-a-cli-command-that-plans-self-updates-from"
        );
        assert!(
            proposal
                .target_modules
                .contains(&"crates/sapience-cli".to_owned())
        );
        assert_eq!(
            proposal.verification.swe_smoke_command.cmd,
            "just swe-smoke"
        );
        assert!(proposal.verification.swe_smoke_command.sandbox_required);
        assert!(
            proposal
                .rollback
                .commands
                .iter()
                .all(|command| command.tool_name == "exec_command")
        );
        assert!(
            proposal
                .git
                .candidate_branch
                .starts_with("sapience-self-update/")
        );
        assert!(proposal.changelog.contains("Baseline Verification"));
        assert!(
            proposal
                .goal_plan
                .active_goals
                .iter()
                .any(|goal| goal.priority == GoalPriority::Required)
        );
    }

    #[test]
    fn runtime_signals_prioritize_high_severity_modules() {
        let planner = SelfUpdatePlanner::for_workspace("/workspace/sapience")
            .with_swe_smoke_command("scripts/swe-smoke.sh");
        let proposal = planner.propose_from_signals(&[
            RuntimeSignal {
                module: "crates/sapience-tui".to_owned(),
                kind: RuntimeSignalKind::UserFriction,
                severity: SignalSeverity::Medium,
                summary: "input history is confusing".to_owned(),
                evidence: vec!["user said confusing".to_owned()],
            },
            RuntimeSignal {
                module: "crates/sapience-tools".to_owned(),
                kind: RuntimeSignalKind::ToolFailure,
                severity: SignalSeverity::High,
                summary: "exec command failed to preserve sandbox behavior".to_owned(),
                evidence: vec!["exec_command returned workspace escape".to_owned()],
            },
        ]);

        assert_eq!(proposal.title, "Improve crates/sapience-tools");
        assert_eq!(
            proposal.verification.swe_smoke_command.cmd,
            "scripts/swe-smoke.sh"
        );
        assert!(proposal.rationale.contains("workspace escape"));
    }

    #[test]
    fn history_lines_are_mined_into_improvement_proposals() {
        let planner = SelfUpdatePlanner::for_workspace("/workspace/sapience");
        let proposal = planner.propose_from_history([
            "用户说 prompt history 不好用",
            "tool failed while running sandbox command",
        ]);

        assert_eq!(proposal.kind, super::UpdateProposalKind::Improvement);
        assert!(!proposal.target_modules.is_empty());
        assert!(
            proposal
                .goal_plan
                .active_goals
                .iter()
                .any(|goal| goal.id.starts_with("signal-"))
        );
    }

    #[test]
    fn verification_rejects_score_regression_and_failed_candidate() {
        let baseline = VerificationRunResult {
            label: "baseline swe".to_owned(),
            success: true,
            score: Some(42.0),
            output_summary: "ok".to_owned(),
        };
        let candidate = VerificationRunResult {
            label: "candidate swe".to_owned(),
            success: true,
            score: Some(41.0),
            output_summary: "ok but lower".to_owned(),
        };
        let comparison = compare_verification(&baseline, &candidate);
        assert!(!comparison.accepted);
        assert!(comparison.reason.contains("regressed"));

        let failed_candidate = VerificationRunResult {
            success: false,
            ..candidate
        };
        assert!(!compare_verification(&baseline, &failed_candidate).accepted);
    }

    #[test]
    fn changelog_records_verification_decision() {
        let planner = SelfUpdatePlanner::for_workspace("/workspace/sapience");
        let proposal = planner.propose_feature(FeatureRequest::new("Add better goal planning"));
        let comparison = compare_verification(
            &VerificationRunResult {
                label: "baseline".to_owned(),
                success: true,
                score: Some(1.0),
                output_summary: "ok".to_owned(),
            },
            &VerificationRunResult {
                label: "candidate".to_owned(),
                success: true,
                score: Some(1.0),
                output_summary: "ok".to_owned(),
            },
        );
        let changelog = render_changelog(&proposal, Some(&comparison));

        assert!(changelog.contains("Self Update Proposal"));
        assert!(changelog.contains("Verification Decision"));
        assert!(changelog.contains("Accepted: true"));
    }

    #[test]
    fn executor_runs_harmless_baseline_and_candidate_commands() {
        let tempdir = tempdir().expect("tempdir should be created");
        write_script(tempdir.path().join("baseline.sh"), "printf 'score=1\\n'\n");
        write_script(tempdir.path().join("candidate.sh"), "printf 'score=2\\n'\n");
        let mut proposal = SelfUpdatePlanner::for_workspace(tempdir.path())
            .propose_feature(FeatureRequest::new("verify harmless commands"));
        proposal.verification.baseline_commands = vec![CommandPlan::exec(
            "baseline score",
            "sh baseline.sh",
            30_000,
        )];
        proposal.verification.candidate_commands = vec![CommandPlan::exec(
            "candidate score",
            "sh candidate.sh",
            30_000,
        )];

        let report = SelfUpdateExecutor::for_workspace(tempdir.path())
            .expect("executor should be created")
            .execute_verification(&proposal, SelfUpdateExecutionOptions::default())
            .expect("verification should execute");

        assert!(report.comparison.accepted);
        assert_eq!(report.baseline_results[0].score, Some(1.0));
        assert_eq!(report.candidate_results[0].score, Some(2.0));
        assert!(report.rollback_preview.is_empty());
    }

    #[test]
    fn executor_rejects_candidate_failure_and_previews_rollback() {
        let tempdir = tempdir().expect("tempdir should be created");
        write_script(tempdir.path().join("baseline.sh"), "printf 'score=1\\n'\n");
        write_script(
            tempdir.path().join("candidate.sh"),
            "printf 'score=1\\n'\nexit 7\n",
        );
        let mut proposal = SelfUpdatePlanner::for_workspace(tempdir.path())
            .propose_feature(FeatureRequest::new("verify failing candidate"));
        proposal.verification.baseline_commands = vec![CommandPlan::exec(
            "baseline score",
            "sh baseline.sh",
            30_000,
        )];
        proposal.verification.candidate_commands = vec![CommandPlan::exec(
            "candidate failure",
            "sh candidate.sh",
            30_000,
        )];

        let report = SelfUpdateExecutor::for_workspace(tempdir.path())
            .expect("executor should be created")
            .execute_verification(&proposal, SelfUpdateExecutionOptions::default())
            .expect("verification should execute");

        assert!(!report.comparison.accepted);
        assert!(report.comparison.reason.contains("candidate"));
        assert!(!report.rollback_preview.is_empty());
        assert_eq!(report.candidate_results[0].exit_code, Some(7));
    }

    #[test]
    fn executor_rejects_numeric_score_regression() {
        let tempdir = tempdir().expect("tempdir should be created");
        write_script(tempdir.path().join("baseline.sh"), "printf 'score=10\\n'\n");
        write_script(tempdir.path().join("candidate.sh"), "printf 'score=9\\n'\n");
        let mut proposal = SelfUpdatePlanner::for_workspace(tempdir.path())
            .propose_feature(FeatureRequest::new("verify score regression"));
        proposal.verification.baseline_commands = vec![CommandPlan::exec(
            "baseline score",
            "sh baseline.sh",
            30_000,
        )];
        proposal.verification.candidate_commands = vec![CommandPlan::exec(
            "candidate score",
            "sh candidate.sh",
            30_000,
        )];

        let report = SelfUpdateExecutor::for_workspace(tempdir.path())
            .expect("executor should be created")
            .execute_verification(&proposal, SelfUpdateExecutionOptions::default())
            .expect("verification should execute");

        assert!(!report.comparison.accepted);
        assert!(report.comparison.reason.contains("regressed"));
        assert_eq!(report.comparison.baseline_score, Some(10.0));
        assert_eq!(report.comparison.candidate_score, Some(9.0));
    }

    #[test]
    fn execution_changelog_includes_command_results() {
        let tempdir = tempdir().expect("tempdir should be created");
        write_script(tempdir.path().join("baseline.sh"), "printf 'score=1\\n'\n");
        write_script(tempdir.path().join("candidate.sh"), "printf 'score=1\\n'\n");
        let mut proposal = SelfUpdatePlanner::for_workspace(tempdir.path())
            .propose_feature(FeatureRequest::new("render execution report"));
        proposal.verification.baseline_commands = vec![CommandPlan::exec(
            "baseline score",
            "sh baseline.sh",
            30_000,
        )];
        proposal.verification.candidate_commands = vec![CommandPlan::exec(
            "candidate score",
            "sh candidate.sh",
            30_000,
        )];
        let report = SelfUpdateExecutor::for_workspace(tempdir.path())
            .expect("executor should be created")
            .execute_verification(&proposal, SelfUpdateExecutionOptions::default())
            .expect("verification should execute");

        let dummy_git_trace = SelfUpdateGitTrace {
            baseline_ref: "abc123def456".to_owned(),
            final_ref: "abc123def456".to_owned(),
            accepted_commit: None,
            changelog_path: None,
        };
        let changelog = render_execution_changelog(&proposal, &report, &dummy_git_trace);

        assert!(changelog.contains("Execution Report"));
        assert!(changelog.contains("baseline score: success=true"));
        assert!(changelog.contains("candidate score: success=true"));
        assert!(changelog.contains("score=1"));
    }

    #[test]
    fn executor_rejects_workspace_escape_and_shell_syntax() {
        let tempdir = tempdir().expect("tempdir should be created");
        write_script(tempdir.path().join("ok.sh"), "printf 'score=1\\n'\n");
        let mut proposal = SelfUpdatePlanner::for_workspace(tempdir.path())
            .propose_feature(FeatureRequest::new("reject unsafe command"));
        proposal.verification.baseline_commands = vec![CommandPlan {
            label: "escape".to_owned(),
            tool_name: "exec_command".to_owned(),
            cmd: "sh ok.sh".to_owned(),
            workdir: "..".to_owned(),
            timeout_ms: 30_000,
            sandbox_required: true,
        }];
        proposal.verification.candidate_commands = Vec::new();

        let executor =
            SelfUpdateExecutor::for_workspace(tempdir.path()).expect("executor should be created");
        let escape_error = executor
            .execute_verification(&proposal, SelfUpdateExecutionOptions::default())
            .expect_err("workspace escape should fail");
        assert!(escape_error.to_string().contains("escapes workspace"));

        proposal.verification.baseline_commands = vec![CommandPlan::exec(
            "shell syntax",
            "sh ok.sh && sh ok.sh",
            30_000,
        )];
        let shell_error = executor
            .execute_verification(&proposal, SelfUpdateExecutionOptions::default())
            .expect_err("shell syntax should fail");
        assert!(shell_error.to_string().contains("unsupported shell syntax"));
    }

    #[test]
    fn runner_accepts_candidate_writes_changelog_and_records_git_trace() {
        let tempdir = tempdir().expect("tempdir should be created");
        setup_self_update_repo(tempdir.path());

        let report = SelfUpdateRunner::for_workspace(tempdir.path())
            .expect("runner should be created")
            .run(
                SelfUpdateRunSource::FeatureRequest(FeatureRequest::new("improve runtime trace")),
                SelfUpdateRunOptions {
                    candidate_commands: vec![super::CandidateUpdateCommand::new(
                        CommandPlan::exec("apply accepted change", "sh apply_accept.sh", 30_000),
                    )],
                    verification_override: Some(test_pipeline(true)),
                    changelog_path: "docs/accepted.md".into(),
                    ..SelfUpdateRunOptions::default()
                },
            )
            .expect("accepted self-update should run");

        assert_eq!(report.status, SelfUpdateRunStatus::Accepted);
        assert!(!report.git_trace.baseline_ref.is_empty());
        assert_eq!(report.git_trace.final_ref, report.git_trace.baseline_ref);
        assert_eq!(report.git_trace.accepted_commit, None);
        assert_eq!(
            report
                .verification_report
                .scorecard
                .baseline_scores
                .first()
                .map(|score| score.score),
            Some(1.0)
        );
        assert_eq!(
            report
                .verification_report
                .scorecard
                .candidate_scores
                .first()
                .map(|score| score.score),
            Some(2.0)
        );
        assert_eq!(
            report.git_trace.changelog_path.as_deref(),
            Some("docs/accepted.md")
        );
        let changelog = fs::read_to_string(tempdir.path().join("docs/accepted.md"))
            .expect("changelog should be written");
        assert!(changelog.contains("Execution Report"));
        assert!(changelog.contains("Benchmark Scorecard"));
        assert!(changelog.contains("baseline"));
        assert!(changelog.contains("candidate"));
        assert!(changelog.contains("candidate score: success=true"));
    }

    #[test]
    fn runner_rejects_score_regression_and_records_scorecard() {
        let tempdir = tempdir().expect("tempdir should be created");
        setup_self_update_repo(tempdir.path());

        let report = SelfUpdateRunner::for_workspace(tempdir.path())
            .expect("runner should be created")
            .run(
                SelfUpdateRunSource::FeatureRequest(FeatureRequest::new("reject lower score")),
                SelfUpdateRunOptions {
                    candidate_commands: vec![super::CandidateUpdateCommand::new(
                        CommandPlan::exec("apply rejected change", "sh apply_reject.sh", 30_000),
                    )],
                    verification_override: Some(test_score_pipeline(
                        tempdir.path(),
                        10.0,
                        9.0,
                        9.0,
                    )),
                    rollback_policy: SelfUpdateRollbackPolicy::Execute,
                    changelog_path: "docs/rejected.md".into(),
                    ..SelfUpdateRunOptions::default()
                },
            )
            .expect("score regression should produce a report");

        assert_eq!(report.status, SelfUpdateRunStatus::RejectedRolledBack);
        assert!(!report.verification_report.comparison.accepted);
        assert!(
            report
                .verification_report
                .comparison
                .reason
                .contains("regressed")
        );
        assert_eq!(
            report.verification_report.comparison.baseline_score,
            Some(10.0)
        );
        assert_eq!(
            report.verification_report.comparison.candidate_score,
            Some(9.0)
        );
        assert_eq!(
            report
                .verification_report
                .scorecard
                .baseline_scores
                .first()
                .map(|score| score.score),
            Some(10.0)
        );
        assert_eq!(
            report
                .verification_report
                .scorecard
                .candidate_scores
                .first()
                .map(|score| score.score),
            Some(9.0)
        );
        assert_eq!(report.git_trace.final_ref, report.git_trace.baseline_ref);
        let changelog = fs::read_to_string(tempdir.path().join("docs/rejected.md"))
            .expect("rejected score changelog should be written");
        assert!(changelog.contains("Accepted: false"));
        assert!(changelog.contains("regressed"));
    }

    #[test]
    fn runner_records_swe_smoke_score_when_gate_is_enabled() {
        let tempdir = tempdir().expect("tempdir should be created");
        setup_self_update_repo(tempdir.path());

        let report = SelfUpdateRunner::for_workspace(tempdir.path())
            .expect("runner should be created")
            .run(
                SelfUpdateRunSource::FeatureRequest(FeatureRequest::new("record swe score")),
                SelfUpdateRunOptions {
                    candidate_commands: vec![super::CandidateUpdateCommand::new(
                        CommandPlan::exec("apply accepted change", "sh apply_accept.sh", 30_000),
                    )],
                    verification_override: Some(test_score_pipeline(tempdir.path(), 1.0, 2.0, 3.0)),
                    verification: SelfUpdateExecutionOptions {
                        run_swe_smoke: true,
                        ..SelfUpdateExecutionOptions::default()
                    },
                    changelog_path: "docs/swe-score.md".into(),
                    ..SelfUpdateRunOptions::default()
                },
            )
            .expect("accepted self-update should run");

        assert_eq!(report.status, SelfUpdateRunStatus::Accepted);
        assert_eq!(
            report
                .verification_report
                .scorecard
                .candidate_swe_smoke_score
                .as_ref()
                .map(|score| score.score),
            Some(3.0)
        );
        let changelog = fs::read_to_string(tempdir.path().join("docs/swe-score.md"))
            .expect("changelog should be written");
        assert!(changelog.contains("SWE Smoke Result"));
        assert!(changelog.contains("swe smoke"));
        assert!(changelog.contains("score=3"));
    }

    #[test]
    fn runner_rejects_swe_smoke_regression_even_when_other_verification_passes() {
        let tempdir = tempdir().expect("tempdir should be created");
        setup_self_update_repo(tempdir.path());

        let report = SelfUpdateRunner::for_workspace(tempdir.path())
            .expect("runner should be created")
            .run(
                SelfUpdateRunSource::FeatureRequest(FeatureRequest::new(
                    "reject SWE smoke regression",
                )),
                SelfUpdateRunOptions {
                    candidate_commands: vec![super::CandidateUpdateCommand::new(
                        CommandPlan::exec("apply accepted change", "sh apply_accept.sh", 30_000),
                    )],
                    verification_override: Some(test_workspace_swe_pipeline(tempdir.path())),
                    rollback_policy: SelfUpdateRollbackPolicy::Execute,
                    changelog_path: "docs/swe-regression.md".into(),
                    ..SelfUpdateRunOptions::default()
                },
            )
            .expect("rejected self-update should run");

        assert_eq!(report.status, SelfUpdateRunStatus::RejectedRolledBack);
        assert!(
            report
                .verification_report
                .comparison
                .reason
                .contains("SWE smoke score 9")
        );
        assert_eq!(
            report
                .verification_report
                .scorecard
                .baseline_swe_smoke_score
                .as_ref()
                .map(|score| score.score),
            Some(10.0)
        );
        assert_eq!(
            report
                .verification_report
                .scorecard
                .candidate_swe_smoke_score
                .as_ref()
                .map(|score| score.score),
            Some(9.0)
        );
        assert_eq!(report.git_trace.final_ref, report.git_trace.baseline_ref);
        let changelog = fs::read_to_string(tempdir.path().join("docs/swe-regression.md"))
            .expect("rejected changelog should be written");
        assert!(changelog.contains("SWE smoke score 9"));
        assert!(changelog.contains("Accepted: false"));
    }

    #[test]
    fn runner_rejects_candidate_and_rolls_back_to_baseline_when_enabled() {
        let tempdir = tempdir().expect("tempdir should be created");
        setup_self_update_repo(tempdir.path());

        let report = SelfUpdateRunner::for_workspace(tempdir.path())
            .expect("runner should be created")
            .run(
                SelfUpdateRunSource::FeatureRequest(FeatureRequest::new("reject bad update")),
                SelfUpdateRunOptions {
                    candidate_commands: vec![super::CandidateUpdateCommand::new(
                        CommandPlan::exec("apply rejected change", "sh apply_reject.sh", 30_000),
                    )],
                    verification_override: Some(test_pipeline(false)),
                    rollback_policy: SelfUpdateRollbackPolicy::Execute,
                    changelog_path: "docs/rejected-rollback.md".into(),
                    ..SelfUpdateRunOptions::default()
                },
            )
            .expect("rejected self-update should run");

        assert_eq!(report.status, SelfUpdateRunStatus::RejectedRolledBack);
        assert_eq!(report.git_trace.final_ref, report.git_trace.baseline_ref);
        assert_eq!(
            fs::read_to_string(tempdir.path().join("app.txt")).expect("tracked file should remain"),
            "before\n"
        );
        assert!(!tempdir.path().join("generated.txt").exists());
        assert_eq!(
            report.git_trace.changelog_path.as_deref(),
            Some("docs/rejected-rollback.md")
        );
        let changelog = fs::read_to_string(tempdir.path().join("docs/rejected-rollback.md"))
            .expect("rejected changelog should be written");
        assert!(changelog.contains("Accepted: false"));
        assert!(changelog.contains("Benchmark Scorecard"));
        assert!(changelog.contains("Git Trace"));
        assert!(git_status(tempdir.path()).contains("?? docs/"));
    }

    #[test]
    fn runner_rejects_candidate_without_destructive_rollback_when_disabled() {
        let tempdir = tempdir().expect("tempdir should be created");
        setup_self_update_repo(tempdir.path());

        let report = SelfUpdateRunner::for_workspace(tempdir.path())
            .expect("runner should be created")
            .run(
                SelfUpdateRunSource::FeatureRequest(FeatureRequest::new("preview bad update")),
                SelfUpdateRunOptions {
                    candidate_commands: vec![super::CandidateUpdateCommand::new(
                        CommandPlan::exec("apply rejected change", "sh apply_reject.sh", 30_000),
                    )],
                    verification_override: Some(test_pipeline(false)),
                    changelog_path: "docs/rejected-preview.md".into(),
                    ..SelfUpdateRunOptions::default()
                },
            )
            .expect("rejected self-update should run");

        assert_eq!(report.status, SelfUpdateRunStatus::RejectedPreviewRollback);
        assert!(report.rollback_results.is_empty());
        assert_eq!(
            fs::read_to_string(tempdir.path().join("app.txt"))
                .expect("tracked file should remain dirty"),
            "after rejected\n"
        );
        assert!(tempdir.path().join("generated.txt").exists());
        let status = git_status(tempdir.path());
        assert!(status.contains("M app.txt"));
        assert!(status.contains("?? generated.txt"));
        assert_eq!(
            report.git_trace.changelog_path.as_deref(),
            Some("docs/rejected-preview.md")
        );
        let changelog = fs::read_to_string(tempdir.path().join("docs/rejected-preview.md"))
            .expect("preview changelog should be written");
        assert!(changelog.contains("Accepted: false"));
        assert!(changelog.contains("Rollback Preview"));
    }

    #[test]
    fn runner_commit_path_is_opt_in_and_supports_multi_word_messages() {
        let tempdir = tempdir().expect("tempdir should be created");
        setup_self_update_repo(tempdir.path());
        let message = "feat self update accepted change";

        let report = SelfUpdateRunner::for_workspace(tempdir.path())
            .expect("runner should be created")
            .run(
                SelfUpdateRunSource::FeatureRequest(FeatureRequest::new("commit accepted update")),
                SelfUpdateRunOptions {
                    candidate_commands: vec![super::CandidateUpdateCommand::new(
                        CommandPlan::exec("apply accepted change", "sh apply_accept.sh", 30_000),
                    )],
                    verification_override: Some(test_pipeline(true)),
                    commit_policy: SelfUpdateCommitPolicy::Commit,
                    commit_message: message.to_owned(),
                    changelog_path: "docs/committed.md".into(),
                    ..SelfUpdateRunOptions::default()
                },
            )
            .expect("accepted self-update should commit");

        assert_eq!(report.status, SelfUpdateRunStatus::Accepted);
        let accepted_commit = report
            .git_trace
            .accepted_commit
            .as_ref()
            .expect("accepted commit should be recorded");
        assert_ne!(accepted_commit, &report.git_trace.baseline_ref);
        assert_eq!(report.git_trace.final_ref, *accepted_commit);
        assert!(report.commit_results.iter().all(|result| result.success));
        assert_eq!(
            git_output(tempdir.path(), &["log", "-1", "--pretty=%B"]).trim(),
            message
        );
        assert!(git_status(tempdir.path()).trim().is_empty());
    }

    #[test]
    fn runner_executed_rollback_uses_captured_baseline_ref_not_placeholder() {
        let tempdir = tempdir().expect("tempdir should be created");
        setup_self_update_repo(tempdir.path());

        let report = SelfUpdateRunner::for_workspace(tempdir.path())
            .expect("runner should be created")
            .run(
                SelfUpdateRunSource::FeatureRequest(FeatureRequest::new("rollback precisely")),
                SelfUpdateRunOptions {
                    candidate_commands: vec![super::CandidateUpdateCommand::new(
                        CommandPlan::exec("apply rejected change", "sh apply_reject.sh", 30_000),
                    )],
                    verification_override: Some(test_pipeline(false)),
                    rollback_policy: SelfUpdateRollbackPolicy::Execute,
                    ..SelfUpdateRunOptions::default()
                },
            )
            .expect("rejected self-update should run");

        let rollback = report
            .rollback_results
            .iter()
            .find(|result| result.label == "rollback tracked files")
            .expect("tracked rollback command should be recorded");
        assert!(rollback.cmd.contains(&report.git_trace.baseline_ref));
        assert!(!rollback.cmd.contains("BASELINE_REF"));
        assert!(rollback.success);
        assert_eq!(report.git_trace.final_ref, report.git_trace.baseline_ref);
    }

    #[test]
    fn idle_scheduler_skips_when_disabled() {
        let tempdir = tempdir().expect("tempdir should be created");
        let scheduler = IdleSelfUpdateScheduler::for_workspace(
            tempdir.path(),
            IdleSelfUpdatePolicy {
                enabled: false,
                ..IdleSelfUpdatePolicy::default()
            },
        )
        .expect("scheduler should be created");

        let report = scheduler
            .tick(idle_history_tick(
                "tool failed while running sandbox command",
                IdleSelfUpdateMode::ProposalOnly,
            ))
            .expect("tick should run");

        assert_eq!(report.status, IdleSelfUpdateTickStatus::Skipped);
        assert!(
            report
                .skipped_reasons
                .contains(&IdleSelfUpdateSkipReason::Disabled)
        );
        assert!(report.proposal.is_none());
    }

    #[test]
    fn idle_scheduler_skips_when_not_idle_long_enough() {
        let tempdir = tempdir().expect("tempdir should be created");
        let scheduler = IdleSelfUpdateScheduler::for_workspace(
            tempdir.path(),
            IdleSelfUpdatePolicy {
                min_idle_seconds: 60,
                ..IdleSelfUpdatePolicy::default()
            },
        )
        .expect("scheduler should be created");

        let report = scheduler
            .tick(IdleSelfUpdateTick {
                idle_seconds: 5,
                ..idle_history_tick(
                    "tool failed while running sandbox command",
                    IdleSelfUpdateMode::ProposalOnly,
                )
            })
            .expect("tick should run");

        assert_eq!(report.status, IdleSelfUpdateTickStatus::Skipped);
        assert!(
            report
                .skipped_reasons
                .contains(&IdleSelfUpdateSkipReason::NotIdleLongEnough {
                    idle_seconds: 5,
                    min_idle_seconds: 60,
                })
        );
    }

    #[test]
    fn idle_scheduler_skips_when_run_window_is_exhausted() {
        let tempdir = tempdir().expect("tempdir should be created");
        let scheduler = IdleSelfUpdateScheduler::for_workspace(
            tempdir.path(),
            IdleSelfUpdatePolicy {
                max_runs_per_window: 1,
                ..IdleSelfUpdatePolicy::default()
            },
        )
        .expect("scheduler should be created");

        let report = scheduler
            .tick(IdleSelfUpdateTick {
                runs_started_in_window: 1,
                ..idle_history_tick(
                    "tool failed while running sandbox command",
                    IdleSelfUpdateMode::ProposalOnly,
                )
            })
            .expect("tick should run");

        assert_eq!(report.status, IdleSelfUpdateTickStatus::Skipped);
        assert!(
            report
                .skipped_reasons
                .contains(&IdleSelfUpdateSkipReason::RunLimitReached {
                    runs_started_in_window: 1,
                    max_runs_per_window: 1,
                })
        );
    }

    #[test]
    fn idle_scheduler_skips_dirty_worktree_when_clean_required() {
        let tempdir = tempdir().expect("tempdir should be created");
        setup_self_update_repo(tempdir.path());
        fs::write(tempdir.path().join("app.txt"), "dirty\n")
            .expect("tracked file should be dirtied");
        let scheduler = IdleSelfUpdateScheduler::for_workspace(
            tempdir.path(),
            IdleSelfUpdatePolicy {
                require_clean_worktree: true,
                ..IdleSelfUpdatePolicy::default()
            },
        )
        .expect("scheduler should be created");

        let report = scheduler
            .tick(idle_history_tick(
                "tool failed while running sandbox command",
                IdleSelfUpdateMode::ProposalOnly,
            ))
            .expect("tick should run");

        assert_eq!(report.status, IdleSelfUpdateTickStatus::Skipped);
        assert!(
            report
                .skipped_reasons
                .iter()
                .any(|reason| matches!(reason, IdleSelfUpdateSkipReason::DirtyWorktree { status } if status.contains("app.txt")))
        );
    }

    #[test]
    fn idle_scheduler_skips_when_history_has_no_actionable_signals() {
        let tempdir = tempdir().expect("tempdir should be created");
        let scheduler =
            IdleSelfUpdateScheduler::for_workspace(tempdir.path(), IdleSelfUpdatePolicy::default())
                .expect("scheduler should be created");

        let report = scheduler
            .tick(idle_history_tick(
                "hello world",
                IdleSelfUpdateMode::ProposalOnly,
            ))
            .expect("tick should run");

        assert_eq!(report.status, IdleSelfUpdateTickStatus::Skipped);
        assert!(
            report
                .skipped_reasons
                .contains(&IdleSelfUpdateSkipReason::NoActionableHistorySignals)
        );
        assert!(report.goal_plan.is_none());
    }

    #[test]
    fn idle_scheduler_proposal_only_reports_adapted_goal_plan() {
        let tempdir = tempdir().expect("tempdir should be created");
        let scheduler =
            IdleSelfUpdateScheduler::for_workspace(tempdir.path(), IdleSelfUpdatePolicy::default())
                .expect("scheduler should be created");

        let report = scheduler
            .tick(idle_history_tick(
                "用户说 prompt history 不好用",
                IdleSelfUpdateMode::ProposalOnly,
            ))
            .expect("tick should run");

        assert_eq!(report.status, IdleSelfUpdateTickStatus::Proposed);
        let goal_plan = report.goal_plan.expect("goal plan should be surfaced");
        assert!(
            goal_plan
                .active_goals
                .iter()
                .any(|goal| goal.id.starts_with("signal-"))
        );
        assert!(goal_plan.rationale.contains("weak modules"));
        assert!(report.run_report.is_none());
    }

    #[test]
    fn idle_scheduler_run_path_executes_harmless_candidate_in_temp_git_repo() {
        let tempdir = tempdir().expect("tempdir should be created");
        setup_self_update_repo(tempdir.path());
        let scheduler =
            IdleSelfUpdateScheduler::for_workspace(tempdir.path(), IdleSelfUpdatePolicy::default())
                .expect("scheduler should be created");

        let report = scheduler
            .tick(idle_history_tick(
                "tool failed while running sandbox command",
                IdleSelfUpdateMode::Run(Box::new(SelfUpdateRunOptions {
                    candidate_commands: vec![super::CandidateUpdateCommand::new(
                        CommandPlan::exec("apply accepted change", "sh apply_accept.sh", 30_000),
                    )],
                    verification_override: Some(test_pipeline(true)),
                    changelog_path: "docs/idle-run.md".into(),
                    ..SelfUpdateRunOptions::default()
                })),
            ))
            .expect("tick should run");

        assert_eq!(report.status, IdleSelfUpdateTickStatus::Ran);
        assert_eq!(
            report
                .run_report
                .as_ref()
                .expect("run report should be present")
                .status,
            SelfUpdateRunStatus::Accepted
        );
        assert!(tempdir.path().join("docs/idle-run.md").exists());
        assert!(report.goal_plan.is_some());
    }

    fn write_script(path: impl AsRef<std::path::Path>, content: &str) {
        fs::write(path, content).expect("script should be written");
    }

    fn idle_history_tick(history: &str, mode: IdleSelfUpdateMode) -> IdleSelfUpdateTick {
        IdleSelfUpdateTick {
            idle_seconds: 60,
            runs_started_in_window: 0,
            source: IdleSelfUpdateSource::History(history.to_owned()),
            mode,
        }
    }

    fn setup_self_update_repo(path: &Path) {
        init_git_repo(path);
        write_script(path.join("baseline.sh"), "printf 'score=1\\n'\n");
        write_script(path.join("candidate_pass.sh"), "printf 'score=2\\n'\n");
        write_script(path.join("swe_pass.sh"), "printf 'score=2\\n'\n");
        write_script(
            path.join("candidate_fail.sh"),
            "printf 'score=0\\n'\nexit 7\n",
        );
        write_script(
            path.join("apply_accept.sh"),
            "printf 'after accepted\\n' > app.txt\n",
        );
        write_script(
            path.join("apply_reject.sh"),
            "printf 'after rejected\\n' > app.txt\nprintf 'untracked\\n' > generated.txt\n",
        );
        fs::write(path.join("app.txt"), "before\n").expect("tracked file should be written");
        run_git(path, &["add", "."]);
        run_git(path, &["commit", "-m", "baseline"]);
    }

    fn test_pipeline(candidate_passes: bool) -> VerificationPipeline {
        let candidate_script = if candidate_passes {
            "candidate_pass.sh"
        } else {
            "candidate_fail.sh"
        };
        VerificationPipeline {
            baseline_commands: vec![CommandPlan::exec(
                "baseline score",
                "sh baseline.sh",
                30_000,
            )],
            candidate_commands: vec![CommandPlan::exec(
                "candidate score",
                format!("sh {candidate_script}"),
                30_000,
            )],
            swe_smoke_command: CommandPlan::exec(
                "candidate SWE smoke benchmark",
                "sh swe_pass.sh",
                30_000,
            ),
            acceptance_rule: "test pipeline".to_owned(),
        }
    }

    fn test_score_pipeline(
        path: &Path,
        baseline_score: f64,
        candidate_score: f64,
        swe_score: f64,
    ) -> VerificationPipeline {
        write_script(
            path.join("baseline_score.sh"),
            &format!("printf 'score={baseline_score}\\n'\n"),
        );
        write_script(
            path.join("candidate_score.sh"),
            &format!("printf 'score={candidate_score}\\n'\n"),
        );
        write_script(
            path.join("swe_score.sh"),
            &format!("printf 'score={swe_score}\\n'\n"),
        );
        VerificationPipeline {
            baseline_commands: vec![CommandPlan::exec(
                "baseline SWE score",
                "sh baseline_score.sh",
                30_000,
            )],
            candidate_commands: vec![CommandPlan::exec(
                "candidate SWE score",
                "sh candidate_score.sh",
                30_000,
            )],
            swe_smoke_command: CommandPlan::exec(
                "candidate SWE smoke benchmark",
                "sh swe_score.sh",
                30_000,
            ),
            acceptance_rule: "test score pipeline".to_owned(),
        }
    }

    fn test_workspace_swe_pipeline(path: &Path) -> VerificationPipeline {
        write_script(path.join("baseline_score.sh"), "printf 'score=10\\n'\n");
        write_script(path.join("candidate_score.sh"), "printf 'score=10\\n'\n");
        write_script(
            path.join("swe_state_score.sh"),
            "if grep -q 'after accepted' app.txt; then printf 'score=9\\n'; else printf 'score=10\\n'; fi\n",
        );
        VerificationPipeline {
            baseline_commands: vec![CommandPlan::exec(
                "baseline SWE score",
                "sh baseline_score.sh",
                30_000,
            )],
            candidate_commands: vec![CommandPlan::exec(
                "candidate SWE score",
                "sh candidate_score.sh",
                30_000,
            )],
            swe_smoke_command: CommandPlan::exec(
                "candidate SWE smoke benchmark",
                "sh swe_state_score.sh",
                30_000,
            ),
            acceptance_rule: "test workspace-sensitive SWE pipeline".to_owned(),
        }
    }

    fn init_git_repo(path: &Path) {
        run_git(path, &["init"]);
        run_git(path, &["config", "user.email", "sapience@example.test"]);
        run_git(path, &["config", "user.name", "Sapience Test"]);
    }

    fn run_git(path: &Path, args: &[&str]) {
        let output = Command::new("git")
            .args(args)
            .current_dir(path)
            .output()
            .expect("git should run");
        assert!(
            output.status.success(),
            "git {} failed: {}",
            args.join(" "),
            String::from_utf8_lossy(&output.stderr)
        );
    }

    fn git_status(path: &Path) -> String {
        git_output(path, &["status", "--short"])
    }

    fn git_output(path: &Path, args: &[&str]) -> String {
        let output = Command::new("git")
            .args(args)
            .current_dir(path)
            .output()
            .expect("git should run");
        assert!(
            output.status.success(),
            "git {} failed: {}",
            args.join(" "),
            String::from_utf8_lossy(&output.stderr)
        );
        String::from_utf8_lossy(&output.stdout).into_owned()
    }
}
