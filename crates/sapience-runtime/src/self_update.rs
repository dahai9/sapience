//! Planning primitives for traceable Sapience self-update proposals.

use std::fmt::Write as _;
use std::fs::{self, OpenOptions};
use std::future::Future;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, anyhow, bail};
use sapience_tools::sandbox::{SandboxRunner, executable_from_env_or_path, executable_from_path};
use serde::{Deserialize, Serialize};

use crate::history_analyzer::analyze_history_text;

const DEFAULT_SWE_SMOKE_COMMAND: &str = "just swe-smoke";
/// Default workspace-relative changelog path for self-update runs.
pub const DEFAULT_CHANGELOG_PATH: &str = "docs/self-update-changelog.md";
/// Default workspace-relative append-only attempt ledger path for self-update runs.
pub const DEFAULT_ATTEMPT_LEDGER_PATH: &str = "docs/self-update-attempts.jsonl";
const DEFAULT_HARNESS_ARTIFACT_DIR: &str = ".sapience/self-update/swe-bench";
const GIT_ENV: &str = "SAPIENCE_GIT";
const CARGO_ENV: &str = "SAPIENCE_CARGO";
const JUST_ENV: &str = "SAPIENCE_JUST";
const SHELL_ENV: &str = "SAPIENCE_SHELL";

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
    /// Optional external SWE-bench harness run around baseline and candidate states.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub external_swe_bench: Option<ExternalSweBenchHarnessPlan>,
    /// Rule used to accept or reject the candidate.
    pub acceptance_rule: String,
}

/// External SWE-bench harness plan that can be run in both baseline and candidate phases.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct ExternalSweBenchHarnessPlan {
    /// Stable harness name used in artifact paths.
    pub name: String,
    /// Command executed for the baseline phase.
    pub baseline_command: CommandPlan,
    /// Command executed for the candidate phase.
    pub candidate_command: CommandPlan,
    /// Workspace-relative directory where harness artifacts are written.
    pub artifact_dir: PathBuf,
    /// Optional authoritative SWE-bench aggregate reports to parse for scores.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub official_report: Option<ExternalSweBenchOfficialReportPlan>,
}

/// Workspace-relative aggregate reports written by `swebench.harness.run_evaluation`.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct ExternalSweBenchOfficialReportPlan {
    /// Aggregate report produced for the baseline phase.
    pub baseline_report_path: PathBuf,
    /// Aggregate report produced for the candidate phase.
    pub candidate_report_path: PathBuf,
}

impl ExternalSweBenchHarnessPlan {
    /// Creates a harness plan with the default artifact directory.
    #[must_use]
    pub fn new(
        name: impl Into<String>,
        baseline_command: CommandPlan,
        candidate_command: CommandPlan,
    ) -> Self {
        Self {
            name: name.into(),
            baseline_command,
            candidate_command,
            artifact_dir: PathBuf::from(DEFAULT_HARNESS_ARTIFACT_DIR),
            official_report: None,
        }
    }

    /// Overrides the artifact directory for this harness.
    #[must_use]
    pub fn with_artifact_dir(mut self, artifact_dir: PathBuf) -> Self {
        self.artifact_dir = artifact_dir;
        self
    }

    /// Uses official SWE-bench aggregate reports instead of ad hoc `score=` output.
    #[must_use]
    pub fn with_official_report_paths(
        mut self,
        baseline_report_path: PathBuf,
        candidate_report_path: PathBuf,
    ) -> Self {
        self.official_report = Some(ExternalSweBenchOfficialReportPlan {
            baseline_report_path,
            candidate_report_path,
        });
        self
    }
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
    /// Prompt that can be fed into a Sapience turn to execute the candidate edit.
    pub implementation_prompt: String,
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
    /// Sandbox metadata for the command execution boundary.
    pub sandbox: SandboxExecutionMetadata,
    /// Captured stdout, truncated for report safety.
    pub stdout: String,
    /// Captured stderr, truncated for report safety.
    pub stderr: String,
    /// Parsed numeric score from output, if present.
    pub score: Option<f64>,
    /// Runtime duration in milliseconds.
    pub duration_ms: u128,
}

/// Sandbox execution metadata recorded in changelogs and attempt ledgers.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct SandboxExecutionMetadata {
    /// Backend that executed or represented the command.
    pub backend: String,
    /// Whether the sandbox policy allowed workspace writes.
    pub workspace_write: bool,
    /// Whether the sandbox policy disabled network access.
    pub network_disabled: bool,
}

impl SandboxExecutionMetadata {
    fn new(backend: impl Into<String>, workspace_write: bool, network_disabled: bool) -> Self {
        Self {
            backend: backend.into(),
            workspace_write,
            network_disabled,
        }
    }
}

/// Controls how much of a proposal verification plan should run.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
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
            run_swe_smoke: true,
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
    /// Persisted external SWE-bench harness run results.
    pub external_swe_bench_results: Vec<ExternalSweBenchHarnessRun>,
    /// Structured benchmark scores parsed from command output.
    pub scorecard: VerificationScorecard,
    /// Structured SWE-bench non-regression gate derived from the scorecard.
    pub swe_bench_gate: SweBenchGateReport,
    /// Baseline-vs-candidate comparison.
    pub comparison: VerificationComparison,
    /// Rollback commands that were only previewed, not executed.
    pub rollback_preview: Vec<CommandPlan>,
    /// Report-level summary.
    pub summary: String,
}

/// One persisted external SWE-bench harness run.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ExternalSweBenchHarnessRun {
    /// Baseline or candidate phase.
    pub phase: BenchmarkPhase,
    /// Harness name.
    pub harness: String,
    /// Command execution result.
    pub result: CommandExecutionResult,
    /// Workspace-relative artifact file path.
    pub artifact_path: String,
    /// Parsed score from the harness output.
    pub score: Option<f64>,
    /// Workspace-relative official SWE-bench aggregate report path used for the score.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub official_report_path: Option<String>,
}

/// Compact artifact metadata for attempt ledgers and changelogs.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ExternalSweBenchArtifactReport {
    /// Baseline or candidate phase.
    pub phase: BenchmarkPhase,
    /// Harness name.
    pub harness: String,
    /// Whether the harness command succeeded.
    pub success: bool,
    /// Workspace-relative artifact file path.
    pub artifact_path: String,
    /// Parsed score from the harness output.
    pub score: Option<f64>,
    /// Workspace-relative official SWE-bench aggregate report path used for the score.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub official_report_path: Option<String>,
}

impl From<&ExternalSweBenchHarnessRun> for ExternalSweBenchArtifactReport {
    fn from(run: &ExternalSweBenchHarnessRun) -> Self {
        Self {
            phase: run.phase,
            harness: run.harness.clone(),
            success: run.result.success,
            artifact_path: run.artifact_path.clone(),
            score: run.score,
            official_report_path: run.official_report_path.clone(),
        }
    }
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
    /// Optional external SWE-bench harness to run alongside verification.
    pub external_swe_bench: Option<ExternalSweBenchHarnessPlan>,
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
    /// Maximum number of candidate attempts before giving up.
    pub max_candidate_attempts: usize,
}

impl Default for SelfUpdateRunOptions {
    fn default() -> Self {
        Self {
            candidate_commands: Vec::new(),
            verification_override: None,
            external_swe_bench: None,
            verification: SelfUpdateExecutionOptions::default(),
            rollback_policy: SelfUpdateRollbackPolicy::PreviewOnly,
            commit_policy: SelfUpdateCommitPolicy::NoCommit,
            changelog_path: PathBuf::from(DEFAULT_CHANGELOG_PATH),
            commit_message: "self-update-accepted-change".to_owned(),
            max_candidate_attempts: 1,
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
    /// Candidate attempt commit created in the isolated attempt workspace.
    pub attempt_commit: Option<String>,
    /// Workspace-relative path to the isolated attempt workspace.
    pub attempt_workspace: Option<String>,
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
    /// Whether this score came from a structured external SWE-bench harness.
    pub trusted_swe_bench: bool,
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

/// Structured non-regression gate for SWE-bench scores.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SweBenchGateReport {
    /// Whether the gate was evaluated.
    pub evaluated: bool,
    /// Whether the candidate passed the gate.
    pub accepted: bool,
    /// Baseline SWE-bench score, if available.
    pub baseline_score: Option<f64>,
    /// Candidate SWE-bench score, if available.
    pub candidate_score: Option<f64>,
    /// Human-readable decision reason.
    pub reason: String,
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
    source_root: PathBuf,
    planner: SelfUpdatePlanner,
    source_executor: SelfUpdateExecutor,
}

struct RunFinalization<'a> {
    attempt_workspace: &'a SelfUpdateAttemptWorkspace,
    attempt_executor: &'a SelfUpdateExecutor,
    proposal: &'a UpdateProposal,
    options: &'a SelfUpdateRunOptions,
    baseline_ref: &'a str,
    verification_report: &'a SelfUpdateExecutionReport,
    candidate_update_results: &'a [CommandExecutionResult],
    rollback_results: &'a [CommandExecutionResult],
    status: SelfUpdateRunStatus,
    summary: &'a str,
}

struct RunChangelogInput<'a> {
    proposal: &'a UpdateProposal,
    report: &'a SelfUpdateExecutionReport,
    git_trace: &'a SelfUpdateGitTrace,
    candidate_update_results: &'a [CommandExecutionResult],
    rollback_results: &'a [CommandExecutionResult],
    commit_results: &'a [CommandExecutionResult],
    status: SelfUpdateRunStatus,
    summary: &'a str,
}

#[derive(Clone, Debug)]
struct SelfUpdateAttemptWorkspace {
    root: PathBuf,
}

struct ProposalRunInput {
    attempt_workspace: SelfUpdateAttemptWorkspace,
    attempt_executor: SelfUpdateExecutor,
    proposal: UpdateProposal,
    options: SelfUpdateRunOptions,
    baseline_ref: String,
    baseline_report: SelfUpdateExecutionReport,
    candidate_update_results: Vec<CommandExecutionResult>,
    candidate_workspace_status: String,
}

struct CandidateEvaluationInput<'a> {
    attempt_executor: &'a SelfUpdateExecutor,
    proposal: &'a UpdateProposal,
    options: &'a SelfUpdateRunOptions,
    baseline_ref: &'a str,
    baseline_report: SelfUpdateExecutionReport,
    candidate_update_results: &'a [CommandExecutionResult],
    candidate_workspace_status: &'a str,
}

struct FinalizationOutcome {
    final_ref: String,
    changelog_path: Option<String>,
    accepted_commit: Option<String>,
    attempt_commit: Option<String>,
    commit_results: Vec<CommandExecutionResult>,
}

#[derive(Clone, Debug, Deserialize)]
struct OfficialSweBenchReport {
    #[serde(rename = "submitted_instances")]
    submitted: usize,
    #[serde(rename = "completed_instances")]
    completed: usize,
    #[serde(rename = "resolved_instances")]
    resolved: usize,
}

#[derive(Clone, Debug, PartialEq)]
struct OfficialSweBenchScore {
    score: f64,
    path: String,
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
            source_root: workspace_root.clone(),
            planner: SelfUpdatePlanner::for_workspace(workspace_root.clone()),
            source_executor: SelfUpdateExecutor::for_workspace(workspace_root)?,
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
        proposal: UpdateProposal,
        options: SelfUpdateRunOptions,
    ) -> Result<SelfUpdateRunReport> {
        let candidate_commands = options.candidate_commands.clone();
        self.run_proposal_with_candidate_hook(proposal, options, |attempt_root| {
            Self::run_candidate_updates(attempt_root, &candidate_commands)
        })
    }

    /// Runs a proposal while letting the caller perform the candidate source update.
    pub fn run_proposal_with_candidate_hook(
        &self,
        proposal: UpdateProposal,
        options: SelfUpdateRunOptions,
        candidate_hook: impl FnOnce(&Path) -> Result<Vec<CommandExecutionResult>>,
    ) -> Result<SelfUpdateRunReport> {
        let proposal = proposal_with_optional_verification_override(
            proposal,
            options.verification_override.clone(),
        );
        let proposal =
            proposal_with_optional_external_swe_bench(proposal, options.external_swe_bench.clone());
        self.ensure_source_workspace_ready(std::slice::from_ref(&options.changelog_path))?;
        let attempt_workspace = self.create_attempt_workspace(&proposal)?;
        let attempt_executor = SelfUpdateExecutor::for_workspace(attempt_workspace.root.clone())?;
        let baseline_ref = Self::git_ref_for(&attempt_executor)?;
        let baseline_report = attempt_executor.execute_verification(
            &proposal,
            SelfUpdateExecutionOptions {
                verification_scope: VerificationScope::BaselineOnly,
                run_swe_smoke: options.verification.run_swe_smoke,
                rollback_mode: RollbackMode::Suppress,
            },
        )?;
        let candidate_update_results = candidate_hook(&attempt_workspace.root)?;
        let candidate_workspace_status = Self::candidate_workspace_status(&attempt_executor)?;
        self.finish_proposal_run(ProposalRunInput {
            attempt_workspace,
            attempt_executor,
            proposal,
            options,
            baseline_ref,
            baseline_report,
            candidate_update_results,
            candidate_workspace_status,
        })
    }

    /// Runs a proposal with an async candidate source update hook.
    pub async fn run_proposal_with_async_candidate_hook<F, Fut>(
        &self,
        proposal: UpdateProposal,
        options: SelfUpdateRunOptions,
        candidate_hook: F,
    ) -> Result<SelfUpdateRunReport>
    where
        F: FnOnce(PathBuf) -> Fut,
        Fut: Future<Output = Result<Vec<CommandExecutionResult>>>,
    {
        let proposal = proposal_with_optional_verification_override(
            proposal,
            options.verification_override.clone(),
        );
        let proposal =
            proposal_with_optional_external_swe_bench(proposal, options.external_swe_bench.clone());
        self.ensure_source_workspace_ready(std::slice::from_ref(&options.changelog_path))?;
        let attempt_workspace = self.create_attempt_workspace(&proposal)?;
        let attempt_executor = SelfUpdateExecutor::for_workspace(attempt_workspace.root.clone())?;
        let baseline_ref = Self::git_ref_for(&attempt_executor)?;
        let baseline_report = attempt_executor.execute_verification(
            &proposal,
            SelfUpdateExecutionOptions {
                verification_scope: VerificationScope::BaselineOnly,
                run_swe_smoke: options.verification.run_swe_smoke,
                rollback_mode: RollbackMode::Suppress,
            },
        )?;
        let candidate_update_results = candidate_hook(attempt_workspace.root.clone()).await?;
        let candidate_workspace_status = Self::candidate_workspace_status(&attempt_executor)?;
        self.finish_proposal_run(ProposalRunInput {
            attempt_workspace,
            attempt_executor,
            proposal,
            options,
            baseline_ref,
            baseline_report,
            candidate_update_results,
            candidate_workspace_status,
        })
    }

    /// Runs a proposal with an async candidate hook, retries rejected attempts, and records attempts.
    pub async fn run_proposal_with_async_candidate_hook_attempts<F, Fut>(
        &self,
        proposal: UpdateProposal,
        options: SelfUpdateOrchestratorOptions,
        mut candidate_hook: F,
    ) -> Result<SelfUpdateOrchestratorReport>
    where
        F: FnMut(PathBuf, usize) -> Fut,
        Fut: Future<Output = Result<Vec<CommandExecutionResult>>>,
    {
        let analysis = SelfUpdateOrchestratorAnalysis {
            signals: Vec::new(),
            goal_plan: Some(proposal.goal_plan.clone()),
            proposal: Some(proposal.clone()),
            skipped_reasons: Vec::new(),
        };
        let max_attempts = options.max_candidate_attempts.max(1);
        let rollback_on_reject = options.rollback_on_reject;
        let run_options = SelfUpdateRunOptions {
            candidate_commands: options.candidate_commands,
            verification_override: options.verification_override,
            external_swe_bench: options.external_swe_bench,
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
            commit_message: options
                .commit_message
                .unwrap_or_else(|| format!("self-update: {}", proposal.title)),
            max_candidate_attempts: max_attempts,
        };

        let mut attempts = Vec::new();
        for attempt in 1..=max_attempts {
            let mut run_report = self
                .run_proposal_with_async_candidate_hook(
                    proposal.clone(),
                    run_options.clone(),
                    |attempt_workspace| candidate_hook(attempt_workspace, attempt),
                )
                .await
                .with_context(|| format!("self-update attempt {attempt}/{max_attempts} failed"))?;
            let status = orchestrator_status_from_run_status(run_report.status);
            attempts.push(attempt_report_from_run(attempt, &run_report));
            let summary = orchestrator_run_summary(
                &proposal,
                &analysis,
                &run_report,
                status,
                AttemptSummary {
                    attempt,
                    max_attempts,
                    retry_stopped: run_report.status != SelfUpdateRunStatus::Accepted
                        && attempt < max_attempts
                        && !rollback_on_reject,
                },
            );

            if run_report.status == SelfUpdateRunStatus::Accepted
                || attempt == max_attempts
                || !rollback_on_reject
            {
                append_attempt_ledger_entries(
                    &self.source_root,
                    &options.attempt_ledger_path,
                    &proposal,
                    max_attempts,
                    &attempts,
                )?;
                if run_report.status == SelfUpdateRunStatus::Accepted && options.commit_on_accept {
                    commit_attempt_ledger(
                        self,
                        &options.attempt_ledger_path,
                        &format!("self-update: record attempts for {}", proposal.title),
                    )?;
                    run_report.git_trace.final_ref = self.git_ref()?;
                }
                return Ok(SelfUpdateOrchestratorReport {
                    analysis,
                    run_report: Some(run_report),
                    attempt_count: attempt,
                    max_candidate_attempts: max_attempts,
                    attempts,
                    status,
                    summary,
                });
            }
        }

        unreachable!("self-update attempts are coerced to at least one")
    }

    fn finish_proposal_run(&self, input: ProposalRunInput) -> Result<SelfUpdateRunReport> {
        let (verification_report, rollback_results, status, summary) =
            Self::evaluate_candidate_update(CandidateEvaluationInput {
                attempt_executor: &input.attempt_executor,
                proposal: &input.proposal,
                options: &input.options,
                baseline_ref: &input.baseline_ref,
                baseline_report: input.baseline_report,
                candidate_update_results: &input.candidate_update_results,
                candidate_workspace_status: &input.candidate_workspace_status,
            })?;
        let finalization = RunFinalization {
            attempt_workspace: &input.attempt_workspace,
            attempt_executor: &input.attempt_executor,
            proposal: &input.proposal,
            options: &input.options,
            baseline_ref: &input.baseline_ref,
            verification_report: &verification_report,
            candidate_update_results: &input.candidate_update_results,
            rollback_results: &rollback_results,
            status,
            summary: &summary,
        };
        let (git_trace, commit_results) = self.write_trace_and_finalize(finalization)?;

        Ok(SelfUpdateRunReport {
            proposal: input.proposal,
            candidate_update_results: input.candidate_update_results,
            verification_report,
            rollback_results,
            commit_results,
            git_trace,
            status,
            summary,
        })
    }

    fn evaluate_candidate_update(
        input: CandidateEvaluationInput<'_>,
    ) -> Result<(
        SelfUpdateExecutionReport,
        Vec<CommandExecutionResult>,
        SelfUpdateRunStatus,
        String,
    )> {
        let candidate_report = input.attempt_executor.execute_verification(
            input.proposal,
            SelfUpdateExecutionOptions {
                verification_scope: VerificationScope::CandidateOnly,
                run_swe_smoke: input.options.verification.run_swe_smoke,
                rollback_mode: input.options.verification.rollback_mode,
            },
        )?;
        let mut verification_report = merge_execution_reports(
            input.proposal,
            input.baseline_report,
            candidate_report,
            input.options.verification.rollback_mode,
        );
        if input
            .candidate_update_results
            .iter()
            .any(|result| !result.success)
        {
            reject_candidate_update(
                &mut verification_report,
                &input.proposal.id,
                "candidate update hook failed",
            );
        } else if input.candidate_update_results.is_empty() {
            reject_candidate_update(
                &mut verification_report,
                &input.proposal.id,
                "candidate update did not run any implementation step",
            );
        } else if input.candidate_workspace_status.trim().is_empty() {
            reject_candidate_update(
                &mut verification_report,
                &input.proposal.id,
                "candidate update produced no workspace changes",
            );
        }
        let mut rollback_results = Vec::new();
        let status = if verification_report.comparison.accepted {
            SelfUpdateRunStatus::Accepted
        } else if input.options.rollback_policy == SelfUpdateRollbackPolicy::Execute {
            rollback_results =
                Self::rollback_to_baseline(input.attempt_executor, input.baseline_ref)?;
            ensure_all_results_succeeded(&rollback_results, "rollback to baseline")?;
            SelfUpdateRunStatus::RejectedRolledBack
        } else {
            SelfUpdateRunStatus::RejectedPreviewRollback
        };
        let summary = match status {
            SelfUpdateRunStatus::Accepted => {
                format!(
                    "accepted proposal {} and wrote changelog",
                    input.proposal.id
                )
            }
            SelfUpdateRunStatus::RejectedPreviewRollback => {
                format!(
                    "rejected proposal {} without destructive rollback and wrote changelog",
                    input.proposal.id
                )
            }
            SelfUpdateRunStatus::RejectedRolledBack => {
                format!(
                    "rejected proposal {} and rolled back to baseline with changelog",
                    input.proposal.id
                )
            }
        };

        Ok((verification_report, rollback_results, status, summary))
    }

    fn write_trace_and_finalize(
        &self,
        finalization: RunFinalization<'_>,
    ) -> Result<(SelfUpdateGitTrace, Vec<CommandExecutionResult>)> {
        let attempt_workspace = Some(relative_or_display(
            &finalization.attempt_workspace.root,
            &self.source_root,
        ));
        let outcome = if finalization.status == SelfUpdateRunStatus::Accepted {
            self.finalize_accepted_trace(&finalization, attempt_workspace.as_deref())?
        } else {
            self.finalize_rejected_trace(&finalization, attempt_workspace.as_deref())?
        };
        Ok((
            SelfUpdateGitTrace {
                baseline_ref: finalization.baseline_ref.to_owned(),
                final_ref: outcome.final_ref,
                accepted_commit: outcome.accepted_commit,
                attempt_commit: outcome.attempt_commit,
                attempt_workspace,
                changelog_path: outcome.changelog_path,
            },
            outcome.commit_results,
        ))
    }

    fn finalize_accepted_trace(
        &self,
        finalization: &RunFinalization<'_>,
        attempt_workspace: Option<&str>,
    ) -> Result<FinalizationOutcome> {
        let attempt_commit_results = Self::commit_attempt_workspace_change(
            finalization.attempt_executor,
            finalization.proposal,
        )?;
        ensure_all_results_succeeded(&attempt_commit_results, "commit accepted attempt workspace")?;
        let attempt_commit = Self::git_ref_for(finalization.attempt_executor)?;
        let mut apply_results =
            self.apply_attempt_commit_to_source(finalization.attempt_workspace, &attempt_commit)?;
        ensure_all_results_succeeded(&apply_results, "apply accepted change to source")?;

        let git_trace_preview = SelfUpdateGitTrace {
            baseline_ref: finalization.baseline_ref.to_owned(),
            final_ref: self.git_ref()?,
            accepted_commit: None,
            attempt_commit: Some(attempt_commit.clone()),
            attempt_workspace: attempt_workspace.map(str::to_owned),
            changelog_path: None,
        };
        let changelog = render_run_changelog(RunChangelogInput {
            proposal: finalization.proposal,
            report: finalization.verification_report,
            git_trace: &git_trace_preview,
            candidate_update_results: finalization.candidate_update_results,
            rollback_results: finalization.rollback_results,
            commit_results: &apply_results,
            status: finalization.status,
            summary: finalization.summary,
        });
        let written_path =
            self.write_source_changelog(&finalization.options.changelog_path, &changelog)?;
        let changelog_path = Some(relative_or_display(&written_path, &self.source_root));

        if finalization.options.commit_policy == SelfUpdateCommitPolicy::Commit {
            let mut finalize_results =
                self.commit_accepted_change(&finalization.options.commit_message)?;
            ensure_all_results_succeeded(
                &finalize_results,
                "commit accepted change in source workspace",
            )?;
            apply_results.append(&mut finalize_results);
            let final_ref = self.git_ref()?;
            Ok(FinalizationOutcome {
                final_ref: final_ref.clone(),
                changelog_path,
                accepted_commit: Some(final_ref),
                attempt_commit: Some(attempt_commit),
                commit_results: apply_results,
            })
        } else {
            let stage_result = self.source_executor.run_argv(
                "stage accepted update",
                &["git", "add", "-A"],
                30_000,
            )?;
            ensure_all_results_succeeded(
                std::slice::from_ref(&stage_result),
                "stage accepted change in source workspace",
            )?;
            apply_results.push(stage_result);
            let final_ref = self.git_ref()?;
            Ok(FinalizationOutcome {
                final_ref,
                changelog_path,
                accepted_commit: None,
                attempt_commit: Some(attempt_commit),
                commit_results: apply_results,
            })
        }
    }

    fn finalize_rejected_trace(
        &self,
        finalization: &RunFinalization<'_>,
        attempt_workspace: Option<&str>,
    ) -> Result<FinalizationOutcome> {
        let final_ref = self.git_ref()?;
        let git_trace_preview = SelfUpdateGitTrace {
            baseline_ref: finalization.baseline_ref.to_owned(),
            final_ref: final_ref.clone(),
            accepted_commit: None,
            attempt_commit: None,
            attempt_workspace: attempt_workspace.map(str::to_owned),
            changelog_path: None,
        };
        let changelog = render_run_changelog(RunChangelogInput {
            proposal: finalization.proposal,
            report: finalization.verification_report,
            git_trace: &git_trace_preview,
            candidate_update_results: finalization.candidate_update_results,
            rollback_results: finalization.rollback_results,
            commit_results: &[],
            status: finalization.status,
            summary: finalization.summary,
        });
        let written_path =
            self.write_source_changelog(&finalization.options.changelog_path, &changelog)?;
        let changelog_path = Some(relative_or_display(&written_path, &self.source_root));
        Ok(FinalizationOutcome {
            final_ref,
            changelog_path,
            accepted_commit: None,
            attempt_commit: None,
            commit_results: Vec::new(),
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
        attempt_root: &Path,
        commands: &[CandidateUpdateCommand],
    ) -> Result<Vec<CommandExecutionResult>> {
        let executor = SelfUpdateExecutor::for_workspace(attempt_root.to_path_buf())?;
        commands
            .iter()
            .map(|command| executor.run_command(&command.command))
            .collect()
    }

    fn rollback_to_baseline(
        attempt_executor: &SelfUpdateExecutor,
        baseline_ref: &str,
    ) -> Result<Vec<CommandExecutionResult>> {
        Ok(vec![
            attempt_executor.run_argv(
                "rollback tracked files",
                &["git", "reset", "--hard", baseline_ref],
                30_000,
            )?,
            attempt_executor.run_argv(
                "rollback untracked files",
                &["git", "clean", "-fd"],
                30_000,
            )?,
        ])
    }

    fn commit_accepted_change(&self, message: &str) -> Result<Vec<CommandExecutionResult>> {
        if message.trim().is_empty() {
            bail!("self-update commit message must not be empty");
        }
        Ok(vec![
            self.source_executor.run_argv(
                "stage accepted update",
                &["git", "add", "-A"],
                30_000,
            )?,
            self.source_executor.run_argv(
                "commit accepted update",
                &["git", "commit", "-m", message],
                30_000,
            )?,
        ])
    }

    fn candidate_workspace_status(attempt_executor: &SelfUpdateExecutor) -> Result<String> {
        let result = attempt_executor.run_argv(
            "inspect candidate workspace changes",
            &["git", "status", "--short"],
            30_000,
        )?;
        if !result.success {
            bail!(
                "failed to inspect candidate workspace changes: {}",
                output_summary(&result)
            );
        }
        let filtered = result
            .stdout
            .lines()
            .filter(|line| !line.contains(".sapience/"))
            .filter(|line| !line.trim_start().starts_with("??"))
            .collect::<Vec<_>>()
            .join("\n")
            .trim()
            .to_owned();
        Ok(filtered)
    }

    fn git_ref(&self) -> Result<String> {
        Self::git_ref_for(&self.source_executor)
    }

    fn git_ref_for(executor: &SelfUpdateExecutor) -> Result<String> {
        let result = executor.run_command(&CommandPlan::exec(
            "capture git ref",
            "git rev-parse HEAD",
            30_000,
        ))?;
        if !result.success {
            bail!("failed to capture git ref: {}", output_summary(&result));
        }
        Ok(result.stdout.trim().to_owned())
    }

    fn write_source_changelog(&self, path: &PathBuf, changelog: &str) -> Result<PathBuf> {
        let path = self.source_executor.resolve_workspace_file(path)?;
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).with_context(|| {
                format!("failed to create changelog directory {}", parent.display())
            })?;
        }
        fs::write(&path, changelog)
            .with_context(|| format!("failed to write changelog {}", path.display()))?;
        Ok(path)
    }

    fn ensure_source_workspace_ready(&self, managed_paths: &[PathBuf]) -> Result<()> {
        let result = self.source_executor.run_argv(
            "inspect source workspace changes",
            &["git", "status", "--short"],
            30_000,
        )?;
        if !result.success {
            bail!(
                "failed to inspect source workspace changes: {}",
                output_summary(&result)
            );
        }
        let managed_paths = managed_paths
            .iter()
            .map(|path| managed_source_path(path, &self.source_root))
            .collect::<Vec<_>>();
        let filtered = result
            .stdout
            .lines()
            .filter(|line| !line.contains(".sapience/"))
            .filter(|line| !line.trim_start().starts_with("??"))
            .filter(|line| !is_managed_dirty_path(line, &managed_paths))
            .collect::<Vec<_>>()
            .join("\n")
            .trim()
            .to_owned();
        if !filtered.is_empty() {
            bail!(
                "self-update source workspace must be clean before creating an isolated attempt: {}",
                filtered.replace('\n', "; ")
            );
        }
        Ok(())
    }

    fn create_attempt_workspace(
        &self,
        proposal: &UpdateProposal,
    ) -> Result<SelfUpdateAttemptWorkspace> {
        let attempt_root = self
            .source_root
            .join(".git")
            .join("sapience-self-update")
            .join("attempts")
            .join(unique_attempt_workspace_name(&proposal.id));
        if let Some(parent) = attempt_root.parent() {
            fs::create_dir_all(parent).with_context(|| {
                format!(
                    "failed to create self-update attempt workspace parent {}",
                    parent.display()
                )
            })?;
        }
        let argv = vec![
            "git".to_owned(),
            "clone".to_owned(),
            "--local".to_owned(),
            "--no-hardlinks".to_owned(),
            "--quiet".to_owned(),
            self.source_root.display().to_string(),
            attempt_root.display().to_string(),
        ];
        let result = self.source_executor.run_owned_argv(
            "create isolated self-update attempt workspace",
            &argv,
            120_000,
        )?;
        ensure_all_results_succeeded(
            std::slice::from_ref(&result),
            "create isolated self-update attempt workspace",
        )?;
        let attempt_executor = SelfUpdateExecutor::for_workspace(attempt_root.clone())?;
        self.copy_git_identity(&attempt_executor)?;
        Ok(SelfUpdateAttemptWorkspace { root: attempt_root })
    }

    fn commit_attempt_workspace_change(
        attempt_executor: &SelfUpdateExecutor,
        proposal: &UpdateProposal,
    ) -> Result<Vec<CommandExecutionResult>> {
        let message = format!("self-update-attempt: {}", proposal.title);
        Ok(vec![
            attempt_executor.run_argv(
                "stage accepted attempt update",
                &["git", "add", "-A"],
                30_000,
            )?,
            attempt_executor.run_argv(
                "commit accepted attempt update",
                &["git", "commit", "-m", &message],
                30_000,
            )?,
        ])
    }

    fn apply_attempt_commit_to_source(
        &self,
        attempt_workspace: &SelfUpdateAttemptWorkspace,
        attempt_commit: &str,
    ) -> Result<Vec<CommandExecutionResult>> {
        let attempt_path = attempt_workspace.root.display().to_string();
        Ok(vec![
            self.source_executor.run_owned_argv(
                "fetch accepted attempt commit into source workspace",
                &[
                    "git".to_owned(),
                    "fetch".to_owned(),
                    attempt_path,
                    attempt_commit.to_owned(),
                ],
                120_000,
            )?,
            self.source_executor.run_argv(
                "apply accepted attempt to source workspace",
                &["git", "cherry-pick", "--no-commit", "FETCH_HEAD"],
                120_000,
            )?,
        ])
    }

    fn copy_git_identity(&self, attempt_executor: &SelfUpdateExecutor) -> Result<()> {
        let name = self.git_config_value("user.name")?;
        let email = self.git_config_value("user.email")?;
        if let Some(name) = name {
            let result = attempt_executor.run_owned_argv(
                "configure attempt git user.name",
                &[
                    "git".to_owned(),
                    "config".to_owned(),
                    "user.name".to_owned(),
                    name,
                ],
                30_000,
            )?;
            ensure_all_results_succeeded(
                std::slice::from_ref(&result),
                "configure attempt git user.name",
            )?;
        }
        if let Some(email) = email {
            let result = attempt_executor.run_owned_argv(
                "configure attempt git user.email",
                &[
                    "git".to_owned(),
                    "config".to_owned(),
                    "user.email".to_owned(),
                    email,
                ],
                30_000,
            )?;
            ensure_all_results_succeeded(
                std::slice::from_ref(&result),
                "configure attempt git user.email",
            )?;
        }
        Ok(())
    }

    fn git_config_value(&self, key: &str) -> Result<Option<String>> {
        let result = self.source_executor.run_owned_argv(
            "read source git config",
            &[
                "git".to_owned(),
                "config".to_owned(),
                "--get".to_owned(),
                key.to_owned(),
            ],
            30_000,
        )?;
        if result.success {
            return Ok(Some(result.stdout.trim().to_owned()));
        }
        if result.exit_code == Some(1) {
            return Ok(None);
        }
        bail!(
            "failed to read source git config {key}: {}",
            output_summary(&result)
        );
    }
}

fn managed_source_path(path: &Path, source_root: &Path) -> String {
    if path.is_absolute() {
        relative_or_display(path, source_root)
    } else {
        path.display().to_string()
    }
}

fn is_managed_dirty_path(status_line: &str, managed_paths: &[String]) -> bool {
    let path_part = status_line.get(3..).unwrap_or(status_line).trim();
    let path_part = path_part
        .rsplit_once(" -> ")
        .map_or(path_part, |(_, renamed)| renamed)
        .trim();
    managed_paths
        .iter()
        .any(|managed| path_part == managed || path_part.ends_with(managed))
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
                let max_attempts = options.max_candidate_attempts.max(1);
                let rollback_on_reject =
                    options.rollback_policy == SelfUpdateRollbackPolicy::Execute;
                let mut run_report = None;
                let mut attempts = 0;
                for attempt in 1..=max_attempts {
                    let report = self
                        .runner
                        .run_proposal(proposal.clone(), (*options).clone())?;
                    attempts = attempt;
                    let accepted = report.status == SelfUpdateRunStatus::Accepted;
                    run_report = Some(report);
                    if accepted || !rollback_on_reject {
                        break;
                    }
                }
                let run_report = run_report.expect("idle run attempts are coerced to at least one");
                Ok(IdleSelfUpdateTickReport {
                    status: IdleSelfUpdateTickStatus::Ran,
                    skipped_reasons: Vec::new(),
                    proposal: Some(proposal),
                    goal_plan,
                    summary: idle_run_summary(&run_report, attempts, max_attempts),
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
        let external_swe_bench_results =
            if let Some(harness) = &proposal.verification.external_swe_bench {
                match options.verification_scope {
                    VerificationScope::BaselineOnly => vec![
                        self.run_external_swe_bench_harness(harness, BenchmarkPhase::Baseline)?,
                    ],
                    VerificationScope::CandidateOnly => vec![
                        self.run_external_swe_bench_harness(harness, BenchmarkPhase::Candidate)?,
                    ],
                    VerificationScope::BaselineAndCandidate => vec![
                        self.run_external_swe_bench_harness(harness, BenchmarkPhase::Baseline)?,
                        self.run_external_swe_bench_harness(harness, BenchmarkPhase::Candidate)?,
                    ],
                }
            } else {
                Vec::new()
            };
        let baseline = aggregate_execution_results("baseline verification", &baseline_results);
        let candidate = aggregate_execution_results("candidate verification", &candidate_results);
        let comparison = compare_verification(&baseline, &candidate);
        let scorecard = build_scorecard(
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
            &external_swe_bench_results,
        );
        let swe_bench_gate = swe_bench_gate_from_scorecard(&scorecard);
        let mut additional_rejection_reasons = Vec::new();
        if !swe_bench_gate.accepted {
            additional_rejection_reasons.push(swe_bench_gate.reason.clone());
        }
        if let Some(reason) = swe_smoke_regression_reason(&scorecard) {
            additional_rejection_reasons.push(reason);
        }
        let comparison =
            comparison_with_additional_rejections(comparison, additional_rejection_reasons);
        let rollback_preview =
            if options.rollback_mode == RollbackMode::Preview && !comparison.accepted {
                proposal.rollback.commands.clone()
            } else {
                Vec::new()
            };
        let summary = verification_summary(&proposal.id, &comparison);

        Ok(SelfUpdateExecutionReport {
            proposal_id: proposal.id.clone(),
            scorecard,
            swe_bench_gate,
            baseline_results,
            candidate_results,
            swe_smoke_result,
            external_swe_bench_results,
            comparison,
            rollback_preview,
            summary,
        })
    }

    fn run_external_swe_bench_harness(
        &self,
        harness: &ExternalSweBenchHarnessPlan,
        phase: BenchmarkPhase,
    ) -> Result<ExternalSweBenchHarnessRun> {
        let command = match phase {
            BenchmarkPhase::Baseline => &harness.baseline_command,
            BenchmarkPhase::Candidate => &harness.candidate_command,
            BenchmarkPhase::SweSmoke => {
                bail!("external SWE-bench harness does not support SWE smoke phase")
            }
        };
        let result = self.run_command(command)?;
        let official_report_path = harness.official_report.as_ref().map(|report| match phase {
            BenchmarkPhase::Baseline => &report.baseline_report_path,
            BenchmarkPhase::Candidate => &report.candidate_report_path,
            BenchmarkPhase::SweSmoke => unreachable!("SWE smoke phase is rejected above"),
        });
        let official_report = official_report_path
            .map(|path| self.parse_official_swe_bench_report(path))
            .transpose()?;
        let score = official_report
            .as_ref()
            .map(|report| report.score)
            .or(result.score);
        let official_report_path = official_report.as_ref().map(|report| report.path.clone());
        let artifact_path = self.write_external_swe_bench_artifact(
            harness,
            phase,
            &result,
            score,
            official_report_path.as_deref(),
        )?;
        Ok(ExternalSweBenchHarnessRun {
            phase,
            harness: harness.name.clone(),
            score,
            result,
            artifact_path,
            official_report_path,
        })
    }

    fn parse_official_swe_bench_report(
        &self,
        report_path: &PathBuf,
    ) -> Result<OfficialSweBenchScore> {
        let path = self.resolve_workspace_file(report_path)?;
        let text = fs::read_to_string(&path).with_context(|| {
            format!(
                "failed to read official SWE-bench report {}",
                path.display()
            )
        })?;
        let report: OfficialSweBenchReport = serde_json::from_str(&text).with_context(|| {
            format!(
                "failed to parse official SWE-bench report {}",
                path.display()
            )
        })?;
        let submitted = report.submitted;
        if submitted == 0 {
            bail!(
                "official SWE-bench report {} has no submitted instances",
                path.display()
            );
        }
        if report.completed < report.resolved {
            bail!(
                "official SWE-bench report {} resolved more instances than completed",
                path.display()
            );
        }
        if report.resolved > submitted {
            bail!(
                "official SWE-bench report {} resolved more instances than submitted",
                path.display()
            );
        }
        let resolved_score = u32::try_from(report.resolved)
            .context("official SWE-bench resolved instance count is too large to score")?;
        let submitted_score = u32::try_from(submitted)
            .context("official SWE-bench submitted instance count is too large to score")?;
        Ok(OfficialSweBenchScore {
            score: f64::from(resolved_score) / f64::from(submitted_score),
            path: relative_or_display(&path, &self.workspace_root),
        })
    }

    fn write_external_swe_bench_artifact(
        &self,
        harness: &ExternalSweBenchHarnessPlan,
        phase: BenchmarkPhase,
        result: &CommandExecutionResult,
        score: Option<f64>,
        official_report_path: Option<&str>,
    ) -> Result<String> {
        let artifact_dir = self.resolve_workspace_file(&harness.artifact_dir)?;
        fs::create_dir_all(&artifact_dir).with_context(|| {
            format!(
                "failed to create SWE-bench harness artifact directory {}",
                artifact_dir.display()
            )
        })?;
        let phase_name = benchmark_phase_name(phase);
        let artifact_path = artifact_dir.join(format!(
            "{}-{phase_name}.json",
            sentence_slug(&harness.name)
        ));
        let artifact = serde_json::json!({
            "phase": phase,
            "harness": harness.name,
            "cmd": result.cmd,
            "workdir": result.workdir,
            "success": result.success,
            "exit_code": result.exit_code,
            "timed_out": result.timed_out,
            "sandbox": result.sandbox,
            "score": score,
            "raw_output_score": result.score,
            "official_report_path": official_report_path,
            "duration_ms": result.duration_ms,
            "stdout": result.stdout,
            "stderr": result.stderr,
        });
        let mut file = fs::File::create(&artifact_path).with_context(|| {
            format!(
                "failed to create SWE-bench harness artifact {}",
                artifact_path.display()
            )
        })?;
        serde_json::to_writer_pretty(&mut file, &artifact).with_context(|| {
            format!(
                "failed to write SWE-bench harness artifact {}",
                artifact_path.display()
            )
        })?;
        writeln!(file).with_context(|| {
            format!(
                "failed to terminate SWE-bench harness artifact {}",
                artifact_path.display()
            )
        })?;
        Ok(relative_or_display(&artifact_path, &self.workspace_root))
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
        if !command.sandbox_required {
            bail!(
                "self-update command '{}' must require sandbox execution",
                command.label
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

    fn run_owned_argv(
        &self,
        label: &str,
        argv: &[String],
        timeout_ms: u64,
    ) -> Result<CommandExecutionResult> {
        if argv.is_empty() {
            bail!("self-update argv command must not be empty");
        }
        let workdir = self.resolve_workdir(".")?;
        let cmd = display_argv(argv);
        self.run_argv_in_workdir(label, argv, &cmd, &workdir, timeout_ms)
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
        #[cfg(test)]
        let program = self.resolve_program_path(program);
        #[cfg(not(test))]
        let program = Self::resolve_program_path(program);
        let start = Instant::now();
        let mut sandbox_argv = vec![program.to_string_lossy().into_owned()];
        sandbox_argv.extend(command_args.iter().cloned());
        let output = SandboxRunner::strict(&self.workspace_root)?
            .run_argv(&sandbox_argv, workdir, timeout_ms)
            .with_context(|| format!("failed to run sandboxed self-update command `{cmd}`"))?;
        let score = parse_score(&output.stdout).or_else(|| parse_score(&output.stderr));

        Ok(CommandExecutionResult {
            label: label.to_owned(),
            cmd: cmd.to_owned(),
            workdir: relative_or_display(workdir, &self.workspace_root),
            success: output.success,
            exit_code: output.exit_code,
            timed_out: output.timed_out,
            sandbox: SandboxExecutionMetadata::new(
                output.sandbox_backend.as_str(),
                output.sandbox_policy.workspace_write,
                output.sandbox_policy.network_disabled,
            ),
            stdout: output.stdout,
            stderr: output.stderr,
            score,
            duration_ms: output.duration_ms.max(start.elapsed().as_millis()),
        })
    }

    #[cfg(test)]
    fn resolve_program_path(&self, program: &str) -> PathBuf {
        let mock_program = self.workspace_root.join("mock-tools").join(program);
        if mock_program.is_file() {
            return mock_program;
        }

        Self::resolve_system_program_path(program)
    }

    #[cfg(not(test))]
    fn resolve_program_path(program: &str) -> PathBuf {
        Self::resolve_system_program_path(program)
    }

    fn resolve_system_program_path(program: &str) -> PathBuf {
        match program {
            "git" => executable_from_env_or_path(GIT_ENV, "git"),
            "cargo" => executable_from_env_or_path(CARGO_ENV, "cargo"),
            "just" => executable_from_env_or_path(JUST_ENV, "just"),
            "sh" => executable_from_env_or_path(SHELL_ENV, "sh"),
            _ => executable_from_path(program),
        }
        .unwrap_or_else(|| PathBuf::from(program))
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

        let mut proposal = UpdateProposal {
            id: parts.id,
            kind: parts.kind,
            title: parts.title,
            rationale: parts.rationale,
            target_modules: parts.target_modules,
            goal_plan: parts.goal_plan,
            implementation_steps: parts.implementation_steps,
            implementation_prompt: String::new(),
            verification,
            rollback,
            git,
            changelog,
        };
        proposal.implementation_prompt = render_implementation_prompt(&proposal);
        proposal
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
            external_swe_bench: None,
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
    render_swe_bench_gate_section(&mut changelog, &report.swe_bench_gate);
    render_external_swe_bench_artifacts_section(&mut changelog, &report.external_swe_bench_results);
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
    if let Some(attempt_commit) = &git_trace.attempt_commit {
        writeln!(
            changelog,
            "- Attempt commit: `{}`",
            short_hash(attempt_commit)
        )
        .expect("writing to String should not fail");
    }
    if let Some(attempt_workspace) = &git_trace.attempt_workspace {
        writeln!(changelog, "- Attempt workspace: `{attempt_workspace}`")
            .expect("writing to String should not fail");
    }
    if let Some(path) = &git_trace.changelog_path {
        writeln!(changelog, "- Changelog path: `{path}`")
            .expect("writing to String should not fail");
    }
    changelog
}

fn render_run_changelog(input: RunChangelogInput<'_>) -> String {
    let mut changelog = render_execution_changelog(input.proposal, input.report, input.git_trace);
    if !input.candidate_update_results.is_empty() {
        render_command_result_section(
            &mut changelog,
            "Candidate Update Results",
            input.candidate_update_results,
        );
    }
    if !input.rollback_results.is_empty() {
        render_command_result_section(&mut changelog, "Rollback Results", input.rollback_results);
    }
    if !input.commit_results.is_empty() {
        render_command_result_section(&mut changelog, "Commit Results", input.commit_results);
    }
    changelog.push_str("\n## Run Status\n\n");
    writeln!(changelog, "- Status: {:?}", input.status).expect("writing to String should not fail");
    writeln!(changelog, "- Summary: {}", input.summary).expect("writing to String should not fail");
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

fn render_swe_bench_gate_section(changelog: &mut String, gate: &SweBenchGateReport) {
    changelog.push_str("\n## SWE-bench Gate\n\n");
    writeln!(changelog, "- Evaluated: {}", gate.evaluated)
        .expect("writing to String should not fail");
    writeln!(changelog, "- Accepted: {}", gate.accepted)
        .expect("writing to String should not fail");
    writeln!(changelog, "- Baseline score: {:?}", gate.baseline_score)
        .expect("writing to String should not fail");
    writeln!(changelog, "- Candidate score: {:?}", gate.candidate_score)
        .expect("writing to String should not fail");
    writeln!(changelog, "- Reason: {}", gate.reason).expect("writing to String should not fail");
}

fn render_external_swe_bench_artifacts_section(
    changelog: &mut String,
    runs: &[ExternalSweBenchHarnessRun],
) {
    if runs.is_empty() {
        return;
    }

    changelog.push_str("\n## External SWE-bench Artifacts\n\n");
    for artifact in runs.iter().map(ExternalSweBenchArtifactReport::from) {
        writeln!(
            changelog,
            "- {:?} {}: success={} score={:?} artifact=`{}`",
            artifact.phase,
            artifact.harness,
            artifact.success,
            artifact.score,
            artifact.artifact_path
        )
        .expect("writing to String should not fail");
    }
}

fn ensure_all_results_succeeded(results: &[CommandExecutionResult], context: &str) -> Result<()> {
    if let Some(failed) = results.iter().find(|result| !result.success) {
        bail!("{context} failed: {}", output_summary(failed));
    }
    Ok(())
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
            "- {}: cmd=`{}`, workdir=`{}`, success={}, exit={:?}, timed_out={}, sandbox_backend={}, workspace_write={}, network_disabled={}, score={:?}, duration_ms={}",
            result.label,
            result.cmd,
            result.workdir,
            result.success,
            result.exit_code,
            result.timed_out,
            result.sandbox.backend,
            result.sandbox.workspace_write,
            result.sandbox.network_disabled,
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
                "{} success={} sandbox_backend={} score={:?}",
                result.label, result.success, result.sandbox.backend, result.score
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
    external_swe_bench_results: &[ExternalSweBenchHarnessRun],
) -> VerificationScorecard {
    let mut scorecard = VerificationScorecard {
        baseline_scores: collect_benchmark_scores(BenchmarkPhase::Baseline, baseline_results),
        candidate_scores: collect_benchmark_scores(BenchmarkPhase::Candidate, candidate_results),
        baseline_swe_smoke_score: baseline_swe_smoke_result
            .and_then(|result| benchmark_score_from_result(BenchmarkPhase::Baseline, result)),
        candidate_swe_smoke_score: candidate_swe_smoke_result
            .and_then(|result| benchmark_score_from_result(BenchmarkPhase::Candidate, result)),
    };
    for harness in external_swe_bench_results {
        if let Some(score) = harness.score {
            let benchmark = BenchmarkScore {
                name: "swe".to_owned(),
                phase: harness.phase,
                label: format!("{} external SWE-bench harness", harness.harness),
                cmd: harness.result.cmd.clone(),
                score,
                trusted_swe_bench: harness.official_report_path.is_some(),
            };
            match harness.phase {
                BenchmarkPhase::Baseline => scorecard.baseline_scores.push(benchmark),
                BenchmarkPhase::Candidate => scorecard.candidate_scores.push(benchmark),
                BenchmarkPhase::SweSmoke => {}
            }
        }
    }
    scorecard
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
        trusted_swe_bench: false,
    })
}

const fn benchmark_phase_name(phase: BenchmarkPhase) -> &'static str {
    match phase {
        BenchmarkPhase::Baseline => "baseline",
        BenchmarkPhase::Candidate => "candidate",
        BenchmarkPhase::SweSmoke => "swe-smoke",
    }
}

fn swe_bench_gate_from_scorecard(scorecard: &VerificationScorecard) -> SweBenchGateReport {
    let baseline = scorecard
        .baseline_scores
        .iter()
        .find(|score| score.name == "swe" && score.trusted_swe_bench);
    let candidate = scorecard
        .candidate_scores
        .iter()
        .find(|score| score.name == "swe" && score.trusted_swe_bench);
    if baseline.is_none() && candidate.is_none() {
        return SweBenchGateReport {
            evaluated: true,
            accepted: false,
            reason: "baseline and candidate SWE-bench scores were missing".to_owned(),
            baseline_score: None,
            candidate_score: None,
        };
    }
    let Some(baseline) = baseline else {
        return SweBenchGateReport {
            evaluated: true,
            accepted: false,
            reason: "baseline SWE-bench score was missing".to_owned(),
            baseline_score: None,
            candidate_score: candidate.map(|score| score.score),
        };
    };
    let Some(candidate) = candidate else {
        return SweBenchGateReport {
            evaluated: true,
            accepted: false,
            reason: "candidate SWE-bench score was missing".to_owned(),
            baseline_score: Some(baseline.score),
            candidate_score: None,
        };
    };

    swe_bench_gate_from_scores(baseline, candidate)
}

fn swe_bench_gate_from_scores(
    baseline: &BenchmarkScore,
    candidate: &BenchmarkScore,
) -> SweBenchGateReport {
    if candidate.score < baseline.score {
        SweBenchGateReport {
            evaluated: true,
            accepted: false,
            reason: format!(
                "candidate SWE-bench score {} regressed below baseline {}",
                candidate.score, baseline.score
            ),
            baseline_score: Some(baseline.score),
            candidate_score: Some(candidate.score),
        }
    } else {
        SweBenchGateReport {
            evaluated: true,
            accepted: true,
            reason: format!(
                "candidate SWE-bench score {} is not below baseline {}",
                candidate.score, baseline.score
            ),
            baseline_score: Some(baseline.score),
            candidate_score: Some(candidate.score),
        }
    }
}

fn swe_smoke_regression_reason(scorecard: &VerificationScorecard) -> Option<String> {
    let baseline = scorecard.baseline_swe_smoke_score.as_ref()?;
    let candidate = scorecard.candidate_swe_smoke_score.as_ref()?;
    (candidate.score < baseline.score).then(|| {
        format!(
            "SWE smoke score {} regressed below baseline {}",
            candidate.score, baseline.score
        )
    })
}

fn comparison_with_additional_rejections(
    comparison: VerificationComparison,
    additional_rejection_reasons: Vec<String>,
) -> VerificationComparison {
    if additional_rejection_reasons.is_empty() {
        comparison
    } else {
        VerificationComparison {
            accepted: false,
            reason: format!(
                "{}; {}",
                comparison.reason,
                additional_rejection_reasons.join("; ")
            ),
            baseline_score: comparison.baseline_score,
            candidate_score: comparison.candidate_score,
        }
    }
}

fn verification_summary(proposal_id: &str, comparison: &VerificationComparison) -> String {
    if comparison.accepted {
        format!(
            "proposal {} accepted by verification: {}",
            proposal_id, comparison.reason
        )
    } else {
        format!(
            "proposal {} rejected by verification: {}",
            proposal_id, comparison.reason
        )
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
    let external_swe_bench_results = baseline_report
        .external_swe_bench_results
        .into_iter()
        .chain(candidate_report.external_swe_bench_results)
        .collect::<Vec<_>>();
    let scorecard = build_scorecard(
        &baseline_report.baseline_results,
        &candidate_report.candidate_results,
        baseline_report.swe_smoke_result.as_ref(),
        candidate_report.swe_smoke_result.as_ref(),
        &external_swe_bench_results,
    );
    let swe_bench_gate = swe_bench_gate_from_scorecard(&scorecard);
    let mut additional_rejection_reasons = Vec::new();
    if !swe_bench_gate.accepted {
        additional_rejection_reasons.push(swe_bench_gate.reason.clone());
    }
    if let Some(reason) = swe_smoke_regression_reason(&scorecard) {
        additional_rejection_reasons.push(reason);
    }
    let comparison =
        comparison_with_additional_rejections(comparison, additional_rejection_reasons);
    let rollback_preview = if rollback_mode == RollbackMode::Preview && !comparison.accepted {
        proposal.rollback.commands.clone()
    } else {
        Vec::new()
    };
    let summary = verification_summary(&proposal.id, &comparison);

    SelfUpdateExecutionReport {
        proposal_id: proposal.id.clone(),
        scorecard,
        swe_bench_gate,
        baseline_results: baseline_report.baseline_results,
        candidate_results: candidate_report.candidate_results,
        swe_smoke_result: candidate_report.swe_smoke_result,
        external_swe_bench_results,
        comparison,
        rollback_preview,
        summary,
    }
}

fn reject_candidate_update(
    verification_report: &mut SelfUpdateExecutionReport,
    proposal_id: &str,
    reason: &str,
) {
    verification_report.comparison = VerificationComparison {
        accepted: false,
        reason: reason.to_owned(),
        baseline_score: verification_report.comparison.baseline_score,
        candidate_score: verification_report.comparison.candidate_score,
    };
    verification_report.summary = format!("proposal {proposal_id} rejected: {reason}");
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

fn unique_attempt_workspace_name(proposal_id: &str) -> String {
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis();
    format!("{}-{now}", sentence_slug(proposal_id))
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

fn render_implementation_prompt(proposal: &UpdateProposal) -> String {
    let targets = if proposal.target_modules.is_empty() {
        "None inferred".to_owned()
    } else {
        proposal.target_modules.join(", ")
    };
    let active_goals = proposal
        .goal_plan
        .active_goals
        .iter()
        .map(|goal| {
            format!(
                "- [{}] {:?} {:?}: {}",
                goal.id, goal.priority, goal.status, goal.description
            )
        })
        .collect::<Vec<_>>()
        .join("\n");
    let steps = proposal
        .implementation_steps
        .iter()
        .map(|step| format!("- {step}"))
        .collect::<Vec<_>>()
        .join("\n");
    let candidate_checks = proposal
        .verification
        .candidate_commands
        .iter()
        .map(|command| format!("- {}: `{}`", command.label, command.cmd))
        .collect::<Vec<_>>()
        .join("\n");
    let rollback_commands = proposal
        .rollback
        .commands
        .iter()
        .map(|command| format!("- {}: `{}`", command.label, command.cmd))
        .collect::<Vec<_>>()
        .join("\n");

    format!(
        "# Execute Sapience Self Update\n\n\
         Proposal: {}\n\
         ID: {}\n\
         Kind: {:?}\n\
         Target modules: {targets}\n\n\
         ## Reason\n\n{}\n\n\
         ## Active Goals\n\n{active_goals}\n\n\
         ## Implementation Steps\n\n{steps}\n\n\
         ## Required Editing Tool\n\n\
         Use `self_modify` to inspect Sapience source files, validate patches in an isolated copy, and apply the smallest source patch that satisfies the active goals. Do not modify files outside Sapience source directories.\n\n\
         ## Verification Gates\n\n\
         Run or preserve these candidate checks before accepting the change:\n{candidate_checks}\n\
         - SWE smoke: `{}`\n\n\
         Acceptance rule: {}\n\n\
         ## Rollback And Traceability\n\n\
         Roll back if: {}\n\
         Rollback commands:\n{rollback_commands}\n\
         Changelog path: `{}`\n\
         Commit template: `{}`\n",
        proposal.title,
        proposal.id,
        proposal.kind,
        proposal.rationale,
        proposal.verification.swe_smoke_command.cmd,
        proposal.verification.acceptance_rule,
        proposal.rollback.trigger,
        proposal.git.changelog_path,
        proposal.git.commit_message_template
    )
}

fn proposal_with_optional_verification_override(
    mut proposal: UpdateProposal,
    verification_override: Option<VerificationPipeline>,
) -> UpdateProposal {
    let Some(verification) = verification_override else {
        return proposal;
    };
    proposal.verification = verification;
    proposal.changelog = render_changelog_body(
        &proposal.id,
        proposal.kind,
        &proposal.title,
        &proposal.rationale,
        &proposal.target_modules,
        &proposal.verification,
    );
    proposal.implementation_prompt = render_implementation_prompt(&proposal);
    proposal
}

fn proposal_with_optional_external_swe_bench(
    mut proposal: UpdateProposal,
    external_swe_bench: Option<ExternalSweBenchHarnessPlan>,
) -> UpdateProposal {
    if let Some(external_swe_bench) = external_swe_bench {
        proposal.verification.external_swe_bench = Some(external_swe_bench);
        proposal.changelog = render_changelog_body(
            &proposal.id,
            proposal.kind,
            &proposal.title,
            &proposal.rationale,
            &proposal.target_modules,
            &proposal.verification,
        );
        proposal.implementation_prompt = render_implementation_prompt(&proposal);
    }
    proposal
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
    /// Candidate code-update commands to run after baseline capture.
    pub candidate_commands: Vec<CandidateUpdateCommand>,
    /// Whether to include SWE smoke benchmark in verification.
    pub run_swe_smoke: bool,
    /// Whether to git-commit accepted changes.
    pub commit_on_accept: bool,
    /// Whether to git-rollback rejected changes.
    pub rollback_on_reject: bool,
    /// Workspace-relative changelog path.
    pub changelog_path: PathBuf,
    /// Workspace-relative append-only attempt ledger path.
    pub attempt_ledger_path: PathBuf,
    /// Optional commit message used when commit policy is enabled.
    pub commit_message: Option<String>,
    /// Maximum number of candidate attempts before giving up.
    pub max_candidate_attempts: usize,
    /// Optional external SWE-bench harness to run for this cycle.
    pub external_swe_bench: Option<ExternalSweBenchHarnessPlan>,
    /// Optional verification override, useful for deterministic local dry runs and tests.
    pub verification_override: Option<VerificationPipeline>,
}

impl Default for SelfUpdateOrchestratorOptions {
    fn default() -> Self {
        Self {
            candidate_commands: Vec::new(),
            run_swe_smoke: false,
            commit_on_accept: true,
            rollback_on_reject: true,
            changelog_path: PathBuf::from(DEFAULT_CHANGELOG_PATH),
            attempt_ledger_path: PathBuf::from(DEFAULT_ATTEMPT_LEDGER_PATH),
            commit_message: None,
            max_candidate_attempts: 1,
            external_swe_bench: None,
            verification_override: None,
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
    /// Number of candidate attempts actually executed.
    pub attempt_count: usize,
    /// Maximum candidate attempts allowed for this cycle.
    pub max_candidate_attempts: usize,
    /// One entry per candidate attempt, in execution order.
    pub attempts: Vec<SelfUpdateAttemptReport>,
    /// Final orchestrator status.
    pub status: SelfUpdateOrchestratorStatus,
    /// Human-readable summary.
    pub summary: String,
}

/// Structured metadata for one self-update candidate attempt.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SelfUpdateAttemptReport {
    /// 1-based attempt ordinal.
    pub attempt: usize,
    /// Final status of this attempt.
    pub status: SelfUpdateRunStatus,
    /// Attempt summary from the runner.
    pub summary: String,
    /// Git trace captured for this attempt.
    pub git_trace: SelfUpdateGitTrace,
    /// Workspace-relative changelog path written for this attempt, if any.
    pub changelog_path: Option<String>,
    /// Number of candidate update commands or hooks executed.
    pub candidate_update_count: usize,
    /// Whether all candidate update commands or hooks succeeded.
    pub candidate_update_success: bool,
    /// SWE-bench gate result for this attempt, when the run executed verification.
    pub swe_bench_gate: SweBenchGateReport,
    /// External SWE-bench artifact metadata captured during verification.
    #[serde(default)]
    pub external_swe_bench_artifacts: Vec<ExternalSweBenchArtifactReport>,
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
                attempt_count: 0,
                max_candidate_attempts: options.max_candidate_attempts.max(1),
                attempts: Vec::new(),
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
            .expect("proposal must exist for run_evolution")
            .clone();

        let max_attempts = options.max_candidate_attempts.max(1);
        let rollback_on_reject = options.rollback_on_reject;
        let runner = SelfUpdateRunner::for_workspace(&self.workspace)?;
        let run_options = SelfUpdateRunOptions {
            candidate_commands: options.candidate_commands,
            verification_override: options.verification_override,
            external_swe_bench: options.external_swe_bench,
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
            commit_message: options
                .commit_message
                .unwrap_or_else(|| format!("self-update: {}", proposal.title)),
            max_candidate_attempts: max_attempts,
        };

        let mut attempts = Vec::new();
        for attempt in 1..=max_attempts {
            let mut run_report = runner
                .run_proposal(proposal.clone(), run_options.clone())
                .with_context(|| format!("self-update attempt {attempt}/{max_attempts} failed"))?;
            let status = orchestrator_status_from_run_status(run_report.status);
            attempts.push(attempt_report_from_run(attempt, &run_report));
            let summary = orchestrator_run_summary(
                &proposal,
                &analysis,
                &run_report,
                status,
                AttemptSummary {
                    attempt,
                    max_attempts,
                    retry_stopped: run_report.status != SelfUpdateRunStatus::Accepted
                        && attempt < max_attempts
                        && !rollback_on_reject,
                },
            );

            if run_report.status == SelfUpdateRunStatus::Accepted
                || attempt == max_attempts
                || !rollback_on_reject
            {
                append_attempt_ledger_entries(
                    &self.workspace,
                    &options.attempt_ledger_path,
                    &proposal,
                    max_attempts,
                    &attempts,
                )?;
                if run_report.status == SelfUpdateRunStatus::Accepted && options.commit_on_accept {
                    commit_attempt_ledger(
                        &runner,
                        &options.attempt_ledger_path,
                        &format!("self-update: record attempts for {}", proposal.title),
                    )?;
                    run_report.git_trace.final_ref = runner.git_ref()?;
                }
                return Ok(SelfUpdateOrchestratorReport {
                    analysis,
                    run_report: Some(run_report),
                    attempt_count: attempt,
                    max_candidate_attempts: max_attempts,
                    attempts,
                    status,
                    summary,
                });
            }
        }

        unreachable!("self-update attempts are coerced to at least one")
    }
}

fn attempt_report_from_run(
    attempt: usize,
    run_report: &SelfUpdateRunReport,
) -> SelfUpdateAttemptReport {
    SelfUpdateAttemptReport {
        attempt,
        status: run_report.status,
        summary: run_report.summary.clone(),
        git_trace: run_report.git_trace.clone(),
        changelog_path: run_report.git_trace.changelog_path.clone(),
        candidate_update_count: run_report.candidate_update_results.len(),
        candidate_update_success: run_report
            .candidate_update_results
            .iter()
            .all(|result| result.success),
        swe_bench_gate: run_report.verification_report.swe_bench_gate.clone(),
        external_swe_bench_artifacts: run_report
            .verification_report
            .external_swe_bench_results
            .iter()
            .map(ExternalSweBenchArtifactReport::from)
            .collect(),
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct AttemptSummary {
    attempt: usize,
    max_attempts: usize,
    retry_stopped: bool,
}

const fn orchestrator_status_from_run_status(
    status: SelfUpdateRunStatus,
) -> SelfUpdateOrchestratorStatus {
    match status {
        SelfUpdateRunStatus::Accepted => SelfUpdateOrchestratorStatus::Accepted,
        SelfUpdateRunStatus::RejectedPreviewRollback | SelfUpdateRunStatus::RejectedRolledBack => {
            SelfUpdateOrchestratorStatus::Rejected
        }
    }
}

fn orchestrator_run_summary(
    proposal: &UpdateProposal,
    analysis: &SelfUpdateOrchestratorAnalysis,
    run_report: &SelfUpdateRunReport,
    status: SelfUpdateOrchestratorStatus,
    attempt: AttemptSummary,
) -> String {
    let attempt_note = if attempt.max_attempts > 1 {
        format!(" | attempt: {}/{}", attempt.attempt, attempt.max_attempts)
    } else {
        String::new()
    };
    let retry_note = if attempt.retry_stopped {
        " | retry stopped because rollback_on_reject is disabled"
    } else {
        ""
    };
    format!(
        "evolution cycle: {} | signals: {} | status: {:?}{attempt_note}{retry_note} | {}",
        proposal.title,
        analysis.signals.len(),
        status,
        run_report.summary
    )
}

fn idle_run_summary(
    run_report: &SelfUpdateRunReport,
    attempt_count: usize,
    max_candidate_attempts: usize,
) -> String {
    if max_candidate_attempts > 1 {
        format!(
            "idle self-update ran attempt {attempt_count}/{max_candidate_attempts}: {}",
            run_report.summary
        )
    } else {
        format!("idle self-update ran: {}", run_report.summary)
    }
}

fn append_attempt_ledger_entry(
    workspace: &Path,
    ledger_path: &Path,
    proposal: &UpdateProposal,
    max_candidate_attempts: usize,
    attempt: &SelfUpdateAttemptReport,
) -> Result<()> {
    let path = resolve_workspace_ledger_path(workspace, ledger_path)?;
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).with_context(|| {
            format!(
                "failed to create attempt ledger directory {}",
                parent.display()
            )
        })?;
    }
    let entry = serde_json::json!({
        "proposal_id": proposal.id,
        "proposal_title": proposal.title,
        "attempt": attempt.attempt,
        "max_candidate_attempts": max_candidate_attempts,
        "status": attempt.status,
        "summary": attempt.summary,
        "git_trace": attempt.git_trace,
        "changelog_path": attempt.changelog_path,
        "candidate_update_count": attempt.candidate_update_count,
        "candidate_update_success": attempt.candidate_update_success,
        "swe_bench_gate": attempt.swe_bench_gate,
        "external_swe_bench_artifacts": attempt.external_swe_bench_artifacts,
    });
    let mut file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(&path)
        .with_context(|| format!("failed to open attempt ledger {}", path.display()))?;
    serde_json::to_writer(&mut file, &entry)
        .with_context(|| format!("failed to write attempt ledger {}", path.display()))?;
    writeln!(file)
        .with_context(|| format!("failed to terminate ledger line {}", path.display()))?;
    Ok(())
}

fn append_attempt_ledger_entries(
    workspace: &Path,
    ledger_path: &Path,
    proposal: &UpdateProposal,
    max_candidate_attempts: usize,
    attempts: &[SelfUpdateAttemptReport],
) -> Result<()> {
    for attempt in attempts {
        append_attempt_ledger_entry(
            workspace,
            ledger_path,
            proposal,
            max_candidate_attempts,
            attempt,
        )?;
    }
    Ok(())
}

#[cfg(test)]
fn read_attempt_ledger(path: &Path) -> Result<Vec<SelfUpdateAttemptReport>> {
    let text = fs::read_to_string(path)
        .with_context(|| format!("failed to read attempt ledger {}", path.display()))?;
    text.lines()
        .map(|line| {
            serde_json::from_str::<SelfUpdateAttemptReport>(line)
                .with_context(|| format!("failed to parse attempt ledger {}", path.display()))
        })
        .collect()
}

fn commit_attempt_ledger(
    runner: &SelfUpdateRunner,
    ledger_path: &Path,
    message: &str,
) -> Result<()> {
    if message.trim().is_empty() {
        bail!("attempt ledger commit message must not be empty");
    }
    let path_arg = ledger_path.to_string_lossy().to_string();
    let stage = runner.source_executor.run_argv(
        "stage attempt ledger",
        &["git", "add", "--", &path_arg],
        30_000,
    )?;
    ensure_all_results_succeeded(std::slice::from_ref(&stage), "stage attempt ledger")?;
    let commit = runner.source_executor.run_argv(
        "commit attempt ledger",
        &["git", "commit", "-m", message],
        30_000,
    )?;
    ensure_all_results_succeeded(std::slice::from_ref(&commit), "commit attempt ledger")?;
    Ok(())
}

fn resolve_workspace_ledger_path(workspace: &Path, ledger_path: &Path) -> Result<PathBuf> {
    if ledger_path.is_absolute() {
        if ledger_path.starts_with(workspace) {
            Ok(ledger_path.to_path_buf())
        } else {
            bail!(
                "attempt ledger path escapes workspace: {}",
                ledger_path.display()
            );
        }
    } else {
        Ok(workspace.join(ledger_path))
    }
}
#[cfg(test)]
#[path = "self_update_test.rs"]
mod tests;
