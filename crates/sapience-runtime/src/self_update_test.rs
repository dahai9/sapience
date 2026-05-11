use std::fs;
use std::path::Path;
use std::process::Command;

use super::{
    CommandExecutionResult, CommandPlan, ExternalSweBenchHarnessPlan, FeatureRequest, GoalPriority,
    IdleSelfUpdateMode, IdleSelfUpdatePolicy, IdleSelfUpdateScheduler, IdleSelfUpdateSkipReason,
    IdleSelfUpdateSource, IdleSelfUpdateTick, IdleSelfUpdateTickStatus, RuntimeSignal,
    RuntimeSignalKind, SandboxExecutionMetadata, SelfUpdateCommitPolicy,
    SelfUpdateExecutionOptions, SelfUpdateExecutor, SelfUpdateGitTrace, SelfUpdateOrchestrator,
    SelfUpdateOrchestratorOptions, SelfUpdateOrchestratorStatus, SelfUpdatePlanner,
    SelfUpdateRollbackPolicy, SelfUpdateRunOptions, SelfUpdateRunSource, SelfUpdateRunStatus,
    SelfUpdateRunner, SignalSeverity, VerificationPipeline, VerificationRunResult,
    compare_verification, render_changelog, render_execution_changelog,
};
use tempfile::tempdir;

#[test]
fn feature_request_becomes_traceable_update_proposal() {
    let planner = SelfUpdatePlanner::for_workspace("/workspace/sapience");
    let proposal = planner.propose_feature(FeatureRequest {
        request: "Add a CLI command that plans self updates from user feature requests".to_owned(),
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
    assert!(proposal.implementation_prompt.contains("Use `self_modify`"));
    assert!(proposal.implementation_prompt.contains("SWE smoke"));
    assert!(
        proposal
            .implementation_prompt
            .contains("CLI prints JSON when --json is set")
    );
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
fn orchestrator_evolve_from_request_preserves_the_analyzed_proposal() {
    let tempdir = tempdir().expect("tempdir should be created");
    setup_self_update_repo(tempdir.path());

    let orchestrator = SelfUpdateOrchestrator::for_workspace(tempdir.path())
        .expect("orchestrator should be created");
    let report = with_mocked_verification_tools(tempdir.path(), || {
        orchestrator
            .evolve_from_request(
                FeatureRequest {
                    request: "Improve the workspace update loop".to_owned(),
                    acceptance_criteria: vec!["preserve analyzed proposal".to_owned()],
                    target_modules: vec!["crates/sapience-runtime".to_owned()],
                },
                SelfUpdateOrchestratorOptions {
                    candidate_commands: vec![super::CandidateUpdateCommand::new(
                        CommandPlan::exec("apply accepted change", "sh apply_accept.sh", 30_000),
                    )],
                    run_swe_smoke: false,
                    commit_on_accept: false,
                    rollback_on_reject: false,
                    changelog_path: tempdir.path().join("docs/orchestrator-request.md"),
                    attempt_ledger_path: tempdir.path().join("docs/orchestrator-request.jsonl"),
                    commit_message: None,
                    max_candidate_attempts: 1,
                    external_swe_bench: None,
                    verification_override: Some(test_pipeline(true)),
                },
            )
            .expect("orchestrator should run")
    });

    assert_report_preserves_analysis_proposal(&report);
}

#[test]
fn orchestrator_evolve_from_history_preserves_the_analyzed_proposal() {
    let tempdir = tempdir().expect("tempdir should be created");
    setup_self_update_repo(tempdir.path());

    let orchestrator = SelfUpdateOrchestrator::for_workspace(tempdir.path())
        .expect("orchestrator should be created");
    let report = with_mocked_verification_tools(tempdir.path(), || {
        orchestrator
            .evolve_from_history(
                "用户说 prompt history 不好用",
                SelfUpdateOrchestratorOptions {
                    candidate_commands: vec![super::CandidateUpdateCommand::new(
                        CommandPlan::exec("apply accepted change", "sh apply_accept.sh", 30_000),
                    )],
                    run_swe_smoke: false,
                    commit_on_accept: false,
                    rollback_on_reject: false,
                    changelog_path: tempdir.path().join("docs/orchestrator-history.md"),
                    attempt_ledger_path: tempdir.path().join("docs/orchestrator-history.jsonl"),
                    commit_message: None,
                    max_candidate_attempts: 1,
                    external_swe_bench: None,
                    verification_override: Some(test_pipeline(true)),
                },
            )
            .expect("orchestrator should run")
    });

    assert_report_preserves_analysis_proposal(&report);
}

#[test]
fn orchestrator_run_uses_configured_candidate_commands_and_commit_message() {
    let tempdir = tempdir().expect("tempdir should be created");
    setup_self_update_repo(tempdir.path());
    let message = "self-update-accepted-change";
    write_script(
        tempdir.path().join("external_swe.sh"),
        "if [ \"$1\" = baseline ]; then printf 'score=4\\n'; else printf 'score=5\\n'; fi\n",
    );

    let orchestrator = SelfUpdateOrchestrator::for_workspace(tempdir.path())
        .expect("orchestrator should be created");
    let report = with_mocked_verification_tools(tempdir.path(), || {
        orchestrator
            .evolve_from_request(
                FeatureRequest::new("commit accepted orchestrator update"),
                SelfUpdateOrchestratorOptions {
                    candidate_commands: vec![super::CandidateUpdateCommand::new(
                        CommandPlan::exec("apply accepted change", "sh apply_accept.sh", 30_000),
                    )],
                    run_swe_smoke: true,
                    commit_on_accept: true,
                    rollback_on_reject: true,
                    changelog_path: "docs/orchestrator-committed.md".into(),
                    attempt_ledger_path: "docs/orchestrator-committed.jsonl".into(),
                    commit_message: Some(message.to_owned()),
                    max_candidate_attempts: 1,
                    external_swe_bench: Some(local_external_swe_bench_plan()),
                    verification_override: Some(test_score_pipeline(tempdir.path(), 1.0, 2.0, 3.0)),
                },
            )
            .expect("orchestrator should run")
    });

    let run = report.run_report.expect("run report should be present");
    assert_eq!(report.status, SelfUpdateOrchestratorStatus::Accepted);
    assert_eq!(report.attempt_count, 1);
    assert_eq!(report.max_candidate_attempts, 1);
    assert_eq!(report.attempts.len(), 1);
    assert_eq!(report.attempts[0].status, SelfUpdateRunStatus::Accepted);
    assert!(report.attempts[0].swe_bench_gate.evaluated);
    assert!(report.attempts[0].swe_bench_gate.accepted);
    assert_eq!(report.attempts[0].swe_bench_gate.baseline_score, Some(0.5));
    assert_eq!(report.attempts[0].swe_bench_gate.candidate_score, Some(1.0));
    assert_eq!(report.attempts[0].external_swe_bench_artifacts.len(), 2);
    assert!(
        report.attempts[0]
            .external_swe_bench_artifacts
            .iter()
            .all(|artifact| artifact.harness == "local swe bench")
    );
    assert_eq!(run.status, SelfUpdateRunStatus::Accepted);
    assert_eq!(
        fs::read_to_string(tempdir.path().join("app.txt"))
            .expect("candidate command should update tracked file"),
        "after accepted\n"
    );
    let accepted_commit = run
        .git_trace
        .accepted_commit
        .as_ref()
        .expect("accepted run should record the accepted commit");
    assert_eq!(
        git_output(
            tempdir.path(),
            &["log", "-1", "--pretty=%B", accepted_commit]
        )
        .trim(),
        message
    );
    assert!(
        git_output(tempdir.path(), &["log", "-1", "--pretty=%B"])
            .contains("self-update: record attempts for")
    );
    assert_eq!(
        run.git_trace.final_ref,
        git_output(tempdir.path(), &["rev-parse", "HEAD"]).trim()
    );
    assert_ne!(
        run.git_trace.final_ref,
        *run.git_trace
            .accepted_commit
            .as_ref()
            .expect("accepted commit should be present")
    );
    assert!(
        tempdir
            .path()
            .join("docs/orchestrator-committed.md")
            .exists()
    );
    let ledger = read_jsonl_values(tempdir.path().join("docs/orchestrator-committed.jsonl"));
    assert_eq!(ledger.len(), 1);
    assert_eq!(ledger[0]["swe_bench_gate"]["evaluated"], true);
    assert_eq!(ledger[0]["swe_bench_gate"]["accepted"], true);
    assert_eq!(ledger[0]["swe_bench_gate"]["baseline_score"], 0.5);
    assert_eq!(ledger[0]["swe_bench_gate"]["candidate_score"], 1.0);
    assert_external_swe_bench_ledger_artifacts(&ledger[0]);
    assert!(git_status(tempdir.path()).trim().is_empty());
}

#[test]
fn orchestrator_retries_rejected_candidates_until_attempt_limit() {
    let tempdir = tempdir().expect("tempdir should be created");
    setup_self_update_repo(tempdir.path());
    let attempt_state = tempdir.path().join(".git/sapience-attempt-count");
    write_script(
        tempdir.path().join("apply_retry.sh"),
        &format!(
            "state='{}'\n\
                 attempt=$(cat \"$state\" 2>/dev/null || printf 0)\n\
                 attempt=$((attempt + 1))\n\
                 printf '%s\\n' \"$attempt\" > \"$state\"\n\
                 if [ \"$attempt\" -lt 2 ]; then\n\
                   printf 'after rejected\\n' > app.txt\n\
                   printf 'first attempt rejected\\n'\n\
                   exit 7\n\
                 else\n\
                   printf 'after accepted\\n' > app.txt\n\
                 fi\n",
            attempt_state.display()
        ),
    );
    run_git(tempdir.path(), &["add", "apply_retry.sh"]);
    run_git(
        tempdir.path(),
        &["commit", "-m", "add retry candidate script"],
    );
    let orchestrator = SelfUpdateOrchestrator::for_workspace(tempdir.path())
        .expect("orchestrator should be created");

    let report = with_mocked_verification_tools(tempdir.path(), || {
        orchestrator
            .evolve_from_request(
                FeatureRequest::new("retry rejected self update candidate"),
                SelfUpdateOrchestratorOptions {
                    candidate_commands: vec![super::CandidateUpdateCommand::new(
                        CommandPlan::exec("apply retrying candidate", "sh apply_retry.sh", 30_000),
                    )],
                    run_swe_smoke: false,
                    commit_on_accept: false,
                    rollback_on_reject: true,
                    changelog_path: "docs/orchestrator-retry.md".into(),
                    attempt_ledger_path: "docs/orchestrator-retry.jsonl".into(),
                    commit_message: None,
                    max_candidate_attempts: 2,
                    external_swe_bench: None,
                    verification_override: Some(test_pipeline(true)),
                },
            )
            .expect("orchestrator should retry and accept")
    });

    let run = report.run_report.expect("run report should be present");
    assert_eq!(report.status, SelfUpdateOrchestratorStatus::Accepted);
    assert_eq!(report.attempt_count, 2);
    assert_eq!(report.max_candidate_attempts, 2);
    assert_eq!(report.attempts.len(), 2);
    assert_eq!(
        report.attempts[0].status,
        SelfUpdateRunStatus::RejectedRolledBack
    );
    assert_eq!(report.attempts[1].status, SelfUpdateRunStatus::Accepted);
    assert!(!report.attempts[0].candidate_update_success);
    assert!(report.attempts[1].candidate_update_success);
    assert_eq!(run.status, SelfUpdateRunStatus::Accepted);
    assert!(report.summary.contains("attempt: 2/2"));
    assert_eq!(
        fs::read_to_string(tempdir.path().join("app.txt"))
            .expect("second candidate should update tracked file"),
        "after accepted\n"
    );
    assert_eq!(
        fs::read_to_string(attempt_state).expect("attempt counter should survive rollback"),
        "2\n"
    );
    let ledger_path = tempdir.path().join("docs/orchestrator-retry.jsonl");
    let parsed_ledger =
        super::read_attempt_ledger(&ledger_path).expect("typed attempt ledger should parse");
    assert_eq!(parsed_ledger.len(), 2);
    assert_eq!(
        parsed_ledger[0].status,
        SelfUpdateRunStatus::RejectedRolledBack
    );
    assert_eq!(parsed_ledger[1].status, SelfUpdateRunStatus::Accepted);
    let ledger = read_jsonl_values(ledger_path);
    assert_eq!(ledger.len(), 2);
    assert_eq!(ledger[0]["attempt"], 1);
    assert_eq!(ledger[0]["status"], "RejectedRolledBack");
    assert_eq!(ledger[0]["swe_bench_gate"]["evaluated"], true);
    assert_eq!(ledger[0]["swe_bench_gate"]["accepted"], true);
    assert_eq!(ledger[0]["swe_bench_gate"]["baseline_score"], 0.5);
    assert_eq!(ledger[0]["swe_bench_gate"]["candidate_score"], 1.0);
    assert_eq!(ledger[1]["attempt"], 2);
    assert_eq!(ledger[1]["status"], "Accepted");
    assert_eq!(ledger[1]["swe_bench_gate"]["evaluated"], true);
    assert_eq!(ledger[1]["swe_bench_gate"]["accepted"], true);
    assert_eq!(ledger[1]["swe_bench_gate"]["baseline_score"], 0.5);
    assert_eq!(ledger[1]["swe_bench_gate"]["candidate_score"], 1.0);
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
    write_script(
        tempdir.path().join("external_swe.sh"),
        "if [ \"$1\" = baseline ]; then printf 'score=1\\n'; else printf 'score=2\\n'; fi\n",
    );
    write_official_swe_bench_report(tempdir.path().join("baseline-official.json"), 2, 2, 1);
    write_official_swe_bench_report(tempdir.path().join("candidate-official.json"), 2, 2, 2);
    let mut proposal = SelfUpdatePlanner::for_workspace(tempdir.path())
        .propose_feature(FeatureRequest::new("verify harmless commands"));
    proposal.verification.baseline_commands = vec![CommandPlan::exec(
        "baseline SWE score",
        "sh baseline.sh",
        30_000,
    )];
    proposal.verification.candidate_commands = vec![CommandPlan::exec(
        "candidate SWE score",
        "sh candidate.sh",
        30_000,
    )];
    proposal.verification.external_swe_bench = Some(local_external_swe_bench_plan());

    let report = SelfUpdateExecutor::for_workspace(tempdir.path())
        .expect("executor should be created")
        .execute_verification(&proposal, no_swe_smoke_verification())
        .expect("verification should execute");

    assert!(report.comparison.accepted);
    assert_eq!(report.baseline_results[0].score, Some(1.0));
    assert_eq!(report.candidate_results[0].score, Some(2.0));
    assert_eq!(report.swe_bench_gate.baseline_score, Some(0.5));
    assert_eq!(report.swe_bench_gate.candidate_score, Some(1.0));
    assert!(report.rollback_preview.is_empty());
}

#[test]
fn executor_rejects_missing_swe_bench_scores() {
    let tempdir = tempdir().expect("tempdir should be created");
    write_script(tempdir.path().join("baseline.sh"), "printf 'score=1\\n'\n");
    write_script(tempdir.path().join("candidate.sh"), "printf 'score=2\\n'\n");
    let mut proposal = SelfUpdatePlanner::for_workspace(tempdir.path())
        .propose_feature(FeatureRequest::new("reject missing swe scores"));
    proposal.verification.baseline_commands = vec![CommandPlan::exec(
        "baseline unit benchmark",
        "sh baseline.sh",
        30_000,
    )];
    proposal.verification.candidate_commands = vec![CommandPlan::exec(
        "candidate unit benchmark",
        "sh candidate.sh",
        30_000,
    )];

    let report = SelfUpdateExecutor::for_workspace(tempdir.path())
        .expect("executor should be created")
        .execute_verification(&proposal, no_swe_smoke_verification())
        .expect("verification should execute");

    assert!(!report.comparison.accepted);
    assert!(report.swe_bench_gate.evaluated);
    assert!(!report.swe_bench_gate.accepted);
    assert_eq!(
        report.swe_bench_gate.reason,
        "baseline and candidate SWE-bench scores were missing"
    );
    assert!(
        report
            .comparison
            .reason
            .contains("SWE-bench scores were missing")
    );
    assert!(!report.rollback_preview.is_empty());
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
        .execute_verification(&proposal, no_swe_smoke_verification())
        .expect("verification should execute");

    assert!(!report.comparison.accepted);
    assert!(report.comparison.reason.contains("candidate"));
    assert!(!report.rollback_preview.is_empty());
    assert_eq!(report.candidate_results[0].exit_code, Some(7));
}

#[test]
fn executor_rejects_non_sandbox_candidate_commands() {
    let tempdir = tempdir().expect("tempdir should be created");
    let executor =
        SelfUpdateExecutor::for_workspace(tempdir.path()).expect("executor should be created");
    let mut command = CommandPlan::exec("unsafe candidate command", "printf ok", 30_000);
    command.sandbox_required = false;

    let error = executor
        .run_command(&command)
        .expect_err("non-sandbox command should be rejected");

    assert!(error.to_string().contains("must require sandbox execution"));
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
        .execute_verification(&proposal, no_swe_smoke_verification())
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
        .execute_verification(&proposal, no_swe_smoke_verification())
        .expect("verification should execute");

    let dummy_git_trace = SelfUpdateGitTrace {
        baseline_ref: "abc123def456".to_owned(),
        final_ref: "abc123def456".to_owned(),
        accepted_commit: None,
        changelog_path: None,
    };
    let changelog = render_execution_changelog(&proposal, &report, &dummy_git_trace);

    assert!(changelog.contains("Execution Report"));
    assert!(changelog.contains("baseline score: cmd=`"));
    assert!(changelog.contains("candidate score: cmd=`"));
    assert!(changelog.contains("success=true"));
    assert!(changelog.contains("sandbox_backend="));
    assert!(changelog.contains("network_disabled=true"));
    assert!(changelog.contains("score=1"));
    assert!(changelog.contains("cmd=`"));
    assert!(changelog.contains("workdir=`"));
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
        .execute_verification(&proposal, no_swe_smoke_verification())
        .expect_err("workspace escape should fail");
    assert!(escape_error.to_string().contains("escapes workspace"));

    proposal.verification.baseline_commands = vec![CommandPlan::exec(
        "shell syntax",
        "sh ok.sh && sh ok.sh",
        30_000,
    )];
    let shell_error = executor
        .execute_verification(&proposal, no_swe_smoke_verification())
        .expect_err("shell syntax should fail");
    assert!(shell_error.to_string().contains("unsupported shell syntax"));
}

#[test]
fn runner_accepts_candidate_writes_changelog_and_records_git_trace() {
    let tempdir = tempdir().expect("tempdir should be created");
    setup_self_update_repo(tempdir.path());

    let report =
        SelfUpdateRunner::for_workspace(tempdir.path())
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
    assert!(changelog.contains("candidate SWE score: cmd=`"));
    assert!(changelog.contains("success=true"));
    assert!(changelog.contains("Candidate Update Results"));
    assert!(changelog.contains("Run Status"));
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
                candidate_commands: vec![super::CandidateUpdateCommand::new(CommandPlan::exec(
                    "apply rejected change",
                    "sh apply_reject.sh",
                    30_000,
                ))],
                verification_override: Some(test_score_pipeline(tempdir.path(), 10.0, 9.0, 9.0)),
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

    let report =
        SelfUpdateRunner::for_workspace(tempdir.path())
            .expect("runner should be created")
            .run(
                SelfUpdateRunSource::FeatureRequest(FeatureRequest::new("record swe score")),
                SelfUpdateRunOptions {
                    candidate_commands: vec![super::CandidateUpdateCommand::new(
                        CommandPlan::exec("apply accepted change", "sh apply_accept.sh", 30_000),
                    )],
                    verification_override: Some(test_score_pipeline(tempdir.path(), 1.0, 2.0, 3.0)),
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
    assert!(report.verification_report.swe_bench_gate.evaluated);
    assert!(report.verification_report.swe_bench_gate.accepted);
    assert_eq!(
        report.verification_report.swe_bench_gate.baseline_score,
        Some(0.5)
    );
    assert_eq!(
        report.verification_report.swe_bench_gate.candidate_score,
        Some(1.0)
    );
    let changelog = fs::read_to_string(tempdir.path().join("docs/swe-score.md"))
        .expect("changelog should be written");
    assert!(changelog.contains("SWE Smoke Result"));
    assert!(changelog.contains("swe smoke"));
    assert!(changelog.contains("score=3"));
    assert!(changelog.contains("SWE-bench Gate"));
    assert!(changelog.contains("Evaluated: true"));
}

#[test]
fn executor_records_external_swe_bench_harness_artifacts_and_gate_scores() {
    let tempdir = tempdir().expect("tempdir should be created");
    setup_self_update_repo(tempdir.path());
    write_script(
        tempdir.path().join("external_swe.sh"),
        "if [ \"$1\" = baseline ]; then printf 'score=4\\n'; else printf 'score=5\\n'; fi\n",
    );

    let mut proposal = SelfUpdatePlanner::for_workspace(tempdir.path())
        .propose_feature(FeatureRequest::new("run external SWE-bench harness"));
    proposal.verification = VerificationPipeline {
        baseline_commands: Vec::new(),
        candidate_commands: Vec::new(),
        swe_smoke_command: CommandPlan::exec(
            "candidate SWE smoke benchmark",
            "sh swe_pass.sh",
            30_000,
        ),
        external_swe_bench: Some(
            ExternalSweBenchHarnessPlan::new(
                "local swe bench",
                CommandPlan::exec(
                    "external SWE-bench baseline",
                    "sh external_swe.sh baseline",
                    30_000,
                ),
                CommandPlan::exec(
                    "external SWE-bench candidate",
                    "sh external_swe.sh candidate",
                    30_000,
                ),
            )
            .with_official_report_paths(
                "baseline-official.json".into(),
                "candidate-official.json".into(),
            ),
        ),
        acceptance_rule: "external harness candidate score must not regress".to_owned(),
    };

    let report = SelfUpdateExecutor::for_workspace(tempdir.path())
        .expect("executor should be created")
        .execute_verification(
            &proposal,
            SelfUpdateExecutionOptions {
                run_swe_smoke: false,
                ..SelfUpdateExecutionOptions::default()
            },
        )
        .expect("verification should run");

    assert_eq!(report.external_swe_bench_results.len(), 2);
    assert!(
        report
            .external_swe_bench_results
            .iter()
            .all(|run| tempdir.path().join(&run.artifact_path).exists())
    );
    assert_eq!(
        report
            .scorecard
            .baseline_scores
            .iter()
            .find(|score| score.name == "swe")
            .map(|score| score.score),
        Some(0.5)
    );
    assert_eq!(
        report
            .scorecard
            .candidate_scores
            .iter()
            .find(|score| score.name == "swe")
            .map(|score| score.score),
        Some(1.0)
    );
    assert!(report.swe_bench_gate.evaluated);
    assert!(report.swe_bench_gate.accepted);
    assert_eq!(report.swe_bench_gate.baseline_score, Some(0.5));
    assert_eq!(report.swe_bench_gate.candidate_score, Some(1.0));

    let dummy_git_trace = SelfUpdateGitTrace {
        baseline_ref: "abc123def456".to_owned(),
        final_ref: "abc123def456".to_owned(),
        accepted_commit: None,
        changelog_path: None,
    };
    let changelog = render_execution_changelog(&proposal, &report, &dummy_git_trace);
    assert!(changelog.contains("External SWE-bench Artifacts"));
    assert!(changelog.contains("local swe bench"));
    assert!(changelog.contains("score=Some(0.5)"));
    assert!(changelog.contains("score=Some(1.0)"));
    assert!(
        report
            .external_swe_bench_results
            .iter()
            .all(|run| changelog.contains(&run.artifact_path))
    );
}

#[test]
fn executor_does_not_trust_external_swe_bench_stdout_without_official_report() {
    let tempdir = tempdir().expect("tempdir should be created");
    setup_self_update_repo(tempdir.path());
    write_script(
        tempdir.path().join("external_swe.sh"),
        "if [ \"$1\" = baseline ]; then printf 'score=4\\n'; else printf 'score=5\\n'; fi\n",
    );

    let mut proposal = SelfUpdatePlanner::for_workspace(tempdir.path())
        .propose_feature(FeatureRequest::new("reject ad hoc SWE-bench score"));
    proposal.verification = VerificationPipeline {
        baseline_commands: Vec::new(),
        candidate_commands: Vec::new(),
        swe_smoke_command: CommandPlan::exec(
            "candidate SWE smoke benchmark",
            "sh swe_pass.sh",
            30_000,
        ),
        external_swe_bench: Some(ExternalSweBenchHarnessPlan::new(
            "ad hoc swe bench",
            CommandPlan::exec(
                "ad hoc SWE-bench baseline",
                "sh external_swe.sh baseline",
                30_000,
            ),
            CommandPlan::exec(
                "ad hoc SWE-bench candidate",
                "sh external_swe.sh candidate",
                30_000,
            ),
        )),
        acceptance_rule: "ad hoc scores must not satisfy official SWE-bench gate".to_owned(),
    };

    let report = SelfUpdateExecutor::for_workspace(tempdir.path())
        .expect("executor should be created")
        .execute_verification(
            &proposal,
            SelfUpdateExecutionOptions {
                run_swe_smoke: false,
                ..SelfUpdateExecutionOptions::default()
            },
        )
        .expect("stdout-only external SWE-bench score should still be recorded");

    assert_eq!(report.external_swe_bench_results[0].score, Some(4.0));
    assert!(
        report.external_swe_bench_results[0]
            .official_report_path
            .is_none()
    );
    assert!(!report.swe_bench_gate.accepted);
    assert_eq!(
        report.swe_bench_gate.reason,
        "baseline and candidate SWE-bench scores were missing"
    );
}

#[test]
fn executor_uses_official_swe_bench_reports_over_stdout_scores() {
    let tempdir = tempdir().expect("tempdir should be created");
    setup_self_update_repo(tempdir.path());
    write_script(
        tempdir.path().join("external_swe.sh"),
        "if [ \"$1\" = baseline ]; then printf 'score=99\\n'; else printf 'score=0\\n'; fi\n",
    );
    write_official_swe_bench_report(tempdir.path().join("baseline-official.json"), 4, 4, 2);
    write_official_swe_bench_report(tempdir.path().join("candidate-official.json"), 4, 4, 3);

    let mut proposal = SelfUpdatePlanner::for_workspace(tempdir.path())
        .propose_feature(FeatureRequest::new("run official SWE-bench report gate"));
    proposal.verification = VerificationPipeline {
        baseline_commands: Vec::new(),
        candidate_commands: Vec::new(),
        swe_smoke_command: CommandPlan::exec(
            "candidate SWE smoke benchmark",
            "sh swe_pass.sh",
            30_000,
        ),
        external_swe_bench: Some(
            ExternalSweBenchHarnessPlan::new(
                "official swe bench",
                CommandPlan::exec(
                    "official SWE-bench baseline",
                    "sh external_swe.sh baseline",
                    30_000,
                ),
                CommandPlan::exec(
                    "official SWE-bench candidate",
                    "sh external_swe.sh candidate",
                    30_000,
                ),
            )
            .with_official_report_paths(
                "baseline-official.json".into(),
                "candidate-official.json".into(),
            ),
        ),
        acceptance_rule: "official SWE-bench report score must not regress".to_owned(),
    };

    let report = SelfUpdateExecutor::for_workspace(tempdir.path())
        .expect("executor should be created")
        .execute_verification(
            &proposal,
            SelfUpdateExecutionOptions {
                run_swe_smoke: false,
                ..SelfUpdateExecutionOptions::default()
            },
        )
        .expect("verification should run");

    assert_eq!(report.swe_bench_gate.baseline_score, Some(0.5));
    assert_eq!(report.swe_bench_gate.candidate_score, Some(0.75));
    assert!(report.swe_bench_gate.accepted);
    assert_eq!(
        report.external_swe_bench_results[0].official_report_path,
        Some("baseline-official.json".to_owned())
    );
    assert_eq!(
        report.external_swe_bench_results[0].result.score,
        Some(99.0)
    );
    assert_eq!(report.external_swe_bench_results[0].score, Some(0.5));
    assert_eq!(report.external_swe_bench_results[1].result.score, Some(0.0));
    assert_eq!(report.external_swe_bench_results[1].score, Some(0.75));

    let artifact = fs::read_to_string(
        tempdir
            .path()
            .join(&report.external_swe_bench_results[0].artifact_path),
    )
    .expect("external SWE-bench artifact should be readable");
    let artifact: serde_json::Value =
        serde_json::from_str(&artifact).expect("artifact should be JSON");
    assert_eq!(artifact["score"], 0.5);
    assert_eq!(artifact["raw_output_score"], 99.0);
    assert_eq!(artifact["official_report_path"], "baseline-official.json");
}

#[test]
fn self_update_execution_defaults_include_swe_smoke() {
    assert!(SelfUpdateExecutionOptions::default().run_swe_smoke);
    assert!(SelfUpdateRunOptions::default().verification.run_swe_smoke);
}

#[test]
fn runner_skips_swe_smoke_but_keeps_scorecard_gate_when_disabled() {
    let tempdir = tempdir().expect("tempdir should be created");
    setup_self_update_repo(tempdir.path());

    let report =
        SelfUpdateRunner::for_workspace(tempdir.path())
            .expect("runner should be created")
            .run(
                SelfUpdateRunSource::FeatureRequest(FeatureRequest::new("skip swe smoke")),
                SelfUpdateRunOptions {
                    candidate_commands: vec![super::CandidateUpdateCommand::new(
                        CommandPlan::exec("apply accepted change", "sh apply_accept.sh", 30_000),
                    )],
                    verification_override: Some(test_score_pipeline(tempdir.path(), 1.0, 2.0, 3.0)),
                    verification: SelfUpdateExecutionOptions {
                        run_swe_smoke: false,
                        ..SelfUpdateExecutionOptions::default()
                    },
                    changelog_path: "docs/no-swe-score.md".into(),
                    ..SelfUpdateRunOptions::default()
                },
            )
            .expect("accepted self-update should run");

    assert_eq!(report.status, SelfUpdateRunStatus::Accepted);
    assert!(report.verification_report.swe_smoke_result.is_none());
    assert!(
        report
            .verification_report
            .scorecard
            .candidate_swe_smoke_score
            .is_none()
    );
    assert!(report.verification_report.swe_bench_gate.evaluated);
    assert!(report.verification_report.swe_bench_gate.accepted);
    assert_eq!(
        report.verification_report.swe_bench_gate.baseline_score,
        Some(0.5)
    );
    assert_eq!(
        report.verification_report.swe_bench_gate.candidate_score,
        Some(1.0)
    );
    assert_eq!(
        report.verification_report.swe_bench_gate.reason,
        "candidate SWE-bench score 1 is not below baseline 0.5"
    );
}

#[test]
fn runner_rejects_swe_smoke_regression_even_when_other_verification_passes() {
    let tempdir = tempdir().expect("tempdir should be created");
    setup_self_update_repo(tempdir.path());

    let report = SelfUpdateRunner::for_workspace(tempdir.path())
        .expect("runner should be created")
        .run(
            SelfUpdateRunSource::FeatureRequest(FeatureRequest::new("reject SWE smoke regression")),
            SelfUpdateRunOptions {
                candidate_commands: vec![super::CandidateUpdateCommand::new(CommandPlan::exec(
                    "apply accepted change",
                    "sh apply_accept.sh",
                    30_000,
                ))],
                verification_override: Some(test_workspace_swe_pipeline(tempdir.path())),
                verification: SelfUpdateExecutionOptions {
                    run_swe_smoke: true,
                    ..SelfUpdateExecutionOptions::default()
                },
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
    assert!(report.verification_report.swe_bench_gate.evaluated);
    assert!(report.verification_report.swe_bench_gate.accepted);
    assert_eq!(
        report.verification_report.swe_bench_gate.baseline_score,
        Some(0.5)
    );
    assert_eq!(
        report.verification_report.swe_bench_gate.candidate_score,
        Some(1.0)
    );
    assert_eq!(report.git_trace.final_ref, report.git_trace.baseline_ref);
    let changelog = fs::read_to_string(tempdir.path().join("docs/swe-regression.md"))
        .expect("rejected changelog should be written");
    assert!(changelog.contains("SWE smoke score 9"));
    assert!(changelog.contains("Accepted: false"));
    assert!(changelog.contains("SWE-bench Gate"));
}

#[test]
fn runner_rejects_candidate_and_rolls_back_to_baseline_when_enabled() {
    let tempdir = tempdir().expect("tempdir should be created");
    setup_self_update_repo(tempdir.path());

    let report =
        SelfUpdateRunner::for_workspace(tempdir.path())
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

    let report =
        SelfUpdateRunner::for_workspace(tempdir.path())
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
fn runner_rejects_empty_candidate_update_even_when_verification_passes() {
    let tempdir = tempdir().expect("tempdir should be created");
    setup_self_update_repo(tempdir.path());

    let report = SelfUpdateRunner::for_workspace(tempdir.path())
        .expect("runner should be created")
        .run(
            SelfUpdateRunSource::FeatureRequest(FeatureRequest::new("reject empty update")),
            SelfUpdateRunOptions {
                candidate_commands: Vec::new(),
                verification_override: Some(test_pipeline(true)),
                rollback_policy: SelfUpdateRollbackPolicy::Execute,
                changelog_path: "docs/empty-candidate.md".into(),
                ..SelfUpdateRunOptions::default()
            },
        )
        .expect("empty self-update should produce a rejected report");

    assert_eq!(report.status, SelfUpdateRunStatus::RejectedRolledBack);
    assert!(
        report
            .verification_report
            .comparison
            .reason
            .contains("did not run any implementation step")
    );
    assert_eq!(report.git_trace.final_ref, report.git_trace.baseline_ref);
}

#[test]
fn runner_rejects_successful_candidate_that_does_not_change_workspace() {
    let tempdir = tempdir().expect("tempdir should be created");
    setup_self_update_repo(tempdir.path());
    write_script(
        tempdir.path().join("apply_noop.sh"),
        "printf 'candidate completed without edits\\n'\n",
    );
    run_git(tempdir.path(), &["add", "apply_noop.sh"]);
    run_git(tempdir.path(), &["commit", "-m", "add noop candidate"]);

    let report =
        SelfUpdateRunner::for_workspace(tempdir.path())
            .expect("runner should be created")
            .run(
                SelfUpdateRunSource::FeatureRequest(FeatureRequest::new("reject noop update")),
                SelfUpdateRunOptions {
                    candidate_commands: vec![super::CandidateUpdateCommand::new(
                        CommandPlan::exec("apply noop change", "sh apply_noop.sh", 30_000),
                    )],
                    verification_override: Some(test_pipeline(true)),
                    rollback_policy: SelfUpdateRollbackPolicy::Execute,
                    changelog_path: "docs/noop-candidate.md".into(),
                    ..SelfUpdateRunOptions::default()
                },
            )
            .expect("noop self-update should produce a rejected report");

    assert_eq!(report.status, SelfUpdateRunStatus::RejectedRolledBack);
    assert!(
        report
            .verification_report
            .comparison
            .reason
            .contains("produced no workspace changes")
    );
    assert_eq!(report.git_trace.final_ref, report.git_trace.baseline_ref);
}

#[test]
fn runner_commit_path_is_opt_in_and_supports_multi_word_messages() {
    let tempdir = tempdir().expect("tempdir should be created");
    setup_self_update_repo(tempdir.path());
    let message = "feat self update accepted change";

    let report =
        SelfUpdateRunner::for_workspace(tempdir.path())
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
    let changelog = fs::read_to_string(tempdir.path().join("docs/committed.md"))
        .expect("committed changelog should be written");
    assert!(changelog.contains("Commit Results"));
    assert!(changelog.contains("commit accepted update"));
    assert!(git_status(tempdir.path()).trim().is_empty());
}

#[test]
fn runner_executed_rollback_uses_captured_baseline_ref_not_placeholder() {
    let tempdir = tempdir().expect("tempdir should be created");
    setup_self_update_repo(tempdir.path());

    let report =
        SelfUpdateRunner::for_workspace(tempdir.path())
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
    fs::write(tempdir.path().join("app.txt"), "dirty\n").expect("tracked file should be dirtied");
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

    let report =
        scheduler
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

#[test]
fn idle_scheduler_retries_rejected_candidates_until_attempt_limit() {
    let tempdir = tempdir().expect("tempdir should be created");
    setup_self_update_repo(tempdir.path());
    let attempt_state = tempdir.path().join(".git/sapience-idle-attempt-count");
    write_script(
        tempdir.path().join("apply_idle_retry.sh"),
        &format!(
            "state='{}'\n\
                 attempt=$(cat \"$state\" 2>/dev/null || printf 0)\n\
                 attempt=$((attempt + 1))\n\
                 printf '%s\\n' \"$attempt\" > \"$state\"\n\
                 if [ \"$attempt\" -lt 2 ]; then\n\
                   printf 'after idle rejected\\n' > app.txt\n\
                   exit 7\n\
                 else\n\
                   printf 'after idle accepted\\n' > app.txt\n\
                 fi\n",
            attempt_state.display()
        ),
    );
    run_git(tempdir.path(), &["add", "apply_idle_retry.sh"]);
    run_git(
        tempdir.path(),
        &["commit", "-m", "add idle retry candidate script"],
    );
    let scheduler =
        IdleSelfUpdateScheduler::for_workspace(tempdir.path(), IdleSelfUpdatePolicy::default())
            .expect("scheduler should be created");

    let report = scheduler
        .tick(idle_history_tick(
            "tool failed while running sandbox command",
            IdleSelfUpdateMode::Run(Box::new(SelfUpdateRunOptions {
                candidate_commands: vec![super::CandidateUpdateCommand::new(CommandPlan::exec(
                    "apply idle retrying candidate",
                    "sh apply_idle_retry.sh",
                    30_000,
                ))],
                verification_override: Some(test_pipeline(true)),
                rollback_policy: SelfUpdateRollbackPolicy::Execute,
                max_candidate_attempts: 2,
                changelog_path: "docs/idle-retry.md".into(),
                ..SelfUpdateRunOptions::default()
            })),
        ))
        .expect("idle tick should retry and accept");

    assert_eq!(report.status, IdleSelfUpdateTickStatus::Ran);
    assert!(report.summary.contains("attempt 2/2"));
    let run_report = report.run_report.expect("run report should be present");
    assert_eq!(run_report.status, SelfUpdateRunStatus::Accepted);
    assert_eq!(
        fs::read_to_string(tempdir.path().join("app.txt"))
            .expect("second idle candidate should update tracked file"),
        "after idle accepted\n"
    );
    assert_eq!(
        fs::read_to_string(attempt_state).expect("idle attempt counter should survive rollback"),
        "2\n"
    );
}

#[tokio::test]
async fn runner_async_candidate_hook_runs_between_baseline_and_candidate_verification() {
    let tempdir = tempdir().expect("tempdir should be created");
    setup_self_update_repo(tempdir.path());
    let runner = SelfUpdateRunner::for_workspace(tempdir.path()).expect("runner should be created");
    let proposal = SelfUpdatePlanner::for_workspace(tempdir.path())
        .propose_feature(FeatureRequest::new("apply async candidate update"));
    let workspace = tempdir.path().to_path_buf();

    let report = runner
        .run_proposal_with_async_candidate_hook(
            proposal,
            SelfUpdateRunOptions {
                verification_override: Some(test_pipeline(true)),
                changelog_path: "docs/async-hook.md".into(),
                ..SelfUpdateRunOptions::default()
            },
            || async move {
                fs::write(workspace.join("app.txt"), "after async hook\n")
                    .expect("candidate hook should update tracked file");
                Ok(vec![CommandExecutionResult {
                    label: "model self_modify candidate turn".to_owned(),
                    cmd: "runtime turn".to_owned(),
                    workdir: ".".to_owned(),
                    success: true,
                    exit_code: Some(0),
                    timed_out: false,
                    sandbox: SandboxExecutionMetadata::new("runtime-hook", true, true),
                    stdout: "candidate turn completed".to_owned(),
                    stderr: String::new(),
                    score: None,
                    duration_ms: 0,
                }])
            },
        )
        .await
        .expect("async candidate hook should run");

    assert_eq!(report.status, SelfUpdateRunStatus::Accepted);
    assert_eq!(report.candidate_update_results.len(), 1);
    assert_eq!(
        fs::read_to_string(tempdir.path().join("app.txt"))
            .expect("candidate hook should update file"),
        "after async hook\n"
    );
    assert!(tempdir.path().join("docs/async-hook.md").exists());
}

#[tokio::test]
async fn runner_async_candidate_hook_attempts_write_ledger_and_retry() {
    let tempdir = tempdir().expect("tempdir should be created");
    setup_self_update_repo(tempdir.path());
    let attempt_state = tempdir.path().join(".git/sapience-async-attempt-count");
    let runner = SelfUpdateRunner::for_workspace(tempdir.path()).expect("runner should be created");
    let proposal = SelfUpdatePlanner::for_workspace(tempdir.path())
        .propose_feature(FeatureRequest::new("apply async retry candidate update"));
    let workspace = tempdir.path().to_path_buf();

    let report = runner
        .run_proposal_with_async_candidate_hook_attempts(
            proposal,
            super::SelfUpdateOrchestratorOptions {
                run_swe_smoke: false,
                rollback_on_reject: true,
                changelog_path: "docs/async-attempts.md".into(),
                attempt_ledger_path: "docs/async-attempts.jsonl".into(),
                max_candidate_attempts: 2,
                verification_override: Some(test_pipeline(true)),
                ..super::SelfUpdateOrchestratorOptions::default()
            },
            |attempt| {
                let workspace = workspace.clone();
                let attempt_state = attempt_state.clone();
                async move {
                    fs::write(&attempt_state, format!("{attempt}\n"))
                        .expect("attempt state should be written");
                    if attempt < 2 {
                        fs::write(workspace.join("app.txt"), "after rejected async hook\n")
                            .expect("candidate hook should update tracked file");
                        return Ok(vec![candidate_turn_result(
                            "model self_modify candidate turn",
                            false,
                        )]);
                    }
                    fs::write(workspace.join("app.txt"), "after accepted async hook\n")
                        .expect("candidate hook should update tracked file");
                    Ok(vec![candidate_turn_result(
                        "model self_modify candidate turn",
                        true,
                    )])
                }
            },
        )
        .await
        .expect("async candidate attempts should run");

    assert_eq!(report.status, SelfUpdateOrchestratorStatus::Accepted);
    assert_eq!(report.attempt_count, 2);
    assert_eq!(report.attempts.len(), 2);
    assert_eq!(
        report.attempts[0].status,
        SelfUpdateRunStatus::RejectedRolledBack
    );
    assert_eq!(report.attempts[1].status, SelfUpdateRunStatus::Accepted);
    assert_eq!(
        fs::read_to_string(tempdir.path().join("app.txt"))
            .expect("second candidate should update tracked file"),
        "after accepted async hook\n"
    );
    assert_eq!(
        fs::read_to_string(attempt_state).expect("attempt counter should survive rollback"),
        "2\n"
    );
    let ledger = read_jsonl_values(tempdir.path().join("docs/async-attempts.jsonl"));
    assert_eq!(ledger.len(), 2);
    assert_eq!(ledger[0]["attempt"], 1);
    assert_eq!(ledger[0]["status"], "RejectedRolledBack");
    assert_eq!(ledger[1]["attempt"], 2);
    assert_eq!(ledger[1]["status"], "Accepted");
}

fn write_script(path: impl AsRef<std::path::Path>, content: &str) {
    fs::write(path, content).expect("script should be written");
}

fn write_official_swe_bench_report(
    path: impl AsRef<std::path::Path>,
    submitted_instances: usize,
    completed_instances: usize,
    resolved_instances: usize,
) {
    let report = serde_json::json!({
        "total_instances": submitted_instances,
        "submitted_instances": submitted_instances,
        "completed_instances": completed_instances,
        "resolved_instances": resolved_instances,
        "unresolved_instances": submitted_instances.saturating_sub(resolved_instances),
        "empty_patch_instances": 0,
        "error_instances": submitted_instances.saturating_sub(completed_instances),
        "schema_version": 2,
    });
    let text = serde_json::to_string_pretty(&report).expect("report should encode");
    fs::write(path, text).expect("official SWE-bench report should be written");
}

fn read_jsonl_values(path: impl AsRef<std::path::Path>) -> Vec<serde_json::Value> {
    fs::read_to_string(path)
        .expect("jsonl file should be readable")
        .lines()
        .map(|line| serde_json::from_str(line).expect("jsonl line should parse"))
        .collect()
}

fn candidate_turn_result(label: &str, success: bool) -> CommandExecutionResult {
    CommandExecutionResult {
        label: label.to_owned(),
        cmd: "runtime turn".to_owned(),
        workdir: ".".to_owned(),
        success,
        exit_code: Some(i32::from(!success)),
        timed_out: false,
        sandbox: SandboxExecutionMetadata::new("runtime-hook", true, true),
        stdout: if success {
            "candidate turn completed".to_owned()
        } else {
            "candidate turn failed".to_owned()
        },
        stderr: String::new(),
        score: None,
        duration_ms: 0,
    }
}

fn with_mocked_verification_tools<T>(workspace: &Path, run: impl FnOnce() -> T) -> T {
    let tool_dir = workspace.join("mock-tools");
    fs::create_dir_all(&tool_dir).expect("mock tool dir should be created");
    write_script(tool_dir.join("cargo"), "#!/bin/sh\nexit 0\n");
    write_script(tool_dir.join("just"), "#!/bin/sh\nprintf 'score=2\\n'\n");
    make_executable(&tool_dir.join("cargo"));
    make_executable(&tool_dir.join("just"));

    run()
}

fn assert_report_preserves_analysis_proposal(report: &super::SelfUpdateOrchestratorReport) {
    let analyzed = report
        .analysis
        .proposal
        .as_ref()
        .expect("analysis proposal should exist");
    let run = report.run_report.as_ref().expect("run report should exist");

    assert_eq!(run.proposal.id, analyzed.id);
    assert_eq!(run.proposal.title, analyzed.title);
    assert_eq!(run.proposal.rationale, analyzed.rationale);
    assert_eq!(run.proposal.target_modules, analyzed.target_modules);
    assert_eq!(report.attempt_count, 1);
    assert_eq!(report.max_candidate_attempts, 1);
    assert_eq!(report.attempts.len(), 1);
    assert_eq!(
        run.verification_report.proposal_id, analyzed.id,
        "verification report should track the analyzed proposal identity"
    );
}

#[cfg(unix)]
fn make_executable(path: &Path) {
    use std::os::unix::fs::PermissionsExt;

    let mut permissions = fs::metadata(path)
        .expect("mock tool should exist")
        .permissions();
    permissions.set_mode(0o755);
    fs::set_permissions(path, permissions).expect("mock tool should be executable");
}

#[cfg(not(unix))]
fn make_executable(_path: &Path) {}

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
        path.join("external_swe.sh"),
        "if [ \"$1\" = baseline ]; then printf 'score=1\\n'; else printf 'score=2\\n'; fi\n",
    );
    write_official_swe_bench_report(path.join("baseline-official.json"), 2, 2, 1);
    write_official_swe_bench_report(path.join("candidate-official.json"), 2, 2, 2);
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
            "baseline SWE score",
            "sh baseline.sh",
            30_000,
        )],
        candidate_commands: vec![CommandPlan::exec(
            "candidate SWE score",
            format!("sh {candidate_script}"),
            30_000,
        )],
        swe_smoke_command: CommandPlan::exec(
            "candidate SWE smoke benchmark",
            "sh swe_pass.sh",
            30_000,
        ),
        external_swe_bench: Some(local_external_swe_bench_plan()),
        acceptance_rule: "test pipeline".to_owned(),
    }
}

fn no_swe_smoke_verification() -> SelfUpdateExecutionOptions {
    SelfUpdateExecutionOptions {
        run_swe_smoke: false,
        ..SelfUpdateExecutionOptions::default()
    }
}

fn local_external_swe_bench_plan() -> ExternalSweBenchHarnessPlan {
    ExternalSweBenchHarnessPlan::new(
        "local swe bench",
        CommandPlan::exec(
            "external SWE-bench baseline",
            "sh external_swe.sh baseline",
            30_000,
        ),
        CommandPlan::exec(
            "external SWE-bench candidate",
            "sh external_swe.sh candidate",
            30_000,
        ),
    )
    .with_official_report_paths(
        "baseline-official.json".into(),
        "candidate-official.json".into(),
    )
}

fn assert_external_swe_bench_ledger_artifacts(entry: &serde_json::Value) {
    assert_eq!(
        entry["external_swe_bench_artifacts"][0]["harness"],
        "local swe bench"
    );
    assert_eq!(entry["external_swe_bench_artifacts"][0]["success"], true);
    assert_eq!(entry["external_swe_bench_artifacts"][0]["score"], 0.5);
    assert!(
        entry["external_swe_bench_artifacts"][0]["artifact_path"]
            .as_str()
            .expect("artifact path should be a string")
            .contains("local-swe-bench-baseline.json")
    );
    assert_eq!(entry["external_swe_bench_artifacts"][1]["score"], 1.0);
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
        external_swe_bench: Some(local_external_swe_bench_plan()),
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
        external_swe_bench: Some(local_external_swe_bench_plan()),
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
