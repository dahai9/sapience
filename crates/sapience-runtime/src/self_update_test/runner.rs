use std::fs;

use tempfile::tempdir;

use super::super::{
    CommandExecutionResult, CommandPlan, FeatureRequest, SandboxExecutionMetadata,
    SelfUpdateCommitPolicy, SelfUpdateExecutionOptions, SelfUpdateOrchestratorOptions,
    SelfUpdateOrchestratorStatus, SelfUpdatePlanner, SelfUpdateRollbackPolicy,
    SelfUpdateRunOptions, SelfUpdateRunSource, SelfUpdateRunStatus, SelfUpdateRunner,
};
use super::common::{
    candidate_turn_result, git_output, git_status, read_jsonl_values, run_git,
    setup_self_update_repo, test_pipeline, test_score_pipeline, test_workspace_swe_pipeline,
    write_script,
};

#[test]
fn self_update_execution_defaults_include_swe_smoke() {
    assert!(SelfUpdateExecutionOptions::default().run_swe_smoke);
    assert!(SelfUpdateRunOptions::default().verification.run_swe_smoke);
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
                candidate_commands: vec![super::super::CandidateUpdateCommand::new(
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
                candidate_commands: vec![super::super::CandidateUpdateCommand::new(
                    CommandPlan::exec("apply rejected change", "sh apply_reject.sh", 30_000),
                )],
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

    let report = SelfUpdateRunner::for_workspace(tempdir.path())
        .expect("runner should be created")
        .run(
            SelfUpdateRunSource::FeatureRequest(FeatureRequest::new("record swe score")),
            SelfUpdateRunOptions {
                candidate_commands: vec![super::super::CandidateUpdateCommand::new(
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
fn runner_skips_swe_smoke_but_keeps_scorecard_gate_when_disabled() {
    let tempdir = tempdir().expect("tempdir should be created");
    setup_self_update_repo(tempdir.path());

    let report = SelfUpdateRunner::for_workspace(tempdir.path())
        .expect("runner should be created")
        .run(
            SelfUpdateRunSource::FeatureRequest(FeatureRequest::new("skip swe smoke")),
            SelfUpdateRunOptions {
                candidate_commands: vec![super::super::CandidateUpdateCommand::new(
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
                candidate_commands: vec![super::super::CandidateUpdateCommand::new(
                    CommandPlan::exec("apply accepted change", "sh apply_accept.sh", 30_000),
                )],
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

    let report = SelfUpdateRunner::for_workspace(tempdir.path())
        .expect("runner should be created")
        .run(
            SelfUpdateRunSource::FeatureRequest(FeatureRequest::new("reject bad update")),
            SelfUpdateRunOptions {
                candidate_commands: vec![super::super::CandidateUpdateCommand::new(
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
                candidate_commands: vec![super::super::CandidateUpdateCommand::new(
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
            .expect("source workspace should remain unchanged"),
        "before\n"
    );
    assert!(!tempdir.path().join("generated.txt").exists());
    let status = git_status(tempdir.path());
    assert!(!status.contains("M app.txt"));
    assert!(!status.contains("generated.txt"));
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

    let report = SelfUpdateRunner::for_workspace(tempdir.path())
        .expect("runner should be created")
        .run(
            SelfUpdateRunSource::FeatureRequest(FeatureRequest::new("reject noop update")),
            SelfUpdateRunOptions {
                candidate_commands: vec![super::super::CandidateUpdateCommand::new(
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

    let report = SelfUpdateRunner::for_workspace(tempdir.path())
        .expect("runner should be created")
        .run(
            SelfUpdateRunSource::FeatureRequest(FeatureRequest::new("commit accepted update")),
            SelfUpdateRunOptions {
                candidate_commands: vec![super::super::CandidateUpdateCommand::new(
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

    let report = SelfUpdateRunner::for_workspace(tempdir.path())
        .expect("runner should be created")
        .run(
            SelfUpdateRunSource::FeatureRequest(FeatureRequest::new("rollback precisely")),
            SelfUpdateRunOptions {
                candidate_commands: vec![super::super::CandidateUpdateCommand::new(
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

#[tokio::test]
async fn runner_async_candidate_hook_runs_between_baseline_and_candidate_verification() {
    let tempdir = tempdir().expect("tempdir should be created");
    setup_self_update_repo(tempdir.path());
    let runner = SelfUpdateRunner::for_workspace(tempdir.path()).expect("runner should be created");
    let proposal = SelfUpdatePlanner::for_workspace(tempdir.path())
        .propose_feature(FeatureRequest::new("apply async candidate update"));
    let report = runner
        .run_proposal_with_async_candidate_hook(
            proposal,
            SelfUpdateRunOptions {
                verification_override: Some(test_pipeline(true)),
                changelog_path: "docs/async-hook.md".into(),
                ..SelfUpdateRunOptions::default()
            },
            |attempt_workspace| async move {
                fs::write(attempt_workspace.join("app.txt"), "after async hook\n")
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
    fs::create_dir_all(tempdir.path().join("docs")).expect("docs dir should be created");
    fs::write(
        tempdir.path().join("docs/async-attempts.md"),
        "tracked changelog seed\n",
    )
    .expect("tracked changelog should be written");
    run_git(tempdir.path(), &["add", "docs/async-attempts.md"]);
    run_git(
        tempdir.path(),
        &["commit", "-m", "track async attempts changelog"],
    );
    let attempt_state = tempdir.path().join(".git/sapience-async-attempt-count");
    let runner = SelfUpdateRunner::for_workspace(tempdir.path()).expect("runner should be created");
    let proposal = SelfUpdatePlanner::for_workspace(tempdir.path())
        .propose_feature(FeatureRequest::new("apply async retry candidate update"));

    let report = runner
        .run_proposal_with_async_candidate_hook_attempts(
            proposal,
            SelfUpdateOrchestratorOptions {
                run_swe_smoke: false,
                rollback_on_reject: true,
                changelog_path: "docs/async-attempts.md".into(),
                attempt_ledger_path: "docs/async-attempts.jsonl".into(),
                max_candidate_attempts: 2,
                verification_override: Some(test_pipeline(true)),
                ..SelfUpdateOrchestratorOptions::default()
            },
            |attempt_workspace, attempt| {
                let attempt_state = attempt_state.clone();
                async move {
                    fs::write(&attempt_state, format!("{attempt}\n"))
                        .expect("attempt state should be written");
                    if attempt < 2 {
                        fs::write(
                            attempt_workspace.join("app.txt"),
                            "after rejected async hook\n",
                        )
                        .expect("candidate hook should update tracked file");
                        return Ok(vec![candidate_turn_result(
                            "model self_modify candidate turn",
                            false,
                        )]);
                    }
                    fs::write(
                        attempt_workspace.join("app.txt"),
                        "after accepted async hook\n",
                    )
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
