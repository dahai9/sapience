use std::fs;

use tempfile::tempdir;

use super::super::{
    CommandPlan, FeatureRequest, SelfUpdateOrchestrator, SelfUpdateOrchestratorOptions,
    SelfUpdateOrchestratorStatus, SelfUpdateRunStatus,
};
use super::common::{
    assert_external_swe_bench_ledger_artifacts, assert_report_preserves_analysis_proposal,
    git_output, git_status, local_external_swe_bench_plan, read_jsonl_values,
    setup_self_update_repo, test_pipeline, test_score_pipeline, with_mocked_verification_tools,
    write_script,
};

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
                    candidate_commands: vec![super::super::CandidateUpdateCommand::new(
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
                    candidate_commands: vec![super::super::CandidateUpdateCommand::new(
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
                    candidate_commands: vec![super::super::CandidateUpdateCommand::new(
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
    super::common::run_git(tempdir.path(), &["add", "apply_retry.sh"]);
    super::common::run_git(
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
                    candidate_commands: vec![super::super::CandidateUpdateCommand::new(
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
            .expect("orchestrator should retry in isolated attempt workspaces")
    });

    let run = report.run_report.expect("run report should be present");
    assert_eq!(report.status, SelfUpdateOrchestratorStatus::Rejected);
    assert_eq!(report.attempt_count, 2);
    assert_eq!(report.max_candidate_attempts, 2);
    assert_eq!(report.attempts.len(), 2);
    assert_eq!(
        report.attempts[0].status,
        SelfUpdateRunStatus::RejectedRolledBack
    );
    assert_eq!(
        report.attempts[1].status,
        SelfUpdateRunStatus::RejectedRolledBack
    );
    assert!(!report.attempts[0].candidate_update_success);
    assert!(!report.attempts[1].candidate_update_success);
    assert_eq!(run.status, SelfUpdateRunStatus::RejectedRolledBack);
    assert!(report.summary.contains("attempt: 2/2"));
    assert_eq!(
        fs::read_to_string(tempdir.path().join("app.txt"))
            .expect("source workspace should remain unchanged"),
        "before\n"
    );
    assert!(!attempt_state.exists());
    let ledger_path = tempdir.path().join("docs/orchestrator-retry.jsonl");
    let parsed_ledger =
        super::super::read_attempt_ledger(&ledger_path).expect("typed attempt ledger should parse");
    assert_eq!(parsed_ledger.len(), 2);
    assert_eq!(
        parsed_ledger[0].status,
        SelfUpdateRunStatus::RejectedRolledBack
    );
    assert_eq!(
        parsed_ledger[1].status,
        SelfUpdateRunStatus::RejectedRolledBack
    );
    let ledger = read_jsonl_values(ledger_path);
    assert_eq!(ledger.len(), 2);
    assert_eq!(ledger[0]["attempt"], 1);
    assert_eq!(ledger[0]["status"], "RejectedRolledBack");
    assert_eq!(ledger[0]["swe_bench_gate"]["evaluated"], true);
    assert_eq!(ledger[0]["swe_bench_gate"]["accepted"], true);
    assert_eq!(ledger[0]["swe_bench_gate"]["baseline_score"], 0.5);
    assert_eq!(ledger[0]["swe_bench_gate"]["candidate_score"], 1.0);
    assert_eq!(ledger[1]["attempt"], 2);
    assert_eq!(ledger[1]["status"], "RejectedRolledBack");
    assert_eq!(ledger[1]["swe_bench_gate"]["evaluated"], true);
    assert_eq!(ledger[1]["swe_bench_gate"]["accepted"], true);
    assert_eq!(ledger[1]["swe_bench_gate"]["baseline_score"], 0.5);
    assert_eq!(ledger[1]["swe_bench_gate"]["candidate_score"], 1.0);
}
