use std::fs;

use tempfile::tempdir;

use super::super::{
    CommandPlan, ExternalSweBenchHarnessPlan, FeatureRequest, SelfUpdateExecutionOptions,
    SelfUpdateExecutor, SelfUpdateGitTrace, SelfUpdatePlanner, VerificationPipeline,
    VerificationRunResult, compare_verification, render_changelog, render_execution_changelog,
};
use super::common::{
    local_external_swe_bench_plan, no_swe_smoke_verification, setup_self_update_repo,
    write_official_swe_bench_report, write_script,
};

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
        attempt_commit: None,
        attempt_workspace: None,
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
        attempt_commit: None,
        attempt_workspace: None,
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
