use std::path::PathBuf;

use crate::{
    ExternalSweBenchConfig, OutputFormat, SelfUpdateCommitPolicy, SelfUpdateMode,
    SelfUpdateRollbackPolicy, SelfUpdateSource, build_self_update_external_swe_bench,
    parse_cli_args, validate_cli_args,
};

#[test]
fn parse_cli_args_accepts_self_update_run_with_candidate_and_policies() {
    let args = parse_cli_args(
        [
            "--self-update-run",
            "--self-update-candidate-command",
            "sh apply.sh",
            "--self-update-rollback-on-reject",
            "--self-update-commit-on-accept",
            "--self-update-max-candidate-attempts=3",
            "--self-update-changelog=docs/update.md",
            "--json",
            "add",
            "self",
            "update",
            "runner",
        ]
        .into_iter()
        .map(str::to_owned),
    )
    .expect("args should parse");

    assert_eq!(args.self_update.source, SelfUpdateSource::FeatureRequest);
    assert_eq!(args.self_update.mode, SelfUpdateMode::RunCycle);
    assert_eq!(
        args.self_update.candidate_commands,
        vec!["sh apply.sh".to_owned()]
    );
    assert_eq!(
        args.self_update.rollback_policy,
        SelfUpdateRollbackPolicy::Execute
    );
    assert_eq!(
        args.self_update.commit_policy,
        SelfUpdateCommitPolicy::Commit
    );
    assert_eq!(args.self_update.max_candidate_attempts, 3);
    assert_eq!(
        args.self_update.changelog_path,
        Some("docs/update.md".into())
    );
    assert_eq!(args.output_format, OutputFormat::Json);
    assert_eq!(args.prompt, "add self update runner");
    validate_cli_args(&args).expect("self-update run args should validate");
}

#[test]
fn parse_cli_args_accepts_self_update_external_swe_bench() {
    let args = parse_cli_args(
        [
            "--self-update-run",
            "--self-update-candidate-command",
            "sh apply.sh",
            "--self-update-external-swe-bench-name",
            "local-swe",
            "--self-update-external-swe-bench-baseline-command",
            "sh baseline_swe.sh",
            "--self-update-external-swe-bench-candidate-command",
            "sh candidate_swe.sh",
            "--self-update-external-swe-bench-artifact-dir",
            ".sapience/swe",
            "--self-update-external-swe-bench-baseline-report",
            ".sapience/swe/baseline.json",
            "--self-update-external-swe-bench-candidate-report",
            ".sapience/swe/candidate.json",
            "add",
            "self",
            "update",
            "runner",
        ]
        .into_iter()
        .map(str::to_owned),
    )
    .expect("args should parse");

    assert_eq!(args.self_update.mode, SelfUpdateMode::RunCycle);
    assert_eq!(
        args.self_update.external_swe_bench,
        Some(ExternalSweBenchConfig {
            name: Some("local-swe".to_owned()),
            baseline_command: Some("sh baseline_swe.sh".to_owned()),
            candidate_command: Some("sh candidate_swe.sh".to_owned()),
            artifact_dir: Some(".sapience/swe".into()),
            baseline_report_path: Some(".sapience/swe/baseline.json".into()),
            candidate_report_path: Some(".sapience/swe/candidate.json".into()),
        })
    );
    validate_cli_args(&args).expect("external SWE-bench args should validate");
    let plan =
        build_self_update_external_swe_bench(&args).expect("external SWE-bench plan should build");
    let official_report = plan
        .official_report
        .expect("official report paths should be configured");
    assert_eq!(
        official_report.baseline_report_path,
        PathBuf::from(".sapience/swe/baseline.json")
    );
    assert_eq!(
        official_report.candidate_report_path,
        PathBuf::from(".sapience/swe/candidate.json")
    );
}

#[test]
fn validate_cli_args_rejects_incomplete_self_update_external_swe_bench() {
    let args = parse_cli_args(
        [
            "--self-update-run",
            "--self-update-candidate-command",
            "sh apply.sh",
            "--self-update-external-swe-bench-name",
            "local-swe",
            "add",
            "self",
            "update",
            "runner",
        ]
        .into_iter()
        .map(str::to_owned),
    )
    .expect("args should parse");

    let error = validate_cli_args(&args).expect_err("incomplete external SWE-bench should fail");
    assert!(error.to_string().contains("requires name"));
}

#[test]
fn validate_cli_args_rejects_partial_external_swe_bench_report_paths() {
    let args = parse_cli_args(
        [
            "--self-update-run",
            "--self-update-candidate-command",
            "sh apply.sh",
            "--self-update-external-swe-bench-name",
            "local-swe",
            "--self-update-external-swe-bench-baseline-command",
            "sh baseline_swe.sh",
            "--self-update-external-swe-bench-candidate-command",
            "sh candidate_swe.sh",
            "--self-update-external-swe-bench-artifact-dir",
            ".sapience/swe",
            "--self-update-external-swe-bench-baseline-report",
            ".sapience/swe/baseline.json",
            "add",
            "self",
            "update",
            "runner",
        ]
        .into_iter()
        .map(str::to_owned),
    )
    .expect("args should parse");

    let error =
        validate_cli_args(&args).expect_err("partial official SWE-bench reports should fail");
    assert!(error.to_string().contains("requires both"));
}

#[test]
fn validate_cli_args_rejects_zero_self_update_attempts() {
    let error = parse_cli_args(
        [
            "--self-update-run",
            "--self-update-candidate-command",
            "sh apply.sh",
            "--self-update-max-candidate-attempts=0",
            "add",
            "runner",
        ]
        .into_iter()
        .map(str::to_owned),
    )
    .expect_err("zero attempts should fail during parsing");

    assert!(
        error
            .to_string()
            .contains("--self-update-max-candidate-attempts must be greater than 0")
    );
}

#[test]
fn validate_cli_args_rejects_self_update_attempts_without_candidate_run() {
    let args = parse_cli_args(
        [
            "--self-update-plan",
            "--self-update-max-candidate-attempts=2",
            "add",
            "runner",
        ]
        .into_iter()
        .map(str::to_owned),
    )
    .expect("args should parse");

    let error = validate_cli_args(&args).expect_err("attempt count should require candidate run");

    assert!(
        error
            .to_string()
            .contains("--self-update-max-candidate-attempts requires --self-update-run")
    );
}

#[test]
fn validate_cli_args_allows_self_update_run_without_candidate_commands() {
    let args = parse_cli_args(
        [
            "--self-update-run",
            "--self-update-rollback-on-reject",
            "--self-update-commit-on-accept",
            "--self-update-max-candidate-attempts=2",
            "--self-update-changelog=docs/model-update.md",
            "add",
            "runner",
        ]
        .into_iter()
        .map(str::to_owned),
    )
    .expect("args should parse");

    assert_eq!(args.self_update.mode, SelfUpdateMode::RunCycle);
    assert!(args.self_update.candidate_commands.is_empty());
    assert_eq!(
        args.self_update.rollback_policy,
        SelfUpdateRollbackPolicy::Execute
    );
    assert_eq!(
        args.self_update.commit_policy,
        SelfUpdateCommitPolicy::Commit
    );
    assert_eq!(args.self_update.max_candidate_attempts, 2);
    assert_eq!(
        args.self_update.changelog_path,
        Some("docs/model-update.md".into())
    );
    validate_cli_args(&args).expect("run without candidate command should use model turn");
}

#[test]
fn validate_cli_args_rejects_candidate_command_without_run_cycle() {
    let args = parse_cli_args(
        [
            "--self-update-plan",
            "--self-update-candidate-command",
            "sh apply.sh",
            "add",
            "runner",
        ]
        .into_iter()
        .map(str::to_owned),
    )
    .expect("args should parse");

    let error = validate_cli_args(&args).expect_err("candidate command should require run");

    assert!(
        error
            .to_string()
            .contains("--self-update-candidate-command requires --self-update-run")
    );
}

#[test]
fn validate_cli_args_rejects_run_policies_without_run_cycle() {
    let rollback_args = parse_cli_args(
        [
            "--self-update-plan",
            "--self-update-rollback-on-reject",
            "add",
            "runner",
        ]
        .into_iter()
        .map(str::to_owned),
    )
    .expect("args should parse");
    let rollback_error =
        validate_cli_args(&rollback_args).expect_err("rollback should require run");
    assert!(
        rollback_error
            .to_string()
            .contains("--self-update-rollback-on-reject requires --self-update-run")
    );

    let commit_args = parse_cli_args(
        [
            "--self-update-plan",
            "--self-update-commit-on-accept",
            "add",
            "runner",
        ]
        .into_iter()
        .map(str::to_owned),
    )
    .expect("args should parse");
    let commit_error = validate_cli_args(&commit_args).expect_err("commit should require run");
    assert!(
        commit_error
            .to_string()
            .contains("--self-update-commit-on-accept requires --self-update-run")
    );
}

#[test]
fn validate_cli_args_rejects_changelog_without_run_cycle() {
    let args = parse_cli_args(
        [
            "--self-update-plan",
            "--self-update-changelog",
            "docs/update.md",
            "add",
            "runner",
        ]
        .into_iter()
        .map(str::to_owned),
    )
    .expect("args should parse");

    let error = validate_cli_args(&args).expect_err("changelog should require run");

    assert!(
        error
            .to_string()
            .contains("--self-update-changelog requires --self-update-run")
    );
}

#[test]
fn validate_cli_args_rejects_swe_smoke_without_verification() {
    let args = parse_cli_args(
        ["--self-update-include-swe-smoke", "add", "verification"]
            .into_iter()
            .map(str::to_owned),
    )
    .expect("args should parse");

    let error = validate_cli_args(&args).expect_err("swe smoke should require verification");

    assert!(
        error
            .to_string()
            .contains("--self-update-include-swe-smoke requires")
    );
}
