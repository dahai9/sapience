use crate::{
    OutputFormat, SelfUpdateCli, SelfUpdateCommitPolicy, SelfUpdateMode, SelfUpdateRollbackPolicy,
    SelfUpdateSource, parse_cli_args, validate_cli_args,
};

#[test]
fn parse_cli_args_accepts_self_update_plan() {
    let args = parse_cli_args(
        [
            "--self-update-plan",
            "--json",
            "--workspace=repo",
            "add",
            "better",
            "planning",
        ]
        .into_iter()
        .map(str::to_owned),
    )
    .expect("args should parse");

    assert_eq!(
        args.self_update,
        SelfUpdateCli {
            source: SelfUpdateSource::FeatureRequest,
            mode: SelfUpdateMode::Plan,
            include_swe_smoke: false,
            external_swe_bench: None,
            rollback_policy: SelfUpdateRollbackPolicy::PreviewOnly,
            commit_policy: SelfUpdateCommitPolicy::NoCommit,
            candidate_commands: Vec::new(),
            changelog_path: None,
            max_candidate_attempts: 0,
            idle_seconds: 0,
            idle_min_seconds: 0,
            idle_runs_in_window: 0,
            idle_max_runs_per_window: 0,
            idle_watch_interval_seconds: 0,
            idle_watch_max_ticks: None,
        }
    );
    assert_eq!(args.workspace, Some("repo".into()));
    assert_eq!(args.output_format, OutputFormat::Json);
    assert_eq!(args.prompt, "add better planning");
    validate_cli_args(&args).expect("self-update args should validate");
}

#[test]
fn validate_cli_args_rejects_self_update_with_swe_bench_flags() {
    let args = parse_cli_args(
        [
            "--self-update-plan",
            "--swe-bench-instance=instance.json",
            "add",
            "better",
            "planning",
        ]
        .into_iter()
        .map(str::to_owned),
    )
    .expect("args should parse");

    let error = validate_cli_args(&args).expect_err("self-update and SWE-bench should conflict");

    assert!(error.to_string().contains("cannot be combined"));
}

#[test]
fn parse_cli_args_accepts_history_verification_report_mode() {
    let args = parse_cli_args(
        [
            "--self-update-from-history",
            "--self-update-execute-verification",
            "--self-update-include-swe-smoke",
            "--json",
            "tool",
            "failed",
            "in",
            "sandbox",
        ]
        .into_iter()
        .map(str::to_owned),
    )
    .expect("args should parse");

    assert_eq!(args.self_update.source, SelfUpdateSource::History);
    assert_eq!(args.self_update.mode, SelfUpdateMode::ExecuteVerification);
    assert!(args.self_update.include_swe_smoke);
    assert_eq!(args.output_format, OutputFormat::Json);
    assert_eq!(args.prompt, "tool failed in sandbox");
    validate_cli_args(&args).expect("self-update report args should validate");
}
