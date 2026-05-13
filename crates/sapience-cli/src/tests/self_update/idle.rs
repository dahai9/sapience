use std::fs;

use sapience_model::{ModelClient, ModelEvent};
use sapience_protocol::{ToolCall, ToolCallId};
use sapience_runtime::{
    Runtime, RuntimeOptions,
    self_update::{IdleSelfUpdateTickStatus, SelfUpdateOrchestratorOptions, SelfUpdateRunStatus},
};
use sapience_tools::{ToolRegistry, register_self_modify_tools};
use tempfile::tempdir;

use crate::tests::common::{
    ScriptedModelClient, init_git_repo, minimal_verification_pipeline, run_git,
    write_minimal_sapience_workspace,
};
use crate::{
    IdleWatchState, OutputFormat, SelfUpdateMode, SelfUpdateRollbackPolicy, SelfUpdateSource,
    enrich_history_with_request_log, next_idle_watch_tick, parse_cli_args,
    record_idle_watch_update_started, run_model_idle_self_update_tick_with_runtime,
    validate_cli_args,
};

#[test]
fn parse_cli_args_accepts_idle_check_policy_and_candidate_run() {
    let args = parse_cli_args(
        [
            "--self-update-idle-check",
            "--self-update-idle-seconds=300",
            "--self-update-idle-min-seconds",
            "60",
            "--self-update-idle-runs-in-window=0",
            "--self-update-idle-max-runs",
            "1",
            "--self-update-candidate-command",
            "sh apply.sh",
            "--self-update-max-candidate-attempts",
            "2",
            "--self-update-rollback-on-reject",
            "--json",
            "tool",
            "failed",
        ]
        .into_iter()
        .map(str::to_owned),
    )
    .expect("args should parse");

    assert_eq!(args.self_update.source, SelfUpdateSource::History);
    assert_eq!(args.self_update.mode, SelfUpdateMode::IdleCheck);
    assert_eq!(args.self_update.idle_seconds, 300);
    assert_eq!(args.self_update.idle_min_seconds, 60);
    assert_eq!(args.self_update.idle_runs_in_window, 0);
    assert_eq!(args.self_update.idle_max_runs_per_window, 1);
    assert_eq!(
        args.self_update.candidate_commands,
        vec!["sh apply.sh".to_owned()]
    );
    assert_eq!(args.self_update.max_candidate_attempts, 2);
    assert_eq!(
        args.self_update.rollback_policy,
        SelfUpdateRollbackPolicy::Execute
    );
    assert_eq!(args.output_format, OutputFormat::Json);
    assert_eq!(args.prompt, "tool failed");
    validate_cli_args(&args).expect("idle check run args should validate");
}

#[test]
fn parse_cli_args_accepts_idle_watch_policy() {
    let args = parse_cli_args(
        [
            "--self-update-idle-watch",
            "--self-update-idle-watch-interval=5",
            "--self-update-idle-watch-max-ticks",
            "2",
            "--self-update-idle-min-seconds=1",
            "--self-update-candidate-command",
            "sh apply.sh",
            "tool",
            "failed",
        ]
        .into_iter()
        .map(str::to_owned),
    )
    .expect("args should parse");

    assert_eq!(args.self_update.source, SelfUpdateSource::History);
    assert_eq!(args.self_update.mode, SelfUpdateMode::IdleWatch);
    assert_eq!(args.self_update.idle_watch_interval_seconds, 5);
    assert_eq!(args.self_update.idle_watch_max_ticks, Some(2));
    assert_eq!(args.self_update.idle_min_seconds, 1);
    assert_eq!(args.self_update.candidate_commands, vec!["sh apply.sh"]);
    validate_cli_args(&args).expect("idle watch args should validate");
}

#[test]
fn idle_watch_state_accumulates_idle_and_counts_started_updates() {
    let mut state = IdleWatchState {
        observed_idle_seconds: 10,
        runs_started_in_window: 1,
    };

    assert_eq!(next_idle_watch_tick(&mut state, 5), (15, 1));
    assert_eq!(next_idle_watch_tick(&mut state, 5), (20, 1));

    record_idle_watch_update_started(&mut state);
    assert_eq!(
        state,
        IdleWatchState {
            observed_idle_seconds: 0,
            runs_started_in_window: 2,
        }
    );
    assert_eq!(next_idle_watch_tick(&mut state, 5), (5, 2));
}

#[test]
fn validate_cli_args_allows_idle_check_without_candidate_as_proposal_only() {
    let args = parse_cli_args(
        [
            "--self-update-idle-check",
            "--self-update-idle-seconds=120",
            "prompt",
            "history",
            "不好用",
        ]
        .into_iter()
        .map(str::to_owned),
    )
    .expect("args should parse");

    assert_eq!(args.self_update.mode, SelfUpdateMode::IdleCheck);
    assert!(args.self_update.candidate_commands.is_empty());
    validate_cli_args(&args).expect("idle proposal check should validate");
}

#[test]
fn enrich_history_with_request_log_appends_logged_messages() {
    let tempdir = tempdir().expect("tempdir should be created");
    let request_log = tempdir.path().join("requests.jsonl");
    fs::write(
        &request_log,
        serde_json::json!({
            "session_id": "s-1",
            "turn_id": "t-1",
            "message_count": 2,
            "messages": [
                {"role": "user", "content": "tool failed in sandbox"},
                {"role": "assistant", "content": "please inspect history"}
            ]
        })
        .to_string(),
    )
    .expect("request log should be written");

    let history = enrich_history_with_request_log(Some(request_log), "manual idle note".to_owned());

    assert!(history.contains("manual idle note"));
    assert!(history.contains("tool failed in sandbox"));
    assert!(history.contains("please inspect history"));
}

#[tokio::test]
async fn idle_check_without_candidate_command_runs_model_self_update_turn() {
    let tempdir = tempdir().expect("tempdir should be created");
    write_minimal_sapience_workspace(tempdir.path());
    init_git_repo(tempdir.path());
    run_git(tempdir.path(), &["add", "."]);
    run_git(tempdir.path(), &["commit", "-m", "baseline"]);

    let patch = "*** Begin Patch\n*** Update File: crates/sapience-runtime/src/lib.rs\n@@\n-pub fn marker() -> &'static str { \"before\" }\n+pub fn marker() -> &'static str { \"after\" }\n*** End Patch\n";
    let args = parse_cli_args(
        [
            "--workspace",
            tempdir.path().to_str().expect("temp path should be utf-8"),
            "--self-update-idle-check",
            "--self-update-idle-seconds=60",
            "--self-update-idle-min-seconds=1",
            "--self-update-rollback-on-reject",
            "用户觉得 runtime tool 失败 不好用",
        ]
        .into_iter()
        .map(str::to_owned),
    )
    .expect("idle args should parse");
    let options = SelfUpdateOrchestratorOptions {
        run_swe_smoke: false,
        rollback_on_reject: true,
        commit_on_accept: false,
        changelog_path: "docs/idle-self-update.md".into(),
        attempt_ledger_path: "docs/idle-self-update-attempts.jsonl".into(),
        verification_override: Some(minimal_verification_pipeline()),
        ..SelfUpdateOrchestratorOptions::default()
    };

    let report = Box::pin(run_model_idle_self_update_tick_with_runtime(
        &args,
        tempdir.path(),
        &args.prompt,
        args.self_update.idle_seconds,
        args.self_update.idle_runs_in_window,
        move |attempt_workspace| {
            let mut tools = ToolRegistry::new();
            register_self_modify_tools(&mut tools);
            Ok(Runtime::new_with_options(
                Box::new(ScriptedModelClient::new(vec![
                    vec![ModelEvent::ToolCallRequested(ToolCall {
                        id: ToolCallId("idle_self_modify_1".to_owned()),
                        tool_name: "self_modify".to_owned(),
                        input: serde_json::json!({
                            "action": "apply_and_test",
                            "patch": patch,
                            "run_tests": true,
                        }),
                    })],
                    vec![ModelEvent::Completed("patched from idle".to_owned())],
                ])) as Box<dyn ModelClient>,
                tools,
                attempt_workspace,
                RuntimeOptions {
                    base_instruction: None,
                    request_log_path: None,
                    max_model_iterations: Some(4),
                },
            ))
        },
        options,
    ))
    .await
    .expect("idle model self-update should run");

    assert_eq!(report.status, IdleSelfUpdateTickStatus::Ran);
    let run_report = report
        .run_report
        .as_ref()
        .expect("idle tick should include run report");
    assert_eq!(
        run_report.status,
        SelfUpdateRunStatus::Accepted,
        "{run_report:#?}"
    );
    assert!(run_report.candidate_update_results.iter().any(|result| {
        result.label == "model self-update implementation turn" && result.success
    }));
    assert!(
        fs::read_to_string(tempdir.path().join("crates/sapience-runtime/src/lib.rs"))
            .expect("patched source should be readable")
            .contains("\"after\"")
    );
    assert!(
        fs::read_to_string(tempdir.path().join("docs/idle-self-update.md"))
            .expect("changelog should be readable")
            .contains("model self-update implementation turn")
    );
    let ledger = fs::read_to_string(tempdir.path().join("docs/idle-self-update-attempts.jsonl"))
        .expect("attempt ledger should be readable");
    assert!(ledger.contains("\"attempt\":1"));
}

#[test]
fn validate_cli_args_rejects_idle_policy_flags_without_idle_check() {
    let args = parse_cli_args(
        [
            "--self-update-idle-seconds=120",
            "--self-update-plan",
            "fix",
        ]
        .into_iter()
        .map(str::to_owned),
    )
    .expect("args should parse");

    let error = validate_cli_args(&args).expect_err("idle policy flags should require idle mode");

    assert!(
        error
            .to_string()
            .contains("idle policy flags require --self-update-idle-check")
    );
}
