use std::fs;
use std::path::Path;
use std::process::Command;

use super::super::{
    CommandExecutionResult, CommandPlan, ExternalSweBenchHarnessPlan, IdleSelfUpdateMode,
    IdleSelfUpdateSource, IdleSelfUpdateTick, SandboxExecutionMetadata, SelfUpdateExecutionOptions,
    SelfUpdateOrchestratorReport, VerificationPipeline,
};

pub(super) fn write_script(path: impl AsRef<std::path::Path>, content: &str) {
    fs::write(path, content).expect("script should be written");
}

pub(super) fn write_official_swe_bench_report(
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

pub(super) fn read_jsonl_values(path: impl AsRef<std::path::Path>) -> Vec<serde_json::Value> {
    fs::read_to_string(path)
        .expect("jsonl file should be readable")
        .lines()
        .map(|line| serde_json::from_str(line).expect("jsonl line should parse"))
        .collect()
}

pub(super) fn candidate_turn_result(label: &str, success: bool) -> CommandExecutionResult {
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

pub(super) fn with_mocked_verification_tools<T>(workspace: &Path, run: impl FnOnce() -> T) -> T {
    let tool_dir = workspace.join("mock-tools");
    fs::create_dir_all(&tool_dir).expect("mock tool dir should be created");
    write_script(tool_dir.join("cargo"), "#!/bin/sh\nexit 0\n");
    write_script(tool_dir.join("just"), "#!/bin/sh\nprintf 'score=2\\n'\n");
    make_executable(&tool_dir.join("cargo"));
    make_executable(&tool_dir.join("just"));
    commit_fixture_changes(workspace, "test fixture: add mocked verification tools");

    run()
}

pub(super) fn assert_report_preserves_analysis_proposal(report: &SelfUpdateOrchestratorReport) {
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

pub(super) fn idle_history_tick(history: &str, mode: IdleSelfUpdateMode) -> IdleSelfUpdateTick {
    IdleSelfUpdateTick {
        idle_seconds: 60,
        runs_started_in_window: 0,
        source: IdleSelfUpdateSource::History(history.to_owned()),
        mode,
    }
}

pub(super) fn setup_self_update_repo(path: &Path) {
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

pub(super) fn test_pipeline(candidate_passes: bool) -> VerificationPipeline {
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

pub(super) fn no_swe_smoke_verification() -> SelfUpdateExecutionOptions {
    SelfUpdateExecutionOptions {
        run_swe_smoke: false,
        ..SelfUpdateExecutionOptions::default()
    }
}

pub(super) fn local_external_swe_bench_plan() -> ExternalSweBenchHarnessPlan {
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

pub(super) fn assert_external_swe_bench_ledger_artifacts(entry: &serde_json::Value) {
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

pub(super) fn test_score_pipeline(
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
    commit_fixture_changes(path, "test fixture: update score pipeline scripts");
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

pub(super) fn test_workspace_swe_pipeline(path: &Path) -> VerificationPipeline {
    write_script(path.join("baseline_score.sh"), "printf 'score=10\\n'\n");
    write_script(path.join("candidate_score.sh"), "printf 'score=10\\n'\n");
    write_script(
        path.join("swe_state_score.sh"),
        "if grep -q 'after accepted' app.txt; then printf 'score=9\\n'; else printf 'score=10\\n'; fi\n",
    );
    commit_fixture_changes(path, "test fixture: update workspace swe pipeline scripts");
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

pub(super) fn init_git_repo(path: &Path) {
    run_git(path, &["init"]);
    run_git(path, &["config", "user.email", "sapience@example.test"]);
    run_git(path, &["config", "user.name", "Sapience Test"]);
}

pub(super) fn run_git(path: &Path, args: &[&str]) {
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

pub(super) fn commit_fixture_changes(path: &Path, message: &str) {
    run_git(path, &["add", "."]);
    run_git(path, &["commit", "-m", message]);
}

pub(super) fn git_status(path: &Path) -> String {
    git_output(path, &["status", "--short"])
}

pub(super) fn git_output(path: &Path, args: &[&str]) -> String {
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
