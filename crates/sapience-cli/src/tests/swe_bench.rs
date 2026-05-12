use std::fs;

use tempfile::tempdir;

use super::common::{init_git_repo, run_git};
use crate::{
    CliArgs, OutputFormat, SelfUpdateCli, collect_git_diff_for_prediction, ensure_clean_worktree,
    load_cli_prompt, load_swe_bench_instances, parse_cli_args,
    resolve_swe_bench_instance_workspace, resolve_workspace_root, validate_cli_args,
    write_swe_bench_prediction,
};

#[test]
fn parse_cli_args_accepts_swe_bench_instance() {
    let args = parse_cli_args(
        [
            "--swe-bench-instance=instance.json",
            "--swe-bench-prediction",
            "predictions.jsonl",
            "--require-clean-worktree",
            "--json",
        ]
        .into_iter()
        .map(str::to_owned),
    )
    .expect("args should parse");

    assert_eq!(
        args,
        CliArgs {
            workspace: None,
            prompt_file: None,
            swe_bench_instance: Some("instance.json".into()),
            swe_bench_instances: None,
            swe_bench_workspace_root: None,
            swe_bench_prediction: Some("predictions.jsonl".into()),
            swe_bench_report: None,
            swe_bench_reset_worktree: false,
            require_clean_worktree: true,
            self_update: SelfUpdateCli::default(),
            max_model_iterations: None,
            output_format: OutputFormat::Json,
            prompt: String::new(),
        }
    );
}

#[test]
fn parse_cli_args_accepts_swe_bench_batch() {
    let args = parse_cli_args(
        [
            "--swe-bench-instances=verified.jsonl",
            "--swe-bench-workspace-root",
            "workspaces",
            "--swe-bench-prediction",
            "predictions.jsonl",
            "--swe-bench-report=report.jsonl",
            "--swe-bench-reset-worktree",
            "--max-model-iterations=256",
            "--json",
        ]
        .into_iter()
        .map(str::to_owned),
    )
    .expect("args should parse");

    assert_eq!(
        args,
        CliArgs {
            workspace: None,
            prompt_file: None,
            swe_bench_instance: None,
            swe_bench_instances: Some("verified.jsonl".into()),
            swe_bench_workspace_root: Some("workspaces".into()),
            swe_bench_prediction: Some("predictions.jsonl".into()),
            swe_bench_report: Some("report.jsonl".into()),
            swe_bench_reset_worktree: true,
            require_clean_worktree: false,
            self_update: SelfUpdateCli::default(),
            max_model_iterations: Some(256),
            output_format: OutputFormat::Json,
            prompt: String::new(),
        }
    );
    validate_cli_args(&args).expect("batch args should validate");
}

#[test]
fn validate_cli_args_rejects_prediction_without_instance() {
    let args = parse_cli_args(
        ["--swe-bench-prediction=predictions.jsonl", "fix", "tests"]
            .into_iter()
            .map(str::to_owned),
    )
    .expect("args should parse");

    let error = validate_cli_args(&args).expect_err("prediction without instance should fail");

    assert!(
        error
            .to_string()
            .contains("--swe-bench-prediction requires --swe-bench-instance")
    );
}

#[test]
fn validate_cli_args_rejects_incomplete_swe_bench_batch() {
    let args = parse_cli_args(std::iter::once(
        "--swe-bench-instances=verified.jsonl".to_owned(),
    ))
    .expect("args should parse");

    let error = validate_cli_args(&args).expect_err("workspace root should be required");

    assert!(
        error
            .to_string()
            .contains("--swe-bench-instances requires --swe-bench-workspace-root")
    );
}

#[test]
fn load_cli_prompt_reads_prompt_file() {
    let tempdir = tempdir().expect("tempdir should be created");
    let prompt_file = tempdir.path().join("task.md");
    fs::write(&prompt_file, "Fix the regression.\n").expect("prompt file should be written");

    let prompt = load_cli_prompt(&CliArgs {
        workspace: None,
        prompt_file: Some(prompt_file),
        swe_bench_instance: None,
        swe_bench_instances: None,
        swe_bench_workspace_root: None,
        swe_bench_prediction: None,
        swe_bench_report: None,
        swe_bench_reset_worktree: false,
        require_clean_worktree: false,
        self_update: SelfUpdateCli::default(),
        max_model_iterations: None,
        output_format: OutputFormat::Json,
        prompt: String::new(),
    })
    .expect("prompt should load");

    assert_eq!(prompt, "Fix the regression.\n");
}

#[test]
fn load_cli_prompt_renders_swe_bench_instance() {
    let tempdir = tempdir().expect("tempdir should be created");
    let instance_file = tempdir.path().join("instance.json");
    fs::write(
        &instance_file,
        serde_json::json!({
            "instance_id": "demo__repo-123",
            "repo": "demo/repo",
            "base_commit": "abc123",
            "problem_statement": "Fix the parser crash.",
            "hints_text": "Look at parse_value.",
            "test_patch": "diff --git a/test.py b/test.py\n+assert fixed",
        })
        .to_string(),
    )
    .expect("instance file should be written");

    let prompt = load_cli_prompt(&CliArgs {
        workspace: None,
        prompt_file: None,
        swe_bench_instance: Some(instance_file),
        swe_bench_instances: None,
        swe_bench_workspace_root: None,
        swe_bench_prediction: None,
        swe_bench_report: None,
        swe_bench_reset_worktree: false,
        require_clean_worktree: false,
        self_update: SelfUpdateCli::default(),
        max_model_iterations: None,
        output_format: OutputFormat::Json,
        prompt: String::new(),
    })
    .expect("SWE-bench prompt should render");

    assert!(prompt.contains("# SWE-bench Verified Repair Task"));
    assert!(prompt.contains("Instance: demo__repo-123"));
    assert!(prompt.contains("Repository: demo/repo"));
    assert!(prompt.contains("Base commit: abc123"));
    assert!(prompt.contains("Fix the parser crash."));
    assert!(prompt.contains("Look at parse_value."));
    assert!(prompt.contains("```diff"));
}

#[test]
fn load_swe_bench_instances_accepts_jsonl_and_arrays() {
    let tempdir = tempdir().expect("tempdir should be created");
    let jsonl_path = tempdir.path().join("instances.jsonl");
    fs::write(
        &jsonl_path,
        [
            serde_json::json!({
                "instance_id": "demo__repo-1",
                "problem_statement": "Fix one.",
            })
            .to_string(),
            serde_json::json!({
                "instance_id": "demo__repo-2",
                "problem_statement": "Fix two.",
            })
            .to_string(),
        ]
        .join("\n"),
    )
    .expect("jsonl file should be written");

    let instances = load_swe_bench_instances(&jsonl_path).expect("jsonl instances should parse");

    assert_eq!(instances.len(), 2);
    assert_eq!(instances[0]["instance_id"], "demo__repo-1");

    let array_path = tempdir.path().join("instances.json");
    fs::write(
        &array_path,
        serde_json::json!([
            {
                "instance_id": "demo__repo-3",
                "problem_statement": "Fix three.",
            }
        ])
        .to_string(),
    )
    .expect("array file should be written");

    let instances = load_swe_bench_instances(&array_path).expect("array instances should parse");

    assert_eq!(instances.len(), 1);
    assert_eq!(instances[0]["instance_id"], "demo__repo-3");
}

#[test]
fn resolve_swe_bench_instance_workspace_uses_root_and_overrides() {
    let tempdir = tempdir().expect("tempdir should be created");
    let default_workspace = tempdir.path().join("demo__repo-123");
    fs::create_dir(&default_workspace).expect("default workspace should be created");
    let instance = serde_json::json!({
        "instance_id": "demo__repo-123",
        "problem_statement": "Fix it.",
    });

    let resolved = resolve_swe_bench_instance_workspace(&instance, tempdir.path())
        .expect("workspace should resolve");

    assert_eq!(resolved, default_workspace.canonicalize().unwrap());

    let override_workspace = tempdir.path().join("custom");
    fs::create_dir(&override_workspace).expect("override workspace should be created");
    let instance = serde_json::json!({
        "instance_id": "demo__repo-456",
        "workspace": "custom",
        "problem_statement": "Fix it.",
    });

    let resolved = resolve_swe_bench_instance_workspace(&instance, tempdir.path())
        .expect("override workspace should resolve");

    assert_eq!(resolved, override_workspace.canonicalize().unwrap());
}

#[test]
fn load_cli_prompt_rejects_mixed_prompt_sources() {
    let error = load_cli_prompt(&CliArgs {
        workspace: None,
        prompt_file: Some("task.md".into()),
        swe_bench_instance: None,
        swe_bench_instances: None,
        swe_bench_workspace_root: None,
        swe_bench_prediction: None,
        swe_bench_report: None,
        swe_bench_reset_worktree: false,
        require_clean_worktree: false,
        self_update: SelfUpdateCli::default(),
        max_model_iterations: None,
        output_format: OutputFormat::Human,
        prompt: "inline task".to_owned(),
    })
    .expect_err("mixed prompt sources should fail");

    assert!(error.to_string().contains("choose only one prompt source"));
}

#[test]
fn collect_git_diff_for_prediction_includes_untracked_files() {
    let tempdir = tempdir().expect("tempdir should be created");
    init_git_repo(tempdir.path());
    fs::write(tempdir.path().join("tracked.txt"), "before\n")
        .expect("tracked fixture should be written");
    run_git(tempdir.path(), &["add", "tracked.txt"]);
    run_git(tempdir.path(), &["commit", "-m", "base"]);
    fs::write(tempdir.path().join("tracked.txt"), "after\n")
        .expect("tracked fixture should be modified");
    fs::write(tempdir.path().join("new.txt"), "new file\n").expect("new fixture should be written");

    let diff = collect_git_diff_for_prediction(tempdir.path()).expect("diff should be collected");

    assert!(diff.contains("diff --git a/tracked.txt b/tracked.txt"));
    assert!(diff.contains("-before"));
    assert!(diff.contains("+after"));
    assert!(diff.contains("diff --git a/new.txt b/new.txt"));
    assert!(diff.contains("+new file"));
}

#[test]
fn write_swe_bench_prediction_appends_jsonl_patch() {
    let tempdir = tempdir().expect("tempdir should be created");
    init_git_repo(tempdir.path());
    fs::write(tempdir.path().join("bug.py"), "bad = True\n").expect("fixture should be written");
    run_git(tempdir.path(), &["add", "bug.py"]);
    run_git(tempdir.path(), &["commit", "-m", "base"]);
    fs::write(tempdir.path().join("bug.py"), "bad = False\n").expect("fixture should be modified");
    let instance_path = tempdir.path().join("instance.json");
    fs::write(
        &instance_path,
        serde_json::json!({
            "instance_id": "demo__repo-456",
            "problem_statement": "Fix it.",
        })
        .to_string(),
    )
    .expect("instance file should be written");
    let prediction_path = tempdir.path().join("predictions.jsonl");
    let args = CliArgs {
        workspace: None,
        prompt_file: None,
        swe_bench_instance: Some(instance_path),
        swe_bench_instances: None,
        swe_bench_workspace_root: None,
        swe_bench_prediction: Some(prediction_path.clone()),
        swe_bench_report: None,
        swe_bench_reset_worktree: false,
        require_clean_worktree: false,
        self_update: SelfUpdateCli::default(),
        max_model_iterations: None,
        output_format: OutputFormat::Json,
        prompt: String::new(),
    };

    write_swe_bench_prediction(tempdir.path(), &args, &prediction_path)
        .expect("prediction should be written");

    let raw = fs::read_to_string(prediction_path).expect("prediction should be readable");
    let prediction: serde_json::Value =
        serde_json::from_str(raw.trim()).expect("prediction should be JSON");
    assert_eq!(prediction["instance_id"], "demo__repo-456");
    assert_eq!(prediction["model_name_or_path"], "sapience");
    assert!(
        prediction["model_patch"]
            .as_str()
            .expect("patch should be a string")
            .contains("+bad = False")
    );
}

#[test]
fn ensure_clean_worktree_accepts_clean_repo() {
    let tempdir = tempdir().expect("tempdir should be created");
    init_git_repo(tempdir.path());
    fs::write(tempdir.path().join("tracked.txt"), "clean\n").expect("fixture should be written");
    run_git(tempdir.path(), &["add", "tracked.txt"]);
    run_git(tempdir.path(), &["commit", "-m", "base"]);

    ensure_clean_worktree(tempdir.path()).expect("clean repo should pass");
}

#[test]
fn ensure_clean_worktree_rejects_modified_and_untracked_files() {
    let tempdir = tempdir().expect("tempdir should be created");
    init_git_repo(tempdir.path());
    fs::write(tempdir.path().join("tracked.txt"), "before\n").expect("fixture should be written");
    run_git(tempdir.path(), &["add", "tracked.txt"]);
    run_git(tempdir.path(), &["commit", "-m", "base"]);
    fs::write(tempdir.path().join("tracked.txt"), "after\n").expect("fixture should be modified");
    fs::write(tempdir.path().join("new.txt"), "new file\n").expect("new fixture should be written");

    let error = ensure_clean_worktree(tempdir.path()).expect_err("dirty repo should fail");
    let message = error.to_string();
    assert!(message.contains("workspace has uncommitted changes"));
    assert!(message.contains("tracked.txt"));
    assert!(message.contains("new.txt"));
}

#[test]
fn resolve_workspace_root_canonicalizes_configured_directory() {
    let tempdir = tempdir().expect("tempdir should be created");

    let workspace = resolve_workspace_root(Some(tempdir.path().to_path_buf()))
        .expect("workspace should resolve");

    assert_eq!(
        workspace,
        tempdir
            .path()
            .canonicalize()
            .expect("tempdir should canonicalize")
    );
}
