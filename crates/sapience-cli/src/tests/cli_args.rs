use crate::{
    CliArgs, OutputFormat, SelfUpdateCli, parse_cli_args, prompt_from_args, validate_cli_args,
};

#[test]
fn prompt_from_args_joins_all_cli_words() {
    let prompt = prompt_from_args(
        ["explore", "the", "workspace,tell", "me", "the", "spec"]
            .into_iter()
            .map(str::to_owned),
    );

    assert_eq!(prompt, "explore the workspace,tell me the spec");
}

#[test]
fn parse_cli_args_accepts_workspace_before_prompt() {
    let args = parse_cli_args(
        ["--workspace", "repo", "explore", "the", "workspace"]
            .into_iter()
            .map(str::to_owned),
    )
    .expect("args should parse");

    assert_eq!(
        args,
        CliArgs {
            workspace: Some("repo".into()),
            prompt_file: None,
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
            prompt: "explore the workspace".to_owned(),
        }
    );
}

#[test]
fn parse_cli_args_accepts_equals_workspace_and_separator() {
    let args = parse_cli_args(
        ["--workspace=repo", "--", "--workspace", "is", "prompt"]
            .into_iter()
            .map(str::to_owned),
    )
    .expect("args should parse");

    assert_eq!(
        args,
        CliArgs {
            workspace: Some("repo".into()),
            prompt_file: None,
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
            prompt: "--workspace is prompt".to_owned(),
        }
    );
}

#[test]
fn parse_cli_args_keeps_workspace_like_text_after_prompt_starts() {
    let args = parse_cli_args(
        ["explain", "--workspace", "flag"]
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
            swe_bench_instances: None,
            swe_bench_workspace_root: None,
            swe_bench_prediction: None,
            swe_bench_report: None,
            swe_bench_reset_worktree: false,
            require_clean_worktree: false,
            self_update: SelfUpdateCli::default(),
            max_model_iterations: None,
            output_format: OutputFormat::Human,
            prompt: "explain --workspace flag".to_owned(),
        }
    );
}

#[test]
fn parse_cli_args_accepts_json_output_before_prompt() {
    let args = parse_cli_args(
        ["--json", "--workspace=repo", "fix", "tests"]
            .into_iter()
            .map(str::to_owned),
    )
    .expect("args should parse");

    assert_eq!(
        args,
        CliArgs {
            workspace: Some("repo".into()),
            prompt_file: None,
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
            prompt: "fix tests".to_owned(),
        }
    );
}

#[test]
fn parse_cli_args_accepts_output_jsonl_alias() {
    let args = parse_cli_args(
        ["--output", "jsonl", "fix", "tests"]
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
            swe_bench_instances: None,
            swe_bench_workspace_root: None,
            swe_bench_prediction: None,
            swe_bench_report: None,
            swe_bench_reset_worktree: false,
            require_clean_worktree: false,
            self_update: SelfUpdateCli::default(),
            max_model_iterations: None,
            output_format: OutputFormat::Json,
            prompt: "fix tests".to_owned(),
        }
    );
}

#[test]
fn parse_cli_args_keeps_json_like_text_after_prompt_starts() {
    let args = parse_cli_args(["explain", "--json"].into_iter().map(str::to_owned))
        .expect("args should parse");

    assert_eq!(
        args,
        CliArgs {
            workspace: None,
            prompt_file: None,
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
            prompt: "explain --json".to_owned(),
        }
    );
}

#[test]
fn parse_cli_args_accepts_prompt_file_and_iteration_override() {
    let args = parse_cli_args(
        [
            "--prompt-file=task.md",
            "--max-model-iterations",
            "256",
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
            prompt_file: Some("task.md".into()),
            swe_bench_instance: None,
            swe_bench_instances: None,
            swe_bench_workspace_root: None,
            swe_bench_prediction: None,
            swe_bench_report: None,
            swe_bench_reset_worktree: false,
            require_clean_worktree: false,
            self_update: SelfUpdateCli::default(),
            max_model_iterations: Some(256),
            output_format: OutputFormat::Json,
            prompt: String::new(),
        }
    );
}

#[test]
fn parse_cli_args_keeps_prompt_file_like_text_after_prompt_starts() {
    let args = parse_cli_args(
        ["explain", "--prompt-file=task.md"]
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
            swe_bench_instances: None,
            swe_bench_workspace_root: None,
            swe_bench_prediction: None,
            swe_bench_report: None,
            swe_bench_reset_worktree: false,
            require_clean_worktree: false,
            self_update: SelfUpdateCli::default(),
            max_model_iterations: None,
            output_format: OutputFormat::Human,
            prompt: "explain --prompt-file=task.md".to_owned(),
        }
    );
}

#[test]
fn parse_cli_args_rejects_zero_iteration_override() {
    let error = parse_cli_args(
        ["--max-model-iterations=0", "fix", "tests"]
            .into_iter()
            .map(str::to_owned),
    )
    .expect_err("zero iteration override should fail");

    assert!(error.to_string().contains("greater than 0"));
}

#[test]
fn parse_cli_args_rejects_unknown_output_format() {
    let error = parse_cli_args(
        ["--output=xml", "fix", "tests"]
            .into_iter()
            .map(str::to_owned),
    )
    .expect_err("unknown output should fail");

    assert!(error.to_string().contains("unsupported output format"));
}

#[test]
fn validate_cli_args_rejects_reset_without_swe_bench_source() {
    let args = parse_cli_args(
        ["--swe-bench-reset-worktree", "fix", "tests"]
            .into_iter()
            .map(str::to_owned),
    )
    .expect("args should parse");

    let error = validate_cli_args(&args).expect_err("SWE-bench source should be required");

    assert!(
        error
            .to_string()
            .contains("--swe-bench-reset-worktree requires")
    );
}
