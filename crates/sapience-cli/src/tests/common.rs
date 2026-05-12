use std::collections::VecDeque;
use std::fs;
use std::process::Command;
use std::sync::Mutex;

use anyhow::{Result, anyhow};
use async_trait::async_trait;
use sapience_model::{ModelClient, ModelEvent, ModelRequest};
use sapience_runtime::self_update::{
    CommandPlan, ExternalSweBenchHarnessPlan, VerificationPipeline,
};
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;

#[derive(Debug)]
pub(super) struct ScriptedModelClient {
    streams: Mutex<VecDeque<Vec<ModelEvent>>>,
}

impl ScriptedModelClient {
    pub(super) fn new(streams: Vec<Vec<ModelEvent>>) -> Self {
        Self {
            streams: Mutex::new(VecDeque::from(streams)),
        }
    }
}

#[async_trait]
impl ModelClient for ScriptedModelClient {
    async fn stream(&self, _request: ModelRequest) -> Result<ReceiverStream<ModelEvent>> {
        let events = self
            .streams
            .lock()
            .expect("streams lock should be available")
            .pop_front()
            .ok_or_else(|| anyhow!("no more scripted model streams"))?;
        let (sender, receiver) = mpsc::channel(8);
        for event in events {
            sender
                .send(event)
                .await
                .expect("model event receiver should stay open");
        }
        drop(sender);
        Ok(ReceiverStream::new(receiver))
    }
}

pub(super) fn init_git_repo(path: &std::path::Path) {
    run_git(path, &["init"]);
    run_git(path, &["config", "user.email", "sapience@example.invalid"]);
    run_git(path, &["config", "user.name", "Sapience Test"]);
}

pub(super) fn run_git(path: &std::path::Path, args: &[&str]) {
    let output = Command::new("git")
        .arg("-C")
        .arg(path)
        .args(args)
        .output()
        .expect("git should run");
    assert!(
        output.status.success(),
        "git {} failed: {}",
        args.join(" "),
        String::from_utf8_lossy(&output.stderr)
    );
}

pub(super) fn write_minimal_sapience_workspace(root: &std::path::Path) {
    fs::create_dir_all(root.join("crates/sapience-runtime/src"))
        .expect("runtime source dir should be created");
    fs::create_dir_all(root.join(".cargo")).expect("cargo config dir should be created");
    fs::write(
        root.join(".cargo/config.toml"),
        "[build]\ntarget-dir = \"target\"\n",
    )
    .expect("cargo config should be written");
    fs::write(
        root.join("Cargo.toml"),
        "[workspace]\nmembers = [\"crates/sapience-runtime\"]\nresolver = \"3\"\n",
    )
    .expect("workspace manifest should be written");
    fs::write(
        root.join("crates/sapience-runtime/Cargo.toml"),
        "[package]\nname = \"sapience-runtime-fixture\"\nversion = \"0.0.0\"\nedition = \"2024\"\n",
    )
    .expect("runtime manifest should be written");
    fs::write(
        root.join("crates/sapience-runtime/src/lib.rs"),
        "pub fn marker() -> &'static str { \"before\" }\n",
    )
    .expect("runtime source should be written");
    write_script(root.join("baseline_score.sh"), "printf 'score=1\\n'\n");
    write_script(root.join("candidate_score.sh"), "printf 'score=2\\n'\n");
    write_script(root.join("swe_smoke_score.sh"), "printf 'score=2\\n'\n");
    write_script(
        root.join("external_swe.sh"),
        "if [ \"$1\" = baseline ]; then printf 'score=1\\n'; else printf 'score=2\\n'; fi\n",
    );
    write_official_swe_bench_report(root.join("baseline-official.json"), 2, 2, 1);
    write_official_swe_bench_report(root.join("candidate-official.json"), 2, 2, 2);
    make_executable(&root.join("baseline_score.sh"));
    make_executable(&root.join("candidate_score.sh"));
    make_executable(&root.join("swe_smoke_score.sh"));
    make_executable(&root.join("external_swe.sh"));
}

pub(super) fn minimal_verification_pipeline() -> VerificationPipeline {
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
            "sh swe_smoke_score.sh",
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
        acceptance_rule: "candidate must keep verification passing".to_owned(),
    }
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

fn write_script(path: impl AsRef<std::path::Path>, content: &str) {
    fs::write(path, content).expect("script should be written");
}

#[cfg(unix)]
fn make_executable(path: &std::path::Path) {
    use std::os::unix::fs::PermissionsExt;

    let mut permissions = fs::metadata(path)
        .expect("script should exist")
        .permissions();
    permissions.set_mode(0o755);
    fs::set_permissions(path, permissions).expect("script should be executable");
}

#[cfg(not(unix))]
fn make_executable(_path: &std::path::Path) {}
