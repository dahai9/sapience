use std::fs::{self, OpenOptions};
use std::io::Write as _;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};

use super::{
    SelfUpdateAttemptReport, SelfUpdateRunner, UpdateProposal, ensure_all_results_succeeded,
};

fn append_attempt_ledger_entry(
    workspace: &Path,
    ledger_path: &Path,
    proposal: &UpdateProposal,
    max_candidate_attempts: usize,
    attempt: &SelfUpdateAttemptReport,
) -> Result<()> {
    let path = resolve_workspace_ledger_path(workspace, ledger_path)?;
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).with_context(|| {
            format!(
                "failed to create attempt ledger directory {}",
                parent.display()
            )
        })?;
    }
    let entry = serde_json::json!({
        "proposal_id": proposal.id,
        "proposal_title": proposal.title,
        "attempt": attempt.attempt,
        "max_candidate_attempts": max_candidate_attempts,
        "status": attempt.status,
        "summary": attempt.summary,
        "git_trace": attempt.git_trace,
        "changelog_path": attempt.changelog_path,
        "candidate_update_count": attempt.candidate_update_count,
        "candidate_update_success": attempt.candidate_update_success,
        "swe_bench_gate": attempt.swe_bench_gate,
        "external_swe_bench_artifacts": attempt.external_swe_bench_artifacts,
    });
    let mut file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(&path)
        .with_context(|| format!("failed to open attempt ledger {}", path.display()))?;
    serde_json::to_writer(&mut file, &entry)
        .with_context(|| format!("failed to write attempt ledger {}", path.display()))?;
    writeln!(file)
        .with_context(|| format!("failed to terminate ledger line {}", path.display()))?;
    Ok(())
}

pub(super) fn append_attempt_ledger_entries(
    workspace: &Path,
    ledger_path: &Path,
    proposal: &UpdateProposal,
    max_candidate_attempts: usize,
    attempts: &[SelfUpdateAttemptReport],
) -> Result<()> {
    for attempt in attempts {
        append_attempt_ledger_entry(
            workspace,
            ledger_path,
            proposal,
            max_candidate_attempts,
            attempt,
        )?;
    }
    Ok(())
}

#[cfg(test)]
pub(super) fn read_attempt_ledger(path: &Path) -> Result<Vec<SelfUpdateAttemptReport>> {
    let text = fs::read_to_string(path)
        .with_context(|| format!("failed to read attempt ledger {}", path.display()))?;
    text.lines()
        .map(|line| {
            serde_json::from_str::<SelfUpdateAttemptReport>(line)
                .with_context(|| format!("failed to parse attempt ledger {}", path.display()))
        })
        .collect()
}

pub(super) fn commit_attempt_ledger(
    runner: &SelfUpdateRunner,
    ledger_path: &Path,
    message: &str,
) -> Result<()> {
    if message.trim().is_empty() {
        bail!("attempt ledger commit message must not be empty");
    }
    let path_arg = ledger_path.to_string_lossy().to_string();
    let stage = runner.source_executor.run_argv(
        "stage attempt ledger",
        &["git", "add", "--", &path_arg],
        30_000,
    )?;
    ensure_all_results_succeeded(std::slice::from_ref(&stage), "stage attempt ledger")?;
    let commit = runner.source_executor.run_argv(
        "commit attempt ledger",
        &["git", "commit", "-m", message],
        30_000,
    )?;
    ensure_all_results_succeeded(std::slice::from_ref(&commit), "commit attempt ledger")?;
    Ok(())
}

fn resolve_workspace_ledger_path(workspace: &Path, ledger_path: &Path) -> Result<PathBuf> {
    if ledger_path.is_absolute() {
        if ledger_path.starts_with(workspace) {
            Ok(ledger_path.to_path_buf())
        } else {
            bail!(
                "attempt ledger path escapes workspace: {}",
                ledger_path.display()
            );
        }
    } else {
        Ok(workspace.join(ledger_path))
    }
}
