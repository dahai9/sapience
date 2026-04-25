use std::fs;
use std::path::Path;

use anyhow::{Result, anyhow, bail};
use serde::Serialize;

use super::action::{ApplyPatchAction, ApplyPatchFileChange};
use crate::shared::relative_display_path;

#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
pub struct AppliedFileChange {
    pub action: &'static str,
    pub path: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub move_to: Option<String>,
}

impl AppliedFileChange {
    pub fn summary(&self) -> String {
        self.move_to.as_ref().map_or_else(
            || format!("{}: {}", self.action, self.path),
            |move_to| format!("{}: {} -> {move_to}", self.action, self.path),
        )
    }
}

pub fn apply_action(action: &ApplyPatchAction) -> Result<Vec<AppliedFileChange>> {
    let mut applied = Vec::new();
    for change in &action.changes {
        applied.push(apply_change(change)?);
    }
    Ok(applied)
}

fn apply_change(change: &ApplyPatchFileChange) -> Result<AppliedFileChange> {
    match change {
        ApplyPatchFileChange::Add {
            path,
            relative_path,
            content,
        } => {
            create_parent_dir(path)?;
            fs::write(path, content).map_err(|error| {
                anyhow!(
                    "failed to add file {}: {error}",
                    relative_display_path(relative_path)
                )
            })?;
            Ok(AppliedFileChange {
                action: "add",
                path: relative_display_path(relative_path),
                move_to: None,
            })
        }
        ApplyPatchFileChange::Delete {
            path,
            relative_path,
            old_content: _,
        } => {
            if path.is_dir() {
                bail!(
                    "delete file target is a directory: {}",
                    relative_display_path(relative_path)
                );
            }
            fs::remove_file(path).map_err(|error| {
                anyhow!(
                    "failed to delete file {}: {error}",
                    relative_display_path(relative_path)
                )
            })?;
            Ok(AppliedFileChange {
                action: "delete",
                path: relative_display_path(relative_path),
                move_to: None,
            })
        }
        ApplyPatchFileChange::Update {
            path,
            relative_path,
            old_content: _,
            new_content,
            move_path,
        } => {
            if let Some((target_path, target_relative)) = move_path {
                create_parent_dir(target_path)?;
                fs::write(target_path, new_content).map_err(|error| {
                    anyhow!(
                        "failed to write moved file {}: {error}",
                        relative_display_path(target_relative)
                    )
                })?;
                fs::remove_file(path).map_err(|error| {
                    anyhow!(
                        "failed to remove moved source {}: {error}",
                        relative_display_path(relative_path)
                    )
                })?;
                return Ok(AppliedFileChange {
                    action: "move",
                    path: relative_display_path(relative_path),
                    move_to: Some(relative_display_path(target_relative)),
                });
            }

            fs::write(path, new_content).map_err(|error| {
                anyhow!(
                    "failed to update file {}: {error}",
                    relative_display_path(relative_path)
                )
            })?;
            Ok(AppliedFileChange {
                action: "update",
                path: relative_display_path(relative_path),
                move_to: None,
            })
        }
    }
}

fn create_parent_dir(path: &Path) -> Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|error| {
            anyhow!(
                "failed to create parent directory {}: {error}",
                parent.display()
            )
        })?;
    }
    Ok(())
}
