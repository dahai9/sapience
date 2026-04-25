use std::collections::HashMap;
use std::path::{Component, Path, PathBuf};

use anyhow::{Context, Result, anyhow, bail};

use super::invocation::ApplyPatchInvocation;
use super::parser::{Hunk, UpdateFileChunk};
use super::seek_sequence::{seek_line, seek_sequence};
use crate::ToolContext;
use crate::shared::{read_utf8_file, relative_display_path, workspace_root};

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ApplyPatchAction {
    pub patch: String,
    pub changes: Vec<ApplyPatchFileChange>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ApplyPatchFileChange {
    Add {
        path: PathBuf,
        relative_path: PathBuf,
        content: String,
    },
    Delete {
        path: PathBuf,
        relative_path: PathBuf,
        old_content: String,
    },
    Update {
        path: PathBuf,
        relative_path: PathBuf,
        old_content: String,
        new_content: String,
        move_path: Option<(PathBuf, PathBuf)>,
    },
}

pub fn action_metadata(action: &ApplyPatchAction) -> serde_json::Value {
    serde_json::json!({
        "patch": action.patch,
        "changes": action.changes.iter().map(change_metadata).collect::<Vec<_>>(),
    })
}

fn change_metadata(change: &ApplyPatchFileChange) -> serde_json::Value {
    match change {
        ApplyPatchFileChange::Add {
            relative_path,
            content,
            ..
        } => {
            let path = relative_display_path(relative_path);
            serde_json::json!({
                "action": "add",
                "path": path,
                "line_count": line_count(content),
                "byte_count": content.len(),
                "unified_diff": render_unified_diff(None, Some((&path, content))),
            })
        }
        ApplyPatchFileChange::Delete {
            relative_path,
            old_content,
            ..
        } => {
            let path = relative_display_path(relative_path);
            serde_json::json!({
                "action": "delete",
                "path": path,
                "old_line_count": line_count(old_content),
                "old_byte_count": old_content.len(),
                "unified_diff": render_unified_diff(Some((&path, old_content)), None),
            })
        }
        ApplyPatchFileChange::Update {
            relative_path,
            old_content,
            new_content,
            move_path,
            ..
        } => {
            let path = relative_display_path(relative_path);
            let target_path = move_path
                .as_ref()
                .map_or_else(|| path.clone(), |(_, target)| relative_display_path(target));
            serde_json::json!({
                "action": if move_path.is_some() { "move" } else { "update" },
                "path": path,
                "move_to": move_path.as_ref().map(|(_, target)| relative_display_path(target)),
                "old_line_count": line_count(old_content),
                "new_line_count": line_count(new_content),
                "old_byte_count": old_content.len(),
                "new_byte_count": new_content.len(),
                "unified_diff": render_unified_diff(Some((&relative_display_path(relative_path), old_content)), Some((&target_path, new_content))),
            })
        }
    }
}

pub fn preverify_patch(
    ctx: &ToolContext,
    invocation: ApplyPatchInvocation,
    hunks: Vec<Hunk>,
) -> Result<ApplyPatchAction> {
    let workspace_root = workspace_root(ctx)?;
    let cwd = resolve_cwd(&workspace_root, invocation.cwd.as_deref())?;
    let mut changes = Vec::new();
    let mut pending_files = HashMap::new();

    for hunk in hunks {
        let change = preverify_hunk(&workspace_root, &cwd, hunk, &pending_files)?;
        update_pending_files(&mut pending_files, &change);
        changes.push(change);
    }

    Ok(ApplyPatchAction {
        patch: invocation.patch,
        changes,
    })
}

fn preverify_hunk(
    workspace_root: &Path,
    cwd: &Path,
    hunk: Hunk,
    pending_files: &HashMap<PathBuf, String>,
) -> Result<ApplyPatchFileChange> {
    match hunk {
        Hunk::Add { path, contents } => {
            let (path, relative_path) = resolve_patch_path(workspace_root, cwd, &path)?;
            if path.exists() {
                bail!(
                    "add file target already exists: {}",
                    relative_display_path(&relative_path)
                );
            }
            Ok(ApplyPatchFileChange::Add {
                path,
                relative_path,
                content: contents,
            })
        }
        Hunk::Delete { path } => {
            let (path, relative_path) = resolve_existing_patch_path(workspace_root, cwd, &path)?;
            if !path.is_file() {
                bail!(
                    "delete file target is not a file: {}",
                    relative_display_path(&relative_path)
                );
            }
            let display_path = relative_display_path(&relative_path);
            let old_content = read_utf8_file(&path, &display_path)?;
            Ok(ApplyPatchFileChange::Delete {
                path,
                relative_path,
                old_content,
            })
        }
        Hunk::Update {
            path,
            move_path,
            chunks,
        } => {
            let (path, relative_path) = resolve_patch_path(workspace_root, cwd, &path)?;
            let display_path = relative_display_path(&relative_path);
            let original = if let Some(content) = pending_files.get(&path) {
                content.clone()
            } else {
                let existing_path = path
                    .canonicalize()
                    .with_context(|| format!("path does not exist: {display_path}"))?;
                if !existing_path.starts_with(workspace_root) {
                    bail!("path escapes workspace root: {display_path}");
                }
                if !existing_path.is_file() {
                    bail!("update file target is not a file: {display_path}");
                }
                read_utf8_file(&existing_path, &display_path)?
            };
            let new_content = compute_new_content(&display_path, &original, &chunks)?;
            let move_path = move_path
                .map(|target| resolve_patch_path(workspace_root, cwd, &target))
                .transpose()?;
            if let Some((target, target_relative)) = &move_path
                && target.exists()
            {
                bail!(
                    "move target already exists: {}",
                    relative_display_path(target_relative)
                );
            }
            Ok(ApplyPatchFileChange::Update {
                path,
                relative_path,
                old_content: original,
                new_content,
                move_path,
            })
        }
    }
}

fn update_pending_files(
    pending_files: &mut HashMap<PathBuf, String>,
    change: &ApplyPatchFileChange,
) {
    match change {
        ApplyPatchFileChange::Add { path, content, .. } => {
            pending_files.insert(path.clone(), content.clone());
        }
        ApplyPatchFileChange::Delete { path, .. } => {
            pending_files.remove(path);
        }
        ApplyPatchFileChange::Update {
            path,
            new_content,
            move_path,
            ..
        } => {
            if let Some((target, _)) = move_path {
                pending_files.remove(path);
                pending_files.insert(target.clone(), new_content.clone());
            } else {
                pending_files.insert(path.clone(), new_content.clone());
            }
        }
    }
}

fn line_count(content: &str) -> usize {
    content.lines().count()
}

fn render_unified_diff(old: Option<(&str, &str)>, new: Option<(&str, &str)>) -> String {
    let old_path = old.map_or_else(|| "/dev/null".to_owned(), |(path, _)| format!("a/{path}"));
    let new_path = new.map_or_else(|| "/dev/null".to_owned(), |(path, _)| format!("b/{path}"));
    let old_lines = old.map_or_else(Vec::new, |(_, content)| split_diff_lines(content));
    let new_lines = new.map_or_else(Vec::new, |(_, content)| split_diff_lines(content));

    let mut diff = vec![
        format!("--- {old_path}"),
        format!("+++ {new_path}"),
        format!(
            "@@ -1,{} +1,{} @@",
            old_lines.len().max(1),
            new_lines.len().max(1)
        ),
    ];
    diff.extend(old_lines.iter().map(|line| format!("-{line}")));
    diff.extend(new_lines.iter().map(|line| format!("+{line}")));
    diff.join("\n")
}

fn split_diff_lines(content: &str) -> Vec<&str> {
    if content.is_empty() {
        Vec::new()
    } else {
        content.lines().collect()
    }
}

fn compute_new_content(
    display_path: &str,
    original: &str,
    chunks: &[UpdateFileChunk],
) -> Result<String> {
    let mut lines = split_edit_lines(original);
    let mut replacements = Vec::new();
    let mut line_index = 0;

    for chunk in chunks {
        if let Some(context) = &chunk.change_context {
            let Some(found) = seek_line(&lines, context, line_index) else {
                bail!("failed to locate update context in {display_path}: {context}");
            };
            line_index = found.start + 1;
        }

        let start = if chunk.old_lines.is_empty() {
            if chunk.is_end_of_file {
                lines.len()
            } else {
                line_index.min(lines.len())
            }
        } else {
            let Some(found) =
                seek_sequence(&lines, &chunk.old_lines, line_index, chunk.is_end_of_file)
            else {
                bail!("failed to locate update hunk in {display_path}");
            };
            found.start
        };

        replacements.push((start, chunk.old_lines.len(), chunk.new_lines.clone()));
        line_index = start + chunk.new_lines.len();
    }

    apply_replacements(&mut lines, replacements);
    Ok(join_edit_lines(&lines))
}

fn apply_replacements(lines: &mut Vec<String>, mut replacements: Vec<(usize, usize, Vec<String>)>) {
    replacements.sort_by_key(|(start, _, _)| *start);
    for (start, old_len, new_lines) in replacements.into_iter().rev() {
        lines.splice(start..start + old_len, new_lines);
    }
}

fn resolve_cwd(workspace_root: &Path, cwd: Option<&str>) -> Result<PathBuf> {
    let Some(cwd) = cwd else {
        return Ok(workspace_root.to_path_buf());
    };
    let (resolved, _) = resolve_patch_path(workspace_root, workspace_root, cwd)?;
    let resolved = resolved
        .canonicalize()
        .with_context(|| format!("cwd does not exist: {}", resolved.display()))?;
    if !resolved.is_dir() {
        bail!("cwd is not a directory: {}", resolved.display());
    }
    Ok(resolved)
}

fn resolve_existing_patch_path(
    workspace_root: &Path,
    cwd: &Path,
    raw_path: &str,
) -> Result<(PathBuf, PathBuf)> {
    let (path, _) = resolve_patch_path(workspace_root, cwd, raw_path)?;
    let path = path
        .canonicalize()
        .with_context(|| format!("path does not exist: {raw_path}"))?;
    if !path.starts_with(workspace_root) {
        bail!("path escapes workspace root: {raw_path}");
    }
    let relative = path
        .strip_prefix(workspace_root)
        .map(Path::to_path_buf)
        .map_err(|error| anyhow!(error))?;
    Ok((path, relative))
}

fn resolve_patch_path(
    workspace_root: &Path,
    cwd: &Path,
    raw_path: &str,
) -> Result<(PathBuf, PathBuf)> {
    if raw_path.trim().is_empty() {
        bail!("path must not be empty");
    }
    let input = PathBuf::from(raw_path);
    if input.is_absolute() {
        bail!("path must be relative: {}", input.display());
    }

    let mut relative_to_cwd = PathBuf::new();
    for component in input.components() {
        match component {
            Component::Normal(part) => relative_to_cwd.push(part),
            Component::CurDir => {}
            Component::ParentDir => relative_to_cwd.push(".."),
            Component::RootDir | Component::Prefix(_) => {
                bail!("path must be relative: {}", input.display());
            }
        }
    }

    let candidate = normalize_path(&cwd.join(relative_to_cwd));
    if !candidate.starts_with(workspace_root) {
        bail!("path escapes workspace root: {}", input.display());
    }
    // TODO(approval): for new add/move targets, canonicalize the parent before writing.
    // A symlinked parent inside the workspace can point outside it; once the approval
    // system exists, surface that real target and ask the user whether the write is allowed.
    let relative = candidate
        .strip_prefix(workspace_root)
        .map(Path::to_path_buf)
        .map_err(|error| anyhow!(error))?;
    Ok((candidate, relative))
}

fn normalize_path(path: &Path) -> PathBuf {
    let mut normalized = PathBuf::new();
    for component in path.components() {
        match component {
            Component::Prefix(prefix) => normalized.push(prefix.as_os_str()),
            Component::RootDir => normalized.push(component.as_os_str()),
            Component::CurDir => {}
            Component::ParentDir => {
                normalized.pop();
            }
            Component::Normal(part) => normalized.push(part),
        }
    }
    normalized
}

fn split_edit_lines(content: &str) -> Vec<String> {
    if content.is_empty() {
        return Vec::new();
    }

    let mut lines = content
        .split('\n')
        .map(std::borrow::ToOwned::to_owned)
        .collect::<Vec<_>>();
    if content.ends_with('\n') {
        lines.pop();
    }
    lines
}

fn join_edit_lines(lines: &[String]) -> String {
    let mut content = lines.join("\n");
    content.push('\n');
    content
}

#[cfg(test)]
mod tests {
    use std::fs;

    use tempfile::tempdir;

    use super::compute_new_content;

    #[test]
    fn pure_insert_without_eof_inserts_at_current_context() {
        let original = "fn main() {\n}\n";
        let new_content = compute_new_content(
            "src/lib.rs",
            original,
            &[super::UpdateFileChunk {
                change_context: Some("fn main() {".to_owned()),
                old_lines: Vec::new(),
                new_lines: vec!["    println!(\"hi\");".to_owned()],
                is_end_of_file: false,
            }],
        )
        .expect("content should be computed");

        assert_eq!(new_content, "fn main() {\n    println!(\"hi\");\n}\n");
    }

    #[test]
    fn path_resolution_rejects_workspace_escape() {
        let tempdir = tempdir().expect("tempdir should be created");
        fs::create_dir(tempdir.path().join("src")).expect("dir should be created");

        let error = super::resolve_patch_path(tempdir.path(), &tempdir.path().join("src"), "../..")
            .expect_err("escape should fail");

        assert!(error.to_string().contains("escapes workspace root"));
    }
}
