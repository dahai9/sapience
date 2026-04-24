use std::fs;
use std::path::{Component, Path, PathBuf};

use anyhow::{Context, Result, anyhow, bail};
use ignore::WalkBuilder;

use crate::ToolContext;

pub const SWE_VIEW_WINDOW_SIZE: usize = 100;
pub const SWE_MAX_MATCHES: usize = 50;

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
pub struct SearchMatch {
    pub path: String,
    pub line_number: usize,
    pub line_text: String,
}

pub fn workspace_root(ctx: &ToolContext) -> Result<PathBuf> {
    ctx.workspace_root.canonicalize().with_context(|| {
        format!(
            "failed to resolve workspace root {}",
            ctx.workspace_root.display()
        )
    })
}

pub fn resolve_workspace_path(ctx: &ToolContext, raw_path: &str) -> Result<(PathBuf, PathBuf)> {
    let workspace_root = workspace_root(ctx)?;
    let input = if raw_path.trim().is_empty() {
        PathBuf::from(".")
    } else {
        PathBuf::from(raw_path)
    };

    let candidate = if input.is_absolute() {
        input.clone()
    } else {
        workspace_root.join(&input)
    };
    let resolved = candidate
        .canonicalize()
        .with_context(|| format!("path does not exist: {}", input.display()))?;

    if !resolved.starts_with(&workspace_root) {
        bail!("path escapes workspace root: {}", input.display());
    }

    let relative = resolved
        .strip_prefix(&workspace_root)
        .map(Path::to_path_buf)
        .expect("resolved path should stay within workspace root");

    Ok((resolved, relative))
}

pub fn resolve_new_workspace_path(ctx: &ToolContext, raw_path: &str) -> Result<(PathBuf, PathBuf)> {
    let workspace_root = workspace_root(ctx)?;
    let input = PathBuf::from(raw_path);
    if raw_path.trim().is_empty() {
        bail!("path must not be empty");
    }
    if input.is_absolute() {
        bail!("path must be relative: {}", input.display());
    }

    let mut relative = PathBuf::new();
    for component in input.components() {
        match component {
            Component::Normal(part) => relative.push(part),
            Component::CurDir => {}
            Component::ParentDir => bail!("path escapes workspace root: {}", input.display()),
            Component::RootDir | Component::Prefix(_) => {
                bail!("path must be relative: {}", input.display());
            }
        }
    }

    if relative.as_os_str().is_empty() {
        bail!("path must not resolve to workspace root");
    }

    let parent = relative
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .map_or_else(
            || workspace_root.clone(),
            |parent| workspace_root.join(parent),
        );
    let resolved_parent = parent
        .canonicalize()
        .with_context(|| format!("parent path does not exist: {}", parent.display()))?;
    if !resolved_parent.starts_with(&workspace_root) {
        bail!("path escapes workspace root: {}", input.display());
    }

    Ok((workspace_root.join(&relative), relative))
}

pub fn relative_display_path(relative_path: &Path) -> String {
    if relative_path.as_os_str().is_empty() {
        ".".to_owned()
    } else {
        relative_path.to_string_lossy().replace('\\', "/")
    }
}

pub fn is_utf8_text_file(path: &Path) -> Option<String> {
    fs::read_to_string(path).ok()
}

pub fn read_utf8_file(path: &Path, display_path: &str) -> Result<String> {
    fs::read_to_string(path).with_context(|| format!("failed to read UTF-8 file {display_path}"))
}

pub fn build_walker(root: &Path, recursive: bool) -> ignore::Walk {
    let mut builder = WalkBuilder::new(root);
    builder.hidden(false);
    builder.require_git(false);
    if !recursive {
        builder.max_depth(Some(1));
    }
    builder.build()
}

pub fn collect_matches(
    workspace_root: &Path,
    file_path: &Path,
    query: &str,
    max_results: usize,
    matches: &mut Vec<SearchMatch>,
) -> Result<()> {
    let Some(content) = is_utf8_text_file(file_path) else {
        return Ok(());
    };

    let relative_path = file_path
        .strip_prefix(workspace_root)
        .map(Path::to_path_buf)
        .map_err(|error| anyhow!(error))?;
    let rendered_path = relative_display_path(&relative_path);

    for (line_index, line) in content.lines().enumerate() {
        if line.contains(query) {
            matches.push(SearchMatch {
                path: rendered_path.clone(),
                line_number: line_index + 1,
                line_text: line.to_owned(),
            });

            if matches.len() >= max_results {
                break;
            }
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use std::fs;

    use tempfile::tempdir;

    use super::{relative_display_path, resolve_new_workspace_path, resolve_workspace_path};
    use crate::ToolContext;

    #[test]
    fn resolve_workspace_path_accepts_absolute_paths_inside_workspace() {
        let tempdir = tempdir().expect("tempdir should be created");
        let root = tempdir.path();
        fs::create_dir(root.join("src")).expect("src dir should be created");
        fs::write(root.join("src/lib.rs"), "fn demo() {}\n").expect("file should be written");
        let absolute_path = root.join("src/lib.rs");

        let (_resolved, relative_path) = resolve_workspace_path(
            &ToolContext::new(root.to_path_buf()),
            &absolute_path.display().to_string(),
        )
        .expect("workspace-local absolute path should resolve");

        assert_eq!(relative_display_path(&relative_path), "src/lib.rs");
    }

    #[test]
    fn resolve_workspace_path_rejects_absolute_paths_outside_workspace() {
        let workspace = tempdir().expect("workspace tempdir should be created");
        let outside = tempdir().expect("outside tempdir should be created");
        fs::write(outside.path().join("secret.txt"), "secret\n").expect("file should be written");
        let absolute_path = outside.path().join("secret.txt");

        let error = resolve_workspace_path(
            &ToolContext::new(workspace.path().to_path_buf()),
            &absolute_path.display().to_string(),
        )
        .expect_err("outside absolute path should be rejected");

        assert!(error.to_string().contains("escapes workspace root"));
    }

    #[test]
    fn resolve_new_workspace_path_accepts_new_leaf_inside_existing_parent() {
        let workspace = tempdir().expect("workspace tempdir should be created");
        fs::create_dir(workspace.path().join("src")).expect("src dir should be created");

        let (_resolved, relative_path) = resolve_new_workspace_path(
            &ToolContext::new(workspace.path().to_path_buf()),
            "src/new.rs",
        )
        .expect("new workspace-local path should resolve");

        assert_eq!(relative_display_path(&relative_path), "src/new.rs");
    }

    #[test]
    fn resolve_new_workspace_path_rejects_parent_escape() {
        let workspace = tempdir().expect("workspace tempdir should be created");

        let error =
            resolve_new_workspace_path(&ToolContext::new(workspace.path().to_path_buf()), "../x")
                .expect_err("parent traversal should be rejected");

        assert!(error.to_string().contains("escapes workspace root"));
    }
}
