use std::path::Path;

use crate::ToolContext;

pub(super) fn context(root: &Path) -> ToolContext {
    ToolContext::new(root.to_path_buf())
}
