use anyhow::Result;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ApplyPatchInvocation {
    pub patch: String,
    pub cwd: Option<String>,
}

pub fn parse_invocation(input: &str) -> Result<ApplyPatchInvocation> {
    let trimmed = input.trim();
    if trimmed.starts_with("*** Begin Patch") {
        return Ok(ApplyPatchInvocation {
            patch: trimmed.to_owned(),
            cwd: None,
        });
    }

    parse_heredoc_invocation(trimmed).ok_or_else(|| {
        anyhow::anyhow!(
            "apply_patch input must be patch text or a simple apply_patch heredoc invocation"
        )
    })
}

fn parse_heredoc_invocation(input: &str) -> Option<ApplyPatchInvocation> {
    let (prefix, body_and_marker) = input.split_once('\n')?;
    let (cwd, command) = parse_prefix(prefix)?;
    let marker = heredoc_marker(command)?;
    let end_marker = format!("\n{marker}");
    let body = body_and_marker
        .strip_suffix(&end_marker)
        .or_else(|| body_and_marker.strip_suffix(&format!("{end_marker}\n")))?;

    Some(ApplyPatchInvocation {
        patch: body.trim().to_owned(),
        cwd,
    })
}

fn parse_prefix(prefix: &str) -> Option<(Option<String>, &str)> {
    if contains_shell_control(prefix, &["&&"]) {
        return None;
    }

    if let Some((cd, command)) = prefix.split_once("&&") {
        let dir = cd.trim().strip_prefix("cd ")?.trim();
        if dir.is_empty() {
            return None;
        }
        return Some((Some(unquote(dir).to_owned()), command.trim()));
    }

    Some((None, prefix.trim()))
}

fn heredoc_marker(command: &str) -> Option<String> {
    let command = command.trim();
    if contains_shell_control(command, &[]) {
        return None;
    }
    let rest = command
        .strip_prefix("apply_patch")
        .or_else(|| command.strip_prefix("applypatch"))?
        .trim();
    let marker = rest.strip_prefix("<<")?.trim();
    if marker.is_empty() {
        return None;
    }

    let marker = unquote(marker);
    is_valid_heredoc_marker(marker).then(|| marker.to_owned())
}

fn contains_shell_control(input: &str, allowed: &[&str]) -> bool {
    [";", "|", "`", "$(", "&&"]
        .into_iter()
        .filter(|token| !allowed.contains(token))
        .any(|token| input.contains(token))
}

fn is_valid_heredoc_marker(marker: &str) -> bool {
    !marker.is_empty()
        && marker
            .chars()
            .all(|ch| ch.is_ascii_alphanumeric() || ch == '_' || ch == '-')
}

fn unquote(value: &str) -> &str {
    value
        .strip_prefix('\'')
        .and_then(|inner| inner.strip_suffix('\''))
        .or_else(|| {
            value
                .strip_prefix('"')
                .and_then(|inner| inner.strip_suffix('"'))
        })
        .unwrap_or(value)
}

#[cfg(test)]
mod tests {
    use super::parse_invocation;

    #[test]
    fn parses_direct_patch_text() {
        let patch = "*** Begin Patch\n*** Delete File: old.txt\n*** End Patch";

        let invocation = parse_invocation(patch).expect("direct patch should parse");

        assert_eq!(invocation.patch, patch);
        assert_eq!(invocation.cwd, None);
    }

    #[test]
    fn parses_cd_and_apply_patch_heredoc() {
        let input = "cd src && apply_patch <<'PATCH'\n*** Begin Patch\n*** End Patch\nPATCH";

        let invocation = parse_invocation(input).expect("heredoc should parse");

        assert_eq!(invocation.cwd.as_deref(), Some("src"));
        assert_eq!(invocation.patch, "*** Begin Patch\n*** End Patch");
    }

    #[test]
    fn rejects_complex_shell_invocations() {
        let input = "echo hi; apply_patch <<'PATCH'\n*** Begin Patch\n*** End Patch\nPATCH";

        let error = parse_invocation(input).expect_err("complex shell should be rejected");

        assert!(
            error
                .to_string()
                .contains("simple apply_patch heredoc invocation")
        );
    }

    #[test]
    fn rejects_heredoc_markers_with_extra_shell_text() {
        let input = "apply_patch <<'PATCH' && echo hi\n*** Begin Patch\n*** End Patch\nPATCH";

        let error = parse_invocation(input).expect_err("extra shell should be rejected");

        assert!(
            error
                .to_string()
                .contains("simple apply_patch heredoc invocation")
        );
    }
}
