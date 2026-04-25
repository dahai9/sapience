use anyhow::{Result, bail};

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum Hunk {
    Add {
        path: String,
        contents: String,
    },
    Delete {
        path: String,
    },
    Update {
        path: String,
        move_path: Option<String>,
        chunks: Vec<UpdateFileChunk>,
    },
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct UpdateFileChunk {
    pub change_context: Option<String>,
    pub old_lines: Vec<String>,
    pub new_lines: Vec<String>,
    pub is_end_of_file: bool,
}

pub fn parse_patch_lenient(input: &str) -> Result<Vec<Hunk>> {
    parse_patch_strict(input).or_else(|_| {
        let stripped = strip_heredoc(input)?;
        parse_patch_strict(stripped)
    })
}

fn parse_patch_strict(input: &str) -> Result<Vec<Hunk>> {
    let lines = input.lines().collect::<Vec<_>>();
    if lines.first() != Some(&"*** Begin Patch") {
        bail!("apply_patch input must start with *** Begin Patch");
    }
    if lines.last() != Some(&"*** End Patch") {
        bail!("apply_patch input must end with *** End Patch");
    }

    let mut parser = Parser {
        lines: &lines,
        index: 1,
        end: lines.len() - 1,
    };
    parser.parse_hunks()
}

fn strip_heredoc(input: &str) -> Result<&str> {
    let begin = input
        .find("*** Begin Patch")
        .ok_or_else(|| anyhow::anyhow!("missing *** Begin Patch"))?;
    let end_marker = "*** End Patch";
    let end = input
        .rfind(end_marker)
        .ok_or_else(|| anyhow::anyhow!("missing *** End Patch"))?
        + end_marker.len();
    Ok(&input[begin..end])
}

struct Parser<'a> {
    lines: &'a [&'a str],
    index: usize,
    end: usize,
}

impl Parser<'_> {
    fn parse_hunks(&mut self) -> Result<Vec<Hunk>> {
        let mut hunks = Vec::new();
        while self.index < self.end {
            let line = self.lines[self.index];
            if let Some(path) = line.strip_prefix("*** Add File: ") {
                hunks.push(self.parse_add_file(path)?);
            } else if let Some(path) = line.strip_prefix("*** Delete File: ") {
                hunks.push(Hunk::Delete {
                    path: path.to_owned(),
                });
                self.index += 1;
            } else if let Some(path) = line.strip_prefix("*** Update File: ") {
                hunks.push(self.parse_update_file(path)?);
            } else {
                bail!("unsupported patch operation: {line}");
            }
        }
        Ok(hunks)
    }

    fn parse_add_file(&mut self, path: &str) -> Result<Hunk> {
        self.index += 1;
        let mut lines = Vec::new();
        while self.index < self.end && !is_file_operation_header(self.lines[self.index]) {
            let Some(content) = self.lines[self.index].strip_prefix('+') else {
                bail!("add file lines must start with +");
            };
            lines.push(content);
            self.index += 1;
        }

        Ok(Hunk::Add {
            path: path.to_owned(),
            contents: render_lines(lines),
        })
    }

    fn parse_update_file(&mut self, path: &str) -> Result<Hunk> {
        self.index += 1;
        let mut move_path = None;
        if self.index < self.end
            && let Some(target) = self.lines[self.index].strip_prefix("*** Move to: ")
        {
            move_path = Some(target.to_owned());
            self.index += 1;
        }

        let mut chunks = Vec::new();
        while self.index < self.end && !is_file_operation_header(self.lines[self.index]) {
            chunks.push(self.parse_update_chunk()?);
        }
        if chunks.is_empty() {
            bail!("update file requires at least one chunk");
        }

        Ok(Hunk::Update {
            path: path.to_owned(),
            move_path,
            chunks,
        })
    }

    fn parse_update_chunk(&mut self) -> Result<UpdateFileChunk> {
        let header = self.lines[self.index];
        let Some(context) = header.strip_prefix("@@") else {
            bail!("update chunks must start with @@");
        };
        let trimmed_context = context.trim();
        let change_context = (!trimmed_context.is_empty()).then(|| trimmed_context.to_owned());
        self.index += 1;

        let mut old_lines = Vec::new();
        let mut new_lines = Vec::new();
        let mut is_end_of_file = false;
        while self.index < self.end
            && !self.lines[self.index].starts_with("@@")
            && !is_file_operation_header(self.lines[self.index])
        {
            match self.lines[self.index] {
                "*** End of File" => {
                    is_end_of_file = true;
                }
                line => {
                    if line.is_empty() {
                        bail!("update chunk lines must start with space, -, or +");
                    }
                    let (prefix, text) = line.split_at(1);
                    match prefix {
                        " " => {
                            old_lines.push(text.to_owned());
                            new_lines.push(text.to_owned());
                        }
                        "-" => old_lines.push(text.to_owned()),
                        "+" => new_lines.push(text.to_owned()),
                        _ => bail!("update chunk lines must start with space, -, or +"),
                    }
                }
            }
            self.index += 1;
        }

        Ok(UpdateFileChunk {
            change_context,
            old_lines,
            new_lines,
            is_end_of_file,
        })
    }
}

fn is_file_operation_header(line: &str) -> bool {
    line.starts_with("*** Add File: ")
        || line.starts_with("*** Delete File: ")
        || line.starts_with("*** Update File: ")
}

fn render_lines(lines: Vec<&str>) -> String {
    if lines.is_empty() {
        String::new()
    } else {
        format!("{}\n", lines.join("\n"))
    }
}

#[cfg(test)]
mod tests {
    use super::{Hunk, parse_patch_lenient};

    #[test]
    fn parses_update_context_and_eof() {
        let patch = "*** Begin Patch\n*** Update File: src/lib.rs\n@@ fn main()\n-old\n+new\n*** End of File\n*** End Patch";

        let hunks = parse_patch_lenient(patch).expect("patch should parse");

        let Hunk::Update { chunks, .. } = &hunks[0] else {
            panic!("expected update file");
        };
        assert_eq!(chunks[0].change_context.as_deref(), Some("fn main()"));
        assert_eq!(chunks[0].old_lines, vec!["old"]);
        assert_eq!(chunks[0].new_lines, vec!["new"]);
        assert!(chunks[0].is_end_of_file);
    }

    #[test]
    fn lenient_mode_strips_heredoc_wrapping() {
        let patch = "<<'PATCH'\n*** Begin Patch\n*** Delete File: old.txt\n*** End Patch\nPATCH";

        let hunks = parse_patch_lenient(patch).expect("patch should parse");

        assert_eq!(
            hunks,
            vec![Hunk::Delete {
                path: "old.txt".to_owned()
            }]
        );
    }
}
