#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum MatchKind {
    Exact,
    TrimEnd,
    Trim,
    Normalized,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SequenceMatch {
    pub start: usize,
    pub kind: MatchKind,
}

pub fn seek_sequence(
    lines: &[String],
    needle: &[String],
    start: usize,
    end_of_file: bool,
) -> Option<SequenceMatch> {
    if needle.is_empty() {
        return Some(SequenceMatch {
            start: start.min(lines.len()),
            kind: MatchKind::Exact,
        });
    }
    if needle.len() > lines.len() {
        return None;
    }

    let range = candidate_positions(lines.len(), needle.len(), start, end_of_file);
    [
        MatchKind::Exact,
        MatchKind::TrimEnd,
        MatchKind::Trim,
        MatchKind::Normalized,
    ]
    .into_iter()
    .find_map(|kind| {
        range.iter().copied().find_map(|position| {
            sequence_matches(&lines[position..position + needle.len()], needle, kind).then_some(
                SequenceMatch {
                    start: position,
                    kind,
                },
            )
        })
    })
}

pub fn seek_line(lines: &[String], needle: &str, start: usize) -> Option<SequenceMatch> {
    seek_sequence(lines, &[needle.to_owned()], start, false)
}

fn candidate_positions(
    haystack_len: usize,
    needle_len: usize,
    start: usize,
    end_of_file: bool,
) -> Vec<usize> {
    let max_start = haystack_len - needle_len;
    if end_of_file {
        let eof_start = max_start;
        let mut positions = vec![eof_start];
        positions
            .extend((start.min(max_start)..=max_start).filter(|position| *position != eof_start));
        return positions;
    }

    (start.min(max_start)..=max_start).collect()
}

fn sequence_matches(candidate: &[String], needle: &[String], kind: MatchKind) -> bool {
    candidate
        .iter()
        .zip(needle)
        .all(|(candidate, needle)| line_matches(candidate, needle, kind))
}

fn line_matches(candidate: &str, needle: &str, kind: MatchKind) -> bool {
    match kind {
        MatchKind::Exact => candidate == needle,
        MatchKind::TrimEnd => candidate.trim_end() == needle.trim_end(),
        MatchKind::Trim => candidate.trim() == needle.trim(),
        MatchKind::Normalized => normalize(candidate).trim() == normalize(needle).trim(),
    }
}

fn normalize(input: &str) -> String {
    input
        .chars()
        .map(|ch| match ch {
            '\u{00a0}' => ' ',
            '\u{2018}' | '\u{2019}' => '\'',
            '\u{201c}' | '\u{201d}' => '"',
            '\u{2013}' | '\u{2014}' => '-',
            _ => ch,
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::{MatchKind, seek_sequence};

    #[test]
    fn matches_with_unicode_normalization() {
        let lines = vec!["println!(\"old\");".to_owned()];
        let needle = vec!["println!(“old”);".to_owned()];

        let found = seek_sequence(&lines, &needle, 0, false).expect("line should match");

        assert_eq!(found.start, 0);
        assert_eq!(found.kind, MatchKind::Normalized);
    }

    #[test]
    fn eof_search_prefers_file_end() {
        let lines = vec![
            "target".to_owned(),
            "middle".to_owned(),
            "target".to_owned(),
        ];
        let needle = vec!["target".to_owned()];

        let found = seek_sequence(&lines, &needle, 0, true).expect("line should match");

        assert_eq!(found.start, 2);
    }
}
