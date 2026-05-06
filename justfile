set positional-arguments

default:
    @just --list

fmt:
    cargo fmt --all

fmt-check:
    cargo fmt --all --check

check:
    cargo check --workspace --all-targets

clippy:
    cargo clippy --workspace --all-targets -- -D warnings

test:
    cargo test --workspace

deny:
    cargo deny check

run *args:
    cargo run -p sapience-cli -- {{args}}

swe-smoke:
    scripts/swe-smoke.sh

ci: fmt-check check clippy test deny
