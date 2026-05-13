//! Configuration loading and runtime construction.
//!
//! Adapted from `sapience-cli/src/config.rs`.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use sapience_model::{
    AnthropicConfig, AnthropicModelClient, ModelClient, OpenAiConfig, OpenAiModelClient,
};
use sapience_runtime::self_update::{
    CandidateUpdateCommand, CommandPlan, DEFAULT_ATTEMPT_LEDGER_PATH, DEFAULT_CHANGELOG_PATH,
    ExternalSweBenchHarnessPlan, SelfUpdateOrchestratorOptions,
};
use sapience_runtime::{Runtime, RuntimeOptions};
use sapience_tools::{
    ToolRegistry, register_codex_edit_tools, register_codex_read_tools, register_shell_tools,
    register_swe_edit_tools, register_swe_read_tools,
};
use serde::Deserialize;

const CONFIG_DIR_NAME: &str = ".minicodex";
const CONFIG_FILE_NAME: &str = "config.toml";

/// Top-level application configuration.
#[derive(Clone, Debug, Default, Eq, PartialEq, Deserialize)]
pub struct AppConfig {
    #[serde(default)]
    pub model: ModelConfig,
    #[serde(default)]
    pub runtime: RuntimeFileConfig,
    #[serde(default)]
    pub tools: ToolsConfig,
    #[serde(default)]
    pub self_update: SelfUpdateFileConfig,
    #[serde(default)]
    pub openai: OpenAiFileConfig,
    #[serde(default)]
    pub anthropic: AnthropicFileConfig,
}

impl AppConfig {
    /// Loads configuration from `~/.minicodex/config.toml` if present and applies env overrides.
    pub fn load() -> Result<Self> {
        let home_dir = env::var_os("HOME")
            .map(PathBuf::from)
            .context("HOME is not set, cannot locate ~/.minicodex/config.toml")?;
        Self::load_from_home_dir(&home_dir)
    }

    fn load_from_home_dir(home_dir: &Path) -> Result<Self> {
        let config_path = config_path_from(home_dir);
        let mut config = if config_path.is_file() {
            let content = fs::read_to_string(&config_path)
                .with_context(|| format!("failed to read {}", config_path.display()))?;
            toml::from_str(&content)
                .with_context(|| format!("failed to parse {}", config_path.display()))?
        } else {
            Self::default()
        };

        config.openai.apply_env_overrides();
        config.anthropic.apply_env_overrides();
        if config.model.provider.is_none() && config.openai.api_key.is_some() {
            config.model.provider = Some(ModelProvider::OpenAi);
        }
        if config.model.provider.is_none() && config.anthropic.api_key.is_some() {
            config.model.provider = Some(ModelProvider::Anthropic);
        }
        config.validate()?;
        Ok(config)
    }

    fn validate(&self) -> Result<()> {
        let provider = self.model.provider.ok_or_else(|| {
            anyhow::anyhow!(
                "model.provider must be set to \"openai\" or \"anthropic\", \
                 or OPENAI_API_KEY / ANTHROPIC_API_KEY must be provided"
            )
        })?;
        self.runtime.validate()?;
        self.self_update.validate()?;
        match provider {
            ModelProvider::OpenAi => {
                self.openai.clone().resolve().validate()?;
            }
            ModelProvider::Anthropic => {
                self.anthropic.clone().resolve().validate()?;
            }
        }
        Ok(())
    }
}

/// Model selection settings.
#[derive(Clone, Debug, Default, Eq, PartialEq, Deserialize)]
pub struct ModelConfig {
    pub provider: Option<ModelProvider>,
}

/// Runtime behavior settings.
#[derive(Clone, Debug, Default, Eq, PartialEq, Deserialize)]
pub struct RuntimeFileConfig {
    #[serde(default)]
    pub base_instruction: Option<PathBuf>,
    #[serde(default)]
    pub log_request: bool,
    #[serde(default)]
    pub request_log_path: Option<PathBuf>,
    #[serde(default)]
    pub max_model_iterations: Option<usize>,
}

impl RuntimeFileConfig {
    fn resolve_base_instruction(&self) -> Result<Option<String>> {
        let home_dir = env::var_os("HOME")
            .map(PathBuf::from)
            .context("HOME is not set, cannot resolve runtime.base_instruction")?;
        self.base_instruction_from_config_dir(&config_dir_from(&home_dir))
    }

    fn resolve_request_log_path(&self) -> Result<Option<PathBuf>> {
        if !self.log_request {
            return Ok(None);
        }
        let home_dir = env::var_os("HOME")
            .map(PathBuf::from)
            .context("HOME is not set, cannot resolve runtime.request_log_path")?;
        Ok(self.request_log_path_from_config_dir(&config_dir_from(&home_dir)))
    }

    fn base_instruction_from_config_dir(&self, config_dir: &Path) -> Result<Option<String>> {
        let Some(path) = self.base_instruction_path_from_config_dir(config_dir) else {
            return Ok(None);
        };
        let raw = fs::read_to_string(&path).with_context(|| {
            format!("failed to read runtime.base_instruction {}", path.display())
        })?;
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            anyhow::bail!("runtime.base_instruction must point to a non-empty file");
        }
        Ok(Some(trimmed.to_owned()))
    }

    fn base_instruction_path_from_config_dir(&self, config_dir: &Path) -> Option<PathBuf> {
        self.base_instruction.clone().map(|path| {
            if path.is_absolute() {
                path
            } else {
                config_dir.join(path)
            }
        })
    }

    fn request_log_path_from_config_dir(&self, config_dir: &Path) -> Option<PathBuf> {
        if !self.log_request {
            return None;
        }
        let path = self
            .request_log_path
            .clone()
            .unwrap_or_else(default_request_log_path);
        Some(if path.is_absolute() {
            path
        } else {
            config_dir.join(path)
        })
    }

    fn validate(&self) -> Result<()> {
        if self
            .base_instruction
            .as_ref()
            .is_some_and(|path| path.as_os_str().is_empty())
        {
            anyhow::bail!("runtime.base_instruction must not be empty");
        }
        if self.log_request
            && self
                .request_log_path
                .as_ref()
                .is_some_and(|path| path.as_os_str().is_empty())
        {
            anyhow::bail!("runtime.request_log_path must not be empty");
        }
        if self.max_model_iterations == Some(0) {
            anyhow::bail!("runtime.max_model_iterations must be greater than 0");
        }
        Ok(())
    }
}

/// Self-update settings shared by TUI workflow commands.
#[allow(clippy::struct_excessive_bools)]
#[derive(Clone, Debug, Eq, PartialEq, Deserialize)]
pub struct SelfUpdateFileConfig {
    #[serde(default)]
    pub candidate_commands: Vec<String>,
    #[serde(default)]
    pub candidate_mode: SelfUpdateCandidateMode,
    #[serde(default)]
    pub auto_idle_watch: bool,
    #[serde(default = "default_true")]
    pub run_swe_smoke: bool,
    #[serde(default = "default_true")]
    pub rollback_on_reject: bool,
    #[serde(default)]
    pub commit_on_accept: bool,
    #[serde(default = "default_max_candidate_attempts")]
    pub max_candidate_attempts: usize,
    #[serde(default = "default_idle_watch_interval_seconds")]
    pub idle_watch_interval_seconds: u64,
    #[serde(default = "default_idle_min_seconds")]
    pub idle_min_seconds: u64,
    #[serde(default = "default_idle_max_runs_per_window")]
    pub idle_max_runs_per_window: u32,
    #[serde(default)]
    pub require_clean_worktree: bool,
    #[serde(default = "default_self_update_changelog_path")]
    pub changelog_path: PathBuf,
    #[serde(default = "default_self_update_attempt_ledger_path")]
    pub attempt_ledger_path: PathBuf,
    #[serde(default)]
    pub external_swe_bench: ExternalSweBenchFileConfig,
}

impl Default for SelfUpdateFileConfig {
    fn default() -> Self {
        Self {
            candidate_commands: Vec::new(),
            candidate_mode: SelfUpdateCandidateMode::default(),
            auto_idle_watch: false,
            run_swe_smoke: true,
            rollback_on_reject: true,
            commit_on_accept: false,
            max_candidate_attempts: default_max_candidate_attempts(),
            idle_watch_interval_seconds: default_idle_watch_interval_seconds(),
            idle_min_seconds: default_idle_min_seconds(),
            idle_max_runs_per_window: default_idle_max_runs_per_window(),
            require_clean_worktree: false,
            changelog_path: default_self_update_changelog_path(),
            attempt_ledger_path: default_self_update_attempt_ledger_path(),
            external_swe_bench: ExternalSweBenchFileConfig::default(),
        }
    }
}

impl SelfUpdateFileConfig {
    fn validate(&self) -> Result<()> {
        if self
            .candidate_commands
            .iter()
            .any(|command| command.trim().is_empty())
        {
            anyhow::bail!("self_update.candidate_commands must not contain empty commands");
        }
        if self.candidate_mode == SelfUpdateCandidateMode::Commands
            && self.candidate_commands.is_empty()
        {
            anyhow::bail!("self_update.candidate_mode = \"commands\" requires candidate_commands");
        }
        if self.max_candidate_attempts == 0 {
            anyhow::bail!("self_update.max_candidate_attempts must be greater than 0");
        }
        if self.idle_watch_interval_seconds == 0 {
            anyhow::bail!("self_update.idle_watch_interval_seconds must be greater than 0");
        }
        if self.idle_min_seconds == 0 {
            anyhow::bail!("self_update.idle_min_seconds must be greater than 0");
        }
        if self.idle_max_runs_per_window == 0 {
            anyhow::bail!("self_update.idle_max_runs_per_window must be greater than 0");
        }
        if self.changelog_path.as_os_str().is_empty() {
            anyhow::bail!("self_update.changelog_path must not be empty");
        }
        if self.attempt_ledger_path.as_os_str().is_empty() {
            anyhow::bail!("self_update.attempt_ledger_path must not be empty");
        }
        self.external_swe_bench.validate()
    }

    /// Builds orchestrator options for model-turn candidate mode.
    #[must_use]
    pub fn orchestrator_options(&self) -> SelfUpdateOrchestratorOptions {
        SelfUpdateOrchestratorOptions {
            candidate_commands: if self.candidate_mode == SelfUpdateCandidateMode::Commands {
                self.candidate_update_commands()
            } else {
                Vec::new()
            },
            run_swe_smoke: self.run_swe_smoke,
            commit_on_accept: self.commit_on_accept,
            rollback_on_reject: self.rollback_on_reject,
            changelog_path: self.changelog_path.clone(),
            attempt_ledger_path: self.attempt_ledger_path.clone(),
            commit_message: Some("self-update-accepted-change".to_owned()),
            max_candidate_attempts: self.max_candidate_attempts,
            external_swe_bench: self.external_swe_bench.plan(),
            ..SelfUpdateOrchestratorOptions::default()
        }
    }

    /// Converts configured shell commands into sandbox-aware candidate commands.
    #[must_use]
    pub fn candidate_update_commands(&self) -> Vec<CandidateUpdateCommand> {
        self.candidate_commands
            .iter()
            .map(|command| {
                CandidateUpdateCommand::new(CommandPlan::exec(
                    "configured candidate update command",
                    command.clone(),
                    600_000,
                ))
            })
            .collect()
    }
}

/// Candidate implementation source used by TUI self-update runs.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Deserialize)]
pub enum SelfUpdateCandidateMode {
    #[serde(rename = "model")]
    #[default]
    Model,
    #[serde(rename = "commands")]
    Commands,
}

/// External SWE-bench harness configuration for self-update verification.
#[derive(Clone, Debug, Default, Eq, PartialEq, Deserialize)]
pub struct ExternalSweBenchFileConfig {
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub baseline_command: Option<String>,
    #[serde(default)]
    pub candidate_command: Option<String>,
    #[serde(default)]
    pub artifact_dir: Option<PathBuf>,
    #[serde(default)]
    pub baseline_report_path: Option<PathBuf>,
    #[serde(default)]
    pub candidate_report_path: Option<PathBuf>,
}

impl ExternalSweBenchFileConfig {
    fn validate(&self) -> Result<()> {
        let any_required = self.name.is_some()
            || self.baseline_command.is_some()
            || self.candidate_command.is_some()
            || self.artifact_dir.is_some();
        let any_report =
            self.baseline_report_path.is_some() || self.candidate_report_path.is_some();
        if !any_required && !any_report {
            return Ok(());
        }
        if self.name.as_deref().is_none_or(str::is_empty)
            || self.baseline_command.as_deref().is_none_or(str::is_empty)
            || self.candidate_command.as_deref().is_none_or(str::is_empty)
            || self.artifact_dir.is_none()
        {
            anyhow::bail!(
                "self_update.external_swe_bench requires name, baseline_command, candidate_command, and artifact_dir"
            );
        }
        if self.baseline_report_path.is_some() != self.candidate_report_path.is_some() {
            anyhow::bail!(
                "self_update.external_swe_bench official report mode requires both baseline_report_path and candidate_report_path"
            );
        }
        Ok(())
    }

    /// Converts file-backed configuration into a runtime harness plan.
    #[must_use]
    pub fn plan(&self) -> Option<ExternalSweBenchHarnessPlan> {
        let name = self.name.as_ref()?;
        let baseline_command = self.baseline_command.as_ref()?;
        let candidate_command = self.candidate_command.as_ref()?;
        let artifact_dir = self.artifact_dir.as_ref()?;
        let mut plan = ExternalSweBenchHarnessPlan::new(
            name.clone(),
            CommandPlan::exec(
                format!("{name} baseline external SWE-bench"),
                baseline_command.clone(),
                600_000,
            ),
            CommandPlan::exec(
                format!("{name} candidate external SWE-bench"),
                candidate_command.clone(),
                600_000,
            ),
        )
        .with_artifact_dir(artifact_dir.clone());
        if let (Some(baseline_report), Some(candidate_report)) =
            (&self.baseline_report_path, &self.candidate_report_path)
        {
            plan =
                plan.with_official_report_paths(baseline_report.clone(), candidate_report.clone());
        }
        Some(plan)
    }
}

/// Tool selection settings.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Deserialize)]
pub struct ToolsConfig {
    #[serde(default)]
    pub toolset: Toolset,
}

/// Supported built-in toolsets.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Deserialize)]
pub enum Toolset {
    #[serde(rename = "swe", alias = "swe_agent", alias = "swe-agent")]
    #[default]
    Swe,
    #[serde(rename = "codex")]
    Codex,
}

/// Supported model providers.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Deserialize)]
pub enum ModelProvider {
    #[serde(rename = "openai", alias = "open_ai")]
    OpenAi,
    #[serde(rename = "anthropic")]
    Anthropic,
}

/// File-backed configuration for the `OpenAI` provider.
#[derive(Clone, Debug, Eq, PartialEq, Deserialize)]
pub struct OpenAiFileConfig {
    #[serde(default)]
    pub api_key: Option<String>,
    #[serde(default = "default_openai_model")]
    pub model: String,
    #[serde(default = "default_openai_base_url")]
    pub base_url: String,
    #[serde(default)]
    pub reasoning_effort: Option<String>,
    #[serde(default)]
    pub text_verbosity: Option<String>,
}

impl Default for OpenAiFileConfig {
    fn default() -> Self {
        Self {
            api_key: None,
            model: default_openai_model(),
            base_url: default_openai_base_url(),
            reasoning_effort: None,
            text_verbosity: None,
        }
    }
}

impl OpenAiFileConfig {
    fn apply_env_overrides(&mut self) {
        let mut config = OpenAiConfig::with_defaults();
        if let Some(api_key) = &self.api_key {
            config.api_key.clone_from(api_key);
        }
        config.model.clone_from(&self.model);
        config.base_url.clone_from(&self.base_url);
        config.reasoning_effort.clone_from(&self.reasoning_effort);
        config.text_verbosity.clone_from(&self.text_verbosity);
        let _ = config.apply_env_overrides();

        self.api_key = if config.api_key.is_empty() {
            None
        } else {
            Some(config.api_key)
        };
        self.model = config.model;
        self.base_url = config.base_url;
        self.reasoning_effort = config.reasoning_effort;
        self.text_verbosity = config.text_verbosity;
    }

    fn resolve(self) -> OpenAiConfig {
        let mut config = OpenAiConfig::with_defaults();
        if let Some(api_key) = self.api_key {
            config.api_key = api_key;
        }
        config.model = self.model;
        config.base_url = self.base_url;
        config.reasoning_effort = self.reasoning_effort;
        config.text_verbosity = self.text_verbosity;
        config
    }
}

/// File-backed configuration for the Anthropic provider.
#[derive(Clone, Debug, Eq, PartialEq, Deserialize)]
pub struct AnthropicFileConfig {
    #[serde(default)]
    pub api_key: Option<String>,
    #[serde(default = "default_anthropic_model")]
    pub model: String,
    #[serde(default = "default_anthropic_base_url")]
    pub base_url: String,
}

impl Default for AnthropicFileConfig {
    fn default() -> Self {
        Self {
            api_key: None,
            model: default_anthropic_model(),
            base_url: default_anthropic_base_url(),
        }
    }
}

impl AnthropicFileConfig {
    fn apply_env_overrides(&mut self) {
        let mut config = AnthropicConfig::with_defaults();
        if let Some(api_key) = &self.api_key {
            config.api_key.clone_from(api_key);
        }
        config.model.clone_from(&self.model);
        config.base_url.clone_from(&self.base_url);
        let _ = config.apply_env_overrides();

        self.api_key = if config.api_key.is_empty() {
            None
        } else {
            Some(config.api_key)
        };
        self.model = config.model;
        self.base_url = config.base_url;
    }

    fn resolve(self) -> AnthropicConfig {
        let mut config = AnthropicConfig::with_defaults();
        if let Some(api_key) = self.api_key {
            config.api_key = api_key;
        }
        config.model = self.model;
        config.base_url = self.base_url;
        config
    }
}

fn default_openai_model() -> String {
    OpenAiConfig::with_defaults().model
}

fn default_openai_base_url() -> String {
    OpenAiConfig::with_defaults().base_url
}

fn default_anthropic_model() -> String {
    AnthropicConfig::with_defaults().model
}

fn default_anthropic_base_url() -> String {
    AnthropicConfig::with_defaults().base_url
}

fn default_request_log_path() -> PathBuf {
    PathBuf::from("requests.jsonl")
}

const fn default_true() -> bool {
    true
}

const fn default_max_candidate_attempts() -> usize {
    1
}

const fn default_idle_watch_interval_seconds() -> u64 {
    30
}

const fn default_idle_min_seconds() -> u64 {
    60
}

const fn default_idle_max_runs_per_window() -> u32 {
    1
}

fn default_self_update_changelog_path() -> PathBuf {
    PathBuf::from(DEFAULT_CHANGELOG_PATH)
}

fn default_self_update_attempt_ledger_path() -> PathBuf {
    PathBuf::from(DEFAULT_ATTEMPT_LEDGER_PATH)
}

fn config_dir_from(home_dir: &Path) -> PathBuf {
    home_dir.join(CONFIG_DIR_NAME)
}

fn config_path_from(home_dir: &Path) -> PathBuf {
    config_dir_from(home_dir).join(CONFIG_FILE_NAME)
}

/// Builds the runtime from configuration.
pub fn build_runtime(
    workspace_root: PathBuf,
    max_model_iterations: Option<usize>,
) -> Result<Runtime<Box<dyn ModelClient>>> {
    let config = AppConfig::load()?;
    let tool_registry = build_tool_registry(config.tools.toolset);
    let base_instruction = config.runtime.resolve_base_instruction()?;
    let request_log_path = config.runtime.resolve_request_log_path()?;
    let model_client: Box<dyn ModelClient> = match config
        .model
        .provider
        .expect("validated config should always contain a provider")
    {
        ModelProvider::OpenAi => Box::new(OpenAiModelClient::new(config.openai.resolve())?),
        ModelProvider::Anthropic => {
            Box::new(AnthropicModelClient::new(config.anthropic.resolve())?)
        }
    };

    Ok(Runtime::new_with_options(
        model_client,
        tool_registry,
        workspace_root,
        RuntimeOptions {
            base_instruction,
            request_log_path,
            max_model_iterations: max_model_iterations.or(config.runtime.max_model_iterations),
        },
    ))
}

fn build_tool_registry(toolset: Toolset) -> ToolRegistry {
    let mut tool_registry = ToolRegistry::new();
    match toolset {
        Toolset::Codex => {
            register_codex_read_tools(&mut tool_registry);
            register_codex_edit_tools(&mut tool_registry);
        }
        Toolset::Swe => {
            register_swe_read_tools(&mut tool_registry);
            register_swe_edit_tools(&mut tool_registry);
        }
    }
    register_shell_tools(&mut tool_registry);
    tool_registry
}

#[cfg(test)]
mod tests {
    use super::{
        AppConfig, DEFAULT_ATTEMPT_LEDGER_PATH, DEFAULT_CHANGELOG_PATH, SelfUpdateCandidateMode,
    };

    #[test]
    fn self_update_config_defaults_match_runtime_paths() {
        let config = AppConfig::default();

        assert_eq!(
            config.self_update.candidate_mode,
            SelfUpdateCandidateMode::Model
        );
        assert!(!config.self_update.auto_idle_watch);
        assert!(config.self_update.run_swe_smoke);
        assert!(config.self_update.rollback_on_reject);
        assert!(!config.self_update.commit_on_accept);
        assert_eq!(config.self_update.idle_min_seconds, 60);
        assert_eq!(config.self_update.idle_max_runs_per_window, 1);
        assert_eq!(
            config.self_update.changelog_path,
            std::path::PathBuf::from(DEFAULT_CHANGELOG_PATH)
        );
        assert_eq!(
            config.self_update.attempt_ledger_path,
            std::path::PathBuf::from(DEFAULT_ATTEMPT_LEDGER_PATH)
        );
    }

    #[test]
    fn command_candidate_mode_requires_candidate_commands() {
        let mut config = AppConfig::default();
        config.self_update.candidate_mode = SelfUpdateCandidateMode::Commands;

        let error = config
            .self_update
            .validate()
            .expect_err("command mode should require commands");

        assert!(error.to_string().contains("requires candidate_commands"));
    }
}
