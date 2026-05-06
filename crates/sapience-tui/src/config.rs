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
    fn resolve_base_instruction(&self) -> Result<String> {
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

    fn base_instruction_from_config_dir(&self, config_dir: &Path) -> Result<String> {
        let path = self.base_instruction_path_from_config_dir(config_dir);
        let raw = fs::read_to_string(&path).with_context(|| {
            format!("failed to read runtime.base_instruction {}", path.display())
        })?;
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            anyhow::bail!("runtime.base_instruction must point to a non-empty file");
        }
        Ok(trimmed.to_owned())
    }

    fn base_instruction_path_from_config_dir(&self, config_dir: &Path) -> PathBuf {
        let path = self
            .base_instruction
            .clone()
            .unwrap_or_else(default_base_instruction_path);
        if path.is_absolute() {
            path
        } else {
            config_dir.join(path)
        }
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

fn default_base_instruction_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../sapience-runtime/prompt/prompt5.5.md")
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
            base_instruction: Some(base_instruction),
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
