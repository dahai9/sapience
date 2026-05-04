use std::env;
use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use sapience_model::{AnthropicConfig, OpenAiConfig};
use serde::Deserialize;

pub const CONFIG_DIR_NAME: &str = ".minicodex";
pub const CONFIG_FILE_NAME: &str = "config.toml";

/// Top-level application configuration loaded from `~/.minicodex/config.toml`.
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
    /// TODO: make win mac linux all support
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

    pub fn validate(&self) -> Result<()> {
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

/// Runtime behavior settings for local CLI runs.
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
    pub fn resolve_base_instruction(&self) -> Result<String> {
        let home_dir = env::var_os("HOME")
            .map(PathBuf::from)
            .context("HOME is not set, cannot resolve runtime.base_instruction")?;
        self.base_instruction_from_config_dir(&config_dir_from(&home_dir))
    }

    pub fn resolve_request_log_path(&self) -> Result<Option<PathBuf>> {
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
#[derive(Clone, Debug, Default, Eq, PartialEq, Deserialize)]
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
    pub fn apply_env_overrides(&mut self) {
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

    pub fn resolve(self) -> OpenAiConfig {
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

fn default_openai_model() -> String {
    OpenAiConfig::with_defaults().model
}

fn default_openai_base_url() -> String {
    OpenAiConfig::with_defaults().base_url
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
    pub fn apply_env_overrides(&mut self) {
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

    pub fn resolve(self) -> AnthropicConfig {
        let mut config = AnthropicConfig::with_defaults();
        if let Some(api_key) = self.api_key {
            config.api_key = api_key;
        }
        config.model = self.model;
        config.base_url = self.base_url;
        config
    }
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

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::PathBuf;

    use tempfile::tempdir;

    use super::{AppConfig, ModelProvider, RuntimeFileConfig, Toolset};

    #[test]
    fn load_defaults_without_config_file_fails() {
        let tempdir = tempdir().expect("tempdir should be created");

        let error = AppConfig::load_from_home_dir(tempdir.path()).expect_err("config should fail");

        assert!(
            error
                .to_string()
                .contains("model.provider must be set to \"openai\" or \"anthropic\"")
        );
    }

    #[test]
    fn load_config_toml_values() {
        let tempdir = tempdir().expect("tempdir should be created");
        let config_dir = tempdir.path().join(super::CONFIG_DIR_NAME);
        fs::create_dir_all(&config_dir).expect("config dir should be created");
        fs::write(
            config_dir.join(super::CONFIG_FILE_NAME),
            r#"
[model]
provider = "openai"

[tools]
toolset = "codex"

[runtime]
base_instruction = "base.md"
log_request = true
request_log_path = "api-requests.jsonl"
max_model_iterations = 256

[openai]
api_key = "test-key"
model = "gpt-5.4"
base_url = "https://example.com/v1"
reasoning_effort = "xhigh"
text_verbosity = "low"
"#,
        )
        .expect("config should be written");

        let config = AppConfig::load_from_home_dir(tempdir.path()).expect("config should load");

        assert_eq!(config.model.provider, Some(ModelProvider::OpenAi));
        assert!(config.runtime.log_request);
        assert_eq!(
            config.runtime.base_instruction.as_deref(),
            Some(std::path::Path::new("base.md"))
        );
        assert_eq!(
            config.runtime.request_log_path.as_deref(),
            Some(std::path::Path::new("api-requests.jsonl"))
        );
        assert_eq!(config.runtime.max_model_iterations, Some(256));
        assert_eq!(config.tools.toolset, Toolset::Codex);
        assert_eq!(config.openai.api_key.as_deref(), Some("test-key"));
        assert_eq!(config.openai.model, "gpt-5.4");
        assert_eq!(config.openai.base_url, "https://example.com/v1");
        assert_eq!(config.openai.reasoning_effort.as_deref(), Some("xhigh"));
        assert_eq!(config.openai.text_verbosity.as_deref(), Some("low"));
        let resolved = config.openai.resolve();
        assert_eq!(resolved.reasoning_effort.as_deref(), Some("xhigh"));
        assert_eq!(resolved.text_verbosity.as_deref(), Some("low"));
    }

    #[test]
    fn load_anthropic_config_toml_values() {
        let tempdir = tempdir().expect("tempdir should be created");
        let config_dir = tempdir.path().join(super::CONFIG_DIR_NAME);
        fs::create_dir_all(&config_dir).expect("config dir should be created");
        fs::write(
            config_dir.join(super::CONFIG_FILE_NAME),
            r#"
[model]
provider = "anthropic"

[anthropic]
api_key = "sk-ant-test-key"
model = "claude-sonnet-4-20250514"
base_url = "https://api.anthropic.com"
"#,
        )
        .expect("config should be written");

        let config = AppConfig::load_from_home_dir(tempdir.path()).expect("config should load");

        assert_eq!(config.model.provider, Some(ModelProvider::Anthropic));
        assert_eq!(config.anthropic.api_key.as_deref(), Some("sk-ant-test-key"));
        // model and base_url may be overridden by ANTHROPIC_MODEL / ANTHROPIC_BASE_URL env vars
        assert!(!config.anthropic.model.is_empty());
        assert!(!config.anthropic.base_url.is_empty());
        let resolved = config.anthropic.resolve();
        assert_eq!(resolved.api_key, "sk-ant-test-key");
    }

    #[test]
    fn infer_anthropic_provider_when_api_key_is_present() {
        let tempdir = tempdir().expect("tempdir should be created");
        let config_dir = tempdir.path().join(super::CONFIG_DIR_NAME);
        fs::create_dir_all(&config_dir).expect("config dir should be created");
        fs::write(
            config_dir.join(super::CONFIG_FILE_NAME),
            r#"
[anthropic]
api_key = "sk-ant-test-key"
"#,
        )
        .expect("config should be written");

        let config = AppConfig::load_from_home_dir(tempdir.path()).expect("config should load");

        assert_eq!(config.model.provider, Some(ModelProvider::Anthropic));
        assert_eq!(config.anthropic.api_key.as_deref(), Some("sk-ant-test-key"));
    }

    #[test]
    fn tools_default_to_swe_toolset() {
        let tempdir = tempdir().expect("tempdir should be created");
        let config_dir = tempdir.path().join(super::CONFIG_DIR_NAME);
        fs::create_dir_all(&config_dir).expect("config dir should be created");
        fs::write(
            config_dir.join(super::CONFIG_FILE_NAME),
            r#"
[model]
provider = "openai"

[openai]
api_key = "test-key"
"#,
        )
        .expect("config should be written");

        let config = AppConfig::load_from_home_dir(tempdir.path()).expect("config should load");

        assert_eq!(config.tools.toolset, Toolset::Swe);
    }

    #[test]
    fn infer_openai_provider_when_api_key_is_present() {
        let tempdir = tempdir().expect("tempdir should be created");
        let config_dir = tempdir.path().join(super::CONFIG_DIR_NAME);
        fs::create_dir_all(&config_dir).expect("config dir should be created");
        fs::write(
            config_dir.join(super::CONFIG_FILE_NAME),
            r#"
[openai]
api_key = "test-key"
model = "gpt-5.4"
"#,
        )
        .expect("config should be written");

        let config = AppConfig::load_from_home_dir(tempdir.path()).expect("config should load");

        assert_eq!(config.model.provider, Some(ModelProvider::OpenAi));
        assert_eq!(config.openai.api_key.as_deref(), Some("test-key"));
    }

    #[test]
    fn runtime_request_logging_defaults_to_config_dir_jsonl() {
        let config = RuntimeFileConfig {
            base_instruction: None,
            log_request: true,
            request_log_path: None,
            max_model_iterations: None,
        };
        let config_dir = std::path::Path::new("/home/example/.minicodex");

        let path = config
            .request_log_path_from_config_dir(config_dir)
            .expect("path should resolve");

        assert_eq!(path, config_dir.join("requests.jsonl"));
    }

    #[test]
    fn runtime_request_logging_accepts_absolute_path() {
        let config = RuntimeFileConfig {
            base_instruction: None,
            log_request: true,
            request_log_path: Some(PathBuf::from("/tmp/sapience-requests.jsonl")),
            max_model_iterations: None,
        };
        let config_dir = std::path::Path::new("/home/example/.minicodex");

        let path = config
            .request_log_path_from_config_dir(config_dir)
            .expect("path should resolve");

        assert_eq!(path, PathBuf::from("/tmp/sapience-requests.jsonl"));
    }

    #[test]
    fn runtime_base_instruction_defaults_to_runtime_prompt() {
        let config = RuntimeFileConfig::default();
        let config_dir = std::path::Path::new("/home/example/.minicodex");

        let instruction = config
            .base_instruction_from_config_dir(config_dir)
            .expect("default prompt should resolve in this checkout");

        assert!(instruction.starts_with("You are Codex, a coding agent based on GPT-5."));
    }

    #[test]
    fn runtime_base_instruction_accepts_relative_config_path() {
        let tempdir = tempdir().expect("tempdir should be created");
        let config_dir = tempdir.path().join(super::CONFIG_DIR_NAME);
        fs::create_dir_all(&config_dir).expect("config dir should be created");
        fs::write(config_dir.join("base.md"), "Configured base instruction.\n")
            .expect("base prompt should be written");
        let config = RuntimeFileConfig {
            base_instruction: Some(PathBuf::from("base.md")),
            log_request: false,
            request_log_path: None,
            max_model_iterations: None,
        };

        let instruction = config
            .base_instruction_from_config_dir(&config_dir)
            .expect("configured prompt should resolve");

        assert_eq!(instruction, "Configured base instruction.");
    }

    #[test]
    fn runtime_rejects_zero_model_iteration_limit() {
        let config = RuntimeFileConfig {
            base_instruction: None,
            log_request: false,
            request_log_path: None,
            max_model_iterations: Some(0),
        };

        let error = config.validate().expect_err("zero limit should fail");

        assert!(error.to_string().contains("runtime.max_model_iterations"));
    }
}
