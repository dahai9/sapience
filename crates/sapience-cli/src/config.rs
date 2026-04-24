use std::env;
use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use sapience_model::OpenAiConfig;
use serde::Deserialize;

pub const CONFIG_DIR_NAME: &str = ".minicodex";
pub const CONFIG_FILE_NAME: &str = "config.toml";

/// Top-level application configuration loaded from `~/.minicodex/config.toml`.
#[derive(Clone, Debug, Default, Eq, PartialEq, Deserialize)]
pub struct AppConfig {
    #[serde(default)]
    pub model: ModelConfig,
    #[serde(default)]
    pub tools: ToolsConfig,
    #[serde(default)]
    pub openai: OpenAiFileConfig,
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
        if config.model.provider.is_none() && config.openai.api_key.is_some() {
            config.model.provider = Some(ModelProvider::OpenAi);
        }
        config.validate()?;
        Ok(config)
    }

    pub fn validate(&self) -> Result<()> {
        let provider = self.model.provider.ok_or_else(|| {
            anyhow::anyhow!(
                "model.provider must be set to \"openai\" or OPENAI_API_KEY must be provided"
            )
        })?;

        if provider == ModelProvider::OpenAi {
            self.openai.clone().resolve().validate()?;
        }
        Ok(())
    }
}

/// Model selection settings.
#[derive(Clone, Debug, Default, Eq, PartialEq, Deserialize)]
pub struct ModelConfig {
    pub provider: Option<ModelProvider>,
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
}

impl Default for OpenAiFileConfig {
    fn default() -> Self {
        Self {
            api_key: None,
            model: default_openai_model(),
            base_url: default_openai_base_url(),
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
        let _ = config.apply_env_overrides();

        self.api_key = if config.api_key.is_empty() {
            None
        } else {
            Some(config.api_key)
        };
        self.model = config.model;
        self.base_url = config.base_url;
    }

    pub fn resolve(self) -> OpenAiConfig {
        let mut config = OpenAiConfig::with_defaults();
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

fn config_path_from(home_dir: &Path) -> PathBuf {
    home_dir.join(CONFIG_DIR_NAME).join(CONFIG_FILE_NAME)
}

#[cfg(test)]
mod tests {
    use std::fs;

    use tempfile::tempdir;

    use super::{AppConfig, ModelProvider, Toolset};

    #[test]
    fn load_defaults_without_config_file_fails() {
        let tempdir = tempdir().expect("tempdir should be created");

        let error = AppConfig::load_from_home_dir(tempdir.path()).expect_err("config should fail");

        assert!(
            error
                .to_string()
                .contains("model.provider must be set to \"openai\"")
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

[openai]
api_key = "test-key"
model = "gpt-5.4"
base_url = "https://example.com/v1"
"#,
        )
        .expect("config should be written");

        let config = AppConfig::load_from_home_dir(tempdir.path()).expect("config should load");

        assert_eq!(config.model.provider, Some(ModelProvider::OpenAi));
        assert_eq!(config.tools.toolset, Toolset::Codex);
        assert_eq!(config.openai.api_key.as_deref(), Some("test-key"));
        assert_eq!(config.openai.model, "gpt-5.4");
        assert_eq!(config.openai.base_url, "https://example.com/v1");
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
}
