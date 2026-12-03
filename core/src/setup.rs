//! Turning what the user asked for into settings: which model, which
//! language, how to start the engine, how to treat its text.

use std::io::{self, IsTerminal, Write};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};

use crate::engine::EngineConfig;
use crate::models::{Manifest, Model};
use crate::text::{TextOptions, ZhScript};

/// Settings for one engine worker.
#[derive(Debug, Clone)]
pub struct EngineOptions {
    pub threads: u32,
    pub language: Option<String>,
    /// Silence that closes an utterance, in ms.
    pub pause_ms: u32,
    /// Longest utterance, in seconds.
    pub max_utterance_s: u32,
    /// Audio that may wait before the engine skips ahead, in ms. 0 never
    /// skips.
    pub max_lag_ms: u64,
    pub low_priority: bool,
}

/// Where the sherpa-onnx worker program is: next to this program, unless
/// `LITE_ENGINE_SHERPA` says otherwise.
pub fn engine_program() -> Result<PathBuf> {
    if let Some(path) = std::env::var_os("LITE_ENGINE_SHERPA") {
        return Ok(PathBuf::from(path));
    }
    let exe = std::env::current_exe().context("could not find where the program is")?;
    let name = format!("lite-engine-sherpa{}", std::env::consts::EXE_SUFFIX);
    let beside = exe
        .parent()
        .context("the program has no folder")?
        .join(&name);
    if !beside.is_file() {
        bail!(
            "{name} is missing. It must be in the same folder as this program: {}",
            beside.display()
        );
    }
    Ok(beside)
}

pub fn engine_config(
    model: &Model,
    models_dir: &Path,
    options: &EngineOptions,
) -> Result<EngineConfig> {
    if model.engine != "sherpa" {
        bail!(
            "model \"{}\" needs the \"{}\" engine, which this version does not have",
            model.id,
            model.engine
        );
    }
    let mut args: Vec<String> = [
        ("--encoder", model.files.encoder.as_str()),
        ("--decoder", model.files.decoder.as_str()),
        ("--joiner", model.files.joiner.as_str()),
        ("--tokens", model.files.tokens.as_str()),
        ("--segment", model.segment.as_str()),
        ("--label", model.id.as_str()),
    ]
    .iter()
    .flat_map(|(flag, value)| [flag.to_string(), value.to_string()])
    .collect();
    args.extend([
        "--threads".to_string(),
        options.threads.max(1).to_string(),
        "--pause-s".to_string(),
        format!("{:.3}", options.pause_ms as f64 / 1000.0),
        "--max-utterance-s".to_string(),
        options.max_utterance_s.max(2).to_string(),
        "--max-lag-ms".to_string(),
        options.max_lag_ms.to_string(),
    ]);
    if let Some(language) = &options.language {
        args.extend(["--language".to_string(), language.clone()]);
    }
    Ok(EngineConfig {
        program: engine_program()?,
        // The worker starts inside the model folder and gets plain file
        // names, so the path to that folder never has to pass through the
        // model runtime.
        model_dir: model.dir(models_dir),
        args,
        low_priority: options.low_priority,
    })
}

/// How to treat the text of a model.
pub fn text_options(model: &Model, language: Option<&str>, zh: Option<ZhScript>) -> TextOptions {
    let chinese = language == Some("zh") || model.languages.first().is_some_and(|l| l == "zh");
    TextOptions {
        zh: zh.unwrap_or(if model.simplified_chinese {
            ZhScript::Tw
        } else {
            ZhScript::Keep
        }),
        all_caps_model: model.all_caps,
        capital_first: model.all_caps && !chinese,
        space_between_han_and_latin: chinese,
    }
}

/// Language tag for the caption events, which the overlay uses to pick
/// fonts. Chinese and Japanese share characters that are drawn differently.
pub fn display_language(
    model: &Model,
    language: Option<&str>,
    text: &TextOptions,
) -> Option<String> {
    let spoken = language.or(model.languages.first().map(String::as_str))?;
    Some(match spoken {
        "zh" if text.zh == ZhScript::Keep && model.simplified_chinese => "zh-CN".to_string(),
        "zh" => "zh-TW".to_string(),
        other => other.to_string(),
    })
}

fn ask(prompt: &str) -> Result<String> {
    eprint!("{prompt}");
    io::stderr().flush().ok();
    let mut answer = String::new();
    io::stdin().read_line(&mut answer)?;
    Ok(answer.trim().to_string())
}

/// Finds the model to use. With no name given: the only installed one, or a
/// question on the terminal.
pub fn choose_model<'a>(
    manifest: &'a Manifest,
    asked: Option<&str>,
    models_dir: &Path,
) -> Result<&'a Model> {
    if let Some(id) = asked {
        return manifest.find(id);
    }
    let installed: Vec<&Model> = manifest
        .models
        .iter()
        .filter(|m| m.is_installed(models_dir))
        .collect();
    if installed.len() == 1 {
        return Ok(installed[0]);
    }
    if !io::stdin().is_terminal() {
        bail!(
            "say which model to use with --model. Known models: {}",
            manifest
                .models
                .iter()
                .map(|m| m.id.as_str())
                .collect::<Vec<_>>()
                .join(", ")
        );
    }
    eprintln!("Which model?");
    for (index, model) in manifest.models.iter().enumerate() {
        eprintln!("  {}) {}", index + 1, model.summary_line(models_dir));
        eprintln!("       {}", model.about);
    }
    loop {
        let answer = ask("Type a number and press Enter: ")?;
        if let Ok(number) = answer.parse::<usize>()
            && (1..=manifest.models.len()).contains(&number)
        {
            return Ok(&manifest.models[number - 1]);
        }
        if let Ok(model) = manifest.find(&answer) {
            return Ok(model);
        }
        if answer.is_empty() && !io::stdin().is_terminal() {
            bail!("no model chosen");
        }
    }
}

/// Finds the language setting for a model that takes one.
pub fn choose_language(
    model: &Model,
    asked: Option<&str>,
    may_ask: bool,
) -> Result<Option<String>> {
    if !model.language_option {
        if let Some(asked) = asked
            && !model.languages.iter().any(|l| l == asked)
        {
            bail!(
                "model \"{}\" understands {} and has no language setting",
                model.id,
                model.languages.join(", ")
            );
        }
        return Ok(None);
    }
    let check = |language: &str| -> Result<Option<String>> {
        match language {
            "" | "auto" => Ok(None),
            known if model.languages.iter().any(|l| l == known) => Ok(Some(known.to_string())),
            other => bail!(
                "model \"{}\" does not list \"{other}\". Its languages: {}",
                model.id,
                model.languages.join(", ")
            ),
        }
    };
    match asked {
        Some(language) => check(language),
        None if may_ask && io::stdin().is_terminal() => {
            eprintln!("This model needs to know the language you speak.");
            eprintln!("  Choices: {}", model.languages.join(", "));
            loop {
                let answer = ask("Type a language code (or just Enter to let it guess): ")?;
                match check(&answer) {
                    Ok(language) => return Ok(language),
                    Err(error) => eprintln!("  {error}"),
                }
            }
        }
        None => Ok(None),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn model(id: &str) -> Model {
        Manifest::load().unwrap().find(id).unwrap().clone()
    }

    #[test]
    fn chinese_models_default_to_traditional_with_spacing() {
        let m = model("zh-en");
        let options = text_options(&m, None, None);
        assert_eq!(options.zh, ZhScript::Tw);
        assert!(options.all_caps_model);
        assert!(!options.capital_first);
        assert!(options.space_between_han_and_latin);
        assert!(text_options(&model("en"), None, None).capital_first);
        assert_eq!(
            display_language(&m, None, &options).as_deref(),
            Some("zh-TW")
        );

        let kept = text_options(&m, None, Some(ZhScript::Keep));
        assert_eq!(display_language(&m, None, &kept).as_deref(), Some("zh-CN"));
    }

    #[test]
    fn japanese_on_the_multilingual_model_is_left_as_written() {
        let m = model("multi");
        let options = text_options(&m, Some("ja"), None);
        assert_eq!(options.zh, ZhScript::Keep);
        assert!(!options.all_caps_model);
        assert!(!options.space_between_han_and_latin);
        assert_eq!(
            display_language(&m, Some("ja"), &options).as_deref(),
            Some("ja")
        );
    }

    #[test]
    fn language_choices_are_checked() {
        let multi = model("multi");
        assert_eq!(
            choose_language(&multi, Some("ja"), false)
                .unwrap()
                .as_deref(),
            Some("ja")
        );
        assert_eq!(choose_language(&multi, Some("auto"), false).unwrap(), None);
        assert_eq!(choose_language(&multi, None, false).unwrap(), None);
        assert!(choose_language(&multi, Some("xx"), false).is_err());

        let en = model("en");
        assert_eq!(choose_language(&en, None, false).unwrap(), None);
        assert_eq!(choose_language(&en, Some("en"), false).unwrap(), None);
        assert!(choose_language(&en, Some("ja"), false).is_err());
    }
}
