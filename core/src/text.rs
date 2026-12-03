//! The first stage of the text pipeline: make engine output readable.
//!
//! Engines differ in what they write. Some shout in capitals, most Chinese
//! models write Simplified characters, and spacing between Chinese and
//! Latin text is whatever the tokens happened to give. This stage evens
//! that out before anything is shown.
//!
//! Later stages (correction, censor, highlight, triggers) will follow it.

use anyhow::{Result, anyhow};
use ferrous_opencc::OpenCC;
use ferrous_opencc::config::BuiltinConfig;

use lite_engine_api::is_unspaced_script;

/// What to do with Chinese text.
#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
pub enum ZhScript {
    /// Leave the characters as the model wrote them.
    Keep,
    /// Traditional characters as used in Taiwan. Words are not changed.
    Tw,
    /// Traditional characters, and Taiwan wording too: 软件 becomes 軟體.
    /// This can show a word the speaker did not say.
    Twp,
}

/// How to treat the text of one model.
#[derive(Debug, Clone, Copy)]
pub struct TextOptions {
    pub zh: ZhScript,
    /// The model writes English in capitals only. Its text is put in lower
    /// case. This is a fact about the model, not a guess from each caption:
    /// a guess could flip as a sentence grows.
    pub all_caps_model: bool,
    /// Start each caption of an all-capitals model with a capital letter.
    /// Right for an English model. Wrong for English words inside Chinese.
    pub capital_first: bool,
    /// Put a space between Chinese characters and Latin words or digits,
    /// as is common in Taiwan. Not wanted for Japanese.
    pub space_between_han_and_latin: bool,
}

pub struct Normalizer {
    options: TextOptions,
    converter: Option<OpenCC>,
}

fn is_han_or_kana(c: char) -> bool {
    is_unspaced_script(c) && !(0x0E00..=0x0E7F).contains(&(c as u32))
}

/// True for the letters and digits that are set apart from Chinese text.
fn is_latin_word_char(c: char) -> bool {
    c.is_ascii_alphanumeric()
}

fn is_cjk_punctuation(c: char) -> bool {
    matches!(c as u32, 0x3000..=0x303F | 0xFF00..=0xFF0F | 0xFF1A..=0xFF20 | 0xFF3B..=0xFF40 | 0xFF5B..=0xFF65)
}

impl Normalizer {
    pub fn new(options: TextOptions) -> Result<Self> {
        let config = match options.zh {
            ZhScript::Keep => None,
            ZhScript::Tw => Some(BuiltinConfig::S2tw),
            ZhScript::Twp => Some(BuiltinConfig::S2twp),
        };
        let converter = config
            .map(|c| {
                OpenCC::from_config(c)
                    .map_err(|e| anyhow!("could not load the Chinese conversion tables: {e}"))
            })
            .transpose()?;
        Ok(Self { options, converter })
    }

    pub fn apply(&self, text: &str) -> String {
        let mut out = collapse_spaces(text);
        if self.options.all_caps_model {
            out = lower_case(&out, self.options.capital_first);
        }
        if let Some(converter) = &self.converter
            && out.chars().any(is_han_or_kana)
        {
            out = converter.convert(&out);
        }
        fix_cjk_spacing(&out, self.options.space_between_han_and_latin)
    }
}

/// Trims, and turns every run of whitespace into one space.
fn collapse_spaces(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for word in text.split_whitespace() {
        if !out.is_empty() {
            out.push(' ');
        }
        out.push_str(word);
    }
    out
}

/// Lower case, with a capital for the word "I" and, if asked, at the start.
fn lower_case(text: &str, capital_first: bool) -> String {
    let lower = text.to_lowercase();
    let mut out = String::with_capacity(lower.len());
    for (index, word) in lower.split(' ').enumerate() {
        if index > 0 {
            out.push(' ');
        }
        let is_pronoun_i = word == "i" || word.starts_with("i'");
        if (index == 0 && capital_first) || is_pronoun_i {
            let mut chars = word.chars();
            if let Some(first) = chars.next() {
                out.extend(first.to_uppercase());
                out.push_str(chars.as_str());
            }
        } else {
            out.push_str(word);
        }
    }
    out
}

/// Removes spaces inside Chinese and Japanese text. With `space_latin`, also
/// puts one space between that text and Latin letters or digits.
fn fix_cjk_spacing(text: &str, space_latin: bool) -> String {
    let chars: Vec<char> = text.chars().collect();
    let mut out = String::with_capacity(text.len() + 8);
    for (i, &c) in chars.iter().enumerate() {
        if c == ' ' {
            let before = chars[..i].iter().rev().find(|x| **x != ' ').copied();
            let after = chars[i + 1..].iter().find(|x| **x != ' ').copied();
            if let (Some(b), Some(a)) = (before, after) {
                let inside_cjk = is_han_or_kana(b) && is_han_or_kana(a);
                let at_cjk_punctuation = is_cjk_punctuation(b) || is_cjk_punctuation(a);
                if inside_cjk || at_cjk_punctuation {
                    continue;
                }
            }
            out.push(c);
            continue;
        }
        if space_latin && i > 0 {
            let previous = chars[i - 1];
            let cjk_then_latin =
                is_han_or_kana(previous) && !is_cjk_punctuation(previous) && is_latin_word_char(c);
            let latin_then_cjk =
                is_latin_word_char(previous) && is_han_or_kana(c) && !is_cjk_punctuation(c);
            if cjk_then_latin || latin_then_cjk {
                out.push(' ');
            }
        }
        out.push(c);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn normalizer(zh: ZhScript, all_caps_model: bool, space: bool) -> Normalizer {
        Normalizer::new(TextOptions {
            zh,
            all_caps_model,
            // As in `setup::text_options`: only models without Chinese.
            capital_first: all_caps_model && !space,
            space_between_han_and_latin: space,
        })
        .unwrap()
    }

    #[test]
    fn shouted_english_becomes_sentence_case() {
        let n = normalizer(ZhScript::Keep, true, false);
        assert_eq!(
            n.apply(" AFTER EARLY NIGHTFALL THE YELLOW LAMPS"),
            "After early nightfall the yellow lamps"
        );
        assert_eq!(n.apply("AND I THINK I'M RIGHT"), "And I think I'm right");
        // Short text is treated the same way, so a caption never changes
        // case as it grows.
        assert_eq!(n.apply("OK"), "Ok");
    }

    #[test]
    fn text_from_a_model_with_case_is_left_alone() {
        let n = normalizer(ZhScript::Keep, false, false);
        assert_eq!(
            n.apply("After early nightfall, the NASA lamps."),
            "After early nightfall, the NASA lamps."
        );
    }

    #[test]
    fn simplified_becomes_traditional_for_taiwan() {
        let n = normalizer(ZhScript::Tw, false, true);
        assert_eq!(n.apply("今天我们来玩新的游戏"), "今天我們來玩新的遊戲");
        assert_eq!(n.apply("这是第一种"), "這是第一種");
        // Characters with more than one Traditional form depend on the word.
        assert_eq!(n.apply("头发"), "頭髮");
        assert_eq!(n.apply("发展"), "發展");
        // Plain conversion keeps the speaker's words.
        assert_eq!(n.apply("软件"), "軟件");
    }

    #[test]
    fn taiwan_wording_is_optional() {
        let n = normalizer(ZhScript::Twp, false, true);
        assert_eq!(n.apply("软件"), "軟體");
    }

    #[test]
    fn keep_leaves_simplified_alone() {
        let n = normalizer(ZhScript::Keep, false, true);
        assert_eq!(n.apply("今天我们"), "今天我们");
    }

    #[test]
    fn japanese_gets_no_extra_spaces() {
        let n = normalizer(ZhScript::Keep, false, false);
        assert_eq!(n.apply("国があなたのために"), "国があなたのために");
        assert_eq!(n.apply("新作Minecraft動画"), "新作Minecraft動画");
    }

    #[test]
    fn mixed_mandarin_and_english_gets_even_spacing_and_case() {
        let n = normalizer(ZhScript::Tw, true, true);
        assert_eq!(n.apply("昨天是 MONDAY"), "昨天是 monday");
        // No capital at the start: this may be the middle of a sentence.
        assert_eq!(n.apply("TODAY IS"), "today is");
        assert_eq!(n.apply("I THINK 可以"), "I think 可以");
        assert_eq!(
            n.apply("第一句是个什么时态加了 ES是一般现在时"),
            "第一句是個什麼時態加了 es 是一般現在時"
        );
        assert_eq!(
            n.apply("呃与 ALWAYS ALWAYS什么意思啊"),
            "呃與 always always 什麼意思啊"
        );
    }

    #[test]
    fn spaces_inside_chinese_are_removed() {
        assert_eq!(fix_cjk_spacing("今天 我們 來玩", true), "今天我們來玩");
        assert_eq!(fix_cjk_spacing("做什么, 而要问", true), "做什么, 而要问");
        assert_eq!(fix_cjk_spacing("做什麼， 而要問", true), "做什麼，而要問");
        assert_eq!(fix_cjk_spacing("play 遊戲 now", true), "play 遊戲 now");
        assert_eq!(fix_cjk_spacing("第3關", true), "第 3 關");
        assert_eq!(fix_cjk_spacing("第3關", false), "第3關");
    }

    #[test]
    fn whitespace_is_collapsed() {
        assert_eq!(collapse_spaces("  a   b \t c\n"), "a b c");
    }
}
