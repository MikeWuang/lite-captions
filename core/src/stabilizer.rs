//! Splits a changing hypothesis into text that will stay (`stable`) and text
//! that may still change (`tail`).
//!
//! The rule is the agreement method from Whisper-Streaming: text is stable
//! once two hypotheses in a row agree on it. It works on plain text, so one
//! implementation serves every engine.
//!
//! Two details matter on screen:
//!
//! * Only whole words become stable. "hel" must not be shown as settled when
//!   the next update says "hello". Chinese and Japanese have no spaces, so
//!   there every character is its own unit.
//! * Stable text is never taken back unless the engine itself changes it. If
//!   that happens the change is shown and counted, because it is exactly the
//!   flicker viewers notice.

/// The split of one hypothesis.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Split {
    pub stable: String,
    pub tail: String,
}

use lite_engine_api::is_unspaced_script;

#[derive(Debug)]
pub struct Stabilizer {
    /// Hypotheses in a row that must agree. 1 trusts every hypothesis and
    /// only holds back the word being spoken.
    agree: usize,
    /// The previous hypothesis of the open utterance.
    previous: Vec<char>,
    /// Characters of the open utterance already shown as stable.
    stable_len: usize,
    /// Times an engine changed text that was already stable.
    pub retractions: u64,
}

fn ends_a_unit(c: char) -> bool {
    c.is_whitespace() || is_unspaced_script(c) || matches!(c, '.' | ',' | '!' | '?' | ';' | ':')
}

/// The largest position at or before `at` where the text can be cut without
/// splitting a word.
fn word_boundary(text: &[char], at: usize) -> usize {
    let mut cut = at.min(text.len());
    while cut > 0 {
        let before = text[cut - 1];
        let after = text.get(cut).copied();
        let boundary = ends_a_unit(before)
            || after.is_some_and(|c| c.is_whitespace() || is_unspaced_script(c));
        if boundary {
            break;
        }
        cut -= 1;
    }
    cut
}

fn common_prefix(a: &[char], b: &[char]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

impl Stabilizer {
    pub fn new(agree: usize) -> Self {
        Self {
            agree: agree.max(1),
            previous: Vec::new(),
            stable_len: 0,
            retractions: 0,
        }
    }

    /// Takes the newest hypothesis of the open utterance.
    pub fn update(&mut self, text: &str) -> Split {
        let current: Vec<char> = text.chars().collect();
        let agreed = common_prefix(&self.previous, &current);

        if agreed < self.stable_len {
            // The engine changed text that was already shown as stable.
            self.retractions += 1;
            self.stable_len = word_boundary(&current, agreed);
        } else {
            let candidate = if self.agree <= 1 {
                current.len()
            } else {
                agreed
            };
            self.stable_len = self.stable_len.max(word_boundary(&current, candidate));
        }

        let split = Split {
            stable: current[..self.stable_len].iter().collect(),
            tail: current[self.stable_len..].iter().collect(),
        };
        self.previous = current;
        split
    }

    /// Takes the final text of the utterance. All of it is stable. The next
    /// call starts a new utterance.
    pub fn finish(&mut self, text: &str) -> Split {
        let current: Vec<char> = text.chars().collect();
        if common_prefix(&self.previous, &current) < self.stable_len.min(current.len())
            || current.len() < self.stable_len
        {
            self.retractions += 1;
        }
        self.reset();
        Split {
            stable: text.to_string(),
            tail: String::new(),
        }
    }

    /// Forgets the open utterance.
    pub fn reset(&mut self) {
        self.previous.clear();
        self.stable_len = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn split(stable: &str, tail: &str) -> Split {
        Split {
            stable: stable.into(),
            tail: tail.into(),
        }
    }

    #[test]
    fn words_become_stable_after_two_hypotheses_agree() {
        let mut s = Stabilizer::new(2);
        assert_eq!(s.update("hello wor"), split("", "hello wor"));
        assert_eq!(s.update("hello world to"), split("hello ", "world to"));
        assert_eq!(
            s.update("hello world today is"),
            split("hello world ", "today is")
        );
        assert_eq!(
            s.finish("hello world today is fine"),
            split("hello world today is fine", "")
        );
        assert_eq!(s.retractions, 0);
    }

    #[test]
    fn a_word_is_never_cut_in_half() {
        let mut s = Stabilizer::new(2);
        s.update("the squa");
        // Both hypotheses share "the squa", but "squa" is not a whole word.
        assert_eq!(s.update("the squalid"), split("the ", "squalid"));
    }

    #[test]
    fn chinese_and_japanese_are_stable_per_character() {
        let mut s = Stabilizer::new(2);
        assert_eq!(s.update("今天我們"), split("", "今天我們"));
        assert_eq!(s.update("今天我們來玩新的"), split("今天我們", "來玩新的"));
        let mut s = Stabilizer::new(2);
        s.update("国があなた");
        assert_eq!(
            s.update("国があなたのために"),
            split("国があなた", "のために")
        );
    }

    #[test]
    fn mixed_text_keeps_latin_words_whole() {
        let mut s = Stabilizer::new(2);
        s.update("今天玩 mine");
        assert_eq!(
            s.update("今天玩 minecraft 好"),
            split("今天玩 ", "minecraft 好")
        );
    }

    #[test]
    fn stable_text_does_not_shrink_when_hypotheses_only_grow() {
        let mut s = Stabilizer::new(2);
        s.update("one two three");
        let a = s.update("one two three four");
        let b = s.update("one two three four five");
        assert!(b.stable.starts_with(&a.stable));
        assert_eq!(s.retractions, 0);
    }

    #[test]
    fn a_changed_stable_word_is_shown_and_counted() {
        let mut s = Stabilizer::new(2);
        s.update("i scream for");
        assert_eq!(s.update("i scream for you"), split("i scream for", " you"));
        // The engine changes its mind about a word that was already stable.
        assert_eq!(
            s.update("ice cream for you"),
            split("", "ice cream for you")
        );
        assert_eq!(s.retractions, 1);
    }

    #[test]
    fn agreement_of_one_holds_back_only_the_open_word() {
        let mut s = Stabilizer::new(1);
        assert_eq!(s.update("hello wor"), split("hello ", "wor"));
        assert_eq!(s.update("hello world."), split("hello world.", ""));
        let mut s = Stabilizer::new(1);
        assert_eq!(s.update("今天我們"), split("今天我們", ""));
    }

    #[test]
    fn each_utterance_starts_fresh() {
        let mut s = Stabilizer::new(2);
        s.update("first one");
        s.finish("first one");
        assert_eq!(s.update("second"), split("", "second"));
    }

    #[test]
    fn stable_plus_tail_is_always_the_whole_text() {
        let mut s = Stabilizer::new(2);
        for text in ["a", "a b", "a bc", "a bc 定", "a bc 定了 d", "x"] {
            let out = s.update(text);
            assert_eq!(format!("{}{}", out.stable, out.tail), text);
        }
    }
}
