//! LITE engine worker for sherpa-onnx streaming models.
//!
//! The core starts this program, sends it audio on stdin and reads hypotheses
//! from stdout. The messages are defined in `lite-engine-api`.
//!
//! Three rules shape the code:
//!
//! * Only protocol lines go to stdout. Logs go to stderr.
//! * The worker never falls far behind. If more than `--max-lag-ms` of audio
//!   is waiting, it drops the oldest audio, closes the utterance and reports
//!   an `overrun`.
//! * When stdin closes the worker exits, so it cannot outlive the core.

use std::collections::VecDeque;
use std::io::{self, BufReader, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use clap::Parser;
use lite_engine_api::{self as api, Control, EngineEvent, Hypothesis, Ready, Stats};
use sherpa_onnx::{OnlineRecognizer, OnlineRecognizerConfig, OnlineStream, RecognizerResult};

const SAMPLE_RATE: i32 = api::SAMPLE_RATE as i32;

/// Silence fed on a flush so the model emits the words it is still holding
/// back while it waits for more context. Longer than the largest model chunk.
const FLUSH_PAD_SAMPLES: usize = api::SAMPLE_RATE as usize * 3 / 2;

/// After an overrun this much of the newest audio is kept.
const KEEP_AFTER_OVERRUN_MS: u64 = 200;

/// See `Args::segment`.
#[derive(clap::ValueEnum, Clone, Copy, Debug, PartialEq, Eq)]
enum Segmenter {
    Reset,
    Slice,
}

/// Silence needed before the real reset that slice mode does now and then.
/// A reset in silence is safe: the model has nothing to forget.
const SLICE_RESET_SILENCE_MS: u64 = 2_000;

#[derive(Parser, Debug)]
#[command(
    name = "lite-engine-sherpa",
    version,
    about = "LITE engine worker for sherpa-onnx streaming models. Started by the LITE core."
)]
struct Args {
    /// Encoder model file (ONNX).
    #[arg(long)]
    encoder: PathBuf,
    /// Decoder model file (ONNX).
    #[arg(long)]
    decoder: PathBuf,
    /// Joiner model file (ONNX).
    #[arg(long)]
    joiner: PathBuf,
    /// Token table.
    #[arg(long)]
    tokens: PathBuf,
    /// Model type hint for sherpa-onnx. Empty lets it detect the type.
    #[arg(long, default_value = "")]
    model_type: String,
    /// Where the model runs.
    #[arg(long, default_value = "cpu")]
    provider: String,
    /// CPU threads for the model.
    #[arg(long, default_value_t = 2)]
    threads: u32,
    /// greedy_search or modified_beam_search.
    #[arg(long, default_value = "greedy_search")]
    decoding: String,
    /// Language for multilingual models, for example "ja". Empty or "auto"
    /// lets the model decide.
    #[arg(long, default_value = "")]
    language: String,
    /// Silence that closes an utterance (s).
    #[arg(long, default_value_t = 0.6)]
    pause_s: f32,
    /// Longest utterance (s). A longer one is cut between two words.
    #[arg(long, default_value_t = 10.0)]
    max_utterance_s: f32,
    /// With no words at all, sherpa-onnx tidies its stream after this much
    /// silence (s).
    #[arg(long, default_value_t = 2.4)]
    silence_reset_s: f32,
    /// What happens to the model at a pause. `reset` resets the sherpa-onnx
    /// stream. `slice` leaves it running and only moves on in its growing
    /// token list; NeMo models need that, because a reset makes them forget
    /// the audio just before it and the next words are lost.
    #[arg(long, value_enum, default_value_t = Segmenter::Reset)]
    segment: Segmenter,
    /// Drop the oldest audio when more than this is waiting (ms). 0 never
    /// drops, which is what a speed test wants.
    #[arg(long, default_value_t = 2000)]
    max_lag_ms: u64,
    /// In slice mode, a real reset happens only after this many tokens, and
    /// only in silence. It keeps the token list from growing without limit.
    /// With five times as many, the reset happens at the next pause however
    /// short: someone who talks for an hour without a two-second break is
    /// rare, but the list must not grow for ever.
    #[arg(long, default_value_t = 1000, hide = true)]
    slice_reset_after_tokens: usize,
    /// Name reported back to the core in the `ready` message.
    #[arg(long, default_value = "")]
    label: String,
}

// ---------------------------------------------------------------------------
// Inbox: what the reader thread has received and the decoder has not taken yet
// ---------------------------------------------------------------------------

enum Msg {
    /// `first` is the stream position of the first sample.
    Audio {
        first: u64,
        samples: Vec<f32>,
    },
    Control(Control),
    /// Stdin closed or failed.
    Closed,
}

#[derive(Default)]
struct InboxState {
    msgs: VecDeque<Msg>,
    /// Audio samples waiting in `msgs`.
    queued: u64,
    /// Audio samples received since the worker started.
    received: u64,
}

#[derive(Default)]
struct Inbox {
    state: Mutex<InboxState>,
    wake: Condvar,
}

struct Taken {
    msgs: Vec<Msg>,
    /// Samples dropped by this call to stay live.
    dropped: u64,
    /// Samples that were waiting before this call.
    backlog: u64,
    /// Samples received since the worker started.
    received: u64,
}

impl Inbox {
    fn push_audio(&self, samples: Vec<f32>) {
        let mut st = self.state.lock().unwrap();
        let first = st.received;
        st.received += samples.len() as u64;
        st.queued += samples.len() as u64;
        st.msgs.push_back(Msg::Audio { first, samples });
        self.wake.notify_one();
    }

    fn push(&self, msg: Msg) {
        self.state.lock().unwrap().msgs.push_back(msg);
        self.wake.notify_one();
    }

    /// Takes everything that is waiting. Waits up to `wait` if nothing is.
    /// When more than `max_lag` samples are waiting, the oldest audio is
    /// dropped until `keep` samples remain. A `max_lag` of 0 never drops.
    fn take(&self, max_lag: u64, keep: u64, wait: Duration) -> Taken {
        let mut st = self.state.lock().unwrap();
        if st.msgs.is_empty() {
            st = self.wake.wait_timeout(st, wait).unwrap().0;
        }
        let backlog = st.queued;
        let mut msgs: Vec<Msg> = std::mem::take(&mut st.msgs).into();
        st.queued = 0;
        let received = st.received;
        drop(st);

        let mut dropped = 0;
        if max_lag > 0 && backlog > max_lag {
            let mut remaining = backlog;
            msgs.retain(|msg| match msg {
                Msg::Audio { samples, .. } if remaining > keep => {
                    remaining -= samples.len() as u64;
                    dropped += samples.len() as u64;
                    false
                }
                _ => true,
            });
        }
        Taken {
            msgs,
            dropped,
            backlog,
            received,
        }
    }
}

fn read_stdin(inbox: Arc<Inbox>) {
    let mut reader = BufReader::with_capacity(1 << 16, io::stdin().lock());
    let mut payload = Vec::new();
    loop {
        match api::read_frame(&mut reader, &mut payload) {
            Ok(Some(api::kind::AUDIO)) => inbox.push_audio(api::pcm_to_f32(&payload)),
            Ok(Some(api::kind::CONTROL)) => match api::parse_control(&payload) {
                Ok(control) => inbox.push(Msg::Control(control)),
                // A control message from a newer core. Skip it.
                Err(e) => eprintln!("lite-engine-sherpa: ignoring a control message: {e}"),
            },
            // A frame kind from a newer core. Skip it.
            Ok(Some(_)) => {}
            Ok(None) => break,
            Err(e) => {
                eprintln!("lite-engine-sherpa: input failed: {e}");
                break;
            }
        }
    }
    inbox.push(Msg::Closed);
}

// ---------------------------------------------------------------------------
// Decoder
// ---------------------------------------------------------------------------

struct Session<W: Write> {
    recognizer: OnlineRecognizer,
    stream: OnlineStream,
    out: W,
    language: Option<String>,
    /// Stream position of the first sample fed to `stream`, once any was fed.
    base: Option<u64>,
    /// Stream position just past the newest sample fed to the model.
    fed_end: u64,
    segmenter: Segmenter,
    /// Tokens at the start of the sherpa-onnx result that belong to
    /// utterances already closed.
    offset: usize,
    /// Longest utterance in ms.
    max_utterance_ms: u64,
    /// See `Args::slice_reset_after_tokens`.
    slice_reset_after_tokens: usize,
    /// Token count after the previous decode step.
    seen_tokens: usize,
    /// Stream position fed when the token count last changed.
    last_token_at: u64,
    /// Number of the utterance that is open now.
    utt: u64,
    /// Text of the last `partial` sent for the open utterance.
    last_text: String,
    /// Samples fed to the model since the worker started.
    decoded: u64,
    /// Time spent inside the model since the worker started.
    busy: Duration,
    /// Samples dropped since the worker started.
    dropped: u64,
}

fn new_stream(recognizer: &OnlineRecognizer, language: &Option<String>) -> OnlineStream {
    let stream = recognizer.create_stream();
    // Newer sherpa-onnx keeps a NeMo model's memory across a reset when
    // this is set. Version 2.0.3 does not know the option yet, which is why
    // slice mode exists. Other model types ignore it.
    stream.set_option("keep_encoder_states", "1");
    if let Some(language) = language {
        // Multilingual models read the language from this stream option.
        stream.set_option("language", language);
    }
    stream
}

impl<W: Write> Session<W> {
    fn restart_stream(&mut self) {
        self.stream = new_stream(&self.recognizer, &self.language);
        self.base = None;
        self.offset = 0;
        self.seen_tokens = 0;
        self.last_text.clear();
    }

    fn emit(&mut self, event: &EngineEvent) -> Result<()> {
        api::write_event(&mut self.out, event).context("the core stopped reading")
    }

    /// Feeds a block of audio that starts at stream position `first`, then
    /// decodes. Leaves `samples` empty.
    fn feed(&mut self, first: u64, samples: &mut Vec<f32>) -> Result<()> {
        if samples.is_empty() {
            return Ok(());
        }
        if self.base.is_none() {
            self.base = Some(first);
        }
        self.stream.accept_waveform(SAMPLE_RATE, samples);
        self.fed_end = first + samples.len() as u64;
        self.decoded += samples.len() as u64;
        samples.clear();
        self.decode_ready()
    }

    /// Stream time of a point `seconds` after the start of the sherpa-onnx
    /// stream, never later than the newest audio fed.
    fn stream_ms(&self, seconds: f64) -> u64 {
        let base_ms = api::samples_to_ms(self.base.unwrap_or(self.fed_end));
        let ms = base_ms + (seconds.max(0.0) * 1000.0).round() as u64;
        ms.min(api::samples_to_ms(self.fed_end))
    }

    /// The tokens of `r` from `self.offset` up to `end`, as a hypothesis for
    /// the open utterance.
    fn hypothesis(&self, r: &RecognizerResult, end: usize) -> Hypothesis {
        // sherpa-onnx reports the start of its segment relative to the start
        // of the stream, and each token relative to the segment.
        let segment_s = r.start_time.unwrap_or(0.0) as f64;
        let end = end.min(r.tokens.len());
        let skip = self.offset.min(end);

        let (tokens, token_ms): (Vec<String>, Vec<u64>) = match &r.timestamps {
            Some(times) if times.len() == r.tokens.len() => (
                r.tokens[skip..end].to_vec(),
                times[skip..end]
                    .iter()
                    .map(|t| self.stream_ms(segment_s + *t as f64))
                    .collect(),
            ),
            _ => (Vec::new(), Vec::new()),
        };

        let text = if skip == 0 && end == r.tokens.len() {
            r.text.trim().to_string()
        } else {
            // A part of the result: the tokens carry their own spacing.
            r.tokens[skip..end].concat().trim().to_string()
        };
        let start_ms = token_ms
            .first()
            .copied()
            .filter(|_| skip > 0)
            .unwrap_or_else(|| self.stream_ms(segment_s));

        Hypothesis {
            utt: self.utt,
            text,
            tokens,
            token_ms,
            start_ms,
            audio_ms: api::samples_to_ms(self.fed_end),
            lang: self.language.clone(),
        }
    }

    /// Closes the open utterance at token `end`: sends a `final` if there is
    /// text, and lets the next utterance start with the tokens after it.
    fn close_at(&mut self, r: &RecognizerResult, end: usize) -> Result<()> {
        let hyp = self.hypothesis(r, end);
        if !hyp.text.is_empty() {
            self.emit(&EngineEvent::Final(hyp))?;
            self.utt += 1;
        }
        self.offset = end.min(r.tokens.len());
        self.last_text.clear();
        Ok(())
    }

    /// Closes the open utterance with everything the model has so far.
    fn close_all(&mut self) -> Result<()> {
        if let Some(r) = self.recognizer.get_result(&self.stream) {
            self.close_at(&r, r.tokens.len())?;
        }
        Ok(())
    }

    /// A real reset of the sherpa-onnx stream. Its token list starts again
    /// from zero.
    fn reset_model(&mut self) {
        self.recognizer.reset(&self.stream);
        self.offset = 0;
        self.seen_tokens = 0;
    }

    fn send_partial(&mut self) -> Result<()> {
        if let Some(r) = self.recognizer.get_result(&self.stream) {
            let hyp = self.hypothesis(&r, r.tokens.len());
            if hyp.text != self.last_text {
                self.last_text.clone_from(&hyp.text);
                self.emit(&EngineEvent::Partial(hyp))?;
            }
        }
        Ok(())
    }

    /// Decides after each decode step whether the open utterance has ended.
    ///
    /// A pause ends it. So does the length limit, but then the cut is put at
    /// the start of the newest word, so no word is split between two
    /// captions, and the model keeps running without a reset.
    fn after_decode(&mut self) -> Result<()> {
        let paused = self.recognizer.is_endpoint(&self.stream);
        let Some(r) = self.recognizer.get_result(&self.stream) else {
            return Ok(());
        };
        let count = r.tokens.len();
        if count != self.seen_tokens {
            self.seen_tokens = count;
            self.last_token_at = self.fed_end;
        }

        if count > self.offset {
            if paused {
                self.close_at(&r, count)?;
                if self.segmenter == Segmenter::Reset {
                    self.reset_model();
                }
                return Ok(());
            }
            // Length is measured between tokens, not against the clock, so
            // it is the same whether audio arrives live or all at once.
            let too_long = match &r.timestamps {
                Some(times) if times.len() == count => {
                    let spoken_s = times[count - 1] - times[self.offset];
                    spoken_s as f64 * 1000.0 >= self.max_utterance_ms as f64
                }
                _ => false,
            };
            if too_long {
                let cut = last_word_start(&r.tokens, self.offset).unwrap_or(count);
                self.close_at(&r, cut)?;
            }
        } else if paused {
            // Nothing is open. This is the moment to tidy up.
            let silent_ms = api::samples_to_ms(self.fed_end.saturating_sub(self.last_token_at));
            let tidy = match self.segmenter {
                Segmenter::Reset => true,
                Segmenter::Slice => {
                    let limit = self.slice_reset_after_tokens;
                    (self.offset >= limit && silent_ms >= SLICE_RESET_SILENCE_MS)
                        || self.offset >= limit.saturating_mul(5)
                }
            };
            if tidy {
                self.reset_model();
            }
        }
        Ok(())
    }

    /// Runs the model on everything it has enough audio for.
    fn decode_ready(&mut self) -> Result<()> {
        let mut decoded_any = false;
        while self.recognizer.is_ready(&self.stream) {
            let started = Instant::now();
            self.recognizer.decode(&self.stream);
            self.busy += started.elapsed();
            decoded_any = true;
            self.after_decode()?;
        }
        if decoded_any {
            self.send_partial()?;
        }
        Ok(())
    }

    fn flush(&mut self) -> Result<()> {
        if self.base.is_some() {
            self.stream
                .accept_waveform(SAMPLE_RATE, &vec![0.0; FLUSH_PAD_SAMPLES]);
            // The padding is decoded too, so it counts in the speed figures.
            self.decoded += FLUSH_PAD_SAMPLES as u64;
            self.stream.input_finished();
            while self.recognizer.is_ready(&self.stream) {
                let started = Instant::now();
                self.recognizer.decode(&self.stream);
                self.busy += started.elapsed();
                self.after_decode()?;
            }
            self.close_all()?;
            // A finished stream cannot take more audio.
            self.restart_stream();
        }
        let audio_ms = api::samples_to_ms(self.fed_end);
        self.emit(&EngineEvent::Flushed { audio_ms })
    }

    fn reset(&mut self) {
        self.restart_stream();
    }

    fn overrun(&mut self, dropped: u64, received: u64) -> Result<()> {
        // Close what was heard so far. The audio after the gap starts a new
        // utterance on a fresh stream.
        self.close_all()?;
        self.restart_stream();
        self.dropped += dropped;
        self.emit(&EngineEvent::Overrun {
            dropped_ms: api::samples_to_ms(dropped),
            audio_ms: api::samples_to_ms(received),
        })
    }

    fn stats(&mut self, received: u64, backlog: u64) -> Result<()> {
        let stats = Stats {
            audio_ms: api::samples_to_ms(received),
            decoded_ms: api::samples_to_ms(self.decoded),
            busy_ms: self.busy.as_millis() as u64,
            queued_ms: api::samples_to_ms(backlog),
            dropped_ms: api::samples_to_ms(self.dropped),
        };
        self.emit(&EngineEvent::Stats(stats))
    }
}

/// The index of the newest token that begins a word, if it lies after
/// `from`. Cutting there splits no word.
fn last_word_start(tokens: &[String], from: usize) -> Option<usize> {
    let starts_word = |index: usize| {
        let token = &tokens[index];
        let previous = &tokens[index - 1];
        token.starts_with(' ')
            || token.chars().next().is_some_and(api::is_unspaced_script)
            || previous.chars().last().is_some_and(api::is_unspaced_script)
    };
    (from + 1..tokens.len())
        .rev()
        .find(|index| starts_word(*index))
}

// ---------------------------------------------------------------------------
// Start-up
// ---------------------------------------------------------------------------

fn path_arg(path: &Path, what: &str) -> Result<String> {
    if !path.is_file() {
        bail!("{what} file not found: {}", path.display());
    }
    path.to_str()
        .map(str::to_owned)
        .with_context(|| format!("{what} path is not valid UTF-8: {}", path.display()))
}

fn build_recognizer(args: &Args) -> Result<OnlineRecognizer> {
    let mut config = OnlineRecognizerConfig::default();
    config.model_config.transducer.encoder = Some(path_arg(&args.encoder, "encoder")?);
    config.model_config.transducer.decoder = Some(path_arg(&args.decoder, "decoder")?);
    config.model_config.transducer.joiner = Some(path_arg(&args.joiner, "joiner")?);
    config.model_config.tokens = Some(path_arg(&args.tokens, "tokens")?);
    if !args.model_type.is_empty() {
        config.model_config.model_type = Some(args.model_type.clone());
    }
    config.model_config.provider = Some(args.provider.clone());
    config.model_config.num_threads = args.threads.max(1) as i32;
    config.model_config.debug = false;
    config.decoding_method = Some(args.decoding.clone());
    config.enable_endpoint = true;
    config.rule1_min_trailing_silence = args.silence_reset_s;
    config.rule2_min_trailing_silence = args.pause_s;
    // The worker applies the length limit itself, so that it can cut
    // between words. sherpa-onnx's own rule would cut mid-word.
    config.rule3_min_utterance_length = 1.0e9;

    OnlineRecognizer::create(&config)
        .context("sherpa-onnx could not load the model. Its own message is above this line.")
}

/// Runs the model once on silence. The first run of an ONNX model is much
/// slower than the rest, and the first real words should not pay for it.
fn warm_up(recognizer: &OnlineRecognizer, language: &Option<String>) {
    let stream = new_stream(recognizer, language);
    stream.accept_waveform(SAMPLE_RATE, &vec![0.0; FLUSH_PAD_SAMPLES]);
    stream.input_finished();
    while recognizer.is_ready(&stream) {
        recognizer.decode(&stream);
    }
}

fn run() -> Result<()> {
    let args = Args::parse();
    let started = Instant::now();

    let language = match args.language.trim() {
        "" | "auto" => None,
        other => Some(other.to_string()),
    };

    let recognizer = build_recognizer(&args)?;
    warm_up(&recognizer, &language);

    let stream = new_stream(&recognizer, &language);
    let mut session = Session {
        recognizer,
        stream,
        out: io::stdout().lock(),
        language,
        base: None,
        fed_end: 0,
        segmenter: args.segment,
        offset: 0,
        max_utterance_ms: (args.max_utterance_s.max(1.0) * 1000.0) as u64,
        slice_reset_after_tokens: args.slice_reset_after_tokens.max(1),
        seen_tokens: 0,
        last_token_at: 0,
        utt: 0,
        last_text: String::new(),
        decoded: 0,
        busy: Duration::ZERO,
        dropped: 0,
    };

    let label = if args.label.is_empty() {
        args.encoder
            .parent()
            .and_then(|p| p.file_name())
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default()
    } else {
        args.label.clone()
    };
    session.emit(&EngineEvent::Ready(Ready {
        protocol: api::PROTOCOL_VERSION,
        engine: "sherpa-onnx".into(),
        engine_version: env!("CARGO_PKG_VERSION").into(),
        model: label,
        provider: args.provider.clone(),
        threads: args.threads.max(1),
        sample_rate: api::SAMPLE_RATE,
        load_ms: started.elapsed().as_millis() as u64,
    }))?;

    let inbox = Arc::new(Inbox::default());
    {
        let inbox = Arc::clone(&inbox);
        std::thread::Builder::new()
            .name("stdin".into())
            .spawn(move || read_stdin(inbox))
            .context("could not start the input thread")?;
    }

    let rate = api::SAMPLE_RATE as u64;
    let max_lag = args.max_lag_ms * rate / 1000;
    let keep = KEEP_AFTER_OVERRUN_MS * rate / 1000;
    let mut last_stats = Instant::now();
    let mut pending: Vec<f32> = Vec::new();
    let mut pending_first = 0u64;

    loop {
        let taken = inbox.take(max_lag, keep, Duration::from_millis(250));
        if taken.dropped > 0 {
            session.overrun(taken.dropped, taken.received)?;
        }

        // Audio messages that follow each other are fed as one block, so a
        // worker that is catching up decodes in large steps.
        for msg in taken.msgs {
            match msg {
                Msg::Audio { first, samples } => {
                    if pending.is_empty() {
                        pending_first = first;
                    }
                    pending.extend_from_slice(&samples);
                }
                Msg::Control(control) => {
                    session.feed(pending_first, &mut pending)?;
                    match control {
                        Control::Flush => session.flush()?,
                        Control::Reset => session.reset(),
                        Control::Shutdown => return Ok(()),
                    }
                }
                Msg::Closed => return Ok(()),
            }
        }
        session.feed(pending_first, &mut pending)?;

        if last_stats.elapsed() >= Duration::from_secs(1) {
            last_stats = Instant::now();
            session.stats(taken.received, taken.backlog)?;
        }
    }
}

fn main() {
    if let Err(error) = run() {
        let message = format!("{error:#}");
        eprintln!("lite-engine-sherpa: {message}");
        let _ = api::write_event(
            &mut io::stdout().lock(),
            &EngineEvent::Error {
                message,
                fatal: true,
            },
        );
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tokens(list: &[&str]) -> Vec<String> {
        list.iter().map(|t| t.to_string()).collect()
    }

    #[test]
    fn a_long_sentence_is_cut_before_the_newest_word() {
        // "bosom" is still being spoken: " bos" has arrived, "om" has not.
        let t = tokens(&[" that", " same", " dis", "honoured", " bos"]);
        assert_eq!(last_word_start(&t, 0), Some(4));
        // Mid-word pieces are never a cut point.
        let t = tokens(&[" dis", "hon", "our", "ed"]);
        assert_eq!(last_word_start(&t, 0), None);
        // The cut must lie after the tokens that are already closed.
        let t = tokens(&[" one", " two", "th"]);
        assert_eq!(last_word_start(&t, 1), None);
        assert_eq!(last_word_start(&t, 0), Some(1));
    }

    #[test]
    fn chinese_and_japanese_can_be_cut_between_any_characters() {
        let t = tokens(&["今", "天", "我", "們"]);
        assert_eq!(last_word_start(&t, 0), Some(3));
        let t = tokens(&["玩", " MINE", "CRAFT"]);
        assert_eq!(last_word_start(&t, 0), Some(1));
        let t = tokens(&[" MINE", "CRAFT", "好"]);
        assert_eq!(last_word_start(&t, 0), Some(2));
    }

    #[test]
    fn the_inbox_drops_the_oldest_audio_when_it_falls_behind() {
        let inbox = Inbox::default();
        for _ in 0..10 {
            inbox.push_audio(vec![0.0; 1600]); // 100 ms each
        }
        inbox.push(Msg::Control(Control::Flush));
        // 1 s is waiting, the limit is 0.5 s, 0.2 s is kept.
        let taken = inbox.take(8_000, 3_200, Duration::from_millis(1));
        assert_eq!(taken.backlog, 16_000);
        assert_eq!(taken.dropped, 12_800);
        assert_eq!(taken.received, 16_000);
        let firsts: Vec<u64> = taken
            .msgs
            .iter()
            .filter_map(|m| match m {
                Msg::Audio { first, .. } => Some(*first),
                _ => None,
            })
            .collect();
        // The newest two blocks remain, and they know where they belong.
        assert_eq!(firsts, vec![12_800, 14_400]);
        // Control messages are never dropped.
        assert!(
            taken
                .msgs
                .iter()
                .any(|m| matches!(m, Msg::Control(Control::Flush)))
        );
    }

    #[test]
    fn the_inbox_keeps_everything_when_the_limit_is_off() {
        let inbox = Inbox::default();
        for _ in 0..10 {
            inbox.push_audio(vec![0.0; 16_000]);
        }
        let taken = inbox.take(0, 3_200, Duration::from_millis(1));
        assert_eq!(taken.dropped, 0);
        assert_eq!(taken.msgs.len(), 10);
    }
}
