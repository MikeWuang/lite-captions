//! The path from audio to caption events.
//!
//! One thread owns everything between the audio source and the outputs: the
//! engine worker, the delay meter, the stabiliser and the text stage. Audio
//! frames and engine messages arrive on one queue, so there is no shared
//! state to lock on the way.
//!
//! The same loop serves `lite run` (endless, with a web server attached) and
//! `lite bench` (one clip, then a summary).

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, RecvTimeoutError, SyncSender};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{Result, bail};
use lite_engine_api::{CaptionEvent, Control, EngineEvent, Hypothesis, Ready};
use serde::Serialize;
use tokio::sync::broadcast;

use crate::audio::AudioFrame;
use crate::engine::{EngineConfig, EngineMsg, EngineProc};
use crate::latency::{LatencyMeter, OnsetDetector, Quantiles};
use crate::stabilizer::Stabilizer;
use crate::text::{Normalizer, TextOptions};

/// Everything the pipeline thread reacts to.
#[derive(Debug)]
pub enum PipelineMsg {
    Audio(AudioFrame),
    /// The audio source has nothing more to give.
    AudioEnded,
    Engine(EngineMsg),
    /// An overlay reports that it has drawn a caption event.
    Painted {
        utt: u64,
        rev: u32,
        at: Instant,
    },
}

pub struct PipelineConfig {
    pub engine: EngineConfig,
    pub text: TextOptions,
    /// Hypotheses in a row that must agree before text is shown as stable.
    pub agree: usize,
    pub model_label: String,
    pub input_label: String,
    /// Language tag put on caption events. `None` uses what the engine says.
    pub lang: Option<String>,
    pub speaker: Option<String>,
    /// Print each finished caption to stdout.
    pub print_captions: bool,
    /// When the audio ends, let the engine finish and then return.
    pub stop_when_audio_ends: bool,
    /// The audio comes from a microphone. Turns on the hints for a
    /// microphone that sends nothing.
    pub live_input: bool,
}

/// A message to overlays, as sent over the WebSocket.
#[derive(Debug, Clone, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum OverlayMsg {
    Caption(CaptionEvent),
}

/// Where the pipeline publishes. All parts are optional in spirit: with no
/// overlay connected, sending is a no-op.
#[derive(Clone)]
pub struct Outputs {
    /// Messages for overlays, already serialised.
    pub overlay: broadcast::Sender<Arc<str>>,
    /// Snapshot for the status page.
    pub status: Arc<Mutex<Status>>,
    /// The newest caption events, so an overlay that connects late can draw
    /// the current state at once.
    pub recent: Arc<Mutex<Recent>>,
}

impl Outputs {
    pub fn new() -> Self {
        Self {
            overlay: broadcast::channel(256).0,
            status: Arc::new(Mutex::new(Status::default())),
            recent: Arc::new(Mutex::new(Recent::default())),
        }
    }
}

/// The last finished captions and the one being spoken, as serialised
/// overlay messages.
#[derive(Debug, Default)]
pub struct Recent {
    finished: VecDeque<Arc<str>>,
    open: Option<Arc<str>>,
}

impl Recent {
    /// Finished captions kept for late joiners.
    const KEEP: usize = 3;

    fn record(&mut self, message: &Arc<str>, is_final: bool) {
        if is_final {
            self.open = None;
            self.finished.push_back(Arc::clone(message));
            while self.finished.len() > Self::KEEP {
                self.finished.pop_front();
            }
        } else {
            self.open = Some(Arc::clone(message));
        }
    }

    /// Messages that rebuild the current screen, oldest first.
    pub fn snapshot(&self) -> Vec<Arc<str>> {
        self.finished
            .iter()
            .chain(self.open.iter())
            .cloned()
            .collect()
    }
}

#[derive(Debug, Clone, Copy, Default, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum EngineState {
    #[default]
    Starting,
    Ready,
    Restarting,
    Stopped,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct Delay {
    pub first_word_ms: Quantiles,
    pub word_lag_ms: Quantiles,
    pub final_lag_ms: Quantiles,
    pub paint_ms: Quantiles,
}

/// What the status page shows. Updated a few times per second.
#[derive(Debug, Clone, Default, Serialize)]
pub struct Status {
    pub model: String,
    pub input: String,
    pub engine_state: EngineState,
    pub engine: Option<Ready>,
    /// Process id of the engine worker, while one runs.
    pub engine_pid: Option<u32>,
    pub engine_restarts: u32,
    /// Seconds of audio captured so far.
    pub audio_s: f64,
    /// Loudness of the newest audio, dB below full scale.
    pub level_db: f32,
    /// Share of real time the model needs. 0.25 means four times faster
    /// than speech.
    pub speed_factor: Option<f64>,
    /// Audio waiting inside the engine.
    pub queued_ms: u64,
    /// Audio skipped to stay live.
    pub skipped_ms: u64,
    pub utterances: u64,
    pub delay: Delay,
    /// Times an engine changed text that was already shown as stable.
    pub retractions: u64,
    pub last_text: String,
}

/// What a finished run reports.
#[derive(Debug, Clone, Default)]
pub struct Summary {
    pub engine: Option<Ready>,
    pub audio_s: f64,
    pub speed_factor: Option<f64>,
    pub delay: Delay,
    pub utterances: u64,
    pub engine_restarts: u32,
    pub skipped_ms: u64,
    pub retractions: u64,
    /// Finished captions in order.
    pub transcript: Vec<String>,
}

/// The utterance that is being spoken now.
struct OpenUtterance {
    /// The engine's number for it.
    engine_utt: u64,
    /// Our number for it, unique across engine restarts.
    utt: u64,
    rev: u32,
    /// Tokens already timed.
    tokens_seen: usize,
    last: CaptionEvent,
}

const FIRST_BACKOFF: Duration = Duration::from_millis(500);
const MAX_BACKOFF: Duration = Duration::from_secs(10);
/// A loading engine gets this long before it is called stuck.
const LOAD_TIMEOUT: Duration = Duration::from_secs(180);
/// A ready engine reports about once per second. Silence for this long
/// while audio flows means it hangs.
const SILENCE_TIMEOUT: Duration = Duration::from_secs(6);
/// After this many starts that never became ready, give up.
const MAX_FAILED_STARTS: u32 = 3;
/// Wait this long for the engine to finish a clip.
const FLUSH_TIMEOUT: Duration = Duration::from_secs(120);

struct Pipeline {
    config: PipelineConfig,
    outputs: Outputs,
    to_self: SyncSender<PipelineMsg>,

    engine: Option<EngineProc>,
    epoch: u32,
    ready: Option<Ready>,
    restarts: u32,
    failed_starts: u32,
    last_error: Option<String>,
    next_start: Option<Instant>,
    backoff: Duration,
    last_heard: Instant,
    last_audio_sent: Option<Instant>,

    stabilizer: Stabilizer,
    normalizer: Normalizer,
    onsets: OnsetDetector,
    meter: LatencyMeter,

    open: Option<OpenUtterance>,
    /// Number for the next new utterance.
    next_utt: u64,
    utterances: u64,
    transcript: Vec<String>,

    capture_start: Option<Instant>,
    frames: u64,
    speed_factor: Option<f64>,
    queued_ms: u64,
    skipped_ms: u64,
    last_text: String,
    last_status: Instant,

    /// Set when the audio ended and a flush was sent.
    flushing_since: Option<Instant>,
    done: bool,

    started: Instant,
    /// Frames in a row without any signal at all.
    dead_frames: u32,
    /// The hint about a silent microphone was given.
    warned_silent: bool,
}

impl Pipeline {
    fn start_engine(&mut self) {
        self.epoch += 1;
        let epoch = self.epoch;
        let to_self = self.to_self.clone();
        match EngineProc::spawn(&self.config.engine, epoch, move |msg| {
            let _ = to_self.send(PipelineMsg::Engine(msg));
        }) {
            Ok(proc) => {
                crate::info!("starting the speech engine ({})", self.config.model_label);
                self.engine = Some(proc);
                self.ready = None;
                self.next_start = None;
                self.last_heard = Instant::now();
            }
            Err(error) => {
                self.last_error = Some(format!("{error:#}"));
                self.engine_failed(&format!("{error:#}"));
            }
        }
    }

    /// The engine is gone. Close what was open and plan the next start.
    fn engine_failed(&mut self, why: &str) {
        crate::warn!("the speech engine stopped: {why}");
        self.engine = None;
        if self.ready.take().is_none() {
            self.failed_starts += 1;
        } else {
            self.restarts += 1;
        }
        self.close_open_utterance();
        self.next_start = Some(Instant::now() + self.backoff);
        self.backoff = (self.backoff * 2).min(MAX_BACKOFF);
    }

    fn engine_state(&self) -> EngineState {
        if self.done {
            EngineState::Stopped
        } else if self.engine.is_some() && self.ready.is_some() {
            EngineState::Ready
        } else if self.restarts == 0 && self.failed_starts == 0 {
            EngineState::Starting
        } else {
            EngineState::Restarting
        }
    }

    /// Capture time of a point in the engine's stream, in ms since capture
    /// began.
    fn capture_ms(&self, stream_ms: u64) -> u64 {
        match (
            self.engine.as_ref().and_then(|e| e.captured_at(stream_ms)),
            self.capture_start,
        ) {
            (Some(at), Some(start)) => at.saturating_duration_since(start).as_millis() as u64,
            _ => 0,
        }
    }

    fn publish(&mut self, event: CaptionEvent) {
        let now = Instant::now();
        self.meter.sent(event.utt, event.rev, now);
        let is_final = event.is_final;
        let json: Arc<str> = match serde_json::to_string(&OverlayMsg::Caption(event)) {
            Ok(json) => json.into(),
            Err(_) => return,
        };
        self.outputs.recent.lock().unwrap().record(&json, is_final);
        // No overlay connected is not an error.
        let _ = self.outputs.overlay.send(json);
    }

    fn on_hypothesis(&mut self, h: Hypothesis, is_final: bool, at: Instant) {
        // A new utterance from the engine.
        if self.open.as_ref().map(|o| o.engine_utt) != Some(h.utt) {
            self.close_open_utterance();
            if h.text.is_empty() {
                return;
            }
            let utt = self.next_utt;
            self.next_utt += 1;
            self.open = Some(OpenUtterance {
                engine_utt: h.utt,
                utt,
                rev: 0,
                tokens_seen: 0,
                last: CaptionEvent::default(),
            });
        }

        // Delay: time every token that is new in this message.
        let captured = |ms: u64| self.engine.as_ref().and_then(|e| e.captured_at(ms));
        let seen = self.open.as_ref().map_or(0, |o| o.tokens_seen);
        let mut word_times = Vec::new();
        for ms in h.token_ms.iter().skip(seen) {
            if let Some(audio) = captured(*ms) {
                word_times.push(audio);
            }
        }
        let first_audio = if seen == 0 && !h.text.is_empty() {
            captured(h.token_ms.first().copied().unwrap_or(h.audio_ms))
        } else {
            None
        };
        let last_audio = h.token_ms.last().and_then(|ms| captured(*ms));
        let audio_ms = self.capture_ms(h.audio_ms);

        for audio in word_times {
            self.meter.word(audio, at);
        }
        if let Some(first_audio) = first_audio {
            match self.meter.first_text(&self.onsets, first_audio, at) {
                Some(delay) => crate::debug!(
                    "first word after {} ms; its audio is {} ms old: \"{}\"",
                    delay.as_millis(),
                    at.saturating_duration_since(first_audio).as_millis(),
                    h.text
                ),
                None => crate::debug!("sentence without a pause before it: \"{}\"", h.text),
            }
        }
        if let (true, Some(last_audio)) = (is_final, last_audio) {
            self.meter.final_text(last_audio, at);
        }

        // Text.
        let text = self.normalizer.apply(&h.text);
        let split = if is_final {
            self.stabilizer.finish(&text)
        } else {
            self.stabilizer.update(&text)
        };

        let Some(open) = self.open.as_mut() else {
            return;
        };
        open.tokens_seen = open.tokens_seen.max(h.token_ms.len());
        let event = CaptionEvent {
            utt: open.utt,
            rev: open.rev,
            stable: split.stable,
            tail: split.tail,
            is_final,
            lang: self.config.lang.clone().or(h.lang),
            speaker: self.config.speaker.clone(),
            audio_ms,
        };
        open.rev += 1;
        open.last = event.clone();
        self.last_text = format!("{}{}", event.stable, event.tail);

        if is_final {
            self.open = None;
            self.utterances += 1;
            if self.config.print_captions {
                println!("{}", event.stable);
            }
            self.transcript.push(event.stable.clone());
        }
        self.publish(event);
    }

    /// Ends the open utterance with the text it has. Used when the engine
    /// that owned it is gone, so no caption is left hanging on screen.
    fn close_open_utterance(&mut self) {
        self.stabilizer.reset();
        let Some(open) = self.open.take() else {
            return;
        };
        let text = format!("{}{}", open.last.stable, open.last.tail);
        if text.is_empty() {
            return;
        }
        let event = CaptionEvent {
            rev: open.rev,
            stable: text.clone(),
            tail: String::new(),
            is_final: true,
            ..open.last
        };
        self.utterances += 1;
        if self.config.print_captions {
            println!("{text}");
        }
        self.transcript.push(text);
        self.publish(event);
    }

    fn on_engine(&mut self, msg: EngineMsg) {
        match msg {
            EngineMsg::Event { epoch, at, event } if epoch == self.epoch => {
                self.last_heard = at;
                match event {
                    EngineEvent::Ready(ready) => {
                        crate::info!(
                            "speech engine ready: {} on {} with {} thread(s), loaded in {:.1} s",
                            ready.engine,
                            ready.provider,
                            ready.threads,
                            ready.load_ms as f64 / 1000.0
                        );
                        self.ready = Some(ready);
                        self.backoff = FIRST_BACKOFF;
                        self.failed_starts = 0;
                        self.publish_status();
                    }
                    EngineEvent::Partial(h) => self.on_hypothesis(h, false, at),
                    EngineEvent::Final(h) => self.on_hypothesis(h, true, at),
                    EngineEvent::Stats(stats) => {
                        if stats.decoded_ms > 0 {
                            self.speed_factor =
                                Some(stats.busy_ms as f64 / stats.decoded_ms as f64);
                        }
                        self.queued_ms = stats.queued_ms;
                        self.skipped_ms = stats.dropped_ms;
                    }
                    EngineEvent::Flushed { .. } => {
                        if self.flushing_since.is_some() {
                            self.done = true;
                        }
                    }
                    EngineEvent::Overrun { dropped_ms, .. } => {
                        crate::warn!(
                            "the speech engine fell behind and skipped {dropped_ms} ms of audio. \
                             This PC needs a lighter setting"
                        );
                        self.skipped_ms += dropped_ms;
                    }
                    EngineEvent::Error { message, fatal } => {
                        crate::warn!("speech engine: {message}");
                        if fatal {
                            self.last_error = Some(message);
                        }
                    }
                    EngineEvent::Unknown => {}
                }
            }
            EngineMsg::Exited { epoch } if epoch == self.epoch => {
                let how = self
                    .engine
                    .as_mut()
                    .map(|e| {
                        // Give the process a moment to report its exit code.
                        for _ in 0..20 {
                            if e.has_exited() {
                                break;
                            }
                            std::thread::sleep(Duration::from_millis(10));
                        }
                        e.exit_description()
                    })
                    .unwrap_or_default();
                if !self.done {
                    self.engine_failed(&how);
                }
            }
            // A message from an engine that was already replaced.
            _ => {}
        }
    }

    fn on_audio(&mut self, frame: AudioFrame) {
        if self.capture_start.is_none() {
            self.capture_start = Some(frame.captured);
        }
        self.frames += 1;
        self.onsets.push(&frame);
        self.watch_for_a_dead_microphone();
        if let (Some(engine), Some(_)) = (self.engine.as_mut(), self.ready.as_ref())
            && engine.send_audio(&frame)
        {
            self.last_audio_sent = Some(Instant::now());
        }
    }

    /// A microphone that is muted in Windows, or blocked by its privacy
    /// settings, still opens but delivers pure zeros. A real room never
    /// does. Say so once, because otherwise nothing seems to happen.
    fn watch_for_a_dead_microphone(&mut self) {
        if !self.config.live_input || self.warned_silent {
            return;
        }
        if self.onsets.level_db > -95.0 {
            self.dead_frames = 0;
            return;
        }
        self.dead_frames += 1;
        if self.dead_frames >= 5 * 1000 / lite_engine_api::FRAME_MS {
            self.warned_silent = true;
            crate::warn!(
                "the microphone is sending pure silence. Is it muted, or is it the wrong \
                 device? `lite devices` lists them. On Windows, also check Settings, \
                 Privacy & security, Microphone: desktop apps must be allowed"
            );
        }
    }

    /// Restarts, time-outs and the status snapshot.
    fn tick(&mut self) -> Result<()> {
        let now = Instant::now();

        if self.config.live_input
            && !self.warned_silent
            && self.frames == 0
            && now.saturating_duration_since(self.started) > Duration::from_secs(5)
        {
            self.warned_silent = true;
            crate::warn!(
                "no sound has arrived from the microphone yet. Is another program holding \
                 it? `lite devices` lists the microphones"
            );
        }

        if self.engine.is_none() && !self.done {
            if self.failed_starts >= MAX_FAILED_STARTS {
                bail!(
                    "the speech engine could not start: {}",
                    self.last_error
                        .clone()
                        .unwrap_or_else(|| "it exited without a message".into())
                );
            }
            if self.next_start.is_none_or(|t| now >= t) {
                self.start_engine();
            }
        }

        if let Some(engine) = &self.engine {
            let quiet = now.saturating_duration_since(self.last_heard);
            let stuck = match &self.ready {
                None => now.saturating_duration_since(engine.started) > LOAD_TIMEOUT,
                Some(_) => {
                    let audio_flowing = self
                        .last_audio_sent
                        .is_some_and(|t| now.saturating_duration_since(t) < Duration::from_secs(1));
                    audio_flowing && quiet > SILENCE_TIMEOUT
                }
            };
            if stuck {
                self.engine_failed("it stopped answering and was shut down");
            }
        }

        if let Some(since) = self.flushing_since
            && now.saturating_duration_since(since) > FLUSH_TIMEOUT
        {
            bail!("the speech engine did not finish the clip in time");
        }

        if now.saturating_duration_since(self.last_status) >= Duration::from_millis(250) {
            self.publish_status();
        }
        Ok(())
    }

    fn publish_status(&mut self) {
        self.last_status = Instant::now();
        let status = self.status();
        *self.outputs.status.lock().unwrap() = status;
    }

    fn delay(&self) -> Delay {
        Delay {
            first_word_ms: self.meter.first_word.quantiles(),
            word_lag_ms: self.meter.word_lag.quantiles(),
            final_lag_ms: self.meter.final_lag.quantiles(),
            paint_ms: self.meter.paint.quantiles(),
        }
    }

    fn audio_s(&self) -> f64 {
        self.frames as f64 * lite_engine_api::FRAME_MS as f64 / 1000.0
    }

    fn status(&self) -> Status {
        Status {
            model: self.config.model_label.clone(),
            input: self.config.input_label.clone(),
            engine_state: self.engine_state(),
            engine: self.ready.clone(),
            engine_pid: self.engine.as_ref().map(|e| e.pid()),
            engine_restarts: self.restarts,
            audio_s: self.audio_s(),
            level_db: (self.onsets.level_db * 10.0).round() / 10.0,
            speed_factor: self.speed_factor.map(|f| (f * 1000.0).round() / 1000.0),
            queued_ms: self.queued_ms,
            skipped_ms: self.skipped_ms,
            utterances: self.utterances,
            delay: self.delay(),
            retractions: self.stabilizer.retractions,
            last_text: self.last_text.clone(),
        }
    }

    fn summary(&self) -> Summary {
        Summary {
            engine: self.ready.clone(),
            audio_s: self.audio_s(),
            speed_factor: self.speed_factor,
            delay: self.delay(),
            utterances: self.utterances,
            engine_restarts: self.restarts,
            skipped_ms: self.skipped_ms,
            retractions: self.stabilizer.retractions,
            transcript: self.transcript.clone(),
        }
    }
}

/// Runs the pipeline until `stop` is set, the queue closes, or (if asked)
/// the audio has ended and the engine has finished it.
///
/// `to_self` must be a sender for the queue `rx` reads from: the engine's
/// reader threads use it.
pub fn run(
    config: PipelineConfig,
    rx: Receiver<PipelineMsg>,
    to_self: SyncSender<PipelineMsg>,
    outputs: Outputs,
    stop: Arc<AtomicBool>,
) -> Result<Summary> {
    let normalizer = Normalizer::new(config.text)?;
    let now = Instant::now();
    let mut p = Pipeline {
        stabilizer: Stabilizer::new(config.agree),
        normalizer,
        config,
        outputs,
        to_self,
        engine: None,
        epoch: 0,
        ready: None,
        restarts: 0,
        failed_starts: 0,
        last_error: None,
        next_start: None,
        backoff: FIRST_BACKOFF,
        last_heard: now,
        last_audio_sent: None,
        onsets: OnsetDetector::default(),
        meter: LatencyMeter::default(),
        open: None,
        next_utt: 0,
        utterances: 0,
        transcript: Vec::new(),
        capture_start: None,
        frames: 0,
        speed_factor: None,
        queued_ms: 0,
        skipped_ms: 0,
        last_text: String::new(),
        last_status: now,
        flushing_since: None,
        done: false,
        started: now,
        dead_frames: 0,
        warned_silent: false,
    };

    while !stop.load(Ordering::Relaxed) && !p.done {
        match rx.recv_timeout(Duration::from_millis(100)) {
            Ok(PipelineMsg::Audio(frame)) => p.on_audio(frame),
            Ok(PipelineMsg::AudioEnded) => {
                if p.config.stop_when_audio_ends && p.flushing_since.is_none() {
                    match p.engine.as_mut() {
                        Some(engine) if p.ready.is_some() => {
                            engine.send_control(Control::Flush);
                            p.flushing_since = Some(Instant::now());
                        }
                        _ => p.done = true,
                    }
                }
            }
            Ok(PipelineMsg::Engine(msg)) => p.on_engine(msg),
            Ok(PipelineMsg::Painted { utt, rev, at }) => p.meter.painted(utt, rev, at),
            Err(RecvTimeoutError::Timeout) => {}
            Err(RecvTimeoutError::Disconnected) => break,
        }
        p.tick()?;
    }

    p.done = true;
    p.close_open_utterance();
    p.engine = None;
    p.publish_status();
    Ok(p.summary())
}

/// Blocks until the engine is ready, so a benchmark does not count model
/// loading as delay. Returns false if `gave_up` turned true first: the
/// caller passes a check for "stop was asked" or "the pipeline has ended".
pub fn wait_until_ready(outputs: &Outputs, gave_up: impl Fn() -> bool) -> bool {
    loop {
        if outputs.status.lock().unwrap().engine_state == EngineState::Ready {
            return true;
        }
        if gave_up() {
            return false;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
}
