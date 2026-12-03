//! Protocol shared by the LITE core, its engine workers and, later, helper
//! devices.
//!
//! An engine worker is a separate process. The core sends it speech audio and
//! control messages, and the worker sends hypotheses back.
//!
//! On a local pipe:
//!
//! * core -> engine: binary frames, `[kind: u8][len: u32 little endian][payload]`.
//!   `kind` is [`kind::AUDIO`] (payload: 16-bit little-endian PCM, mono,
//!   16 kHz) or [`kind::CONTROL`] (payload: one [`Control`] as JSON).
//! * engine -> core: one [`EngineEvent`] as JSON per line.
//!
//! The same messages are meant to travel in WebSocket frames when the engine
//! runs on another device, so nothing here depends on pipes.
//!
//! "Stream time" means a position in the audio the engine has received since
//! it started, in milliseconds. The core maps stream time back to the moment
//! that audio was captured. That is how delay is measured the same way for
//! every engine and every device.

use std::io::{self, Read, Write};

use serde::{Deserialize, Serialize};

/// Version of the messages in this file. An engine reports it in [`Ready`].
pub const PROTOCOL_VERSION: u32 = 1;

/// Sample rate of all audio sent to engines.
pub const SAMPLE_RATE: u32 = 16_000;

/// Length of one audio frame as the core sends it.
pub const FRAME_MS: u32 = 20;

/// Samples in one audio frame.
pub const FRAME_SAMPLES: usize = (SAMPLE_RATE * FRAME_MS / 1000) as usize;

/// Largest frame payload either side accepts. One second of audio is 32 kB,
/// so anything near this limit means the byte stream is corrupt.
pub const MAX_FRAME_LEN: usize = 1 << 20;

/// Frame kinds for the core -> engine direction.
pub mod kind {
    /// 16-bit little-endian PCM, mono, 16 kHz.
    pub const AUDIO: u8 = 1;
    /// One `Control` message as UTF-8 JSON.
    pub const CONTROL: u8 = 2;
}

/// Converts a stream position in samples to milliseconds.
pub fn samples_to_ms(samples: u64) -> u64 {
    samples * 1000 / SAMPLE_RATE as u64
}

/// True for scripts written without spaces between words: Chinese,
/// Japanese, Thai. Text in these scripts can be cut between any two
/// characters, which both the engine workers and the core rely on.
pub fn is_unspaced_script(c: char) -> bool {
    matches!(c as u32,
        0x2E80..=0x303F      // CJK radicals and punctuation
        | 0x3040..=0x30FF    // Hiragana, Katakana
        | 0x3400..=0x4DBF    // CJK extension A
        | 0x4E00..=0x9FFF    // CJK unified ideographs
        | 0xF900..=0xFAFF    // CJK compatibility ideographs
        | 0xFF00..=0xFF60    // Fullwidth forms
        | 0xFFE0..=0xFFEF
        | 0x0E00..=0x0E7F    // Thai
        | 0x20000..=0x2FA1F  // CJK extensions B and later
    )
}

// ---------------------------------------------------------------------------
// Messages
// ---------------------------------------------------------------------------

/// A control message from the core to an engine.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "cmd", rename_all = "snake_case")]
pub enum Control {
    /// Finish the current utterance now: decode what is buffered, send a
    /// `final` if there is text, then send `flushed`.
    Flush,
    /// Drop the current utterance without sending a `final`.
    Reset,
    /// Exit cleanly.
    Shutdown,
}

/// The first message an engine sends, once its model is loaded.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Ready {
    pub protocol: u32,
    /// Engine family, for example `sherpa-onnx`.
    pub engine: String,
    /// Version of the engine worker.
    pub engine_version: String,
    /// Model label as given on the command line.
    pub model: String,
    /// Device the model runs on, for example `cpu` or `cuda`.
    pub provider: String,
    pub threads: u32,
    pub sample_rate: u32,
    /// Time from process start until the model was ready.
    pub load_ms: u64,
}

/// What the engine currently believes one utterance says.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct Hypothesis {
    /// Utterance number, counted by this engine process from zero.
    pub utt: u64,
    /// The whole text of the utterance so far.
    pub text: String,
    /// Model tokens, when the engine has them. Used for timing only.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tokens: Vec<String>,
    /// Stream time of the audio each token came from. Same length as
    /// `tokens`, or empty when the engine has no timings.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub token_ms: Vec<u64>,
    /// Stream time at which this utterance began.
    pub start_ms: u64,
    /// Stream time of the newest audio the engine had consumed when it
    /// produced this message.
    pub audio_ms: u64,
    /// Language tag, when the engine knows it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lang: Option<String>,
}

/// Counters an engine reports about once per second.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct Stats {
    /// Stream time of the newest audio received.
    pub audio_ms: u64,
    /// Audio the model has consumed since the engine started.
    pub decoded_ms: u64,
    /// Wall-clock time spent decoding since the engine started.
    pub busy_ms: u64,
    /// Audio waiting inside the engine right now.
    pub queued_ms: u64,
    /// Audio thrown away so far to stay live.
    pub dropped_ms: u64,
}

/// A message from an engine to the core.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum EngineEvent {
    Ready(Ready),
    /// The utterance is still open and its text may change.
    Partial(Hypothesis),
    /// The utterance is closed. Its text will not change again.
    Final(Hypothesis),
    Stats(Stats),
    /// Answer to [`Control::Flush`]: everything received before the flush has
    /// been decoded.
    Flushed {
        audio_ms: u64,
    },
    /// The engine fell behind and skipped ahead to stay live.
    Overrun {
        dropped_ms: u64,
        audio_ms: u64,
    },
    Error {
        message: String,
        fatal: bool,
    },
    /// A message type this build does not know. Ignored.
    #[serde(other)]
    Unknown,
}

/// What the core publishes to overlays and every other output.
///
/// `stable` is text that will not change. `tail` is the newest guess and may
/// still change. Together they are the whole utterance so far.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct CaptionEvent {
    /// Utterance number, unique for as long as the core runs.
    pub utt: u64,
    /// Counts up with every change to the same utterance.
    pub rev: u32,
    pub stable: String,
    pub tail: String,
    #[serde(rename = "final")]
    pub is_final: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lang: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub speaker: Option<String>,
    /// Capture time of the newest audio in this event, in milliseconds since
    /// the core started capturing.
    pub audio_ms: u64,
}

// ---------------------------------------------------------------------------
// Core -> engine frames
// ---------------------------------------------------------------------------

/// Writes one frame. Does not flush.
pub fn write_frame<W: Write>(w: &mut W, kind: u8, payload: &[u8]) -> io::Result<()> {
    if payload.len() > MAX_FRAME_LEN {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "frame payload too large",
        ));
    }
    let mut header = [0u8; 5];
    header[0] = kind;
    header[1..5].copy_from_slice(&(payload.len() as u32).to_le_bytes());
    w.write_all(&header)?;
    w.write_all(payload)
}

/// Reads one frame into `payload` and returns its kind.
///
/// Returns `Ok(None)` when the stream ended cleanly between two frames.
pub fn read_frame<R: Read>(r: &mut R, payload: &mut Vec<u8>) -> io::Result<Option<u8>> {
    let mut header = [0u8; 5];
    loop {
        match r.read(&mut header[..1]) {
            Ok(0) => return Ok(None),
            Ok(_) => break,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    r.read_exact(&mut header[1..])?;
    let len = u32::from_le_bytes([header[1], header[2], header[3], header[4]]) as usize;
    if len > MAX_FRAME_LEN {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("frame of {len} bytes is over the limit"),
        ));
    }
    payload.resize(len, 0);
    r.read_exact(payload)?;
    Ok(Some(header[0]))
}

/// Writes one audio frame. `scratch` is reused between calls.
pub fn write_audio<W: Write>(w: &mut W, samples: &[i16], scratch: &mut Vec<u8>) -> io::Result<()> {
    scratch.clear();
    scratch.reserve(samples.len() * 2);
    for s in samples {
        scratch.extend_from_slice(&s.to_le_bytes());
    }
    write_frame(w, kind::AUDIO, scratch)
}

/// Writes one control frame and flushes.
pub fn write_control<W: Write>(w: &mut W, control: &Control) -> io::Result<()> {
    let json = serde_json::to_vec(control).map_err(io::Error::other)?;
    write_frame(w, kind::CONTROL, &json)?;
    w.flush()
}

/// Parses the payload of a control frame.
pub fn parse_control(payload: &[u8]) -> serde_json::Result<Control> {
    serde_json::from_slice(payload)
}

/// Decodes an audio payload to samples in the range -1.0 to 1.0.
/// A trailing odd byte is ignored.
pub fn pcm_to_f32(payload: &[u8]) -> Vec<f32> {
    let (pairs, _odd_byte) = payload.as_chunks::<2>();
    pairs
        .iter()
        .map(|pair| i16::from_le_bytes(*pair) as f32 / 32768.0)
        .collect()
}

// ---------------------------------------------------------------------------
// Engine -> core lines
// ---------------------------------------------------------------------------

/// Writes one event as a JSON line and flushes.
pub fn write_event<W: Write>(w: &mut W, event: &EngineEvent) -> io::Result<()> {
    serde_json::to_writer(&mut *w, event).map_err(io::Error::other)?;
    w.write_all(b"\n")?;
    w.flush()
}

/// Parses one line written by [`write_event`].
pub fn parse_event(line: &str) -> serde_json::Result<EngineEvent> {
    serde_json::from_str(line)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frames_round_trip() {
        let mut bytes = Vec::new();
        let mut scratch = Vec::new();
        write_audio(&mut bytes, &[0, 1, -1, i16::MAX, i16::MIN], &mut scratch).unwrap();
        write_control(&mut bytes, &Control::Flush).unwrap();

        let mut r = io::Cursor::new(bytes);
        let mut payload = Vec::new();

        assert_eq!(read_frame(&mut r, &mut payload).unwrap(), Some(kind::AUDIO));
        let samples = pcm_to_f32(&payload);
        assert_eq!(samples.len(), 5);
        assert_eq!(samples[0], 0.0);
        assert!((samples[3] - 0.99997).abs() < 1e-4);
        assert_eq!(samples[4], -1.0);

        assert_eq!(
            read_frame(&mut r, &mut payload).unwrap(),
            Some(kind::CONTROL)
        );
        assert_eq!(parse_control(&payload).unwrap(), Control::Flush);

        assert_eq!(read_frame(&mut r, &mut payload).unwrap(), None);
    }

    #[test]
    fn an_odd_trailing_byte_of_audio_is_ignored() {
        assert_eq!(pcm_to_f32(&[0x00, 0x40, 0x7f]), vec![0.5]);
        assert!(pcm_to_f32(&[0x01]).is_empty());
    }

    #[test]
    fn truncated_frame_is_an_error() {
        let mut bytes = Vec::new();
        write_frame(&mut bytes, kind::AUDIO, &[1, 2, 3, 4]).unwrap();
        bytes.truncate(bytes.len() - 1);
        let mut payload = Vec::new();
        assert!(read_frame(&mut io::Cursor::new(bytes), &mut payload).is_err());
    }

    #[test]
    fn oversized_frame_is_rejected() {
        let mut bytes = vec![kind::AUDIO];
        bytes.extend_from_slice(&(MAX_FRAME_LEN as u32 + 1).to_le_bytes());
        let mut payload = Vec::new();
        assert!(read_frame(&mut io::Cursor::new(bytes), &mut payload).is_err());
    }

    #[test]
    fn events_round_trip() {
        let hyp = Hypothesis {
            utt: 3,
            text: "今天 hello".into(),
            tokens: vec!["今".into(), "天".into(), " hello".into()],
            token_ms: vec![100, 300, 620],
            start_ms: 40,
            audio_ms: 900,
            lang: Some("zh".into()),
        };
        for event in [
            EngineEvent::Partial(hyp.clone()),
            EngineEvent::Final(hyp),
            EngineEvent::Flushed { audio_ms: 12 },
            EngineEvent::Stats(Stats::default()),
        ] {
            let mut line = Vec::new();
            write_event(&mut line, &event).unwrap();
            assert_eq!(line.last(), Some(&b'\n'));
            let text = std::str::from_utf8(&line).unwrap();
            assert_eq!(text.matches('\n').count(), 1);
            assert_eq!(parse_event(text.trim_end()).unwrap(), event);
        }
    }

    #[test]
    fn unknown_event_types_are_tolerated() {
        let event = parse_event(r#"{"type":"something_new","x":1}"#).unwrap();
        assert_eq!(event, EngineEvent::Unknown);
    }

    #[test]
    fn caption_event_uses_the_documented_field_names() {
        let event = CaptionEvent {
            utt: 412,
            rev: 7,
            stable: "今天我們來玩".into(),
            tail: "新的".into(),
            is_final: false,
            lang: Some("zh-TW".into()),
            speaker: Some("host".into()),
            audio_ms: 1_834_220,
        };
        let json: serde_json::Value = serde_json::to_value(&event).unwrap();
        assert_eq!(json["final"], false);
        assert_eq!(json["stable"], "今天我們來玩");
        assert_eq!(json["audio_ms"], 1_834_220);
    }
}
