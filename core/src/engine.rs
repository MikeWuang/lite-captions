//! One engine worker process: start it, feed it, listen to it and notice
//! when it dies.
//!
//! The core never loads model code. A model runs in a worker process, and
//! this file is the only place that touches that process. If a worker
//! crashes or hangs, the pipeline starts another one.

use std::collections::VecDeque;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::PathBuf;
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc::{self, SyncSender, TrySendError};
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use lite_engine_api::{self as api, Control, EngineEvent, SAMPLE_RATE};

use crate::audio::AudioFrame;

/// How to start an engine worker.
#[derive(Debug, Clone)]
pub struct EngineConfig {
    /// The worker program.
    pub program: PathBuf,
    /// Folder the worker starts in. Model files are named relative to it.
    pub model_dir: PathBuf,
    /// Arguments for the worker.
    pub args: Vec<String>,
    /// Run the worker below normal priority, so the game and OBS go first.
    /// Windows only for now.
    #[cfg_attr(not(windows), allow(dead_code))]
    pub low_priority: bool,
}

/// What the reader threads report to the pipeline.
#[derive(Debug)]
pub enum EngineMsg {
    /// A message from the worker, with the moment it arrived.
    Event {
        epoch: u32,
        at: Instant,
        event: EngineEvent,
    },
    /// The worker closed its output: it exited or crashed.
    Exited { epoch: u32 },
}

enum Outgoing {
    Audio(Vec<i16>),
    Control(Control),
}

/// Frames that may wait for the writer thread: one second of audio. The
/// worker reads its input at once, so this only fills if it is frozen.
const WRITER_QUEUE: usize = 50;

/// How much of the "what was sent when" log is kept.
const SENT_LOG_SECONDS: u64 = 120;

pub struct EngineProc {
    child: Child,
    to_writer: Option<SyncSender<Outgoing>>,
    pub started: Instant,
    /// Samples handed to the worker so far. This is the worker's stream time.
    sent_samples: u64,
    /// For each frame sent: the stream position of its end, and when that
    /// audio was captured.
    sent_log: VecDeque<(u64, Instant)>,
    /// Frames not sent because the worker was not taking input.
    pub dropped_frames: u64,
}

impl EngineProc {
    /// Starts a worker. `sink` receives everything the worker says, on a
    /// reader thread. `epoch` is stamped on those messages, so the caller
    /// can tell them from the messages of a worker it has replaced.
    pub fn spawn(
        config: &EngineConfig,
        epoch: u32,
        sink: impl Fn(EngineMsg) + Send + 'static,
    ) -> Result<EngineProc> {
        let mut command = Command::new(&config.program);
        command
            .args(&config.args)
            .current_dir(&config.model_dir)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());

        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            const CREATE_NO_WINDOW: u32 = 0x0800_0000;
            const BELOW_NORMAL_PRIORITY_CLASS: u32 = 0x0000_4000;
            let mut flags = CREATE_NO_WINDOW;
            if config.low_priority {
                flags |= BELOW_NORMAL_PRIORITY_CLASS;
            }
            command.creation_flags(flags);
        }

        let mut child = command.spawn().with_context(|| {
            format!(
                "could not start the engine program {}",
                config.program.display()
            )
        })?;

        let stdin = child.stdin.take().context("engine has no input pipe")?;
        let stdout = child.stdout.take().context("engine has no output pipe")?;
        let stderr = child.stderr.take().context("engine has no log pipe")?;

        // Writer: the only thread that can block on a frozen worker.
        let (to_writer, from_pipeline) = mpsc::sync_channel::<Outgoing>(WRITER_QUEUE);
        std::thread::Builder::new()
            .name(format!("engine-{epoch}-in"))
            .spawn(move || {
                let mut pipe = BufWriter::with_capacity(1 << 14, stdin);
                let mut scratch = Vec::new();
                let mut write = |msg: Outgoing, pipe: &mut BufWriter<ChildStdin>| match msg {
                    Outgoing::Audio(samples) => api::write_audio(pipe, &samples, &mut scratch),
                    Outgoing::Control(control) => api::write_control(pipe, &control),
                };
                while let Ok(first) = from_pipeline.recv() {
                    if write(first, &mut pipe).is_err() {
                        return;
                    }
                    // Send everything else that is waiting before flushing.
                    while let Ok(next) = from_pipeline.try_recv() {
                        if write(next, &mut pipe).is_err() {
                            return;
                        }
                    }
                    if pipe.flush().is_err() {
                        return;
                    }
                }
                // The channel closed: dropping the pipe tells the worker to exit.
            })
            .context("could not start the engine writer thread")?;

        // Reader: protocol lines.
        std::thread::Builder::new()
            .name(format!("engine-{epoch}-out"))
            .spawn(move || {
                let reader = BufReader::new(stdout);
                for line in reader.lines() {
                    let Ok(line) = line else { break };
                    let at = Instant::now();
                    match api::parse_event(&line) {
                        Ok(event) => sink(EngineMsg::Event { epoch, at, event }),
                        Err(_) => {
                            crate::debug!("engine wrote a line that is not a message: {line}")
                        }
                    }
                }
                sink(EngineMsg::Exited { epoch });
            })
            .context("could not start the engine reader thread")?;

        // Log: whatever the model runtime prints.
        std::thread::Builder::new()
            .name(format!("engine-{epoch}-log"))
            .spawn(move || {
                for line in BufReader::new(stderr).lines() {
                    let Ok(line) = line else { break };
                    if !line.trim().is_empty() {
                        crate::info!("[engine] {line}");
                    }
                }
            })
            .context("could not start the engine log thread")?;

        Ok(EngineProc {
            child,
            to_writer: Some(to_writer),
            started: Instant::now(),
            sent_samples: 0,
            sent_log: VecDeque::new(),
            dropped_frames: 0,
        })
    }

    /// Hands one frame to the worker. Returns false if it was dropped
    /// because the worker is not taking input.
    pub fn send_audio(&mut self, frame: &AudioFrame) -> bool {
        let Some(to_writer) = &self.to_writer else {
            return false;
        };
        match to_writer.try_send(Outgoing::Audio(frame.samples.clone())) {
            Ok(()) => {
                self.sent_samples += frame.samples.len() as u64;
                self.sent_log.push_back((self.sent_samples, frame.captured));
                let keep_from = self
                    .sent_samples
                    .saturating_sub(SENT_LOG_SECONDS * SAMPLE_RATE as u64);
                while self
                    .sent_log
                    .front()
                    .is_some_and(|(end, _)| *end < keep_from)
                {
                    self.sent_log.pop_front();
                }
                true
            }
            Err(TrySendError::Full(_)) | Err(TrySendError::Disconnected(_)) => {
                self.dropped_frames += 1;
                false
            }
        }
    }

    /// Hands one frame to the worker and waits if its queue is full. For
    /// speed tests, where nothing may be dropped. Returns false if the
    /// worker is gone.
    pub fn send_audio_waiting(&mut self, samples: Vec<i16>) -> bool {
        let Some(to_writer) = &self.to_writer else {
            return false;
        };
        self.sent_samples += samples.len() as u64;
        to_writer.send(Outgoing::Audio(samples)).is_ok()
    }

    /// The worker's process id.
    pub fn pid(&self) -> u32 {
        self.child.id()
    }

    /// Sends a control message. Waits for room, so call it only when the
    /// worker is known to be alive.
    pub fn send_control(&mut self, control: Control) -> bool {
        match &self.to_writer {
            Some(to_writer) => to_writer.send(Outgoing::Control(control)).is_ok(),
            None => false,
        }
    }

    /// When the audio at a stream time was captured. `None` if that is too
    /// long ago to know.
    pub fn captured_at(&self, stream_ms: u64) -> Option<Instant> {
        let position = stream_ms * SAMPLE_RATE as u64 / 1000;
        let index = self.sent_log.partition_point(|(end, _)| *end < position);
        match self.sent_log.get(index) {
            Some((end, captured)) => {
                if index == 0 && position + api::FRAME_SAMPLES as u64 * 2 < *end {
                    // Older than the oldest frame in the log.
                    return None;
                }
                let before = Duration::from_secs_f64((*end - position) as f64 / SAMPLE_RATE as f64);
                Some(captured.checked_sub(before).unwrap_or(*captured))
            }
            // Later than anything sent: the newest frame is the best answer.
            None => self.sent_log.back().map(|(_, captured)| *captured),
        }
    }

    /// True once the worker process has exited.
    pub fn has_exited(&mut self) -> bool {
        matches!(self.child.try_wait(), Ok(Some(_)))
    }

    /// Describes how the worker ended, for the log.
    pub fn exit_description(&mut self) -> String {
        match self.child.try_wait() {
            Ok(Some(status)) => status.to_string(),
            Ok(None) => "still running".to_string(),
            Err(error) => format!("unknown ({error})"),
        }
    }

    /// Stops the worker: asks first, then kills.
    pub fn stop(&mut self) {
        // Closing the input pipe is the polite request.
        self.to_writer = None;
        let deadline = Instant::now() + Duration::from_millis(500);
        while Instant::now() < deadline {
            if self.has_exited() {
                return;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl Drop for EngineProc {
    fn drop(&mut self) {
        self.stop();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn proc_with_log(frames: u64) -> (EngineProc, Instant) {
        // A child that exits at once is enough to test the bookkeeping.
        let child = Command::new(std::env::current_exe().unwrap())
            .arg("--list")
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        let t0 = Instant::now();
        let mut log = VecDeque::new();
        for i in 1..=frames {
            log.push_back((i * 320, t0 + Duration::from_millis(20 * i)));
        }
        let proc = EngineProc {
            child,
            to_writer: None,
            started: t0,
            sent_samples: frames * 320,
            sent_log: log,
            dropped_frames: 0,
        };
        (proc, t0)
    }

    #[test]
    fn stream_time_maps_back_to_capture_time() {
        let (proc, t0) = proc_with_log(100);
        // The end of frame 10 is at 200 ms and was captured at t0 + 200 ms.
        assert_eq!(proc.captured_at(200), Some(t0 + Duration::from_millis(200)));
        // Halfway through frame 10.
        assert_eq!(proc.captured_at(190), Some(t0 + Duration::from_millis(190)));
        // Past the end: the newest frame.
        assert_eq!(
            proc.captured_at(5_000),
            Some(t0 + Duration::from_millis(2_000))
        );
    }

    #[test]
    fn audio_older_than_the_log_is_unknown() {
        let (mut proc, _) = proc_with_log(100);
        for _ in 0..50 {
            proc.sent_log.pop_front();
        }
        assert_eq!(proc.captured_at(100), None);
        assert!(proc.captured_at(1_500).is_some());
    }
}
