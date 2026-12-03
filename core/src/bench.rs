//! `lite bench`: how fast is this PC at captioning, and how late do the
//! words arrive?
//!
//! Each thread count gets two runs over the same clip:
//!
//! 1. **Speed.** The clip goes in as fast as the engine takes it. The result
//!    is how many times faster than real time the model runs, which says how
//!    much room is left.
//! 2. **Live.** The clip is played like a microphone, 20 ms at a time,
//!    through the same pipeline `lite run` uses. The result is the delay a
//!    viewer would see.
//!
//! The report is plain text meant to be pasted into an issue or a chat, and
//! the same numbers are saved as JSON.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, RecvTimeoutError};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, anyhow, bail};
use lite_engine_api::{Control, EngineEvent, Ready, Stats};
use serde::Serialize;
use sysinfo::{Pid, ProcessRefreshKind, ProcessesToUpdate, System};

use crate::audio::wav::{self, Clip};
use crate::engine::{EngineMsg, EngineProc};
use crate::hw::Hardware;
use crate::latency::Quantiles;
use crate::models::Model;
use crate::pipeline::{self, Outputs, PipelineConfig, PipelineMsg, Summary};
use crate::setup::{self, EngineOptions};
use crate::text::ZhScript;

/// The first word of a sentence should be on screen within this time.
pub const FIRST_WORD_TARGET_MS: u32 = 1000;

/// Silence before the first recording and between recordings. Long enough
/// for the engine to close the sentence before.
const GAP_SECONDS: f64 = 1.5;

/// The built-in recordings are played in turn until the clip has this much
/// speech and this many plays. Every play begins after a pause, and that is
/// where the first-word delay is measured, so a handful is needed for a
/// steady figure.
const MIN_SPEECH_SECONDS: f64 = 20.0;
const MIN_PLAYS: usize = 6;

/// A built-in recording is cut to this length, so the benchmark stays short.
/// The cut may fall inside a sentence; that does not matter for timing.
const MAX_RECORDING_SECONDS: f64 = 6.0;

pub struct BenchOptions<'a> {
    pub model: &'a Model,
    pub models_dir: &'a Path,
    pub language: Option<String>,
    /// A recording of the user's own, instead of the model's test clips.
    pub wav: Option<PathBuf>,
    pub threads: Vec<u32>,
    pub note: Option<String>,
    pub zh: Option<ZhScript>,
    pub pause_ms: u32,
    pub max_utterance_s: u32,
    pub agree: usize,
    /// Write the report files next to the working folder.
    pub save: bool,
}

/// CPU time and memory of the engine process over a run.
#[derive(Debug, Clone, Copy, Default, Serialize)]
pub struct Usage {
    /// Average CPU use. 1.0 is one core kept fully busy.
    pub cpu_cores: Option<f64>,
    pub peak_memory_mb: Option<u64>,
}

struct UsageProbe {
    system: System,
    pid: Pid,
    first: Option<(Instant, u64)>,
    last: Option<(Instant, u64)>,
    peak_memory: u64,
}

impl UsageProbe {
    fn new(pid: u32) -> Option<UsageProbe> {
        let mut probe = UsageProbe {
            system: System::new().ok()?,
            pid: Pid::from_u32(pid),
            first: None,
            last: None,
            peak_memory: 0,
        };
        probe.sample();
        Some(probe)
    }

    fn sample(&mut self) {
        self.system.refresh_processes_specifics(
            ProcessesToUpdate::Some(&[self.pid]),
            false,
            ProcessRefreshKind::nothing().with_memory().with_cpu(),
        );
        if let Some(process) = self.system.process(self.pid) {
            let now = (Instant::now(), process.accumulated_cpu_time());
            self.first.get_or_insert(now);
            self.last = Some(now);
            self.peak_memory = self.peak_memory.max(process.memory());
        }
    }

    fn usage(&self) -> Usage {
        let cpu_cores = match (self.first, self.last) {
            (Some((t0, cpu0)), Some((t1, cpu1))) if t1 > t0 => {
                let wall_ms = t1.duration_since(t0).as_secs_f64() * 1000.0;
                (wall_ms > 200.0).then(|| cpu1.saturating_sub(cpu0) as f64 / wall_ms)
            }
            _ => None,
        };
        Usage {
            cpu_cores,
            peak_memory_mb: (self.peak_memory > 0).then_some(self.peak_memory / (1024 * 1024)),
        }
    }
}

struct BenchClip {
    clip: Clip,
    description: String,
}

fn build_clip(options: &BenchOptions) -> Result<BenchClip> {
    let gap = Clip::silence(GAP_SECONDS);
    let mut clip = gap.clone();

    if let Some(path) = &options.wav {
        let own = Clip::load(path)?;
        if own.seconds() < 3.0 {
            bail!(
                "{} is only {:.1} s long. Use at least 10 s of speech",
                path.display(),
                own.seconds()
            );
        }
        clip.append(&own);
        clip.append(&gap);
        return Ok(BenchClip {
            description: format!("{} ({:.1} s)", path.display(), own.seconds()),
            clip,
        });
    }

    let language = options.language.as_deref();
    let listed = options.model.clips_for(language);
    if listed.is_empty() {
        bail!(
            "model \"{}\" has no test recording for {}. Record about 20 s of your own speech \
             with `lite record` and pass it with --wav",
            options.model.id,
            language.map_or("automatic language".to_string(), |l| format!("\"{l}\""))
        );
    }
    let model_dir = options.model.dir(options.models_dir);
    let mut recordings: Vec<Clip> = listed
        .iter()
        .map(|c| Clip::load(&model_dir.join(&c.file)))
        .collect::<Result<_>>()?;
    for recording in &mut recordings {
        let limit = (MAX_RECORDING_SECONDS * lite_engine_api::SAMPLE_RATE as f64) as usize;
        recording.samples.truncate(limit);
    }

    let mut speech = 0.0;
    let mut starts = 0;
    while (speech < MIN_SPEECH_SECONDS || starts < MIN_PLAYS) && starts < 24 {
        let recording = &recordings[starts % recordings.len()];
        clip.append(recording);
        clip.append(&gap);
        speech += recording.seconds();
        starts += 1;
    }
    Ok(BenchClip {
        description: format!(
            "{} test recording{} that came with the model (cut to {:.0} s at most), \
             played {} times in turn, {:.1} s of speech",
            recordings.len(),
            if recordings.len() == 1 { "" } else { "s" },
            MAX_RECORDING_SECONDS,
            starts,
            speech
        ),
        clip,
    })
}

struct Speed {
    ready: Ready,
    /// Share of real time the model needs.
    speed_factor: f64,
    usage: Usage,
}

/// Run 1: the whole clip as fast as the engine takes it.
fn speed_test(options: &BenchOptions, threads: u32, clip: &Clip) -> Result<Speed> {
    let config = setup::engine_config(
        options.model,
        options.models_dir,
        &EngineOptions {
            threads,
            language: options.language.clone(),
            pause_ms: options.pause_ms,
            max_utterance_s: options.max_utterance_s,
            // Nothing may be skipped in a speed test.
            max_lag_ms: 0,
            low_priority: false,
        },
    )?;
    let (tx, rx) = mpsc::channel::<EngineMsg>();
    let mut engine = EngineProc::spawn(&config, 1, move |msg| {
        let _ = tx.send(msg);
    })?;
    let mut probe = UsageProbe::new(engine.pid());

    let next = |limit: Duration| -> Result<Option<EngineEvent>> {
        match rx.recv_timeout(limit) {
            Ok(EngineMsg::Event { event, .. }) => Ok(Some(event)),
            Ok(EngineMsg::Exited { .. }) => {
                Err(anyhow!("the speech engine exited during the test"))
            }
            Err(RecvTimeoutError::Timeout) => Ok(None),
            Err(RecvTimeoutError::Disconnected) => Err(anyhow!("the speech engine went away")),
        }
    };

    let load_deadline = Instant::now() + Duration::from_secs(180);
    let ready = loop {
        match next(Duration::from_millis(200))? {
            Some(EngineEvent::Ready(ready)) => break ready,
            Some(EngineEvent::Error { message, .. }) => {
                bail!("the speech engine reported: {message}")
            }
            _ if Instant::now() > load_deadline => bail!("the model took too long to load"),
            _ => {}
        }
    };

    for index in 0..clip.frame_count() {
        if !engine.send_audio_waiting(clip.frame(index)) {
            bail!("the speech engine stopped taking audio");
        }
    }
    engine.send_control(Control::Flush);

    let deadline = Instant::now() + Duration::from_secs(600);
    let mut flushed = false;
    let mut stats: Option<Stats> = None;
    // After `flushed`, wait for one more report: it has the final counters.
    let mut stats_after_flush = false;
    while !(flushed && stats_after_flush) {
        if Instant::now() > deadline {
            bail!("the speed test did not finish in 10 minutes");
        }
        match next(Duration::from_millis(200))? {
            Some(EngineEvent::Flushed { .. }) => flushed = true,
            Some(EngineEvent::Stats(s)) => {
                stats_after_flush = flushed;
                stats = Some(s);
            }
            Some(EngineEvent::Error { message, .. }) => {
                bail!("the speech engine reported: {message}")
            }
            _ => {}
        }
        if let Some(probe) = probe.as_mut() {
            probe.sample();
        }
    }

    let stats = stats.context("the speech engine sent no counters")?;
    if stats.decoded_ms == 0 {
        bail!("the speech engine decoded no audio");
    }
    Ok(Speed {
        ready,
        speed_factor: stats.busy_ms as f64 / stats.decoded_ms as f64,
        usage: probe.map(|p| p.usage()).unwrap_or_default(),
    })
}

/// Run 2: the clip played like a microphone, through the real pipeline.
fn live_test(options: &BenchOptions, threads: u32, clip: &Clip) -> Result<(Summary, Usage)> {
    let engine_options = EngineOptions {
        threads,
        language: options.language.clone(),
        pause_ms: options.pause_ms,
        max_utterance_s: options.max_utterance_s,
        max_lag_ms: 2000,
        low_priority: true,
    };
    let text = setup::text_options(options.model, options.language.as_deref(), options.zh);
    let config = PipelineConfig {
        engine: setup::engine_config(options.model, options.models_dir, &engine_options)?,
        lang: setup::display_language(options.model, options.language.as_deref(), &text),
        text,
        agree: options.agree,
        model_label: options.model.id.clone(),
        input_label: "benchmark clip".into(),
        speaker: None,
        print_captions: false,
        stop_when_audio_ends: true,
        live_input: false,
    };

    let outputs = Outputs::new();
    let (tx, rx) = mpsc::sync_channel::<PipelineMsg>(1024);
    let stop = Arc::new(AtomicBool::new(false));
    let worker = {
        let (tx, outputs, stop) = (tx.clone(), outputs.clone(), Arc::clone(&stop));
        std::thread::Builder::new()
            .name("pipeline".into())
            .spawn(move || pipeline::run(config, rx, tx, outputs, stop))
            .context("could not start the pipeline thread")?
    };

    // Model loading is not part of the delay being measured.
    let mut usage = Usage::default();
    if pipeline::wait_until_ready(&outputs, || worker.is_finished()) {
        let pid = outputs.status.lock().unwrap().engine_pid;
        let mut probe = pid.and_then(UsageProbe::new);
        let mut frames = 0u32;
        wav::play_paced(clip, false, &stop, |frame| {
            // A full queue drops the frame, as it would for a microphone.
            let _ = tx.try_send(PipelineMsg::Audio(frame));
            frames += 1;
            if frames.is_multiple_of(25)
                && let Some(probe) = probe.as_mut()
            {
                probe.sample();
            }
            !worker.is_finished()
        });
        if let Some(probe) = probe.as_mut() {
            probe.sample();
            usage = probe.usage();
        }
        let _ = tx.send(PipelineMsg::AudioEnded);
    }
    drop(tx);

    let summary = worker
        .join()
        .map_err(|_| anyhow!("the pipeline thread crashed"))??;
    stop.store(true, Ordering::Relaxed);
    Ok((summary, usage))
}

#[derive(Debug, Clone, Serialize)]
struct RunReport {
    threads: u32,
    load_ms: u64,
    /// Share of real time the model needs, from the speed run.
    speed_factor: f64,
    /// Times faster than real time: 1 / speed_factor.
    times_real_time: f64,
    speed_usage: Usage,
    live_usage: Usage,
    first_word_ms: Quantiles,
    word_lag_ms: Quantiles,
    final_lag_ms: Quantiles,
    skipped_ms: u64,
    engine_restarts: u32,
    retractions: u64,
    utterances: u64,
    target: Target,
}

/// How the first-word delay compares with the target.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
enum Target {
    /// Even the slowest 5% are inside.
    Met,
    /// The typical case is inside, the slowest 5% are not.
    Partly,
    NotMet,
    /// The clip had no sentence start that could be timed.
    NotMeasured,
}

fn judge(first_word: &Quantiles, skipped_ms: u64) -> Target {
    if first_word.count == 0 {
        Target::NotMeasured
    } else if skipped_ms > 0 || first_word.p50 > FIRST_WORD_TARGET_MS {
        Target::NotMet
    } else if first_word.p95 > FIRST_WORD_TARGET_MS {
        Target::Partly
    } else {
        Target::Met
    }
}

#[derive(Debug, Clone, Serialize)]
struct Report {
    app: &'static str,
    version: &'static str,
    when_utc: String,
    note: Option<String>,
    hardware: Hardware,
    model: String,
    model_name: String,
    provider: String,
    language: Option<String>,
    clip: String,
    clip_seconds: f64,
    first_word_target_ms: u32,
    runs: Vec<RunReport>,
    heard: Vec<String>,
}

/// UTC date and time from the system clock, without a date library.
/// Returns ("2026-12-04 02:30 UTC", "20261204-023012").
fn timestamps() -> (String, String) {
    let seconds = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    civil(seconds)
}

fn civil(unix_seconds: u64) -> (String, String) {
    let days = (unix_seconds / 86_400) as i64;
    let rest = unix_seconds % 86_400;
    let (hour, minute, second) = (rest / 3600, rest % 3600 / 60, rest % 60);
    // Days since 1970-01-01 to a calendar date (Howard Hinnant's algorithm).
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + i64::from(month <= 2);
    (
        format!("{year:04}-{month:02}-{day:02} {hour:02}:{minute:02} UTC"),
        format!("{year:04}{month:02}{day:02}-{hour:02}{minute:02}{second:02}"),
    )
}

fn quantile_cells(q: &Quantiles) -> String {
    if q.count == 0 {
        format!("{:>5} {:>5} {:>5}", "-", "-", "-")
    } else {
        format!("{:>5} {:>5} {:>5}", q.p50, q.p95, q.max)
    }
}

fn render(report: &Report) -> String {
    let mut out = String::new();
    out.push_str(&format!(
        "LITE Captions benchmark, version {}\n",
        report.version
    ));
    out.push_str(&format!("{}\n", report.when_utc));
    if let Some(note) = &report.note {
        out.push_str(&format!("Note: {note}\n"));
    }
    out.push_str("\nThis PC\n");
    out.push_str(&report.hardware.describe());
    out.push_str("\nTest\n");
    out.push_str(&format!(
        "  Model    {}: {} (runs on {})\n",
        report.model, report.model_name, report.provider
    ));
    if let Some(language) = &report.language {
        out.push_str(&format!("  Language {language}\n"));
    }
    out.push_str(&format!(
        "  Clip     {}; {:.1} s with pauses\n",
        report.clip, report.clip_seconds
    ));

    out.push_str("\nResults (times in ms: typical, slowest 5%, worst)\n");
    out.push_str(
        "  threads   load   speed    memory   CPU live    first word          each word         skipped\n",
    );
    for run in &report.runs {
        let memory = run
            .live_usage
            .peak_memory_mb
            .or(run.speed_usage.peak_memory_mb)
            .map_or("-".to_string(), |mb| format!("{mb} MB"));
        let cpu = run.live_usage.cpu_cores.map_or("-".to_string(), |cores| {
            format!("{:.0}% core", cores * 100.0)
        });
        out.push_str(&format!(
            "  {:>7}  {:>5.1}s  {:>5.1}x  {:>8}  {:>9}   {}   {}  {:>6} ms\n",
            run.threads,
            run.load_ms as f64 / 1000.0,
            run.times_real_time,
            memory,
            cpu,
            quantile_cells(&run.first_word_ms),
            quantile_cells(&run.word_lag_ms),
            run.skipped_ms,
        ));
    }
    out.push_str(
        "  speed: how many times faster than speech the model runs. CPU live: engine load while captioning.\n",
    );

    out.push_str(&format!(
        "\nTarget: the first word of a sentence within {} ms\n",
        report.first_word_target_ms
    ));
    for run in &report.runs {
        let threads = format!(
            "{} thread{}",
            run.threads,
            if run.threads == 1 { ": " } else { "s:" }
        );
        let q = &run.first_word_ms;
        let measured = format!(
            "typical {} ms, slowest 5% {} ms, {} measured",
            q.p50, q.p95, q.count
        );
        let verdict = match run.target {
            Target::Met => format!("met      ({measured})"),
            Target::Partly => format!("partly   ({measured})"),
            Target::NotMet if run.skipped_ms > 0 => format!(
                "NOT met  (the engine fell behind and skipped {} ms of audio)",
                run.skipped_ms
            ),
            Target::NotMet => format!("NOT met  ({measured})"),
            Target::NotMeasured => {
                "not measured (no pause before speech was found in the clip)".to_string()
            }
        };
        out.push_str(&format!("  {threads} {verdict}\n"));
        if run.engine_restarts > 0 {
            out.push_str(&format!(
                "             the engine restarted {} time(s) during the run\n",
                run.engine_restarts
            ));
        }
    }

    out.push_str("\nWhat the engine heard\n");
    if report.heard.is_empty() {
        out.push_str("  (nothing)\n");
    }
    for line in &report.heard {
        out.push_str(&format!("  {line}\n"));
    }
    out
}

pub fn run(options: &BenchOptions) -> Result<()> {
    eprintln!("Looking at this PC ...");
    let hardware = Hardware::detect();
    let bench_clip = build_clip(options)?;
    let clip = &bench_clip.clip;

    let mut runs = Vec::new();
    let mut heard = Vec::new();
    let mut provider = String::from("cpu");
    for &threads in &options.threads {
        eprintln!(
            "Testing with {threads} thread{}: speed ...",
            if threads == 1 { "" } else { "s" }
        );
        let speed = speed_test(options, threads, clip)?;
        provider = speed.ready.provider.clone();
        eprintln!(
            "  {:.1} times faster than speech. Now live, which takes {:.0} s ...",
            1.0 / speed.speed_factor.max(1e-6),
            clip.seconds()
        );
        let (summary, live_usage) = live_test(options, threads, clip)?;
        if heard.is_empty() {
            heard = summary.transcript.clone();
        }
        let first_word = summary.delay.first_word_ms;
        let target = judge(&first_word, summary.skipped_ms);
        runs.push(RunReport {
            threads,
            load_ms: speed.ready.load_ms,
            speed_factor: speed.speed_factor,
            times_real_time: 1.0 / speed.speed_factor.max(1e-6),
            speed_usage: speed.usage,
            live_usage,
            first_word_ms: first_word,
            word_lag_ms: summary.delay.word_lag_ms,
            final_lag_ms: summary.delay.final_lag_ms,
            skipped_ms: summary.skipped_ms,
            engine_restarts: summary.engine_restarts,
            retractions: summary.retractions,
            utterances: summary.utterances,
            target,
        });
    }

    let (when_utc, stamp) = timestamps();
    let report = Report {
        app: "lite-captions",
        version: env!("CARGO_PKG_VERSION"),
        when_utc,
        note: options.note.clone(),
        hardware,
        model: options.model.id.clone(),
        model_name: options.model.name.clone(),
        provider,
        language: options.language.clone(),
        clip: bench_clip.description.clone(),
        clip_seconds: clip.seconds(),
        first_word_target_ms: FIRST_WORD_TARGET_MS,
        runs,
        heard,
    };

    let text = render(&report);
    println!("\n{}", "=".repeat(78));
    println!("{text}");
    println!("{}", "=".repeat(78));

    if options.save {
        let text_path = PathBuf::from(format!("bench-{stamp}.txt"));
        let json_path = PathBuf::from(format!("bench-{stamp}.json"));
        let saved = std::fs::write(&text_path, &text).and_then(|()| {
            std::fs::write(
                &json_path,
                serde_json::to_string_pretty(&report).unwrap_or_default(),
            )
        });
        match saved {
            Ok(()) => eprintln!(
                "Saved as {} and {}. Paste the text between the lines above when you report results.",
                text_path.display(),
                json_path.display()
            ),
            Err(error) => crate::warn!("could not save the report files: {error}"),
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn calendar_dates_are_right() {
        assert_eq!(civil(0).0, "1970-01-01 00:00 UTC");
        assert_eq!(civil(951_782_400).0, "2000-02-29 00:00 UTC");
        assert_eq!(civil(1_796_351_412).0, "2026-12-04 02:30 UTC");
        assert_eq!(civil(1_796_351_412).1, "20261204-023012");
        assert_eq!(civil(4_102_444_799).0, "2099-12-31 23:59 UTC");
    }

    #[test]
    fn the_target_is_judged_on_typical_and_slow_cases() {
        let q = |count, p50, p95| Quantiles {
            count,
            p50,
            p95,
            max: p95,
        };
        assert_eq!(judge(&q(6, 700, 950), 0), Target::Met);
        assert_eq!(judge(&q(6, 700, 1001), 0), Target::Partly);
        assert_eq!(judge(&q(6, 1001, 1300), 0), Target::NotMet);
        assert_eq!(judge(&q(6, 700, 950), 40), Target::NotMet);
        assert_eq!(judge(&q(0, 0, 0), 0), Target::NotMeasured);
    }

    #[test]
    fn a_report_reads_well() {
        let q = |p50, p95, max| Quantiles {
            count: 8,
            p50,
            p95,
            max,
        };
        let run = |threads, p95, skipped| RunReport {
            threads,
            load_ms: 1650,
            speed_factor: 0.09,
            times_real_time: 11.1,
            speed_usage: Usage::default(),
            live_usage: Usage {
                cpu_cores: Some(0.12),
                peak_memory_mb: Some(310),
            },
            first_word_ms: q(640, p95, p95 + 20),
            word_lag_ms: q(250, 330, 400),
            final_lag_ms: q(700, 900, 950),
            skipped_ms: skipped,
            engine_restarts: 0,
            retractions: 0,
            utterances: 8,
            target: judge(&q(640, p95, p95 + 20), skipped),
        };
        let report = Report {
            app: "lite-captions",
            version: "0.0.1",
            when_utc: "2026-12-04 02:30 UTC".into(),
            note: Some("game running".into()),
            hardware: Hardware {
                system: "Windows 11".into(),
                arch: "x86_64".into(),
                cpu: "Test CPU".into(),
                physical_cores: Some(6),
                logical_cores: 12,
                cpu_features: vec!["AVX2"],
                memory_total_mb: 32_000,
                memory_available_mb: 20_000,
                gpus: vec![],
            },
            model: "zh-en".into(),
            model_name: "Streaming Zipformer".into(),
            provider: "cpu".into(),
            language: None,
            clip: "4 test recordings".into(),
            clip_seconds: 34.6,
            first_word_target_ms: FIRST_WORD_TARGET_MS,
            runs: vec![run(1, 810, 0), run(2, 1200, 0), run(4, 700, 500)],
            heard: vec!["昨天是 monday".into()],
        };
        let text = render(&report);
        assert!(text.contains("Note: game running"));
        assert!(
            text.contains("1 thread:  met      (typical 640 ms, slowest 5% 810 ms, 8 measured)")
        );
        assert!(text.contains("2 threads: partly   (typical 640 ms, slowest 5% 1200 ms"));
        assert!(text.contains("4 threads: NOT met  (the engine fell behind"));
        assert!(text.contains("12% core"));
        assert!(text.contains("昨天是 monday"));
        // The JSON form has the same content.
        let json = serde_json::to_value(&report).unwrap();
        assert_eq!(json["runs"][0]["first_word_ms"]["p95"], 810);
    }
}
