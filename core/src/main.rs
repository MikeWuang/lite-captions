//! LITE Captions: the core program.
//!
//! `lite run` captions a microphone and serves the overlay page for OBS.
//! `lite bench` measures what this PC can do. The other commands help with
//! models and devices.

mod audio;
mod bench;
mod engine;
mod hw;
mod latency;
mod log;
mod models;
mod pipeline;
mod server;
mod setup;
mod stabilizer;
mod text;

use std::io::{IsTerminal, Write};
use std::net::IpAddr;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc;
use std::time::Duration;

use anyhow::{Context, Result, bail};
use clap::{Args, Parser, Subcommand};

use crate::audio::wav::{self, Clip};
use crate::models::Manifest;
use crate::pipeline::{Outputs, PipelineConfig, PipelineMsg, Summary};
use crate::setup::EngineOptions;
use crate::text::ZhScript;

#[derive(Parser)]
#[command(
    name = "lite",
    version,
    about = "LITE Captions: live captions for streamers, running on your own PC",
    after_help = "Start with:  lite run     then add the address it prints to OBS as a Browser source.\n\
                  Measure with: lite bench"
)]
struct Cli {
    /// Folder for downloaded models. Default: `models` next to this program.
    #[arg(long, global = true, env = "LITE_MODELS_DIR", value_name = "FOLDER")]
    models_dir: Option<PathBuf>,
    /// Print more about what is going on.
    #[arg(long, short, global = true)]
    verbose: bool,
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Caption the microphone and serve the overlay page for OBS.
    Run(RunArgs),
    /// Measure speed and delay on this PC and print a report.
    Bench(BenchArgs),
    /// List the speech models, or download one.
    Models {
        #[command(subcommand)]
        action: ModelsCommand,
    },
    /// List the microphones.
    Devices,
    /// Record the microphone to a WAV file, to use with `bench --wav`.
    Record(RecordArgs),
    /// Show what LITE can tell about this PC.
    Hw,
}

#[derive(Subcommand)]
enum ModelsCommand {
    /// Show the models and which are downloaded.
    List,
    /// Download a model.
    Get {
        /// Model name, as shown by `lite models list`.
        id: String,
        /// Do not ask before downloading.
        #[arg(long, short)]
        yes: bool,
    },
}

/// Options shared by `run` and `bench`.
#[derive(Args, Clone)]
struct SpeechArgs {
    /// Which model to use. Leave out to be asked.
    #[arg(long, short, value_name = "NAME")]
    model: Option<String>,
    /// Language you speak, for models that need to be told (for example ja).
    #[arg(long, short, value_name = "CODE")]
    language: Option<String>,
    /// Chinese characters: keep as written, tw (Traditional), or twp
    /// (Traditional with Taiwan wording). Default: tw for models that write
    /// Simplified.
    #[arg(long, value_enum, value_name = "MODE")]
    zh: Option<ZhScript>,
    /// Silence that ends a sentence, in milliseconds.
    #[arg(long, default_value_t = 600, value_name = "MS")]
    pause_ms: u32,
    /// Longest sentence before it is cut, in seconds.
    #[arg(long, default_value_t = 10, value_name = "S")]
    max_sentence_s: u32,
    /// How many updates in a row must agree before words count as settled.
    #[arg(long, default_value_t = 2, value_name = "N")]
    agree: usize,
    /// Download a missing model without asking.
    #[arg(long, short)]
    yes: bool,
}

#[derive(Args)]
struct RunArgs {
    #[command(flatten)]
    speech: SpeechArgs,
    /// Where the sound comes from: `mic`, or a WAV file to play instead.
    #[arg(long, short, default_value = "mic", value_name = "mic|FILE")]
    input: String,
    /// Which microphone: a number from `lite devices`, or part of its name.
    #[arg(long, short, value_name = "NAME")]
    device: Option<String>,
    /// Play a WAV file again and again.
    #[arg(long = "loop")]
    repeat: bool,
    /// CPU threads for the model. Default: what suits the model.
    #[arg(long, short, value_name = "N")]
    threads: Option<u32>,
    /// Port of the local web server.
    #[arg(long, short, default_value_t = 17777)]
    port: u16,
    /// Address to listen on. The default only accepts this PC.
    #[arg(long, default_value = "127.0.0.1", value_name = "ADDRESS")]
    listen: IpAddr,
    /// Run the engine at normal priority. By default it runs below normal,
    /// so a game and OBS go first.
    #[arg(long)]
    normal_priority: bool,
}

#[derive(Args)]
struct BenchArgs {
    #[command(flatten)]
    speech: SpeechArgs,
    /// A recording of your own to test with, instead of the model's clips.
    #[arg(long, value_name = "FILE")]
    wav: Option<PathBuf>,
    /// Thread counts to test, separated by commas. Default: 1,2,4, as far
    /// as this CPU has them.
    #[arg(long, short, value_delimiter = ',', value_name = "LIST")]
    threads: Vec<u32>,
    /// A few words about the conditions, for the report: "idle", "in game".
    #[arg(long, value_name = "TEXT")]
    note: Option<String>,
    /// Do not write the report files.
    #[arg(long)]
    no_save: bool,
}

#[derive(Args)]
struct RecordArgs {
    /// File to write.
    #[arg(long, short, default_value = "my-voice.wav", value_name = "FILE")]
    out: PathBuf,
    /// How long to record.
    #[arg(long, short, default_value_t = 20, value_name = "S")]
    seconds: u32,
    /// Which microphone: a number from `lite devices`, or part of its name.
    #[arg(long, short, value_name = "NAME")]
    device: Option<String>,
}

fn main() {
    let cli = Cli::parse();
    log::init(cli.verbose);
    if let Err(error) = dispatch(cli) {
        eprintln!("\nlite: {error:#}");
        std::process::exit(1);
    }
}

fn dispatch(cli: Cli) -> Result<()> {
    let models_dir = models::models_dir(cli.models_dir.as_deref())?;
    match cli.command {
        Command::Run(args) => run(args, models_dir),
        Command::Bench(args) => bench(args, models_dir),
        Command::Models { action } => models_command(action, models_dir),
        Command::Devices => devices(),
        Command::Record(args) => record(args),
        Command::Hw => {
            print!("{}", hw::Hardware::detect().describe());
            Ok(())
        }
    }
}

fn models_command(action: ModelsCommand, models_dir: PathBuf) -> Result<()> {
    let manifest = Manifest::load()?;
    match action {
        ModelsCommand::List => {
            println!("Models folder: {}", models_dir.display());
            for model in &manifest.models {
                println!("{}", model.summary_line(&models_dir));
                println!("       {}", model.about);
                println!("       Licence: {} ({})", model.license, model.license_url);
            }
            Ok(())
        }
        ModelsCommand::Get { id, yes } => {
            let model = manifest.find(&id)?;
            if model.is_installed(&models_dir) {
                println!("Model \"{id}\" is already downloaded.");
                return Ok(());
            }
            models::ensure_installed(model, &models_dir, yes)
        }
    }
}

#[cfg(feature = "mic")]
fn devices() -> Result<()> {
    let list = audio::mic::list()?;
    if list.is_empty() {
        println!("No microphones found.");
    }
    for mic in list {
        println!(
            "{:>2}  {}{}\n      {}",
            mic.index,
            mic.name,
            if mic.is_default { "  (default)" } else { "" },
            mic.format
        );
    }
    Ok(())
}

#[cfg(not(feature = "mic"))]
fn devices() -> Result<()> {
    bail!("this build has no microphone support")
}

#[cfg(feature = "mic")]
fn record(args: RecordArgs) -> Result<()> {
    use lite_engine_api::SAMPLE_RATE;
    let (tx, rx) = mpsc::channel::<Vec<i16>>();
    let mic = audio::mic::Mic::start(args.device.as_deref(), move |frame| {
        let _ = tx.send(frame.samples);
    })?;
    eprintln!(
        "Recording {} s from \"{}\". Speak now.",
        args.seconds, mic.name
    );
    let wanted = args.seconds as usize * SAMPLE_RATE as usize;
    let mut samples: Vec<i16> = Vec::with_capacity(wanted);
    while samples.len() < wanted {
        match rx.recv_timeout(Duration::from_secs(3)) {
            Ok(frame) => samples.extend(frame),
            Err(_) => bail!("the microphone stopped sending sound"),
        }
    }
    drop(mic);
    samples.truncate(wanted);

    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: SAMPLE_RATE,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut writer = hound::WavWriter::create(&args.out, spec)
        .with_context(|| format!("could not write {}", args.out.display()))?;
    for sample in &samples {
        writer.write_sample(*sample)?;
    }
    writer.finalize()?;
    let loudest = samples.iter().map(|s| s.unsigned_abs()).max().unwrap_or(0);
    eprintln!("Saved {}.", args.out.display());
    if loudest < 600 {
        eprintln!(
            "It is almost silent. Check that the right microphone is picked (`lite devices`) \
             and not muted."
        );
    }
    Ok(())
}

#[cfg(not(feature = "mic"))]
fn record(_: RecordArgs) -> Result<()> {
    bail!("this build has no microphone support")
}

/// Keeps the audio source alive while `run` runs.
enum Source {
    #[cfg(feature = "mic")]
    Mic(audio::mic::Mic),
    File(#[allow(dead_code)] std::thread::JoinHandle<()>),
}

impl Source {
    /// Audio blocks the microphone thread could not hand on.
    fn dropped_blocks(&self) -> u64 {
        match self {
            #[cfg(feature = "mic")]
            Source::Mic(mic) => mic.dropped_blocks.load(Ordering::Relaxed),
            Source::File(_) => 0,
        }
    }
}

fn run(args: RunArgs, models_dir: PathBuf) -> Result<()> {
    let manifest = Manifest::load()?;
    let model = setup::choose_model(&manifest, args.speech.model.as_deref(), &models_dir)?;
    models::ensure_installed(model, &models_dir, args.speech.yes)?;
    let language = setup::choose_language(model, args.speech.language.as_deref(), true)?;

    let engine_options = EngineOptions {
        threads: args.threads.unwrap_or(model.threads),
        language: language.clone(),
        pause_ms: args.speech.pause_ms,
        max_utterance_s: args.speech.max_sentence_s,
        max_lag_ms: 2000,
        low_priority: !args.normal_priority,
    };
    let text = setup::text_options(model, language.as_deref(), args.speech.zh);

    let outputs = Outputs::new();
    let (tx, rx) = mpsc::sync_channel::<PipelineMsg>(1024);
    let stop = Arc::new(AtomicBool::new(false));
    let dropped_frames = Arc::new(AtomicU64::new(0));

    // The web server and the Ctrl+C watcher share a small async runtime.
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .thread_name("web")
        .build()
        .context("could not start the web server runtime")?;
    let address = server::start(
        &runtime,
        args.listen,
        args.port,
        outputs.clone(),
        tx.clone(),
    )?;
    {
        let stop = Arc::clone(&stop);
        runtime.spawn(async move {
            let _ = tokio::signal::ctrl_c().await;
            eprintln!("\nStopping ...");
            stop.store(true, Ordering::Relaxed);
        });
    }

    // Audio in.
    let send_frame = {
        let (tx, dropped) = (tx.clone(), Arc::clone(&dropped_frames));
        move |frame| {
            if tx.try_send(PipelineMsg::Audio(frame)).is_err() {
                dropped.fetch_add(1, Ordering::Relaxed);
            }
        }
    };
    let (source, input_label) = if args.input.eq_ignore_ascii_case("mic") {
        #[cfg(feature = "mic")]
        {
            let mic = audio::mic::Mic::start(args.device.as_deref(), send_frame)?;
            let label = format!("{} ({} Hz, {} ch)", mic.name, mic.sample_rate, mic.channels);
            (Source::Mic(mic), label)
        }
        #[cfg(not(feature = "mic"))]
        {
            let _ = send_frame;
            bail!("this build has no microphone support. Use --input file.wav")
        }
    } else {
        let path = PathBuf::from(&args.input);
        let clip = Clip::load(&path)?;
        let name = path
            .file_name()
            .map_or_else(|| args.input.clone(), |n| n.to_string_lossy().into_owned());
        let label = format!("{name} ({:.1} s)", clip.seconds());
        let (outputs, stop, tx, repeat) =
            (outputs.clone(), Arc::clone(&stop), tx.clone(), args.repeat);
        let player = std::thread::Builder::new()
            .name("file-audio".into())
            .spawn(move || {
                // Wait for the model, so the start of the file is not lost.
                if pipeline::wait_until_ready(&outputs, || stop.load(Ordering::Relaxed)) {
                    wav::play_paced(&clip, repeat, &stop, |frame| {
                        send_frame(frame);
                        true
                    });
                    let _ = tx.send(PipelineMsg::AudioEnded);
                }
            })
            .context("could not start the file player")?;
        (Source::File(player), label)
    };

    let shown_host = match address.ip() {
        ip if ip.is_unspecified() => "127.0.0.1".to_string(),
        IpAddr::V6(ip) => format!("[{ip}]"),
        IpAddr::V4(ip) => ip.to_string(),
    };
    eprintln!();
    eprintln!("LITE Captions {}", env!("CARGO_PKG_VERSION"));
    eprintln!("  Model      {}: {}", model.id, model.name);
    if let Some(language) = &language {
        eprintln!("  Language   {language}");
    }
    eprintln!("  Input      {input_label}");
    eprintln!(
        "  For OBS    http://{shown_host}:{}/overlay   (add as a Browser source)",
        address.port()
    );
    eprintln!("  Status     http://{shown_host}:{}/", address.port());
    eprintln!("  Press Ctrl+C to stop. Finished captions are printed below.");
    eprintln!();

    let from_file = matches!(source, Source::File(_));
    let config = PipelineConfig {
        engine: setup::engine_config(model, &models_dir, &engine_options)?,
        lang: setup::display_language(model, language.as_deref(), &text),
        text,
        agree: args.speech.agree,
        model_label: model.id.clone(),
        input_label,
        speaker: None,
        print_captions: true,
        // A file played once ends the run. A microphone never ends.
        stop_when_audio_ends: from_file && !args.repeat,
        live_input: !from_file,
    };
    let summary = pipeline::run(config, rx, tx, outputs, Arc::clone(&stop))?;

    stop.store(true, Ordering::Relaxed);
    let lost = dropped_frames.load(Ordering::Relaxed) + source.dropped_blocks();
    drop(source);
    runtime.shutdown_timeout(Duration::from_millis(300));
    print_summary(&summary, lost);
    Ok(())
}

fn print_summary(summary: &Summary, dropped_frames: u64) {
    let line = |name: &str, q: &latency::Quantiles| {
        if q.count > 0 {
            eprintln!(
                "  {name:<28} typical {} ms, slowest 5% {} ms, worst {} ms ({} measured)",
                q.p50, q.p95, q.max, q.count
            );
        }
    };
    eprintln!();
    eprintln!(
        "Captioned {:.0} s of audio in {} sentence(s).",
        summary.audio_s, summary.utterances
    );
    if let Some(engine) = &summary.engine {
        eprintln!(
            "  Engine                       {} on {}, {} thread(s)",
            engine.engine, engine.provider, engine.threads
        );
    }
    if let Some(factor) = summary.speed_factor {
        eprintln!(
            "  Engine speed                 {:.1} times faster than speech",
            1.0 / factor.max(1e-6)
        );
    }
    line("First word after a pause", &summary.delay.first_word_ms);
    line("Each word while speaking", &summary.delay.word_lag_ms);
    line("Caption settles", &summary.delay.final_lag_ms);
    line("Overlay draws", &summary.delay.paint_ms);
    if summary.skipped_ms > 0 {
        eprintln!("  Audio skipped to stay live   {} ms", summary.skipped_ms);
    }
    if summary.engine_restarts > 0 {
        eprintln!("  Engine restarts              {}", summary.engine_restarts);
    }
    if dropped_frames > 0 {
        eprintln!("  Audio blocks lost on the way {dropped_frames}");
    }
}

fn bench(args: BenchArgs, models_dir: PathBuf) -> Result<()> {
    let manifest = Manifest::load()?;
    let model = setup::choose_model(&manifest, args.speech.model.as_deref(), &models_dir)?;
    models::ensure_installed(model, &models_dir, args.speech.yes)?;
    let language = setup::choose_language(model, args.speech.language.as_deref(), true)?;

    let cores = std::thread::available_parallelism().map_or(1, |n| n.get() as u32);
    let mut threads: Vec<u32> = if args.threads.is_empty() {
        [1, 2, 4].into_iter().filter(|t| *t <= cores).collect()
    } else {
        args.threads.iter().copied().filter(|t| *t >= 1).collect()
    };
    threads.dedup();
    if threads.is_empty() {
        bail!("no thread counts to test");
    }

    // A report is only useful with its conditions: was a game running?
    let note = match args.note {
        Some(note) => Some(note),
        None if std::io::stdin().is_terminal() => {
            eprint!(
                "A few words about this run, for the report (for example: idle, or: game running).\n\
                 Or just press Enter: "
            );
            std::io::stderr().flush().ok();
            let mut line = String::new();
            std::io::stdin().read_line(&mut line)?;
            Some(line.trim().to_string()).filter(|note| !note.is_empty())
        }
        None => None,
    };

    bench::run(&bench::BenchOptions {
        model,
        models_dir: &models_dir,
        language,
        wav: args.wav,
        threads,
        note,
        zh: args.speech.zh,
        pause_ms: args.speech.pause_ms,
        max_utterance_s: args.speech.max_sentence_s,
        agree: args.speech.agree,
        save: !args.no_save,
    })
}
