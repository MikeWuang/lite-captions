//! Microphone capture through the system audio API (WASAPI on Windows).
//!
//! The sound card's callback only mixes to mono and hands the block on. A
//! worker thread does the resampling and framing, so the callback stays
//! short.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{self, RecvTimeoutError, SyncSender};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, anyhow, bail};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{FromSample, Sample, SampleFormat, SizedSample};

use super::{AudioFrame, Framer};

/// One input device as shown by `lite devices`.
#[derive(Debug, Clone)]
pub struct MicInfo {
    pub index: usize,
    pub name: String,
    pub is_default: bool,
    /// Sample rate, channels and format the device offers by default.
    pub format: String,
}

fn device_name(device: &cpal::Device) -> String {
    device
        .description()
        .map(|d| d.name().to_string())
        .unwrap_or_else(|_| "unknown device".to_string())
}

fn input_devices(host: &cpal::Host) -> Result<Vec<cpal::Device>> {
    Ok(host
        .input_devices()
        .context("could not list audio input devices")?
        .collect())
}

/// Lists the microphones the system offers.
pub fn list() -> Result<Vec<MicInfo>> {
    let host = cpal::default_host();
    let default_id = host.default_input_device().and_then(|d| d.id().ok());
    let mut out = Vec::new();
    for (index, device) in input_devices(&host)?.into_iter().enumerate() {
        let format = match device.default_input_config() {
            Ok(c) => format!(
                "{} Hz, {} ch, {}",
                c.sample_rate(),
                c.channels(),
                c.sample_format()
            ),
            Err(e) => format!("not usable: {e}"),
        };
        out.push(MicInfo {
            index,
            name: device_name(&device),
            is_default: default_id.is_some() && device.id().ok() == default_id,
            format,
        });
    }
    Ok(out)
}

/// Finds the device the user asked for: a number from `lite devices`, or
/// part of a name. `None` means the system default.
fn pick_device(host: &cpal::Host, wanted: Option<&str>) -> Result<cpal::Device> {
    let Some(wanted) = wanted.map(str::trim).filter(|w| !w.is_empty()) else {
        return host.default_input_device().context(
            "no microphone found. Plug one in, or use `--input file.wav` to caption a file",
        );
    };
    let mut devices = input_devices(host)?;
    if let Ok(index) = wanted.parse::<usize>() {
        if index < devices.len() {
            return Ok(devices.swap_remove(index));
        }
        bail!("there is no microphone number {index}. Run `lite devices` to see the list");
    }
    let needle = wanted.to_lowercase();
    let names: Vec<String> = devices.iter().map(device_name).collect();
    match names
        .iter()
        .position(|name| name.to_lowercase().contains(&needle))
    {
        Some(position) => Ok(devices.swap_remove(position)),
        None => bail!(
            "no microphone matches \"{wanted}\". Available: {}",
            names.join("; ")
        ),
    }
}

type Block = (Vec<f32>, Instant);

fn build_stream<T>(
    device: &cpal::Device,
    config: cpal::StreamConfig,
    blocks: SyncSender<Block>,
    dropped: Arc<AtomicU64>,
) -> Result<cpal::Stream>
where
    T: SizedSample,
    f32: FromSample<T>,
{
    let channels = config.channels.max(1) as usize;
    let stream = device.build_input_stream(
        config,
        move |data: &[T], _: &cpal::InputCallbackInfo| {
            // The newest sample in this block was captured about now.
            let now = Instant::now();
            let mono: Vec<f32> = data
                .chunks_exact(channels)
                .map(|frame| {
                    frame.iter().map(|s| f32::from_sample(*s)).sum::<f32>() / channels as f32
                })
                .collect();
            if blocks.try_send((mono, now)).is_err() {
                dropped.fetch_add(1, Ordering::Relaxed);
            }
        },
        |error| eprintln!("microphone: {error}"),
        None,
    )?;
    Ok(stream)
}

/// A running microphone. Capture stops when this is dropped.
pub struct Mic {
    pub name: String,
    pub sample_rate: u32,
    pub channels: u16,
    /// Blocks lost because the worker thread fell behind.
    pub dropped_blocks: Arc<AtomicU64>,
    stop: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
}

impl Mic {
    /// Opens a microphone and calls `emit` with every 20 ms frame, on a
    /// worker thread, until the returned value is dropped.
    pub fn start(
        wanted: Option<&str>,
        mut emit: impl FnMut(AudioFrame) + Send + 'static,
    ) -> Result<Mic> {
        let wanted = wanted.map(str::to_owned);
        let stop = Arc::new(AtomicBool::new(false));
        let dropped = Arc::new(AtomicU64::new(0));
        let (opened_tx, opened_rx) = mpsc::channel::<Result<(String, u32, u16)>>();

        let thread = {
            let stop = Arc::clone(&stop);
            let dropped = Arc::clone(&dropped);
            // The stream is created and kept on this thread: on some systems
            // it must not move between threads.
            std::thread::Builder::new()
                .name("microphone".into())
                .spawn(move || {
                    let (blocks_tx, blocks_rx) = mpsc::sync_channel::<Block>(64);
                    let opened = (|| -> Result<(cpal::Stream, String, u32, u16)> {
                        let host = cpal::default_host();
                        let device = pick_device(&host, wanted.as_deref())?;
                        let name = device_name(&device);
                        let supported = device
                            .default_input_config()
                            .with_context(|| format!("\"{name}\" cannot be used as an input"))?;
                        let rate = supported.sample_rate();
                        let channels = supported.channels();
                        let format = supported.sample_format();
                        let config: cpal::StreamConfig = supported.into();
                        let stream = match format {
                            SampleFormat::F32 => {
                                build_stream::<f32>(&device, config, blocks_tx, dropped)
                            }
                            SampleFormat::I16 => {
                                build_stream::<i16>(&device, config, blocks_tx, dropped)
                            }
                            SampleFormat::I32 => {
                                build_stream::<i32>(&device, config, blocks_tx, dropped)
                            }
                            SampleFormat::U16 => {
                                build_stream::<u16>(&device, config, blocks_tx, dropped)
                            }
                            SampleFormat::I8 => {
                                build_stream::<i8>(&device, config, blocks_tx, dropped)
                            }
                            SampleFormat::U8 => {
                                build_stream::<u8>(&device, config, blocks_tx, dropped)
                            }
                            other => Err(anyhow!("sample format {other} is not supported")),
                        }
                        .with_context(|| format!("could not open \"{name}\""))?;
                        stream
                            .play()
                            .with_context(|| format!("could not start \"{name}\""))?;
                        Ok((stream, name, rate, channels))
                    })();

                    let (stream, rate) = match opened {
                        Ok((stream, name, rate, channels)) => {
                            let _ = opened_tx.send(Ok((name, rate, channels)));
                            (stream, rate)
                        }
                        Err(error) => {
                            let _ = opened_tx.send(Err(error));
                            return;
                        }
                    };

                    let mut framer = Framer::new(rate);
                    while !stop.load(Ordering::Relaxed) {
                        match blocks_rx.recv_timeout(Duration::from_millis(100)) {
                            Ok((block, captured)) => framer.push(&block, captured, &mut emit),
                            Err(RecvTimeoutError::Timeout) => {}
                            Err(RecvTimeoutError::Disconnected) => break,
                        }
                    }
                    drop(stream);
                })
                .context("could not start the microphone thread")?
        };

        let (name, sample_rate, channels) = opened_rx
            .recv()
            .context("the microphone thread stopped before it opened a device")??;
        Ok(Mic {
            name,
            sample_rate,
            channels,
            dropped_blocks: dropped,
            stop,
            thread: Some(thread),
        })
    }
}

impl Drop for Mic {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}
