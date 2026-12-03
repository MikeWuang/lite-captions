//! What this PC is: processor, memory, graphics cards, system.
//!
//! For now this only goes into the benchmark report. Later the setup wizard
//! uses it to decide which engines are worth trying on this machine. It never
//! decides a preset on its own: the benchmark does that.

use std::io::Read;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use serde::Serialize;
use sysinfo::System;

#[derive(Debug, Clone, Serialize)]
pub struct Gpu {
    pub name: String,
    pub memory_mb: Option<u64>,
    pub memory_used_mb: Option<u64>,
    pub driver: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct Hardware {
    pub system: String,
    pub arch: String,
    pub cpu: String,
    pub physical_cores: Option<usize>,
    pub logical_cores: usize,
    pub cpu_features: Vec<&'static str>,
    pub memory_total_mb: u64,
    pub memory_available_mb: u64,
    pub gpus: Vec<Gpu>,
}

/// Runs a helper program and returns what it printed, or `None` if it is
/// missing, fails or takes too long.
fn run_quietly(program: &str, args: &[&str], limit: Duration) -> Option<String> {
    let mut command = Command::new(program);
    command
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        command.creation_flags(CREATE_NO_WINDOW);
    }
    let mut child = command.spawn().ok()?;
    let mut stdout = child.stdout.take()?;
    let reader = std::thread::spawn(move || {
        let mut text = String::new();
        let _ = stdout.read_to_string(&mut text);
        text
    });
    let deadline = Instant::now() + limit;
    loop {
        match child.try_wait() {
            Ok(Some(status)) => {
                let text = reader.join().ok()?;
                return status.success().then_some(text);
            }
            Ok(None) if Instant::now() < deadline => {
                std::thread::sleep(Duration::from_millis(25));
            }
            _ => {
                let _ = child.kill();
                let _ = child.wait();
                return None;
            }
        }
    }
}

/// NVIDIA cards, from the tool that ships with the driver.
fn nvidia_gpus() -> Vec<Gpu> {
    let Some(text) = run_quietly(
        "nvidia-smi",
        &[
            "--query-gpu=name,memory.total,memory.used,driver_version",
            "--format=csv,noheader,nounits",
        ],
        Duration::from_secs(8),
    ) else {
        return Vec::new();
    };
    parse_nvidia_smi(&text)
}

fn parse_nvidia_smi(text: &str) -> Vec<Gpu> {
    text.lines()
        .filter_map(|line| {
            let fields: Vec<&str> = line.split(',').map(str::trim).collect();
            if fields.len() < 4 || fields[0].is_empty() {
                return None;
            }
            Some(Gpu {
                name: fields[0].to_string(),
                memory_mb: fields[1].parse().ok(),
                memory_used_mb: fields[2].parse().ok(),
                driver: Some(fields[3].to_string()),
            })
        })
        .collect()
}

/// Every display adapter Windows knows about.
#[cfg(windows)]
fn system_gpus() -> Vec<Gpu> {
    let Some(text) = run_quietly(
        "powershell",
        &[
            "-NoProfile",
            "-NonInteractive",
            "-Command",
            "Get-CimInstance Win32_VideoController | \
             Select-Object Name,AdapterRAM,DriverVersion | ConvertTo-Json -Compress",
        ],
        Duration::from_secs(15),
    ) else {
        return Vec::new();
    };
    parse_video_controllers(&text)
}

#[cfg(not(windows))]
fn system_gpus() -> Vec<Gpu> {
    Vec::new()
}

/// Parses the JSON PowerShell prints: one object, or a list of them.
#[cfg_attr(not(windows), allow(dead_code))]
fn parse_video_controllers(text: &str) -> Vec<Gpu> {
    let Ok(value) = serde_json::from_str::<serde_json::Value>(text.trim()) else {
        return Vec::new();
    };
    let items = match value {
        serde_json::Value::Array(items) => items,
        other => vec![other],
    };
    items
        .iter()
        .filter_map(|item| {
            let name = item.get("Name")?.as_str()?.trim().to_string();
            if name.is_empty() {
                return None;
            }
            // Windows stores this as 32 bits, so it is wrong from 4 GB up.
            let memory_mb = item
                .get("AdapterRAM")
                .and_then(|v| v.as_u64())
                .map(|bytes| bytes / (1024 * 1024))
                .filter(|mb| *mb > 0 && *mb < 4000);
            Some(Gpu {
                name,
                memory_mb,
                memory_used_mb: None,
                driver: item
                    .get("DriverVersion")
                    .and_then(|v| v.as_str())
                    .map(str::to_string),
            })
        })
        .collect()
}

fn cpu_features() -> Vec<&'static str> {
    #[allow(unused_mut)]
    let mut features = Vec::new();
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if std::is_x86_feature_detected!("avx") {
            features.push("AVX");
        }
        if std::is_x86_feature_detected!("avx2") {
            features.push("AVX2");
        }
        if std::is_x86_feature_detected!("fma") {
            features.push("FMA");
        }
        if std::is_x86_feature_detected!("avxvnni") {
            features.push("AVX-VNNI");
        }
        if std::is_x86_feature_detected!("avx512f") {
            features.push("AVX-512");
        }
        if std::is_x86_feature_detected!("avx512vnni") {
            features.push("AVX-512 VNNI");
        }
    }
    features
}

impl Hardware {
    pub fn detect() -> Hardware {
        let mut system = System::new().ok();
        if let Some(system) = system.as_mut() {
            system.refresh_memory();
            system.refresh_cpu_all();
        }
        let cpu = system
            .as_ref()
            .and_then(|s| s.cpus().first().map(|c| c.brand().trim().to_string()))
            .filter(|brand| !brand.is_empty())
            .unwrap_or_else(|| "unknown processor".to_string());
        let logical_cores = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);

        let mut gpus = nvidia_gpus();
        for gpu in system_gpus() {
            // The NVIDIA tool already described its own cards, and better.
            if !gpus.iter().any(|known| known.name == gpu.name) {
                gpus.push(gpu);
            }
        }

        Hardware {
            system: System::long_os_version()
                .or_else(|_| System::name())
                .unwrap_or_else(|_| std::env::consts::OS.to_string()),
            arch: System::cpu_arch(),
            cpu,
            physical_cores: System::physical_core_count().ok(),
            logical_cores,
            cpu_features: cpu_features(),
            memory_total_mb: system
                .as_ref()
                .map_or(0, |s| s.total_memory() / (1024 * 1024)),
            memory_available_mb: system
                .as_ref()
                .map_or(0, |s| s.available_memory() / (1024 * 1024)),
            gpus,
        }
    }

    /// A few lines for a person to read.
    pub fn describe(&self) -> String {
        let mut out = String::new();
        out.push_str(&format!("  System   {} ({})\n", self.system, self.arch));
        let cores = match self.physical_cores {
            Some(physical) => format!("{physical} cores, {} threads", self.logical_cores),
            None => format!("{} threads", self.logical_cores),
        };
        let features = if self.cpu_features.is_empty() {
            String::new()
        } else {
            format!(", {}", self.cpu_features.join(" "))
        };
        out.push_str(&format!("  CPU      {}, {cores}{features}\n", self.cpu));
        out.push_str(&format!(
            "  Memory   {:.1} GB, {:.1} GB free\n",
            self.memory_total_mb as f64 / 1024.0,
            self.memory_available_mb as f64 / 1024.0
        ));
        if self.gpus.is_empty() {
            out.push_str("  GPU      none found\n");
        }
        for gpu in &self.gpus {
            let memory = match (gpu.memory_mb, gpu.memory_used_mb) {
                (Some(total), Some(used)) => format!(", {total} MB ({used} MB in use)"),
                (Some(total), None) => format!(", {total} MB"),
                _ => String::new(),
            };
            let driver = gpu
                .driver
                .as_ref()
                .map(|d| format!(", driver {d}"))
                .unwrap_or_default();
            out.push_str(&format!("  GPU      {}{memory}{driver}\n", gpu.name));
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nvidia_smi_lines_are_parsed() {
        let gpus = parse_nvidia_smi(
            "NVIDIA GeForce GTX 1050 Ti, 4096, 612, 566.36\nNVIDIA GeForce RTX 5060 Ti, 16311, 1830, 581.15\n",
        );
        assert_eq!(gpus.len(), 2);
        assert_eq!(gpus[0].name, "NVIDIA GeForce GTX 1050 Ti");
        assert_eq!(gpus[0].memory_mb, Some(4096));
        assert_eq!(gpus[0].memory_used_mb, Some(612));
        assert_eq!(gpus[1].driver.as_deref(), Some("581.15"));
        assert!(parse_nvidia_smi("").is_empty());
        assert!(parse_nvidia_smi("garbage").is_empty());
    }

    #[test]
    fn windows_video_controllers_are_parsed() {
        // One adapter comes as an object, several as a list.
        let one = r#"{"Name":"Intel(R) UHD Graphics 770","AdapterRAM":1073741824,"DriverVersion":"31.0.101.5186"}"#;
        let gpus = parse_video_controllers(one);
        assert_eq!(gpus.len(), 1);
        assert_eq!(gpus[0].memory_mb, Some(1024));

        let two = r#"[{"Name":"NVIDIA GeForce RTX 5060 Ti","AdapterRAM":4293918720,"DriverVersion":"32.0.15.8115"},{"Name":"AMD Radeon(TM) Graphics","AdapterRAM":536870912,"DriverVersion":"31.0"}]"#;
        let gpus = parse_video_controllers(two);
        assert_eq!(gpus.len(), 2);
        // 4 GB or more cannot be trusted from this source.
        assert_eq!(gpus[0].memory_mb, None);
        assert_eq!(gpus[1].memory_mb, Some(512));
        assert!(parse_video_controllers("not json").is_empty());
    }

    #[test]
    fn detection_does_not_fail_on_this_machine() {
        let hw = Hardware::detect();
        assert!(hw.logical_cores >= 1);
        assert!(hw.describe().contains("CPU"));
    }
}
