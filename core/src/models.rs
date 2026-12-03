//! Speech models: what exists, what is installed, and how to download one.
//!
//! Models are never part of the program. Each one is a separate download
//! with its own licence, and the user sees size, licence and source before
//! anything is fetched. Every download is checked against a SHA-256 hash
//! from the list that ships with the program.

use std::collections::HashSet;
use std::fs::{self, File};
use std::io::{self, BufReader, IsTerminal, Read, Seek, SeekFrom, Write};
use std::path::{Component, Path, PathBuf};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, anyhow, bail};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// The model list that ships with this build.
const MANIFEST: &str = include_str!("../../packs/models.json");

/// File written into a model folder once it is complete.
const MARKER: &str = "lite-model.json";

#[derive(Debug, Clone, Deserialize)]
pub struct Manifest {
    pub schema: u32,
    pub models: Vec<Model>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Model {
    pub id: String,
    pub name: String,
    pub about: String,
    pub languages: Vec<String>,
    pub engine: String,
    pub license: String,
    pub license_url: String,
    pub source: String,
    pub packaged_by: String,
    pub archive: Archive,
    pub installed_bytes: u64,
    pub files: ModelFiles,
    /// `reset` or `slice`: how the engine closes an utterance.
    pub segment: String,
    /// CPU threads the model gets unless the user says otherwise. Small
    /// models gain nothing from a second thread and only burn CPU with it.
    pub threads: u32,
    /// The model writes English in capitals only.
    pub all_caps: bool,
    /// The model writes Chinese in Simplified characters.
    pub simplified_chinese: bool,
    /// The model takes a language setting.
    pub language_option: bool,
    /// Test recordings that come with the model.
    #[serde(default)]
    pub clips: Vec<Clip>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Archive {
    pub url: String,
    pub sha256: String,
    pub bytes: u64,
    /// The folder inside the archive, which is also the folder on disk.
    pub root: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ModelFiles {
    pub encoder: String,
    pub decoder: String,
    pub joiner: String,
    pub tokens: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Clip {
    pub file: String,
    pub language: String,
}

#[derive(Debug, Serialize, Deserialize)]
struct Marker {
    id: String,
    sha256: String,
}

impl Manifest {
    pub fn load() -> Result<Manifest> {
        let manifest: Manifest =
            serde_json::from_str(MANIFEST).context("the built-in model list is broken")?;
        if manifest.schema != 1 {
            bail!("the built-in model list has an unknown format");
        }
        Ok(manifest)
    }

    pub fn find(&self, id: &str) -> Result<&Model> {
        self.models.iter().find(|m| m.id == id).ok_or_else(|| {
            anyhow!(
                "there is no model called \"{id}\". Known models: {}",
                self.models
                    .iter()
                    .map(|m| m.id.as_str())
                    .collect::<Vec<_>>()
                    .join(", ")
            )
        })
    }
}

impl Model {
    /// The model's folder under the models folder.
    pub fn dir(&self, models_dir: &Path) -> PathBuf {
        models_dir.join(&self.archive.root)
    }

    fn required_files(&self) -> [&str; 4] {
        [
            &self.files.encoder,
            &self.files.decoder,
            &self.files.joiner,
            &self.files.tokens,
        ]
    }

    pub fn is_installed(&self, models_dir: &Path) -> bool {
        let dir = self.dir(models_dir);
        let marker_matches = fs::read_to_string(dir.join(MARKER))
            .ok()
            .and_then(|text| serde_json::from_str::<Marker>(&text).ok())
            .is_some_and(|m| m.id == self.id && m.sha256 == self.archive.sha256);
        marker_matches && self.required_files().iter().all(|f| dir.join(f).is_file())
    }

    /// Test recordings for a language. With no language, or none that
    /// matches, an empty list.
    pub fn clips_for(&self, language: Option<&str>) -> Vec<&Clip> {
        match language {
            Some(language) => self
                .clips
                .iter()
                .filter(|c| c.language == language)
                .collect(),
            None if !self.language_option => self.clips.iter().collect(),
            None => Vec::new(),
        }
    }

    pub fn summary_line(&self, models_dir: &Path) -> String {
        format!(
            "{:<6} {}  [{}; {} MB download; {}]",
            self.id,
            self.name,
            self.languages.join(" "),
            self.archive.bytes / 1_000_000,
            if self.is_installed(models_dir) {
                "installed"
            } else {
                "not installed"
            }
        )
    }
}

/// The folder for models: the one asked for, or `models` next to the program.
pub fn models_dir(asked: Option<&Path>) -> Result<PathBuf> {
    if let Some(dir) = asked {
        return Ok(dir.to_path_buf());
    }
    let exe = std::env::current_exe().context("could not find where the program is")?;
    let beside = exe
        .parent()
        .context("the program has no folder")?
        .join("models");
    Ok(beside)
}

fn megabytes(bytes: u64) -> String {
    format!("{:.0} MB", bytes as f64 / 1_000_000.0)
}

/// Asks a yes/no question on the terminal. Yes is the default.
fn confirm(question: &str) -> Result<bool> {
    eprint!("{question} [Y/n] ");
    io::stderr().flush().ok();
    let mut answer = String::new();
    io::stdin().read_line(&mut answer)?;
    Ok(!matches!(answer.trim().to_lowercase().as_str(), "n" | "no"))
}

/// Makes sure a model is on disk, downloading it if the user agrees.
pub fn ensure_installed(model: &Model, models_dir: &Path, assume_yes: bool) -> Result<()> {
    if model.is_installed(models_dir) {
        return Ok(());
    }
    eprintln!();
    eprintln!("Model \"{}\" is not downloaded yet.", model.id);
    eprintln!("  {}", model.name);
    eprintln!("  {}", model.about);
    eprintln!(
        "  Download: {}   On disk after unpacking: about {}",
        megabytes(model.archive.bytes),
        megabytes(model.installed_bytes)
    );
    eprintln!("  Licence:  {} ({})", model.license, model.license_url);
    eprintln!("  Source:   {}", model.source);
    eprintln!("  Packaged: {}", model.packaged_by);
    eprintln!("  From:     {}", model.archive.url);
    eprintln!("  Into:     {}", models_dir.display());
    eprintln!();
    if !assume_yes {
        if !io::stdin().is_terminal() {
            bail!(
                "model \"{}\" is not downloaded. Run `lite models get {}` first, or add --yes",
                model.id,
                model.id
            );
        }
        if !confirm("Download it now?")? {
            bail!("the model was not downloaded");
        }
    }
    install(model, models_dir)
}

fn http_agent() -> ureq::Agent {
    use ureq::tls::{RootCerts, TlsConfig};
    ureq::Agent::config_builder()
        // Trust what the operating system trusts.
        .tls_config(
            TlsConfig::builder()
                .root_certs(RootCerts::PlatformVerifier)
                .build(),
        )
        .timeout_connect(Some(Duration::from_secs(30)))
        .timeout_recv_response(Some(Duration::from_secs(60)))
        .user_agent(concat!("lite-captions/", env!("CARGO_PKG_VERSION")))
        .build()
        .new_agent()
}

/// Downloads `url` to `part`, continuing a partial file if there is one.
/// Returns the SHA-256 of the whole file.
fn download(url: &str, part: &Path, expected_bytes: u64) -> Result<String> {
    let mut hasher = Sha256::new();
    let mut have: u64 = 0;

    // Hash what an earlier, interrupted download left behind.
    if let Ok(mut existing) = File::open(part) {
        let length = existing.metadata()?.len();
        if length > 0 && length < expected_bytes {
            let mut buffer = vec![0u8; 1 << 20];
            loop {
                let n = existing.read(&mut buffer)?;
                if n == 0 {
                    break;
                }
                hasher.update(&buffer[..n]);
            }
            have = length;
        }
    }

    let agent = http_agent();
    let mut request = agent.get(url);
    if have > 0 {
        request = request.header("Range", format!("bytes={have}-"));
    }
    let mut response = request
        .call()
        .with_context(|| format!("could not download {url}"))?;

    let resumed = response.status().as_u16() == 206;
    if have > 0 && !resumed {
        // The server sent the whole file again.
        hasher = Sha256::new();
        have = 0;
    }

    let mut file = fs::OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(!resumed)
        .open(part)
        .with_context(|| format!("could not write {}", part.display()))?;
    if resumed {
        file.seek(SeekFrom::End(0))?;
        eprintln!("  continuing at {}", megabytes(have));
    }

    let mut reader = response.body_mut().as_reader();
    let mut buffer = vec![0u8; 1 << 16];
    let started = Instant::now();
    let mut last_print = Instant::now();
    let mut received: u64 = 0;
    loop {
        let n = reader
            .read(&mut buffer)
            .context("the download was interrupted. Run the command again to continue it")?;
        if n == 0 {
            break;
        }
        file.write_all(&buffer[..n])?;
        hasher.update(&buffer[..n]);
        received += n as u64;
        if last_print.elapsed() >= Duration::from_millis(500) {
            last_print = Instant::now();
            let done = have + received;
            let speed = received as f64 / started.elapsed().as_secs_f64().max(0.001);
            eprint!(
                "\r  {} of {} ({:.0}%), {:.1} MB/s   ",
                megabytes(done),
                megabytes(expected_bytes),
                done as f64 * 100.0 / expected_bytes.max(1) as f64,
                speed / 1_000_000.0
            );
            io::stderr().flush().ok();
        }
    }
    file.flush()?;
    eprintln!(
        "\r  {} downloaded.                         ",
        megabytes(have + received)
    );

    Ok(hasher
        .finalize()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect())
}

/// True for a path made only of plain names: no `..`, no root, no drive.
fn is_plain_relative(path: &Path) -> bool {
    path.components().all(|c| matches!(c, Component::Normal(_)))
}

/// Unpacks the wanted files of a `.tar.bz2` into `dest`.
fn unpack(archive: &Path, root: &str, wanted: &HashSet<String>, dest: &Path) -> Result<usize> {
    let file = File::open(archive)?;
    let decoder = bzip2::read::BzDecoder::new(BufReader::with_capacity(1 << 20, file));
    let mut tar = tar::Archive::new(decoder);
    let mut unpacked = 0;
    for entry in tar.entries().context("the archive cannot be read")? {
        let mut entry = entry.context("the archive is damaged")?;
        if !entry.header().entry_type().is_file() {
            continue;
        }
        let path = entry.path()?.into_owned();
        let Ok(relative) = path.strip_prefix(root) else {
            continue;
        };
        if !is_plain_relative(relative) {
            continue;
        }
        let name = relative
            .components()
            .map(|c| c.as_os_str().to_string_lossy())
            .collect::<Vec<_>>()
            .join("/");
        if !wanted.contains(&name) {
            continue;
        }
        let target = dest.join(relative);
        if let Some(parent) = target.parent() {
            fs::create_dir_all(parent)?;
        }
        let mut out = File::create(&target)
            .with_context(|| format!("could not write {}", target.display()))?;
        io::copy(&mut entry, &mut out)?;
        unpacked += 1;
    }
    Ok(unpacked)
}

/// Downloads, checks and unpacks a model.
pub fn install(model: &Model, models_dir: &Path) -> Result<()> {
    fs::create_dir_all(models_dir)
        .with_context(|| format!("could not create {}", models_dir.display()))?;
    let downloads = models_dir.join("downloads");
    fs::create_dir_all(&downloads)?;

    let file_name = model
        .archive
        .url
        .rsplit('/')
        .next()
        .filter(|n| !n.is_empty())
        .context("the model's download address has no file name")?;
    let part = downloads.join(format!("{file_name}.part"));

    eprintln!("Downloading {} ...", model.id);
    let sha256 = download(&model.archive.url, &part, model.archive.bytes)?;
    let size = fs::metadata(&part)?.len();
    if size != model.archive.bytes || !sha256.eq_ignore_ascii_case(&model.archive.sha256) {
        fs::remove_file(&part).ok();
        bail!(
            "the downloaded file does not match the expected checksum, so it was deleted.\n  \
             expected {} bytes, sha256 {}\n  got      {} bytes, sha256 {}\n\
             Try again. If it keeps happening, something between this PC and GitHub is \
             changing the file",
            model.archive.bytes,
            model.archive.sha256,
            size,
            sha256
        );
    }
    eprintln!("  Checksum is correct.");

    eprintln!("Unpacking (this can take a minute) ...");
    let mut wanted: HashSet<String> = model
        .required_files()
        .iter()
        .map(|f| f.to_string())
        .collect();
    wanted.extend(model.clips.iter().map(|c| c.file.clone()));
    wanted.insert("README.md".into());

    let staging = models_dir.join(format!("{}.partial", model.archive.root));
    if staging.exists() {
        fs::remove_dir_all(&staging)?;
    }
    fs::create_dir_all(&staging)?;
    unpack(&part, &model.archive.root, &wanted, &staging)?;

    for required in model.required_files() {
        if !staging.join(required).is_file() {
            bail!("the archive does not contain {required}");
        }
    }
    let marker = Marker {
        id: model.id.clone(),
        sha256: model.archive.sha256.clone(),
    };
    fs::write(staging.join(MARKER), serde_json::to_string_pretty(&marker)?)?;

    let final_dir = model.dir(models_dir);
    if final_dir.exists() {
        fs::remove_dir_all(&final_dir)?;
    }
    fs::rename(&staging, &final_dir)
        .with_context(|| format!("could not create {}", final_dir.display()))?;
    fs::remove_file(&part).ok();
    fs::remove_dir(&downloads).ok();
    eprintln!("Model \"{}\" is ready.", model.id);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_built_in_list_is_valid() {
        let manifest = Manifest::load().unwrap();
        assert!(!manifest.models.is_empty());
        let mut ids = HashSet::new();
        for model in &manifest.models {
            assert!(ids.insert(&model.id), "duplicate id {}", model.id);
            assert_eq!(model.engine, "sherpa");
            assert!(model.archive.url.starts_with("https://"));
            assert!(model.archive.url.ends_with(".tar.bz2"));
            assert_eq!(model.archive.sha256.len(), 64);
            assert!(model.archive.sha256.chars().all(|c| c.is_ascii_hexdigit()));
            assert!(model.archive.bytes > 1_000_000);
            assert!(is_plain_relative(Path::new(&model.archive.root)));
            assert!(matches!(model.segment.as_str(), "reset" | "slice"));
            assert!((1..=8).contains(&model.threads));
            assert!(!model.license.is_empty() && model.license_url.starts_with("https://"));
            assert!(!model.languages.is_empty());
            for file in model.required_files() {
                assert!(is_plain_relative(Path::new(file)), "{file}");
            }
            for clip in &model.clips {
                assert!(is_plain_relative(Path::new(&clip.file)), "{}", clip.file);
            }
        }
        assert!(manifest.find("zh-en").is_ok());
        assert!(manifest.find("nope").is_err());
    }

    #[test]
    fn unsafe_archive_paths_are_refused() {
        assert!(is_plain_relative(Path::new("test_wavs/0.wav")));
        assert!(!is_plain_relative(Path::new("../evil")));
        assert!(!is_plain_relative(Path::new("/etc/passwd")));
        assert!(!is_plain_relative(Path::new("a/../../b")));
    }

    #[test]
    fn unpack_takes_only_wanted_files_and_ignores_escapes() {
        let dir = std::env::temp_dir().join(format!("lite-unpack-test-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let archive_path = dir.join("m.tar.bz2");
        {
            let encoder = bzip2::write::BzEncoder::new(
                File::create(&archive_path).unwrap(),
                bzip2::Compression::fast(),
            );
            let mut builder = tar::Builder::new(encoder);
            let mut add = |name: &str, data: &[u8]| {
                let mut header = tar::Header::new_gnu();
                header.set_size(data.len() as u64);
                header.set_mode(0o644);
                header.set_cksum();
                builder.append_data(&mut header, name, data).unwrap();
            };
            add("model/tokens.txt", b"a 1\n");
            add("model/big-unused.onnx", &[0u8; 1000]);
            add("model/test_wavs/0.wav", b"RIFF");
            add("other/tokens.txt", b"wrong folder");
            builder.into_inner().unwrap().finish().unwrap();
        }
        let wanted: HashSet<String> = ["tokens.txt", "test_wavs/0.wav"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        let dest = dir.join("out");
        let count = unpack(&archive_path, "model", &wanted, &dest).unwrap();
        assert_eq!(count, 2);
        assert_eq!(fs::read(dest.join("tokens.txt")).unwrap(), b"a 1\n");
        assert!(dest.join("test_wavs/0.wav").is_file());
        assert!(!dest.join("big-unused.onnx").exists());
        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn a_model_counts_as_installed_only_when_complete() {
        let manifest = Manifest::load().unwrap();
        let model = manifest.find("en").unwrap();
        let dir = std::env::temp_dir().join(format!("lite-installed-test-{}", std::process::id()));
        let model_dir = model.dir(&dir);
        fs::create_dir_all(&model_dir).unwrap();
        assert!(!model.is_installed(&dir));
        for file in model.required_files() {
            fs::write(model_dir.join(file), b"x").unwrap();
        }
        // Files without the marker: an unpack that did not finish.
        assert!(!model.is_installed(&dir));
        let marker = Marker {
            id: model.id.clone(),
            sha256: model.archive.sha256.clone(),
        };
        fs::write(
            model_dir.join(MARKER),
            serde_json::to_string(&marker).unwrap(),
        )
        .unwrap();
        assert!(model.is_installed(&dir));
        fs::remove_dir_all(&dir).ok();
    }
}
