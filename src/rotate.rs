use std::fs::{self, File, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};

use chrono::Utc;
use flate2::write::GzEncoder;
use flate2::Compression;
use serde_json::Value;
use tracing::{info, warn};

/// Appends JSON lines to `{base}-YYYYMMDD.jsonl` in `dir`, switching files at
/// UTC midnight and gzipping the closed day in a background thread. Analysis
/// code should glob `{base}-*.jsonl*` — pandas and the replay loader read
/// .gz transparently.
pub struct RotatingLog {
    dir: PathBuf,
    base: String,
    day: String,
    file: File,
}

impl RotatingLog {
    pub fn open(dir: &Path, base: &str) -> io::Result<Self> {
        let day = today();
        // Compress leftovers from previous days (e.g. a restart that skipped
        // midnight leaves yesterday's file uncompressed).
        compress_stale(dir, base, &day);
        let file = open_day(dir, base, &day)?;
        Ok(Self { dir: dir.to_path_buf(), base: base.to_string(), day, file })
    }

    /// Append one record as a single write() syscall (interleaving-safe).
    pub fn append(&mut self, rec: &Value) -> io::Result<()> {
        let now = today();
        if now != self.day {
            let closed = path_for(&self.dir, &self.base, &self.day);
            self.file = open_day(&self.dir, &self.base, &now)?;
            self.day = now;
            std::thread::spawn(move || gzip_and_remove(&closed));
        }
        let mut line = rec.to_string();
        line.push('\n');
        self.file.write_all(line.as_bytes())
    }
}

fn today() -> String {
    Utc::now().format("%Y%m%d").to_string()
}

fn path_for(dir: &Path, base: &str, day: &str) -> PathBuf {
    dir.join(format!("{base}-{day}.jsonl"))
}

fn open_day(dir: &Path, base: &str, day: &str) -> io::Result<File> {
    OpenOptions::new().create(true).append(true).open(path_for(dir, base, day))
}

fn compress_stale(dir: &Path, base: &str, today: &str) {
    let Ok(entries) = fs::read_dir(dir) else { return };
    let prefix = format!("{base}-");
    let current = format!("{base}-{today}.jsonl");
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        if name.starts_with(&prefix) && name.ends_with(".jsonl") && name != current {
            let path = entry.path();
            std::thread::spawn(move || gzip_and_remove(&path));
        }
    }
}

fn gzip_and_remove(path: &Path) {
    let gz_path = path.with_extension("jsonl.gz");
    let result = (|| -> io::Result<()> {
        let mut input = File::open(path)?;
        let out = File::create(&gz_path)?;
        let mut encoder = GzEncoder::new(out, Compression::default());
        io::copy(&mut input, &mut encoder)?;
        encoder.finish()?;
        fs::remove_file(path)
    })();
    match result {
        Ok(()) => info!("rotated {} -> {}", path.display(), gz_path.display()),
        Err(e) => warn!("rotation failed for {}: {e}", path.display()),
    }
}
