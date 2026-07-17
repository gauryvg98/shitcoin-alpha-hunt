use std::io;
use std::path::Path;

use serde_json::Value;

/// Atomically publish a status snapshot: write to a temp file, then rename.
/// Readers (the dashboard) never observe a torn file, and a stale `ts`
/// inside the snapshot doubles as a process-down signal.
pub fn write(dir: &Path, name: &str, value: &Value) -> io::Result<()> {
    let tmp = dir.join(format!(".{name}.tmp"));
    std::fs::write(&tmp, value.to_string())?;
    std::fs::rename(&tmp, dir.join(name))
}
