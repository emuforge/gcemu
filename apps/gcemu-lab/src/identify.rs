//! Canonical Nintendo GameCube title identification for `gcemu-lab`.
//!
//! Delegates all disc (`.rvz`, `.wia`, `.iso`, `.gcm`, `.ciso`, `.gcz`) and
//! standalone executable (`.dol`, `.elf`) identification directly to
//! `gc_core::identify_path` / `gc_core::identify_bytes` so `apps/gcemu`,
//! `apps/gcemu-core`, `apps/gcemu-lab`, and `gcemu-compatibility/titles.json`
//! stay in 1:1 agreement.

use std::path::{Path, PathBuf};

use gc_core::DiscFormat;
use gc_types::Region;

/// Supported file extensions (lowercase, without leading dot) for GameCube media.
pub(crate) const MEDIA_EXTENSIONS: &[&str] =
    &["rvz", "wia", "iso", "gcm", "ciso", "gcz", "dol", "elf"];

/// Canonical title identity shared across `identify`, `sweep`, `pack`, `serve`,
/// and `reload`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct TitleIdentity {
    /// Permanently lowercase title identifier valid for `forge_lab::data::Title`.
    pub id: String,
    /// Lowercase release token valid for `forge_lab::data::Run::release`.
    pub release: String,
    /// Canonical uppercase 6-char GameCube Game ID for discs (e.g. `GM4E01`),
    /// or `None` for standalone `.dol`/`.elf` binaries.
    pub serial: Option<String>,
    /// Region code string (`US`, `JP`, `EU`).
    pub region: &'static str,
    /// Disc revision string (`0`, `1`, or `d2-r0` for disc 2).
    pub version: String,
    /// Human-readable display label (internal disc title or filename stem).
    pub label: String,
    /// Detected container or executable format.
    pub format: DiscFormat,
    /// Console region enum from `gc-core`.
    pub gc_region: Region,
}

impl TitleIdentity {
    fn from_parts(
        raw_id: String,
        disc_number: u8,
        revision: u8,
        gc_region: Region,
        title: String,
        format: DiscFormat,
    ) -> Self {
        let is_disc = !matches!(format, DiscFormat::Dol | DiscFormat::Elf);
        let id = sanitize_word(&raw_id);
        let serial = is_disc.then(|| raw_id.to_ascii_uppercase());
        let release = release_word(disc_number, revision);
        let region = region_tag(gc_region);
        let label = if title.trim().is_empty() {
            serial.clone().unwrap_or_else(|| id[..id.len().min(12)].to_owned())
        } else {
            title
        };
        Self {
            id,
            release: release.clone(),
            serial,
            region,
            version: release,
            label,
            format,
            gc_region,
        }
    }
}

/// Converts a raw Game ID or SHA-1 hex string into a lowercase `forge_lab` word.
pub(crate) fn sanitize_word(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.trim().chars() {
        let c = ch.to_ascii_lowercase();
        if c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-' || c == '_' {
            out.push(c);
        }
    }
    if out.is_empty() { "unknown".to_owned() } else { out }
}

/// Converts disc number and revision into a valid lowercase `forge_lab` release
/// token (`[a-z0-9_-]`, length 1..=32).
pub(crate) fn release_word(disc_number: u8, revision: u8) -> String {
    if disc_number == 0 {
        revision.to_string()
    } else {
        format!("d{}-r{revision}", disc_number + 1)
    }
}

/// Maps a GameCube [`Region`] to a short two-letter tag.
pub(crate) const fn region_tag(region: Region) -> &'static str {
    match region {
        Region::NtscJ => "JP",
        Region::Pal => "EU",
        Region::NtscU | Region::Auto => "US",
    }
}

/// Identifies a GameCube disc image or standalone `.dol`/`.elf` on disk
/// strictly read-only via `gc_core::identify_path`.
pub(crate) fn identify_path(path: &Path) -> Result<TitleIdentity, String> {
    let core = gc_core::identify_path(path).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(TitleIdentity::from_parts(
        core.id,
        core.disc_number,
        core.revision,
        core.region,
        core.title,
        core.format,
    ))
}

/// Identifies a GameCube disc image or standalone `.dol`/`.elf` from raw bytes
/// via `gc_core::identify_bytes`.
#[cfg(test)]
pub(crate) fn identify_bytes(bytes: &[u8]) -> Result<TitleIdentity, String> {
    let core = gc_core::identify_bytes(bytes).map_err(|e| e.to_string())?;
    Ok(TitleIdentity::from_parts(
        core.id,
        core.disc_number,
        core.revision,
        core.region,
        core.title,
        core.format,
    ))
}

/// Returns whether `path` has a supported GameCube media extension.
fn is_media_file(path: &Path) -> bool {
    let Some(ext) = path.extension().and_then(|e| e.to_str()) else {
        return false;
    };
    MEDIA_EXTENSIONS.contains(&ext.to_ascii_lowercase().as_str())
}

fn collect_media(path: &Path, out: &mut Vec<PathBuf>) -> Result<(), String> {
    let meta = std::fs::metadata(path).map_err(|e| format!("{}: {e}", path.display()))?;
    if meta.is_file() {
        out.push(path.to_path_buf());
        return Ok(());
    }
    if meta.is_dir() {
        let entries = std::fs::read_dir(path).map_err(|e| format!("{}: {e}", path.display()))?;
        for entry in entries {
            let entry = entry.map_err(|e| format!("{}: {e}", path.display()))?;
            let child = entry.path();
            if child.is_dir() {
                collect_media(&child, out)?;
            } else if child.is_file() && is_media_file(&child) {
                out.push(child);
            }
        }
    }
    Ok(())
}

/// Finds all GameCube game files named directly or under directories in `paths`,
/// returning them sorted and deduplicated.
pub(crate) fn find_games(paths: &[String]) -> Result<Vec<PathBuf>, String> {
    let mut found = Vec::new();
    for raw in paths {
        collect_media(Path::new(raw), &mut found)?;
    }
    found.sort();
    found.dedup();
    if found.is_empty() {
        return Err(
            "no GameCube games found; pass .rvz, .wia, .iso, .gcm, .ciso, .gcz, .dol, or .elf files or folders"
                .into(),
        );
    }
    Ok(found)
}
