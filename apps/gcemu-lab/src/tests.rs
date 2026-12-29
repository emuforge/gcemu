//! Unit tests covering CLI parsing, canonical `identify` wiring, `sweep`,
//! `summary`, `pack` (including `-dirty` rejection), `reload` determinism,
//! GameCube controller mapping, and `serve`/`ask` IPC.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use forge_lab::data::{Emulator, SCHEMA, Title};
use forge_lab::report::{Outcome, Stage};
use gc_core::DiscFormat;
use gc_types::{Region, pad_buttons};

use crate::identify::{self, TitleIdentity};
use crate::server::{DispatchOutcome, InteractiveSession};
use crate::session::{GcSession, SessionConfig, pad_input_for_buttons};
use crate::sweep::{
    EMULATOR_ID, Record, SYSTEM_ID, check_not_blocked, pack_with_commit, reload,
    run_one_with_commit, summarize_records, unattended_buttons,
};
use crate::{ParsedArgs, run};

static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

fn temp_dir(label: &str) -> PathBuf {
    let n = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let dir = std::env::temp_dir().join(format!("gcemu-lab-test-{label}-{pid}-{n}"));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

/// Builds a minimal valid GameCube `.dol` binary executing an infinite counter loop:
///   0x8000_3100: addi r3, r3, 1  (0x3863_0001)
///   0x8000_3104: b -4            (0x4BFF_FFFC)
fn build_mini_dol() -> Vec<u8> {
    let mut dol = vec![0u8; 0x100 + 0x20];
    dol[0x00..0x04].copy_from_slice(&0x0000_0100u32.to_be_bytes());
    dol[0x48..0x4C].copy_from_slice(&0x8000_3100u32.to_be_bytes());
    dol[0x90..0x94].copy_from_slice(&0x0000_0020u32.to_be_bytes());
    dol[0xE0..0xE4].copy_from_slice(&0x8000_3100u32.to_be_bytes());
    dol[0x100..0x104].copy_from_slice(&0x3863_0001u32.to_be_bytes());
    dol[0x104..0x108].copy_from_slice(&0x4BFF_FFFCu32.to_be_bytes());
    dol
}

/// Builds a minimal valid GameCube `.iso` with `boot.bin` and `bi2.bin`.
fn build_mini_iso(
    game_id: &[u8; 6],
    disc_number: u8,
    revision: u8,
    country: u32,
    title: &str,
) -> Vec<u8> {
    let mut iso = vec![0u8; 0x4000];
    iso[0x00..0x06].copy_from_slice(game_id);
    iso[0x06] = disc_number;
    iso[0x07] = revision;
    iso[0x1C..0x20].copy_from_slice(&0xC233_9F3Du32.to_be_bytes());
    let tb = title.as_bytes();
    iso[0x20..0x20 + tb.len()].copy_from_slice(tb);
    iso[0x458..0x45C].copy_from_slice(&country.to_be_bytes());
    iso
}

fn write_test_database(dir: &Path, title_id: &str, name: &str) {
    std::fs::create_dir_all(dir).expect("create db dir");
    let emu = Emulator {
        schema: SCHEMA,
        id: EMULATOR_ID.into(),
        system: SYSTEM_ID.into(),
        system_name: "Nintendo GameCube".into(),
        about: "Nintendo GameCube emulator in Rust".into(),
        source: "emuforge/gcemu".into(),
        docs: "/gcemu/".into(),
        media: "/gcemu-compatibility/".into(),
    };
    std::fs::write(dir.join("emulator.json"), serde_json::to_string_pretty(&emu).unwrap())
        .expect("write emulator.json");
    let titles = vec![Title {
        id: title_id.into(),
        name: name.into(),
        aliases: Vec::new(),
        publisher: "Test".into(),
        pictures: true,
        known: Vec::new(),
    }];
    std::fs::write(dir.join("titles.json"), serde_json::to_string_pretty(&titles).unwrap())
        .expect("write titles.json");
}

#[test]
fn cli_arg_parsing_and_help_dispatch() {
    let help = vec!["help".to_owned()];
    assert!(run(&help).is_ok());

    let bad = vec!["bogus".to_owned()];
    assert!(run(&bad).is_err());

    let parsed = ParsedArgs::parse(
        &[
            "game.rvz".into(),
            "--seconds".into(),
            "30".into(),
            "--jobs".into(),
            "2".into(),
            "--run-one".into(),
        ],
        &["seconds", "jobs"],
        &["run-one"],
    )
    .expect("parse args");
    assert_eq!(parsed.one_path().unwrap(), Path::new("game.rvz"));
    assert_eq!(parsed.number("seconds", 60, 1, 3600).unwrap(), 30);
    assert_eq!(parsed.number("jobs", 4, 1, 256).unwrap(), 2);
    assert!(parsed.flags.contains("run-one"));

    assert!(ParsedArgs::parse(&["--unknown".into()], &[], &[]).is_err());
}

#[test]
fn identify_matches_gc_core_for_iso_and_dol() {
    let iso = build_mini_iso(b"GM4E01", 0, 0, 1, "Mario Kart Double Dash!");
    let core = gc_core::identify_bytes(&iso).expect("gc_core identify ISO");
    let lab = identify::identify_bytes(&iso).expect("lab identify ISO");
    assert_eq!(lab.id, core.id.to_ascii_lowercase());
    assert_eq!(lab.id, "gm4e01");
    assert_eq!(lab.serial.as_deref(), Some("GM4E01"));
    assert_eq!(lab.release, "0");
    assert_eq!(lab.region, "US");
    assert_eq!(lab.label, "Mario Kart Double Dash!");
    assert_eq!(lab.format, DiscFormat::Iso);

    // Disc 2 rev 1 formatting
    let disc2 = build_mini_iso(b"GALE01", 1, 2, 2, "PAL Disc 2");
    let lab2 = identify::identify_bytes(&disc2).expect("lab identify disc 2");
    assert_eq!(lab2.id, "gale01");
    assert_eq!(lab2.release, "d2-r2");
    assert_eq!(lab2.region, "EU");

    // Standalone DOL matches gc_core SHA-1 1:1
    let dol = build_mini_dol();
    let core_dol = gc_core::identify_bytes(&dol).expect("gc_core identify DOL");
    let lab_dol = identify::identify_bytes(&dol).expect("lab identify DOL");
    assert_eq!(lab_dol.id, core_dol.id);
    assert_eq!(lab_dol.id.len(), 40);
    assert_eq!(lab_dol.serial, None);
    assert_eq!(lab_dol.format, DiscFormat::Dol);
}

#[test]
fn pad_button_mapping_and_unattended_schedule() {
    let pad = pad_input_for_buttons(&[
        "a".into(),
        "start".into(),
        "l".into(),
        "r".into(),
        "stick_right".into(),
        "c_stick_up".into(),
    ])
    .expect("valid GC buttons");
    assert!(pad.connected);
    assert_ne!(pad.buttons & pad_buttons::A, 0);
    assert_ne!(pad.buttons & pad_buttons::START, 0);
    assert_ne!(pad.buttons & pad_buttons::L, 0);
    assert_ne!(pad.buttons & pad_buttons::R, 0);
    assert_eq!(pad.trigger_l, 255);
    assert_eq!(pad.trigger_r, 255);
    assert_eq!(pad.stick_x, 0xFF);
    assert_eq!(pad.c_stick_y, 0xFF);

    assert!(pad_input_for_buttons(&["nonexistent".into()]).is_err());

    assert!(unattended_buttons(0, false).is_empty());
    assert_eq!(unattended_buttons(240, false), vec!["start"]);
    assert_eq!(unattended_buttons(340, false), vec!["a"]);
    assert_eq!(unattended_buttons(240, true), vec!["start"]);
    assert_eq!(unattended_buttons(265, true), vec!["stick_right"]);
    assert_eq!(unattended_buttons(340, true), vec!["a"]);
}

#[test]
fn sweep_summary_pack_and_dirty_rejection_end_to_end() {
    let root = temp_dir("sweep-pack");
    let dol_path = root.join("counter.dol");
    std::fs::write(&dol_path, build_mini_dol()).expect("write dol");

    let ident = identify::identify_path(&dol_path).expect("identify dol");
    let out_dir = root.join("lab");
    let run_folder = out_dir.join(format!("{}-{}", ident.id, ident.release));

    let clean_commit = "0123456789ab";
    let record = run_one_with_commit(
        &dol_path,
        1,
        &run_folder,
        clean_commit,
        SessionConfig::deterministic(),
    )
    .expect("run_one");
    assert_eq!(record.outcome, Outcome::Running);
    assert_eq!(record.id, ident.id);
    assert!(record.seconds >= 0.9);
    assert!(run_folder.join("sweep.json").is_file());

    // Summary groups cleanly.
    let summary = summarize_records(std::slice::from_ref(&record));
    assert_eq!(summary.total, 1);
    assert_eq!(summary.stages[0], (Stage::Nothing, 1));
    assert_eq!(summary.causes.len(), 1);

    // Pack succeeds for a clean commit with matching database.
    let db_dir = root.join("db");
    write_test_database(&db_dir, &ident.id, "Counter Homebrew");
    let pack_out = root.join("packed");
    let batch =
        pack_with_commit(&pack_out, &db_dir, &out_dir, clean_commit).expect("pack clean commit");
    assert_eq!(batch.runs.len(), 1);
    assert_eq!(batch.runs[0].title, ident.id);

    // Pack refuses -dirty builds.
    let dirty_commit = "0123456789ab-dirty";
    let mut dirty_rec = record;
    dirty_rec.commit = dirty_commit.into();
    dirty_rec.write(&run_folder).expect("write dirty record");
    let pack_dirty = root.join("packed-dirty");
    assert!(pack_with_commit(&pack_dirty, &db_dir, &out_dir, dirty_commit).is_err());

    // Blocked check helper works cleanly.
    assert!(check_not_blocked(SYSTEM_ID, &ident.id).is_ok());
    assert!(check_not_blocked("xbox", "5454007b").is_err());

    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn reload_verifies_savestate_determinism_on_dol() {
    let root = temp_dir("reload");
    let dol_path = root.join("counter.dol");
    std::fs::write(&dol_path, build_mini_dol()).expect("write dol");

    let checked = reload(&dol_path, 1, Some(4)).expect("reload determinism");
    assert_eq!(checked, 2);

    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn interactive_session_and_unix_ipc_round_trip() {
    let root = temp_dir("serve");
    let dol_bytes = build_mini_dol();
    let ident = identify::identify_bytes(&dol_bytes).expect("identify dol");
    let session = GcSession::from_bytes(dol_bytes, ident).expect("open session");
    let mut interactive = InteractiveSession::new(session, root.clone()).expect("init interactive");

    let r1 = interactive.execute_line("wait 34; save s1; press a 34 17").expect("exec");
    assert!(matches!(r1, DispatchOutcome::Continue(ref s) if s.contains("save(s1)")));
    assert!(root.join("states/s1.state").is_file());
    assert!(root.join("memcard_a.raw").is_file());
    assert!(root.join("screen.jpg").is_file());

    let r2 = interactive.execute_line("load s1; prove 34").expect("load + prove");
    assert!(matches!(r2, DispatchOutcome::Continue(ref s) if s.contains("load(s1)")));

    #[cfg(unix)]
    {
        use std::os::unix::net::UnixListener;
        use std::thread;

        let sock = root.join("socket");
        let listener = UnixListener::bind(&sock).expect("bind unix socket");
        let sock_client = sock.clone();
        let handle = thread::spawn(move || {
            let reply1 = crate::server::ask(&sock_client, "wait 17").expect("ask wait");
            let reply2 = crate::server::ask(&sock_client, "quit").expect("ask quit");
            (reply1, reply2)
        });
        crate::server::serve_listener(&listener, &mut interactive).expect("serve listener");
        let (reply1, reply2) = handle.join().expect("client thread");
        assert!(reply1.starts_with("ok frames="));
        assert!(reply2.starts_with("ok quit frames="));
    }

    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn record_stage_progression_follows_evidence_rules() {
    let ident = TitleIdentity {
        id: "gm4e01".into(),
        release: "0".into(),
        serial: Some("GM4E01".into()),
        region: "US",
        version: "0".into(),
        label: "Mario Kart Double Dash!".into(),
        format: DiscFormat::Rvz,
        gc_region: Region::NtscU,
    };
    let mut rec = Record::new("0123456789ab", &ident);
    assert_eq!(rec.stage(), Stage::Nothing);
    rec.first_picture = Some(0.5);
    assert_eq!(rec.stage(), Stage::Picture);
    let run = rec.to_run();
    assert_eq!(run.title, "gm4e01");
    assert_eq!(run.stage, Stage::Picture);
    assert_eq!(run.first_picture, Some(0.5));
}
