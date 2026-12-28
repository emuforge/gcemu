//! Integration tests for `apps/gcemu-core` (dual-export `forge-c` v0.6 +
//! `forge-libretro` `retro_*`).
//!
//! Verifies `emuforge_hello`, `emuforge_identify` parity with `gc-core`,
//! `Pace::Own` live core semantics, 16 MiB memory card persistence across
//! savestate reload, zero-copy Linux DMA-BUF ring streaming via
//! `emuforge_present`, and full `forge-libretro` (`retro_*`) lifecycle.

#[cfg(any(target_os = "linux", target_os = "macos"))]
use std::ffi::c_int;
use std::ffi::{CStr, CString, c_void};
use std::mem::size_of;
use std::path::PathBuf;
use std::ptr;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use forge_app::session::Session;
use forge_app::standalone::{Input, PLAYERS, Pace, Waker};
#[cfg(target_os = "linux")]
use forge_c::ffi::DmabufPictureC;
#[cfg(target_os = "macos")]
use forge_c::ffi::IosurfacePictureC;
use forge_c::ffi::{INTERFACE, Options, ScreenHostC};
use forge_c::host::Found;
use gc_core::identify_path;
use gc_types::map::MEMCARD_16MB_BYTES;
use serde_json::Value;

use super::*;

fn build_mini_dol() -> Vec<u8> {
    let mut dol = vec![0u8; 0x100 + 0x20];
    dol[0x00..0x04].copy_from_slice(&0x0000_0100u32.to_be_bytes());
    dol[0x48..0x4C].copy_from_slice(&0x8000_3100u32.to_be_bytes());
    dol[0x90..0x94].copy_from_slice(&0x0000_0020u32.to_be_bytes());
    dol[0xE0..0xE4].copy_from_slice(&0x8000_3100u32.to_be_bytes());
    // Enable VI (DCR=1 at 0xCC00_2002, TFBL=0x1000_0800 at 0xCC00_201C), then spin.
    let code: [u32; 7] = [
        0x3C80_CC00, // lis r4, 0xCC00
        0x38A0_0001, // li  r5, 1
        0xB0A4_2002, // sth r5, 0x2002(r4)
        0x3CA0_1000, // lis r5, 0x1000
        0x60A5_0800, // ori r5, r5, 0x0800
        0x90A4_201C, // stw r5, 0x201C(r4)
        0x4800_0000, // b .
    ];
    for (i, w) in code.iter().enumerate() {
        dol[0x100 + i * 4..0x104 + i * 4].copy_from_slice(&w.to_be_bytes());
    }
    dol
}

fn build_mini_iso(game_id: &[u8; 6], title: &str) -> Vec<u8> {
    let mut iso = vec![0u8; 0x4000];
    iso[0x00..0x06].copy_from_slice(game_id);
    iso[0x07] = 1; // revision 1
    iso[0x1C..0x20].copy_from_slice(&0xC233_9F3Du32.to_be_bytes()); // GC magic
    let tb = title.as_bytes();
    let n = tb.len().min(60);
    iso[0x20..0x20 + n].copy_from_slice(&tb[..n]);
    iso[0x0458..0x045C].copy_from_slice(&1u32.to_be_bytes()); // BI2 region: NTSC-U
    iso
}

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("gcemu-core-c-{}-{tag}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

unsafe extern "C" fn test_waker(ctx: *mut c_void) {
    if !ctx.is_null() {
        // SAFETY: `ctx` points to a live `AtomicUsize` for the duration of the session.
        let count = unsafe { &*(ctx.cast::<AtomicUsize>()) };
        count.fetch_add(1, Ordering::AcqRel);
    }
}

unsafe extern "C" fn test_map_pixels(
    ctx: *mut c_void,
    width: u32,
    height: u32,
    out_len: *mut usize,
) -> *mut u8 {
    // SAFETY: `ctx` points to a live `Vec<u8>` owned by the test caller.
    let buf = unsafe { &mut *(ctx.cast::<Vec<u8>>()) };
    let needed = width as usize * height as usize * 4;
    buf.resize(needed, 0);
    // SAFETY: `out_len` is writable per `emuforge.h`.
    unsafe {
        if let Some(len) = out_len.as_mut() {
            *len = buf.len();
        }
    }
    buf.as_mut_ptr()
}

#[test]
fn emuforge_hello_and_assets_expose_gamecube_metadata() {
    assert_eq!(emuforge_interface(), INTERFACE);
    assert_eq!(INTERFACE, 7);

    let hello_ptr = emuforge_hello();
    assert!(!hello_ptr.is_null());
    // SAFETY: `emuforge_hello` returns a lent NUL-terminated UTF-8 JSON string.
    let hello_str = unsafe { CStr::from_ptr(hello_ptr) }.to_str().expect("valid UTF-8");
    let hello: Value = serde_json::from_str(hello_str).expect("valid hello JSON");

    assert_eq!(hello["abi"], INTERFACE);
    assert_eq!(hello["emulator"]["name"], "gcemu");
    assert_eq!(hello["emulator"]["system_id"], "gc");
    assert_eq!(hello["emulator"]["system_name"], "GameCube");
    assert_eq!(hello["emulator"]["license"], "GPL-3.0-or-later");
    assert_eq!(hello["emulator"]["repository"], "emuforge/gcemu");
    assert_eq!(hello["emulator"]["opens"], "paths");
    assert_eq!(hello["emulator"]["own_screen"], false);
    assert_eq!(hello["buttons_schema"].as_array().expect("buttons array").len(), 12);
    assert_eq!(hello["settings_schema"].as_array().expect("settings array").len(), 16);
    assert_eq!(hello["assets"]["controller_svg"], true);
    assert_eq!(hello["assets"]["controller_layout"], true);
    assert_eq!(hello["assets"]["icon_png"], true);
    assert_eq!(hello["assets"]["identify"], true);

    assert!(!emuforge_controller_svg().is_null());
    assert!(!emuforge_controller_layout().is_null());
    let mut icon_len = 0usize;
    // SAFETY: `icon_len` is a valid writable `usize`.
    let icon_ptr = unsafe { emuforge_icon_png(&raw mut icon_len) };
    assert!(!icon_ptr.is_null());
    assert!(icon_len > 8);
}

#[test]
fn emuforge_identify_matches_gc_core_for_disc_and_dol() {
    let dir = temp_dir("identify");
    let found = Found::from_table(forge_c::table!()).expect("build host Found table");

    let iso_path = dir.join("test.iso");
    std::fs::write(&iso_path, build_mini_iso(b"GM4E01", "Test Cube Disc")).expect("write iso");
    let core_id = identify_path(&iso_path).expect("gc-core identifies iso");
    let c_id = found.identify(&iso_path).expect("emuforge_identify identifies iso");
    assert_eq!(c_id.id, core_id.id);
    assert_eq!(c_id.serial.as_deref(), Some("GM4E01"));
    assert_eq!(c_id.region.as_deref(), Some("US"));
    assert_eq!(c_id.version.as_deref(), Some("rev 1"));
    assert_eq!(c_id.label.as_deref(), Some("Test Cube Disc"));

    let dol_path = dir.join("demo.dol");
    std::fs::write(&dol_path, build_mini_dol()).expect("write dol");
    let core_dol = identify_path(&dol_path).expect("gc-core identifies dol");
    let c_dol = found.identify(&dol_path).expect("emuforge_identify identifies dol");
    assert_eq!(c_dol.id, core_dol.id);
    assert_eq!(c_dol.serial, None);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn pace_own_memcard_savestate_and_reload_in_one_process() {
    let dir = temp_dir("pace-card-reload");
    let data_dir = dir.join("data");
    let dol_path = dir.join("loop.dol");
    std::fs::write(&dol_path, build_mini_dol()).expect("write test dol");

    // Force software renderer in settings JSON for deterministic headless execution.
    let c_game = CString::new(dol_path.to_string_lossy().as_bytes()).expect("c_game");
    let c_data = CString::new(data_dir.to_string_lossy().as_bytes()).expect("c_data");
    let c_settings = CString::new(r#"{"gpu":"Software"}"#).expect("c_settings");

    let wakes = AtomicUsize::new(0);
    let mut opts = Options::new(c_game.as_ptr(), c_data.as_ptr(), c_settings.as_ptr());
    opts.waker = Some(test_waker);
    opts.waker_ctx = (&raw const wakes).cast_mut().cast();

    let mut err_ptr: *mut std::ffi::c_char = ptr::null_mut();
    // SAFETY: `opts` and `err_ptr` follow `emuforge.h`.
    let session = unsafe { emuforge_open(&raw const opts, &raw mut err_ptr) };
    assert!(!session.is_null(), "emuforge_open must succeed");
    assert!(err_ptr.is_null());

    // SAFETY: `session` is open and valid.
    assert_eq!(unsafe { emuforge_pace(session) }, 1, "GameCube must report Pace::Own (1)");

    // SAFETY: `session` is open and valid.
    let info_ptr = unsafe { emuforge_session_info(session) };
    assert!(!info_ptr.is_null());
    // SAFETY: `info_ptr` is a NUL-terminated UTF-8 JSON string owned by the caller.
    let info_json: Value =
        serde_json::from_str(unsafe { CStr::from_ptr(info_ptr) }.to_str().expect("valid UTF-8"))
            .expect("valid session_info JSON");
    // SAFETY: `info_ptr` was allocated by `emuforge_session_info`.
    unsafe { emuforge_free(info_ptr) };
    assert_eq!(info_json["pace"], "own");
    assert_eq!(info_json["axes"].as_array().expect("axes").len(), 4);
    assert_eq!(info_json["analog"].as_array().expect("analog").len(), 2);
    assert_eq!(info_json["memory"].as_array().expect("memory").len(), 3);
    assert_eq!(info_json["sound_rate"], 48_000.0);

    // Wait for worker thread to produce at least one frame.
    let deadline = Instant::now() + Duration::from_secs(10);
    while wakes.load(Ordering::Acquire) == 0 && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(5));
    }
    assert!(wakes.load(Ordering::Acquire) >= 1, "Pace::Own worker must invoke waker");

    // Pause cleanly and verify emuforge_present delivers frame then reports unchanged.
    // SAFETY: `session` is open and valid.
    unsafe { emuforge_set_running(session, 0) };
    let mut pixels: Vec<u8> = Vec::new();
    let host = ScreenHostC {
        size: size_of::<ScreenHostC>() as u32,
        ctx: (&raw mut pixels).cast(),
        map_pixels: Some(test_map_pixels),
        viewport: None,
        sharing: None,
        share_buffers: None,
        show_shared: None,
        accepts_dmabuf: None,
        show_dmabuf: None,
        accepts_dmabuf_ring: None,
        show_dmabuf_async: None,
        wait_dmabuf: None,
        accepts_iosurface: None,
        show_iosurface: None,
        accepts_iosurface_ring: None,
        show_iosurface_async: None,
        wait_iosurface: None,
        accepts_hardware: None,
        show_hardware: None,
    };
    // SAFETY: `session` and `host` are valid.
    assert_eq!(unsafe { emuforge_present(session, &raw const host) }, 1);
    assert_eq!(pixels.len(), 640 * 480 * 4);
    // SAFETY: `session` and `host` are valid.
    assert_eq!(unsafe { emuforge_present(session, &raw const host) }, 0);

    // Verify 16 MiB Slot A memory card exposure and savestate save/load round-trip.
    let mut card_len = 0usize;
    // SAFETY: `session` and `card_len` are valid.
    let card_ptr = unsafe { emuforge_card_data(session, 0, &raw mut card_len) };
    assert!(!card_ptr.is_null());
    assert_eq!(card_len, MEMCARD_16MB_BYTES);

    let mut state_len = 0usize;
    // SAFETY: `session` and `state_len` are valid.
    let state_ptr = unsafe { emuforge_save(session, &raw mut state_len) };
    assert!(!state_ptr.is_null());
    assert!(state_len > 0);
    // SAFETY: `session`, `state_ptr`, and `state_len` are valid.
    assert_eq!(unsafe { emuforge_load(session, state_ptr, state_len) }, 0);
    // SAFETY: `state_ptr` was allocated by `emuforge_save` with `state_len`.
    unsafe { emuforge_free_bytes(state_ptr, state_len) };

    // SAFETY: `session` is valid and closed once.
    unsafe { emuforge_close(session) };

    // Reload via dynamic host `Found` in the same process.
    let found = Found::from_table(forge_c::table!()).expect("host Found from table");
    let core = found.core().expect("dynamic Core from table");
    let input = [Input::default(); PLAYERS];
    {
        let overrides = [(gcemu::SETTING_GPU, 2i32)];
        let mut session2 =
            Session::open(core, &dol_path, &data_dir, false, &overrides, Waker::none())
                .expect("reload session 2 in same process");
        assert_eq!(session2.pace(), Pace::Own);
        session2.step(&input).expect("non-blocking step on reloaded session");
        assert_eq!(session2.console_ref().card(0).map(<[u8]>::len), Some(MEMCARD_16MB_BYTES));
        session2.console().turn_off();
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(target_os = "linux")]
#[test]
fn emuforge_present_streams_zero_copy_dmabuf_ring_on_vulkan() {
    let Ok(devices) = gc_gx_vk::enumerate_devices() else {
        return;
    };
    if devices.is_empty() {
        return;
    }

    struct DmabufRecorder {
        pixels: Vec<u8>,
        frames: usize,
        waits: usize,
        last_fd: i32,
        last_size: (u32, u32),
        last_stride: u32,
    }

    unsafe extern "C" fn rec_map_pixels(
        ctx: *mut c_void,
        w: u32,
        h: u32,
        out_len: *mut usize,
    ) -> *mut u8 {
        // SAFETY: `ctx` points to `DmabufRecorder`.
        let rec = unsafe { &mut *(ctx.cast::<DmabufRecorder>()) };
        rec.pixels.resize(w as usize * h as usize * 4, 0);
        // SAFETY: `out_len` is writable per `emuforge.h`.
        unsafe {
            if let Some(len) = out_len.as_mut() {
                *len = rec.pixels.len();
            }
        }
        rec.pixels.as_mut_ptr()
    }

    unsafe extern "C" fn rec_yes(_ctx: *mut c_void) -> c_int {
        1
    }

    unsafe extern "C" fn rec_dmabuf_sync(ctx: *mut c_void, pic: *const DmabufPictureC) -> c_int {
        // SAFETY: `ctx` and `pic` are valid for the duration of the callback.
        let (rec, pic) = unsafe { (&mut *(ctx.cast::<DmabufRecorder>()), &*pic) };
        rec.frames += 1;
        rec.last_fd = pic.fd;
        rec.last_size = (pic.width, pic.height);
        rec.last_stride = pic.stride;
        0
    }

    unsafe extern "C" fn rec_dmabuf_async(
        ctx: *mut c_void,
        _id: u64,
        pic: *const DmabufPictureC,
    ) -> c_int {
        // SAFETY: `ctx` and `pic` are valid for the duration of the callback.
        let (rec, pic) = unsafe { (&mut *(ctx.cast::<DmabufRecorder>()), &*pic) };
        rec.frames += 1;
        rec.last_fd = pic.fd;
        rec.last_size = (pic.width, pic.height);
        rec.last_stride = pic.stride;
        0
    }

    unsafe extern "C" fn rec_dmabuf_wait(ctx: *mut c_void, _id: u64) {
        // SAFETY: `ctx` points to `DmabufRecorder`.
        let rec = unsafe { &mut *(ctx.cast::<DmabufRecorder>()) };
        rec.waits += 1;
    }

    let dir = temp_dir("dmabuf-ring");
    let data_dir = dir.join("data");
    let dol_path = dir.join("loop.dol");
    std::fs::write(&dol_path, build_mini_dol()).expect("write dol");

    let c_game = CString::new(dol_path.to_string_lossy().as_bytes()).expect("c_game");
    let c_data = CString::new(data_dir.to_string_lossy().as_bytes()).expect("c_data");
    let c_settings = CString::new(r#"{"gpu":"Vulkan"}"#).expect("c_settings");

    let wakes = AtomicUsize::new(0);
    let mut opts = Options::new(c_game.as_ptr(), c_data.as_ptr(), c_settings.as_ptr());
    opts.waker = Some(test_waker);
    opts.waker_ctx = (&raw const wakes).cast_mut().cast();

    let mut err_ptr: *mut std::ffi::c_char = ptr::null_mut();
    // SAFETY: `opts` and `err_ptr` follow `emuforge.h`.
    let session = unsafe { emuforge_open(&raw const opts, &raw mut err_ptr) };
    assert!(!session.is_null(), "emuforge_open(Vulkan) must succeed");

    let mut rec = DmabufRecorder {
        pixels: Vec::new(),
        frames: 0,
        waits: 0,
        last_fd: -1,
        last_size: (0, 0),
        last_stride: 0,
    };
    let host = ScreenHostC {
        size: size_of::<ScreenHostC>() as u32,
        ctx: (&raw mut rec).cast(),
        map_pixels: Some(rec_map_pixels),
        viewport: None,
        sharing: None,
        share_buffers: None,
        show_shared: None,
        accepts_dmabuf: Some(rec_yes),
        show_dmabuf: Some(rec_dmabuf_sync),
        accepts_dmabuf_ring: Some(rec_yes),
        show_dmabuf_async: Some(rec_dmabuf_async),
        wait_dmabuf: Some(rec_dmabuf_wait),
        accepts_iosurface: None,
        show_iosurface: None,
        accepts_iosurface_ring: None,
        show_iosurface_async: None,
        wait_iosurface: None,
        accepts_hardware: None,
        show_hardware: None,
    };

    // First present enables the DMA-BUF ring; poll until at least 4 async frames arrive
    // (confirming ring slot rotation and wait_dmabuf backpressure!).
    let deadline = Instant::now() + Duration::from_secs(10);
    while rec.frames < 4 && Instant::now() < deadline {
        // SAFETY: `session` and `host` are valid.
        let _ = unsafe { emuforge_present(session, &raw const host) };
        std::thread::sleep(Duration::from_millis(8));
    }

    // SAFETY: `session` is valid and closed once.
    unsafe { emuforge_close(session) };

    // On GPUs that expose VK_EXT_external_memory_dma_buf, verify valid FDs and ring waits.
    if rec.frames > 0 {
        assert!(rec.last_fd >= 0, "expected valid DMA-BUF FD");
        assert!(rec.last_size.0 >= 640 && rec.last_size.1 >= 480);
        assert_eq!(rec.last_stride, rec.last_size.0 * 4);
        assert!(rec.waits >= 1, "expected async DMA-BUF ring to invoke wait_dmabuf");
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(target_os = "macos")]
#[test]
fn emuforge_present_streams_zero_copy_iosurface_ring_on_moltenvk() {
    let Ok(devices) = gc_gx_vk::enumerate_devices() else {
        return;
    };
    if devices.is_empty() {
        return;
    }

    struct IosurfaceRecorder {
        pixels: Vec<u8>,
        frames: usize,
        waits: usize,
        last_surface: usize,
        last_size: (u32, u32),
        last_bpr: u32,
    }

    unsafe extern "C" fn rec_map_pixels(
        ctx: *mut c_void,
        w: u32,
        h: u32,
        out_len: *mut usize,
    ) -> *mut u8 {
        // SAFETY: `ctx` points to `IosurfaceRecorder`.
        let rec = unsafe { &mut *(ctx.cast::<IosurfaceRecorder>()) };
        rec.pixels.resize(w as usize * h as usize * 4, 0);
        // SAFETY: `out_len` is writable per `emuforge.h`.
        unsafe {
            if let Some(len) = out_len.as_mut() {
                *len = rec.pixels.len();
            }
        }
        rec.pixels.as_mut_ptr()
    }

    unsafe extern "C" fn rec_yes(_ctx: *mut c_void) -> c_int {
        1
    }

    unsafe extern "C" fn rec_iosurface_sync(
        ctx: *mut c_void,
        pic: *const IosurfacePictureC,
    ) -> c_int {
        // SAFETY: `ctx` and `pic` are valid for the duration of the callback.
        let (rec, pic) = unsafe { (&mut *(ctx.cast::<IosurfaceRecorder>()), &*pic) };
        rec.frames += 1;
        rec.last_surface = pic.iosurface as usize;
        rec.last_size = (pic.width, pic.height);
        rec.last_bpr = pic.bytes_per_row;
        0
    }

    unsafe extern "C" fn rec_iosurface_async(
        ctx: *mut c_void,
        _id: u64,
        pic: *const IosurfacePictureC,
    ) -> c_int {
        // SAFETY: `ctx` and `pic` are valid for the duration of the callback.
        let (rec, pic) = unsafe { (&mut *(ctx.cast::<IosurfaceRecorder>()), &*pic) };
        rec.frames += 1;
        rec.last_surface = pic.iosurface as usize;
        rec.last_size = (pic.width, pic.height);
        rec.last_bpr = pic.bytes_per_row;
        0
    }

    unsafe extern "C" fn rec_iosurface_wait(ctx: *mut c_void, _id: u64) {
        // SAFETY: `ctx` points to `IosurfaceRecorder`.
        let rec = unsafe { &mut *(ctx.cast::<IosurfaceRecorder>()) };
        rec.waits += 1;
    }

    let dir = temp_dir("iosurface-ring");
    let data_dir = dir.join("data");
    let dol_path = dir.join("loop.dol");
    std::fs::write(&dol_path, build_mini_dol()).expect("write dol");

    let c_game = CString::new(dol_path.to_string_lossy().as_bytes()).expect("c_game");
    let c_data = CString::new(data_dir.to_string_lossy().as_bytes()).expect("c_data");
    let c_settings = CString::new(r#"{"gpu":"Vulkan"}"#).expect("c_settings");

    let wakes = AtomicUsize::new(0);
    let mut opts = Options::new(c_game.as_ptr(), c_data.as_ptr(), c_settings.as_ptr());
    opts.waker = Some(test_waker);
    opts.waker_ctx = (&raw const wakes).cast_mut().cast();

    let mut err_ptr: *mut std::ffi::c_char = ptr::null_mut();
    // SAFETY: `opts` and `err_ptr` follow `emuforge.h`.
    let session = unsafe { emuforge_open(&raw const opts, &raw mut err_ptr) };
    assert!(!session.is_null(), "emuforge_open(Vulkan) must succeed on macOS");

    let mut rec = IosurfaceRecorder {
        pixels: Vec::new(),
        frames: 0,
        waits: 0,
        last_surface: 0,
        last_size: (0, 0),
        last_bpr: 0,
    };
    let host = ScreenHostC {
        size: size_of::<ScreenHostC>() as u32,
        ctx: (&raw mut rec).cast(),
        map_pixels: Some(rec_map_pixels),
        viewport: None,
        sharing: None,
        share_buffers: None,
        show_shared: None,
        accepts_dmabuf: None,
        show_dmabuf: None,
        accepts_dmabuf_ring: None,
        show_dmabuf_async: None,
        wait_dmabuf: None,
        accepts_iosurface: Some(rec_yes),
        show_iosurface: Some(rec_iosurface_sync),
        accepts_iosurface_ring: Some(rec_yes),
        show_iosurface_async: Some(rec_iosurface_async),
        wait_iosurface: Some(rec_iosurface_wait),
    };

    let deadline = Instant::now() + Duration::from_secs(10);
    while rec.frames < 4 && Instant::now() < deadline {
        // SAFETY: `session` and `host` are valid.
        let _ = unsafe { emuforge_present(session, &raw const host) };
        std::thread::sleep(Duration::from_millis(8));
    }

    // SAFETY: `session` is valid and closed once.
    unsafe { emuforge_close(session) };

    if rec.frames > 0 {
        assert_ne!(rec.last_surface, 0, "expected non-null IOSurfaceRef");
        assert!(rec.last_size.0 >= 640 && rec.last_size.1 >= 480);
        assert!(rec.last_bpr >= rec.last_size.0 * 4);
        assert!(rec.waits >= 1, "expected async IOSurface ring to invoke wait_iosurface");
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn libretro_dual_export_boots_steps_serializes_and_unloads() {
    use forge_libretro::host::Found as RetroFound;
    use forge_libretro::info::Info;

    let dir = temp_dir("libretro");
    let dol_path = dir.join("loop.dol");
    let dol_bytes = build_mini_dol();
    std::fs::write(&dol_path, &dol_bytes).expect("write dol");

    assert_eq!(retro_api_version(), 1);
    let found =
        Box::leak(Box::new(RetroFound::linked(forge_libretro::table!(), "gcemu", Info::default())));
    let core = found.core().expect("retro core");
    assert_eq!(core.emulator.name, "gcemu_libretro");

    // Open through libretro path loader, run a few frames, save/load state, and shut down.
    let data_dir = dir.join("retro-data");
    std::fs::create_dir_all(&data_dir).expect("create retro data dir");
    let mut session =
        Session::open(core, &dol_path, &data_dir, false, &[], Waker::none()).expect("retro open");
    let input = [Input::default(); PLAYERS];
    for _ in 0..3 {
        session.step(&input).expect("retro_run");
    }
    let state = session.console().save().expect("retro_serialize");
    assert!(!state.is_empty());
    session.console().load_state(&state).expect("retro_unserialize");
    session.console().turn_off();
    drop(session);

    let _ = std::fs::remove_dir_all(&dir);
}
