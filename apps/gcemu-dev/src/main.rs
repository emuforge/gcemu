//! Headless Nintendo GameCube developer runner and verification CLI (`gcemu-dev`).
#![cfg_attr(not(target_os = "android"), forbid(unsafe_code))]
#![deny(unsafe_code)]

mod image;

use std::collections::HashSet;
use std::env;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use gc_core::{FrameProfile, Machine, identify_path};
use gc_gx::{BpState, CpState, DrawPacket, EfbCopyRequest, GxEventSink, PeState, XfState};
use gc_types::{
    CpuMode, DeinterlaceMode, DiscSpeed, DspMode, GpuMode, GxRenderConfig, PadInput, PowerOn,
    TextureFilter, VideoStandard,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Command {
    Info,
    Run,
    Verify,
    Hwtest,
}

#[derive(Debug)]
struct CliOptions {
    command: Command,
    game_path: Option<PathBuf>,
    frames: u32,
    cpu_mode: CpuMode,
    dsp_mode: DspMode,
    gpu_mode: GpuMode,
    disc_speed: DiscSpeed,
    render_config: GxRenderConfig,
    cache_dir: Option<PathBuf>,
    state_path: Option<PathBuf>,
    profile: bool,
    check_jit: bool,
    dump_frame: Option<PathBuf>,
    trace: bool,
    osreport: bool,
    state_roundtrip: bool,
    auto_input: bool,
    memcard: bool,
    diagnose: bool,
    expect_pass: Option<String>,
    fail_pattern: Option<String>,
    json: bool,
}

impl Default for CliOptions {
    fn default() -> Self {
        Self {
            command: Command::Run,
            game_path: None,
            frames: 10,
            cpu_mode: CpuMode::Automatic,
            dsp_mode: DspMode::Hle,
            gpu_mode: GpuMode::Automatic,
            disc_speed: DiscSpeed::Console,
            render_config: GxRenderConfig::default(),
            cache_dir: None,
            state_path: None,
            profile: false,
            check_jit: false,
            dump_frame: None,
            trace: false,
            osreport: false,
            state_roundtrip: false,
            auto_input: false,
            memcard: false,
            diagnose: false,
            expect_pass: None,
            fail_pattern: None,
            json: false,
        }
    }
}

fn print_usage() {
    eprintln!(
        "Usage: gcemu-dev [info|run|verify|hwtest] <path> [options]\n\
         \n\
         Options:\n\
         \x20 --frames N                       Number of frames to step (default: 10)\n\
         \x20 --max-frames N                   Maximum frames per hwtest binary (default: 10)\n\
         \x20 --expect-pass <text>             Substring required in hwtest UART output\n\
         \x20 --fail-pattern <text>            Substring marking hwtest failure in UART output\n\
         \x20 --cpu auto|jit|interpreter       CPU backend (default: auto)\n\
         \x20 --dsp lle|hle                    DSP backend (default: hle)\n\
         \x20 --gpu auto|vulkan|software       GX backend (default: auto)\n\
         \x20 --scale 1..8                     Internal EFB resolution scale (default: 1)\n\
         \x20 --fxaa                           Enable FXAA anti-aliasing\n\
         \x20 --anisotropy 1|2|4|8|16          Anisotropic filtering level (default: 1)\n\
         \x20 --filter native|bilinear|nearest Texture filter override (default: native)\n\
         \x20 --deinterlace bob|blend|weave    Interlaced deinterlacing mode (default: bob)\n\
         \x20 --disc-speed console|fast        Optical drive timing (default: console)\n\
         \x20 --cache-dir <dir>                Vulkan vk-pipeline-cache.bin directory\n\
         \x20 --state <path>                   Load forge-app slot or raw GCEM savestate before stepping\n\
         \x20 --profile                        Print per-subsystem ms/frame and GX/JIT/DSP profile breakdown\n\
         \x20 --check-jit                      Run interpreter lockstep check against JIT\n\
         \x20 --dump-frame <path>              Write final RGBA framebuffer as .png or .ppm\n\
         \x20 --trace                          Print per-frame CPU/VI/GX/DSP/DI telemetry\n\
         \x20 --osreport                       Print Apploader & EXI UART OSReport lines\n\
         \x20 --state-roundtrip                Save & reload savestate mid-run and verify\n\
         \x20 --json                           Emit machine-readable JSON summary\n\
         \x20 -h, --help                       Show this help message"
    );
}

fn parse_args(args: &[String]) -> Result<Option<CliOptions>, String> {
    let mut opts = CliOptions::default();
    let mut i = 0usize;

    if let Some(first) = args.first() {
        match first.as_str() {
            "-h" | "--help" => {
                print_usage();
                return Ok(None);
            }
            "info" => {
                opts.command = Command::Info;
                i = 1;
            }
            "run" => {
                opts.command = Command::Run;
                i = 1;
            }
            "verify" => {
                opts.command = Command::Verify;
                opts.state_roundtrip = true;
                i = 1;
            }
            "hwtest" => {
                opts.command = Command::Hwtest;
                i = 1;
            }
            _ => {}
        }
    }

    while i < args.len() {
        let arg = args[i].as_str();
        match arg {
            "-h" | "--help" => {
                print_usage();
                return Ok(None);
            }
            "--frames" | "--max-frames" => {
                i += 1;
                let v = args.get(i).ok_or("--frames/--max-frames requires a number")?;
                opts.frames = v.parse().map_err(|_| format!("invalid {arg} value: {v}"))?;
            }
            "--expect-pass" => {
                i += 1;
                let v = args.get(i).ok_or("--expect-pass requires a substring")?;
                opts.expect_pass = Some(v.clone());
            }
            "--fail-pattern" => {
                i += 1;
                let v = args.get(i).ok_or("--fail-pattern requires a substring")?;
                opts.fail_pattern = Some(v.clone());
            }
            "--cpu" => {
                i += 1;
                let v = args.get(i).ok_or("--cpu requires auto|jit|interpreter")?;
                opts.cpu_mode = match v.to_ascii_lowercase().as_str() {
                    "interpreter" | "interp" => CpuMode::Interpreter,
                    "jit" => CpuMode::Jit,
                    "auto" | "automatic" => CpuMode::Automatic,
                    _ => return Err(format!("invalid --cpu value: {v}")),
                };
            }
            "--dsp" => {
                i += 1;
                let v = args.get(i).ok_or("--dsp requires lle|hle")?;
                opts.dsp_mode = match v.to_ascii_lowercase().as_str() {
                    "lle" => DspMode::Lle,
                    "hle" => DspMode::Hle,
                    _ => return Err(format!("invalid --dsp value: {v}")),
                };
            }
            "--gpu" => {
                i += 1;
                let v = args.get(i).ok_or("--gpu requires auto|vulkan|software")?;
                opts.gpu_mode = match v.to_ascii_lowercase().as_str() {
                    "software" | "sw" => GpuMode::Software,
                    "vulkan" | "vk" => GpuMode::Vulkan,
                    "auto" | "automatic" => GpuMode::Automatic,
                    _ => return Err(format!("invalid --gpu value: {v}")),
                };
            }
            "--scale" => {
                i += 1;
                let v = args.get(i).ok_or("--scale requires 1..8")?;
                let s: u32 = v.parse().map_err(|_| format!("invalid --scale value: {v}"))?;
                if !(1..=8).contains(&s) {
                    return Err(format!("--scale must be in 1..=8, got {s}"));
                }
                opts.render_config.render_scale = s;
            }
            "--fxaa" => opts.render_config.fxaa = true,
            "--anisotropy" => {
                i += 1;
                let v = args.get(i).ok_or("--anisotropy requires 1|2|4|8|16")?;
                let a: u32 = v.parse().map_err(|_| format!("invalid --anisotropy value: {v}"))?;
                if !matches!(a, 1 | 2 | 4 | 8 | 16) {
                    return Err(format!("--anisotropy must be 1, 2, 4, 8, or 16, got {a}"));
                }
                opts.render_config.anisotropy = a;
            }
            "--filter" => {
                i += 1;
                let v = args.get(i).ok_or("--filter requires native|bilinear|nearest")?;
                opts.render_config.texture_filter = match v.to_ascii_lowercase().as_str() {
                    "native" => TextureFilter::Native,
                    "bilinear" => TextureFilter::Bilinear,
                    "nearest" => TextureFilter::Nearest,
                    _ => return Err(format!("invalid --filter value: {v}")),
                };
            }
            "--deinterlace" => {
                i += 1;
                let v = args.get(i).ok_or("--deinterlace requires bob|blend|weave")?;
                opts.render_config.deinterlace = match v.to_ascii_lowercase().as_str() {
                    "bob" => DeinterlaceMode::Bob,
                    "blend" => DeinterlaceMode::Blend,
                    "weave" => DeinterlaceMode::Weave,
                    _ => return Err(format!("invalid --deinterlace value: {v}")),
                };
            }
            "--disc-speed" => {
                i += 1;
                let v = args.get(i).ok_or("--disc-speed requires console|fast")?;
                opts.disc_speed = match v.to_ascii_lowercase().as_str() {
                    "console" | "accurate" => DiscSpeed::Console,
                    "fast" => DiscSpeed::Fast,
                    _ => return Err(format!("invalid --disc-speed value: {v}")),
                };
            }
            "--cache-dir" => {
                i += 1;
                let v = args.get(i).ok_or("--cache-dir requires a directory path")?;
                opts.cache_dir = Some(PathBuf::from(v));
            }
            "--state" => {
                i += 1;
                let v = args.get(i).ok_or("--state requires a savestate file path")?;
                opts.state_path = Some(PathBuf::from(v));
            }
            "--profile" => opts.profile = true,
            "--check-jit" => opts.check_jit = true,
            "--dump-frame" => {
                i += 1;
                let v = args.get(i).ok_or("--dump-frame requires an output path")?;
                opts.dump_frame = Some(PathBuf::from(v));
            }
            "--trace" => opts.trace = true,
            "--osreport" => opts.osreport = true,
            "--state-roundtrip" => opts.state_roundtrip = true,
            "--auto-input" => opts.auto_input = true,
            "--memcard" => opts.memcard = true,
            "--diagnose" => opts.diagnose = true,
            "--json" => opts.json = true,
            other if other.starts_with('-') => {
                return Err(format!("unknown option: {other}"));
            }
            positional => {
                if opts.game_path.is_some() {
                    return Err(format!("unexpected extra positional argument: {positional}"));
                }
                opts.game_path = Some(PathBuf::from(positional));
            }
        }
        i += 1;
    }

    Ok(Some(opts))
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push(' '),
            c => out.push(c),
        }
    }
    out
}

fn count_non_black_pixels(rgba: &[u8]) -> usize {
    rgba.as_chunks::<4>().0.iter().filter(|px| px[0] > 4 || px[1] > 4 || px[2] > 4).count()
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct FrameTimeStats {
    min_ms: f64,
    p50_ms: f64,
    p95_ms: f64,
    p99_ms: f64,
    max_ms: f64,
    max_frame: u32,
    over_16_67ms: usize,
}

fn compute_frame_time_stats(samples: &[(u32, f64)]) -> FrameTimeStats {
    if samples.is_empty() {
        return FrameTimeStats::default();
    }
    let mut max_ms = f64::NEG_INFINITY;
    let mut max_frame = 0u32;
    let mut over_16_67ms = 0usize;
    let mut sorted: Vec<f64> = Vec::with_capacity(samples.len());
    for &(frame_idx, ms) in samples {
        sorted.push(ms);
        if ms > max_ms {
            max_ms = ms;
            max_frame = frame_idx;
        }
        if ms > 16.67 {
            over_16_67ms += 1;
        }
    }
    sorted.sort_by(f64::total_cmp);
    let pct = |num: usize, den: usize| -> f64 {
        let idx = ((sorted.len() * num).div_ceil(den)).saturating_sub(1).min(sorted.len() - 1);
        sorted[idx]
    };
    FrameTimeStats {
        min_ms: sorted[0],
        p50_ms: pct(50, 100),
        p95_ms: pct(95, 100),
        p99_ms: pct(99, 100),
        max_ms,
        max_frame,
        over_16_67ms,
    }
}

fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

fn run_info(path: &Path, json: bool) -> Result<(), String> {
    let id =
        identify_path(path).map_err(|e| format!("failed to identify {}: {e}", path.display()))?;
    if json {
        println!(
            "{{\"command\":\"info\",\"path\":\"{}\",\"format\":\"{:?}\",\"game_id\":\"{}\",\"title\":\"{}\",\"region\":\"{:?}\",\"disc\":{},\"revision\":{}}}",
            json_escape(&path.display().to_string()),
            id.format,
            json_escape(&id.id),
            json_escape(&id.title),
            id.region,
            id.disc_number,
            id.revision,
        );
    } else {
        println!("Path:     {}", path.display());
        println!("Format:   {:?}", id.format);
        println!("Game ID:  {} (disc {}, rev {})", id.id, id.disc_number, id.revision);
        println!("Title:    {}", id.title);
        println!("Region:   {:?}", id.region);
    }
    Ok(())
}

fn run_session(opts: &CliOptions) -> Result<(), String> {
    let mut machine = Machine::new(PowerOn::default(), VideoStandard::Ntsc, opts.dsp_mode);
    machine.set_cpu_mode(opts.cpu_mode);
    machine.set_disc_speed(opts.disc_speed);
    if opts.memcard {
        machine.insert_formatted_memcard(0);
    }
    machine
        .init_gpu(opts.gpu_mode, opts.render_config, opts.cache_dir.clone())
        .map_err(|e| format!("GPU initialization failed: {e}"))?;

    let mut ref_machine = if opts.check_jit {
        let mut r = Machine::new(PowerOn::default(), VideoStandard::Ntsc, opts.dsp_mode);
        r.set_cpu_mode(CpuMode::Interpreter);
        r.set_disc_speed(opts.disc_speed);
        r.init_gpu(GpuMode::Software, GxRenderConfig::default(), None)
            .map_err(|e| format!("reference GPU init failed: {e}"))?;
        Some(r)
    } else {
        None
    };

    let boot_start = Instant::now();
    let boot_summary = if let Some(path) = &opts.game_path {
        let summary = machine
            .load_path(path)
            .map_err(|e| format!("boot failed for {}: {e}", path.display()))?;
        if let Some(ref_m) = &mut ref_machine {
            let _ = ref_m
                .load_path(path)
                .map_err(|e| format!("reference boot failed for {}: {e}", path.display()))?;
        }
        Some(summary)
    } else {
        None
    };
    let boot_ms = boot_start.elapsed().as_secs_f64() * 1000.0;

    if let Some(state_path) = &opts.state_path {
        machine
            .load_state_file(state_path)
            .map_err(|e| format!("failed to load --state {}: {e}", state_path.display()))?;
        // Re-apply CLI runtime engine/render overrides after loading the savestate.
        machine.set_cpu_mode(opts.cpu_mode);
        machine.set_dsp_mode(opts.dsp_mode);
        machine.set_disc_speed(opts.disc_speed);
        machine.set_gx_config(opts.render_config);
        let _ = machine.refresh_framebuffer();
        if let Some(ref_m) = &mut ref_machine {
            ref_m
                .load_state_file(state_path)
                .map_err(|e| format!("reference --state load failed: {e}"))?;
            ref_m.set_dsp_mode(opts.dsp_mode);
            ref_m.set_disc_speed(opts.disc_speed);
        }
        if !opts.json {
            println!(
                "Loaded state: {} (frame_count={}, pc=0x{:08X})",
                state_path.display(),
                machine.frame_count,
                machine.cpu.pc
            );
        }
    }

    if opts.profile {
        machine.set_profiling(true);
    }

    let cpu_label = if machine.using_jit() { "JIT" } else { "Interpreter" };
    let gpu_label = machine.gx.renderer_name();

    if !opts.json {
        if let Some(id) = &machine.identity {
            println!("Loaded: {} [{}] ({:?}, {:?})", id.title, id.id, id.format, id.region);
        }
        println!(
            "Engine: cpu={} gpu={} dsp={:?} scale={}x fxaa={} aniso={}x disc={:?}",
            cpu_label,
            gpu_label,
            opts.dsp_mode,
            opts.render_config.render_scale,
            opts.render_config.fxaa,
            opts.render_config.anisotropy,
            opts.disc_speed
        );
        if let Some(summary) = &boot_summary {
            println!(
                "Booted: entry=0x{:08X}, video={:?}, apploader_reads={}, apploader_bytes={}, apploader_steps={}, boot_ms={:.1}",
                summary.entry_pc,
                summary.video_standard,
                summary.apploader_reads,
                summary.apploader_bytes,
                summary.apploader_steps,
                boot_ms
            );
        }
    }

    let mut pads =
        [PadInput::connected(), PadInput::default(), PadInput::default(), PadInput::default()];
    if opts.diagnose {
        machine.jit.set_fallback_profiling(true);
    }
    let roundtrip_frame =
        if opts.state_roundtrip && opts.frames > 0 { Some((opts.frames / 2).max(1)) } else { None };

    let run_start = Instant::now();
    let mut total_audio_samples = 0usize;
    let mut total_cycles = 0u64;
    let mut total_profile = FrameProfile::default();
    let mut frame_wall_ms: Vec<(u32, f64)> =
        if opts.profile { Vec::with_capacity(opts.frames as usize) } else { Vec::new() };
    let jit_before = machine.jit_stats();
    let wait_before = machine.cpu.wait_stats();
    let mut first_non_black_frame: Option<u32> = None;
    let mut max_non_black_pixels = 0usize;
    let mut state_bytes_len = 0usize;
    let mut state_roundtrip_ok = !opts.state_roundtrip;
    let mut check_jit_ok = true;
    let mut check_jit_diff: Option<String> = None;
    let mut last_width = 0u32;
    let mut last_height = 0u32;
    let mut last_sample_rate = machine.dsp.sample_rate();

    for frame_idx in 1..=opts.frames {
        if opts.auto_input {
            pads[0] = PadInput::connected();
            if let Some(first) = first_non_black_frame
                && let Some(time) = frame_idx.checked_sub(first + 240)
            {
                let (turn, at) = (time / 100, time % 100);
                if at < 10 {
                    if turn.is_multiple_of(2) {
                        pads[0].buttons |= gc_types::pad_buttons::START;
                    } else {
                        pads[0].buttons |= gc_types::pad_buttons::A;
                    }
                }
            }
        }
        let res = machine.step_frame(&pads);
        total_audio_samples += res.audio_samples;
        total_cycles += res.cycles;
        if opts.profile {
            let f_prof = machine.last_frame_profile();
            total_profile.add_assign(f_prof);
            frame_wall_ms.push((frame_idx, f_prof.total_ns as f64 / 1_000_000.0));
        }
        last_width = res.width;
        last_height = res.height;
        last_sample_rate = res.sample_rate;

        if let Some(ref_m) = &mut ref_machine {
            let _ = ref_m.step_frame(&pads);
            if check_jit_ok && let Err(diff) = machine.compare_against(ref_m) {
                check_jit_ok = false;
                check_jit_diff = Some(format!("frame {frame_idx}: {diff}"));
                if opts.trace || !opts.json {
                    eprintln!("[check-jit] DIVERGENCE at frame {frame_idx}: {diff}");
                }
            }
        }

        let (fb, w, h) = machine.framebuffer();
        let non_black = count_non_black_pixels(fb);
        if non_black > 0 && first_non_black_frame.is_none() {
            first_non_black_frame = Some(frame_idx);
        }
        max_non_black_pixels = max_non_black_pixels.max(non_black);

        if opts.trace {
            let wait = machine.cpu.wait_stats();
            let jstats = machine.jit_stats();
            let xfb_addr = machine.bus.vi.xfb_top;
            eprintln!(
                "[frame {frame_idx:04}] pc=0x{:08X} lr=0x{:08X} msr=0x{:08X} pi_mask=0x{:08X} xfb=0x{:08X} fb={}x{} non_black={} audio={} ({}Hz) cycles={} jit_blks={} smc={} ff_skips={}",
                machine.cpu.pc,
                machine.cpu.spr[gc_core::boot::LR_SPR_INDEX],
                machine.cpu.msr,
                machine.bus.pi.mask,
                xfb_addr,
                w,
                h,
                non_black,
                res.audio_samples,
                res.sample_rate,
                res.cycles,
                jstats.blocks_compiled,
                jstats.smc_hits,
                wait.skips + jstats.wait_skips,
            );
        }

        if roundtrip_frame == Some(frame_idx) {
            let snap = machine.save_state_bytes();
            state_bytes_len = snap.len();
            let pre_pc = machine.cpu.pc;
            let pre_cycles = machine.cpu.cycles;
            let pre_frame = machine.frame_count;
            machine
                .load_state_bytes(snap)
                .map_err(|e| format!("savestate round-trip failed at frame {frame_idx}: {e}"))?;
            if machine.cpu.pc != pre_pc
                || machine.cpu.cycles != pre_cycles
                || machine.frame_count != pre_frame
            {
                return Err(format!("savestate round-trip mismatch at frame {frame_idx}"));
            }
            state_roundtrip_ok = true;
            if opts.trace {
                eprintln!(
                    "[frame {frame_idx:04}] savestate round-trip OK ({state_bytes_len} bytes)"
                );
            }
        }
    }

    let elapsed_s = run_start.elapsed().as_secs_f64();
    let fps = if elapsed_s > 0.0 { f64::from(opts.frames) / elapsed_s } else { 0.0 };

    let (fb, w, h) = machine.framebuffer();
    let fb_hash = fnv1a64(fb);
    let final_non_black = count_non_black_pixels(fb);

    if let Some(dump_path) = &opts.dump_frame {
        if w > 0 && h > 0 {
            image::write_frame_image(dump_path, fb, w, h)
                .map_err(|e| format!("failed to write {}: {e}", dump_path.display()))?;
        } else if !opts.json {
            eprintln!(
                "warning: framebuffer is 0x0; skipping frame dump to {}",
                dump_path.display()
            );
        }
    }

    let frame_stats = compute_frame_time_stats(&frame_wall_ms);

    if opts.profile && opts.frames > 0 && !opts.json {
        let nf = f64::from(opts.frames);
        let to_ms = |ns: u64| (ns as f64) / 1_000_000.0 / nf;
        let total_ms = to_ms(total_profile.total_ns);
        let cpu_ms = to_ms(total_profile.cpu_ns);
        let gx_ms = to_ms(total_profile.gx_fifo_ns);
        let dsp_ms = to_ms(total_profile.dsp_ns);
        let di_ms = to_ms(total_profile.di_ns);
        let vi_ms = to_ms(total_profile.vi_bus_ns);
        let scan_ms = to_ms(total_profile.scanout_ns);
        let accounted_ms = cpu_ms + gx_ms + dsp_ms + di_ms + vi_ms + scan_ms;
        let other_ms = (total_ms - accounted_ms).max(0.0);

        let j_after = machine.jit_stats();
        let w_after = machine.cpu.wait_stats();
        let d_blocks = j_after.blocks_compiled.saturating_sub(jit_before.blocks_compiled);
        let d_entries = j_after.entries.saturating_sub(jit_before.entries);
        let d_smc = j_after.smc_hits.saturating_sub(jit_before.smc_hits);
        let d_interp = j_after.interp_steps.saturating_sub(jit_before.interp_steps);
        let d_wait = (w_after.skips + j_after.wait_skips)
            .saturating_sub(wait_before.skips + jit_before.wait_skips);
        let tex_cache_entries = machine.gx.as_vulkan().map_or(0, |vk| vk.tex_cache.len());

        // Step one additional probe frame through a lightweight GxEventSink to count exact
        // per-frame draws, vertices, EFB copies, texture ops, and unique TEV/BP configs.
        #[derive(Default)]
        struct GxProbeSink {
            draws: u64,
            verts: u64,
            efb_to_tex: u64,
            efb_to_xfb: u64,
            tlut_loads: u64,
            tmem_preloads: u64,
            tex_invalidates: u64,
            pe_tokens: u64,
            draw_dones: u64,
            unique_tev: HashSet<u64>,
        }
        impl GxEventSink for GxProbeSink {
            fn on_draw(
                &mut self,
                packet: DrawPacket<'_>,
                _cp: &CpState,
                _xf: &XfState,
                bp: &BpState,
                _pe: &mut PeState,
                _mem1: &[u8],
            ) {
                self.draws += 1;
                self.verts += packet.vertices.len() as u64;
                let mut h = 0xcbf2_9ce4_8422_2325u64;
                for &r in &[bp.regs[0x00], bp.regs[0x40], bp.regs[0x41], bp.regs[0xF3]] {
                    h ^= u64::from(r);
                    h = h.wrapping_mul(0x0000_0100_0000_01b3);
                }
                self.unique_tev.insert(h);
            }
            fn on_efb_copy(
                &mut self,
                req: &EfbCopyRequest,
                _bp: &BpState,
                _pe: &mut PeState,
                _mem1: &mut [u8],
            ) {
                if req.copy_to_xfb {
                    self.efb_to_xfb += 1;
                } else {
                    self.efb_to_tex += 1;
                }
            }
            fn on_tlut_load(&mut self, _bp: &BpState) {
                self.tlut_loads += 1;
            }
            fn on_tmem_preload(&mut self, _bp: &BpState) {
                self.tmem_preloads += 1;
            }
            fn on_tex_invalidate(&mut self, _bp: &BpState) {
                self.tex_invalidates += 1;
            }
            fn on_pe_token(&mut self, _token: u16, _raise_irq: bool) {
                self.pe_tokens += 1;
            }
            fn on_draw_done(&mut self) {
                self.draw_dones += 1;
            }
        }
        let mut probe = GxProbeSink::default();
        let _ = machine.step_frame_with_sink(&pads, &mut probe);

        println!(
            "Profile ({}f avg ms/frame): total={:.3} cpu_jit={:.3} ({:.1}%) gx_fifo={:.3} ({:.1}%) dsp={:.3} ({:.1}%) di={:.3} vi_bus={:.3} scanout={:.3} ({:.1}%) other={:.3}",
            opts.frames,
            total_ms,
            cpu_ms,
            if total_ms > 0.0 { cpu_ms * 100.0 / total_ms } else { 0.0 },
            gx_ms,
            if total_ms > 0.0 { gx_ms * 100.0 / total_ms } else { 0.0 },
            dsp_ms,
            if total_ms > 0.0 { dsp_ms * 100.0 / total_ms } else { 0.0 },
            di_ms,
            vi_ms,
            scan_ms,
            if total_ms > 0.0 { scan_ms * 100.0 / total_ms } else { 0.0 },
            other_ms,
        );
        println!(
            "Frame times ({}f ms): min={:.3} p50={:.3} p95={:.3} p99={:.3} max={:.3} (frame #{}) over_16.67ms={}",
            opts.frames,
            frame_stats.min_ms,
            frame_stats.p50_ms,
            frame_stats.p95_ms,
            frame_stats.p99_ms,
            frame_stats.max_ms,
            frame_stats.max_frame,
            frame_stats.over_16_67ms,
        );
        println!(
            "Counters (/frame): wgp_bursts={:.1} gx_drains={:.1} dsp_mmio={:.1} jit(new_blks={}, parts_ev={}, blks_ev={}, range_inv={}, entries/f={:.1}, smc={}, interp/f={:.1}, wait_skips/f={:.1}) vk_tex_cache={}",
            total_profile.wgp_bursts as f64 / nf,
            total_profile.gx_fifo_drains as f64 / nf,
            total_profile.dsp_mmio_ops as f64 / nf,
            d_blocks,
            j_after.parts_evicted.saturating_sub(jit_before.parts_evicted),
            j_after.blocks_evicted.saturating_sub(jit_before.blocks_evicted),
            j_after.range_invalidations.saturating_sub(jit_before.range_invalidations),
            d_entries as f64 / nf,
            d_smc,
            d_interp as f64 / nf,
            d_wait as f64 / nf,
            tex_cache_entries,
        );
        println!(
            "GX Probe (1f): draws={} verts={} efb_to_tex={} efb_to_xfb={} tlut={} tmem_preload={} tex_inv={} pe_tok={} draw_done={} unique_bp_states={}",
            probe.draws,
            probe.verts,
            probe.efb_to_tex,
            probe.efb_to_xfb,
            probe.tlut_loads,
            probe.tmem_preloads,
            probe.tex_invalidates,
            probe.pe_tokens,
            probe.draw_dones,
            probe.unique_tev.len(),
        );
    }

    let reports = machine.osreport_lines();
    if opts.osreport && !opts.json {
        if reports.is_empty() {
            println!("OSReport: (none)");
        } else {
            println!("OSReport ({} lines):", reports.len());
            for line in &reports {
                println!("  {line}");
            }
        }
    }

    if opts.diagnose && !opts.json {
        println!(
            "DIAG CPU: pc=0x{:08X} lr=0x{:08X} ctr=0x{:08X} cr=0x{:08X} msr=0x{:08X} srr0=0x{:08X} srr1=0x{:08X} dar=0x{:08X} dsisr=0x{:08X}",
            machine.cpu.pc,
            machine.cpu.spr[gc_core::boot::LR_SPR_INDEX],
            machine.cpu.spr[9],
            machine.cpu.cr,
            machine.cpu.msr,
            machine.cpu.spr[26],
            machine.cpu.spr[27],
            machine.cpu.spr[19],
            machine.cpu.spr[18],
        );
        println!(
            "DIAG PI: cause=0x{:08X} mask=0x{:08X} reset=0x{:08X} | VI: ctrl=0x{:04X} xfb=0x{:08X} | DSP: ctrl=0x{:04X} lle_pc=0x{:04X} lle_sr=0x{:04X} lle_cr=0x{:04X}",
            machine.bus.pi.cause,
            machine.bus.pi.mask,
            machine.bus.pi.reset_code,
            machine.bus.vi.control,
            machine.bus.vi.xfb_top,
            machine.dsp.dsp_control,
            machine.dsp.lle.pc,
            machine.dsp.lle.sr,
            machine.dsp.lle.control_reg,
        );
        let top = machine.jit.top_fallbacks(15);
        if !top.is_empty() {
            println!(
                "DIAG TOP JIT FALLBACKS (count, pc, word, op/sub, reason[0=irq,1=nocomp,2=interp,3=smc]):"
            );
            for (cnt, pc, word, kind) in top {
                println!(
                    "  {cnt:10}  0x{pc:08X}  0x{word:08X}  op={:2} sub={:4}  r={kind}",
                    word >> 26,
                    (word >> 1) & 0x3FF
                );
            }
        }
    }

    let jstats = machine.jit_stats();

    if opts.json {
        let game_id = machine.identity.as_ref().map_or_else(String::new, |id| id.id.clone());
        let title = machine.identity.as_ref().map_or_else(String::new, |id| id.title.clone());
        let entry_pc = boot_summary.as_ref().map_or(0, |s| s.entry_pc);
        let apploader_reads = boot_summary.as_ref().map_or(0, |s| s.apploader_reads);
        let apploader_bytes = boot_summary.as_ref().map_or(0, |s| s.apploader_bytes);
        let first_nb = first_non_black_frame.map_or_else(|| "null".to_owned(), |f| f.to_string());
        let frame_ms_json = if opts.profile && !frame_wall_ms.is_empty() {
            format!(
                ",\"frame_ms\":{{\"min\":{:.3},\"p50\":{:.3},\"p95\":{:.3},\"p99\":{:.3},\"max\":{:.3},\"max_frame\":{},\"over_16_67ms\":{}}}",
                frame_stats.min_ms,
                frame_stats.p50_ms,
                frame_stats.p95_ms,
                frame_stats.p99_ms,
                frame_stats.max_ms,
                frame_stats.max_frame,
                frame_stats.over_16_67ms,
            )
        } else {
            String::new()
        };
        println!(
            "{{\"command\":\"{:?}\",\"cpu\":\"{}\",\"gpu\":\"{}\",\"game_id\":\"{}\",\"title\":\"{}\",\"entry_pc\":\"0x{:08X}\",\"apploader_reads\":{},\"apploader_bytes\":{},\"frames\":{},\"elapsed_s\":{:.4},\"fps\":{:.2},\"total_cycles\":{},\"final_pc\":\"0x{:08X}\",\"fb_width\":{},\"fb_height\":{},\"final_non_black_pixels\":{},\"max_non_black_pixels\":{},\"first_non_black_frame\":{},\"fb_hash\":\"0x{:016X}\",\"audio_samples\":{},\"sample_rate\":{},\"jit_blocks\":{},\"jit_entries\":{},\"jit_links\":{},\"jit_smc\":{},\"jit_interp_steps\":{},\"osreport_lines\":{},\"state_roundtrip_ok\":{},\"state_bytes\":{},\"check_jit_ok\":{}{}}}",
            opts.command,
            cpu_label,
            json_escape(&gpu_label),
            json_escape(&game_id),
            json_escape(&title),
            entry_pc,
            apploader_reads,
            apploader_bytes,
            opts.frames,
            elapsed_s,
            fps,
            total_cycles,
            machine.cpu.pc,
            last_width,
            last_height,
            final_non_black,
            max_non_black_pixels,
            first_nb,
            fb_hash,
            total_audio_samples,
            last_sample_rate,
            jstats.blocks_compiled,
            jstats.entries,
            jstats.direct_links,
            jstats.smc_hits,
            jstats.interp_steps,
            reports.len(),
            state_roundtrip_ok,
            state_bytes_len,
            check_jit_ok,
            frame_ms_json,
        );
    } else {
        println!(
            "Summary: frames={} elapsed={:.2}s ({:.2} fps) final_pc=0x{:08X} fb={}x{} non_black={} (max={} first_non_black={:?}) fb_hash=0x{:016X} audio_samples={} ({}Hz) jit(blocks={}, links={}, smc={}, interp={}) osreports={} state_roundtrip={} check_jit={}",
            opts.frames,
            elapsed_s,
            fps,
            machine.cpu.pc,
            last_width,
            last_height,
            final_non_black,
            max_non_black_pixels,
            first_non_black_frame,
            fb_hash,
            total_audio_samples,
            last_sample_rate,
            jstats.blocks_compiled,
            jstats.direct_links,
            jstats.smc_hits,
            jstats.interp_steps,
            reports.len(),
            if opts.state_roundtrip {
                if state_roundtrip_ok { "PASS" } else { "FAIL" }
            } else {
                "skipped"
            },
            if opts.check_jit { if check_jit_ok { "PASS" } else { "FAIL" } } else { "skipped" },
        );
    }

    if let Some(diff) = check_jit_diff {
        return Err(format!("--check-jit failed: {diff}"));
    }
    if opts.command == Command::Verify && !state_roundtrip_ok {
        return Err("verify failed: savestate roundtrip did not complete".to_owned());
    }
    Ok(())
}

struct HwtestResult {
    name: String,
    path: PathBuf,
    passed: bool,
    frames: u32,
    elapsed_ms: f64,
    summary: String,
    check_jit_ok: bool,
    error: Option<String>,
    lines: Vec<String>,
}

fn hwtest_line_is_fail(line: &str, fail_pattern: Option<&str>) -> bool {
    if let Some(pat) = fail_pattern {
        return line.contains(pat);
    }
    line.contains("[SUMMARY] FAIL") || line.contains("[FAIL]")
}

fn hwtest_line_is_pass(line: &str, expect_pass: Option<&str>) -> bool {
    if let Some(pat) = expect_pass {
        return line.contains(pat);
    }
    line.contains("[SUMMARY] PASS") || line.contains("All tests passed")
}

fn hwtest_line_is_summary(line: &str) -> bool {
    line.contains("[SUMMARY]")
}

fn evaluate_hwtest_lines(
    lines: &[String],
    expect_pass: Option<&str>,
    fail_pattern: Option<&str>,
    check_jit_diff: Option<&str>,
) -> (bool, String, Option<String>) {
    let summary = lines
        .iter()
        .rev()
        .find(|l| hwtest_line_is_summary(l))
        .or_else(|| lines.last())
        .cloned()
        .unwrap_or_default();

    if let Some(diff) = check_jit_diff {
        return (false, summary, Some(format!("--check-jit failed: {diff}")));
    }
    if let Some(fail_line) = lines.iter().find(|l| hwtest_line_is_fail(l, fail_pattern)) {
        return (false, summary, Some(format!("matched failure line: {fail_line}")));
    }
    let has_pass = if let Some(pat) = expect_pass {
        lines.iter().any(|l| l.contains(pat))
    } else {
        lines.iter().any(|l| hwtest_line_is_pass(l, None))
            || lines.iter().any(|l| l.contains("PASS"))
    };
    if !has_pass {
        let reason = match expect_pass {
            Some(pat) => format!("expected pass pattern `{pat}` not seen in UART output"),
            None => "no PASS summary seen in UART output before max frames".to_owned(),
        };
        return (false, summary, Some(reason));
    }
    (true, summary, None)
}

fn collect_hwtest_targets(target: &Path) -> Result<Vec<PathBuf>, String> {
    if target.is_file() {
        return Ok(vec![target.to_path_buf()]);
    }
    if !target.is_dir() {
        return Err(format!("hwtest path does not exist: {}", target.display()));
    }
    let mut files = Vec::new();
    let entries = std::fs::read_dir(target)
        .map_err(|e| format!("failed to read directory {}: {e}", target.display()))?;
    for entry in entries {
        let entry = entry.map_err(|e| format!("directory entry error: {e}"))?;
        let path = entry.path();
        if path.is_file()
            && path
                .extension()
                .and_then(|ext| ext.to_str())
                .is_some_and(|ext| ext.eq_ignore_ascii_case("dol"))
        {
            files.push(path);
        }
    }
    files.sort();
    if files.is_empty() {
        return Err(format!("no .dol test binaries found in {}", target.display()));
    }
    Ok(files)
}

fn run_single_hwtest(
    path: &Path,
    opts: &CliOptions,
) -> Result<(HwtestResult, String, String), String> {
    let mut machine = Machine::new(PowerOn::default(), VideoStandard::Ntsc, opts.dsp_mode);
    machine.set_cpu_mode(opts.cpu_mode);
    machine.set_disc_speed(opts.disc_speed);
    if opts.memcard {
        machine.insert_formatted_memcard(0);
    }
    machine
        .init_gpu(opts.gpu_mode, opts.render_config, opts.cache_dir.clone())
        .map_err(|e| format!("GPU initialization failed: {e}"))?;

    let mut ref_machine = if opts.check_jit {
        let mut r = Machine::new(PowerOn::default(), VideoStandard::Ntsc, opts.dsp_mode);
        r.set_cpu_mode(CpuMode::Interpreter);
        r.set_disc_speed(opts.disc_speed);
        r.init_gpu(GpuMode::Software, GxRenderConfig::default(), None)
            .map_err(|e| format!("reference GPU init failed: {e}"))?;
        Some(r)
    } else {
        None
    };

    let cpu_label = if machine.using_jit() { "JIT" } else { "Interpreter" }.to_owned();
    let gpu_label = machine.gx.renderer_name();

    machine.load_path(path).map_err(|e| format!("boot failed for {}: {e}", path.display()))?;
    if let Some(ref_m) = &mut ref_machine {
        let _ = ref_m
            .load_path(path)
            .map_err(|e| format!("reference boot failed for {}: {e}", path.display()))?;
    }

    let pads =
        [PadInput::connected(), PadInput::default(), PadInput::default(), PadInput::default()];
    let max_frames = opts.frames.max(1);
    let expect_pass = opts.expect_pass.as_deref();
    let fail_pattern = opts.fail_pattern.as_deref();

    let start = Instant::now();
    let mut lines = Vec::new();
    let mut frames_run = 0u32;
    let mut check_jit_ok = true;
    let mut check_jit_diff: Option<String> = None;

    for frame_idx in 1..=max_frames {
        let _ = machine.step_frame(&pads);
        frames_run = frame_idx;
        let prev_len = lines.len();
        machine.drain_osreport_lines(&mut lines);

        if let Some(ref_m) = &mut ref_machine {
            let _ = ref_m.step_frame(&pads);
            if check_jit_ok && let Err(diff) = machine.compare_against(ref_m) {
                check_jit_ok = false;
                check_jit_diff = Some(format!("frame {frame_idx}: {diff}"));
                break;
            }
        }

        let new_lines = &lines[prev_len..];
        let saw_terminal = new_lines.iter().any(|l| {
            hwtest_line_is_summary(l)
                || hwtest_line_is_fail(l, fail_pattern)
                || hwtest_line_is_pass(l, expect_pass)
        });
        if saw_terminal {
            break;
        }
    }
    let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;

    let (passed, summary, error) =
        evaluate_hwtest_lines(&lines, expect_pass, fail_pattern, check_jit_diff.as_deref());
    let name = path
        .file_name()
        .and_then(|n| n.to_str())
        .map_or_else(|| path.display().to_string(), ToOwned::to_owned);

    Ok((
        HwtestResult {
            name,
            path: path.to_path_buf(),
            passed,
            frames: frames_run,
            elapsed_ms,
            summary,
            check_jit_ok,
            error,
            lines,
        },
        cpu_label,
        gpu_label,
    ))
}

fn run_hwtest(opts: &CliOptions) -> Result<(), String> {
    let target =
        opts.game_path.as_deref().ok_or_else(|| "hwtest command requires <path|dir>".to_owned())?;
    let targets = collect_hwtest_targets(target)?;

    let mut results = Vec::with_capacity(targets.len());
    let mut cpu_label = String::new();
    let mut gpu_label = String::new();

    for path in &targets {
        let (res, cpu, gpu) = run_single_hwtest(path, opts)?;
        cpu_label = cpu;
        gpu_label = gpu;
        results.push(res);
    }

    let passed_count = results.iter().filter(|r| r.passed).count();
    let total_count = results.len();
    let failed_count = total_count - passed_count;

    if opts.json {
        let mut items = String::new();
        for (idx, r) in results.iter().enumerate() {
            if idx > 0 {
                items.push(',');
            }
            let err_json = r
                .error
                .as_deref()
                .map_or_else(|| "null".to_owned(), |e| format!("\"{}\"", json_escape(e)));
            let lines_json: Vec<String> =
                r.lines.iter().map(|l| format!("\"{}\"", json_escape(l))).collect();
            items.push_str(&format!(
                "{{\"name\":\"{}\",\"path\":\"{}\",\"passed\":{},\"frames\":{},\"elapsed_ms\":{:.2},\"summary\":\"{}\",\"check_jit_ok\":{},\"error\":{},\"lines\":[{}]}}",
                json_escape(&r.name),
                json_escape(&r.path.display().to_string()),
                r.passed,
                r.frames,
                r.elapsed_ms,
                json_escape(&r.summary),
                r.check_jit_ok,
                err_json,
                lines_json.join(","),
            ));
        }
        println!(
            "{{\"command\":\"hwtest\",\"cpu\":\"{}\",\"gpu\":\"{}\",\"passed\":{},\"failed\":{},\"total\":{},\"results\":[{}]}}",
            json_escape(&cpu_label),
            json_escape(&gpu_label),
            passed_count,
            failed_count,
            total_count,
            items,
        );
    } else {
        println!(
            "HWTEST ({} binary(s), cpu={}, gpu={}, scale={}x, check_jit={}):",
            total_count, cpu_label, gpu_label, opts.render_config.render_scale, opts.check_jit
        );
        for r in &results {
            let status = if r.passed { "PASS" } else { "FAIL" };
            let detail = if r.summary.is_empty() {
                r.error.as_deref().unwrap_or("(no UART output)")
            } else {
                r.summary.as_str()
            };
            println!("  [{status}] {} ({}f, {:.1}ms) {detail}", r.name, r.frames, r.elapsed_ms);
            if let Some(err) = &r.error {
                println!("         error: {err}");
            }
            if opts.osreport || !r.passed {
                for line in &r.lines {
                    println!("         | {line}");
                }
            }
        }
        println!("HWTEST SUMMARY: {passed_count}/{total_count} passed");
    }

    if failed_count > 0 {
        return Err(format!("hwtest failed: {failed_count}/{total_count} test(s) failed"));
    }
    Ok(())
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    let opts = match parse_args(&args) {
        Ok(Some(o)) => o,
        Ok(None) => return ExitCode::SUCCESS,
        Err(msg) => {
            eprintln!("error: {msg}");
            print_usage();
            return ExitCode::FAILURE;
        }
    };

    let res = match opts.command {
        Command::Info => match &opts.game_path {
            Some(path) => run_info(path, opts.json),
            None => Err("info command requires <game_path>".to_owned()),
        },
        Command::Run | Command::Verify => run_session(&opts),
        Command::Hwtest => run_hwtest(&opts),
    };

    match res {
        Ok(()) => ExitCode::SUCCESS,
        Err(msg) => {
            eprintln!("error: {msg}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_cli_run_and_info_flags() {
        let args: Vec<String> = [
            "run",
            "/tmp/test.rvz",
            "--frames",
            "30",
            "--cpu",
            "jit",
            "--gpu",
            "vulkan",
            "--scale",
            "2",
            "--fxaa",
            "--anisotropy",
            "8",
            "--dsp",
            "hle",
            "--disc-speed",
            "fast",
            "--check-jit",
            "--osreport",
            "--state-roundtrip",
            "--json",
        ]
        .into_iter()
        .map(str::to_owned)
        .collect();
        let opts = parse_args(&args).expect("parse").expect("some");
        assert_eq!(opts.command, Command::Run);
        assert_eq!(opts.frames, 30);
        assert_eq!(opts.cpu_mode, CpuMode::Jit);
        assert_eq!(opts.gpu_mode, GpuMode::Vulkan);
        assert_eq!(opts.render_config.render_scale, 2);
        assert!(opts.render_config.fxaa);
        assert_eq!(opts.render_config.anisotropy, 8);
        assert_eq!(opts.dsp_mode, DspMode::Hle);
        assert_eq!(opts.disc_speed, DiscSpeed::Fast);
        assert!(opts.check_jit);
        assert!(opts.osreport);
        assert!(opts.state_roundtrip);
        assert!(opts.json);
    }

    #[test]
    fn png_and_ppm_encoders_emit_valid_headers() {
        let rgba = [255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 255, 255, 255, 255];
        let png = image::encode_rgba_png(&rgba, 2, 2);
        assert_eq!(&png[0..8], &[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]);
        assert_eq!(&png[12..16], b"IHDR");
        assert_eq!(&png[png.len() - 8..png.len() - 4], b"IEND");

        let ppm = image::encode_rgba_ppm(&rgba, 2, 2);
        assert!(ppm.starts_with(b"P6\n2 2\n255\n"));
        assert_eq!(ppm.len(), "P6\n2 2\n255\n".len() + 12);
    }

    #[test]
    fn parse_cli_hwtest_flags_and_evaluate_summary_lines() {
        let args: Vec<String> = [
            "hwtest",
            "tools/hwtests/build",
            "--max-frames",
            "5",
            "--cpu",
            "interp",
            "--gpu",
            "vulkan",
            "--expect-pass",
            "[SUMMARY] PASS",
            "--fail-pattern",
            "[FAIL]",
            "--check-jit",
            "--json",
        ]
        .into_iter()
        .map(str::to_owned)
        .collect();
        let opts = parse_args(&args).expect("parse").expect("some");
        assert_eq!(opts.command, Command::Hwtest);
        assert_eq!(opts.frames, 5);
        assert_eq!(opts.cpu_mode, CpuMode::Interpreter);
        assert_eq!(opts.gpu_mode, GpuMode::Vulkan);
        assert_eq!(opts.expect_pass.as_deref(), Some("[SUMMARY] PASS"));
        assert_eq!(opts.fail_pattern.as_deref(), Some("[FAIL]"));
        assert!(opts.check_jit);
        assert!(opts.json);

        let pass_lines = vec![
            "[hwtest] gx_tev_efb".to_owned(),
            "[PASS] pe_bounding_box (4 checks)".to_owned(),
            "[SUMMARY] PASS 4/4 (gx_tev_efb)".to_owned(),
        ];
        let (ok, summary, err) = evaluate_hwtest_lines(&pass_lines, None, None, None);
        assert!(ok);
        assert_eq!(summary, "[SUMMARY] PASS 4/4 (gx_tev_efb)");
        assert!(err.is_none());

        let fail_lines = vec![
            "[FAIL] fprf_arith (9/54 failed)".to_owned(),
            "[SUMMARY] FAIL 6/7 (cpu_fpu_fprf)".to_owned(),
        ];
        let (ok, _, err) = evaluate_hwtest_lines(&fail_lines, None, None, None);
        assert!(!ok);
        assert!(err.is_some());

        let (ok, _, err) =
            evaluate_hwtest_lines(&pass_lines, None, None, Some("frame 1: PC mismatch"));
        assert!(!ok);
        assert!(err.is_some_and(|e| e.contains("check-jit")));

        let stats = compute_frame_time_stats(&[
            (1, 24.5),
            (2, 10.0),
            (3, 11.0),
            (4, 12.0),
            (5, 18.2),
            (6, 9.5),
            (7, 11.5),
            (8, 12.5),
            (9, 13.0),
            (10, 14.0),
        ]);
        assert!((stats.min_ms - 9.5).abs() < 1e-6);
        assert!((stats.p50_ms - 12.0).abs() < 1e-6);
        assert!((stats.p95_ms - 24.5).abs() < 1e-6);
        assert!((stats.p99_ms - 24.5).abs() < 1e-6);
        assert!((stats.max_ms - 24.5).abs() < 1e-6);
        assert_eq!(stats.max_frame, 1);
        assert_eq!(stats.over_16_67ms, 2);
    }
}
