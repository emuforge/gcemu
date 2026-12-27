//! Headless Nintendo GameCube developer runner and verification CLI (`gcemu-dev`).
#![forbid(unsafe_code)]

mod image;

use std::env;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use gc_core::{Machine, identify_path};
use gc_types::{
    CpuMode, DeinterlaceMode, DiscSpeed, DspMode, GpuMode, GxRenderConfig, PadInput, PowerOn,
    TextureFilter, VideoStandard,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Command {
    Info,
    Run,
    Verify,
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
    check_jit: bool,
    dump_frame: Option<PathBuf>,
    trace: bool,
    osreport: bool,
    state_roundtrip: bool,
    json: bool,
}

impl Default for CliOptions {
    fn default() -> Self {
        Self {
            command: Command::Run,
            game_path: None,
            frames: 10,
            cpu_mode: CpuMode::Automatic,
            dsp_mode: DspMode::Lle,
            gpu_mode: GpuMode::Automatic,
            disc_speed: DiscSpeed::Console,
            render_config: GxRenderConfig::default(),
            cache_dir: None,
            check_jit: false,
            dump_frame: None,
            trace: false,
            osreport: false,
            state_roundtrip: false,
            json: false,
        }
    }
}

fn print_usage() {
    eprintln!(
        "Usage: gcemu-dev [info|run|verify] <game_path> [options]\n\
         \n\
         Options:\n\
         \x20 --frames N                       Number of frames to step (default: 10)\n\
         \x20 --cpu auto|jit|interpreter       CPU backend (default: auto)\n\
         \x20 --dsp lle|hle                    DSP backend (default: lle)\n\
         \x20 --gpu auto|vulkan|software       GX backend (default: auto)\n\
         \x20 --scale 1..8                     Internal EFB resolution scale (default: 1)\n\
         \x20 --fxaa                           Enable FXAA anti-aliasing\n\
         \x20 --anisotropy 1|2|4|8|16          Anisotropic filtering level (default: 1)\n\
         \x20 --filter native|bilinear|nearest Texture filter override (default: native)\n\
         \x20 --deinterlace bob|blend|weave    Interlaced deinterlacing mode (default: bob)\n\
         \x20 --disc-speed console|fast        Optical drive timing (default: console)\n\
         \x20 --cache-dir <dir>                Vulkan vk-pipeline-cache.bin directory\n\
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
            "--frames" => {
                i += 1;
                let v = args.get(i).ok_or("--frames requires a number")?;
                opts.frames = v.parse().map_err(|_| format!("invalid --frames value: {v}"))?;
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
            "--check-jit" => opts.check_jit = true,
            "--dump-frame" => {
                i += 1;
                let v = args.get(i).ok_or("--dump-frame requires an output path")?;
                opts.dump_frame = Some(PathBuf::from(v));
            }
            "--trace" => opts.trace = true,
            "--osreport" => opts.osreport = true,
            "--state-roundtrip" => opts.state_roundtrip = true,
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

    let pads =
        [PadInput::connected(), PadInput::default(), PadInput::default(), PadInput::default()];
    let roundtrip_frame =
        if opts.state_roundtrip && opts.frames > 0 { Some((opts.frames / 2).max(1)) } else { None };

    let run_start = Instant::now();
    let mut total_audio_samples = 0usize;
    let mut total_cycles = 0u64;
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
        let res = machine.step_frame(&pads);
        total_audio_samples += res.audio_samples;
        total_cycles += res.cycles;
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

    let jstats = machine.jit_stats();

    if opts.json {
        let game_id = machine.identity.as_ref().map_or_else(String::new, |id| id.id.clone());
        let title = machine.identity.as_ref().map_or_else(String::new, |id| id.title.clone());
        let entry_pc = boot_summary.as_ref().map_or(0, |s| s.entry_pc);
        let apploader_reads = boot_summary.as_ref().map_or(0, |s| s.apploader_reads);
        let apploader_bytes = boot_summary.as_ref().map_or(0, |s| s.apploader_bytes);
        let first_nb = first_non_black_frame.map_or_else(|| "null".to_owned(), |f| f.to_string());
        println!(
            "{{\"command\":\"{:?}\",\"cpu\":\"{}\",\"gpu\":\"{}\",\"game_id\":\"{}\",\"title\":\"{}\",\"entry_pc\":\"0x{:08X}\",\"apploader_reads\":{},\"apploader_bytes\":{},\"frames\":{},\"elapsed_s\":{:.4},\"fps\":{:.2},\"total_cycles\":{},\"final_pc\":\"0x{:08X}\",\"fb_width\":{},\"fb_height\":{},\"final_non_black_pixels\":{},\"max_non_black_pixels\":{},\"first_non_black_frame\":{},\"fb_hash\":\"0x{:016X}\",\"audio_samples\":{},\"sample_rate\":{},\"jit_blocks\":{},\"jit_entries\":{},\"jit_links\":{},\"jit_smc\":{},\"jit_interp_steps\":{},\"osreport_lines\":{},\"state_roundtrip_ok\":{},\"state_bytes\":{},\"check_jit_ok\":{}}}",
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
}
