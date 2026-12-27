//! Native `x86_64` and `AArch64` (+ NEON) dynamic recompiler for the Nintendo
//! GameCube IBM Gekko (PowerPC 750CXe) CPU on `forge-jit-memory`.
//!
//! This is one of the named crates in `gcemu` permitted to contain `unsafe`
//! code (entering executable buffers in `forge_jit_memory::CodeMemory` and
//! patching direct branch links). Every `unsafe` block carries a `// SAFETY:`
//! comment (`#[deny(unsafe_op_in_unsafe_fn)]`).
#![deny(unsafe_op_in_unsafe_fn)]

#[cfg(any(target_arch = "aarch64", test))]
pub(crate) mod a64;
#[cfg(any(target_arch = "aarch64", test))]
pub(crate) mod backend_a64;
#[cfg(any(target_arch = "x86_64", test))]
pub(crate) mod backend_x64;
pub(crate) mod code_parts;
pub(crate) mod context;
pub(crate) mod smc;
#[cfg(any(target_arch = "x86_64", test))]
pub(crate) mod x64;

use std::collections::HashMap;
use std::fmt;

use gc_cpu::Gekko;
use gc_cpu::mmu::{AccessKind, Translation};
use gc_cpu::regs::{Fpr, fpscr_bits, hid2_bits, hid4_bits, msr_bits, spr};
use gc_types::map::MEM1_SIZE;
use gc_types::{Bus, Cycle};

use crate::code_parts::{CodeParts, DEFAULT_PART_BYTES, DEFAULT_PART_COUNT, Dropped};
use crate::context::{DISPATCH_LEN, DISPATCH_MASK, DispatchEntry, JitContext, exit_reason};
use crate::smc::SmcBitmap;

#[cfg(target_arch = "aarch64")]
use crate::a64::Asm64;
#[cfg(target_arch = "aarch64")]
use crate::backend_a64::{MAX_BLOCK_INSNS_A64, compile_block_a64, emit_a64_trampolines};
#[cfg(target_arch = "x86_64")]
use crate::backend_x64::{CompileConfig, MAX_BLOCK_INSNS, compile_block_x64, emit_x64_trampolines};
#[cfg(target_arch = "x86_64")]
use crate::x64::Asm;

/// Diagnostic counters for [`GekkoJit`] execution, linking, SMC, and evictions.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct JitStats {
    /// Total basic blocks compiled into native host code.
    pub blocks_compiled: u64,
    /// Total native block entries from Rust.
    pub entries: u64,
    /// Total direct static branch patches linked (`jmp rel32` / `b rel26`).
    pub direct_links: u64,
    /// Total ring partitions evicted to reclaim code space.
    pub parts_evicted: u64,
    /// Total compiled blocks dropped by partition eviction.
    pub blocks_evicted: u64,
    /// Total self-modifying code traps detected by compiled stores.
    pub smc_hits: u64,
    /// Total explicit range invalidations (`icbi` / DMA).
    pub range_invalidations: u64,
    /// Total interpreter fallback steps executed.
    pub interp_steps: u64,
    /// Total `b .` O(1) wait-loop fast-forwards executed natively.
    pub wait_skips: u64,
}

/// Architectural state mismatch reported by [`GekkoJit::run_checked`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct JitDiff {
    /// Guest PC where the divergence was detected.
    pub pc: u32,
    /// Human-readable description of the mismatched register or memory word.
    pub detail: String,
}

impl fmt::Display for JitDiff {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "JIT mismatch at PC {:#010x}: {}", self.pc, self.detail)
    }
}

impl std::error::Error for JitDiff {}

/// Permanent native ABI trampolines emitted at the start of partition 0.
#[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), any(unix, windows)))]
#[derive(Clone, Copy, Debug)]
struct Trampolines {
    enter: *const u8,
    exit: *const u8,
    dispatch: *const u8,
    uncompiled: *const u8,
}

/// Outgoing direct-branch patch site inside a compiled block.
#[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), any(unix, windows)))]
#[derive(Clone, Copy, Debug)]
struct OutgoingPatch {
    patch_addr: *const u8,
    fallback_addr: *const u8,
    target_key: u64,
}

/// Incoming direct-branch site targeting a specific guest block key.
#[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), any(unix, windows)))]
#[derive(Clone, Copy, Debug)]
struct IncomingLink {
    src_key: u64,
    patch_addr: *const u8,
    fallback_addr: *const u8,
}

/// Metadata for one compiled block resident in the ring-partitioned code cache.
#[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), any(unix, windows)))]
#[derive(Clone, Debug)]
struct BlockMeta {
    pc: u32,
    mode: u32,
    code: *const u8,
    #[allow(dead_code)]
    insn_count: u32,
    #[allow(dead_code)]
    cycles: u32,
    outgoing: Vec<OutgoingPatch>,
}

/// Architecture-independent compiled block payload handed to the shared cache installer.
#[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), any(unix, windows)))]
struct NativeBlock {
    code: Vec<u8>,
    insn_count: u32,
    cycles: u32,
    /// `(patch_offset, fallback_offset, target_pc)` relative to the block start.
    patches: Vec<(usize, usize, u32)>,
    is_self_spin: bool,
}

/// CPU execution mode flags governing native code generation for a basic block.
#[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), any(unix, windows)))]
#[derive(Clone, Copy)]
#[allow(dead_code)]
struct ModeFlags {
    fast_mem1_mode: u32,
    mem1_len: u32,
    supervisor: bool,
    big_endian: bool,
    fp_enabled: bool,
    fp_arith_fast: bool,
    ps_enabled: bool,
    psq_enabled: bool,
}

/// Native `x86_64` / `AArch64` Gekko dynamic recompiler.
pub struct GekkoJit {
    #[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), any(unix, windows)))]
    code: Option<CodeParts>,
    #[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), any(unix, windows)))]
    trampolines: Option<Trampolines>,
    #[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), any(unix, windows)))]
    dispatch: Vec<DispatchEntry>,
    #[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), any(unix, windows)))]
    blocks: HashMap<u64, BlockMeta>,
    #[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), any(unix, windows)))]
    incoming: HashMap<u64, Vec<IncomingLink>>,
    #[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), any(unix, windows)))]
    smc: SmcBitmap,
    #[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), any(unix, windows)))]
    ctx: Box<JitContext>,
    #[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), any(unix, windows)))]
    scratch_keys: Vec<u64>,
    #[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), any(unix, windows)))]
    scratch_insts: Vec<u32>,
    #[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), any(unix, windows)))]
    dbat_cache_key: ([u32; 17], u32),
    #[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), any(unix, windows)))]
    dbat_cache_ok: bool,
    #[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), any(unix, windows)))]
    dbat_wgp_ok: bool,
    #[cfg(target_arch = "x86_64")]
    has_fma: bool,
    stats: JitStats,
}

// SAFETY: `GekkoJit` owns its `CodeParts`, `JitContext`, and dispatch table exclusively;
// raw pointers stored inside `BlockMeta`/`DispatchEntry` point strictly into `self.code`.
unsafe impl Send for GekkoJit {}

impl fmt::Debug for GekkoJit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GekkoJit")
            .field("supported", &Self::is_supported())
            .field("compiled_blocks", &self.compiled_blocks())
            .field("stats", &self.stats)
            .finish()
    }
}

impl Default for GekkoJit {
    fn default() -> Self {
        Self::new()
    }
}

impl GekkoJit {
    /// Creates a new Gekko JIT with the default 8 x 2 MiB (16 MiB) ring-partitioned code cache.
    ///
    /// If the host OS denies executable JIT memory, the instance stays valid and
    /// transparently falls back to `gc-cpu`'s interpreter.
    #[must_use]
    pub fn new() -> Self {
        Self::with_partitions(DEFAULT_PART_COUNT, DEFAULT_PART_BYTES)
    }

    /// Creates a new Gekko JIT with custom ring partition count and size (power of two > 32 KiB).
    #[must_use]
    pub fn with_partitions(part_count: usize, part_bytes: usize) -> Self {
        #[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), any(unix, windows)))]
        {
            #[cfg(target_arch = "x86_64")]
            let max_insns = MAX_BLOCK_INSNS;
            #[cfg(target_arch = "aarch64")]
            let max_insns = MAX_BLOCK_INSNS_A64;

            let mut jit = Self {
                code: None,
                trampolines: None,
                dispatch: Vec::new(),
                blocks: HashMap::new(),
                incoming: HashMap::new(),
                smc: SmcBitmap::new(),
                ctx: Box::new(JitContext::default()),
                scratch_keys: Vec::new(),
                scratch_insts: Vec::with_capacity(max_insns),
                dbat_cache_key: ([0; 17], 0),
                dbat_cache_ok: false,
                dbat_wgp_ok: false,
                #[cfg(target_arch = "x86_64")]
                has_fma: std::is_x86_feature_detected!("fma"),
                stats: JitStats::default(),
            };
            if let Ok(mut parts) = CodeParts::new(part_count, part_bytes) {
                #[cfg(target_arch = "x86_64")]
                let (bytes, exit_off, dispatch_off, uncomp_off) = emit_x64_trampolines();
                #[cfg(target_arch = "aarch64")]
                let (bytes, exit_off, dispatch_off, uncomp_off) = emit_a64_trampolines();

                if let Some(base) = parts.memory.push(&bytes) {
                    parts.begin();
                    let tramp = Trampolines {
                        enter: base,
                        exit: base.wrapping_add(exit_off),
                        dispatch: base.wrapping_add(dispatch_off),
                        uncompiled: base.wrapping_add(uncomp_off),
                    };
                    jit.dispatch = vec![DispatchEntry::empty(tramp.uncompiled); DISPATCH_LEN];
                    jit.ctx.exit_trampoline = tramp.exit;
                    jit.ctx.dispatch_stub = tramp.dispatch;
                    jit.ctx.dispatch_ptr = jit.dispatch.as_ptr();
                    jit.ctx.code_pages_ptr = jit.smc.code_pages.as_ptr();
                    jit.ctx.word_bitmap_ptr = jit.smc.word_bitmap.as_ptr();
                    jit.trampolines = Some(tramp);
                    jit.code = Some(parts);
                }
            }
            jit
        }

        #[cfg(not(all(any(target_arch = "x86_64", target_arch = "aarch64"), any(unix, windows))))]
        {
            let _ = (part_count, part_bytes);
            Self { stats: JitStats::default() }
        }
    }

    /// Returns whether this host target supports the native Gekko JIT.
    #[must_use]
    pub const fn is_supported() -> bool {
        cfg!(all(any(target_arch = "x86_64", target_arch = "aarch64"), any(unix, windows)))
    }

    /// Returns whether executable code memory is active on this instance.
    #[must_use]
    pub const fn is_active(&self) -> bool {
        #[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), any(unix, windows)))]
        {
            self.code.is_some() && self.trampolines.is_some()
        }
        #[cfg(not(all(any(target_arch = "x86_64", target_arch = "aarch64"), any(unix, windows))))]
        {
            false
        }
    }

    /// Returns the number of compiled basic blocks currently cached.
    #[must_use]
    pub fn compiled_blocks(&self) -> usize {
        #[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), any(unix, windows)))]
        {
            self.blocks.len()
        }
        #[cfg(not(all(any(target_arch = "x86_64", target_arch = "aarch64"), any(unix, windows))))]
        {
            0
        }
    }

    /// Returns runtime diagnostic statistics.
    #[must_use]
    pub const fn stats(&self) -> JitStats {
        self.stats
    }

    /// Invalidates all cached compiled blocks, dispatch entries, and SMC bitmaps.
    pub fn clear(&mut self) {
        #[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), any(unix, windows)))]
        {
            self.blocks.clear();
            self.incoming.clear();
            self.smc.clear();
            if let Some(tramp) = self.trampolines {
                self.dispatch.fill(DispatchEntry::empty(tramp.uncompiled));
            }
            if let Some(code) = &mut self.code {
                code.clear_blocks();
            }
        }
    }

    /// Invalidates any compiled blocks overlapping physical MEM1 range `[phys, phys + len)`
    /// (called on DMA writes, Apploader/DOL loads, `icbi`, or SMC hits).
    pub fn invalidate_range(&mut self, phys: u32, len: u32) {
        #[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), any(unix, windows)))]
        {
            if !self.smc.range_has_code(phys, len) {
                return;
            }
            self.stats.range_invalidations += 1;
            self.scratch_keys.clear();
            let mut keys = core::mem::take(&mut self.scratch_keys);
            self.smc.invalidate_range(phys, len, &mut keys);
            for key in keys.drain(..) {
                self.evict_block_key(key, None);
            }
            self.scratch_keys = keys;
        }
        #[cfg(not(all(any(target_arch = "x86_64", target_arch = "aarch64"), any(unix, windows))))]
        {
            let _ = (phys, len);
        }
    }

    /// Executes guest code until `cpu.cycles >= deadline`.
    pub fn run_until<B: Bus>(&mut self, cpu: &mut Gekko, bus: &mut B, deadline: Cycle) {
        let _ = self.run_slice(cpu, bus, deadline);
    }

    /// Executes guest code until `cpu.cycles >= deadline`, returning elapsed Gekko cycles.
    pub fn run_slice<B: Bus>(&mut self, cpu: &mut Gekko, bus: &mut B, deadline: Cycle) -> Cycle {
        #[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), any(unix, windows)))]
        {
            if self.code.is_none() || self.trampolines.is_none() {
                return cpu.run_slice(bus, deadline);
            }
            self.run_slice_native(cpu, bus, deadline)
        }
        #[cfg(not(all(any(target_arch = "x86_64", target_arch = "aarch64"), any(unix, windows))))]
        {
            cpu.run_slice(bus, deadline)
        }
    }

    /// Differential equivalence checker: runs `cpu` under the native JIT alongside a
    /// cloned `gc-cpu` interpreter on a cloned `bus`, verifying bit-exact equivalence
    /// of GPRs, FPRs, CR, XER, FPSCR, LR, CTR, PC, cycles, and MEM1.
    ///
    /// # Errors
    /// Returns [`JitDiff`] describing the first detected architectural divergence.
    pub fn run_checked<B: Bus + Clone>(
        &mut self,
        cpu: &mut Gekko,
        bus: &mut B,
        deadline: Cycle,
    ) -> Result<Cycle, JitDiff> {
        let mut ref_cpu = cpu.clone();
        let mut ref_bus = bus.clone();

        let jit_cycles = self.run_slice(cpu, bus, deadline);
        let target = ref_cpu.cycles + jit_cycles;
        ref_cpu.run_slice(&mut ref_bus, target);

        compare_cpu_state(cpu, &ref_cpu, bus, &ref_bus)?;
        Ok(jit_cycles)
    }
}

/// Compares architectural CPU state and MEM1 between JIT and reference interpreter.
pub fn compare_cpu_state<B: Bus>(
    jit_cpu: &Gekko,
    ref_cpu: &Gekko,
    jit_bus: &B,
    ref_bus: &B,
) -> Result<(), JitDiff> {
    if jit_cpu.pc != ref_cpu.pc {
        return Err(JitDiff {
            pc: jit_cpu.pc,
            detail: format!("PC jit={:#010x} ref={:#010x}", jit_cpu.pc, ref_cpu.pc),
        });
    }
    if jit_cpu.cycles != ref_cpu.cycles {
        return Err(JitDiff {
            pc: jit_cpu.pc,
            detail: format!("cycles jit={} ref={}", jit_cpu.cycles, ref_cpu.cycles),
        });
    }
    for i in 0..32 {
        if jit_cpu.gpr[i] != ref_cpu.gpr[i] {
            return Err(JitDiff {
                pc: jit_cpu.pc,
                detail: format!("r{i} jit={:#010x} ref={:#010x}", jit_cpu.gpr[i], ref_cpu.gpr[i]),
            });
        }
    }
    for i in 0..32 {
        let jf: Fpr = jit_cpu.fpr[i];
        let rf: Fpr = ref_cpu.fpr[i];
        if jf != rf {
            return Err(JitDiff {
                pc: jit_cpu.pc,
                detail: format!(
                    "f{i} jit=({:#018x},{:#018x}) ref=({:#018x},{:#018x})",
                    jf.ps0, jf.ps1, rf.ps0, rf.ps1
                ),
            });
        }
    }
    if jit_cpu.cr != ref_cpu.cr {
        return Err(JitDiff {
            pc: jit_cpu.pc,
            detail: format!("CR jit={:#010x} ref={:#010x}", jit_cpu.cr, ref_cpu.cr),
        });
    }
    if jit_cpu.xer != ref_cpu.xer {
        return Err(JitDiff {
            pc: jit_cpu.pc,
            detail: format!("XER jit={:#010x} ref={:#010x}", jit_cpu.xer, ref_cpu.xer),
        });
    }
    if jit_cpu.fpscr != ref_cpu.fpscr {
        return Err(JitDiff {
            pc: jit_cpu.pc,
            detail: format!("FPSCR jit={:#010x} ref={:#010x}", jit_cpu.fpscr, ref_cpu.fpscr),
        });
    }
    if jit_cpu.spr[spr::LR] != ref_cpu.spr[spr::LR] {
        return Err(JitDiff {
            pc: jit_cpu.pc,
            detail: format!(
                "LR jit={:#010x} ref={:#010x}",
                jit_cpu.spr[spr::LR],
                ref_cpu.spr[spr::LR]
            ),
        });
    }
    if jit_cpu.spr[spr::CTR] != ref_cpu.spr[spr::CTR] {
        return Err(JitDiff {
            pc: jit_cpu.pc,
            detail: format!(
                "CTR jit={:#010x} ref={:#010x}",
                jit_cpu.spr[spr::CTR],
                ref_cpu.spr[spr::CTR]
            ),
        });
    }
    if jit_bus.mem1() != ref_bus.mem1() {
        let first_diff =
            jit_bus.mem1().iter().zip(ref_bus.mem1().iter()).position(|(a, b)| a != b).unwrap_or(0);
        return Err(JitDiff {
            pc: jit_cpu.pc,
            detail: format!(
                "MEM1 differs at {first_diff:#010x} (jit={:#04x} ref={:#04x})",
                jit_bus.mem1()[first_diff],
                ref_bus.mem1()[first_diff]
            ),
        });
    }
    Ok(())
}

#[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), any(unix, windows)))]
impl GekkoJit {
    #[inline]
    fn block_key(mode: u32, pc: u32) -> u64 {
        (u64::from(mode) << 32) | u64::from(pc)
    }

    /// Checks whether active Data BATs (`DBAT0..3`, plus `DBAT4..7` when `HID4.SBE == 1`)
    /// map the full physical MEM1 range `[0, mem1_len)` read/write at both
    /// `0x8000_0000` (cached) and `0xC000_0000` (uncached).
    ///
    /// Supports arbitrary multi-BAT splits such as retail GameCube OS's 16 MiB + 8 MiB
    /// mapping (`DBAT0` + `DBAT2` and `DBAT1` + `DBAT3`).
    fn dbat_maps_standard_mem1(&mut self, spr_regs: &[u32; 1024], mem1_len: u32) -> bool {
        let sbe = spr_regs[spr::HID4] & hid4_bits::SBE;
        let mut key = [0u32; 17];
        key[0..8].copy_from_slice(&spr_regs[spr::DBAT0U..spr::DBAT0U + 8]);
        if sbe != 0 {
            key[8..16].copy_from_slice(&spr_regs[spr::DBAT4U..spr::DBAT4U + 8]);
        }
        key[16] = sbe;
        if self.dbat_cache_key == (key, mem1_len) {
            return self.dbat_cache_ok;
        }

        let chunks = ((mem1_len as usize) + 0x1_FFFF) >> 17;
        let mut wgp_ok = false;
        let ok = if chunks == 0 || chunks > 192 {
            false
        } else {
            let mut cached = [0u8; 192];
            let mut uncached = [0u8; 192];
            let count = if sbe != 0 { 8 } else { 4 };
            for i in 0..count {
                let batu = key[i * 2];
                let batl = key[i * 2 + 1];
                let vp = (batu & 1) != 0;
                let vs = ((batu >> 1) & 1) != 0;
                if !vp && !vs {
                    continue;
                }
                let bl = (batu >> 2) & 0x7FF;
                let bepi = (batu >> 17) & 0x7FFF;
                let brpn = (batl >> 17) & 0x7FFF;
                let pp = batl & 3;
                let rw_sup = vs && pp == 2;
                // Check whether 0xCC00_0000 (slot 0x6600) maps R/W to physical 0x0C00_0000 (0x0600).
                if (0x6600u32 & !bl) == bepi {
                    let phys = brpn | (0x6600u32 & bl);
                    wgp_ok = rw_sup && phys == 0x0600;
                }
                for slot in 0..chunks {
                    let s = slot as u32;
                    let vc = 0x4000 + s;
                    if (vc & !bl) == bepi {
                        let phys = brpn | (vc & bl);
                        cached[slot] = u8::from(rw_sup && phys == s);
                    }
                    let vu = 0x6000 + s;
                    if (vu & !bl) == bepi {
                        let phys = brpn | (vu & bl);
                        uncached[slot] = u8::from(rw_sup && phys == s);
                    }
                }
            }
            cached[..chunks].iter().all(|&v| v == 1) && uncached[..chunks].iter().all(|&v| v == 1)
        };

        self.dbat_cache_key = (key, mem1_len);
        self.dbat_cache_ok = ok;
        self.dbat_wgp_ok = wgp_ok;
        ok
    }

    fn compute_mode<B: Bus>(&mut self, cpu: &Gekko, bus: &B) -> (u32, ModeFlags) {
        let mem1_len = bus.mem1().len().min(MEM1_SIZE) as u32;
        let supervisor = (cpu.msr & msr_bits::PR) == 0;
        let big_endian = (cpu.msr & msr_bits::LE) == 0;
        let fast_mem1_mode = if mem1_len < 4096 {
            0
        } else if (cpu.msr & msr_bits::DR) == 0 {
            1
        } else if supervisor && self.dbat_maps_standard_mem1(&cpu.spr, mem1_len) {
            2
        } else {
            0
        };
        let fp_enabled = (cpu.msr & msr_bits::FP) != 0;
        let fp_arith_fast = fp_enabled
            && (cpu.msr & (msr_bits::FE0 | msr_bits::FE1)) == 0
            && (cpu.fpscr & fpscr_bits::RN_MASK) == 0;
        let hid2 = cpu.spr[spr::HID2];
        let ps_enabled = fp_enabled && (hid2 & hid2_bits::PSE) != 0;
        let psq_enabled = ps_enabled && (hid2 & hid2_bits::LSQE) != 0;
        let mode = fast_mem1_mode
            | (u32::from(supervisor) << 2)
            | (u32::from(big_endian) << 3)
            | (u32::from(fp_enabled) << 4)
            | (u32::from(fp_arith_fast) << 5)
            | (u32::from(ps_enabled) << 6)
            | (u32::from(psq_enabled) << 7);
        (
            mode,
            ModeFlags {
                fast_mem1_mode,
                mem1_len,
                supervisor,
                big_endian,
                fp_enabled,
                fp_arith_fast,
                ps_enabled,
                psq_enabled,
            },
        )
    }

    fn compile_native(
        &self,
        start_pc: u32,
        insts: &[u32],
        flags: ModeFlags,
    ) -> Option<NativeBlock> {
        #[cfg(target_arch = "x86_64")]
        {
            let cfg = CompileConfig {
                fast_mem1_mode: flags.fast_mem1_mode,
                mem1_len: flags.mem1_len,
                supervisor: flags.supervisor,
                big_endian: flags.big_endian,
                fp_enabled: flags.fp_enabled,
                fp_arith_fast: flags.fp_arith_fast,
                ps_enabled: flags.ps_enabled,
                psq_enabled: flags.psq_enabled,
                has_fma: self.has_fma,
            };
            let c = compile_block_x64(start_pc, insts, cfg)?;
            let mut patches = Vec::with_capacity(c.branch_patches.len());
            for p in &c.branch_patches {
                let rel_bytes = &c.code[p.offset + 1..p.offset + 5];
                let rel =
                    i32::from_le_bytes([rel_bytes[0], rel_bytes[1], rel_bytes[2], rel_bytes[3]]);
                let fallback_off = ((p.offset + 5) as isize + rel as isize) as usize;
                patches.push((p.offset, fallback_off, p.target_pc));
            }
            Some(NativeBlock {
                code: c.code,
                insn_count: c.insn_count,
                cycles: c.cycles,
                patches,
                is_self_spin: c.is_self_spin,
            })
        }

        #[cfg(target_arch = "aarch64")]
        {
            let c = compile_block_a64(
                start_pc,
                insts,
                flags.supervisor,
                flags.fp_enabled,
                flags.ps_enabled,
            )?;
            Some(NativeBlock {
                code: c.code,
                insn_count: c.insn_count,
                cycles: c.cycles,
                patches: c.branch_patches,
                is_self_spin: c.is_self_spin,
            })
        }
    }

    fn run_slice_native<B: Bus>(&mut self, cpu: &mut Gekko, bus: &mut B, deadline: Cycle) -> Cycle {
        let start_cycles = cpu.cycles;
        let tramp = self.trampolines.expect("checked active");

        // Hoist invariant host buffer pointers out of the hot execution loop.
        self.ctx.gpr_ptr = cpu.gpr.as_mut_ptr();
        self.ctx.fpr_ptr = cpu.fpr.as_mut_ptr();
        self.ctx.spr_ptr = cpu.spr.as_mut_ptr();
        let mem1 = bus.mem1_mut();
        self.ctx.mem1_ptr = mem1.as_mut_ptr();
        let mem1_len_clamped = mem1.len().min(MEM1_SIZE) as u32;
        self.ctx.mem1_len = mem1_len_clamped;

        while cpu.cycles < deadline {
            let limit = deadline.min(cpu.next_event());
            let ext_irq = bus.external_irq_pending();
            let irq_ready = (cpu.msr & msr_bits::EE) != 0 && ext_irq;

            if cpu.exceptions != 0 || irq_ready || cpu.cycles >= limit {
                let _ = cpu.step(bus);
                self.stats.interp_steps += 1;
                continue;
            }

            let (mode, flags) = self.compute_mode(cpu, bus);

            // O(1) direct-mapped dispatch lookup avoids SipHash HashMap::get on 99.9% of entries!
            let slot = ((cpu.pc >> 2) & DISPATCH_MASK) as usize;
            let disp_entry = self.dispatch[slot];
            let block_ptr = if disp_entry.pc == cpu.pc && disp_entry.mode == mode {
                disp_entry.code
            } else {
                let key = Self::block_key(mode, cpu.pc);
                if let Some(meta) = self.blocks.get(&key) {
                    meta.code
                } else {
                    match self.compile_and_install(cpu, bus, mode, flags) {
                        Some((ptr, _)) => ptr,
                        None => {
                            let _ = cpu.step(bus);
                            self.stats.interp_steps += 1;
                            continue;
                        }
                    }
                }
            };

            // Configure inline Write Gather Pipe 32-byte staging if HID2.WPE == 1 and WPAR == 0x0C00_8000.
            let wpe = (cpu.spr[spr::HID2] & hid2_bits::WPE) != 0;
            let wpar_std = (cpu.spr[spr::WPAR] & 0xFFFF_F000) == 0x0C00_8000;
            let wgp_fast_ea = if wpe && wpar_std {
                if flags.fast_mem1_mode == 1 {
                    0x0C00_8000
                } else if flags.fast_mem1_mode == 2 && self.dbat_wgp_ok {
                    0xCC00_8000
                } else {
                    1
                }
            } else {
                1
            };

            // Sync only dynamic scalar fields into pinned JitContext before native entry.
            self.ctx.fast_mem1_mode = flags.fast_mem1_mode;
            self.ctx.cr = cpu.cr;
            self.ctx.xer = cpu.xer;
            self.ctx.fpscr = cpu.fpscr;
            self.ctx.msr = cpu.msr;
            self.ctx.irq_pending = u32::from(ext_irq || cpu.exceptions != 0);
            self.ctx.wait_skips = 0;
            self.ctx.mode = mode;
            self.ctx.pc = cpu.pc;
            self.ctx.exit_reason = exit_reason::LIMIT;
            self.ctx.smc_phys = 0;
            self.ctx.cycles = cpu.cycles;
            self.ctx.limit = limit;
            self.ctx.wgp_fast_ea = wgp_fast_ea;
            self.ctx.wgp_len = 0;
            self.ctx.wgp_limit = 32u32.saturating_sub(cpu.wgp_buffered_bytes() as u32).max(1);

            self.stats.entries += 1;

            // SAFETY: `tramp.enter` is our permanent native ABI prologue in `self.code`,
            // `block_ptr` is a valid compiled block inside `self.code`, and all raw pointers
            // inside `self.ctx` borrow `cpu`, `bus`, `self.dispatch`, and `self.smc` exclusively
            // for the synchronous duration of this call.
            unsafe {
                let entry: unsafe extern "C" fn(*mut JitContext, *const u8) =
                    core::mem::transmute(tramp.enter);
                entry(&raw mut *self.ctx, block_ptr);
            }

            // Copy updated state back to `Gekko`.
            cpu.cr = self.ctx.cr;
            cpu.xer = self.ctx.xer;
            cpu.fpscr = self.ctx.fpscr;
            cpu.msr = self.ctx.msr;
            cpu.pc = self.ctx.pc;
            cpu.npc = self.ctx.pc;
            cpu.cycles = self.ctx.cycles;
            self.stats.wait_skips += u64::from(self.ctx.wait_skips);

            // Drain any inline Write Gather Pipe bytes staged in `self.ctx.wgp_buf`
            // directly into `Gekko::wgp_write` so CPU WGP state stays 100% bit-exact.
            if self.ctx.wgp_len > 0 {
                let len = (self.ctx.wgp_len as usize).min(self.ctx.wgp_buf.len());
                let mut tmp = [0u8; 64];
                tmp[..len].copy_from_slice(&self.ctx.wgp_buf[..len]);
                self.ctx.wgp_len = 0;
                cpu.wgp_write(bus, &tmp[..len]);
            }

            match self.ctx.exit_reason {
                exit_reason::LIMIT | exit_reason::UNCOMPILED | exit_reason::WGP_FLUSH => {}
                exit_reason::INTERP_STEP => {
                    if cpu.cycles < deadline {
                        let _ = cpu.step(bus);
                        self.stats.interp_steps += 1;
                    }
                }
                exit_reason::SMC => {
                    self.stats.smc_hits += 1;
                    let smc_phys = self.ctx.smc_phys;
                    self.invalidate_range(smc_phys, 4);
                    if cpu.cycles < deadline {
                        let _ = cpu.step(bus);
                        self.stats.interp_steps += 1;
                    }
                }
                _ => {}
            }
        }

        cpu.cycles.saturating_sub(start_cycles)
    }

    fn compile_and_install<B: Bus>(
        &mut self,
        cpu: &mut Gekko,
        bus: &mut B,
        mode: u32,
        flags: ModeFlags,
    ) -> Option<(*const u8, bool)> {
        let start_pc = cpu.pc;
        let start_phys = match cpu.translate(bus, start_pc, AccessKind::Execute) {
            Translation::Mapped { phys, .. } if (phys as usize) + 4 <= bus.mem1().len() => phys,
            _ => return None,
        };

        #[cfg(target_arch = "x86_64")]
        let max_insns = MAX_BLOCK_INSNS;
        #[cfg(target_arch = "aarch64")]
        let max_insns = MAX_BLOCK_INSNS_A64;

        // Fetch up to max_insns contiguous words within the same 4 KiB page.
        self.scratch_insts.clear();
        let start_page = start_pc & !0xFFF;
        for i in 0..max_insns {
            let ea = start_pc.wrapping_add((i as u32) * 4);
            if (ea & !0xFFF) != start_page {
                break;
            }
            let phys = start_phys.wrapping_add((i as u32) * 4) as usize;
            let mem1 = bus.mem1();
            if phys + 4 > mem1.len() {
                break;
            }
            let word =
                u32::from_be_bytes([mem1[phys], mem1[phys + 1], mem1[phys + 2], mem1[phys + 3]]);
            self.scratch_insts.push(word);
        }

        let compiled = self.compile_native(start_pc, &self.scratch_insts, flags)?;

        // Ensure room in the ring-partitioned code cache, evicting & unlinking oldest partition if needed.
        if let Some(dropped) = self.code.as_mut()?.make_room() {
            self.handle_dropped_partition(dropped);
        }

        let code_ptr = self.code.as_mut()?.push(&compiled.code)?;
        let key = Self::block_key(mode, start_pc);

        let mut outgoing = Vec::with_capacity(compiled.patches.len());
        let mut target_keys = Vec::with_capacity(compiled.patches.len());
        for &(patch_off, fallback_off, target_pc) in &compiled.patches {
            let patch_addr = code_ptr.wrapping_add(patch_off);
            let fallback_addr = code_ptr.wrapping_add(fallback_off);
            let target_key = Self::block_key(mode, target_pc);
            outgoing.push(OutgoingPatch { patch_addr, fallback_addr, target_key });
            target_keys.push(target_key);
        }

        self.code.as_mut()?.note(key, code_ptr, target_keys.iter().copied());
        self.smc.mark_block(start_phys, compiled.insn_count, key);

        // Install into direct-mapped dispatch table.
        let slot = ((start_pc >> 2) & DISPATCH_MASK) as usize;
        self.dispatch[slot] = DispatchEntry { pc: start_pc, mode, code: code_ptr };

        // Link outgoing jumps to already-compiled targets.
        for out in &outgoing {
            self.incoming.entry(out.target_key).or_default().push(IncomingLink {
                src_key: key,
                patch_addr: out.patch_addr,
                fallback_addr: out.fallback_addr,
            });
            if let Some(target_meta) = self.blocks.get(&out.target_key) {
                self.patch_direct_branch(out.patch_addr, target_meta.code, true);
            }
        }

        // Link any existing blocks that were waiting for this target key.
        if let Some(waiters) = self.incoming.get(&key).cloned() {
            for link in waiters {
                if self.blocks.contains_key(&link.src_key) {
                    self.patch_direct_branch(link.patch_addr, code_ptr, true);
                }
            }
        }

        let is_spin = compiled.is_self_spin;
        self.blocks.insert(
            key,
            BlockMeta {
                pc: start_pc,
                mode,
                code: code_ptr,
                insn_count: compiled.insn_count,
                cycles: compiled.cycles,
                outgoing,
            },
        );
        self.stats.blocks_compiled += 1;
        Some((code_ptr, is_spin))
    }

    fn patch_direct_branch(&mut self, at: *const u8, target: *const u8, count_link: bool) {
        let Some(code) = &mut self.code else {
            return;
        };
        #[cfg(target_arch = "x86_64")]
        let patched = if let Some(bytes) = Asm::encode_jmp_rel32(at as usize, target as usize) {
            // SAFETY: No compiled code runs during compilation/linking/unlinking, and `at` is
            // a 5-byte `jmp rel32` slot inside an active block in `self.code`.
            unsafe { code.patch(at, &bytes) }
        } else {
            false
        };
        #[cfg(target_arch = "aarch64")]
        let patched = if let Some(word) = Asm64::encode_b_rel26(at as usize, target as usize) {
            let bytes = word.to_le_bytes();
            // SAFETY: No compiled code runs during compilation/linking/unlinking, and `at` is
            // a 4-byte `b rel26` slot inside an active block in `self.code`.
            unsafe { code.patch(at, &bytes) }
        } else {
            false
        };
        if patched && count_link {
            self.stats.direct_links += 1;
        }
    }

    fn handle_dropped_partition(&mut self, dropped: Dropped) {
        self.stats.parts_evicted += 1;
        for &(key, code_ptr) in &dropped.blocks {
            if self.blocks.get(&key).is_some_and(|m| m.code == code_ptr) {
                self.evict_block_key(key, Some(&dropped));
                self.stats.blocks_evicted += 1;
            }
        }
        // Prune stale incoming links whose source lived in the dropped partition.
        for target_key in &dropped.targets {
            if let Some(links) = self.incoming.get_mut(target_key) {
                links.retain(|l| !dropped.contains(l.patch_addr));
            }
        }
    }

    fn evict_block_key(&mut self, key: u64, dropped: Option<&Dropped>) {
        let Some(meta) = self.blocks.remove(&key) else {
            return;
        };
        let slot = ((meta.pc >> 2) & DISPATCH_MASK) as usize;
        if self.dispatch[slot].pc == meta.pc
            && self.dispatch[slot].mode == meta.mode
            && self.dispatch[slot].code == meta.code
            && let Some(tramp) = self.trampolines
        {
            self.dispatch[slot] = DispatchEntry::empty(tramp.uncompiled);
        }

        // Unlink every live block that had a direct jump into this evicted block.
        if let Some(links) = self.incoming.remove(&key) {
            for link in links {
                if dropped.is_some_and(|d| d.contains(link.patch_addr)) {
                    continue;
                }
                if self.blocks.contains_key(&link.src_key) {
                    self.patch_direct_branch(link.patch_addr, link.fallback_addr, false);
                }
            }
        }

        // Remove our outgoing link records from target incoming lists.
        for out in meta.outgoing {
            if let Some(links) = self.incoming.get_mut(&out.target_key) {
                links.retain(|l| l.src_key != key);
            }
        }
    }
}

#[cfg(test)]
mod tests;
