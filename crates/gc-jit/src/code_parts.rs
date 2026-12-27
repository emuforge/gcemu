//! Ring-partitioned executable code heap on [`forge_jit_memory::CodeMemory`].
//!
//! Divides the W^X / `MAP_JIT` code buffer into `N` equal power-of-two
//! partitions (default: 8 partitions of 2 MiB = 16 MiB). When the active
//! partition fills, only the oldest partition is reclaimed and returned as a
//! [`Dropped`] set so callers unlink jumps into that partition without
//! flushing the entire translation cache.

use std::io;
use std::ops::Range;

use forge_jit_memory::CodeMemory;

/// Maximum native bytes emitted for a single compiled Gekko basic block.
pub const MAX_BLOCK_BYTES: usize = 32 * 1024;

/// Default number of ring partitions in the code cache.
pub const DEFAULT_PART_COUNT: usize = 8;

/// Default size of each ring partition (4 MiB; 8 x 4 MiB = 32 MiB total).
pub const DEFAULT_PART_BYTES: usize = 4 * 1024 * 1024;

#[derive(Default)]
struct Part {
    /// `(block_key, code_ptr)` pairs residing in this partition.
    blocks: Vec<(u64, *const u8)>,
    /// Guest block keys targeted by direct-linked branches emitted in this partition.
    targets: Vec<u64>,
}

/// Metadata for a ring partition that has just been evicted to make room.
pub struct Dropped {
    /// Index of the evicted ring partition (`0..part_count`).
    #[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
    pub part_index: usize,
    /// Host executable address range reclaimed by this eviction.
    code_range: Range<usize>,
    /// Blocks that lived in the evicted partition.
    pub blocks: Vec<(u64, *const u8)>,
    /// Deduplicated direct-branch target keys referenced from the evicted partition.
    pub targets: Vec<u64>,
}

impl Dropped {
    /// Returns `true` if host address `ptr` lies inside the evicted partition.
    #[inline]
    #[must_use]
    pub fn contains(&self, ptr: *const u8) -> bool {
        self.code_range.contains(&(ptr as usize))
    }
}

/// Ring-partitioned executable code cache backed by [`CodeMemory`].
pub struct CodeParts {
    /// Underlying W^X / `MAP_JIT` executable code region.
    pub memory: CodeMemory,
    /// Bytes reserved at the beginning of partition 0 for permanent trampolines.
    kept: usize,
    /// Size of each ring partition in bytes (power of two).
    part_len: usize,
    /// Per-partition block ownership metadata.
    parts: Vec<Part>,
    /// Active partition currently accepting new blocks.
    now: usize,
    /// Current byte offset from the start of `memory`.
    at: usize,
    /// `true` once allocation has wrapped around past the last partition.
    around: bool,
}

impl CodeParts {
    /// Allocates `count` ring partitions of `part_len` bytes each.
    ///
    /// # Errors
    /// Returns an OS error if [`CodeMemory::new`] fails or is unsupported.
    ///
    /// # Panics
    /// Panics if `count < 2`, `part_len <= MAX_BLOCK_BYTES`, or `part_len` is not a power of two.
    pub fn new(count: usize, part_len: usize) -> io::Result<Self> {
        assert!(count >= 2, "CodeParts requires at least 2 partitions");
        assert!(
            part_len > MAX_BLOCK_BYTES && part_len.is_power_of_two(),
            "part_len must be a power of two > MAX_BLOCK_BYTES"
        );
        let memory = CodeMemory::new(count * part_len)?;
        let parts = std::iter::repeat_with(Part::default).take(count).collect();
        Ok(Self { memory, kept: 0, part_len, parts, now: 0, at: 0, around: false })
    }

    /// Freezes everything pushed so far as permanent trampolines and starts
    /// ring-partitioned block allocation right after them.
    pub fn begin(&mut self) {
        for part in &mut self.parts {
            part.blocks.clear();
            part.targets.clear();
        }
        self.memory.align(16);
        self.now = 0;
        self.kept = self.memory.used();
        self.at = self.kept;
        self.around = false;
    }

    /// Resets all ring partitions while keeping permanent trampolines intact.
    pub fn clear_blocks(&mut self) {
        for part in &mut self.parts {
            part.blocks.clear();
            part.targets.clear();
        }
        self.now = 0;
        self.at = self.kept;
        self.around = false;
    }

    /// Base host executable address of the underlying `CodeMemory`.
    #[inline]
    #[must_use]
    pub fn base(&self) -> *const u8 {
        self.memory.next().wrapping_sub(self.memory.used())
    }

    /// Ensures the active partition has at least [`MAX_BLOCK_BYTES`] remaining.
    ///
    /// Advances to the next ring partition when needed, returning `Some(Dropped)`
    /// when wrapping around evicts an existing partition.
    pub fn make_room(&mut self) -> Option<Dropped> {
        let part_end = (self.now + 1) * self.part_len;
        if self.at + MAX_BLOCK_BYTES <= part_end {
            return None;
        }
        self.now += 1;
        if self.now == self.parts.len() {
            self.now = 0;
            self.around = true;
        }
        self.at = if self.now == 0 { self.kept } else { self.now * self.part_len };
        if !self.around {
            return None;
        }

        let Part { blocks, mut targets } = std::mem::take(&mut self.parts[self.now]);
        targets.sort_unstable();
        targets.dedup();
        let start = self.base() as usize;
        let code_range = (start + self.at)..(start + (self.now + 1) * self.part_len);
        Some(Dropped { part_index: self.now, code_range, blocks, targets })
    }

    /// Copies a compiled block into the active ring partition at 16-byte alignment.
    pub fn push(&mut self, code: &[u8]) -> Option<*const u8> {
        let aligned = self.at.next_multiple_of(16);
        let end = aligned.checked_add(code.len())?;
        if end > (self.now + 1) * self.part_len {
            return None;
        }
        let target = self.base().wrapping_add(aligned);
        let used = self.memory.used();
        if end <= used {
            // Reusing previously committed code memory after wrap-around or `clear_blocks`.
            // SAFETY: No compiled code runs while emitting blocks, and every reference to
            // prior blocks in this region was unlinked by `make_room()` or `clear_blocks()`.
            let ok = unsafe { self.memory.patch(target, code) };
            debug_assert!(ok);
        } else if aligned < used {
            // Spans the previous high-water mark `used`: patch the prefix and push the tail.
            let prefix = used - aligned;
            // SAFETY: No compiled code runs while emitting blocks, and `[aligned..used)` is
            // reclaimed space after `clear_blocks()`.
            let ok = unsafe { self.memory.patch(target, &code[..prefix]) };
            debug_assert!(ok);
            let pushed = self.memory.push(&code[prefix..])?;
            debug_assert_eq!(pushed, self.base().wrapping_add(used));
        } else {
            // Strictly at or beyond `used`: advance `memory.used()` to `aligned`, then push.
            let gap = aligned - used;
            if gap > 0 {
                const ZEROS: [u8; 256] = [0u8; 256];
                let mut rem = gap;
                while rem > 0 {
                    let chunk = rem.min(ZEROS.len());
                    let _ = self.memory.push(&ZEROS[..chunk])?;
                    rem -= chunk;
                }
            }
            let pushed = self.memory.push(code)?;
            debug_assert_eq!(pushed, target);
        }
        self.at = end;
        Some(target)
    }

    /// Patches bytes inside an already-pushed block (for branch linking/unlinking).
    ///
    /// # Safety
    /// No thread may be executing the patched bytes, and `bytes` must form valid
    /// host machine code at `at`.
    pub unsafe fn patch(&mut self, at: *const u8, bytes: &[u8]) -> bool {
        // SAFETY: Upheld by caller contract.
        unsafe { self.memory.patch(at, bytes) }
    }

    /// Records a block and its outgoing direct-branch targets in the active partition.
    pub fn note(&mut self, key: u64, code: *const u8, targets: impl Iterator<Item = u64>) {
        let part = &mut self.parts[self.now];
        part.blocks.push((key, code));
        part.targets.extend(targets);
    }

    /// Returns the index of the currently active ring partition (`0..part_count`).
    #[inline]
    #[must_use]
    #[allow(dead_code)]
    pub const fn active_part(&self) -> usize {
        self.now
    }

    /// Returns the host address range `[start, end)` owned by ring partition `idx`.
    #[inline]
    #[must_use]
    #[allow(dead_code)]
    pub fn part_range(&self, idx: usize) -> Range<usize> {
        let base = self.base() as usize;
        let lo = if idx == 0 { self.kept } else { idx * self.part_len };
        let hi = (idx + 1) * self.part_len;
        (base + lo)..(base + hi)
    }

    /// Returns the number of configured ring partitions.
    #[inline]
    #[must_use]
    #[allow(dead_code)]
    pub fn part_count(&self) -> usize {
        self.parts.len()
    }
}
