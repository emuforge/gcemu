//! Two-level Self-Modifying Code (SMC) tracking bitmap for 24 MiB MEM1.
//!
//! - **Level 1 (`code_pages`):** 1 byte per 4 KiB MEM1 page (6,144 entries + 1
//!   sentinel) checked inline by compiled stores in a single byte load + test.
//! - **Level 2 (`word_bitmap`):** 1 bit per 32-bit instruction word in MEM1
//!   (`98,304` x `u64` = 768 KiB) so stores to data residing on the same 4 KiB
//!   page as code distinguish true code-word overwrites from harmless data writes,
//!   and `icbi` / DMA invalidations stay exact.

use gc_types::map::MEM1_SIZE;

/// 4 KiB hardware page size for SMC tracking.
pub const PAGE_SIZE: usize = 4096;
/// Shift to convert a MEM1 physical address to a 4 KiB page index.
pub const PAGE_SHIFT: u32 = 12;
/// Total number of 4 KiB pages in 24 MiB MEM1 (`6,144`).
pub const MEM1_PAGES: usize = MEM1_SIZE / PAGE_SIZE;
/// Number of `u64` words in the Level-2 per-word bitmap (`6,144 * 16 = 98,304`).
const WORD_BITMAP_LEN: usize = (MEM1_SIZE / 4) / 64;

/// Two-level SMC bitmap covering 24 MiB GameCube MEM1.
pub struct SmcBitmap {
    /// Level 1: non-zero if any compiled block covers this 4 KiB physical page.
    pub code_pages: Box<[u8; MEM1_PAGES + 1]>,
    /// Level 2: 1 bit per 32-bit physical instruction word (`phys >> 2`).
    pub word_bitmap: Box<[u64; WORD_BITMAP_LEN]>,
    /// Compiled block keys indexed by 4 KiB physical page for fast eviction.
    page_blocks: Vec<Vec<u64>>,
}

impl Default for SmcBitmap {
    fn default() -> Self {
        Self::new()
    }
}

impl SmcBitmap {
    /// Allocates an empty two-level SMC bitmap for 24 MiB MEM1.
    #[must_use]
    pub fn new() -> Self {
        Self {
            code_pages: Box::new([0u8; MEM1_PAGES + 1]),
            word_bitmap: vec![0u64; WORD_BITMAP_LEN].into_boxed_slice().try_into().expect("size"),
            page_blocks: (0..MEM1_PAGES).map(|_| Vec::new()).collect(),
        }
    }

    /// Clears all tracked pages and word bits (called on full cache clear).
    pub fn clear(&mut self) {
        self.code_pages.fill(0);
        self.word_bitmap.fill(0);
        for bucket in &mut self.page_blocks {
            bucket.clear();
        }
    }

    /// Marks the physical instruction range `[phys_start, phys_start + insn_count * 4)`
    /// as containing compiled code belonging to `block_key`.
    pub fn mark_block(&mut self, phys_start: u32, insn_count: u32, block_key: u64) {
        if insn_count == 0 {
            return;
        }
        let start = phys_start as usize;
        let end = start.saturating_add((insn_count as usize) * 4).min(MEM1_SIZE);
        if start >= MEM1_SIZE {
            return;
        }

        let first_page = start >> PAGE_SHIFT;
        let last_page = (end - 1) >> PAGE_SHIFT;
        for page in first_page..=last_page {
            self.code_pages[page] = 1;
            let bucket = &mut self.page_blocks[page];
            if !bucket.contains(&block_key) {
                bucket.push(block_key);
            }
        }

        let mut addr = start;
        while addr < end {
            let word_idx = addr >> 2;
            self.word_bitmap[word_idx >> 6] |= 1u64 << (word_idx & 63);
            addr += 4;
        }
    }

    /// Returns `true` if any compiled code word overlaps `[phys, phys + len)`.
    #[inline]
    #[must_use]
    pub fn range_has_code(&self, phys: u32, len: u32) -> bool {
        if len == 0 {
            return false;
        }
        let start = phys as usize;
        if start >= MEM1_SIZE {
            return false;
        }
        let end = start.saturating_add(len as usize).min(MEM1_SIZE);
        let first_page = start >> PAGE_SHIFT;
        let last_page = (end - 1) >> PAGE_SHIFT;
        let mut any_page = false;
        for page in first_page..=last_page {
            if self.code_pages[page] != 0 {
                any_page = true;
                break;
            }
        }
        if !any_page {
            return false;
        }

        let first_word = start >> 2;
        let last_word = (end - 1) >> 2;
        for word in first_word..=last_word {
            if (self.word_bitmap[word >> 6] & (1u64 << (word & 63))) != 0 {
                return true;
            }
        }
        false
    }

    /// Collects and clears all block keys covering the 4 KiB page(s) touched by
    /// `[phys, phys + len)`, resetting their L1/L2 bitmap bits.
    pub fn invalidate_range(&mut self, phys: u32, len: u32, out_keys: &mut Vec<u64>) {
        if len == 0 {
            return;
        }
        let start = phys as usize;
        if start >= MEM1_SIZE {
            return;
        }
        let end = start.saturating_add(len as usize).min(MEM1_SIZE);
        let first_page = start >> PAGE_SHIFT;
        let last_page = (end - 1) >> PAGE_SHIFT;

        for page in first_page..=last_page {
            if self.code_pages[page] == 0 {
                continue;
            }
            self.code_pages[page] = 0;
            let base_word = page * 16; // 1024 words / 64 bits = 16 u64s per 4 KiB page
            for w in &mut self.word_bitmap[base_word..base_word + 16] {
                *w = 0;
            }
            out_keys.append(&mut self.page_blocks[page]);
        }
    }
}
