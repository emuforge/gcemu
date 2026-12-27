//! Zero-allocation single-clock 486 MHz event scheduler.
//!
//! Tracks earliest upcoming hardware events across fixed peripheral slots using
//! [`Deadline`] and [`Timed`] lazy catch-up. No heap allocations occur during
//! scheduling, cancellation, or event dispatch.

use forge_state::{StateIo, Stateful};
use gc_types::{Cycle, Deadline, NEVER, Timed};

/// Fixed event slot identifiers owned by the GameCube bus scheduler.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(usize)]
pub enum EventKind {
    /// Video Interface half-line advance and display interrupt check.
    ViHalfLine = 0,
    /// Serial Interface Joybus transfer completion.
    SiTransfer = 1,
    /// Slot A Memory Card delayed command completion.
    ExiMemcardACmd = 2,
    /// Slot A Memory Card delayed DMA transfer completion.
    ExiMemcardADma = 3,
    /// Slot B Memory Card delayed command completion.
    ExiMemcardBCmd = 4,
    /// Slot B Memory Card delayed DMA transfer completion.
    ExiMemcardBDma = 5,
    /// Audio Interface streaming sample-counter interrupt.
    AiStream = 6,
    /// External attached subsystem event (DI, DSP, or future devices).
    External = 7,
}

impl EventKind {
    /// Total number of fixed scheduler slots.
    pub const COUNT: usize = 8;

    /// All scheduler slots in deterministic dispatch priority order.
    pub const ALL: [Self; Self::COUNT] = [
        Self::ViHalfLine,
        Self::SiTransfer,
        Self::ExiMemcardACmd,
        Self::ExiMemcardADma,
        Self::ExiMemcardBCmd,
        Self::ExiMemcardBDma,
        Self::AiStream,
        Self::External,
    ];
}

/// Fixed-slot, zero-allocation single-clock event scheduler on the 486 MHz
/// Gekko time base.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EventScheduler {
    /// Current scheduler time in Gekko cycles.
    now: Cycle,
    /// Scheduled firing cycle per [`EventKind`] (`NEVER` when inactive).
    slots: [Cycle; EventKind::COUNT],
    /// Cached earliest event across `slots`.
    deadline: Deadline,
}

impl Default for EventScheduler {
    fn default() -> Self {
        Self::new()
    }
}

impl EventScheduler {
    /// Creates an empty scheduler at cycle `0`.
    #[must_use]
    pub const fn new() -> Self {
        Self { now: 0, slots: [NEVER; EventKind::COUNT], deadline: Deadline::new(NEVER) }
    }

    /// Resets scheduler time to `0` and cancels all pending events.
    pub fn reset(&mut self) {
        self.now = 0;
        self.slots = [NEVER; EventKind::COUNT];
        self.deadline.clear();
    }

    /// Returns the scheduler's current Gekko cycle timestamp.
    #[inline]
    #[must_use]
    pub const fn now(&self) -> Cycle {
        self.now
    }

    /// Returns the cached earliest [`Deadline`] across all slots.
    #[inline]
    #[must_use]
    pub const fn deadline(&self) -> Deadline {
        self.deadline
    }

    /// Returns the scheduled cycle for `kind`, or [`NEVER`] if unscheduled.
    #[inline]
    #[must_use]
    pub const fn scheduled_at(&self, kind: EventKind) -> Cycle {
        self.slots[kind as usize]
    }

    /// Schedules `kind` to fire at absolute Gekko cycle `at` (replacing any
    /// previous schedule for the same slot).
    #[inline]
    pub fn schedule_at(&mut self, kind: EventKind, at: Cycle) {
        let idx = kind as usize;
        let prev = self.slots[idx];
        self.slots[idx] = at;
        if at < self.deadline.at() {
            self.deadline.earlier(at);
        } else if prev == self.deadline.at() && at > prev {
            self.recompute_deadline();
        }
    }

    /// Schedules `kind` to fire `delay` Gekko cycles after `from`.
    #[inline]
    pub fn schedule_after(&mut self, kind: EventKind, from: Cycle, delay: Cycle) {
        self.schedule_at(kind, from.saturating_add(delay));
    }

    /// Cancels any pending event for `kind`.
    #[inline]
    pub fn cancel(&mut self, kind: EventKind) {
        let idx = kind as usize;
        let prev = self.slots[idx];
        self.slots[idx] = NEVER;
        if prev == self.deadline.at() {
            self.recompute_deadline();
        }
    }

    /// Pops the earliest event due strictly at or before `to`, advancing `now`
    /// to that event's timestamp.
    pub fn pop_due(&mut self, to: Cycle) -> Option<(EventKind, Cycle)> {
        if self.deadline.at() > to {
            return None;
        }
        let mut best_idx = 0usize;
        let mut best_at = NEVER;
        for (i, &at) in self.slots.iter().enumerate() {
            if at < best_at {
                best_at = at;
                best_idx = i;
            }
        }
        if best_at > to || best_at == NEVER {
            self.recompute_deadline();
            return None;
        }
        self.slots[best_idx] = NEVER;
        if best_at > self.now {
            self.now = best_at;
        }
        self.recompute_deadline();
        Some((EventKind::ALL[best_idx], best_at))
    }

    /// Advances `now` to `to` if `to > self.now`.
    #[inline]
    pub fn advance_now(&mut self, to: Cycle) {
        if to > self.now {
            self.now = to;
        }
    }

    /// Recomputes the cached minimum deadline across all slots.
    #[inline]
    pub fn recompute_deadline(&mut self) {
        let mut earliest = NEVER;
        for &at in &self.slots {
            if at < earliest {
                earliest = at;
            }
        }
        self.deadline = Deadline::new(earliest);
    }
}

impl Timed for EventScheduler {
    #[inline]
    fn next_event(&self) -> Cycle {
        self.deadline.at()
    }

    fn catch_up(&mut self, to: Cycle) {
        while self.pop_due(to).is_some() {}
        self.advance_now(to);
    }
}

impl Stateful for EventScheduler {
    fn state(&mut self, io: &mut StateIo) {
        self.now.state(io);
        self.slots.state(io);
        if io.loading() {
            self.recompute_deadline();
        }
    }
}

#[cfg(test)]
mod tests {
    use gc_types::lazy_matches_stepped;

    use super::*;

    #[derive(Clone, Debug, PartialEq, Eq)]
    struct PeriodicDevice {
        sched: EventScheduler,
        period: Cycle,
        fires: u32,
        last_fire: Cycle,
    }

    impl PeriodicDevice {
        fn new(period: Cycle) -> Self {
            let mut sched = EventScheduler::new();
            sched.schedule_at(EventKind::ViHalfLine, period);
            Self { sched, period, fires: 0, last_fire: 0 }
        }
    }

    impl Timed for PeriodicDevice {
        fn next_event(&self) -> Cycle {
            self.sched.next_event()
        }

        fn catch_up(&mut self, to: Cycle) {
            while let Some((kind, at)) = self.sched.pop_due(to) {
                if kind == EventKind::ViHalfLine {
                    self.fires += 1;
                    self.last_fire = at;
                    self.sched.schedule_after(EventKind::ViHalfLine, at, self.period);
                }
            }
            self.sched.advance_now(to);
        }
    }

    #[test]
    fn lazy_matches_stepped_on_periodic_scheduler_events() {
        let dev = PeriodicDevice::new(173);
        assert!(lazy_matches_stepped(&dev, 0, 5_000));
    }

    #[test]
    fn scheduler_dispatches_in_timestamp_and_slot_order() {
        let mut sched = EventScheduler::new();
        sched.schedule_at(EventKind::AiStream, 300);
        sched.schedule_at(EventKind::SiTransfer, 100);
        sched.schedule_at(EventKind::ViHalfLine, 100);
        assert_eq!(sched.deadline().at(), 100);
        assert_eq!(sched.pop_due(99), None);
        assert_eq!(sched.pop_due(500), Some((EventKind::ViHalfLine, 100)));
        assert_eq!(sched.pop_due(500), Some((EventKind::SiTransfer, 100)));
        assert_eq!(sched.deadline().at(), 300);
        sched.cancel(EventKind::AiStream);
        assert_eq!(sched.deadline().at(), NEVER);
        assert_eq!(sched.pop_due(500), None);
    }
}
