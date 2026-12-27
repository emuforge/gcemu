//! Lazy catch-up scheduling and single-integer deadline tracking.
//!
//! Subsystems implement [`Timed`], reporting their earliest observable event
//! via [`Timed::next_event`] (or [`NEVER`] when idle) and advancing in one
//! batch via [`Timed::catch_up`]. The CPU execution loop compares its cycle
//! counter against a single [`Deadline`], catching peripherals up only at
//! deadlines or observable MMIO/DMA accesses.

use crate::Cycle;

/// Sentinel timestamp indicating no pending scheduled event.
pub const NEVER: Cycle = Cycle::MAX;

/// A hardware subsystem that advances lazily to a target Gekko [`Cycle`].
pub trait Timed {
    /// Earliest Gekko cycle at which this subsystem may raise an interrupt or
    /// produce externally observable state. May be conservative (earlier), but
    /// never later than the true event.
    fn next_event(&self) -> Cycle;

    /// Advances the subsystem through all cycles strictly before `to`.
    /// Calls with `to` at or before the subsystem's current cycle do nothing.
    fn catch_up(&mut self, to: Cycle);
}

/// Earliest upcoming event cycle across all active subsystems.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Deadline(Cycle);

impl Default for Deadline {
    fn default() -> Self {
        Self(NEVER)
    }
}

impl Deadline {
    /// Creates a deadline set to a specific cycle.
    #[must_use]
    pub const fn new(at: Cycle) -> Self {
        Self(at)
    }

    /// Returns the scheduled deadline cycle.
    #[must_use]
    pub const fn at(self) -> Cycle {
        self.0
    }

    /// Pulls the deadline earlier if `t` precedes the current deadline.
    pub const fn earlier(&mut self, t: Cycle) {
        if t < self.0 {
            self.0 = t;
        }
    }

    /// Resets the deadline to [`NEVER`] prior to gathering subsystem events.
    pub const fn clear(&mut self) {
        self.0 = NEVER;
    }

    /// Returns true once `now` has reached or passed the deadline.
    #[must_use]
    pub const fn reached(self, now: Cycle) -> bool {
        now >= self.0
    }
}

/// Verifies that running `part` lazily from `from` to `to` (jumping between
/// `next_event` boundaries) produces the exact same state as stepping one
/// Gekko cycle at a time.
#[must_use]
pub fn lazy_matches_stepped<T: Timed + Clone + PartialEq>(
    part: &T,
    from: Cycle,
    to: Cycle,
) -> bool {
    let mut lazy = part.clone();
    let mut now = from;
    while now < to {
        let next = lazy.next_event().clamp(now + 1, to);
        lazy.catch_up(next);
        now = next;
    }
    let mut stepped = part.clone();
    for t in from + 1..=to {
        stepped.catch_up(t);
    }
    lazy == stepped
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Clone, Debug, PartialEq, Eq)]
    struct TestTimer {
        at: Cycle,
        ticks: u32,
        period: u32,
        fires: u32,
    }

    impl Timed for TestTimer {
        fn next_event(&self) -> Cycle {
            self.at + u64::from(self.period - self.ticks)
        }

        fn catch_up(&mut self, to: Cycle) {
            while self.at < to {
                let step = (to - self.at).min(u64::from(self.period - self.ticks));
                self.ticks += step as u32;
                self.at += step;
                if self.ticks == self.period {
                    self.ticks = 0;
                    self.fires += 1;
                }
            }
        }
    }

    #[test]
    fn lazy_catch_up_matches_single_cycle_stepping() {
        let timer = TestTimer { at: 0, ticks: 0, period: 317, fires: 0 };
        assert!(lazy_matches_stepped(&timer, 0, 4_000));
    }

    #[test]
    fn deadline_tracks_earliest_event_until_cleared() {
        let mut deadline = Deadline::default();
        assert_eq!(deadline.at(), NEVER);
        deadline.earlier(200);
        deadline.earlier(400);
        deadline.earlier(120);
        assert_eq!(deadline.at(), 120);
        assert!(!deadline.reached(119));
        assert!(deadline.reached(120));
        deadline.clear();
        assert_eq!(deadline.at(), NEVER);
    }
}
