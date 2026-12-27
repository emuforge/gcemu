//! Single-clock time base for the Nintendo GameCube.
//!
//! Every subsystem counts time in 486 MHz Gekko CPU [`Cycle`]s. All subordinate
//! hardware clocks (Flipper bus, Macronix DSP, Timebase/Decrementer, and Audio
//! Interface sample clocks) are exact rational [`Domain`] ratios derived from
//! [`GEKKO_HZ`], preventing cross-subsystem clock drift.

/// Monotonic time in 486 MHz Gekko CPU cycles since power-on.
///
/// At 486 MHz a `u64` runs for over 1,200 years without wrapping.
pub type Cycle = u64;

/// Gekko PowerPC 750CXe CPU frequency: 486 MHz.
pub const GEKKO_HZ: u64 = 486_000_000;

/// Gekko-to-Flipper front-side bus frequency: 162 MHz (`GEKKO_HZ / 3`).
pub const FLIPPER_BUS_HZ: u64 = 162_000_000;

/// Flipper-to-1T-SRAM (MEM1) bus frequency: 324 MHz.
pub const SRAM_1T_BUS_HZ: u64 = 324_000_000;

/// Macronix DSP and ARAM bus frequency: 81 MHz (`GEKKO_HZ / 6`).
pub const DSP_HZ: u64 = 81_000_000;

/// PowerPC Timebase (`TB`) and Decrementer (`DEC`) frequency: 40.5 MHz
/// (`FLIPPER_BUS_HZ / 4`, or `GEKKO_HZ / 12`).
pub const TIMEBASE_HZ: u64 = 40_500_000;

/// Exact ratio of Gekko CPU cycles per Timebase / Decrementer tick (`12`).
pub const TIMER_RATIO: u64 = 12;

/// Audio Interface high sample rate: 48 kHz (`10,125` Gekko cycles per frame).
pub const AUDIO_48KHZ: u32 = 48_000;

/// Audio Interface standard sample rate: 32 kHz (`15,187.5` Gekko cycles per frame).
pub const AUDIO_32KHZ: u32 = 32_000;

/// Fixed rational clock ratio relative to [`GEKKO_HZ`]: `gekko` CPU cycles
/// elapse for every `own` ticks of this domain.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Domain {
    /// Gekko CPU cycles in one ratio period.
    pub gekko: u64,
    /// Subordinate domain ticks in the same period.
    pub own: u64,
}

impl Domain {
    /// Flipper bus clock (162 MHz = 1/3 of Gekko).
    pub const BUS: Self = Self { gekko: 3, own: 1 };

    /// Macronix DSP / ARAM clock (81 MHz = 1/6 of Gekko).
    pub const DSP: Self = Self { gekko: 6, own: 1 };

    /// PowerPC Timebase and Decrementer clock (40.5 MHz = 1/12 of Gekko).
    pub const TIMEBASE: Self = Self { gekko: TIMER_RATIO, own: 1 };

    /// Audio Interface 48 kHz stereo frame clock (`486_000_000 / 48_000 = 10_125`).
    pub const AI_48KHZ: Self = Self { gekko: 10_125, own: 1 };

    /// Audio Interface 32 kHz stereo frame clock (`486_000_000 / 32_000 = 30_375 / 2`).
    pub const AI_32KHZ: Self = Self { gekko: 30_375, own: 2 };

    /// Number of subordinate domain ticks completed by Gekko cycle `t`.
    #[inline(always)]
    #[must_use]
    pub const fn own_at(self, t: Cycle) -> u64 {
        if self.own == 1 {
            return t / self.gekko;
        }
        ((t as u128 * self.own as u128) / self.gekko as u128) as u64
    }

    /// Earliest Gekko cycle at which this domain reaches `n` completed ticks.
    #[inline(always)]
    #[must_use]
    pub const fn gekko_at(self, n: u64) -> Cycle {
        if self.own == 1 {
            return n.wrapping_mul(self.gekko);
        }
        (n as u128 * self.gekko as u128).div_ceil(self.own as u128) as Cycle
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_clock_ratios_match_hardware_frequencies() {
        assert_eq!(Domain::BUS.own_at(GEKKO_HZ), FLIPPER_BUS_HZ);
        assert_eq!(Domain::DSP.own_at(GEKKO_HZ), DSP_HZ);
        assert_eq!(Domain::TIMEBASE.own_at(GEKKO_HZ), TIMEBASE_HZ);
        assert_eq!(Domain::AI_48KHZ.own_at(GEKKO_HZ), u64::from(AUDIO_48KHZ));
        assert_eq!(Domain::AI_32KHZ.own_at(GEKKO_HZ), u64::from(AUDIO_32KHZ));
    }

    #[test]
    fn gekko_at_is_the_first_cycle_reaching_domain_tick_n() {
        for domain in
            [Domain::BUS, Domain::DSP, Domain::TIMEBASE, Domain::AI_48KHZ, Domain::AI_32KHZ]
        {
            for n in 0..2_000 {
                let t = domain.gekko_at(n);
                assert_eq!(domain.own_at(t), n, "{domain:?} at tick {n}");
                if t > 0 {
                    assert!(domain.own_at(t - 1) < n, "{domain:?} before tick {n}");
                }
            }
        }
    }
}
